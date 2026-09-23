"""Compare the frozen portfolio heuristic with a complete two-asset QP reference."""
import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import gzip
import json
import multiprocessing
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from fy_confro.calibration.split_conformal import exact_split_conformal
from fy_confro.evaluation import tail_mean
from fy_confro.optimization.portfolio import PortfolioOracle, FYSet, reflected_score
from fy_confro.optimization.robust import solve_fy
from fy_confro.optimization.two_asset_qp import TwoAssetQP
from fy_confro.portfolio_comparison import CONVEX_PARAMETERS
from fy_confro.polynomial_prediction import fit_polynomial_ridge


def save(path, obj):
    def convert(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(type(value).__name__)
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "wt", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=convert, allow_nan=False)


def solve_one(task):
    row = {"id": task["id"], "kind": task["kind"], "status": "ok", "seed": task["seed"]}
    qp = TwoAssetQP(task["H"], task["cap"])
    center = np.asarray(task["center"])
    anchor, eta, lam = float(center[0] - center[1]), task["eta"], task["lam"]
    row.update(anchor=anchor, eta=eta)
    try:
        with PortfolioOracle(task["H"], task["cap"], parameters=CONVEX_PARAMETERS) as oracle:
            U = FYSet(oracle, center, lam, eta)
            result = solve_fy(U, method="adaptive_spectral_boundary", seconds=1.0,
                              seed=task["seed"], direction_bank=np.array([[1., -1.]]),
                              tolerance=1e-6, stable_rounds=4, cell_lift="dual")
            manifest = result.manifest()
        # The exact solution is computed after the heuristic returns. Its
        # endpoints are never passed into the heuristic or its scenario pool.
        started = perf_counter()
        exact = qp.solve(anchor, eta, lam)
        exact_seconds = perf_counter() - started
        p, w = float(result.decision[0]), np.asarray(result.decision)
        scenarios = np.asarray(result.scenarios)
        differences = scenarios[:, 0] - scenarios[:, 1]
        pool = float(np.max(qp.regret(differences, p)))
        complete = float(qp.worst_regret(exact, p))
        lower = result.master_lower_bound
        row.update(p_algorithm=p, p_exact=exact.p, p_pto=float(qp.optimizer(anchor)),
                   exact_value=exact.value, full_worst_regret=complete, pool_worst_regret=pool,
                   global_objective_gap=complete-exact.value,
                   pricing_miss=max(0., complete-pool),
                   pool_gap=None if lower is None else pool-lower,
                   reference_minus_master_bound=None if lower is None else exact.value-lower,
                   weight_error=abs(p-exact.p), lower=exact.lower, upper=exact.upper,
                   exact_seconds=exact_seconds, algorithm_seconds=result.runtime_seconds,
                   boundary_score_error=exact.boundary_score_error,
                   max_scenario_score_excess=max(0., float(np.max(qp.score(differences, anchor, lam))-eta)),
                   feasibility_error=max(abs(w.sum()-1), float(np.max(-w)), float(np.max(w-task["cap"])), 0.),
                   nominal_weight_error=abs(result.nominal[0]-qp.optimizer(anchor)),
                   quality=str(result.solution_quality), termination=str(result.termination_reason),
                   scenario_count=len(scenarios),
                   left_endpoint_distance=float(np.min(abs(differences-exact.lower))),
                   right_endpoint_distance=float(np.min(abs(differences-exact.upper))))
        row["crosses_true_cell_boundary"] = bool(any(exact.lower < d < exact.upper
            for d in [qp.b+qp.kappa*qp.lo, qp.b+qp.kappa*qp.hi]))
        manifest["exact_reference"] = asdict(exact)
        manifest["case"] = {k: task[k] for k in ("id", "kind", "center", "eta", "lam", "seed")}
        return row, manifest
    except Exception as error:
        row.update(status="failed", error_type=type(error).__name__, error=str(error))
        return row, {"case": task, "error": repr(error)}


def prepare(stage):
    source = ROOT / "experiments/simplex/data"
    data = np.load(source / "base.npz")
    predictor = fit_polynomial_ridge(data["train_features"], data["train_returns"],
                                     data["tune_features"], data["tune_returns"], [10.], 2)
    train_centers = predictor.predict(data["train_features"])
    covariance = LedoitWolf().fit(data["train_returns"]).covariance_
    v = np.array([1., -1.])
    target_curvature = float(np.median(abs(train_centers[:, 0]-train_centers[:, 1])))
    H = covariance * target_curvature / float(v @ covariance @ v)
    cap, lam, alpha = .8, 2., .1
    qp = TwoAssetQP(H, cap)
    cal_centers = predictor.predict(data["calibration_features"])
    cal_d = np.diff(data["calibration_returns"], axis=1).ravel() * -1
    cal_h = cal_centers[:, 0]-cal_centers[:, 1]
    scores = qp.score(cal_d, cal_h, lam)
    calibration = exact_split_conformal(scores, alpha)
    eta = calibration.threshold
    # Replay all calibration scores through the existing independent QP oracle.
    with PortfolioOracle(H, cap, parameters=CONVEX_PARAMETERS) as oracle:
        replay = np.array([reflected_score(oracle, t, c, lam)
                           for t, c in zip(data["calibration_returns"], cal_centers)])
    score_error = float(np.max(abs(scores-replay)))
    if score_error > 1e-7:
        raise ValueError(f"calibration score replay error {score_error}")
    if stage == "geometry":
        features, theta = np.empty((0, 2)), np.empty((0, 2))
        indices = np.empty(0, dtype=int)
    else:
        original = np.load(source / "test_5000.npz")
        indices = np.arange(0, 5000, 5)
        features, theta = original["features"][indices], original["returns"][indices]
    centers = np.empty((0, 2)) if stage == "geometry" else predictor.predict(features)
    jobs = [dict(id=int(i), kind="data", center=c, eta=eta, lam=lam, H=H, cap=cap,
                 seed=20260918+int(indices[i])) for i, c in enumerate(centers)]
    if stage == "geometry":
        # A fixed 9-by-3 geometry grid exercises zero score, active boundaries,
        # interior quadratic behavior and cross-cell intervals, without labels.
        anchors = [qp.lo-1, qp.lo-.1, qp.lo, qp.lo+.05, .5,
                   qp.hi-.05, qp.hi, qp.hi+.1, qp.hi+1]
        for j, (a, e) in enumerate((a, e) for a in anchors for e in [0., .001, .1]):
            h = qp.b+qp.kappa*a
            jobs.append(dict(id=j, kind="geometry", center=np.array([h/2, -h/2]),
                             eta=qp.kappa*e, lam=lam, H=H, cap=cap, seed=20261018+j))
    config = {"stage":stage, "purpose":"solver accuracy benchmark, not a new main performance experiment",
        "base_git_revision":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
        "implementation_files":["experiments/qp_solver/two_asset.py","src/fy_confro/optimization/two_asset_qp.py"],
        "source_data":str((source/"base.npz").relative_to(ROOT)),
        "source_predictor":"fit_polynomial_ridge(train, tune, degree=2, ridge=10)",
        "source_test":str((source/"test_5000.npz").relative_to(ROOT)),
        "predictor":"quadratic Ridge 10 refitted on supplied training rows", "cap":cap,"lambda":lam,"alpha":alpha,
        "H":H,"risk_rule":"train-return Ledoit-Wolf covariance scaled so (1,-1) H (1,-1)^T equals median absolute train predicted return difference",
        "effective_curvature":qp.kappa,"linear_penalty":qp.b,"calibration":asdict(calibration),
        "calibration_score_replay_max_error":score_error,"calibration_replay_threshold":exact_split_conformal(replay,alpha).threshold,
        "test_selection":"no realized outcomes; 27 fixed geometry cases" if stage=="geometry" else "existing 5000 confirmation samples at indices 0,5,...,4995",
        "indices":indices,"n_data":len(indices),"n_geometry":len(jobs)-len(indices),
        "solver":{"method":"adaptive_spectral_boundary","seconds":1.,"tolerance":1e-6,"stable_rounds":4,
                  "nominal_screen":True,"direction_bank":[[1.,-1.]],"workers":8},
        "validation_tolerance":1e-7,"workers_receive_test_outcomes":False,"exact_endpoints_given_to_heuristic":False}
    return config, jobs, theta, scores


def plot_geometry(out, frame, qp):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # Fixed before the result inspection: anchor q=lo+.05, eta=.1*kappa.
    row=frame[(frame.kind=='geometry') & (frame.id==11)].iloc[0]
    exact=qp.solve(row.anchor,row.eta,2.)
    span=exact.upper-exact.lower
    d=np.linspace(exact.lower-.25*span,exact.upper+.25*span,500)
    p=np.linspace(qp.lo,qp.hi,500)
    with plt.rc_context({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42,'svg.fonttype':'none'}):
        fig,axes=plt.subplots(1,2,figsize=(8.4,3.25),constrained_layout=True)
        ax=axes[0]
        ax.plot(d,qp.score(d,row.anchor,2.),color='#326b93',label='Full FY score')
        ax.axhline(row.eta,color='#c47e38',linestyle='--',label=r'Set threshold $\eta$')
        ax.axvspan(exact.lower,exact.upper,color='#326b93',alpha=.09)
        ax.scatter([exact.lower,exact.upper],[row.eta,row.eta],color='#326b93',s=22,zorder=4)
        ax.axvline(row.anchor,color='.55',linestyle=':',linewidth=1,label=r'Anchor $\widehat D$')
        ax.set(xlabel=r'Return difference $D$',ylabel='FY score')
        ax.legend(frameon=False,fontsize=8,loc='upper left')
        ax=axes[1]
        ax.plot(p,qp.worst_regret(exact,p),color='#326b93',label='Full-set worst regret')
        ax.scatter([exact.p],[exact.value],s=70,facecolors='white',edgecolors='black',label='Global solution',zorder=4)
        ax.scatter([row.p_algorithm],[row.full_worst_regret],s=40,marker='x',color='#c47e38',label='Existing solver',zorder=5)
        pto=float(qp.optimizer(row.anchor))
        ax.scatter([pto],[qp.worst_regret(exact,pto)],s=35,marker='^',color='.5',label='PTO',zorder=4)
        ax.set(xlabel=r'Asset 1 weight $p$',ylabel='Worst-case regret')
        ax.legend(frameon=False,fontsize=8)
        for a in axes:
            a.grid(axis='y',alpha=.16)
        for extension in ('png','pdf'):
            fig.savefig(out/f'geometry.{extension}',dpi=180,bbox_inches='tight')
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["geometry","formal"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot-only", action="store_true", help="render the fixed geometry example from saved geometry results")
    args=parser.parse_args()
    out=args.output.resolve()
    if args.plot_only:
        config=json.loads((out/"resolved_config.json").read_text(encoding="utf-8"))
        plot_geometry(out,pd.read_csv(out/"per_instance.csv"),TwoAssetQP(config["H"],config["cap"]))
        return
    if out.exists():
        raise ValueError("use a new output directory")
    config,jobs,theta,scores=prepare(args.stage)
    out.mkdir(parents=True)
    save(out/"resolved_config.json",config)
    save(out/"prescription_inputs.json.gz",jobs)
    np.savez_compressed(out/"calibration_scores.npz",scores=scores)
    print(f"Frozen {config['n_data']} data / {config['n_geometry']} geometry cases; kappa={config['effective_curvature']:.6g}, eta={config['calibration']['threshold']:.6g}",flush=True)
    started=perf_counter(); rows=[]; manifests=[]
    with ProcessPoolExecutor(max_workers=8,mp_context=multiprocessing.get_context("spawn")) as executor:
        for future in as_completed([executor.submit(solve_one,job) for job in jobs]):
            row,manifest=future.result(); rows.append(row); manifests.append(manifest)
            if len(rows)%100==0 or len(rows)==len(jobs):
                print(f"{len(rows)}/{len(jobs)}; statuses={dict(Counter(r['status'] for r in rows))}; elapsed={perf_counter()-started:.1f}s",flush=True)
    rows.sort(key=lambda r:(r['kind'],r['id']))
    save(out/"decisions.json.gz",manifests)
    frame=pd.DataFrame(rows)
    if (frame.status!='ok').any():
        frame.to_csv(out/"per_instance.csv",index=False)
        save(out/"summary.json",{"complete":False,"status_counts":frame.status.value_counts().to_dict()})
        raise RuntimeError("failed prescriptions retained; no fallback or hidden dropped rows")
    qp=TwoAssetQP(config["H"],config["cap"])
    # Formal outcomes are first used after every decision has been saved.
    selected=frame.kind.eq('data'); data=frame.loc[selected].sort_values('id')
    metrics=[]; hindsight_error=0.; regret_error=0.; coverage=None
    if args.stage == 'formal':
        realized_d=theta[:,0]-theta[:,1]
        for name,column in [('FY heuristic','p_algorithm'),('FY global','p_exact'),('PTO','p_pto')]:
            p=data[column].to_numpy()
            regret=qp.regret(realized_d,p)
            frame.loc[data.index,name.replace(' ','_')+'_regret']=regret
            metrics.append(dict(method=name,mean_regret=float(regret.mean()),cvar95_regret=tail_mean(regret)))
        frame.loc[data.index,'theta_1']=theta[:,0]; frame.loc[data.index,'theta_2']=theta[:,1]
        frame.loc[data.index,'observation_id']=config['indices']
        # Independent hindsight / regret replay retains the full quadratic penalty.
        with PortfolioOracle(config['H'],config['cap'],parameters=CONVEX_PARAMETERS) as oracle:
            for index,t in zip(data.index,theta):
                truth=oracle.solve(t)
                hindsight_error=max(hindsight_error,abs(truth.value-(float(qp.value(t[0]-t[1]))+t[1])))
                for name,column in [('FY heuristic','p_algorithm'),('FY global','p_exact'),('PTO','p_pto')]:
                    p=frame.at[index,column]; w=np.array([p,1-p])
                    replay=truth.value+float(w@config['H']@w)/2-float(t@w)
                    regret_error=max(regret_error,abs(replay-frame.at[index,name.replace(' ','_')+'_regret']))
        coverage=float(np.mean(qp.score(realized_d,data.anchor.to_numpy(),config['lambda'])<=config['calibration']['threshold']))
    checks={'hindsight_value_error':hindsight_error,'realized_regret_replay_error':regret_error,
        'max_boundary_score_error':float(frame.boundary_score_error.max()),
        'max_scenario_score_excess':float(frame.max_scenario_score_excess.max()),
        'max_feasibility_error':float(frame.feasibility_error.max()),
        'max_nominal_weight_error':float(frame.nominal_weight_error.max()),
        'minimum_global_objective_gap':float(frame.global_objective_gap.min()),
        'minimum_reference_minus_master_bound':float(frame.reference_minus_master_bound.min())}
    passed=all(abs(v)<=1e-7 for k,v in checks.items() if not k.startswith('minimum_')) and all(v>=-1e-7 for k,v in checks.items() if k.startswith('minimum_'))
    summary={'complete':True,'validation_passed':passed,'n_data':len(data),'n_geometry':int((frame.kind=='geometry').sum()),
        'checks':checks,'coverage':coverage,'metrics':metrics,'elapsed_seconds':perf_counter()-started,
        'groups':{}}
    for kind,g in frame.groupby('kind'):
        summary['groups'][kind]={'n':len(g),'global_gap_max':float(g.global_objective_gap.max()),
            'global_gap_mean':float(g.global_objective_gap.mean()),'global_gap_q95':float(g.global_objective_gap.quantile(.95)),
            'global_gap_above_1e_7':int((g.global_objective_gap>1e-7).sum()),
            'weight_error_max':float(g.weight_error.max()),'weight_error_above_1e_7':int((g.weight_error>1e-7).sum()),
            'pricing_miss_max':float(g.pricing_miss.max()),'pricing_miss_above_1e_7':int((g.pricing_miss>1e-7).sum()),
            'pool_gap_max':float(g.pool_gap.max()),'mean_algorithm_seconds':float(g.algorithm_seconds.mean()),
            'mean_exact_seconds':float(g.exact_seconds.mean()),'cross_cell_cases':int(g.crosses_true_cell_boundary.sum()),
            'quality_counts':g.quality.value_counts().to_dict(),'termination_counts':g.termination.value_counts().to_dict()}
    if args.stage == 'formal':
        actual_delta=frame.loc[data.index,'FY_heuristic_regret']-frame.loc[data.index,'FY_global_regret']
        summary['paired_realized_mean_difference']=float(actual_delta.mean())
        summary['max_absolute_realized_regret_difference']=float(abs(actual_delta).max())
        summary['paired_cvar95_difference']=metrics[0]['cvar95_regret']-metrics[1]['cvar95_regret']
    frame.to_csv(out/"per_instance.csv",index=False)
    if metrics:
        pd.DataFrame(metrics).to_csv(out/"performance.csv",index=False)
    save(out/"summary.json",summary)
    print(json.dumps(summary,indent=2),flush=True)
    if not passed:
        raise RuntimeError("independent numerical checks failed; artifacts retained")
    if args.stage=='geometry':
        plot_geometry(out,frame,qp)


if __name__=='__main__':
    main()
