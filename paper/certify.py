"""Rerun revised-paper minimax optimization / nominal pricing without test outcomes.

Default: warm start from frozen certified policies and valid master lower bounds.
--fresh starts ellipsoid minimax optimization at PTO with lower bound zero.
Box always solves the full corner master after the certified face reduction.
"""
from pathlib import Path
import argparse,json,sys
import numpy as np
import gurobipy as gp
import ellipsoid_solver as solver
from box_solver import reduce_geometry,box_solve
from numerics import project,components,utility

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'src'))
from fy_confro.optimization.global_pricing import global_price
from fy_confro.optimization.portfolio import PortfolioOracle,FYSet


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method',choices=['all','l2','ellipsoid','knn','box','nominal'],default='all')
    parser.add_argument('--count',type=int,default=1000)
    parser.add_argument('--seconds',type=float,default=60.)
    parser.add_argument('--fresh',action='store_true')
    parser.add_argument('--output',type=Path,default=HERE/'results/certification.jsonl')
    args=parser.parse_args()
    if not 1<=args.count<=1000:parser.error('--count must be between 1 and 1000')
    if args.output.exists():raise FileExistsError(args.output)
    # sets.npz deliberately excludes theta, realized losses and conditional means.
    data=np.load(HERE/'data/sets.npz')
    methods=['l2','ellipsoid','knn','box','nominal'] if args.method=='all' else [args.method]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    solver.ENV=gp.Env(empty=True);solver.ENV.setParam('OutputFlag',0);solver.ENV.start()
    failed=0
    with args.output.open('w',encoding='utf-8') as stream:
        for method in methods:
            if method in ['l2','ellipsoid','knn']:
                centers=data[method+'_centers']
                solver.STATE={method:dict(centers=centers,covariance=data[method+'_covariance'],radius=data[method+'_radius'],
                    decisions=project(centers) if args.fresh else data[method+'_decisions'],
                    lower_bounds=np.zeros(1000) if args.fresh else data[method+'_lower'])}
            for i in range(args.count):
                if method in ['l2','ellipsoid','knn']:
                    row=solver.solve((method,i,args.seconds))
                elif method=='box':
                    center=data['centers'][i];width=data['box_widths'][i]
                    keep,_=reduce_geometry(center,widths=width)
                    reduced,info=box_solve(center[keep],width[keep]);decision=np.zeros(20);decision[keep]=reduced
                    row=dict(method=method,index=i,decision=decision.tolist(),status='ok',certified=info['global_gap']<=1e-6,
                             uses_realized_outcomes=False,**info)
                else:
                    center=data['centers'][i];center=center-center.mean();eta=float(data['eta'])
                    nominal=project(center)
                    with PortfolioOracle(np.eye(20),.2) as oracle:
                        uncertainty=FYSet(oracle,center,2.,eta)
                        result=global_price(uncertainty,nominal,seconds=args.seconds,tolerance=5e-8,start=data['nominal_witness'][i])
                    witness=np.asarray(result.scenario);comp=components(witness,center)
                    lower=float(utility(witness,project(witness))-utility(witness,nominal))
                    assert float(comp['score'])<=eta+1e-7
                    row=dict(method=method,index=i,status='ok',uses_realized_outcomes=False,
                        lower_bound=lower,upper_bound=float(result.upper_bound),global_gap=max(0.,float(result.upper_bound)-lower),
                        witness=witness.tolist(),certified=float(result.upper_bound)-lower<=1e-7)
                row['fresh_start']=bool(args.fresh)
                stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush()
                failed+=not row.get('certified',False)
                print(method,i,row.get('status'),row.get('global_gap'),flush=True)
    solver.ENV.dispose()
    if failed:raise RuntimeError(f'{failed} records did not meet the certificate tolerance; records retained for diagnosis')


if __name__=='__main__':main()
