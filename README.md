# Reflected Fenchel–Young Calibration: revised-paper reproduction

This private repository contains the minimal input data, experiment code, and compact numerical evidence needed for the supplied rebuttal revision, `Fenchel_Young_Conformal_Score_revised.pdf`. It covers Tables 1–15 and the experimental Figures 3–4. Figures 1–2 are theoretical schematics. The paper identity and source records are documented in [paper/provenance.json](paper/provenance.json).

## Reproduce the revised manuscript

Use Python 3.12 and the pinned dependencies:

```text
python -m pip install -r requirements.txt
python paper/reproduce.py
```

This writes 17 CSV files (Table 11 has three panels), two PDF figures, asset-level diagnostic data, and `validation.json` to `paper/results/revised/`. Choose a new destination with `--output` for another run. It works without a Gurobi license and without network access. It refits the degree-2 Ridge-10 simplex predictor from the included raw training/tuning data, recalibrates and exactly solves the three-score ablations, and independently recomputes the two-asset region diagnostic. It rebuilds other tables from compact per-instance records, frozen decisions and numerical bounds. No manuscript checkout, private research directory, fitted pickle, or external download is needed.

This replay is distinct from rerunning expensive optimization: a stored global upper bound is numerical evidence from the original certified solve, not a new certificate computed by the replay. Solver-error and pricing-audit tables aggregate the original per-query numerical records. The supplied policies retain time-limited solver outcomes so the paper's numerical results remain recoverable on different hardware. The figures reproduce the underlying experiment data; typography is not intended to be pixel-identical to the manuscript.

| Revised-paper result | Output / implementation |
| --- | --- |
| Table 1: native portfolio objectives | `table01.csv`; frozen per-instance regrets |
| Table 2: common minimax-regret objective, including KNN | `table02.csv`; independently evaluate all six frozen policies |
| Table 3: certificate slack | `table03.csv`; recompute the three-gap identity at certified witnesses |
| Table 4: Solar | `table04.csv`; replay decisions against all eleven hindsight vertices |
| Tables 5, 9, 10: nominal-regret / two-gap / full-FY ablations | `table05.csv`, `table09.csv`, `table10.csv`; exact solves in `paper/ablation.py` |
| Table 6: all eight Simplex rows | `table06.csv`; includes regret ellipsoid and global ellipsoid |
| Table 7: alpha/lambda sensitivity | `table07.csv`; recalibration and closed-form decisions |
| Table 8: optimizer-region crossing | `table08.csv`; newly solved full two-asset sets |
| Table 11: solver accuracy and additional pricing | `table11a.csv`, `table11b.csv`, `table11c.csv` |
| Tables 12–13: bias/cost/noise and coverage events | `table12.csv`, `table13.csv`; identities and Wilson intervals |
| Table 14: paired bootstrap | `table14.csv`; 2,000 shared resamples, seed 20260925 |
| Table 15: shift/coverage sensitivity | `table15.csv`; all 80 method/shift/alpha combinations |
| Figures 3–4 | `figure03.pdf`, `figure04.pdf` |

CSV regret values use original units. Multiply by 1,000 for Tables 1–5 and 9–10, Table 12, Table 14 and Table 15; Table 6 and Table 7 are unscaled. Table 3 means are also multiplied by 1,000; its shares are fractions. Table 11 uses original units. Coverage fields are fractions. `S1`, `S2`, `S3` denote nominal regret, two-gap and full FY respectively. The fixed-context boundary example uses 10,000 outcomes, not 10,000 fitted contexts. Solar's chronological evaluation does not establish exchangeable conformal validity.

## Rerun revised optimization

With a valid Gurobi license configured through Gurobi's normal mechanisms:

```text
python paper/certify.py --method all
python paper/solar_symmetry.py
```

`certify.py` reruns full-set pricing for the L2, ellipsoid and KNN minimax policies, exactly solves Box minimax regret, and globally prices PTO for the certificate-slack diagnostic. Its `sets.npz` inputs contain no test outcomes. Defaults use the paper's final policies and valid master bounds as warm starts; `--fresh` starts the three ellipsoidal problems from PTO and a zero lower bound, running master/pricing optimization anew. `--count 1` is a small solver check; the default covers 1,000 contexts per method. Results are separate JSONL records; a failure to meet tolerance produces a nonzero exit, preserving its diagnostic record. Global optimality tolerance is 1e-6 for minimax policies and 1e-7 for nominal pricing. Budgets may need to increase on different machines. The original FY global optimizer is provided below.

`solar_symmetry.py` reruns all twelve equal-center controls with their original calibrated thresholds and verifies the common half-upgrade allocation. The symmetric L2 control uses the equivalent norm-minimizing QP on the sum-two face to avoid a degenerate conic barrier. `reproduce.py` also checks observed center/radius ratios, FY–L2 distances, asset contributions and the 57 covered-regret outcomes outside the score set.

## Regenerate the original fits and decisions

The four existing experiment runners are retained for training and optimization from the supplied raw data. These write new outputs under `experiments/*/results/`; they do not overwrite `paper/data/`. Run from the repository root. Use the same frozen settings and report fresh solver variability instead of expecting a time-limited heuristic to repeat its original trajectory exactly.

| Experiment | Input data | Reproduction command |
| --- | --- | --- |
| Two-asset simplex: main comparison | `experiments/simplex/data/base.npz`, `test_5000.npz` | `python experiments/simplex/run.py` |
| Simplex refinement figure at 95% coverage | Same input | `python experiments/simplex/plot.py` |
| Simplex fixed-data alpha/lambda sensitivity | Same input | `python experiments/simplex/sensitivity.py` |
| Controlled 20-asset QP: five historical shifts | `experiments/controlled_qp/data/train.npz`, `evaluation.npz` | `python experiments/controlled_qp/learned.py --output experiments/controlled_qp/results/main` |
| Four-station Solar, continuous decisions and no context | `experiments/solar/data/real_records.csv` | `python experiments/solar/run.py` |

Install the Python dependencies with `python -m pip install -r requirements.txt`. Gurobi requires a valid local license. The data files are included, so the runners do not download inputs.

For a paper code supplement, archive a committed snapshot from this directory:

```text
git archive --format=zip --output=../Fenchel_Young_Calibration_submission.zip HEAD
```

This includes the implementation, experiment and analysis scripts, configurations, documentation, and input data. It excludes `.git` and generated outputs. The commands above also work after extracting the archive elsewhere; result metadata records `code_revision` only when the source is a Git checkout.

For the controlled QP, run these after the main comparison finishes:

```text
python experiments/controlled_qp/verify.py --output experiments/controlled_qp/results/main
python experiments/controlled_qp/plot.py
python experiments/controlled_qp/alpha_sensitivity.py --output experiments/controlled_qp/results/alpha --alphas 0.3 0.4 0.5
python experiments/controlled_qp/baselines.py
```

The QP solver benchmarks are separate from the decision comparisons:

```text
python experiments/qp_solver/two_asset.py --stage geometry --output experiments/qp_solver/results/geometry
python experiments/qp_solver/two_asset.py --stage formal --output experiments/qp_solver/results/two_asset
python experiments/qp_solver/global_qp.py --output experiments/qp_solver/results/global --count 1000
python experiments/qp_solver/audit.py experiments/qp_solver/results/global
```

The two-asset reference refits the paper's degree-2 Ridge-10 predictor from the supplied simplex training data. Its geometry run covers the paper's 27 prescribed cases; the formal run covers 1,000 test contexts. The global 20-asset benchmark reads the controlled QP main run, so run it after `learned.py`. The baseline completion script also reads that QP run and supplies the residual ellipsoid and KNN rows of the main table. To replay the Solar run, use `python experiments/solar/verify.py` after `run.py`.

After the experiment runs, `python analysis.py --section all` rebuilds the main and appendix tables from per-instance outputs, including the five controlled-QP paired bootstrap intervals, the exact two-asset region analysis, global certificates, pricing sensitivity, and Solar year-block comparisons. Use `--section simplex`, `controlled`, `solver`, or `solar` to analyze one completed experiment at a time. Its CSV tables are written under `analysis/results/` and ignored by Git. The two paper figures are produced by `experiments/simplex/plot.py` and `experiments/controlled_qp/plot.py`; the two-asset geometry runner also draws its diagnostic. No plotting or analysis step reads the manuscript checkout.

The simplex data contains 4,000 training, 1,000 tune, 2,000 calibration, and 5,000 paper test contexts. The main runner repeats the training-only one-standard-error predictor selection, fits the paper's baseline geometries, recalibrates all sets, and solves decisions. The separate plot command reproduces the paper's two-panel refinement figure at `alpha=0.05` directly from the included inputs. The sensitivity runner reuses the same fixed data; it is a post-hoc sensitivity analysis, not a parameter-selection step.

The controlled QP data contains the 20 coordinates used by the paper. `config.json` retains `noise_draw_width: 50` solely to reproduce the original random-number row stride if regenerating the synthetic draws; the decision dimension is 20 throughout. The supplied arrays already contain the exact draws used in the paper. The trained predictor and Box scale use historical training labels; calibration and test use current labels.

The Solar CSV is the four-station monthly aggregation from [CREDO](https://github.com/wbzhou2001/CREDO) at commit `19e884718599cd390564ddf93aff943a720f3e22`. The runner uses twelve chronological 24-month windows, with 8 months each for training, calibration, and test, and evaluates only the paper's continuous, no-context formulation.

Outputs of the 20-asset FY solver depend on its time-limited search; feasibility, finite-pool values, and global certification are recorded separately. Re-running on different hardware can change its search trace. The compact frozen evidence under `paper/data/` preserves the actual paper policies and certificates for exact numerical replay. Full search trajectories are omitted.
