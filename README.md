# Fenchel–Young Calibration: paper experiment code

This repository contains the code and input data for the paper's two-asset simplex, controlled quadratic portfolio, QP solver, and four-station Solar experiments. It starts without result tables, figures, fitted models, or solver logs; each command writes its own outputs under `experiments/*/results/` (ignored by Git).

The layout has one shared implementation library (`src/fy_confro`), a small solver configuration (`configs/solver.json`), and four experiment directories. Every input path is resolved relative to the repository; no manuscript files or archived experiments are needed. Run commands from the repository root with Python 3.12 and a working Gurobi license. The versions used to verify this package are listed in `requirements.txt`.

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

Outputs of the 20-asset FY solver depend on its time-limited search; feasibility, finite-pool values, and global certification are recorded separately. Re-running on different hardware can change its search trace. The paper's frozen result files are not distributed in this repository.
