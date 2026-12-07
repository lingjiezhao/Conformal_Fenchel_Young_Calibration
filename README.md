# Reflected Fenchel–Young Calibration

Code and data for the revised paper on decision-aware conformal calibration. The method constructs uncertainty sets using reflected Fenchel–Young scores and selects decisions by minimax regret. Experiments cover simplex allocation, constrained portfolio optimization, and solar-grid allocation.

## Quick start

Use **Python 3.12** and run commands from the repository root:

```bash
python -m pip install -r requirements.txt
python paper/reproduce.py
```

This rebuilds **Tables 1–15 and Figures 3–4** in `paper/results/revised/`. It uses the included data and saved decisions, and recomputes the exact low-dimensional ablations. **No Gurobi license is needed for this step.**

To repeat a run, choose a new output directory:

```bash
python paper/reproduce.py --output paper/results/new_run
```

## Rerun optimization

A **valid Gurobi license** is required:

```bash
# Recompute portfolio certificates and minimax decisions
python paper/certify.py --method all

# Rerun the twelve Solar symmetry controls
python paper/solar_symmetry.py
```

The portfolio command uses saved policies as warm starts. Add `--fresh` to start the ellipsoidal minimax problems from PTO, or `--count 1` for a small solver check. Fresh time-limited solves can differ from the paper's saved results.

## Train and solve from the input data

```bash
# Simplex
python experiments/simplex/run.py

# Controlled portfolio, followed by the additional baselines
python experiments/controlled_qp/learned.py --output experiments/controlled_qp/results/main
python experiments/controlled_qp/baselines.py

# Solar grid
python experiments/solar/run.py
```

These runners write to `experiments/*/results/`. Further sensitivity and solver-benchmark scripts are in the same experiment directories.

[Validation notes](paper/VALIDATION.md) · [Data provenance](paper/provenance.json) · [Solar data source (CREDO)](https://github.com/wbzhou2001/CREDO/tree/19e884718599cd390564ddf93aff943a720f3e22)
