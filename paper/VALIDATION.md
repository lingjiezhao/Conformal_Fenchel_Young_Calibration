# Release verification (2026-12-07)

The released input package was checked with Python 3.12.7 and the pinned dependencies.

- The complete revised replay generated Tables 1–15 (17 CSVs including Table 11 panels), Figures 3–4, and the diagnostic summaries. The additional Simplex regret-ellipsoid and global-ellipsoid rows are included.
- Recomputed ablations recover 423 LP movements, 838/840 capped-QP bound releases, and 95.06% boundary-example coverage. The exact QP geometry recovers 43 single-region and 957 crossing sets, with positive gain in 919 crossing cases.
- Independently evaluated portfolio policies reproduce the native and common-objective main-table values, including KNN. The slack identity recovers 68.63947588% mean tightening and the 950/1000 regret-certificate coverage count.
- Recomputed bias accounting recovers 1,000 positive conditional gains, 921 positive realized gains, and 99.62182392% of bias benefit from assets 3 and 7. Coverage replay finds 57 outcomes outside the score set but inside the tighter regret bound.
- Solver checks reran index 0 for L2, ellipsoid, KNN, Box and nominal pricing and met their stated tolerances. A separate L2 index-0 solve starting from PTO and lower bound zero also reached the 1e-6 target. This release check did not rerun all 1,000 global optimizations; the full command is supplied.
- All twelve equal-center Solar controls reproduced the half-upgrade allocation. The observed maximum center-contrast/radius ratio is 0.00961430213 and maximum FY–L2 distance is 0.00555290872.
- A clean source ZIP containing no `.git`, generated outputs, fitted pickles or research checkout was extracted separately; the complete replay passed there as well.
- The existing seven Solar optimization tests passed. The two generated figures were rendered and visually inspected.

The frozen bounds and solver-error records preserve the original experiments. Time-limited optimization can produce different fresh trajectories, timings and policies. Generated outputs are intentionally excluded from the repository and source archive.
