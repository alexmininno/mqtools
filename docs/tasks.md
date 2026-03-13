# Project Tasks

## Past Tasks (Completed)

- [x] **Refactoring**: Transformed `QuiverScan.ipynb` into a structured Python package `mqtools`.
- [x] **Core Structures**: Implemented `Quiver` and `QuiverNode` classes using `networkx`.
- [x] **TSU Generation**: Implemented `TSU(rho)` and helper functions (`tsu_ranks`, `dual_partition`) to generate $T[SU(N)]$ quivers.
- [x] **Merging**: Implemented `TSUMerger` to gauge multiple $T[SU(N)]$ quivers together.
- [x] **Database**: Created `StarQuiverDatabase` for iterating over "Good" star-shaped quivers.
- [x] **Specialized Databases**: Implemented `E8QuiverDatabase` and `E7QuiverDatabase`.
- [x] **Affine Dynkin Databases**: Added `AffineDynkinQuivers` supporting all series (A, B, C, D, E, F, G).
- [x] **Uniqueness Filtering**: Implemented graph hashing to provide mathematically distinct quiver sets.
- [x] **Deformation Logic**: Finalized `QuiverDeformer` and `QuiverSubtraction` with recursion and multipliers.
- [x] **Code Polish**: Cleaned up repository, removed temporary scripts, and standardized imports.
- [x] **Environment**: Created `setup_env.sh` and `requirements.txt` for reproducible builds.
- [x] **Documentation**: Updated `README.md` and `docs/` with refined Higgs Brach and Character Identification APIs.
- [x] **Higgs Branch Optimization**: Implemented `higgs_fast.py` with $SU(2)$ flavor enhancement ($SO(2N_f)$ scaling).
- [x] **Character Identification**: Added automated Lie Algebra mapping and Weyl character decomposition logic.

## Future Tasks

- [ ] **Testing**: Create a formal testing suite with `pytest` (replacing ad-hoc notebooks).
- [ ] **Analysis**: Add more analysis tools for "Bad" or "Ugly" quivers.
- [ ] **Optimization**: Optimize partition generation or filtering for very large $N$.
