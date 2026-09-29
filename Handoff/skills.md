# Skills Document
**Date:** 2026-09-29

## 2026-09-29 - Higgs Branch Refactoring & Orthosymplectic Quivers
- **Procedural Logic**: Developed dynamic algebraic resolution for Higgs branch computations, eliminating rigid checks against unitary representations. Adopted root space integrations natively.
- Refactored monolithic logic blocks from `higgs.py` into distinct functional layers (`core.py`, `evaluation.py`, `utils.py`) mimicking the established pattern from `coulomb.py`. 
- Resolved gauge parameters (`N`, `algebra`, `epsilon`) dynamically per quiver node using the `QuiverNode` abstraction rather than assuming global variables or dict lookups.
- Successfully extended `haar_measure` natively into the `mqtools.hilbert_series.algebra.characters` engine to generate accurate measure integrals and fugacities for USp and SO gauge groups, resolving previously rigid implementations.
