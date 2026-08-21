# Handoff Document

**Date:** 2026-08-19

## Reminder
*REMINDER: Always follow the rules specified in the user's global rules section, particularly regarding the Task Completion Protocol, updating Handoff documents, and explicitly waiting for user feedback and confirmation on implementation plans.*

## Completed Work
- **Phase 1-3:** Refactored `mqtools/generation/` and `mqtools/nilpotent_orbits/` to include comprehensive Google-style docstrings and clear `__all__` exports in their respective `__init__.py` files.
- **Phase 4:**
  - Migrated `mqtools/hilbert_series/nilpotent_orbits.py` to a new `mqtools/hall_littlewood_series/` module, structured for future integration of Hall-Littlewood polynomial techniques.
  - Documented `hilbert_series/branches/coulomb.py` and `hilbert_series/branches/higgs.py` with docstrings explaining Numba optimizations and dynamic programming logic.
  - Documented `hilbert_series/utils/plethystics.py` and its initialized package `__init__.py`.
  - Documented Lie algebra representations and group theory utilities in `hilbert_series/algebra/`.
  - Exported main tools cleanly in `hilbert_series/__init__.py`.
- **Phase 5:** 
  - Added module and class docstrings to `ml/model.py`, `ml/dataset.py`, `ml/train.py`, `ml/inference.py`, and `ml/demo_inference.py`.
  - Documented the `GenerativeGIN` and `QuiverDataset` architecture.
- **Phase 6 (Performance Debugging & Optimization):**
  - Identified that the script hanging during `compute_e6.py` was strictly due to the symbolic Plethystic Logarithm (`PL`) calls in `mqtools/hilbert_series/utils/plethystics.py`, which caused SymPy execution blocking. Bypassing the PL allows the core Numba DP sum to run successfully.
  - Verified mathematically and computationally that the **Twisted Sector** of a quiver evaluates drastically faster than the Unwreathed Sector due to symmetry folding restricting the physical state space. (Twisted sector for E6 max_flux=3 finished in 1.45s vs Unwreathed > 15m).
  - Clarified that the `Wreathed HS` wrapper function mathematically evaluates the `Identity` element (Unwreathed) *and* the `Twisted` element, which is why the wrapper function's total time strictly exceeds the Unwreathed time.
- **Phase 7 (Orthosymplectic Quivers & Plotting):** (2026-08-21)
  - Updated `QuiverNode` to handle orthosymplectic algebras (`SO`, `USp`) and their parities (`epsilon`).
  - Implemented the correct Coulomb branch ($\dim_{\mathbb{H}} \mathcal{C}$) and Higgs branch ($\dim_{\mathbb{H}} \mathcal{H}$) formulas for orthosymplectic quivers. Added check for global Witten anomaly in $\dim_{\mathbb{H}} \mathcal{H}$.
  - Adapted topological checks (`is_star_shaped`, `find_center_node`, `is_scaled_affine`) to be aware of the orthosymplectic physical dimensions (`N` property).
  - Updated `mqtools/plotting.py` conventions: shapes (circles for gauge, squares for flavor) and colors (light blue `U`, blue `USp`, red `SO`) and labels (displaying $N$ instead of rank).
  - Completed rigorous verification and fixing of the `docs/mqtools_quiver.md` documentation file, outputting accurate dual plots. **Note: All other documentation files still need to be verified and fixed.**

## Current Project State
The codebase can correctly compute Wreathed Hilbert Series using the Dynamic Programming (DP) state space in Numba. However, large unrefined state spaces (like Unwreathed E6 with max_flux 3) scale poorly due to physical rank combinatorics (node rank 6 requires `84` states alone). We have identified an incredibly powerful optimization strategy: Recursive Subgraph DP.

## Pending Blockers
- The `PL` function logic still hangs and requires debugging to enforce correct `PolySeries` usage instead of falling back to symbolic `SymPy` algebra.
- **Documentation discrepancies:** The auto-generated docs (e.g. `mqtools_diagrams.md`, `mqtools_generation.md`) have not yet been rigorously verified and adapted to the new orthosymplectic plotting and topology changes like `mqtools_quiver.md` was.

## Explicit Next Steps
1. **Verify and Fix Remaining Documentation:** Apply the same rigorous verification script (`fix_quiver_docs.py`) or equivalent logic to all other documentation markdown files to ensure their outputs and plots match the new orthosymplectic updates.
2. **Update `get_generating_partitions`:** The function in `mqtools/analysis.py` needs to be rewritten to correctly handle B, C, D partition construction rules from `t_rho_sigma.py` instead of assuming simple rank differences (A-type).
3. **Implement Recursive Subgraph DP:** Automate graph splitting at pivotal nodes (cut vertices) using `networkx.articulation_points`. Isolate symmetric subquivers ("tails"), compute the DP table for one representative subquiver parameterized by the cut vertex fluxes, and raise the resulting polynomial to the power of identical branches. This will reduce compute time for symmetric unrefined calculations (like E6) from tens of minutes to milliseconds.
4. **Debug PL logic:** Investigate why `SymPy` type coercion overrides the `PolySeries` optimizations in `plethystics.py`.
