# Handoff Documentation

**Date:** 2026-08-26
**Agent:** Antigravity

## Completed Work
- **Code Refactoring:** Successfully split the monolithic `mqtools/hilbert_series/branches/coulomb_sub.py` (which was nearly 4000 lines long) into a robust submodule directory: `mqtools/hilbert_series/branches/coulomb/`.
- **Cleanup Phase:**
  - Removed the legacy monolith `coulomb.py` and the transitional `coulomb_sub_backup.py`.
  - Renamed the proxy file `coulomb_sub.py` to `coulomb.py` to serve as the new canonical entry point for the module.
  - Updated import paths in all relevant tests and database generator scripts to point to `coulomb`.
- **Bug Fixes:**
  - Resolved `Numba` type-inference issues that appeared due to broken scoping after the split.
  - Fixed an undefined variable bug (`keep_node_flux` under `is_branch_eval=True`) in the parallel dynamic programming routines.
  - Purged conflicting local cyclic imports inside functions in `evaluation.py` that caused `cannot access local variable` errors.
- **Verification:** Ran `tests/test_wreathed_parity.py` against both integer and half-integer flux sectors (up to Affine E6 subgroups) at order 1 and verified that the Hilbert series output matches successfully.
  - **Database Generators:** Verified that the generation scripts `scripts/generate_star_wreathed_db.py`, `scripts/generate_D_star_wreathed_db.py`, and `scripts/generate_C_star_wreathed_db.py` work cleanly and output the JSON databases for N=4, T=3 up to order=4.

---

**Date:** 2026-08-26 (Later session)
**Agent:** Antigravity

## Completed Work
- **Database Scripts Revamp:** Substantially modified the A, D, and C star wreathed generation scripts (`scripts/generate_star_wreathed_db.py`, `scripts/generate_D_star_wreathed_db.py`, `scripts/generate_C_star_wreathed_db.py`).
  - Added support for running multiple parameters at once by accepting lists for `--N` and `--T` using `nargs='+'`.
  - Modified the naming convention to generate dynamic separate files per combination: e.g. `[A/D/C]_star_N{n}_T{t}_O{2*order-1}.json`.
  - Added a `--refine` flag which triggers the computation of a refined Hilbert Series and Plethystic Logarithm (`hs_refined`, `pl_refined`).
  - Implemented proper `Ctrl+C` handling to forcefully kill workers without hanging the console.
  - Replaced the resuming logic so the output database is strictly regenerated on each run.
  - Added JSON result sorting by: Largest Coulomb branch, lexicographical partitioning, and wreathing group order.

## Current Project State
The Wreathed Coulomb branch evaluation logic is now maintainable, correctly modularized, fully linted (black/ruff), and functionally identical to the legacy monolith. All transitional and backup files have been cleaned up. The database generation scripts are updated to process combinations of parameters efficiently and cleanly handle graceful shutdowns.

## Pending Blockers
None currently.

## Next Steps
- Run the modified database generation scripts in the `mqtools` conda environment with large workloads to populate the `databases/` output.

---
> **Reminder**: Always refer to the user rules specified in this handoff folder and verify code meticulously through AST or diff generation before finalizing large structural changes.

## Date: 2026-08-26
### Completed Work
- **Performance Optimization**: Resolved a major memory leak in the `hilbert_series_wreathed_coulomb` function (specifically when `refined=True`). The memory footprint during accumulation spiked to over 16GB due to SymPy abstract syntax tree (AST) bloat. This was fixed by refactoring polynomial accumulation in `_average_twisted_hs` and `_evaluate_hs_twisted_element` (within `mqtools/hilbert_series/branches/coulomb/evaluation.py`) to use Python `collections.defaultdict`. SymPy is now strictly used for the final formatting and evaluation, resulting in memory staying consistently below ~150MB.
- **Testing**: Confirmed mathematical parity between the optimized code and the previous unoptimized output using `tests/test_wreathed_parity.py` and comparing it against `tests/wreathed_refined_results.md`.
- **Linting**: Removed redundant local `import sympy as sp` to be compliant with standard linter tools (Ruff/Flake8) (Rule `F811`).
- **Validation**: Re-ran the database generation script (`generate_star_wreathed_db.py` up to N=5) and verified that the execution is fast and has a low memory footprint.

### Current Project State
The repository `mqtools` is capable of generating Wreathed Coulomb Branch Hilbert Series accurately and within standard workstation memory limits, avoiding Out-Of-Memory (OOM) crashes.

### Pending Blockers
None.

### Explicit Next Steps
- Verify if any other functions rely heavily on looping SymPy object aggregations (for instance, unrefined branches if they get very large) and systematically migrate them to use dictionary-based accumulations if memory issues arise.


## 2026-08-26: Refined Hilbert Series SymPy Optimization

**Completed Work:**
- Investigated the performance bottleneck in `mqtools/hilbert_series/branches/coulomb/evaluation.py` when evaluating the Refined Hilbert Series for wreathed quivers (`--refine`).
- Confirmed the issue was an $O(N^2)$ slowdown caused by rebuilding SymPy expression trees repeatedly in a tight loop: `final_poly += term`.
- Replaced iterative accumulation with a Python list of terms and a single `sp.Add(*terms)` invocation.
- Benchmarked the fix using `tests/test_wreathed_parity.py`. The full evaluation time dropped from hanging indefinitely (40+ minutes) to under 3 minutes total.
- Verified exact output match against `tests/wreathed_refined_results.md`.

**Current Project State:**
- The Coulomb branch Hilbert Series computation for refined topological fugacities is now highly performant and stable.
- Avoided unnecessary, memory-intensive Numba hash table re-implementations since the bottleneck was entirely within SymPy tree construction.
- Created `evaluation.py.bak` as a backup prior to the changes.

**Pending Blockers:**
- None.

**Next Steps:**
- Awaiting user directions on whether other generation scripts (e.g., C-star, D-star) require similar optimizations or feature additions.
