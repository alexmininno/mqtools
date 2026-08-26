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
