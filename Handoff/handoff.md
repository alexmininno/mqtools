# Antigravity Handoff

**Reminder: Always follow the rules in this file and in the user's global configuration.**

## 2026-08-25: Wreathed Coulomb Branch Debugging and Database Generation

### Completed Work
- Investigated and fixed a mathematical crash in the generation of wreathed databases (`C_trinion`, `D_trinion`). The code was previously crashing with the error `HS list must start with 1 (the constant term), got w + 1`.
- **Bug 1 (Missing `half_integer` argument):** Fixed `_evaluate_hs_twisted_element` in `coulomb_sub.py`. When delegating to the base function `_evaluate_hs_coulomb` for the identity element, the `half_integer` argument was being dropped, causing the half-integer sector to mistakenly compute integer fluxes (yielding a minimal dimension of 0).
- **Bug 2 (USp orthosymplectic trigger):** Restored the `USp` check in `has_ortho` inside `_average_twisted_hs` after confirming its physics definition in the codebase framework.
- **Bug 3 (Refined DP Gauge Fixing):** Fixed the bug in `coulomb_sub.py` where Refined HS lost its constant term. The `gauge_fix` (subtraction of $1 - t^2$) was incorrectly being applied *inside* the branch evaluation for Refined HS. It is now applied at the very end (after branches are merged), matching the Unrefined logic. D5 test now correctly produces `45*t + 1` for Refined HS.
- Wrote validation scripts (`compare_json2.py`) to systematically verify database parity.
- Confirmed that the newly generated databases (`test_C_trinion_db_N4T3O7.json`, `test_D_trinion_db_N6T3O7.json`, `test_trinion_db_N4T3O7.json`) are a 100% mathematical and structural match with the original databases. The only acceptable diff is the `wreathing_group` node indices due to non-deterministic node ID numbering inside `networkx`. All subgroups are correctly computed and explicitly stored.

### Current Project State
- `coulomb_sub.py` is fully functional and gracefully handles wreathed Coulomb branch evaluations for A, C, and D type trinions without mathematical crashes.
- The wreathed database generator scripts (`generate_star_wreathed_db.py`, etc.) properly parse symmetric components and extract cyclic/permutation subgroups.

### Pending Blockers
- None at this time. The debugging of the wreathed Hilbert series has successfully concluded.

### Explicit Next Steps
- Implement ML-ready dataset exporters (if needed) using the generated JSON files.
- Further optimize the dynamic programming cache in `_average_twisted_hs` if larger quivers are run.
