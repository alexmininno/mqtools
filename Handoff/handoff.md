# Antigravity Handoff

**Reminder: Always follow the rules in this file and in the user's global configuration.**

## 2026-08-25: Wreathed Coulomb Branch Debugging and Database Generation

### Completed Work
- Investigated and fixed a mathematical crash in the generation of wreathed databases (`C_trinion`, `D_trinion`). The code was previously crashing with the error `HS list must start with 1 (the constant term), got w + 1`.
- **Bug 1 (Missing `half_integer` argument):** Fixed `_evaluate_hs_twisted_element` in `coulomb_sub.py`. When delegating to the base function `_evaluate_hs_coulomb` for the identity element, the `half_integer` argument was being dropped, causing the half-integer sector to mistakenly compute integer fluxes (yielding a minimal dimension of 0).
- **Bug 2 (USp orthosymplectic trigger):** Restored the `USp` check in `has_ortho` inside `_average_twisted_hs` after confirming its physics definition in the codebase framework.
- **Bug 3 (Refined DP Gauge Fixing):** Fixed the bug in `coulomb_sub.py` where Refined HS lost its constant term. The `gauge_fix` (subtraction of $1 - t^2$) was incorrectly being applied *inside* the branch evaluation for Refined HS. It is now applied at the very end (after branches are merged), matching the Unrefined logic. D5 test now correctly produces `45*t + 1` for Refined HS.
- **Bug 4 (Refined Wreathed Fugacities):** Fixed fugacity identification in `_average_twisted_hs`. Previously, $z_i$ fugacities were mapped according to each group element's disjoint cycles in isolation, leaving 5 uncollapsed fugacities. Now, fugacities are mapped using the `global_wreathing_group` orbits *after* summing over all elements, ensuring the final Refined HS has the correct reduced number of variables (e.g., 2 variables for an Order 8 $D_5$ subgroup) without breaking the gauge-fixing sequence.
- Validated all 16 subgroups of Affine D5 and E6 using `scratch/test_all_wreathings.py`, obtaining 0 mismatches between `Unrefined` and `Refined(z=1)`.
- Investigated the origin of fractional coefficients (e.g., $1/2, 1/8$) in the refined generating functions. Confirmed they strictly arise from the refined integration over the continuous gauge group (vector multiplet Haar measure) combined with the discrete outer automorphism averaging ($1/|G|$). Evaluated the fully unrefined measure ($z_i=1$) and proved all fractions exactly cancel to yield the verified integer Wreathed Coulomb Branch series.

### Current Project State
- `coulomb_sub.py` is fully functional and gracefully handles wreathed Coulomb branch evaluations for A, C, and D type trinions without mathematical crashes.
- The wreathed database generator scripts (`generate_star_wreathed_db.py`, etc.) properly parse symmetric components and extract cyclic/permutation subgroups.
- The Refined wreathed series successfully folds global symmetries according to permutation orbits, retaining explicit dependence on Laurent polynomial variables.

### Pending Blockers
- **Theoretical/Physics:** The final Refined polynomial still contains fractional coefficients for some folded representations (e.g., $1/(8z_0)$). This implies the need for a change of basis (redefining fugacities, such as setting one fugacity to the inverse of another) into the correct Cartan basis of the folded Lie algebra to extract integer-multiplicity representation characters. This is a known next step but doesn't block the automated computational flow.

### Explicit Next Steps
- Research and implement the correct theoretical redefinition of fugacities for the folded algebra representations to eliminate fractional coefficients.
- Implement ML-ready dataset exporters (if needed) using the generated JSON files.
- Further optimize the dynamic programming cache in `_average_twisted_hs` if larger quivers are run.
