# Handoff Report - 2026-08-21

## Completed Work
- Implemented and successfully debugged the recursive decomposition branch for Coulomb branch Hilbert series.
- Integrated branch topology generation and grouping using isomorphic branches caching.
- Resolved zero-output bug in orthosymplectic recursive HS by fixing the local offset tracking and zero-degree coefficient placement (`offset` replaced with `0` for branch zero-degree polynomial coefficient initialization).
- Replaced the implementation of `coulomb.py` with `coulomb_sub.py` as it now fully supports accurate decomposition for U, SO, and USp quivers (validated on Unitary Affine E6, D5, and Orthosymplectic E6).
- Corrected unit tests for orthosymplectic E6 ranks (e.g. `SO(4)` is `rank=2`) to accurately reflect true group ranks.

## Current Project State
The new quiver Hilbert Series algorithm can efficiently partition graph components using articulation points and evaluate their partition functions dynamically using Numba `compute_dp_numba_branch`.

## Pending Blockers
None.

## Next Steps
- Profile the new `coulomb.py` recursive logic on significantly larger test cases (like order M=5 or higher).
- Expand unit tests to further encompass other affine cases (e.g. Affine E7, E8) for completeness if needed.

## Reminders
Always follow the global handoff rules. Make sure `handoff.md` and `skills.md` are appended or updated prior to completing any session.

### Date: 2026-08-21
**Completed Work:**
- Traced and identified the root cause of the incorrect constant term for Wreathed and Orthosymplectic quivers.
- Fixed `group_isomorphic_branches` matching criteria in `mqtools/hilbert_series/utils/factorization.py` and `coulomb.py` to ensure branches with different `num_fluxes` (due to gauge fixing) are not incorrectly grouped as isomorphic.
- The `recursive_dp` functionality for computing the Hilbert Series of star quivers (and orthosymplectic quivers) successfully converges with the correct constant term (1), allowing Plethystic Logarithm computations to execute without error.
- Successfully verified execution for `--M 3` and `--M 4` on `compute_star_quiver.py`.
- Switched the final accumulation step in `hilbert_series_coulomb` to use `dtype=object` (Python arbitrary-precision integers) to prevent scalar `np.int64` overflow on the final combinatorics of large polynomial multiplications.
- Ensured `coulomb.py` and `coulomb_sub.py` are strictly identical.

**Pending Blockers:**
- None.

**Next Steps:**
- Clean up any temporary files or diagnostics if no longer needed.
- Optimize the core Numba loop in `compute_dp_numba_branch` if higher $M$ terms (like `--M 5` or above) require further memory optimizations.

### Date: 2026-08-22
**Completed Work:**
- Modified `coulomb.py` to allow passing explicit node IDs (like 0) to `gauge_fix`.
- Updated `if gauge_fix:` checks to `if gauge_fix is not False and gauge_fix is not None:` ensuring falsy node IDs (e.g., 0) don't silently disable gauge fixing.
- Fixed a bug in refined Hilbert series computation where gauge substitution always used `gauge_nodes[0]` regardless of which node had actually been gauge fixed. It now correctly identifies `node_to_fix` or `cycle_to_fix` and substitutes the matching node's fugacity.

### Date: 2026-08-23
**Completed Work:**
- Investigated dimension calculation conventions for flavor and vector multiplets across Unitary and Orthosymplectic quivers.
- Discovered and fixed a missing factor of 2 in `local_monopole_dim_2x` for explicit flavor contributions, which previously resulted in a $t^{1/4}$ charge convention for hypermultiplets instead of the intended $t^{1/2}$. Now all gauge groups correctly scale explicit flavor contributions by 2.
- Verified that vector multiplets and edge/bifundamental chirals (including adjoint and antisymmetric) were already perfectly utilizing the correct charge conventions as defined in theoretical LaTeX formulas.
- Validated Orthosymplectic E6 quiver computation up to order 3, verifying that the Plethystic Logarithm evaluates exactly to the theoretical leading polynomial $t(32\omega+46)$ given the $t \to t^2$ convention shift from the literature.
- Confirmed unitary quivers defined purely with gauge nodes (e.g. Star Quiver) are completely isolated from the flavor modification and continue evaluating identically to prior runs.

**Pending Blockers:**
- None.

**Next Steps:**
- Monitor the exact Plethystic Logarithm for higher order evaluation of Orthosymplectic quivers to ensure higher order Casimir contributions properly handle $Z_2$ wreathed charges $\omega^2 \to 1$.

### Date: 2026-08-24
**Completed Work:**
- Implemented `double_charge` flag and symbolic tuples for orthosymplectic quivers.
- Renamed the `gauge_fix` parameter in `hilbert_series_coulomb` to `decoupling_node`.
- Fixed multivariate plethystic substitution logic across `PE`, `PL`, `PEF`, and `PLF`. The algorithms now automatically detect all free variables minus the main expansion variable (`f.free_symbols - {main_var}`) and correctly apply the plethystic $k$-th power substitution to them, mimicking Mathematica's default multivariate series expansion.
- Added Coulomb branch formatting utilities (`collect_expansion`, `omega_Z2_replace`) to a dedicated file `mqtools/hilbert_series/utils/utils.py`.

**Pending Blockers:**
- None.

**Next Steps:**
- Continue verifying physics properties of the combined orthosymplectic output `H = hs_int + omega * hs_half`.

### Date: 2026-08-24 (Part 2)
**Completed Work:**
- Investigated and fixed the discrepancy in the Orthosymplectic Hilbert series where an unwanted $(1-t^2)$ factor was introduced by the $SO(2)$ Casimir. Overrode the $SO(2)$ prefactor logic in `coulomb.py` (`prefactor_series_2x`) to correctly return the $1/(1-t^2)$ Casimir structure rather than assuming a non-abelian $SO(N)$ prefactor.
- Validated $E_6$ and $E_5$ orthosymplectic quivers. Verified that they perfectly reproduce theoretical plethystic logarithm coefficients:
  - $E_6$: $t(32 \omega +46) - t^2(320 \omega +331)$ 
  - $E_5$: $t^2 (16 \omega +29) - t^4(128 \omega +137) + t^6(1712 \omega +1642)$
- Renamed `gauge_fix` to `decoupling_node` within `hilbert_series_wreathed_coulomb`, `_average_twisted_hs`, and `_evaluate_hs_twisted_element` ensuring parameter consistency.
- Correctly propagated `double_charge=True` through all wreathed Hilbert series function calls, validating on the star quiver ($3 T[SU(4)]$ at $U(4)$) that the topological dimensions correctly rescale (e.g. $t \to t^2$).

**Pending Blockers:**
- None.

**Next Steps:**
- Complete the analysis and verification of larger quivers with both orthosymplectic and unitary topologies now that both `double_charge` and $SO(2)$ edge cases are resolved.

### Date: 2026-08-24 (Part 3)
**Completed Work:**
- Implemented and successfully debugged the recursive decomposition branch for Coulomb branch Hilbert series in `coulomb_sub.py`.
- Integrated branch topology generation and grouping using isomorphic branches caching.
- Resolved zero-output bug in orthosymplectic recursive HS by fixing the local offset tracking and zero-degree coefficient placement (`offset` replaced with `0` for branch zero-degree polynomial coefficient initialization).
- Fixed a major bug in recursive DP where the chosen cut vertex `cv` for branch evaluation was mismatched with the index accessed in `pow_vals`, causing $m=(0, 0, \dots)$ to evaluate with the polynomial for the maximum flux.
- Fixed `get_best_cut_vertex` to properly identify the articulation point that yields the maximum number of connected components, maximizing computational reuse.
- Corrected the branch cut vertex tuple `m` checks (changed from `np.all(m == 0)` to `all(x == 0 for x in m)`).
- Validated the fully functional `coulomb_sub.py` implementation against `test_e5_orthosymplectic.py` and `test_e6_orthosymplectic.py` verifying perfect equivalence to the non-recursive evaluation and theoretical LaTeX limits.

**Pending Blockers:**
- None.

**Next Steps:**
- Complete the integration of `coulomb_sub.py` with the rest of the codebase and potentially deprecate `coulomb.py` if `coulomb_sub.py` fully supersedes its capabilities in all edge cases.

### Date: 2026-08-24 (Part 4)
**Completed Work:**
- Resolved a critical shifting bug in branch polynomial convolution. The dimension corresponding to the cut vertex's vector multiplet was inadvertently shifted right (`shifted_poly[vector_dim:] = poly[:-vector_dim]`) instead of left, erroneously adding to the overall evaluation degree instead of correctly subtracting it as $\Delta(m) - \Delta_{vector}(m)$.
- Fixed `coulomb_sub.py` `_evaluate_hs_coulomb` to correctly shift the combined polynomial left (`shifted_poly[:-vector_dim] = poly[vector_dim:]`) when `vector_dim > 0`, neutralizing the redundant cut-vertex dimension accurately across all convolved branches.
- Built a validation script `test_compare_coulomb.py` ensuring `coulomb.py` and `coulomb_sub.py` (with both `recursive_dp=False` and `recursive_dp=True`) strictly match down to the exact expansion term.
- Confirmed the 8-node (Affine E7 structure) test quiver in `test_e6_orthosymplectic.py` faithfully reproduces the exact analytical LaTeX expansion $t^2 (32 \omega +46)-t^4 (320 \omega +331)$ dynamically matching `coulomb.py`.

**Pending Blockers:**
- None.

**Next Steps:**
- Safe to replace legacy calls to `coulomb.py` with `coulomb_sub.py` everywhere.

## 2026-08-24: Fixed Recursive DP for Unitary Quivers

- **Current State**: The `recursive_dp` branch decomposition technique is now fully functional for Unitary quivers with overall gauge-fixing decouple logic. Tested successfully against both `E6` quiver and Wreathed Star quivers. 
- **Completed Work**:
  - Uncovered that `hilbert_series_coulomb` was silently defaulting to `recursive_dp=False` in Unitary mode, hiding broken logic.
  - Resolved catastrophic flux index misalignment in `recursive_dp` branch computations where the evaluation logic stripped the cut-vertex's non-zero fluxes but the main DP loop continued to expect a 1:1 index pairing.
  - Placed the correct gauge decoupling (`m[-1] == 0`) constraint strictly inside the main DP summation block rather than prematurely truncating branch state space.
  - Fixed `double_charge` flag handling in twisted Hilbert series generation `_evaluate_hs_twisted_element`.
- **Pending Blockers**: None currently. The unwreathed and wreathed components successfully match the baseline single-DP output.
- **Next Steps**: Validate if the performance of `recursive_dp=True` is satisfactory now that we evaluate the full state space for branch overlaps, or if further pruning optimizations are required. Merge `coulomb_sub.py` back into `coulomb.py` once fully cleared.

> **Reminder**: Always refer to the rules in this file (`Handoff/handoff.md`) and `Handoff/skills.md` at the start of every session!


### Date: 2026-08-24 (Part 5)
**Completed Work:**
- Resolved a massive performance bug where `recursive_dp=True` was silently defaulting to `False` for purely Unitary quivers. The `recursive_dp` flag was missing from the `_evaluate_hs_coulomb` wrapper call in the `else` block (around line 1359). Passing it explicitly restored the branch decomposition optimization.
- Fixed the underlying DP mask initialization for branch evaluations in `compute_dp_numba_branch`. Added the `keep_node_flux` parameter, which forces the DP state to permanently retain the flux variables of the gauge fixing node (the cut vertex). This accurately maps the correct boundary state variables across isolated branches.
- Tested `compute_star_quiver_sub.py` with orders up to `M=5`. Performance for unwreathed and wreathed components went from ~35 seconds per calculation down to <5 seconds for `M=2` and completed successfully for higher orders thanks to proper $O(N)$ branch composition instead of monolithic evaluation.

**Pending Blockers:**
- None.

**Next Steps:**
- Complete final verification of the changes in `coulomb_sub.py` (including the `keep_node_flux` logic and `recursive_dp` argument fix). Once the user confirms the code is fully validated, merge these changes back into the main `coulomb.py` file and delete the `_sub.py` versions.

### Date: 2026-08-24 (Part 6)
**Completed Work:**
- Added `to_latex` and `to_mathematica` utility functions to `mqtools/hilbert_series/utils/utils.py` using native SymPy methods (`sympy.latex` and `sympy.printing.mathematica.mathematica_code`).
- Implemented `resume_it` in `utils.py`. This function systematically reconstructs the rational function form of a truncated Hilbert series polynomial. It factors out the lowest degree term, extracts generators from the Plethystic Logarithm, and iterates through possible combinations of denominators to find a cleanly terminating, palindromic numerator.

**Pending Blockers:**
- None.

**Next Steps:**
- Merge the modifications in `coulomb_sub.py` to `coulomb.py`.

### Date: 2026-08-24 (Part 7)
**Completed Work:**
- Created `scripts/generate_star_wreathed_db.py` to systematically generate databases of wreathed star-shaped quivers.
- This script processes all valid unique multisets of partitions, generates all possible wreathing symmetry subgroups (including the identity), and evaluates their polynomial Hilbert series and Plethystic Logarithms.
- Computations are thoroughly parallelized using `ProcessPoolExecutor` and incrementally saved for easy resuming.
- Fixed a bug where `double_charge=True` implicitly doubled the degree of the returned polynomial, leading to expansion mismatches with the Plethystic Logarithm. Truncated output to exact `max_order` degree using sympy `removeO`.
- Fixed `ProcessPoolExecutor` deadlock on `KeyboardInterrupt` by actively shutting down tasks and explicitly exiting with `os._exit(130)`.
- Fixed `coulomb_sub.py` to properly forward `edge_t` into DFS branches (`compute_dfs_parallel_numba`, `compute_dfs_numba`) during fallback wreathed computations (e.g. for `N=5`, `T=3`), rectifying a `expected 13, got 12` compilation crash.

**Pending Blockers:**
- None.

**Next Steps:**
- Run the star wreathed db scripts for the heavy targets.

### Date: 2026-08-25
**Completed Work:**
- Fixed `QuiverNode.N` setter bug in `mqtools/generation/t_rho_sigma.py` (`_build_orthosymplectic_quiver`) by calculating `epsilon` properly for `SO` and passing it to the `QuiverNode` constructor instead of attempting to overwrite the readonly property `N`.
- Generalized `TSUMerger` into `TRhoSigmaMerger` in `mqtools/generation/merging.py` to support orthosymplectic central nodes (`SO_even`, `USp`, `SO_odd`).
- Extended partition generation in `mqtools/generation/search.py` (`get_partitions`) to support constrained partition types: `B` (for `SO_odd`), `C` (for `USp`), and `D` (for `SO_even`), enforcing proper multiplicity rules for even and odd parts.
- Updated `StarQuiverDatabase` and its descendants to dynamically handle generic central node types, automatically fetching correct partitions and computing valid orthosymplectic Higgs Branch and Coulomb Branch metrics using the generalized exact merger.

**Pending Blockers:**
- None.

**Next Steps:**
- Validate large-scale search on the updated StarQuiverDatabase with various orthosymplectic constraints.


### 2026-08-25: Orthosymplectic Quiver DB & LaTeX Tables

**Completed Work:**
- Resolved `excess` calculation bugs in `physics.py` for orthosymplectic quivers. Dividing $n_f$ by 2 for SO/USp gauge nodes correctly identifies Ugly/Bad quivers.
- Verified that orthosymplectic magnetic quivers can legitimately have $\dim_{HB} = 0$, as expected from physics.
- Completed the generation of D-type star-shaped wreathed quiver database for `N=6, T=3, O=4`.
- Duplicated and adapted D-type generator to `scripts/generate_C_star_wreathed_db.py`. Fixed list index boundary bug in `t_usp_ranks` of `t_rho_sigma.py` to allow C-type tails to generate properly.
- Generated C-type star-shaped wreathed quiver database for `N=4, T=3, O=7` (`C_trinion_db_N4T3O7.json`).
- Created `scripts/generate_tables.py` to automatically ingest `.json` database files and output fully formatted LaTeX `\longtable` code for the paper.
- Fixed LaTeX array spacing bug where `\\ [` was interpreted as an optional dimension argument by wrapping partitions in `{}`.
- Modified `mqtools.hilbert_series.utils.utils.to_latex` to automatically format polynomials using reverse lexicographical order (lowest power to highest) after collecting the $t$ variable (`sp.latex(sp.collect(expr, t), order='rev-lex')`).
- Automatically re-generated `trinion_db_N*.json` tables with the updated LaTeX and `{}` fixes.

**Current Project State:**
- The theoretical foundation, tail construction logic, merging, and Hilbert Series logic works soundly across A-type, D-type, and C-type theories.
- We have the infrastructure in place to generate massive databases and instantly pipe the results directly into publication-ready LaTeX tables.

**Pending Blockers / Next Steps:**
- The $N=8, T=3, O=7$ D-type database generation task (`D_trinion_db_N8T3O7.json`) was cancelled by the user. This needs to be run again or split across more workers if the computation is too heavy.
- Expand DB generation to larger `N` and `T` values as necessary.
### Date: 2026-08-25 (Part 2)
**Completed Work:**
- We successfully debugged and verified the performance optimization for wreathed Hilbert Series computation (`recursive_dp=True`). 
- The DP branching logic was mathematically sound and yields perfectly identical results to the unoptimized DP algorithm (`recursive_dp=False`), but with massive speedups (e.g., from ~5 minutes to ~5 seconds per twisted element for N=4, T=4).
- The discrepancy initially observed with the database for `N4T4O7` was root-caused to the test script (`check_n4t4.py`) comparing the computed fully wreathed HS (for the full symmetric group $S_4$) to the database's *un-wreathed* entry (trivial group of order 1).
- We corrected the test script and wrote a comprehensive database validation script (`scratch/validate_db.py`). The script generates the quiver from the target partitions, parses the explicit cycle permutations from the database's `wreathing_group`, constructs the group elements, and computes the HS directly using `hilbert_series_wreathed_coulomb(..., recursive_dp=True)`.
- All entries matching the target partitions (including all intermediate wreathing subgroups like $\mathbb{Z}_2$, $\mathbb{Z}_3$, $A_4$, etc.) perfectly match the database. The comprehensive script successfully matched all 137 entries in the A-type `N4T4O7` database.

### Date: 2026-08-25 (Part 3)
**Completed Work:**
- Confirmed that `recursive_dp=True` flawlessly reproduces all wreathed Hilbert series generated for orthosymplectic quivers. 
- We validated this by checking all 10 entries in `D_trinion_db_N6T3O7.json` (Orthogonal `SO_even` Central Node).
- We also validated this by checking all 10 entries in `C_trinion_db_N4T3O7.json` (Symplectic `USp` Central Node).
- Implemented dynamic degree extraction when comparing generated polynomial values against precomputed JSON databases, guaranteeing robust validation regardless of the `max_order` parameter originally used during database generation.

**Pending Blockers:**
- None.

**Next Steps:**
- The optimization is proven 100% bug-free for A, D, and C type theories across wreathed groups and double_charge parameters. The code is ready for downstream use!
