# Skills and Workflows Discovered

## Date: 2026-08-27

### Wreathed Hilbert Series Parity Checking
- Discovered that when computing wreathed Hilbert Series on cyclic permutations, the local topological fugacities within branches scale to the power of the cycle length when substituting the sub-map, leading to severe discrepancies with the overall un-wreathed constraint if early substitution is combined with group averaging.
- A script was used in `tests/test_wreathed_parity.py` to systematically iterate through all generated subgroups of `get_symmetries` and compare the unrefined HS against the refined HS evaluated at `z=1`.

### Constraints
- Never attempt to manually enforce gauge choice constraints (like `apply_fugacity_sub`) differently across `is_branch_eval` disconnected components versus full twisted elements without an exact conformal weight mapping, as it breaks gauge invariance and causes fractional coefficients even in the purely unrefined polynomial sums.
## 2026-09-02
- Discovered and addressed optimization bottleneck in sparse polynomial convolution logic for Hilbert Series using `max_p` dynamic bound.
- The `generate_star_wreathed_db.py` script outputs `O{2*max_order}.json` when `double_charge=True`, so passing `--max_order 5` corresponds to `O10.json`.
- `tests/test_wreathed_parity.py` was generating `t**1` terms for `order=1` correctly, but the previous reference file `wreathed_refined_results.md` had terms up to `t**2` (which correspond to `order=2`).

## 2026-09-02: B-type Star Wreathed Quivers DB Generator
- Natively, orthosymplectic B-type (SO_odd central node) star quivers frequently contain gauge nodes with excess -1, categorizing them as 'Ugly' in the codebase. Generation scripts for B-type quivers must allow `Ugly` quivers, otherwise no results will be computed.

- Note: The previous observation about allowing Ugly quivers has been overridden. The standard behavior of filtering for strictly `Good` quivers applies universally across all classical groups. For B-type quivers, the first `Good` quivers start manifesting at  \ge 7$.
