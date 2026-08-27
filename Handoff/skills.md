# Skills and Workflows Discovered

## Date: 2026-08-27

### Wreathed Hilbert Series Parity Checking
- Discovered that when computing wreathed Hilbert Series on cyclic permutations, the local topological fugacities within branches scale to the power of the cycle length when substituting the sub-map, leading to severe discrepancies with the overall un-wreathed constraint if early substitution is combined with group averaging.
- A script was used in `tests/test_wreathed_parity.py` to systematically iterate through all generated subgroups of `get_symmetries` and compare the unrefined HS against the refined HS evaluated at `z=1`.

### Constraints
- Never attempt to manually enforce gauge choice constraints (like `apply_fugacity_sub`) differently across `is_branch_eval` disconnected components versus full twisted elements without an exact conformal weight mapping, as it breaks gauge invariance and causes fractional coefficients even in the purely unrefined polynomial sums.
