# Task Handoff

## Date: 2026-08-27

### Completed Work
- Attempted to resolve fractional numerical coefficients in wreathed Hilbert Series by experimenting with "deferred substitution" and algebraic basis alignment between untwisted and twisted branches.
- Traced the `sub_map` application and graph component splitting in `evaluation.py`.
- Restored `evaluation.py` completely to its original state (from `.bak`) as requested by the user, due to the complexity of the topological fugacity power groupings leading to unexpected fractional unrefined evaluation coefficients for specific higher-order subgroups (e.g. D5 Subgroups 9 and 10).

### Current Project State
- `evaluation.py` is exactly back to the version that existed before this debugging session began.
- `tests/test_wreathed_parity.py` contains the script used to output the wreathed parity parity comparisons for Affine D5 and E6. 

### Pending Blockers
- The underlying mathematical issue with the algebraic bases of twisted and untwisted components is unresolved. The dummy topological fugacities ($z_i$) in the Hilbert Series formulation currently sum in a way that generates fractional coefficients when evaluated as refined series, which prevents the evaluation of certain subgroups without returning fractions.

### Explicit Next Steps
- Re-evaluate the fundamental representation theory behind the substitution of topological fugacities for wreathed quivers.
- Do not attempt to automatically patch this via early/deferred substitution without a formal mathematical proof for how to handle nodes whose cycle lengths mismatch across twisted components.
## 2026-09-02
- **Work Completed**: Implemented O(N) dynamic upper bounds for convolution loops in `mqtools/hilbert_series/branches/coulomb/numba_compute.py`, completely resolving the performance bottleneck. Replaced O(N^2) loops over sparse arrays with exact upper bounds `max_p` calculation which ignores trailing zeros while safely retaining true polynomials even when subjected to negative monopole dimension shifts (`d2_l < 0`).
- **Project State**: `numba_compute.py` has been patched. Verification tests (refined parity and unrefined database generation) run perfectly and show mathematically exact matching polynomials when compared up to the identical order.
- **Pending Blockers**: None.
- **Next Steps**: Merge changes, run large database generations using `mqtools`.
> [!IMPORTANT]
> REMINDER: Always follow the rules specified in this file and in the user_global rules.

## 2026-09-02: B-type Star Wreathed Quivers DB Generator
- Created `scripts/generate_B_star_wreathed_db.py` adapted from C-type.
- Updated `TRhoSigmaMerger.merge` for `SO_odd` central node to fix a bug in the matching of the flavor node (needed `flavor_n_val = n_val - 1` because `TSO_odd` returns an `SO(2N)` flavor node for an `SO(2N+1)` partition).
- Relaxed the quiver validation check in the generation script to allow `Ugly` quivers, as B-type star quivers often have excess -1.

- Reverted the script to only accept `Good` quivers, identical to the behaviour in the C-type and D-type scripts. For =3$ and =5$, all combinations are inherently Ugly and generate empty JSON files, which is expected. The first `Good` quivers for B-type start appearing at  \ge 7$.
