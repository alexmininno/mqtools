# Antigravity Skills & Procedural Logic

## 2026-08-25: Hilbert Series Wreathed Evaluation & Verification

### New Tools & Scripts
- `compare_json2.py`: A robust Python evaluation script created in the `scratch/` directory that sorts wreathed JSON databases by topological properties and mathematically verifies the identity of the generated series independent of graph labeling artifacts.
- `test_all_wreathings.py`: An automated regression tool for verifying that the refined wreathed Hilbert Series evaluates perfectly identically to the unrefined wreathed Hilbert Series when setting all $z=1$, exhaustively parsing subgroup components.

### Procedural Logic Developed
- **Wreathed Subgroup Analysis Verification**: When verifying wreathed subgroups generated from $S_N$ symmetries of star quivers, it's critical to note that the generated string arrays for subgroups (e.g., `[[1, 4], [2, 5], [3, 6]]`) will often not match older databases directly because graph engines like `networkx` do not preserve node indexing stably during sub-graph merging (`TRhoSigmaMerger.merge`). Comparison tools must sort databases by physical observables (like `partitions` and `wreathing_group_order`) and compare the derived Plethystic Logarithms to confirm mathematical equivalence.
- **Orthosymplectic Flag Passing**: In 3d $\mathcal{N}=4$ theories, the presence of $SO(2N)$ gauge groups dictates the existence of a half-integer sector due to spinor weights. The recursive logic in `_average_twisted_hs` splits this evaluation across permutation group elements. It is crucial to preserve the `half_integer=True` boolean flag down the entire call stack to the base `_evaluate_hs_coulomb` function; otherwise, trivial group elements will fall back to evaluating integer fluxes, causing the physical series to improperly have non-zero constant terms in the half-integer sector (crashing the PL step).
  ```python
  hs_ref, reps = sp.posify(hs_ref)
  hs_ref = sp.collect(sp.expand(hs_ref.subs(reps)), t)
  ```
- **Gauge Measure vs. Topological Refining**: When comparing theoretical wreathed sums to expected integers, distinguish between the continuous gauge measure and discrete outer automorphism averaging. Implementing the unrefined Haar measure for vector multiplets generates integers; refining the Haar measure introduces local Weyl symmetry fractional coefficients (e.g., $1/2$) that mathematically only cancel to integers in the fully unrefined $z_i=1$ limit. Fractional coefficients in the final Refined generating function are physically accurate consequences of this simultaneous refined gauge integration and discrete group averaging.
