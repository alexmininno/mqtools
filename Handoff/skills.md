# Skills and Procedures Document

**Date:** 2026-08-18

## Environment Changes
- Replaced the environment configuration procedure in `setup_env.sh` to explicitly depend on `requirements.txt` instead of dynamically resolving `.in` files, ensuring environment reproducibility.

## New Procedural Logic
- Identified and established a required constraint that code executed in a background/headless context (e.g., SLURM clusters or CI pipelines) must not use `input()`. This was enforced by flagging `mqtools/hilbert_series/branches/coulomb.py` during code review.
- Established strict exception handling conventions via code review for database merging components (e.g., `mqtools/generation/search.py`) where exceptions shouldn't be silently swallowed, as well as resource lifecycle conventions for open file descriptors (e.g., `mqtools/queue.py`).

## 2026-08-18: Affine A-even Z2 Flavor Symmetry Derivation
- Concluded that the global symmetry resulting from the Z2-gauging of an affine A-even quiver must strictly be `so(odd)` and cannot be `usp(even)`. 
- The un-gauged topological flavor symmetry is `su(2k+1)`.
- The $\mathbb{Z}_2$ mapping corresponds to an outer automorphism on `su(2k+1)` with action $\rho(s)X = -JX^T J^{-1}$.
- The fixed-point subalgebra restricts $X$ to preserving the bilinear form $J$.
- For an odd-dimensional representation, $J$ cannot be an antisymmetric non-degenerate matrix (symplectic form).
- Thus, $J$ must be symmetric, and the fixed-point algebra is uniquely `so(2k+1)`.
- Formulated the explanation obeying the `anti-ai-writing` skill guidelines, providing concrete, mathematically direct proof for LaTeX inclusion.

## 2026-08-18: Affine A_odd Z2 Wreathed Hilbert Series Derivation
- Derived the explicit monopole summation forms for the two distinct involutions of the $A_{2k-1}$ ($2k$ nodes) affine quiver:
  1. **Node-bisecting**: 2 fixed nodes, 0 cut edges. Decoupling U(1) at a fixed node leaves $k$ active variables. No $(-1)^m$ insertion is present because no edges are cut. Yields $\mathfrak{usp}(2k)$.
  2. **Edge-bisecting**: 0 fixed nodes, 2 cut edges. Decoupling U(1) by setting a flux spanning a cut edge to 0 leaves $k-1$ active variables. The cut edge explicitly injects a parity sign $(-1)^{m_{k-1}}$ into the measure. Yields $\mathfrak{so}(2k)$.
- Formulated the exact `HSAZ2Gen` Mathematica functions for both cases.

### Analytical extraction of $t^2$ coefficients
When computing the Hilbert series coefficient of $t^2$ for quiver monopole formulas, one can avoid the extremely slow `sympy.series(num / denom)` approach by analytically expanding the denominator up to $O(t^4)$. 
For example, if the denominator is $(1-t^4)^k$, its expansion is $1 - k t^4 + O(t^8)$. Therefore, the $t^2$ coefficient of `num / denom` is exactly the $t^2$ coefficient of `num`.
If the denominator is $(1-t^2)(1-t^4)^{k-1}$, its expansion is $1 + t^2 + O(t^4)$. Therefore, the $t^2$ coefficient of `num / denom` is `series[2] + series[0]`.
If the denominator is $(1+t^2)(1-t^4)^{k-1}$, its expansion is $1 - t^2 + O(t^4)$. Therefore, the $t^2$ coefficient of `num / denom` is `series[2] - series[0]`.
These optimizations turn a computation of several minutes into an instantaneous extraction.

### Refined Affine A-Type Fugacities
The fugacities $z_i$ must be identified in pairs across the reflection axis $m_{N-1-i} = m_i$ and the overall center of mass $U(1)$ decoupled. 
For $A_{\text{odd}}$ edge-bisecting, the constraint $\prod z_i = 1$ enforces a further relationship which mathematically slices the $SO(2k)$ flavor symmetry root space down to rank $k-1$. Thus, while the correct dimension $k(2k-1)$ is returned, a full rank matching to $SO(2k)$ will mathematically fail when restricted to $k-1$ fugacities.

## 2026-08-18: Topological Fugacity embedding into Moduli Space Isometry
- In 3d $\mathcal{N}=4$ quiver gauge theories, the topological symmetry $U(1)^N$ of the quiver dictates the refinement fugacities of the Hilbert Series.
- When the true isometry of the moduli space enhances (e.g., $SO(2k)$ instead of $SO(2k-1)$), the physical quiver only provides enough refined fugacities ($k-1$) to parameterize the maximal torus of the embedded subgroup.
- For $A_{2k-1}$ edge-bisecting, the fugacities exactly map to the fundamental simple roots of the embedded $B_{k-1}$ subgroup, mapping $z_i = y_i / y_{i+1}$ (for $1 \le i \le k-2$) and $z_{k-1} = y_{k-1}$.

## [2026-08-19] Wreathed/Twisted Hilbert Series (coulomb branch)
- **Tooling updated**: Added `compute_twisted_hs_coulomb` in `coulomb.py` handling dynamic quiver folding based on permutation cycle length scaling and crossed-edge tracking.
- **Numba Logic modified**: Core DP and DFS algorithms adapted to process `cycle_lengths` and missing arguments `edge_t`, `half_int_flag`.
- **API Change**: `wreathed_HS()` attached directly to the `Quiver` object in `quiver.py`, automatically resolving the subgroup generation over input generators through `get_symmetries`.


## 2026-08-19: Wreathed Hilbert Series Gauge Fixing & Decoupling
- When evaluating the twisted/wreathed Hilbert Series of a quiver over a non-trivial subgroup action, the overall $U(1)$ gauge symmetry must be carefully decoupled to prevent divergence.
- The correct procedure requires applying the gauge-fixing (e.g. setting $m = 0$) specifically to a node that is **left invariant** by the symmetry group action (a cycle of length 1). Applying it to an arbitrary mixed node breaks the symmetry evaluation.
- Additionally, the unrefined $U(1)$ decoupling step (multiplying by $1-t^2$) must be actively applied to the final unrefined result just as it is in the normal Coulomb branch evaluation.

## 2026-08-19: Wreathed Hilbert Series Format Consistency
- When returning wreathed/twisted Hilbert series lists, they must include every half-integer dimension power of $t^{n/2}$ up to `2 * order`, strictly following the normal `_evaluate_hs_coulomb` standard output list formatting.
- Dropping odd indices assumes all wreathed monopole dimensions are integer, which falsely truncates lists for ugly theories containing free hypermultiplets of dimension $1/2$.
- The resulting list contains strictly alternating zeroes for "good" theories, and the SymPy polynomial mapping requires `t**(e/2)` instead of `t**(2e)`.

## 2026-08-19: Pure-Python Subgroup Discovery Lattice
- Due to the limited size of graph automorphism groups for common affine/star quivers (e.g., $S_3, S_4, D_{10}$), it is highly efficient to build the complete subgroup lattice directly in Python without bridging to GAP or SageMath.
- The algorithm `find_all_subgroups` inside `mqtools/analysis.py` achieves this by representing permutations as disjoint cycles, converting them to index arrays, generating all cyclic subgroups via repeated application, and then iteratively closing subsets under group composition (BFS) until the subgroup lattice stops growing.
- This allows the user to call `Quiver.get_subgroups()`, retrieving a complete set of wreathed configurations that can be automatically filtered by length (e.g., length 2 for $\mathbb{Z}_2$) to isolate and apply wreathed subgroups.

## 2026-08-19: Wreathed Hilbert Series API Refactor
- Hilbert Series computations are mathematically heavy and structurally separate from Quiver topology. To uphold proper separation of concerns, `Quiver` objects must never have direct computation methods (e.g., `q.wreathed_HS()`).
- The wreathed Coulomb branch computation must be called via the standalone `hilbert_series_wreathed_coulomb(quiver, ...)` function within the `mqtools.hilbert_series` module, matching the existing `hilbert_series_coulomb` and `hilbert_series_higgs` conventions.
