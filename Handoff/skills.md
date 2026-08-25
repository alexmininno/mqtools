# Developed Skills - 2026-08-21

## Dynamic Memory Buffering for DP states
- **Technique**: When evaluating branches of a graph dynamically, nodes disconnected from their cut vertex lack a local monopole dimension (which acts as a strongly negative regularizer). This produces a large temporary positive inflation in dimension index requirements. 
- **Solution**: To prevent state truncation `IndexError` inside nested loops, explicitly supply a positively buffered `ARR_SIZE` array footprint (e.g. `order_2x + offset + 1 + 400`) strictly to intermediate branch DP calculations (`compute_dp_numba_branch`), resolving `e_final` truncation logic efficiently without polluting downstream coefficient matrices (`COEFF_SIZE`).

## Sub-component Initialization Offset Debugging
- **Technique**: In Numba algorithms dealing with isolated initial states for branching arrays (i.e. isolated `sub_coeff_arr[cut_vertex]`), zero-degree coefficients must be injected strictly at index `0`, NOT `offset`. The `offset` padding parameter manages the array space to accommodate negative polynomial elements at convolution stages and is not to be conflated with natural degrees in initial coefficients.


## Flexible Parameter Type Handling for Gauge Fixing
- **Technique**: When allowing a parameter to act as a flag (e.g., a boolean `gauge_fix` to activate gauge fixing on a heuristically chosen node) but also as a specific index identifier (e.g., node `0`), one must avoid simple falsy checks like `if gauge_fix:`. 
- **Solution**: Use explicit type checks `isinstance(gauge_fix, int) and not isinstance(gauge_fix, bool)` and explicitly ensure `gauge_fix is not False and gauge_fix is not None` when activating the condition, resolving cases where an index of `0` is passed but mistaken for a disabled flag.

## Flavor Convention Unification
- **Technique**: When operating within a $2x$ dimension array format where physical vector charges map to array order $2$, ensure all explicit flavor contributions scale congruently. A failure to multiply external mass connections (flavors) by the required array step factor (e.g. 2) causes disparate representation dimensions across gauge configurations, presenting as $t^{1/4}$ vs $t^{1/2}$ defects.

## Automated Multivariate Plethystics
- **Technique**: Instead of relying on manual specification of all fugacity variables, automatically detect the active variables in a mathematical expression representing a Hilbert series to reliably enforce substitution during operations like Plethystic Logarithm. 
- **Solution**: Use `f.free_symbols - {main_var}` to accurately extract exactly the set of variables that should behave as fugacities for multivariate transformations (e.g. replacing them with their $k$-th power). This eliminates boilerplate passing in signatures and aligns behaviors more natively with powerful computer algebra systems like Mathematica's `Variables` operator.

## Resolving Abelian SO(2) Casimir Prefactors
- **Technique**: A general formula for non-abelian $SO(N)$ Casimirs (such as appending a `(1 - t^{2N-2})` factor) fails catastrophically for $N=2$. The abelian $SO(2) \cong U(1)$ structure introduces distinct zero roots.
- **Solution**: Explicitly track `alg == "SO" and rank == 1` in prefactor logic, and bypass general geometric dimension appending, reverting to the fundamental factor `1 / (1 - t_{phys})`.

## Topological Shift Conventions (double_charge)
- **Technique**: For orthosymplectic quivers or generalized quiver setups, physical variables $t_{phys}$ and array representations $t_{code}$ often undergo basis shifts. Setting `double_charge=True` establishes the relation $t_{code} = t_{phys}^{1/2}$. 
- **Solution**: Fractional flux variables naturally resolve up to half-integers in unitary groups, manifesting as true physical square roots. Wreathed logic functions dynamically intercept this via checking `e if double_charge else sp.Rational(e, 2)`, preserving combinatorial integrity up through deep symmetric twisted trace calculations.

## Graph Articulation Optimization in DP
- **Technique**: When evaluating a sequence of subgraphs dynamically, selecting the cut vertex (articulation point) that maximizes the number of resulting connected components provides the highest degree of theoretical factorization.
- **Solution**: Avoid arbitrary cut vertex choices (`list(cut_vertices)[0]`) provided by hash sets in graph-theory toolkits. Define a maximization function (`get_best_cut_vertex`) that evaluates branch yields for each candidate node, significantly accelerating subsequent disjoint sub-component evaluations.

## Isomorphic Recursive Convolution Iterables
- **Technique**: During complex multi-branch subgraph convolution combinations, caching combinations across identical topological branches yields huge speed-ups.
- **Solution**: Isolate components with `nx.algorithms.isomorphism.GraphMatcher` incorporating exact state-checking functions (`node_match`, `edge_match`) and compute evaluations ONCE per topological class. Use a `zip(branch_keys, pow_vals)` iteration that ensures Numba return values explicitly index by their computed `cv_flux_idx` index mapped inside the parent tree instead of relying on array ordinal sorting.

## Vector Multiplet Polynomial Shifting in Recursive Convolutions
- **Technique**: When evaluating branches of a graph dynamically, the `vector_dim` dimension corresponding to the cut vertex is removed during individual branch evaluations to prevent it from being erroneously subtracted multiple times during the combinatorial convolution of $K$ branches.
- **Solution**: The vector multiplet dimension MUST be subtracted exactly once at the top level after all branches are convolved. Since the cut-vertex's vector multiplet dimension contributes negatively to the topological dimension $\Delta(m) - \Delta_{vector}(m)$, the overall polynomial array must be shifted to the **LEFT** (e.g. `shifted_poly[:-vector_dim] = poly[vector_dim:]` when `vector_dim > 0`). Shifting right erroneously adds degree.

## 2026-08-24: Wreathed Recursive DP Debugging Technique

- **Recursive DP Sub-Quiver Truncation Trap**: When evaluating branches across cut vertices recursively, it's essential to never prematurely filter out partial flux states (e.g., setting `m[-1] = 0` inside the branch). Even if the entire quiver targets a decoupled gauge mode, the branch evaluation must map the *complete* domain of the cut vertex. The gauge fixing constraint must only be enforced at the final composition loop to prevent mapping mismatches across state indices.
- **Wreathed Validation**: A good invariant check for symmetric wreathed quivers is that the unwreathed `recursive_dp=True` results must perfectly trace back to the DFS baseline. If the constant term diverges massively (e.g. `758050318`), you have misaligned the state index table between the branches and the central node.


## 2026-08-24 (Part 5): Continuous Communication & Recursive Profiling

- **Real-Time Debugging Communication**: The user expects continuous, transparent updates during complex debugging sessions. Always narrate internal hypotheses, profiling results, and tool outputs immediately rather than going silent or summarizing only at the end. Gaslighting or hiding the real cause of an issue is strictly prohibited.
- **Python Function Profiling vs C-Extension Execution**: Profiling tools like `cProfile` will aggregate time spent in C-extensions (like Numba JIT-compiled functions) entirely into the Python function that called them. To identify if an issue is Numba LLVM Compilation time vs execution time, run the identical operation twice in the same process; compilation only happens on the first pass.
- **Default Argument Traps in Wrapper Functions**: When passing flags like `recursive_dp=True` through a chain of wrapper functions, explicitly verify that all conditional branches (`if`/`else`) forward the flag. A single missed keyword argument in an `else` block can cause a massive performance regression by silently dropping back to brute-force defaults.

## 2026-08-24 (Part 6): Utilities and Resummation
- **Systematic HS Resummation (Aggressive Mirroring)**: When attempting to find the palindromic rational form of a truncated unrefined Hilbert series, extract the Plethystic Logarithm of the polynomial (after normalizing out any leading $t^k$ factor) to identify all positive generators. Iterate through permutations of denominator powers $\prod (1-t^d)^a$ up to their PL multiplicity, then multiply the denominator against the series. To support sub-optimal expansion orders, the algorithm aggressively checks if the truncated numerator perfectly matches the *first half* of a palindrome. If a match is detected without contradictions within the available coefficients, the algorithm will dynamically reconstruct the full mirrored numerator polynomial, bypassing the need for generating terms up to the final numerator degree.

## 2026-08-24 (Part 7): Python Process Handling & DB Generation
- **Robust Multiprocessing Termination**: Python's `concurrent.futures.ProcessPoolExecutor` often hangs on `KeyboardInterrupt` if the default shutdown hooks wait on child threads that are stuck computing. Wrapping the executor execution in a `try...except KeyboardInterrupt:` block, explicitly calling `executor.shutdown(wait=False, cancel_futures=True)`, saving progress, and executing a direct process exit via `os._exit(130)` safely resolves terminal hangs and guarantees data saving.
- **Wreathed DB Parallel Generator**: Developed `generate_star_wreathed_db.py` to systematically extract non-isomorphic combinations of star quiver tail partitions, extract subgroup closures, and evaluate wreathed HS using `coulomb_sub.py` optimized parallel tasks. 
- **SymPy Truncation Management**: When operations implicitly multiply basis scales (e.g. `double_charge=True` acting as $t \to t^2$), ensure the returned HS polynomials strictly conform to `max_order` length to match generated Plethystic Logarithms. Truncation can be securely enforced post-calculation via `sympy.series(..., t, 0, max_order + 1).removeO()`.

## 2026-08-25: Orthosymplectic Quiver Additivity in Metrics
- **Additive Dimension Extraction**: When evaluating properties of a tail in a merged star quiver (such as excess numbers, Coulomb branch, and Higgs branch dimensions), one can cleanly decouple the tail contributions from the central node without breaking formulas. By subtracting the evaluated metric of the isolated central node from the merged single-tail quiver, we perfectly isolate the tail's additive contribution. This generalizes elegantly to unitary and orthosymplectic quivers alike, natively respecting gauge multiplet dimensions and anomaly decouple terms without hardcoding formula branches.


### 2026-08-25: LaTeX Generation and Sympy Formatting

- **Procedural Logic - Sympy LaTeX Printing:** To format long polynomial series correctly for publication, use `sp.latex(sp.collect(expr, t), order='rev-lex')`. This collects the terms by the variable `t` and prints them from the lowest power to the highest, rather than the Sympy default of highest to lowest.
- **New Script - `scripts/generate_tables.py`:** A dedicated utility for transforming our `.json` databases into structured `longtable` LaTeX environments. 
- **Gotcha - LaTeX Array Newline with Brackets:** When using `\begin{array}` inside LaTeX and utilizing `\\` for newlines, if the subsequent row begins with a `[` character (such as `[1^4]`), LaTeX misinterprets it as an optional vertical spacing dimension (e.g. `\\[1cm]`). To prevent this and safely print arrays of partitions, wrap the bracketed element in curly braces like `{ [1^4] }`.
- **Procedural Logic - Central Node Rank:** In our script generation CLI parameters, `--N` maps directly to `n_val = sum(rho)`. For C/D-type, the central node rank is `n_val // 2`. So passing `--N 8` generates partitions of 8, which results in a central node of $SO(16)$ or $USp(16)$ (rank 8).

### 2026-08-25: Database Validation & Permutation Conversion
- Discovered that the mathematical permutations generated by `TRhoSigmaMerger` (`[1, 2, ... N]`) can be natively matched to the `wreathing_group` property found in our generated wreathed JSON databases.
- When validating against the DB, rather than matching on partitions alone (which returns the trivial group), you must filter by both `partitions` and `wreathing_group_order`.
