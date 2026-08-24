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
