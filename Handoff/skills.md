# Developed Skills - 2026-08-21

## Dynamic Memory Buffering for DP states
- **Technique**: When evaluating branches of a graph dynamically, nodes disconnected from their cut vertex lack a local monopole dimension (which acts as a strongly negative regularizer). This produces a large temporary positive inflation in dimension index requirements. 
- **Solution**: To prevent state truncation `IndexError` inside nested loops, explicitly supply a positively buffered `ARR_SIZE` array footprint (e.g. `order_2x + offset + 1 + 400`) strictly to intermediate branch DP calculations (`compute_dp_numba_branch`), resolving `e_final` truncation logic efficiently without polluting downstream coefficient matrices (`COEFF_SIZE`).

## Sub-component Initialization Offset Debugging
- **Technique**: In Numba algorithms dealing with isolated initial states for branching arrays (i.e. isolated `sub_coeff_arr[cut_vertex]`), zero-degree coefficients must be injected strictly at index `0`, NOT `offset`. The `offset` padding parameter manages the array space to accommodate negative polynomial elements at convolution stages and is not to be conflated with natural degrees in initial coefficients.


## Flexible Parameter Type Handling for Gauge Fixing
- **Technique**: When allowing a parameter to act as a flag (e.g., a boolean `gauge_fix` to activate gauge fixing on a heuristically chosen node) but also as a specific index identifier (e.g., node `0`), one must avoid simple falsy checks like `if gauge_fix:`. 
- **Solution**: Use explicit type checks `isinstance(gauge_fix, int) and not isinstance(gauge_fix, bool)` and explicitly ensure `gauge_fix is not False and gauge_fix is not None` when activating the condition, resolving cases where an index of `0` is passed but mistaken for a disabled flag.
