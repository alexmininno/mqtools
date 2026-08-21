# Module: `mqtools.generation.merging`

## Class `TSUMerger`


Utility for merging multiple T[SU(N)] quivers into a single star-shaped quiver.


### `merge`

**Signature:** `merge(rho_list: List[List[int]]) -> mqtools.quiver.Quiver`


Merges a list of partitions `rho` into a star-shaped Quiver by gauging the SU(N) flavor nodes.

The procedure is:
1. Determine `N` from the first `rho` (sum of elements). Verify all `rho` sum to `N`.
2. Create a central gauge node of rank `N`.
3. For each `rho`:
   a. Generate the `TSU(rho)` quiver.
   b. Identify the flavor node (rank `N`, `is_flavor=True`).
   c. Remove the flavor node.
   d. Connect the flavor node's neighbors to the newly created central node.

Args:
    rho_list (List[List[int]]): List of integer partitions, where each partition 
        corresponds to a T[SU(N)] tail.

Returns:
    Quiver: A single merged `Quiver` object representing the star-shaped theory.
    
Raises:
    ValueError: If `rho_list` is empty, or if not all partitions sum to the same `N`.


#### Example
```python
# Assumes `instance` is an object of type `TSUMerger`
output = instance.merge(rho_list=None)
```
**Output:**
```
'Skipped because class instance could not be created.'
```
