# Module: `mqtools.hilbert_series.branches.coulomb`

## Function `delta_contribution`

**Signature:** `delta_contribution(quiver, m_map)`


Computes the monopole dimension Delta(m).

Supports Unitary (U) and Orthosymplectic (SO/USp) gauge nodes,
including epsilon parity indicators for SO(odd).

Args:
    quiver: Quiver object.
    m_map: Dictionary mapping node_index (int) -> tuple of fluxes.
           Flavor nodes should map to tuple of 0s.

Returns:
    Integer or Float (dimension).


#### Example
```python
from mqtools.hilbert_series.branches.coulomb import delta_contribution
output = delta_contribution(quiver=Quiver(node_list=[3, 2, 1, 2, 1, 2, 1], edges_list=[(0,1), (1,2), (0,3), (3,4), (0,5), (5,6)]), m_map={0: (1,), 1: (0,)})
```
**Output:**
```
*Note: The automated mock generator could not provide the specific input required to execute this function (3). It has been documented without execution output.*
```

## Function `estimate_hs_complexity`

**Signature:** `estimate_hs_complexity(quiver, max_flux=10, force_dfs=False, gauge_fix=None, dp_width_threshold=5, dp_state_threshold=1000000)`


Estimates if the Coulomb Branch HS computation for the given quiver will use the DFS (parallelizable) method
or the DP (non-parallelizable) method.

Returns:
    bool: True if it will use DFS, False if it will use DP.


#### Example
```python
from mqtools.hilbert_series.branches.coulomb import estimate_hs_complexity
output = estimate_hs_complexity(quiver=Quiver(node_list=[1, QuiverNode(4, is_flavor=True)], edges_list=[(0, 1)]), max_flux=2, force_dfs=None, gauge_fix=None, dp_width_threshold=None, dp_state_threshold=None)
```
**Output:**
```
*Note: The automated mock generator could not provide the specific input required to execute this function ('>' not supported between instances of 'float' and 'NoneType'). It has been documented without execution output.*
```

## Function `generate_fluxes`

**Signature:** `generate_fluxes(rank, limit)`


Generates Weyl-ordered flux vectors (m1 >= m2 >= ... >= mN)
with |mi| <= limit.


#### Example
```python
from mqtools.hilbert_series.branches.coulomb import generate_fluxes
output = generate_fluxes(rank=2, limit=0.0)
```
**Output:**
```
*Note: The automated mock generator could not provide the specific input required to execute this function ('float' object cannot be interpreted as an integer). It has been documented without execution output.*
```

## Function `hilbert_series_coulomb`

**Signature:** `hilbert_series_coulomb(quiver, max_flux=None, order=10, gauge_fix=None, as_list=True, max_mem_gb=40, dp_width_threshold=5, dp_state_threshold=1000000, num_cpus=1, force_dfs=False, refined=False)`


Computes the Coulomb Branch Hilbert Series of the given quiver theory.

This function implements the monopole formula. It automatically determines whether
to use a Dynamic Programming (DP) algorithm or a Depth-First Search (DFS) algorithm
based on the estimated computational complexity (width of the gauge node dependency graph).
For orthosymplectic quivers, it evaluates both integer and half-integer flux sectors
and returns them as a tuple.

Args:
    quiver (Quiver): The quiver diagram object.
    max_flux (int, optional): The maximum flux value to truncate the infinite sum. Defaults to `order`.
    order (int): The maximum order of the t expansion. Defaults to 10.
    gauge_fix (bool, optional): Whether to apply U(1) gauge fixing. Automatically determined if None.
    as_list (bool): If True, returns a list of coefficients. If False, returns a sympy expression. Defaults to True.
    max_mem_gb (int): Maximum memory in GB allowed for the DP state space. Defaults to 40.
    dp_width_threshold (int): Max dependency width before switching to DFS. Defaults to 5.
    dp_state_threshold (int): Max expected DP states before switching to DFS. Defaults to 1000000.
    num_cpus (int): Number of CPU threads to use for parallel Numba execution. Defaults to 1.
    force_dfs (bool): If True, forces the use of the DFS algorithm. Defaults to False.
    refined (bool): If True, retains global symmetry fugacities (topological fugacities). Defaults to False.

Returns:
    If the quiver is purely unitary:
        List or sympy.Expr: The evaluated Coulomb branch Hilbert series.
    If the quiver contains orthosymplectic nodes:
        Tuple: (HS_integer, HS_half_integer), where each element is a List or sympy.Expr.


#### Example
```python
from mqtools.hilbert_series.branches.coulomb import hilbert_series_coulomb
output = hilbert_series_coulomb(quiver=Quiver(node_list=[QuiverNode(1, algebra='SO'), QuiverNode(1, algebra='USp'), QuiverNode(2, is_flavor=True, algebra='SO')], edges_list=[(0, 1), (1, 2)]), max_flux=2, order=2, gauge_fix=None, as_list=False, max_mem_gb=None, dp_width_threshold=None, dp_state_threshold=None, num_cpus=None, force_dfs=None, refined=False)
```
**Output:**
```
*Note: The automated mock generator could not provide the specific input required to execute this function ('>' not supported between instances of 'float' and 'NoneType'). It has been documented without execution output.*
```

## Function `hilbert_series_wreathed_coulomb`

**Signature:** `hilbert_series_wreathed_coulomb(quiver, group=None, generators=None, max_flux=None, order=10, gauge_fix=None, as_list=True, max_mem_gb=40, dp_width_threshold=5, dp_state_threshold=1000000, num_cpus=1, force_dfs=False, refined=False)`


Computes the Wreathed Coulomb Branch Hilbert Series of the given quiver theory.

This function computes the twisted Hilbert series by averaging over the elements of a given
symmetry group (usually a subgroup of the quiver automorphism group).

Args:
    quiver (Quiver): The quiver diagram object.
    group (list, optional): The explicit group elements (permutations) to average over.
    generators (list, optional): Group generators to construct the group if not provided.
    max_flux (int, optional): The maximum flux value. Defaults to `order`.
    order (int): The maximum order of the t expansion. Defaults to 10.
    gauge_fix (bool, optional): Whether to apply U(1) gauge fixing. Automatically determined if None.
    as_list (bool): If True, returns a list of coefficients. If False, returns a sympy expression. Defaults to True.
    max_mem_gb (int): Maximum memory in GB allowed for the DP state space. Defaults to 40.
    dp_width_threshold (int): Max dependency width before switching to DFS. Defaults to 5.
    dp_state_threshold (int): Max expected DP states before switching to DFS. Defaults to 1000000.
    num_cpus (int): Number of CPU threads to use for parallel execution. Defaults to 1.
    force_dfs (bool): If True, forces the use of the DFS algorithm. Defaults to False.
    refined (bool): If True, retains global symmetry fugacities. Defaults to False.

Returns:
    If the quiver is purely unitary:
        List or sympy.Expr: The averaged twisted Coulomb branch Hilbert series.
    If the quiver contains orthosymplectic nodes:
        Tuple: (HS_integer, HS_half_integer).


#### Example
```python
from mqtools.hilbert_series.branches.coulomb import hilbert_series_wreathed_coulomb
output = hilbert_series_wreathed_coulomb(quiver=Quiver(node_list=[1,1,1,1,1], edges_list=[(0,1), (1,2), (2,3), (3,4), (4,0)]), group=None, generators=None, max_flux=2, order=2, gauge_fix=None, as_list=False, max_mem_gb=None, dp_width_threshold=None, dp_state_threshold=None, num_cpus=None, force_dfs=None, refined=False)
```
**Output:**
```
*Note: The automated mock generator could not provide the specific input required to execute this function (Failed in nopython mode pipeline (step: nopython frontend)
No implementation of function Function(<built-in function mul>) found for signature:
 
 >>> mul(none, Literal[int](1024))
 
There are 14 candidate implementations:
 - Of which 12 did not match due to:
 Overload of function 'mul': File: <numerous>: Line N/A.
   With argument(s): '(none, int64)':
  No match.
 - Of which 2 did not match due to:
 Operator Overload in function 'mul': File: unknown: Line unknown.
   With argument(s): '(none, int64)':
  No match for registered cases:
   * (int64, int64) -> int64
   * (int64, uint64) -> int64
   * (uint64, int64) -> int64
   * (uint64, uint64) -> uint64
   * (float32, float32) -> float32
   * (float64, float64) -> float64
   * (complex64, complex64) -> complex64
   * (complex128, complex128) -> complex128

During: typing of intrinsic-call at /Users/amininno/Library/CloudStorage/GoogleDrive-alex.mininno@gmail.com/My Drive/Work/Papers/OnGoing/Danese/ML_QuiverFI/Code/mqtools/mqtools/hilbert_series/branches/coulomb.py (309)

File "mqtools/hilbert_series/branches/coulomb.py", line 309:
def compute_dp_numba(
    <source elided>
    BYTES_PER_STATE = ARR_SIZE * 8 + 128
    MAX_BYTES = max_mem_gb * 1024 * 1024 * 1024
    ^

During: Pass nopython_type_inference). It has been documented without execution output.*
```

## Function `local_monopole_dim_2x`

**Signature:** `local_monopole_dim_2x(quiver, u, m_vec, flavor_map)`

Legacy local monopole dimension computation.

#### Example
```python
from mqtools.hilbert_series.branches.coulomb import local_monopole_dim_2x
output = local_monopole_dim_2x(quiver=Quiver(node_list=[2, 1, 1, 1, 1], edges_list=[(0,1), (0,2), (0,3), (0,4)]), u=0, m_vec=None, flavor_map=None)
```
**Output:**
```
*Note: The automated mock generator could not provide the specific input required to execute this function (object of type 'NoneType' has no len()). It has been documented without execution output.*
```

## Function `mixing_dim_2x`

**Signature:** `mixing_dim_2x(m_u, m_v, weight)`

#### Example
```python
from mqtools.hilbert_series.branches.coulomb import mixing_dim_2x
output = mixing_dim_2x(m_u=None, m_v=None, weight=None)
```
**Output:**
```
*Note: The automated mock generator could not provide the specific input required to execute this function ('NoneType' object is not iterable). It has been documented without execution output.*
```

## Function `prefactor_series_2x`

**Signature:** `prefactor_series_2x(m_vec, order_2x, algebra='U', N=None)`

#### Example
```python
from mqtools.hilbert_series.branches.coulomb import prefactor_series_2x
output = prefactor_series_2x(m_vec=None, order_2x=None, algebra='A3', N=2)
```
**Output:**
```
*Note: The automated mock generator could not provide the specific input required to execute this function (cannot access local variable 'degrees' where it is not associated with a value). It has been documented without execution output.*
```
