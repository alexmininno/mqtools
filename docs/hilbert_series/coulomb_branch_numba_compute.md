# `mqtools.hilbert_series.branches.coulomb.numba_compute`

**Required Modules:** `mqtools.hilbert_series.branches.coulomb.numba_compute`, `numpy`

The `mqtools.core`, `mqtools.hilbert_series.branches.coulomb.utils`, and `mqtools.quiver` modules are fundamental dependencies for the `numba_compute` module. They provide the core class structures (`QuiverNode`, `Quiver`) and the utility functions that prepare the serialized node, flux, and edge arrays consumed by the Numba JIT-compiled algorithmic routines.

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*


### mixing_dim_2x_numba
Evaluates twice the mixing dimension between magnetic charges localized at connected gauge nodes $u$ and $v$. The dimension governs the contribution of bifundamental hypermultiplets to the monopole formula.

For ordinary unitary edges (`edge_t == 0`), we compute twice the mixing dimension as:
$$2\Delta = \text{weight} \sum_{i=0}^{\text{rank}_u-1} \sum_{j=0}^{\text{rank}_v-1} |m_{u}[i] - m_{v}[j]|$$

For orthogonal, symplectic, or wreathed quiver edges (`edge_t != 0`), the symmetry includes Weyl reflections, expanding the sum to:
$$2\Delta = \text{weight} \sum_{i=0}^{\text{rank}_u-1} \sum_{j=0}^{\text{rank}_v-1} \left( |m_{u}[i] - m_{v}[j]| + |m_{u}[i] + m_{v}[j]| \right)$$

**Arguments:**
- `m_u` (Array): Magnetic fluxes at node $u$.
- `m_v` (Array): Magnetic fluxes at node $v$.
- `weight` (Integer): Multiplicity of the edge connecting the nodes.
- `rank_u` (Integer): The rank of the gauge group at node $u$.
- `rank_v` (Integer): The rank of the gauge group at node $v$.
- `edge_t` (Integer): Edge type indicator (0 for unitary, 1 for orthogonal/wreathed).

```python
import numpy as np
from mqtools.hilbert_series.branches.coulomb.numba_compute import (
    mixing_dim_2x_numba,
)

m_u = np.array([1, 0, -1], dtype=np.int64)
m_v = np.array([2, 0], dtype=np.int64)

res_unitary = mixing_dim_2x_numba(
    m_u, m_v, weight=1, rank_u=3, rank_v=2, edge_t=0
)
res_orthogonal = mixing_dim_2x_numba(
    m_u, m_v, weight=1, rank_u=3, rank_v=2, edge_t=1
)

print("2\Delta (Unitary):", res_unitary)
print("2\Delta (Orthogonal):", res_orthogonal)
```
**Output:**
```text
2\Delta (Unitary): 8
2\Delta (Orthogonal): 16
```


### compute_dp_numba_branch
Evaluates the unrefined Coulomb branch Hilbert series via Dynamic Programming (DP) state-compression over the quiver nodes. Retains the series factorized along a fixed topological branch, storing results partitioned by the magnetic fluxes of the branch node.

The monopole formula evaluates the summation:
$$H_C(t) = \sum_{m} t^{\Delta(m)} P(m; t)$$
where $\Delta(m)$ is the conformal dimension of the bare monopole and $P(m; t)$ is the classical dressing factor. The DP algorithm compresses the sum over the gauge nodes sequentially, retaining only the state masks required for edges extending to unprocessed nodes.

**Arguments:**
- `num_nodes` (Integer): Total number of gauge nodes.
- `order_2x` (Integer): Twice the maximum degree of the series expansion.
- `ranks` (Array): Ranks of each gauge node.
- `num_fluxes` (Array): Number of generated flux sectors per node.
- `flux_arr` (Array): Array of local magnetic fluxes.
- `dim2_arr` (Array): Bare monopole dimension contributions per node.
- `coeff_arr` (Array): Polynomial expansion coefficients for dressing factors.
- `edge_u` (Array): Source nodes for quiver edges.
- `edge_v` (Array): Target nodes for quiver edges.
- `edge_w` (Array): Edge weights (multiplicities).
- `edge_t` (Array): Edge types (unitary or orthogonal).
- `offset` (Integer): Array shift offset to avoid negative indices.
- `half_integer` (Integer): Bit shift flag for half-integer dimension adjustments.
- `max_mem_gb` (Float): Maximum memory limit in GB for the DP state dictionary.
- `bits_arr` (Array): Number of bits assigned per node for state packing.
- `keep_node_flux` (Integer, default=-1): Node index identifying the partitioned branch.

```python
import numpy as np
from mqtools.hilbert_series.branches.coulomb.numba_compute import (
    compute_dp_numba_branch,
)

num_nodes = 2
order_2x = 4
ranks = np.array([1, 1], dtype=np.int32)
num_fluxes = np.array([2, 2], dtype=np.int32)

flux_arr = np.zeros((2, 2, 1), dtype=np.int64)
flux_arr[0, 1, 0] = 1
flux_arr[1, 1, 0] = 1

dim2_arr = np.array([[0, 2], [0, 2]], dtype=np.int32)
coeff_arr = np.zeros((2, 2, order_2x + 201), dtype=np.int64)
coeff_arr[0, 0, 0], coeff_arr[0, 1, 0] = 1, 2
coeff_arr[1, 0, 0], coeff_arr[1, 1, 0] = 1, 2

edge_u, edge_v, edge_w, edge_t = (
    np.array([0], dtype=np.int32),
    np.array([1], dtype=np.int32),
    np.array([1], dtype=np.int64),
    np.array([0], dtype=np.int32),
)
bits_arr = np.array([4, 4], dtype=np.int64)

out_keys, out_vals = compute_dp_numba_branch(
    num_nodes,
    order_2x,
    ranks,
    num_fluxes,
    flux_arr,
    dim2_arr,
    coeff_arr,
    edge_u,
    edge_v,
    edge_w,
    edge_t,
    offset=0,
    half_integer=0,
    max_mem_gb=1.0,
    bits_arr=bits_arr,
)
print("Keys:", out_keys)
print("Values:", out_vals[0][:5])
```
**Output:**
```text
Keys: [0]
Values: [1 0 0 4 4]
```


### compute_dp_numba
Evaluates the unrefined Coulomb branch Hilbert series via Dynamic Programming (DP) state-compression over the quiver nodes. Unlike the branch-retaining variant, it completely sums over all topological sectors to return the full series array.

**Arguments:**
- `num_nodes` (Integer): Total number of gauge nodes.
- `order_2x` (Integer): Twice the maximum degree of the series expansion.
- `ranks` (Array): Ranks of each gauge node.
- `num_fluxes` (Array): Number of generated flux sectors per node.
- `flux_arr` (Array): Array of local magnetic fluxes.
- `dim2_arr` (Array): Bare monopole dimension contributions per node.
- `coeff_arr` (Array): Polynomial expansion coefficients for dressing factors.
- `edge_u` (Array): Source nodes for quiver edges.
- `edge_v` (Array): Target nodes for quiver edges.
- `edge_w` (Array): Edge weights (multiplicities).
- `edge_t` (Array): Edge types (unitary or orthogonal).
- `offset` (Integer): Array shift offset to avoid negative indices.
- `half_integer` (Integer): Bit shift flag for half-integer dimension adjustments.
- `max_mem_gb` (Float): Maximum memory limit in GB for the DP state dictionary.
- `bits_arr` (Array): Number of bits assigned per node for state packing.

```python
import numpy as np
from mqtools.hilbert_series.branches.coulomb.numba_compute import (
    compute_dp_numba,
)

# Using the same definitions as above
res_dp = compute_dp_numba(
    num_nodes,
    order_2x,
    ranks,
    num_fluxes,
    flux_arr,
    dim2_arr,
    coeff_arr,
    edge_u,
    edge_v,
    edge_w,
    edge_t,
    offset=0,
    half_integer=0,
    max_mem_gb=1.0,
    bits_arr=bits_arr,
)
print("Series:", res_dp)
```
**Output:**
```text
Series: [1 0 0 4 4]
```


### compute_dfs_numba_branch
Evaluates the unrefined Coulomb branch Hilbert series via Depth First Search (DFS), partitioned by the magnetic fluxes of a designated branch node.

The DFS iterates through the combinations of monopole fluxes across all nodes recursively, accumulating dimensions down the stack.

**Arguments:**
- `num_nodes` (Integer): Total number of gauge nodes.
- `order_2x` (Integer): Twice the maximum degree of the series expansion.
- `ranks` (Array): Ranks of each gauge node.
- `num_fluxes` (Array): Number of generated flux sectors per node.
- `flux_arr` (Array): Array of local magnetic fluxes.
- `dim2_arr` (Array): Bare monopole dimension contributions per node.
- `coeff_arr` (Array): Polynomial expansion coefficients for dressing factors.
- `edge_u` (Array): Source nodes for quiver edges.
- `edge_v` (Array): Target nodes for quiver edges.
- `edge_w` (Array): Edge weights (multiplicities).
- `edge_t` (Array): Edge types (unitary or orthogonal).
- `offset` (Integer): Array shift offset to avoid negative indices.
- `half_integer` (Integer): Bit shift flag for half-integer dimension adjustments.
- `keep_node_flux` (Integer, default=-1): Node index identifying the partitioned branch.

```python
import numpy as np
from mqtools.hilbert_series.branches.coulomb.numba_compute import (
    compute_dfs_numba_branch,
)

# Using the same definitions as above
out_keys_dfs, out_vals_dfs = compute_dfs_numba_branch(
    num_nodes,
    order_2x,
    ranks,
    num_fluxes,
    flux_arr,
    dim2_arr,
    coeff_arr,
    edge_u,
    edge_v,
    edge_w,
    edge_t,
    offset=0,
    half_integer=0,
)
print("Keys:", out_keys_dfs)
print("Values:", out_vals_dfs[0][:5])
```
**Output:**
```text
Keys: [0 1]
Values: [1 0 0 2 0]
```


### compute_dfs_numba
Evaluates the unrefined Coulomb branch Hilbert series via a sequential Depth First Search (DFS). It aggregates the full series across all topological sectors.

**Arguments:**
- `num_nodes` (Integer): Total number of gauge nodes.
- `order_2x` (Integer): Twice the maximum degree of the series expansion.
- `ranks` (Array): Ranks of each gauge node.
- `num_fluxes` (Array): Number of generated flux sectors per node.
- `flux_arr` (Array): Array of local magnetic fluxes.
- `dim2_arr` (Array): Bare monopole dimension contributions per node.
- `coeff_arr` (Array): Polynomial expansion coefficients for dressing factors.
- `edge_u` (Array): Source nodes for quiver edges.
- `edge_v` (Array): Target nodes for quiver edges.
- `edge_w` (Array): Edge weights (multiplicities).
- `edge_t` (Array): Edge types (unitary or orthogonal).
- `offset` (Integer): Array shift offset to avoid negative indices.
- `half_integer` (Integer): Bit shift flag for half-integer dimension adjustments.

```python
import numpy as np
from mqtools.hilbert_series.branches.coulomb.numba_compute import (
    compute_dfs_numba,
)

res_dfs = compute_dfs_numba(
    num_nodes,
    order_2x,
    ranks,
    num_fluxes,
    flux_arr,
    dim2_arr,
    coeff_arr,
    edge_u,
    edge_v,
    edge_w,
    edge_t,
    offset=0,
    half_integer=0,
)
print("Series:", res_dfs)
```
**Output:**
```text
Series: [1 0 0 4 4]
```


### compute_dfs_parallel_numba
Evaluates the unrefined Coulomb branch Hilbert series via parallelized Depth First Search (DFS). The outer summation loops are assigned to independent threads via Numba `prange`.

**Arguments:**
- `num_nodes` (Integer): Total number of gauge nodes.
- `order_2x` (Integer): Twice the maximum degree of the series expansion.
- `ranks` (Array): Ranks of each gauge node.
- `num_fluxes` (Array): Number of generated flux sectors per node.
- `flux_arr` (Array): Array of local magnetic fluxes.
- `dim2_arr` (Array): Bare monopole dimension contributions per node.
- `coeff_arr` (Array): Polynomial expansion coefficients for dressing factors.
- `edge_u` (Array): Source nodes for quiver edges.
- `edge_v` (Array): Target nodes for quiver edges.
- `edge_w` (Array): Edge weights (multiplicities).
- `edge_t` (Array): Edge types (unitary or orthogonal).
- `offset` (Integer): Array shift offset to avoid negative indices.
- `half_integer` (Integer): Bit shift flag for half-integer dimension adjustments.

```python
import numpy as np
from mqtools.hilbert_series.branches.coulomb.numba_compute import (
    compute_dfs_parallel_numba,
)

res_dfs_par = compute_dfs_parallel_numba(
    num_nodes,
    order_2x,
    ranks,
    num_fluxes,
    flux_arr,
    dim2_arr,
    coeff_arr,
    edge_u,
    edge_v,
    edge_w,
    edge_t,
    offset=0,
    half_integer=0,
)
print("Series:", res_dfs_par)
```
**Output:**
```text
Series: [1 0 0 4 4]
```


### compute_dfs_refined_numba
Evaluates the refined Coulomb branch Hilbert series via Depth First Search (DFS). Returns a Numba typed dictionary mapping packed topological fugacity weights to their respective series expansions. 

The topological weight for the $i$-th node is derived from the net sum of magnetic fluxes:
$$w_i = \sum_{j=1}^{\text{rank}_i} m_{i}[j]$$
These weights are packed into a single 64-bit integer using predetermined shifts and offsets.

**Arguments:**
- `num_nodes` (Integer): Total number of gauge nodes.
- `order_2x` (Integer): Twice the maximum degree of the series expansion.
- `ranks` (Array): Ranks of each gauge node.
- `num_fluxes` (Array): Number of generated flux sectors per node.
- `flux_arr` (Array): Array of local magnetic fluxes.
- `dim2_arr` (Array): Bare monopole dimension contributions per node.
- `coeff_arr` (Array): Polynomial expansion coefficients for dressing factors.
- `edge_u` (Array): Source nodes for quiver edges.
- `edge_v` (Array): Target nodes for quiver edges.
- `edge_w` (Array): Edge weights (multiplicities).
- `edge_t` (Array): Edge types (unitary or orthogonal).
- `offset` (Integer): Array shift offset to avoid negative indices.
- `weight_shifts` (Array): Bit-shift lengths assigned per node.
- `weight_offsets` (Array): Positive offsets to keep net fluxes strictly positive.
- `half_integer` (Integer): Bit shift flag for half-integer dimension adjustments.

```python
import numpy as np
from mqtools.hilbert_series.branches.coulomb.numba_compute import (
    compute_dfs_refined_numba,
)

weight_shifts = np.array([0, 8], dtype=np.int64)
weight_offsets = np.array([0, 0], dtype=np.int64)

res_dfs_ref = compute_dfs_refined_numba(
    num_nodes,
    order_2x,
    ranks,
    num_fluxes,
    flux_arr,
    dim2_arr,
    coeff_arr,
    edge_u,
    edge_v,
    edge_w,
    edge_t,
    offset=0,
    weight_shifts=weight_shifts,
    weight_offsets=weight_offsets,
    half_integer=0,
)
print("Refined Keys:", list(res_dfs_ref.keys()))
```
**Output:**
```text
Refined Keys: [0, 256, 1, 257]
```


### compute_dfs_parallel_refined_numba
Evaluates the refined Coulomb branch Hilbert series via parallelized Depth First Search (DFS). Partitions the state space across multiple threads and aggregates the dictionary of packed topological fugacities.

**Arguments:**
- `num_nodes` (Integer): Total number of gauge nodes.
- `order_2x` (Integer): Twice the maximum degree of the series expansion.
- `ranks` (Array): Ranks of each gauge node.
- `num_fluxes` (Array): Number of generated flux sectors per node.
- `flux_arr` (Array): Array of local magnetic fluxes.
- `dim2_arr` (Array): Bare monopole dimension contributions per node.
- `coeff_arr` (Array): Polynomial expansion coefficients for dressing factors.
- `edge_u` (Array): Source nodes for quiver edges.
- `edge_v` (Array): Target nodes for quiver edges.
- `edge_w` (Array): Edge weights (multiplicities).
- `edge_t` (Array): Edge types (unitary or orthogonal).
- `offset` (Integer): Array shift offset to avoid negative indices.
- `weight_shifts` (Array): Bit-shift lengths assigned per node.
- `weight_offsets` (Array): Positive offsets to keep net fluxes strictly positive.
- `half_integer` (Integer): Bit shift flag for half-integer dimension adjustments.

```python
import numpy as np
from mqtools.hilbert_series.branches.coulomb.numba_compute import (
    compute_dfs_parallel_refined_numba,
)

res_dfs_ref_par = compute_dfs_parallel_refined_numba(
    num_nodes,
    order_2x,
    ranks,
    num_fluxes,
    flux_arr,
    dim2_arr,
    coeff_arr,
    edge_u,
    edge_v,
    edge_w,
    edge_t,
    offset=0,
    weight_shifts=weight_shifts,
    weight_offsets=weight_offsets,
    half_integer=0,
)
print("Parallel Refined Keys:", list(res_dfs_ref_par.keys()))
```
**Output:**
```text
Parallel Refined Keys: [0, 256, 1, 257]
```


### compute_dfs_refined_numba_branch
Evaluates the refined Coulomb branch Hilbert series partitioned by a target branch node via Depth First Search (DFS), retaining topological fugacities mapped to their series expansions.

**Arguments:**
- `num_nodes` (Integer): Total number of gauge nodes.
- `order_2x` (Integer): Twice the maximum degree of the series expansion.
- `ranks` (Array): Ranks of each gauge node.
- `num_fluxes` (Array): Number of generated flux sectors per node.
- `flux_arr` (Array): Array of local magnetic fluxes.
- `dim2_arr` (Array): Bare monopole dimension contributions per node.
- `coeff_arr` (Array): Polynomial expansion coefficients for dressing factors.
- `edge_u` (Array): Source nodes for quiver edges.
- `edge_v` (Array): Target nodes for quiver edges.
- `edge_w` (Array): Edge weights (multiplicities).
- `edge_t` (Array): Edge types (unitary or orthogonal).
- `offset` (Integer): Array shift offset to avoid negative indices.
- `weight_shifts` (Array): Bit-shift lengths assigned per node.
- `weight_offsets` (Array): Positive offsets to keep net fluxes strictly positive.
- `half_integer` (Integer): Bit shift flag for half-integer dimension adjustments.
- `keep_node_flux` (Integer, default=-1): Node index identifying the partitioned branch.

```python
import numpy as np
from mqtools.hilbert_series.branches.coulomb.numba_compute import (
    compute_dfs_refined_numba_branch,
)

res_dfs_ref_branch = compute_dfs_refined_numba_branch(
    num_nodes,
    order_2x,
    ranks,
    num_fluxes,
    flux_arr,
    dim2_arr,
    coeff_arr,
    edge_u,
    edge_v,
    edge_w,
    edge_t,
    offset=0,
    weight_shifts=weight_shifts,
    weight_offsets=weight_offsets,
    half_integer=0,
)
print("Refined Branch Keys:", list(res_dfs_ref_branch.keys()))
```
**Output:**
```text
Refined Branch Keys: [0, 256, 1, 257]
```


### compute_dfs_parallel_refined_numba_branch
Evaluates the refined Coulomb branch Hilbert series partitioned by a target branch node via parallelized Depth First Search (DFS), retaining topological fugacities.

**Arguments:**
- `num_nodes` (Integer): Total number of gauge nodes.
- `order_2x` (Integer): Twice the maximum degree of the series expansion.
- `ranks` (Array): Ranks of each gauge node.
- `num_fluxes` (Array): Number of generated flux sectors per node.
- `flux_arr` (Array): Array of local magnetic fluxes.
- `dim2_arr` (Array): Bare monopole dimension contributions per node.
- `coeff_arr` (Array): Polynomial expansion coefficients for dressing factors.
- `edge_u` (Array): Source nodes for quiver edges.
- `edge_v` (Array): Target nodes for quiver edges.
- `edge_w` (Array): Edge weights (multiplicities).
- `edge_t` (Array): Edge types (unitary or orthogonal).
- `offset` (Integer): Array shift offset to avoid negative indices.
- `weight_shifts` (Array): Bit-shift lengths assigned per node.
- `weight_offsets` (Array): Positive offsets to keep net fluxes strictly positive.
- `half_integer` (Integer): Bit shift flag for half-integer dimension adjustments.
- `keep_node_flux` (Integer, default=-1): Node index identifying the partitioned branch.

```python
import numpy as np
from mqtools.hilbert_series.branches.coulomb.numba_compute import (
    compute_dfs_parallel_refined_numba_branch,
)

res_dfs_ref_par_branch = compute_dfs_parallel_refined_numba_branch(
    num_nodes,
    order_2x,
    ranks,
    num_fluxes,
    flux_arr,
    dim2_arr,
    coeff_arr,
    edge_u,
    edge_v,
    edge_w,
    edge_t,
    offset=0,
    weight_shifts=weight_shifts,
    weight_offsets=weight_offsets,
    half_integer=0,
)
print("Parallel Refined Branch Keys:", list(res_dfs_ref_par_branch.keys()))
```
**Output:**
```text
Parallel Refined Branch Keys: []
```
