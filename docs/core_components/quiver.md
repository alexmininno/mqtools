# Module: `mqtools.quiver`

**Required Modules:** `mqtools.quiver`

The `Quiver` class encapsulates the physical representation of quiver gauge theories. It extends foundational graph structures with physical observables like moduli space dimensions and gauge node balances.

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

## Initialization

### `__init__(self, node_list, edges_list, strict=False, graph_type="A")`
Initializes the quiver configuration from a list of `QuiverNode` objects and edges.

**Arguments:**
- `node_list` (`List[QuiverNode]`): List of `QuiverNode` objects.
- `edges_list` (`List[Union[Tuple[int, int], Tuple[int, int, int]]]`): List of edges.
- `strict` (`bool`, optional): If True, triggers strict validation of the quiver properties. Defaults to False.

**Example Usage:**
```python
from mqtools.quiver import Quiver, QuiverNode

# Define a U(2) gauge node and a U(3) flavor node connected by multiplicity 1
nodes = [QuiverNode(rank=2), QuiverNode(rank=3, is_flavor=True)]
edges = [(0, 1, 1)]
q = Quiver(nodes, edges)

print(f"Number of nodes: {q.n}")
# Output: Number of nodes: 2
```

## Physical Observables

### `dim_hb(self)`
A convenient wrapper around `physics.dim_hb(self)`. Computes the dimension of the Higgs Branch $\dim \mathcal{H}$.
*(Note: `dimHB` is preserved as a temporary backward-compatibility alias and will be removed in a future release).*
For the full mathematical formulation, including differences between unitary and orthosymplectic quivers, please refer to the [`physics` documentation](../physical_properties/physics.md#dim_hb).

**Example Usage:**
```python
print(f"dim_hb: {q.dim_hb()}")
# Output: dim_hb: 2
```

### `dim_cb(self)`
A convenient wrapper around `physics.dim_cb(self)`. Computes the dimension of the Coulomb Branch $\dim \mathcal{C}$.
*(Note: `dimCB` is preserved as a temporary backward-compatibility alias and will be removed in a future release).*
For the full mathematical formulation and decoupling rules, please refer to the [`physics` documentation](../physical_properties/physics.md#dim_cb).

**Example Usage:**
```python
print(f"dim_cb: {q.dim_cb()}")
# Output: dim_cb: 2
```

### `compute_excess(self)`
Assigns the balance (excess) number $e$ to all gauge nodes. For a node of rank $N_c$ and fundamental flavor rank $N_f = \sum_{v \sim u} w_{uv} N_v$:
- $U(N_c)$: $e = N_f - 2N_c$
- $SO(N_c)$: $e = \frac{N_f}{2} - N_c + 1$
- $USp(2N_c)$: $e = \frac{N_f}{2} - 2N_c - 1$

**Example Usage:**
```python
# By default, compute_excess is called during __init__
print(f"Excess: {q.nodes[0].excess_number}")
# Output: Excess: -1
```

### `classify_quiver(self)`
Returns the classification of the quiver based on excess numbers: `Good` ($e \ge 0$), `Ugly` ($e = -1$), or `Bad` ($e \le -2$).

**Example Usage:**
```python
print(f"Classification: {q.classify_quiver()}")
# Output: Classification: Ugly
```

### `validate_excess(self, strict=False)`
Validates if the quiver contains underbalanced gauge nodes. If `strict=True`, it raises an exception when underbalanced nodes are detected.

**Arguments:**
- `strict` (`bool`, optional): If True, raises a ValueError when underbalanced nodes are present. Defaults to False.

**Example Usage:**
```python
try:
    q.validate_excess(strict=True)
except ValueError as e:
    print(f"Error: {e}")
# Output: Error: This is an underbalanced quiver. See nodes: [0]
```

## Graph Operations

### `compute_connection(self)`
Evaluates and assigns the number of connected components in the quiver graph to `self.ncc`.

**Example Usage:**
```python
q.compute_connection()
print(f"Connected components: {q.ncc}")
# Output: Connected components: 1
```

### `drop_zeros(self)`
Purges rank-zero nodes and re-evaluates connectivity and excess numbers.

**Example Usage:**
```python
nodes2 = [
    QuiverNode(rank=1),
    QuiverNode(rank=0),
    QuiverNode(rank=1, is_flavor=True),
]
edges2 = [(0, 1), (1, 2)]
q2 = Quiver(nodes2, edges2)
print(f"Nodes before: {q2.n}")
q2.drop_zeros()
print(f"Nodes after: {q2.n}")
# Output:
# Nodes before: 3
# Nodes after: 2
```

### `unframe(self)`
The `unframe` method maps a framed magnetic quiver $\mathcal{Q}$ to its unframed form $\widetilde{\mathcal{Q}}$. This operation substitutes the non-compact flavor symmetries with a compact, decoupled center-of-mass $\text{U}(1)$ gauge node. The algorithm preserves all internal gauge nodes in their original sequence. Flavor nodes are excised. In their place, a single $\text{U}(1)$ gauge node is introduced. To preserve the total number of hypermultiplets in the moduli space, the algorithm rescales the incident edge weights. An edge of weight $w$ terminating on a flavor node of rank $r_f$ becomes an edge of weight $w r_f$ connected to the new $\text{U}(1)$ node. This rescaling ensures the hypermultiplet count $w r_g r_f$ is strictly conserved in the unframed limit. If $\mathcal{Q}$ is already unframed, the method returns a deep copy.

**Example Usage:**
```python
from mqtools.quiver import Quiver
from mqtools.core import QuiverNode

q = Quiver(
    node_list=[
        QuiverNode(rank=2, is_flavor=False, algebra="U"),
        QuiverNode(rank=3, is_flavor=True, algebra="U"),
    ],
    edges_list=[(0, 1, 1)],
)
q_unframed = q.unframe()

print(f"Unframed Nodes: {[node.rank for node in q_unframed.nodes]}")
print(f"Unframed Edges: {list(q_unframed.graph.edges(data=True))}")
# Output:
# Unframed Nodes: [2, 1]
# Unframed Edges: [(0, 1, {'weight': 3})]
```

### `is_star_shaped(self)`
Performs a structural check to determine if the quiver topology is star-shaped.

**Example Usage:**
```python
# D4 quiver (central node 0, three branches of length 1)
nodes = [QuiverNode(rank=2)] * 4
edges = [(0, 1), (0, 2), (0, 3)]
q = Quiver(nodes, edges)

print(f"Is star shaped: {q.is_star_shaped()}")
# Output: Is star shaped: True
```

### `get_generating_partitions(self)`
Recovers the partitions $\rho$ that generate the tails (legs) connected to the central node for star-shaped quivers.

**Example Usage:**
```python
parts = q.get_generating_partitions()
print(f"Partitions: {parts}")
# Output: Partitions: [[2], [2], [2]]
```

### `get_subgroups(self)`
Computes the structural automorphism group of the quiver and returns a list of all closed subgroups (permutations).

**Example Usage:**
```python
subgroups = q.get_subgroups()
print(f"Subgroups count: {len(subgroups)}")
print(f"Subgroups: {subgroups}")
# Output:
# Subgroups count: 6
# Subgroups: [[[]], [[], [(1, 3)]], [[], [(2, 3)]], [[(1, 2)], []], [[], [(1, 2, 3)], [(1, 3, 2)]], [[(1, 2)], [], [(2, 3)], [(1, 3, 2)], [(1, 3)], [(1, 2, 3)]]]
```

### `get_wl_hash(self, include_rebalancing=True)`
Computes the Weisfeiler--Lehman graph hash of the quiver, encoding node ranks, flavor flags, edge multiplicities, and optionally rebalancing flags.

**Arguments:**
- `include_rebalancing` (`bool`, default `True`): Whether to include `is_rebalancing` in the node label attribute.

**Example Usage:**
```python
q1 = Quiver([QuiverNode(2), QuiverNode(1, is_flavor=True)], [(0, 1, 1)])
q2 = Quiver([QuiverNode(1, is_flavor=True), QuiverNode(2)], [(0, 1, 1)])

print(f"Method hash match: {q1.get_wl_hash() == q2.get_wl_hash()}")
# Output: Method hash match: True
```

### `is_isomorphic(self, other, include_rebalancing=True)`
Checks whether the quiver is graph-isomorphic to `other` while preserving node ranks, flavor flags, edge multiplicities, and optionally rebalancing flags.

**Arguments:**
- `other` (`Quiver`): The quiver to compare against.
- `include_rebalancing` (`bool`, default `True`): Whether node matching requires matching `is_rebalancing` flags.

**Example Usage:**
```python
print(f"Method isomorphic: {q1.is_isomorphic(q2)}")
# Output: Method isomorphic: True
```

