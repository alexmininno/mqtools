# `mqtools.core`

**Required Modules:** `mqtools.core`

This module provides the core data structures for representing quiver gauge theories. It defines `QuiverNode`, which encapsulates the physical data of a single gauge or flavor node, and `Quiver`, which implements the graph structure of the theory.

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

### `QuiverNode`

The `QuiverNode` class stores the rank, gauge algebra (such as $\text{U}$, $\text{SO}$, or $\text{USp}$), and physical characteristics such as flavor labels.

#### `N`

Computes the fundamental dimension $N$ associated with the node's rank $r$ and its gauge algebra. 

For a gauge node with algebra $\mathfrak{g}$ and rank $r$, the dimension $N$ of the fundamental representation is:
\begin{equation}
    N = \begin{cases}
    r & \text{if } \mathfrak{g} = \text{U} \\
    2r & \text{if } \mathfrak{g} = \text{USp} \\
    2r + \epsilon & \text{if } \mathfrak{g} = \text{SO}
    \end{cases}
\end{equation}
where $\epsilon \in \{0, 1\}$ parameterizes the parity for orthogonal algebras ($\text{SO(even)}$ versus $\text{SO(odd)}$ groups).

**Example Usage:**
```python
from mqtools.core import QuiverNode
u_node = QuiverNode(rank=3, algebra="U")
so_node_odd = QuiverNode(rank=2, algebra="SO", epsilon=1)
usp_node = QuiverNode(rank=2, algebra="USp")

print(f"U(3) N: {u_node.N}")
print(f"SO(5) N: {so_node_odd.N}")
print(f"USp(4) N: {usp_node.N}")
```
Output:
```text
U(3) N: 3
SO(5) N: 5
USp(4) N: 4
```

### `Quiver`

The `Quiver` class implements the quiver graph, leveraging `networkx.Graph` for the internal representation. Edges represent bifundamental hypermultiplets or topological connections between the nodes.

#### `__init__`

Initializes the quiver structure from a list of `QuiverNode` objects (or integer ranks, which default to $\text{U}(r)$ nodes) and a list of weighted edges. The edges specify the number of hypermultiplets transforming in the bifundamental representation of the adjacent nodes.

**Arguments:**
- `node_list` (`List[QuiverNode]`): List of `QuiverNode` objects or integers (which will be cast to ranks).
- `edges_list` (`List[Union[Tuple[int, int], Tuple[int, int, int]]]`): List of edges. Each edge can be a tuple `(u, v)` (default weight 1) or `(u, v, weight)`.
- `strict_validation` (`bool`, optional): If True, triggers strict validation of the quiver properties (implemented in subclasses). Defaults to False.

#### `n`

Returns the total number of nodes in the quiver graph. This corresponds to the total number of distinct gauge and flavor factors in the theory.

**Example Usage:**
```python
from mqtools.core import Quiver, QuiverNode

nodes = [QuiverNode(rank=3), QuiverNode(rank=2), QuiverNode(rank=4)]
edges = [(0, 1, 1), (1, 2, 2)]
q = Quiver(node_list=nodes, edges_list=edges)

print(f"Quiver n: {q.n}")
```
Output:
```text
Quiver n: 3
```

#### `nodes`

Returns the ordered list of `QuiverNode` objects sorted by their graph indices.

**Example Usage:**
```python
from mqtools.core import Quiver, QuiverNode

nodes = [QuiverNode(rank=3), QuiverNode(rank=2)]
edges = [(0, 1, 1)]
q = Quiver(node_list=nodes, edges_list=edges)

print(f"Quiver nodes ranks: {[node.rank for node in q.nodes]}")
```
Output:
```text
Quiver nodes ranks: [3, 2]
```

#### `get_adj_matrix`

Computes the adjacency matrix representation of the quiver diagram. The matrix elements $A_{ij}$ correspond to the number of bifundamental hypermultiplets between node $i$ and node $j$. Absent edges are populated with positive infinity (`np.inf`), and the diagonal elements are zero unless $w_{ii}\neq 0$.

\begin{equation}
    A_{ij} = \begin{cases}
    w_{ij} & \text{if an edge exists between } i \text{ and } j \text{ with weight } w_{ij} \\
    0 & \text{if } i = j \text{ unless $w_{ii}\neq 0$}\\
    \infty & \text{otherwise}
    \end{cases}
\end{equation}

**Example Usage:**
```python
from mqtools.core import Quiver, QuiverNode

nodes = [QuiverNode(rank=3), QuiverNode(rank=2), QuiverNode(rank=4)]
edges = [(0, 1, 1), (1, 2, 2)]
q = Quiver(node_list=nodes, edges_list=edges)

adj = q.get_adj_matrix()
for row in adj:
    print(row)
```
Output:
```text
[0.0, 1.0, inf]
[1.0, 0.0, 2.0]
[inf, 2.0, 0.0]
```

#### `drop_zeros`

Removes any node $v$ from the quiver graph where its associated rank is identically zero, $r_v = 0$. After removal, the remaining vertices are re-indexed consecutively from $0$ to $M-1$, where $M$ is the number of non-zero nodes.

**Example Usage:**
```python
from mqtools.core import Quiver, QuiverNode

nodes = [
    QuiverNode(rank=3),
    QuiverNode(rank=0),
    QuiverNode(rank=4)
]
edges = [(0, 1, 1), (1, 2, 1), (0, 2, 1)]
q = Quiver(node_list=nodes, edges_list=edges)

print(f"Initial nodes: {[node.rank for node in q.nodes]}")
q.drop_zeros()
print(f"Nodes after drop_zeros: {[node.rank for node in q.nodes]}")
```
Output:
```text
Initial nodes: [3, 0, 4]
Nodes after drop_zeros: [3, 4]
```
