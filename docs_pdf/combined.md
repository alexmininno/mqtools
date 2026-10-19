# Welcome to mqtools

`mqtools` is a Python package designed for working with magnetic quivers, their deformations, and the computation of their physical and mathematical properties (such as Hilbert Series, Hasse diagrams, and nilpotent orbit classifications).

## Structure of the Documentation

This documentation is organized into macrocategories reflecting the modular architecture of the package:

1. **[Core Components](core_components/core.md)**: Fundamental classes such as the `Quiver` object, basic graph operations, and multi-processing queue utilities.
2. **[Physical Properties & Analysis](physical_properties/physics.md)**: Functions to compute and analyze physical quantities associated with magnetic quivers, as well as plotting tools.
3. **[Quiver Generation](quiver_generation/dynkin.md)**: Automated generation of databases of magnetic quivers using varied algorithms (e.g., merging, nilpotent orbit searches).
4. **[Quiver Deformations](quiver_deformations/base.md)**: Tools to apply quiver subtractions and phase deformations to magnetic quivers.
5. **[Hasse Diagrams](hasse_diagrams/base.md)**: Classes and functions to map out the partially ordered set of phases and transitions.
6. **[Hilbert Series](hilbert_series/coulomb_branch_core.md)**: Computations of the Coulomb branch and Higgs branch Hilbert series.
7. **[Lie Algebras](lie_algebras/characters.md)**: Group theory and algebraic structures required for character manipulations and representation theory.
8. **[Nilpotent Orbits](nilpotent_orbits/nilpotent_orbits.md)**: Mathematical tools specifically tailored for the classification and handling of nilpotent orbits.
9. **[Index Computation](index_computation/plethystics.md)**: Utility functions for indices, plethystic exponentials, and factorization operations.

Navigate using the sidebar to dive deep into each topic.


---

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

nodes = [QuiverNode(rank=3), QuiverNode(rank=0), QuiverNode(rank=4)]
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


---

# Module: `mqtools.quiver`

**Required Modules:** `mqtools.quiver`

The `Quiver` class encapsulates the physical representation of quiver gauge theories. It extends foundational graph structures with physical observables like moduli space dimensions and gauge node balances.

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

## Initialization

### `__init__(self, node_list, edges_list, strict_validation=False)`
Initializes the quiver configuration from a list of `QuiverNode` objects and edges.

**Arguments:**
- `node_list` (`List[QuiverNode]`): List of `QuiverNode` objects.
- `edges_list` (`List[Union[Tuple[int, int], Tuple[int, int, int]]]`): List of edges.
- `strict_validation` (`bool`, optional): If True, triggers strict validation of the quiver properties. Defaults to False.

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
Computes the dimension of the Higgs Branch $\dim \mathcal{H}$. This counts the number of hypermultiplets minus the dimension of the gauge group, adjusting for the overall decoupled $U(1)$ when flavors are present. 
*(Note: `dimHB` is preserved as a temporary backward-compatibility alias and will be removed in a future release).*
For purely unitary quivers with flavors:
$$ \dim \mathcal{H} = \sum_{e = (u,v)} w_{uv} N_u N_v - \sum_{v \in \text{gauge}} N_v^2 $$
For orthosymplectic quivers, the dimension explicitly tracks half-hypermultiplets, symmetric/antisymmetric representations, and the associated sign shifts per algebra.

**Example Usage:**
```python
print(f"dim_hb: {q.dim_hb()}")
# Output: dim_hb: 2
```

### `dim_cb(self)`
Computes the dimension of the Coulomb Branch $\dim \mathcal{C}$. This measures the rank of the global gauge group, accounting for $U(1)$ center decoupling if no flavors couple to the theory:
*(Note: `dimCB` is preserved as a temporary backward-compatibility alias and will be removed in a future release).*
$$ \dim \mathcal{C} = \sum_{v \in \text{gauge}} \text{rank}(v) - \delta_{\text{decouple}} $$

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


---

# Module: `mqtools.queue`

**Required Modules:** `mqtools.queue`, `os`, `tempfile`

The `mqtools.queue` module implements the disk-backed data structures for large-scale breadth-first search (BFS) state-space exploration. It manages serialized states directly on disk to bypass memory limitations when evaluating states at fixed $N$ and $\text{dim}(\mathcal{H}_{H})$.

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

## Class: `DiskQueue`

The `DiskQueue` class implements a disk-backed queue for BFS level-order traversals.

### `__init__`

The constructor allocates binary files within a specified directory: one representing the current level of exploration and one for accumulating the descendant states.

The initialization establishes the discrete state-space levels governed by fixed values of $N$ and $\text{dim}(\mathcal{H}_{H})$. We denote the set of states at the current depth $d$ as $\mathcal{Q}^{(d)}_{\text{current}}$, and the descendants forming the next layer as $\mathcal{Q}^{(d+1)}_{\text{next}}$. The constructor prepares the initial condition:
\begin{equation}
\mathcal{Q}_{\text{next}} = \emptyset, \quad \mathcal{Q}_{\text{current}} = \emptyset \, .
\end{equation}

**Arguments:**
- `directory` (`str`): The directory to store the queue files.
- `n_val` (`int`): Central node rank.
- `hb` (`int`): Higgs branch dimension.

**Example Usage:**
```python
import os
import tempfile
from mqtools.queue import DiskQueue

temp_dir = tempfile.mkdtemp()
queue = DiskQueue(directory=temp_dir, n_val=4, hb=10)
print(f"Queue directory created: {os.path.exists(temp_dir)}")
print(f"Initial length: {len(queue)}")
```
**Output:**
```
Queue directory created: True
Initial length: 0
```

### `enqueue`

This method writes a new state into the subsequent BFS layer. It serializes the state to disk and increments the internal state counter.

For a generated state $s$, the method performs the union operation into the descendant layer:
\begin{equation}
\mathcal{Q}^{(d+1)}_{\text{next}} \to \mathcal{Q}^{(d+1)}_{\text{next}} \cup \{ s \} \, .
\end{equation}
The internal state tracks the cardinality $|\mathcal{Q}^{(d+1)}_{\text{next}}|$.

**Arguments:**
- `item` (`Any`): The item to add to the next layer queue.

**Example Usage:**
```python
queue.enqueue({"node": 1, "data": "A"})
queue.enqueue({"node": 2, "data": "B"})
queue.enqueue({"node": 3, "data": "C"})
queue.enqueue({"node": 4, "data": "D"})
queue.enqueue({"node": 5, "data": "E"})
print(f"Length after enqueue: {len(queue)}")
```
**Output:**
```
Length after enqueue: 5
```

### `swap_layers`

This method advances the BFS depth. It rotates the file handles, deleting the exhausted current layer and renaming the subsequent layer file to become the new active layer.

The method performs the discrete level transition $d \to d+1$ via the replacement:
\begin{equation}
\mathcal{Q}^{(d+1)}_{\text{current}} = \mathcal{Q}^{(d+1)}_{\text{next}}, \quad \mathcal{Q}^{(d+2)}_{\text{next}} = \emptyset \, .
\end{equation}
It evaluates the condition $|\mathcal{Q}^{(d+1)}_{\text{current}}| > 0$ to determine if the traversal continues.

**Example Usage:**
```python
has_items = queue.swap_layers()
print(f"Swap successful (items exist): {has_items}")
```
**Output:**
```
Swap successful (items exist): True
```

### `fetch_batch`

This method retrieves a continuous subset of states from the current processing layer. It sequentially reads the current file until an `EOFError` is encountered.

Let $b$ denote the batch size. We extract a subset $\mathcal{B} \subset \mathcal{Q}^{(d)}_{\text{current}}$ such that $|\mathcal{B}| \leq b$, and subsequently update the active layer:
\begin{equation}
\mathcal{Q}^{(d)}_{\text{current}} \to \mathcal{Q}^{(d)}_{\text{current}} \setminus \mathcal{B} \, .
\end{equation}

**Arguments:**
- `batch_size` (`int`): The maximum number of items to fetch.

**Example Usage:**
```python
batch1 = queue.fetch_batch(2)
print(f"Batch 1 (size 2): {batch1}")

batch2 = queue.fetch_batch(2)
print(f"Batch 2 (size 2): {batch2}")

batch3 = queue.fetch_batch(2)
print(f"Batch 3 (size 2, only 1 left): {batch3}")
```
**Output:**
```
Batch 1 (size 2): [{'node': 1, 'data': 'A'}, {'node': 2, 'data': 'B'}]
Batch 2 (size 2): [{'node': 3, 'data': 'C'}, {'node': 4, 'data': 'D'}]
Batch 3 (size 2, only 1 left): [{'node': 5, 'data': 'E'}]
```

### `cleanup`

This method closes all file handles and deletes the binary files from the disk.

It implements the strict annihilation of both state sets:
\begin{equation}
\mathcal{Q}_{\text{current}} = \emptyset, \quad \mathcal{Q}_{\text{next}} = \emptyset \, .
\end{equation}

**Example Usage:**
```python
queue.cleanup()
print("Done.")
```
**Output:**
```
Done.
```


---

# Module: `mqtools.utils`

**Required Modules:** `mqtools.utils`

This module provides utility functions used throughout the `mqtools` package. 

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

### `sort_algebra_labels`

The function `sort_algebra_labels` orders Lie algebra labels (e.g., A1, D4, E6^(1)) according to standard mathematical conventions. The algorithm maps each algebra family to a priority rank $p$, assigns a binary index $a$ to separate finite and affine algebras, and resolves remaining degeneracies via lexicographical string comparison.

We define a sorting function for a set of Lie algebra labels. Let $\lambda$ denote an algebra label. The algorithm evaluates a sorting tuple 
\begin{equation}
K(\lambda) = (p(\lambda), a(\lambda), \lambda),
\end{equation}
where $p(\lambda)$ assigns a priority index to the algebra family and $a(\lambda) \in \{0,1\}$ designates whether the algebra is finite or affine. The priority index is given by
\begin{equation}
p(\lambda) = \begin{cases}
1, & \text{if } \lambda \text{ is of type A,} \\
2, & \text{if } \lambda \text{ is of type D,} \\
3, & \text{if } \lambda \text{ is of type E,} \\
4, & \text{if } \lambda \text{ is of type C,} \\
5, & \text{if } \lambda \text{ is of type B,} \\
6, & \text{if } \lambda \text{ is of type F,} \\
7, & \text{if } \lambda \text{ is of type G,} \\
8, & \text{otherwise.}
\end{cases}
\end{equation}
The affine index $a(\lambda)$ is defined as
\begin{equation}
a(\lambda) = \begin{cases}
1, & \text{if } \lambda \text{ contains } \text{\textasciicircum}(1), \\
0, & \text{otherwise.}
\end{cases}
\end{equation}
The labels are ordered according to the standard lexicographical ordering of the tuple $K(\lambda)$.

**Arguments:**
- `labels` (`List[str]`): A list of algebra labels to sort.

#### Example Usage

```python
from mqtools.utils import sort_algebra_labels

labels = [
    "E6^(1)",
    "A1",
    "D4",
    "B3",
    "F4",
    "G2",
    "E8",
    "A2",
    "C3^(1)",
    "A1^(1)",
]
sorted_labels = sort_algebra_labels(labels)
print(f"Original: {labels}")
print(f"Sorted: {sorted_labels}")
```

**Output:**
```text
Original: ['E6^(1)', 'A1', 'D4', 'B3', 'F4', 'G2', 'E8', 'A2', 'C3^(1)', 'A1^(1)']
Sorted: ['A1', 'A2', 'A1^(1)', 'D4', 'E8', 'E6^(1)', 'C3^(1)', 'B3', 'F4', 'G2']
```


---

# `mqtools.physics`

**Required Modules:** `mqtools.physics`, `mqtools.core`

The `mqtools.physics` module computes physical properties of quiver gauge theories: node balance, Coulomb branch dimension, Higgs branch dimension, and global classification.

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

### `compute_excess`

`compute_excess` evaluates the balance of flavors at each node of a quiver and assigns this value to the `excess_number` attribute of the node data.

The excess $e_v$ for a gauge node $v$ measures the number of flavors minus the fundamental dimension of the gauge group. The formulas read
\begin{equation}
    e_v = 
    \begin{cases}
        N_f - 2N & \text{for } \text{U}(N) \\
        \frac{N_f}{2} - N + 1 & \text{for } \text{SO}(N) \\
        \frac{N_f}{2} - 2N - 1 & \text{for } \text{USp}(2N)
    \end{cases}
\end{equation}
where $N_f$ is the sum of fundamental dimensions of all neighboring nodes, weighted by edge multiplicities.

**Arguments:**
- `quiver` (`Quiver`): The quiver object to update.

**Example Usage:**

```python
from mqtools.core import Quiver, QuiverNode
from mqtools.physics import compute_excess

gauge_node = QuiverNode(rank=2, algebra="U", is_flavor=False)
flavor_node = QuiverNode(rank=4, algebra="U", is_flavor=True)
q = Quiver([gauge_node, flavor_node], [(0, 1, 1)])

compute_excess(q)

for i, data in q.graph.nodes(data=True):
    print(
        f"Node {i} (Flavor={data['data'].is_flavor}, rank={data['data'].rank}): excess = {data['data'].excess_number}"
    )
```

**Output:**
```text
Node 0 (Flavor=False, rank=2): excess = 0
Node 1 (Flavor=True, rank=4): excess = -6
```

### `dim_cb`

`dim_cb` computes the dimension of the Coulomb branch of a quiver gauge theory $\mathcal{T}$.

For purely unitary quivers with at least one flavor node, the dimension is given by
\begin{equation}
    \dim \mathcal{C}(\mathcal{T}) = \sum_{v \in \text{gauge}} \text{rank}(v)\,.
\end{equation}
If the theory contains no flavor nodes, an overall $\text{U}(1)$ decouples, yielding $\dim \mathcal{C}(\mathcal{T}) = \sum \text{rank}(v) - 1$. For orthosymplectic quivers, no such decoupling occurs.

**Arguments:**
- `quiver` (`Quiver`): The quiver object.

**Example Usage:**

```python
from mqtools.core import Quiver, QuiverNode
from mqtools.physics import dim_cb

gauge_node = QuiverNode(rank=2, algebra="U", is_flavor=False)
flavor_node = QuiverNode(rank=4, algebra="U", is_flavor=True)
q = Quiver([gauge_node, flavor_node], [(0, 1, 1)])

cb_dim = dim_cb(q)
print(f"Coulomb branch dimension: {cb_dim}")
```

**Output:**
```text
Coulomb branch dimension: 2
```

### `dim_hb`

`dim_hb` computes the quaternionic dimension of the Higgs branch of a quiver theory $\mathcal{T}$.

Fundamentally, the dimension is determined by the difference between the number of hypermultiplets $n_H$ and vector multiplets $n_V$:
\begin{equation}
    \dim \mathcal{H}(\mathcal{T}) = n_H - (n_V + \delta_{\text{U}(1)})\,,
\end{equation}
where $\delta_{\text{U}(1)} = -1$ if the theory is purely unitary without flavors (to account for the decoupling of the overall $\text{U}(1)$ center), and $0$ otherwise. 

**Unitary Theories:**
For purely $\text{U}(N)$ gauge groups, the multiplets evaluate to
\begin{equation}
    n_H = \sum_{\substack{e=(u,v) \\ u \neq v}} w_e N_u N_v + \sum_{v \in \text{gauge}} A_{vv} N_v^2\,, \qquad n_V = \sum_{v \in \text{gauge}} N_v^2\,,
\end{equation}
where $N_v$ is the rank of the node and $A_{vv}$ denotes the number of self-loops (adjoint hypermultiplets) at node $v$.

**Orthosymplectic Theories:**
For $\text{SO}/\text{USp}$ gauge groups, the multiplets are specified using the node rank $r_v$, orthogonal parity $\epsilon_v \in \{0,1\}$, and algebra signature $s_v$ ($s_v = 1$ for $\text{USp}$ and $s_v = -1$ for $\text{SO}$):
\begin{equation}
    n_H = \sum_{\substack{e=(u,v) \\ u \neq v}} \frac{1}{2} w_e (2r_u + \epsilon_u)(2r_v + \epsilon_v) + \sum_{v \in \text{gauge}} A_{vv} r_v(2r_v + s_v + 2\epsilon_v)\,,
\end{equation}
\begin{equation}
    n_V = \sum_{v \in \text{gauge}} r_v(2r_v + s_v + 2\epsilon_v)\,.
\end{equation}
The codebase evaluates the net combination $(n_H - n_V)$ directly to rigorously track half-hypermultiplets, raising an exception for anomalous theories that yield fractional dimensions.

**Arguments:**
- `quiver` (`Quiver`): The quiver object.

**Example Usage:**

```python
from mqtools.core import Quiver, QuiverNode
from mqtools.physics import dim_hb

gauge_node = QuiverNode(rank=2, algebra="U", is_flavor=False)
flavor_node = QuiverNode(rank=4, algebra="U", is_flavor=True)
q = Quiver([gauge_node, flavor_node], [(0, 1, 1)])

hb_dim = dim_hb(q)
print(f"Higgs branch dimension: {hb_dim}")
```

**Output:**
```text
Higgs branch dimension: 4
```

### `validate_excess`

`validate_excess` scans the quiver to ensure no gauge node is underbalanced (i.e., has an excess strictly less than $0$). If the argument `strict` is set to `True`, it raises a `ValueError` upon detecting an underbalanced node.

**Arguments:**
- `quiver` (`Quiver`): The quiver object.
- `strict` (`bool`, optional): If True, raises a ValueError when underbalanced nodes are found. Defaults to False.

**Example Usage:**

```python
from mqtools.core import Quiver, QuiverNode
from mqtools.physics import validate_excess, compute_excess

bad_gauge = QuiverNode(rank=3, algebra="U", is_flavor=False)
bad_flavor = QuiverNode(rank=2, algebra="U", is_flavor=True)
q_bad = Quiver([bad_gauge, bad_flavor], [(0, 1, 1)])

compute_excess(q_bad)

try:
    validate_excess(q_bad, strict=True)
except Exception as e:
    print(f"Exception: {e}")
```

**Output:**
```text
Exception: This is an underbalanced quiver. See nodes: [0]
```

### `classify_quiver`

`classify_quiver` determines the classification of a quiver theory $\mathcal{T}$ based on the balance of its gauge nodes. The classifications are:
- `Good`: All gauge nodes have $e_v \ge 0$.
- `Ugly`: At least one gauge node has $e_v = -1$, and none have $e_v < -1$.
- `Bad`: At least one gauge node has $e_v < -1$.

**Arguments:**
- `quiver` (`Quiver`): The quiver object to classify.

**Example Usage:**

```python
from mqtools.core import Quiver, QuiverNode
from mqtools.physics import classify_quiver, compute_excess

gauge_node = QuiverNode(rank=2, algebra="U", is_flavor=False)
flavor_node = QuiverNode(rank=4, algebra="U", is_flavor=True)
q = Quiver([gauge_node, flavor_node], [(0, 1, 1)])
compute_excess(q)

classification = classify_quiver(q)
print(f"Quiver classification: {classification}")
```

**Output:**
```text
Quiver classification: Good
```


---

# Analysis

**Required Modules:** `mqtools.analysis`, `mqtools.core`

The `mqtools.analysis` module evaluates the structural and topological properties of a quiver $\mathcal{Q}$.

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

### compute_connection

We isolate the disjoint components of a given quiver $\mathcal{Q}$. The topology of the quiver is described by its adjacency matrix $A_{ij}$. We assign a discrete label $c_i$ to each node $i$, representing its connected component. This is equivalent to determining the kernel of the graph Laplacian $L$, where
$$
L_{ij} = d_i \delta_{ij} - A_{ij} \, ,
$$
with $d_i = \sum_j A_{ij}$ being the node degree. Disconnected subquivers correspond to decoupled physical sectors. 

**Arguments:**
- `quiver` (`Quiver`): The quiver object.

```python
from mqtools.core import Quiver
from mqtools.analysis import compute_connection

# Define a disconnected quiver with two A_2 components
edges = [[0, 1], [2, 3]]
nodes = [1, 1, 1, 1]
q = Quiver(nodes, edges)

ncc = compute_connection(q)
print("Disconnected components:", ncc)
```
```text
Disconnected components: 2
```

### find_center_node

For star-shaped quivers, a central node $i_c$ is characterized by a degree $d_{i_c} \geq 3$. In a linear quiver, we identify the center by maximizing the gauge group rank $N_i$. If multiple branching points exist, the quiver is not a minimal star graph and we return no center. The mathematical condition for a unique branching node $i_c$ in a star quiver is
$$
d_{i_c} \geq 3 \quad \text{and} \quad d_i \leq 2 \quad \forall i \neq i_c \, .
$$

**Arguments:**
- `quiver` (`Quiver`): The quiver object.

```python
from mqtools.core import Quiver
from mqtools.analysis import find_center_node

# Define an E_6 shaped star quiver
edges = [[0, 1], [0, 2], [2, 3], [0, 4], [4, 5]]
nodes = [3, 1, 2, 1, 2, 1]
q = Quiver(nodes, edges)

center = find_center_node(q)
print("Center node index:", center)
```
```text
Center node index: 0
```

### is_star_shaped

A quiver is defined to be star-shaped if its graph is a tree (acyclic and connected), simply-laced (all edges have unit weight $A_{ij} = 1$), and contains at most one branching node $i_c$ satisfying $d_{i_c} \geq 3$. This constraint identifies quiver theories that emerge from $T[\text{SU}(N)]$ or $T_{\rho}^{\sigma}[\text{SU}(N)]$ constructions.

**Arguments:**
- `quiver` (`Quiver`): The quiver object.

```python
from mqtools.core import Quiver
from mqtools.analysis import is_star_shaped

edges = [[0, 1], [0, 2], [2, 3], [0, 4], [4, 5]]
nodes = [3, 1, 2, 1, 2, 1]
q = Quiver(nodes, edges)

print("Is star shaped:", is_star_shaped(q))
```
```text
Is star shaped: True
```

### get_legs_lengths

For a star-shaped quiver with central node $i_c$, removing $i_c$ decomposes the quiver into a set of disconnected linear subquivers, denoted as legs. The lengths $L_k$ of these legs are the number of nodes in each connected component of the reduced graph $\mathcal{Q} \setminus \{i_c\}$. These leg lengths distinguish between the various Dynkin types.

**Arguments:**
- `quiver` (`Quiver`): The star-shaped quiver object.

```python
from mqtools.core import Quiver
from mqtools.analysis import get_legs_lengths

edges = [[0, 1], [0, 2], [2, 3], [0, 4], [4, 5]]
nodes = [3, 1, 2, 1, 2, 1]
q = Quiver(nodes, edges)

print("Leg lengths:", get_legs_lengths(q))
```
```text
Leg lengths: [1, 2, 2]
```

### is_scaled_affine

We check if the quiver ranks $N_i$ are a uniform integer multiple of the Coxeter labels $a_i$ of an affine Dynkin diagram. We define the greatest common divisor
$$
k = \gcd(\{N_i\}) \, .
$$
The quiver is a non-trivially scaled affine diagram if $k > 1$ and the reduced ranks 
$$
\hat{N}_i = \frac{N_i}{k}
$$
match the Coxeter labels $a_i$ of an affine Dynkin quiver (such as $\hat{A}_n, \hat{D}_n$, or $\hat{E}_n$) with identical topology.

**Arguments:**
- `quiver` (`Quiver`): The quiver object to check.

```python
from mqtools.core import Quiver
from mqtools.analysis import is_scaled_affine

# Scaled affine A_3 with ranks k=2
edges = [[0, 1], [1, 2], [2, 3], [3, 0]]
nodes = [2, 2, 2, 2]
q = Quiver(nodes, edges)

print("Is scaled affine:", is_scaled_affine(q))
```
```text
Is scaled affine: True
```

### is_e_shaped

We match the leg lengths of a star quiver against the known structure of $E$-series Dynkin diagrams. Specifically, an $E_6$ shape requires leg lengths $\{1, 2, 2\}$, an $E_7$ shape requires $\{1, 2, 3\}$, and an $E_8$ shape requires $\{1, 2, 4\}$.

**Arguments:**
- `quiver` (`Quiver`): The star-shaped quiver.
- `series` (`str`): The E-series type to check against (`"E6"`, `"E7"`, or `"E8"`).

```python
from mqtools.core import Quiver
from mqtools.analysis import is_e_shaped

edges = [[0, 1], [0, 2], [2, 3], [0, 4], [4, 5]]
nodes = [3, 1, 2, 1, 2, 1]
q = Quiver(nodes, edges)

print("Is E6 shaped:", is_e_shaped(q, "E6"))
```
```text
Is E6 shaped: True
```

### Functional vs. Object-Oriented Interfaces

The algorithms in this module are implemented as decoupled, standalone functions. This isolates the mathematical machinery of the topological and symmetry analysis from the internal state of the `Quiver` object. Concurrently, these algorithms are bound as methods on the `Quiver` class in the `mqtools.quiver` module to provide a high-level physical interface. 

For instance, the method `Quiver.get_generating_partitions()` is a direct wrapper that evaluates `mqtools.analysis.get_generating_partitions(self)`. Similarly, the method `Quiver.get_subgroups()` evaluates both `get_symmetries(self)` and `find_all_subgroups()` sequentially. 

### get_generating_partitions

For a star-shaped quiver, the gauge group ranks decrease monotonically along each leg $k$ moving away from the central node $i_c$. Let the ranks along a leg be $r^{(k)}_1, r^{(k)}_2, \dots, r^{(k)}_{L_k}$, with $r^{(k)}_0 \equiv N_{i_c}$. The defining integer partition $\rho^{(k)}$ for the leg is constructed from the differences
$$
\rho^{(k)}_j = r^{(k)}_{j-1} - r^{(k)}_j \, , \quad j = 1, \dots, L_k \, ,
$$
followed by the terminal rank $\rho^{(k)}_{L_k+1} = r^{(k)}_{L_k}$. We truncate any $\rho^{(k)}_j \leq 0$. These partitions classify the nilpotent orbits associated with the superconformal field theory global symmetries. 

**Arguments:**
- `quiver` (`Quiver`): The star-shaped quiver.

```python
from mqtools.core import Quiver
from mqtools.analysis import get_generating_partitions

edges = [[0, 1], [0, 2], [2, 3], [0, 4], [4, 5]]
nodes = [3, 1, 2, 1, 2, 1]
q = Quiver(nodes, edges)

print("Generating partitions:", get_generating_partitions(q))
```
```text
Generating partitions: [[2, 1], [1, 1, 1], [1, 1, 1]]
```

### get_symmetries

An automorphism of a quiver $\mathcal{Q}$ is a permutation $\sigma \in S_n$ of the nodes that preserves the gauge ranks, the flavor nodes, and the adjacency matrix
$$
N_{\sigma(i)} = N_i \, , \quad A_{\sigma(i)\sigma(j)} = A_{ij} \, .
$$
We compute the generators of this discrete automorphism group $\text{Aut}(\mathcal{Q})$, representing them as disjoint cycles. These discrete symmetries directly correspond to outer automorphisms of the physical theory.

**Arguments:**
- `quiver` (`Quiver`): The quiver object.

```python
from mqtools.core import Quiver
from mqtools.analysis import get_symmetries

# D_4 star quiver with 3 identical legs
edges = [[0, 1], [0, 2], [0, 3]]
nodes = [1, 1, 1, 1]
qd4 = Quiver(nodes, edges)

print("Symmetries:", get_symmetries(qd4))
```
```text
Symmetries: [[], [(2, 3)], [(1, 2)], [(1, 3, 2)], [(1, 2, 3)], [(1, 3)]]
```

### generate_subgroup

Given a subset of permutation generators $\{g_a\} \subset S_n$, we construct the closed subgroup $\Gamma = \langle g_a \rangle$ by computing all possible compositions starting from the identity permutation until closure is achieved.

**Arguments:**
- `generators` (`List[List[Tuple[int, ...]]]`): A list of generators, where each is a list of disjoint cycle tuples.
- `nodes` (`List[int]`): The list of node identifiers being permuted.

```python
from mqtools.analysis import generate_subgroup

generators = [[(2, 3)]]
nodes = [0, 1, 2, 3]

print("Generated subgroup:", generate_subgroup(generators, nodes))
```
```text
Generated subgroup: [[], [(2, 3)]]
```

### find_all_subgroups

Given the full automorphism group $\text{Aut}(\mathcal{Q})$, we systematically identify every closed subgroup $\Gamma \subseteq \text{Aut}(\mathcal{Q})$. We first precompute all cyclic subgroups generated by individual elements, and then exhaustively compute their closures under composition. This classifies all valid discretely gauged theories $\widetilde{\mathcal{T}} = \mathcal{T}/\Gamma$.

**Arguments:**
- `group_cycles` (`List[List[Tuple[int, ...]]]`): The full group elements in cycle notation.
- `nodes` (`List[int]`): The list of node identifiers.

```python
from mqtools.core import Quiver
from mqtools.analysis import get_symmetries, find_all_subgroups

edges = [[0, 1], [0, 2], [0, 3]]
nodes = [1, 1, 1, 1]
qd4 = Quiver(nodes, edges)

syms = get_symmetries(qd4)
all_sg = find_all_subgroups(syms, [0, 1, 2, 3])
print("Number of subgroups:", len(all_sg))
```
```text
Number of subgroups: 6
```


---

# Module: `mqtools.plotting`

**Required Modules:** `mqtools.plotting`, `mqtools.generation.dynkin`, `mqtools.core`, `matplotlib`

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

## Functions

### `plot_quiver`

The `plot_quiver` function generates a graphical representation of the quiver $\mathcal{Q} = (\mathcal{V}, \mathcal{E})$ associated to a given gauge theory. The physical data—gauge groups, flavor groups, and matter content—are explicitly mapped onto a colored graph topology.

The vertices $v \in \mathcal{V}$ are partitioned into dynamical gauge nodes and rigid flavor nodes, $\mathcal{V} = \mathcal{V}_{\text{gauge}} \cup \mathcal{V}_{\text{flavor}}$. The function assigns node shapes accordingly:
- **Circles ($\circ$)** for gauge groups $G_v$, contributing propagating vector multiplets.
- **Squares ($\square$)** for flavor groups $F_v$, mapping to non-dynamical global symmetries.

The choice of the algebra $\mathfrak{g}_v$ dictates the node color:
- **Light Blue** for unitary or special unitary algebras, $\mathfrak{g}_v \in \{\mathfrak{u}(N_v), \mathfrak{su}(N_v)\}$.
- **Red** for orthogonal algebras, $\mathfrak{g}_v = \mathfrak{so}(N_v)$.
- **Blue** for symplectic algebras, $\mathfrak{g}_v = \mathfrak{usp}(N_v)$.

The edges $e = (v,w) \in \mathcal{E}$ encode the bifundamental hypermultiplets. The graph layout is computed via a Kamada-Kawai algorithm. The edge weight $A_{vw}$ specifies the multiplicity of hypermultiplets transforming in the bifundamental representation $(\mathbf{f}_v, \mathbf{f}_w)$. The multiplicity $A_{vw}$ is drawn on the edge if $A_{vw} > 1$.

Nodes are labeled by evaluating the property $\lambda(v)$ specified by the `label` argument. The supported mappings are:
- **Rank (`"rank"`)**: The fundamental rank $N_v$ of the algebra.
- **Excess Number (`"excess_number"`)**: The conformal imbalance $e_v = \sum_{w \in \mathcal{V}} A_{vw} N_w - 2N_v$.
- **Cluster (`"cluster"`)**: The partition index $c_v$.
- **Node Index (`"count"`)**: The integer identifier $v$.

**Arguments:**
- `quiver` (`Quiver`): The quiver object to plot.
- `label` (`str`, optional): The node attribute to display as the label (`"rank"`, `"excess_number"`, `"cluster"`, `"count"`). Defaults to `"rank"`.
- `ax` (`matplotlib.axes.Axes`, optional): The Matplotlib axes to plot on. If `None`, a new figure is created.
- `node_size` (`int`, optional): The display size of the nodes. Defaults to 1200.
- `font_size` (`int`, optional): The font size for labels and edge weights. Defaults to 12.

**Example Usage:**

```python
import matplotlib.pyplot as plt
from mqtools.core import Quiver, QuiverNode
from mqtools.plotting import plot_quiver
from mqtools.generation.dynkin import AffineDynkinQuivers

# Left Quiver: Affine E6 (unitary)
q_left = AffineDynkinQuivers(6).get_e6()

# Right Quiver: Orthosymplectic dual
nodes = [
    QuiverNode(4, algebra="USp"),  # 0: Center
    QuiverNode(4, algebra="SO"),  # 1: Branch 1
    QuiverNode(2, algebra="USp"),  # 2: Branch 1
    QuiverNode(2, algebra="SO"),  # 3: Branch 1
    QuiverNode(4, algebra="SO"),  # 4: Branch 2
    QuiverNode(2, algebra="USp"),  # 5: Branch 2
    QuiverNode(2, algebra="SO"),  # 6: Branch 2
    QuiverNode(2, algebra="SO"),  # 7: Branch 3
]
edges = [
    (0, 1, 1),
    (1, 2, 1),
    (2, 3, 1),
    (0, 4, 1),
    (4, 5, 1),
    (5, 6, 1),
    (0, 7, 1),
]
q_right = Quiver(nodes, edges)

fig, axes = plt.subplots(1, 2, figsize=(12, 6))
plot_quiver(q_left, label="rank", ax=axes[0])
plot_quiver(q_right, label="rank", ax=axes[1])
fig.savefig("docs/images/mqtools_quiver_Quiver_plot_dual.png")
```

**Output:**

![Dual Quiver Plot](images/mqtools_quiver_Quiver_plot_dual.png)

The function outputs a graphical plot displaying two quivers side-by-side. The left plot visualizes an Affine E6 unitary quiver (light blue circles), while the right plot visualizes its orthosymplectic counterpart mapping $SO$ (red circles) and $USp$ (dark blue circles) gauge groups.


---

# Module: `mqtools.generation.dynkin`

**Required Modules:** `mqtools.generation.dynkin`

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

## Class `AffineDynkinQuivers`

Generates quiver objects representing affine Dynkin diagrams. In the context of 3d $\mathcal{N}=4$ gauge theories, nodes map to gauge groups and edges to bifundamental matter. The quiver topologies reflect the extended root systems of simple Lie algebras.

### `__init__`

Initializes the database of affine Dynkin quivers up to a specified algebra rank, with optional filters for Higgs and Coulomb branch dimensions, specific algebra families, and non-isomorphic topologies.

- **Arguments:**
  - `rank_algebra` (`int`): Maximum rank of the algebras to generate.
  - `min_hb` (`int`, optional): Minimum Higgs branch dimension. Defaults to `None`.
  - `max_hb` (`int`, optional): Maximum Higgs branch dimension. Defaults to `None`.
  - `min_cb` (`int`, optional): Minimum Coulomb branch dimension. Defaults to `None`.
  - `max_cb` (`int`, optional): Maximum Coulomb branch dimension. Defaults to `None`.
  - `algebra` (`Union[str, List[str]]`, optional): Specific algebra families to include. Defaults to `None`.
  - `unique` (`bool`): If `True`, filters out isomorphic quivers using Weisfeiler-Lehman hashes. Defaults to `True`.

```python
from mqtools.generation.dynkin import AffineDynkinQuivers

db = AffineDynkinQuivers(rank_algebra=2)
print("Count rank <= 2:", db.count())
```
**Output:**
```text
Count rank <= 2: 4
```

### `get_an`

Generates the affine Dynkin quiver $\widehat{A}_n$. For $n \geq 2$, the topology is a cyclic graph of $n+1$ nodes. For $n=1$, it consists of two nodes with a multiplicity-2 edge.

The node ranks $r_v$ and edges are:
$$
V = \{0, 1, \dots, n\}, \quad r_v = 1 \quad \forall v \in V
$$
$$
E = \{(i, (i+1)\text{ mod } (n+1), 1) \mid i \in V \}
$$

- **Arguments:**
  - `n` (`int`): The rank of the algebra.

```python
from mqtools.generation.dynkin import AffineDynkinQuivers

q = AffineDynkinQuivers.get_an(3)
print(q)
```
**Output:**
```text
<mqtools.quiver.Quiver object at 0x108e91fd0>
```

### `get_bn`

Generates the affine Dynkin quiver $\widehat{B}_n$ for $n \geq 3$. The topology is a central spine ending in a fork on one side and a multiplicity-2 edge on the other.

The node ranks $r_v$ are:
$$
r_v = \begin{cases} 1 & v \in \{0, 1, n\} \\ 2 & v \in \{2, \dots, n-1\} \end{cases}
$$
Edges: $(0,2,1)$, $(1,2,1)$, $(i, i+1, 1)$ for $2 \leq i < n-1$, and $(n-1, n, 2)$.

- **Arguments:**
  - `n` (`int`): The rank of the algebra.

```python
from mqtools.generation.dynkin import AffineDynkinQuivers

q = AffineDynkinQuivers.get_bn(3)
print(q)
```
**Output:**
```text
<mqtools.quiver.Quiver object at 0x108f48910>
```

### `get_cn`

Generates the affine Dynkin quiver $\widehat{C}_n$ for $n \geq 2$. The topology is a linear chain with multiplicity-2 edges at both ends.

The node ranks $r_v$ are:
$$
r_v = \begin{cases} 1 & v \in \{0, n\} \\ 2 & v \in \{1, \dots, n-1\} \end{cases}
$$
Edges: $(0,1,2)$, $(i, i+1, 1)$ for $1 \leq i < n-1$, and $(n-1, n, 2)$.

- **Arguments:**
  - `n` (`int`): The rank of the algebra.

```python
from mqtools.generation.dynkin import AffineDynkinQuivers

q = AffineDynkinQuivers.get_cn(2)
print(q)
```
**Output:**
```text
<mqtools.quiver.Quiver object at 0x108f48910>
```

### `get_dn`

Generates the affine Dynkin quiver $\widehat{D}_n$ for $n \geq 4$. The topology is a central spine with forks at both ends.

The node ranks $r_v$ are:
$$
r_v = \begin{cases} 1 & v \in \{0, 1, n-1, n\} \\ 2 & v \in \{2, \dots, n-2\} \end{cases}
$$
Edges include the spine $(i, i+1, 1)$ for $2 \leq i < n-2$, and the fork edges $(0,2,1)$, $(1,2,1)$, $(n-2, n-1, 1)$, $(n-2, n, 1)$.

- **Arguments:**
  - `n` (`int`): The rank of the algebra.

```python
from mqtools.generation.dynkin import AffineDynkinQuivers

q = AffineDynkinQuivers.get_dn(4)
print(q)
```
**Output:**
```text
<mqtools.quiver.Quiver object at 0x108e6ba80>
```

### `get_e6`

Generates the affine Dynkin quiver $\widehat{E}_6$. 

The node ranks $r_v$ are given by the array `[1, 2, 3, 2, 1, 2, 1]`.

- **Arguments:** None

```python
from mqtools.generation.dynkin import AffineDynkinQuivers

q = AffineDynkinQuivers.get_e6()
print(q)
```
**Output:**
```text
<mqtools.quiver.Quiver object at 0x108e6ba80>
```

### `get_e7`

Generates the affine Dynkin quiver $\widehat{E}_7$. 

The node ranks $r_v$ are given by the array `[1, 2, 3, 4, 3, 2, 1, 2]`.

- **Arguments:** None

```python
from mqtools.generation.dynkin import AffineDynkinQuivers

q = AffineDynkinQuivers.get_e7()
print(q)
```
**Output:**
```text
<mqtools.quiver.Quiver object at 0x108ef9eb0>
```

### `get_e8`

Generates the affine Dynkin quiver $\widehat{E}_8$. 

The node ranks $r_v$ are given by the array `[1, 2, 3, 4, 5, 6, 4, 2, 3]`.

- **Arguments:** None

```python
from mqtools.generation.dynkin import AffineDynkinQuivers

q = AffineDynkinQuivers.get_e8()
print(q)
```
**Output:**
```text
<mqtools.quiver.Quiver object at 0x108f70050>
```

### `get_f4`

Generates the affine Dynkin quiver $\widehat{F}_4$. 

The node ranks $r_v$ are given by the array `[1, 2, 3, 2, 1]` with a multiplicity-2 edge $(2, 3, 2)$.

- **Arguments:** None

```python
from mqtools.generation.dynkin import AffineDynkinQuivers

q = AffineDynkinQuivers.get_f4()
print(q)
```
**Output:**
```text
<mqtools.quiver.Quiver object at 0x108f70050>
```

### `get_g2`

Generates the affine Dynkin quiver $\widehat{G}_2$. 

The node ranks $r_v$ are given by the array `[1, 2, 1]` with a multiplicity-3 edge $(1, 2, 3)$.

- **Arguments:** None

```python
from mqtools.generation.dynkin import AffineDynkinQuivers

q = AffineDynkinQuivers.get_g2()
print(q)
```
**Output:**
```text
<mqtools.quiver.Quiver object at 0x108ef6550>
```

### `get_templates`

Generates tuples of `(name, quiver)` for the minimal affine quivers up to `rank_limit`.

- **Arguments:**
  - `rank_limit` (`int`): Maximum rank of the algebras to generate.
  - `algebra` (`Union[str, List[str]]`, optional): Specific algebra families to include. Defaults to `None`.

```python
from mqtools.generation.dynkin import AffineDynkinQuivers

templates = list(AffineDynkinQuivers.get_templates(3, algebra=["A", "C"]))
print(templates)
```
**Output:**
```text
[('A1^(1)', <mqtools.quiver.Quiver object at 0x108f34940>), ('A2^(1)', <mqtools.quiver.Quiver object at 0x108f34aa0>), ('A3^(1)', <mqtools.quiver.Quiver object at 0x108f67750>), ('C2^(1)', <mqtools.quiver.Quiver object at 0x108f67bb0>), ('C3^(1)', <mqtools.quiver.Quiver object at 0x108f307a0>)]
```

### `count`

Returns the total number of quivers generated by the database.

- **Arguments:** None

```python
from mqtools.generation.dynkin import AffineDynkinQuivers

db = AffineDynkinQuivers(rank_algebra=2)
print(db.count())
```
**Output:**
```text
4
```

### `to_list`

Returns a list of all quivers generated by the database.

- **Arguments:** None

```python
from mqtools.generation.dynkin import AffineDynkinQuivers

db = AffineDynkinQuivers(rank_algebra=2)
print(db.to_list())
```
**Output:**
```text
[<mqtools.quiver.Quiver object at 0x108f60050>, <mqtools.quiver.Quiver object at 0x108f2e340>, <mqtools.quiver.Quiver object at 0x108e82450>, <mqtools.quiver.Quiver object at 0x108e825d0>]
```

## Class `DynkinDiagram`

Generates quiver objects representing finite Dynkin diagrams. The finite topologies are derived by deleting the affine extension node (index 0) from the corresponding affine Dynkin quiver.

### `get_an`

Generates the finite Dynkin quiver $A_n$. The topology is a linear chain.
$$
V = \{0, 1, \dots, n-1\}, \quad r_v = 1 \quad \forall v \in V
$$
$$
E = \{(i, i+1, 1) \mid 0 \leq i < n-1\}
$$

- **Arguments:**
  - `n` (`int`): The rank of the algebra.

```python
from mqtools.generation.dynkin import DynkinDiagram

q = DynkinDiagram.get_an(3)
print(q)
```
**Output:**
```text
<mqtools.quiver.Quiver object at 0x108f88050>
```

### `get_bn`

Generates the finite Dynkin quiver $B_n$.

- **Arguments:**
  - `n` (`int`): The rank of the algebra.

```python
from mqtools.generation.dynkin import DynkinDiagram

q = DynkinDiagram.get_bn(3)
print(q)
```
**Output:**
```text
<mqtools.quiver.Quiver object at 0x108ea6b30>
```

### `get_cn`

Generates the finite Dynkin quiver $C_n$.

- **Arguments:**
  - `n` (`int`): The rank of the algebra.

```python
from mqtools.generation.dynkin import DynkinDiagram

q = DynkinDiagram.get_cn(2)
print(q)
```
**Output:**
```text
<mqtools.quiver.Quiver object at 0x108eb3cb0>
```

### `get_dn`

Generates the finite Dynkin quiver $D_n$.

- **Arguments:**
  - `n` (`int`): The rank of the algebra.

```python
from mqtools.generation.dynkin import DynkinDiagram

q = DynkinDiagram.get_dn(4)
print(q)
```
**Output:**
```text
<mqtools.quiver.Quiver object at 0x108f54710>
```

### `get_e6`

Generates the finite Dynkin quiver $E_6$.

- **Arguments:** None

```python
from mqtools.generation.dynkin import DynkinDiagram

q = DynkinDiagram.get_e6()
print(q)
```
**Output:**
```text
<mqtools.quiver.Quiver object at 0x108f54710>
```

### `get_e7`

Generates the finite Dynkin quiver $E_7$.

- **Arguments:** None

```python
from mqtools.generation.dynkin import DynkinDiagram

q = DynkinDiagram.get_e7()
print(q)
```
**Output:**
```text
<mqtools.quiver.Quiver object at 0x108f54710>
```

### `get_e8`

Generates the finite Dynkin quiver $E_8$.

- **Arguments:** None

```python
from mqtools.generation.dynkin import DynkinDiagram

q = DynkinDiagram.get_e8()
print(q)
```
**Output:**
```text
<mqtools.quiver.Quiver object at 0x108f54710>
```

### `get_f4`

Generates the finite Dynkin quiver $F_4$.

- **Arguments:** None

```python
from mqtools.generation.dynkin import DynkinDiagram

q = DynkinDiagram.get_f4()
print(q)
```
**Output:**
```text
<mqtools.quiver.Quiver object at 0x108f54710>
```

### `get_g2`

Generates the finite Dynkin quiver $G_2$.

- **Arguments:** None

```python
from mqtools.generation.dynkin import DynkinDiagram

q = DynkinDiagram.get_g2()
print(q)
```
**Output:**
```text
<mqtools.quiver.Quiver object at 0x108f54710>
```

### `get_templates`

Generates tuples of `(name, quiver)` for the minimal finite Dynkin quivers up to `rank_limit`.

- **Arguments:**
  - `rank_limit` (`int`): Maximum rank of the algebras to generate.
  - `algebra` (`Union[str, List[str]]`, optional): Specific algebra families to include. Defaults to `None`.

```python
from mqtools.generation.dynkin import DynkinDiagram

templates = list(DynkinDiagram.get_templates(3, algebra=["A", "C"]))
print(templates)
```
**Output:**
```text
[('A1', <mqtools.quiver.Quiver object at 0x108eb3cb0>), ('A2', <mqtools.quiver.Quiver object at 0x108f54710>), ('A3', <mqtools.quiver.Quiver object at 0x108f54650>), ('C2', <mqtools.quiver.Quiver object at 0x108f547d0>), ('C3', <mqtools.quiver.Quiver object at 0x108f54830>)]
```


---

# mqtools.generation.merging

## Required Modules
**Required Modules:** `mqtools.generation.merging`

- `mqtools.generation.t_rho_sigma`: Provides the functions (`TSU`, `TSO_even`, `TUSp`, `TSO_odd`) that generate the individual quiver tails.
- `mqtools.quiver`: Provides the fundamental `Quiver` and `QuiverNode` data structures required to instantiate and connect the nodes of the merged quiver.

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

### TRhoSigmaMerger.merge

The `merge` method constructs a star-shaped quiver by gauging the flavor symmetries of a collection of $T_{\rho^{(i)}}^\sigma[G]$ tails. It instantiates a central gauge node and connects it to the adjacent nodes of the individual tails, substituting the original flavor nodes of those tails. Physically, this procedure gauges the diagonal subgroup of the flavor symmetries of the component theories, coupling them into a single star-shaped theory. 

Let $\mathcal{T}^{(i)} = T_{\rho^{(i)}}^\sigma[G]$ denote the $i$-th subquiver tail, where $\rho^{(i)} = [\rho_1^{(i)}, \rho_2^{(i)}, \ldots]$ is an integer partition of $N$. Each subquiver $\mathcal{T}^{(i)}$ contains a flavor node $F^{(i)}$ corresponding to the global symmetry. The merged quiver $\mathcal{Q}$ is constructed by introducing a central gauge node $V_0$ of rank $r_0$, determined by the chosen gauge algebra ($r_0 = N$ for $\text{U}(N)$, $r_0 = N/2$ for $\text{SO}(N)$ and $\text{USp}(N)$). The node set $\mathcal{V}(\mathcal{Q})$ is given by:

$$
\mathcal{V}(\mathcal{Q}) = \{V_0\} \cup \bigcup_{i} \left( \mathcal{V}(\mathcal{T}^{(i)}) \setminus \{F^{(i)}\} \right)\,.
$$

The edge set $\mathcal{E}(\mathcal{Q})$ retains the internal edges of the individual tails, while edges previously incident on $F^{(i)}$ are rewired to the central node $V_0$:

$$
\mathcal{E}(\mathcal{Q}) = \bigcup_{i} \left\{ (u, v) \in \mathcal{E}(\mathcal{T}^{(i)}) \mid u, v \neq F^{(i)} \right\} \cup \bigcup_{i} \left\{ (V_0, u) \mid (F^{(i)}, u) \in \mathcal{E}(\mathcal{T}^{(i)}) \right\}\,.
$$

**Arguments:**
- `rho_list` (`List[List[int]]`): List of integer partitions, where each partition corresponds to a $T[G]$ tail.
- `central_node_type` (`str`, default `"U"`): Type of the central node. Options: `"U"`, `"SO_even"`, `"USp"`, `"SO_odd"`.

**Example Usage:**

```python
from mqtools.generation.merging import TRhoSigmaMerger

print("Testing U central node")
q_u = TRhoSigmaMerger.merge([[2, 1], [1, 1, 1]], central_node_type="U")
for i, n in enumerate(q_u.nodes):
    print(f"Node {i}: rank={n.rank}, flavor={n.is_flavor}, alg={n.algebra}")
for u, v, data in q_u.graph.edges(data=True):
    print(f"Edge: {u} - {v}, weight={data.get('weight', 1)}")

print("\nTesting SO_even central node")
q_so_even = TRhoSigmaMerger.merge([[3, 1], [2, 2]], central_node_type="SO_even")
for i, n in enumerate(q_so_even.nodes):
    print(f"Node {i}: rank={n.rank}, flavor={n.is_flavor}, alg={n.algebra}")
for u, v, data in q_so_even.graph.edges(data=True):
    print(f"Edge: {u} - {v}, weight={data.get('weight', 1)}")
```

**Output:**
```text
Testing U central node
Node 0: rank=3, flavor=False, alg=U
Node 1: rank=1, flavor=False, alg=U
Node 2: rank=1, flavor=False, alg=U
Node 3: rank=2, flavor=False, alg=U
Edge: 0 - 1, weight=1
Edge: 0 - 3, weight=1
Edge: 2 - 3, weight=1

Testing SO_even central node
Node 0: rank=2, flavor=False, alg=SO
Node 1: rank=0, flavor=False, alg=USp
Node 2: rank=1, flavor=False, alg=USp
Edge: 0 - 1, weight=1
Edge: 0 - 2, weight=1
```


---

# `mqtools.generation.search`

## Required Modules
**Required Modules:** `mqtools.generation.search`

- `mqtools.generation.merging`
- `mqtools.generation.t_rho_sigma`
- `mqtools.quiver`

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

### get_partitions
We generate integer partitions of $n$ subject to algebraic constraints associated with classical Lie groups. The elements are ordered in descending standard form and filtered based on the algebra `ptype`. The allowed partitions are:
- `ptype="A"`: All integer partitions of $n$ for $\text{SU}(N)$.
- `ptype="B"`: Partitions of $n = 2N+1$ where even parts occur with even multiplicity for $\text{SO}(2N+1)$.
- `ptype="C"`: Partitions of $n = 2N$ where odd parts occur with even multiplicity for $\text{USp}(2N)$.
- `ptype="D"`: Partitions of $n = 2N$ where even parts occur with even multiplicity for $\text{SO}(2N)$.

**Arguments:**
- `n` (`int`): The integer to partition.
- `ptype` (`str`, default `"A"`): A string indicating the classical algebra type.

```python
from mqtools.generation.search import get_partitions

print(get_partitions(6, "C"))
```
Output:
```text
[[1, 1, 1, 1, 1, 1], [2, 1, 1, 1, 1], [2, 2, 1, 1], [4, 1, 1], [2, 2, 2], [4, 2], [3, 3], [6]]
```

### StarQuiverDatabase
We construct databases of star-shaped quivers by generating valid combinations of $k$ tails of the form $T_\rho(G)$ attached to a central gauge node of rank $N$ and algebra `central_node_type`. The generator yields configurations satisfying strict lower and upper bounds on the Higgs and Coulomb branch dimensions. We iterate over all multisets of size $k$ drawn from the allowed partitions of $N$, evaluate the physical contributions of each tail, and discard configurations resulting in a negative anomaly excess $e < 0$ or corresponding to scaled affine quivers.

The excess $e$ is evaluated from the sum of weights $w_{0, v}$ on the edges connecting the central node $0$ to the tails $v$:
\begin{equation}
e = \left( \sum_{v \sim 0} w_{0, v} \text{rank}_v \right) + \Delta e_0
\end{equation}
where $\Delta e_0 = -2N$ for $\text{U}(N)$, $-N+1$ for $\text{SO}_{\text{even}}$, $-N-1$ for $\text{USp}$, and $-N+1$ for $\text{SO}_{\text{odd}}$.

The total Higgs branch dimension is computed explicitly depending on the presence of orthosymplectic gauge nodes. For purely unitary quivers:
\begin{equation}
\dim \mathcal{H} = \left( \sum_{u \neq v} w_{uv} \text{rank}_u \text{rank}_v \right) - \left( \sum_{i \neq 0} \text{rank}_i^2 \right) + \Delta \mathcal{H}_0
\end{equation}
where $\Delta \mathcal{H}_0 = -N^2 + 1$. For orthosymplectic quivers, the dimension is given by:
\begin{equation}
\dim \mathcal{H} = \frac{1}{2} \sum_{u \neq v} w_{uv} (2\text{rank}_u + \epsilon_u)(2\text{rank}_v + \epsilon_v) + \sum_{i \neq 0} (A_{ii} - 1)\text{rank}_i(2\text{rank}_i + s_i + 2\epsilon_i) + \Delta \mathcal{H}_0
\end{equation}
where $w_{uv}$ is the adjacency matrix entry, $\epsilon_i$ represents the flavor symmetry parameters, $s_i = 1$ for $\text{USp}$ nodes and $-1$ for $\text{SO}$ nodes, and $A_{ii}$ is the number of self-loops. The central node contribution is $\Delta \mathcal{H}_0 = - N_c(2N_c + s_0 + 2e_0)$ with $N_c = \lfloor N/2 \rfloor$.

The Coulomb branch dimension takes the form:
\begin{equation}
\dim \mathcal{C} = \sum_{i \neq 0} \text{rank}_i + \Delta \mathcal{C}_0
\end{equation}
where $\Delta \mathcal{C}_0 = N - 1$ for $\text{U}(N)$ and $\lfloor N/2 \rfloor$ for orthosymplectic groups.

**Arguments:**
- `N` (`int`): Rank of the central node.
- `k` (`int`): Number of $T_\rho(G)$ tails to attach.
- `min_hb` (`int`, default `None`): Minimum Higgs branch dimension (inclusive).
- `max_hb` (`int`, default `None`): Maximum Higgs branch dimension (inclusive).
- `min_cb` (`int`, default `None`): Minimum Coulomb branch dimension (inclusive).
- `max_cb` (`int`, default `None`): Maximum Coulomb branch dimension (inclusive).
- `central_node_type` (`str`, default `"U"`): Algebra of the central gauge node.

```python
from mqtools.generation.search import StarQuiverDatabase

sq_db = StarQuiverDatabase(
    N=4, k=3, min_hb=0, max_hb=100, min_cb=0, max_cb=100, central_node_type="U"
)
sq_list = sq_db.to_list()
print("StarQuiver count:", sq_db.count())
print("First configuration:", sq_list[0])
```
Output:
```text
StarQuiver count: 3
First configuration: [[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]]
```

### E8QuiverDatabase
We specialize the enumeration of star-shaped quivers for $E_8$-type theories. This restricts the partitions assigned to the three tails to reflect the $E_8$ Dynkin diagram structure. Namely, $k = 3$ tails are attached with specific lengths:
- Tail 1: Partition length exactly 1.
- Tail 2: Partition length exactly 2.
- Tail 3: Partition length $\geq 5$.

The evaluations of the excess, $\dim \mathcal{H}$, and $\dim \mathcal{C}$ follow the formalism established in `StarQuiverDatabase`.

**Arguments:**
- `N` (`int`): Rank of the central node.
- `min_hb` (`int`, default `None`): Minimum Higgs branch dimension (inclusive).
- `max_hb` (`int`, default `None`): Maximum Higgs branch dimension (inclusive).
- `min_cb` (`int`, default `None`): Minimum Coulomb branch dimension (inclusive).
- `max_cb` (`int`, default `None`): Maximum Coulomb branch dimension (inclusive).
- `central_node_type` (`str`, default `"U"`): Algebra of the central gauge node.

```python
from mqtools.generation.search import E8QuiverDatabase

e8_db = E8QuiverDatabase(
    N=6, min_hb=0, max_hb=150, min_cb=0, max_cb=150, central_node_type="U"
)
e8_list = e8_db.to_list()
print("E8Quiver count:", e8_db.count())
print("First E8 configuration:", e8_list[0])
```
Output:
```text
E8Quiver count: 1
First E8 configuration: [[3, 3], [2, 2, 2], [1, 1, 1, 1, 1, 1]]
```

### E7QuiverDatabase
We specialize the enumeration for $E_7$-type star-shaped quivers. We restrict the multiset of $k=3$ partitions to satisfy the $E_7$ leg length requirements:
- Tail 1: Partition length exactly 1.
- Tail 2: Partition length $\geq 3$.
- Tail 3: Partition length $\geq 3$.

The computations of the quiver excess and branch dimensions proceed as defined in `StarQuiverDatabase`.

**Arguments:**
- `N` (`int`): Rank of the central node.
- `min_hb` (`int`, default `None`): Minimum Higgs branch dimension (inclusive).
- `max_hb` (`int`, default `None`): Maximum Higgs branch dimension (inclusive).
- `min_cb` (`int`, default `None`): Minimum Coulomb branch dimension (inclusive).
- `max_cb` (`int`, default `None`): Maximum Coulomb branch dimension (inclusive).
- `central_node_type` (`str`, default `"U"`): Algebra of the central gauge node.

```python
from mqtools.generation.search import E7QuiverDatabase

e7_db = E7QuiverDatabase(
    N=8, min_hb=0, max_hb=200, min_cb=0, max_cb=200, central_node_type="U"
)
e7_list = e7_db.to_list()
print("E7Quiver count:", e7_db.count())
print("First E7 configuration:", e7_list[0])
```
Output:
```text
E7Quiver count: 24
First E7 configuration: [[6, 2], [1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1, 1]]
```


---

# Generation of $T_{\rho}^{\sigma}(G)$ Quivers

This module provides the core functionalities for constructing the $T_{\rho}^{\sigma}(G)$ family of linear quiver gauge theories, particularly for $G \in \{\text{SU}(N), \text{SO}(2N), \text{USp}(2N), \text{SO}(2N+1), \text{USp}'(2N)\}$. These theories are engineered via D3-branes stretching between NS5 and D5 branes, incorporating orientifold planes for the orthosymplectic groups. 

**Required Modules:** `mqtools.generation.t_rho_sigma`
- `mqtools.quiver`

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

### `dual_partition`
Computes the dual (or conjugate) partition, equivalent to transposing the associated Young tableau.

The dual partition $\sigma^t$ of a partition $\sigma = (\sigma_1, \sigma_2, \dots, \sigma_k)$ is defined physically as the number of boxes in the $i$-th row of the transposed tableau:
$$ (\sigma^t)_i = \sum_{j=1}^k \Theta(\sigma_j - i) $$
where $\Theta(x) = 1$ for $x \geq 0$ and $0$ otherwise.

**Arguments:**
- `partition` (`List[int]`): The integer partition to dualize.

**Example Usage:**
```python
from mqtools.utils import dual_partition

# Dual partition of [3, 1, 1]
print(dual_partition([3, 1, 1]))
```
Output:
```text
[3, 1, 1]
```

### Rank Shift Functions: `r_o_even`, `r_o_odd`, `r_usp`
These utility functions evaluate the orientifold projection rules to shift gauge ranks. The orthosymplectic projections necessitate shifts in the effective numbers of branes to satisfy anomaly cancellation and orientifold charge conservation.

The rank shifts are defined via:
$$ r_{\text{O,even}}(a) = \begin{cases} a+1 & a \text{ odd} \\ a & a \text{ even} \end{cases} $$
$$ r_{\text{O,odd}}(a) = \begin{cases} a+1 & a \text{ even} \\ a & a \text{ odd} \end{cases} $$
$$ r_{\text{USp}}(a) = \begin{cases} a-1 & a \text{ odd} \\ a & a \text{ even} \end{cases} $$

**Arguments:**
- `a` (`int`): The unshifted rank/brane number.

**Example Usage:**
```python
from mqtools.generation.t_rho_sigma import r_o_even, r_o_odd, r_usp

print(r_o_even(2), r_o_odd(2), r_usp(2))
print(r_o_even(3), r_o_odd(3), r_usp(3))
```
Output:
```text
2 3 2
4 3 2
```

### `t_su_ranks`
Computes the sequence of gauge and flavor ranks along the linear quiver for the $T_{\rho}^{\sigma}(\text{SU}(N))$ theories. 

The $j$-th gauge and flavor nodes are determined from the partitions $\rho$ and $\sigma$ of $N$. Extending $\rho$, $\sigma$, and $\sigma^t$ with trailing zeros to a common length $L$, the physical gauge ranks $N_j$ and flavor ranks $F_j$ for $1 \leq j < \ell(\rho)$ are extracted as:
$$ F_j = \sigma^t_j - \sigma^t_{j+1} $$
$$ N_j = \ell(\sigma) - \rho_1 + \sum_{i=1}^{j} (\sigma^t_i - \rho_i) $$

**Arguments:**
- `rho` (`List[int]`): The partition of $N$ specifying the right boundary condition (NS5 branes).
- `sig` (`Optional[List[int]]`): The partition of $N$ specifying the left boundary condition (D5 branes). Defaults to `None`, interpreted as $[1, \dots, 1]$.

**Example Usage:**
```python
from mqtools.generation.t_rho_sigma import t_su_ranks

# For SU(4) with rho=[2, 1, 1] and sig=[2, 1, 1]
print(t_su_ranks([2, 1, 1], [2, 1, 1]))
```
Output:
```text
[(1, 1), (1, 2)]
```

### `TSU`
Generates the fully initialized `Quiver` object representing the $T_{\rho}^{\sigma}(\text{SU}(N))$ theory, establishing the appropriate $\text{U}(N_j)$ gauge nodes and connecting flavor nodes.

**Arguments:**
- `rho` (`List[int]`): Partition of $N$.
- `sig` (`Optional[List[int]]`): Dual partition of $N$. Defaults to `None`, interpreted as $[1]*N$.

**Example Usage:**
```python
from mqtools.generation.t_rho_sigma import TSU

quiver = TSU([2, 1, 1], [2, 1, 1])
print([f"{n.algebra}({n.rank})" for n in quiver.nodes])
```
Output:
```text
['U(1)', 'U(1)', 'U(1)', 'U(2)']
```

### `t_so_even_ranks`
Computes the sequence of gauge and flavor ranks for the $T_{\rho}^{\sigma}(\text{SO}(2N))$ theory. 

The quiver is alternating orthogonal and symplectic. The flavor ranks $F_j$ for the SO and USp nodes are evaluated by partitioning the differences of the dual partition $\sigma^t$. The gauge ranks are computed by shifting the partial sums of $\rho$ using the orientifold projection functions $r_{\text{O,even}}$ and $r_{\text{USp}}$, minus the partial sums of $\sigma^t$.

**Arguments:**
- `rho` (`List[int]`): Partition of $2N$. Even parts must have even multiplicity.
- `sig` (`Optional[List[int]]`): Dual partition of $2N$. Defaults to `None`, interpreted as $[1]*2N$.

**Example Usage:**
```python
from mqtools.generation.t_rho_sigma import t_so_even_ranks

print(t_so_even_ranks([3, 3], [3, 3]))
```
Output:
```text
[]
```

### `TSO_even`
Constructs the `Quiver` object for the $T_{\rho}^{\sigma}(\text{SO}(2N))$ theory by parsing the ranks from `t_so_even_ranks` and instantiating the alternating $\text{SO}$ and $\text{USp}$ gauge nodes.

**Arguments:**
- `rho` (`List[int]`): Partition of $2N$.
- `sig` (`Optional[List[int]]`): Dual partition of $2N$. Defaults to `None`.

**Example Usage:**
```python
from mqtools.generation.t_rho_sigma import TSO_even

quiver = TSO_even([3, 3], [3, 3])
print([f"{n.algebra}({n.rank})" for n in quiver.nodes])
```
Output:
```text
[]
```

### `t_usp_ranks`
Computes the alternating gauge and flavor ranks for the $T_{\rho}^{\sigma}(\text{USp}(2N))$ theory.

Here, the roles of the orthogonal and symplectic projections are exchanged relative to the $\text{SO}(2N)$ case. The shifts applied to the partial sums are $r_{\text{O,even}}$ and $r_{\text{USp}}$ applied in the reverse alternating sequence.

**Arguments:**
- `rho` (`List[int]`): Partition of $2N$. Odd parts must have even multiplicity.
- `sig` (`Optional[List[int]]`): Dual partition of $2N$. Defaults to `None`.

**Example Usage:**
```python
from mqtools.generation.t_rho_sigma import t_usp_ranks

print(t_usp_ranks([2, 2], [2, 2]))
```
Output:
```text
[(('USp', 0), ('SO', 2))]
```

### `TUSp`
Generates the `Quiver` object for the $T_{\rho}^{\sigma}(\text{USp}(2N))$ theory.

**Arguments:**
- `rho` (`List[int]`): Partition of $2N$.
- `sig` (`Optional[List[int]]`): Dual partition of $2N$. Defaults to `None`.

**Example Usage:**
```python
from mqtools.generation.t_rho_sigma import TUSp

quiver = TUSp([2, 2], [2, 2])
print([f"{n.algebra}({n.rank})" for n in quiver.nodes])
```
Output:
```text
['USp(0)', 'SO(1)']
```

### `t_so_odd_ranks`
Computes the gauge and flavor ranks for the $T_{\rho}^{\sigma}(\text{SO}(2N+1))$ theory.

The right boundary partition $\rho$ represents a partition of $2N+1$, while the left boundary partition $\sigma$ is a partition of $2N$. The partial sum modifications use $r_{\text{O,odd}}$ and $r_{\text{USp}}$.

**Arguments:**
- `rho` (`List[int]`): Partition of $2N+1$. Even parts must have even multiplicity.
- `sig` (`Optional[List[int]]`): Partition of $2N$. Defaults to `None`.

**Example Usage:**
```python
from mqtools.generation.t_rho_sigma import t_so_odd_ranks

print(t_so_odd_ranks([3, 1, 1], [2, 2]))
```
Output:
```text
[(('SO', 3), ('USp', 2))]
```

### `TSO_odd`
Constructs the `Quiver` object for the $T_{\rho}^{\sigma}(\text{SO}(2N+1))$ theory.

**Arguments:**
- `rho` (`List[int]`): Partition of $2N+1$.
- `sig` (`Optional[List[int]]`): Partition of $2N$. Defaults to `None`.

**Example Usage:**
```python
from mqtools.generation.t_rho_sigma import TSO_odd

quiver = TSO_odd([3, 1, 1], [2, 2])
print([f"{n.algebra}({n.rank})" for n in quiver.nodes])
```
Output:
```text
['SO(1)', 'USp(1)']
```

### `t_usp_prime_ranks`
Computes the gauge and flavor ranks for the $T_{\rho}^{\sigma}(\text{USp}'(2N))$ theory, an orientifold variant of the standard USp construction.

**Arguments:**
- `rho` (`List[int]`): Partition of $2N$.
- `sig` (`Optional[List[int]]`): Dual partition of $2N$. Defaults to `None`.

**Example Usage:**
```python
from mqtools.generation.t_rho_sigma import t_usp_prime_ranks

print(t_usp_prime_ranks([2, 2], [2, 2]))
```
Output:
```text
[(('SO', 1), ('USp', 0))]
```

### `TUSp_prime`
Generates the `Quiver` object for the $T_{\rho}^{\sigma}(\text{USp}'(2N))$ theory.

**Arguments:**
- `rho` (`List[int]`): Partition of $2N$.
- `sig` (`Optional[List[int]]`): Dual partition of $2N$. Defaults to `None`.

**Example Usage:**
```python
from mqtools.generation.t_rho_sigma import TUSp_prime

quiver = TUSp_prime([2, 2], [2, 2])
print([f"{n.algebra}({n.rank})" for n in quiver.nodes])
```
Output:
```text
['SO(0)']
```


---

# Module: `mqtools.generation_worker`

**Required Modules:** `mqtools.generation.worker`, `mqtools.core`, `mqtools.quiver`, `networkx`

The `mqtools.generation_worker` module provides the routines required to generate and persist the landscape of quiver gauge theories through Kraft--Procesi subtractions. It implements parallelizable search algorithms that iterate over candidate quivers, apply deformations, and record the resulting network of theories into a directed graph database.

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

### `get_quiver_id`

Generates a unique string identifier for a given quiver $\mathcal{Q}$ using the Weisfeiler--Lehman graph hashing algorithm.

The identifier is evaluated on the underlying quiver graph $G = (\mathcal{V}, \mathcal{E})$. Each node $v \in \mathcal{V}$ is assigned its rank $N_v$, and each edge $e = (v, v') \in \mathcal{E}$ is assigned its multiplicity $w_e$. The hash uniquely identifies the isomorphism class of the quiver:
\begin{equation}
    \text{id}(\mathcal{Q}) = \text{WL-Hash}\Big(G, \{N_v\}_{v \in \mathcal{V}}, \{w_e\}_{e \in \mathcal{E}}\Big)
\end{equation}

**Arguments:**
- `q` (`Quiver`): The quiver object.

**Example Usage:**
```python
from mqtools.core import QuiverNode
from mqtools.quiver import Quiver
from mqtools.generation_worker import get_quiver_id

nodes = [
    QuiverNode(rank=1, algebra="U"),
    QuiverNode(rank=2, algebra="U"),
    QuiverNode(rank=3, algebra="U"),
]
edges = [(0, 1, 1), (1, 2, 1)]
q = Quiver(node_list=nodes, edges_list=edges)

qid = get_quiver_id(q)
print(f"Quiver ID: {qid}")
```
*Output:*
```text
Quiver ID: 18accab9f60333a80c422eea3800ea33
```

### `save_database_graph`

Persists a directed graph containing the explored quiver network into a JSON file. The function writes the graph data $G$ to a temporary file before atomically replacing the target destination file to prevent corruption from concurrent access.

**Arguments:**
- `graph` (`nx.DiGraph`): The directed graph to save.
- `filename` (`str`): The path for the output JSON file.

**Example Usage:**
```python
import networkx as nx
from mqtools.generation_worker import save_database_graph

g = nx.DiGraph()
g.add_node("18accab9f60333a80c422eea3800ea33", rank=[1, 2, 3], dimHB=5)

save_database_graph(g, "test_db.json")
```
*Output:*
```text
Saved DB to test_db.json
```

### `load_database_graph`

Retrieves a directed graph representation of the quiver network from a JSON database file. If the requested file does not exist, it initializes and returns an empty directed graph.

**Arguments:**
- `filename` (`str`): The path to the input JSON file.

**Example Usage:**
```python
from mqtools.generation_worker import load_database_graph

g_loaded = load_database_graph("test_db.json")
print(f"Loaded DB nodes: {g_loaded.number_of_nodes()}")
```
*Output:*
```text
Loaded DB nodes: 1
```

### `load_visited_ids`

Extracts the set of all unique quiver identifiers (node IDs) previously processed and stored in the database. It streams the JSON file directly, bypassing the full instantiation of the `networkx` graph to minimize memory usage.

\begin{equation}
    \mathcal{I}_{\text{visited}} = \{ \text{id}(\mathcal{Q}_i) \,|\, \mathcal{Q}_i \in \text{database} \}
\end{equation}

**Arguments:**
- `filename` (`str`): The path to the input JSON file.

**Example Usage:**
```python
from mqtools.generation_worker import load_visited_ids

visited_ids = load_visited_ids("test_db.json")
print(f"Visited IDs: {len(visited_ids)}")
```
*Output:*
```text
Visited IDs: 1
```

### `process_hb_seeds`

Executes the breadth-first search of quiver deformations for a specific Higgs branch dimension $d_H$. It receives a set of initial seed quivers and applies Kraft--Procesi subtractions. 

The search imposes a strict condition that any daughter quiver $\widetilde{\mathcal{Q}}$ obtained via a subtraction $\mathcal{Q} \to \widetilde{\mathcal{Q}}$ must preserve the Higgs branch dimension, $d_H(\widetilde{\mathcal{Q}}) = d_H(\mathcal{Q}) = d_H$, and be classified as a "Good" theory. The exploration allows for tunneling through intermediate non-star-shaped quivers up to a specified recursion depth $D$. A new state is permanently recorded in the database if it satisfies the physical constraints and recovers a star-shaped topology.

\begin{equation}
    \mathcal{Q}_{k+1} \in \text{Deform}(\mathcal{Q}_k) \quad \text{subject to} \quad d_H(\mathcal{Q}_{k+1}) = d_H \quad \text{and} \quad \text{class}(\mathcal{Q}_{k+1}) = \text{Good}
\end{equation}

**Arguments:**
- `n_val` (`int`): Central node rank.
- `hb` (`int`): Higgs branch dimension.
- `seeds` (`List[Quiver]`): List of seed quivers.
- `current_max_depth` (`int`): Maximum recursion depth for non-star quivers.
- `output_dir` (`str`): Directory to save database files.

**Example Usage:**
```python
from mqtools.generation_worker import process_hb_seeds

out_msg = process_hb_seeds(
    n_val=2, hb=-5, seeds=[q], current_max_depth=1, output_dir="."
)
print(out_msg)
```
*Output:*
```text
  HB=-5: Processed 1 items. Saved to ./dataquiver_hb-5.json.
```

### `expand_batch`

Parallelizes the generation process by expanding a batch of quivers across multiple CPU cores. It iterates through the batch of candidates, identifies valid subtractions that preserve the Higgs branch dimension $d_H$ and yield "Good" theories, and returns a structured record of the transitions.

The resulting records distinguish between transitions that immediately arrive at a valid star-shaped quiver ("star" transitions) and those that traverse a non-star-shaped intermediate geometry ("tunnel" transitions). The depth of the non-star-shaped chain is monitored, terminating if it exceeds the maximum allowed depth $D_{\text{max}}$.

\begin{equation}
    \Delta(\mathcal{Q}) = \{ \widetilde{\mathcal{Q}} \mid \widetilde{\mathcal{Q}} \leftarrow \mathcal{Q}, \, d_H(\widetilde{\mathcal{Q}}) = d_H, \, \text{depth}(\widetilde{\mathcal{Q}}) < D_{\text{max}} \}
\end{equation}

**Arguments:**
- `batch_data` (`Tuple`): Data packet containing `(quivers_with_meta, n_val, hb_val, max_depth)`.

**Example Usage:**
```python
from mqtools.generation_worker import expand_batch

batch_data = ([(q, 0, None, "")], 2, -5, 1)
batch_results = expand_batch(batch_data)
print(f"Number of generated descendants: {len(batch_results)}")
```
*Output:*
```text
Number of generated descendants: 0
```


---

# `mqtools.deformation.base`

**Required Modules:** `mqtools.deformation.base`, `mqtools.quiver`
- `mqtools.deformation.subquiver`: Provides subquiver iterator structures.
- `mqtools.utils`: Utility functions, specifically for algebraic labels sorting.
- `mqtools.quiver`: Core `Quiver` representation.
- `mqtools.generation.dynkin`: Generators for finite and affine Dynkin templates.

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

## Class `BaseDeformer`

### `__init__`

Initializes the `BaseDeformer` with a specified `Quiver` instance, establishing the topological structure of the gauge theory for subsequent deformation evaluations.

This method binds the top-level macroscopic theory $\mathcal{T}$ (encoded as a `Quiver`) to the internal state. The quiver is defined by the set of gauge nodes $V$, flavor nodes $F$, and the adjacency matrix $A$. The initialization maps the graph properties:
\begin{equation}
\mathcal{Q} = (V, F, A) \mapsto \text{deformer.quiver} \, ,
\end{equation}
where $A_{vv'}$ denotes the exact adjacency elements evaluated during subquiver matching routines.

**Arguments:**
- `quiver` (`Quiver`): The physical quiver defining the gauge and flavor nodes of the theory.

**Example Usage:**
```python
import mqtools.deformation.subquiver
import mqtools.utils
import mqtools.generation.dynkin
from mqtools.quiver import Quiver
from mqtools.deformation.base import BaseDeformer

quiver_dict = {
    0: {"name": "SU(2)", "type": "gauge", "rank": 2},
    1: {"name": "SU(4)", "type": "flavor", "rank": 4},
}
edges = [(0, 1, 1)]
q = Quiver(quiver_dict, edges)

deformer = BaseDeformer(q)
print("Successfully instantiated BaseDeformer.")
print(f"Stored Quiver instance: {deformer.quiver.__class__.__name__}")
print(f"Quiver node count: {deformer.quiver.graph.number_of_nodes()}")
```

**Output:**
```text
Successfully instantiated BaseDeformer.
Stored Quiver instance: Quiver
Quiver node count: 2
```


---

# Module `mqtools.deformation.deformer`

## Required Modules
**Required Modules:** `mqtools.deformation.deformer`, `mqtools.quiver`, `mqtools.core`

This module requires `mqtools.deformation.subquiver`, `mqtools.quiver`, and `mqtools.deformation.base`. These dependencies provide the foundational `Quiver` objects, the iterator routines for non-trivial subgraphs, and the base deformer structure.

*Note: All functions and classes include native Python docstrings accessible via the \`help()\` function.*

## Class `QuiverDeformer`

The `QuiverDeformer` computes quiver deformations (transitions). A valid transition identifies a finite or affine Dynkin subquiver, scales its ranks by a multiplier $m$, and subtracts it from the original quiver. A rebalancing $U(m)$ node is added to conserve the excess configurations.

### `find_subtractions`

The `find_subtractions` generator yields valid quiver deformations. It iterates over connected subquivers of the parent quiver and cross-references them against finite and affine Dynkin templates. The rank condition requires:
$$
r_{q_i} \geq m \cdot r_{t_i} \,, \tag{1}
$$
where $r_{q_i}$ denotes the rank of the $i$-th node in the parent quiver and $r_{t_i}$ is the rank of the homologous node in the Dynkin template, scaled uniformly by the multiplier $m$.

**Arguments:**
- `m` (`int`, optional): The multiplier. If `None`, sweeps from 1 up to the maximum rank in the parent quiver. Defaults to `None`.
- `rank_limit` (`int`): The maximum rank size of templates to consider. Defaults to `10`.
- `algebra` (`Union[str, List[str]]`, optional): Specific algebra families to restrict the search. Defaults to `None`.
- `keep_connected` (`bool`): If `True`, filters deformations that fragment the parent quiver into disconnected components. Defaults to `False`.
- `include_affine` (`bool`): Flags whether to include affine templates in the search. Defaults to `True`.
- `check_hb` (`bool`): If `True`, filters out transitions that change the Higgs branch dimension. Defaults to `True`.

**Example Usage:**
```python
from mqtools.quiver import Quiver
from mqtools.core import QuiverNode
from mqtools.deformation.deformer import QuiverDeformer

# Initialize an affine E6 quiver with scaled ranks
nodes = [QuiverNode(rank=r * 2) for r in [1, 2, 3, 2, 1, 2, 1]]
edges = [(2, 1, 1), (1, 0, 1), (2, 3, 1), (3, 4, 1), (2, 5, 1), (5, 6, 1)]
q = Quiver(nodes, edges)

deformer = QuiverDeformer(q)
subtractions = list(deformer.find_subtractions())
if subtractions:
    name, sub, temp, m, res = subtractions[0]
    print(f"Algebra: {name}, Multiplier: {m}, Resulting nodes: {res.n}")
```
Output:
```
Algebra: A3, Multiplier: 4, Resulting nodes: 6
```

### `apply_subtraction`

The `apply_subtraction` method executes the subtraction of the Dynkin template and rebalances the system. The resulting deformed ranks $r_{q_i}'$ are determined by:
$$
r_{q_i}' = r_{q_i} - m \cdot r_{t_i} \,. \tag{2}
$$
To rebalance the configuration, the edge weight $w_{i, m}$ connecting the $i$-th node to the added $U(m)$ node is extracted from the difference in the excess configurations:
$$
w_{i, m} = \frac{e_i(Q) - e_i(\widetilde{Q}_{\text{sub}})}{m} \,, \tag{3}
$$
where $e_i(Q)$ specifies the target original excess and $e_i(\widetilde{Q}_{\text{sub}})$ denotes the disrupted excess of the intermediate quiver configuration immediately following rank subtraction.

**Arguments:**
- `sub` (`SubQuiver`): The matched subquiver retaining the mapping signature.
- `template` (`Quiver`): The Dynkin template targeted for subtraction.
- `m` (`int`): The global scaling multiplier for the template ranks.
- `check_hb` (`bool`): If `True`, evaluates the conservation of the Higgs branch dimension; returns `None` if the condition is violated. Defaults to `True`.

**Example Usage:**
```python
# Continuing from the previous example
if subtractions:
    name, sub, temp, m, res = subtractions[0]
    res_applied = deformer.apply_subtraction(sub, temp, m, check_hb=True)
    if res_applied:
        print(
            f"Resulting nodes: {res_applied.n}, Ranks: {[res_applied.nodes[n].rank for n in range(res_applied.n)]}"
        )
```
Output:
```
Resulting nodes: 6, Ranks: [2, 2, 2, 4, 2, 4]
```


---

# `mqtools.deformation.subquiver`

**Required Modules:** `mqtools.deformation.subquiver`, `mqtools.quiver`, `networkx`

The `mqtools.deformation.subquiver` module provides the foundational algebraic logic for evaluating induced connected subgraphs within a parent quiver architecture. It handles the structural decomposition and reconstruction of subquivers, requiring the `mqtools.quiver` module to parse the foundational `Quiver` object classes and their respective adjacency geometries.

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

---

### `SubQuiver`

The `SubQuiver` class implements a topological container representing a connected induced subgraph extracted from a parent quiver topology. It preserves the mapping of indices relative to the parent structure while holding the isolated graphical configuration natively.

**Physical formulation:** Let the parent quiver $\mathcal{Q}$ be defined over the node set $\mathcal{I}_{\mathcal{Q}}$ and symmetric adjacency constraints $A_{uv}$. The subquiver restricts the topology to a subset $\mathcal{I}_{\mathcal{S}} \subseteq \mathcal{I}_{\mathcal{Q}}$. The localized connectivity is dictated by the induced adjacency sub-matrix defined precisely over the domain $u, v \in \mathcal{I}_{\mathcal{S}}$.

**Arguments:**
- `parent_quiver` (`Quiver`): The original parent quiver configuration from which the subquiver is extracted.
- `node_indices` (`List[int]`): The array of integer indices identifying the structural node subset $\mathcal{I}_{\mathcal{S}}$ relative to the parent $\mathcal{I}_{\mathcal{Q}}$.
- `graph` (`nx.Graph`): The isolated physical `networkx.Graph` encoding the induced symmetric subquiver topology.

**Example Usage:**
```python
from mqtools.quiver import Quiver, QuiverNode
from mqtools.deformation.subquiver import SubQuiver
import networkx as nx

q = Quiver([QuiverNode(rank=1)] * 3, [(0, 1, 1), (1, 2, 1)])
indices = [0, 1]
subgraph = q.graph.subgraph(indices).copy()

sq = SubQuiver(parent_quiver=q, node_indices=indices, graph=subgraph)
print(sq)
```
**Output:**
```text
SubQuiver(parent_quiver=<mqtools.quiver.Quiver object at 0x...>, node_indices=[0, 1], graph=<networkx.classes.graph.Graph object at 0x...>)
```

---

### `SubQuiver.n`

Evaluates the dimensional cardinality of the induced subquiver configuration by extracting the number of nodes present in the bounded topology.

**Physical formulation:** The subquiver node dimensionality $n_{\mathcal{S}}$ extracts the length of the set domain $\mathcal{I}_{\mathcal{S}}$ mapping the subquiver:
$$
n_{\mathcal{S}} = |\mathcal{I}_{\mathcal{S}}|
$$

**Arguments:**
*(Property, takes no arguments.)*

**Example Usage:**
```python
print(f"Subquiver node cardinality: {sq.n}")
```
**Output:**
```text
Subquiver node cardinality: 2
```

---

### `SubQuiver.get_quiver`

Transforms the encapsulated subquiver topological data into a mathematically standalone `Quiver` class initialization. It dynamically reindexes the local subspace $u \in \mathcal{I}_{\mathcal{S}}$ back to an absolute index sequence $i \in \{0, \dots, n_{\mathcal{S}}-1\}$ while selectively mutating or preserving the unitary node gauge ranks.

**Physical formulation:** The local mapping projects the original subspace node variables $N_u$ onto the reconstructed basis $\tilde{N}_i$. If the gauge rank overrides are provided uniformly or element-wise via the parameter vector $r_v$, the evaluation strictly enforces $\tilde{N}_i = r_i$. The localized adjacencies map symmetrically such that $\tilde{A}_{ij} = A_{\mathcal{M}(i)\mathcal{M}(j)}$ where $\mathcal{M}$ translates the local index domain back to the absolute $\mathcal{I}_{\mathcal{S}}$ subset geometry.

**Arguments:**
- `ranks` (`Union[int, List[int]]`, optional, default `None`): The new gauge unitary rank variables to assign the reconstructed basis nodes. Evaluates as a broadcast scalar or element-wise vector scaling. If undefined, inherently retains the initial rank configurations from the parent framework.

**Example Usage:**
```python
new_q = sq.get_quiver(ranks=2)
print(f"n={new_q.n}, Adj={new_q.get_adj_matrix()}")
```
**Output:**
```text
n=2, Adj=[[0.0, 1.0], [1.0, 0.0]]
```

---

### `SubQuiverIterator.__init__`

Constructs the iterator domain bounding the search space of strictly connected, induced subquivers across the full physical bounds of the given parent quiver. The iterator isolates bounds on the structural node sizes generated.

**Physical formulation:** The configuration limits the subset generator domain $\Omega$ over all subsets $\mathcal{S}$ satisfying strict node dimension inequalities:
$$
\Omega = \left\{ \mathcal{I}_{\mathcal{S}} \subset \mathcal{I}_{\mathcal{Q}} \;\Big|\; n_{\text{min}} \leq |\mathcal{I}_{\mathcal{S}}| \leq n_{\text{max}}, \text{ and } \mathcal{I}_{\mathcal{S}} \text{ is connected} \right\}
$$
The condition of connectivity strictly enforces that paths $A_{uv} > 0$ evaluate over all continuous $u, v \in \mathcal{I}_{\mathcal{S}}$.

**Arguments:**
- `quiver` (`Quiver`): The base algebraic quiver configuration enforcing the physical topology.
- `min_nodes` (`int`, optional, default `2`): The lower physical boundary scalar defining the minimum subquiver size $n_{\text{min}}$. 
- `max_nodes` (`int`, optional, default `None`): The upper physical boundary scalar defining the maximum subquiver size $n_{\text{max}}$. Defers to $n_{\mathcal{Q}}$ if omitted.

**Example Usage:**
```python
from mqtools.quiver import Quiver, QuiverNode
from mqtools.deformation.subquiver import SubQuiverIterator

q = Quiver([QuiverNode(rank=1)] * 3, [(0, 1, 1), (1, 2, 1)])
iterator = SubQuiverIterator(q, min_nodes=1, max_nodes=3)
print(f"Iterator domain spans max_nodes={iterator.max_nodes}")
```
**Output:**
```text
Iterator domain spans max_nodes=3
```

---

### `SubQuiverIterator.count`

Computes the total sum integer quantity representing the exhaustive cardinality of the yielded subsets within the iterator space. It explicitly traverses the iterator geometry once to resolve the scalar total.

**Physical formulation:** Evaluates the aggregate integral length of the restricted subset domain space:
$$
C = |\Omega| = \sum_{\mathcal{I}_{\mathcal{S}} \in \Omega} 1
$$

**Arguments:**
- `self` (`SubQuiverIterator`): The operating subquiver iterator stream instance.

**Example Usage:**
```python
iterator = SubQuiverIterator(q, min_nodes=1, max_nodes=3)
print(f"Total subquivers: {iterator.count()}")
```
**Output:**
```text
Total subquivers: 6
```

---

### `SubQuiverIterator.to_list`

Materializes the dynamic iterator generator stream into a rigidly stored list array object. It exhausts the full domain tree iteration explicitly and stores the ordered array of `SubQuiver` containers.

**Physical formulation:** Aggregates the dynamic states yielded over the bounded physical domain geometry into a single finite ordered matrix variable array:
$$
\mathcal{L} = \bigoplus_{\mathcal{I}_{\mathcal{S}} \in \Omega} \mathcal{S}(\mathcal{I}_{\mathcal{S}})
$$

**Arguments:**
- `self` (`SubQuiverIterator`): The operating subquiver iterator stream instance.

**Example Usage:**
```python
iterator = SubQuiverIterator(q, min_nodes=1, max_nodes=3)
sq_list = iterator.to_list()
for sq in sq_list:
    print(sq.node_indices)
```
**Output:**
```text
[0]
[1]
[2]
[0, 1]
[1, 2]
[0, 1, 2]
```


---

# Module: `mqtools.deformation.subtraction`

## Required Modules
**Required Modules:** `mqtools.deformation.subtraction`, `mqtools.quiver`, `mqtools.generation.dynkin`

This module requires `mqtools.deformation.subquiver`, `mqtools.quiver`, and `mqtools.deformation.base`. The `mqtools.quiver` module provides the core `Quiver` data structure representing the gauge theory. The `mqtools.deformation.subquiver` module implements the iterators necessary to locate and match sub-diagrams within the parent quiver. The `mqtools.deformation.base` module provides the abstract base class `BaseDeformer` that orchestrates the overall deformation framework.

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

### QuiverSubtraction.find_subtractions

The `find_subtractions` method identifies all valid affine Dynkin subquivers within a parent quiver $\mathcal{Q}$ that can be subtracted to generate a new theory along the Hasse diagram. The algorithm iterates over all connected subgraphs of $\mathcal{Q}$ via `SubQuiverIterator`. For each subquiver $\mathcal{S} \subset \mathcal{Q}$, the topology and ranks are compared against a pre-computed list of affine Dynkin templates $\mathcal{T}_{\text{aff}}$. A subtraction is physically valid if there exists an isomorphic mapping between the nodes of $\mathcal{S}$ and $\mathcal{T}_{\text{aff}}$, such that the gauge rank at each node in the parent quiver is greater than or equal to the corresponding rank in the affine template.

The constraint for a valid subtraction is governed by the gauge ranks $N_v$ of the nodes $v \in \mathcal{V}_{\mathcal{S}}$ and the ranks $n_v$ of the nodes in the template $\mathcal{T}_{\text{aff}}$:
\begin{equation}
    N_v \geq n_v \, , \quad \forall v \in \mathcal{V}_{\mathcal{S}} \, .
\end{equation}
The method yields the algebra name of the template, the matched subquiver containing the explicit mapping, and the template quiver itself.

**Arguments:**
- `rank_limit` (`int`, default: `10`): The maximum gauge rank of the affine Dynkin templates to consider during the search.
- `algebra` (`Union[str, List[str]]`, default: `None`): Specifies particular algebra families (e.g., `['SU', 'SO']`) to restrict the template search.
- `keep_connected` (`bool`, default: `False`): If `True`, restricts the output to subtractions that do not disconnect the remaining parent quiver graph upon subtraction.

**Example Usage:**
```python
from mqtools.quiver import Quiver, QuiverNode
from mqtools.deformation.subtraction import QuiverSubtraction
from mqtools.generation.dynkin import AffineDynkinQuivers

# Construct an E6^(1) quiver and scale its ranks by 2
q = AffineDynkinQuivers("SU").get_e6()
for n in q.graph.nodes:
    q.graph.nodes[n]["data"].rank *= 2

subtractor = QuiverSubtraction(q)
subtractions = list(subtractor.find_subtractions())

print(f"Found subtractions: {len(subtractions)}")
for name, sub, template in subtractions:
    print(f"Algebra: {name}")
    print(f"Sub mapping: {sub.mapping}")
```
**Output:**
```text
Found subtractions: 1
Algebra: E6^(1)
Sub mapping: {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6}
```


### QuiverSubtraction.apply_subtraction

The `apply_subtraction` method performs the quiver subtraction transition, mapping the parent quiver $\mathcal{Q}$ to a new quiver $\widetilde{\mathcal{Q}}$. The operation reduces the ranks of the nodes $v \in \mathcal{V}_{\mathcal{S}}$ by the corresponding template ranks $n_v$. To preserve the physical gauge anomalies (excesses) of the spectator nodes that are not fully removed, a new $\text{U}(1)$ rebalancing node is introduced. The algorithm computes the required number of bifundamental hypermultiplets between the spectator nodes and the $\text{U}(1)$ node to balance the excess.

Let $e_i$ denote the excess of the $i$-th node in the parent quiver $\mathcal{Q}$, and $\tilde{e}_i$ denote its excess in the intermediate quiver after the rank subtraction step. The number of bifundamental hypermultiplets (edges) $A_{i, \text{U}(1)}$ added between node $i$ and the rebalancing $\text{U}(1)$ node is determined by:
\begin{equation}
    A_{i, \text{U}(1)} = \max(0, e_i - \tilde{e}_i) \, .
\end{equation}
Finally, the connection components are recomputed and zero-rank nodes are dropped.

**Arguments:**
- `sub` (`SubQuiver`): The matched subquiver identified by `find_subtractions`, which contains the node mapping dictionary.
- `template` (`Quiver`): The affine Dynkin quiver template to subtract from the parent quiver.

**Example Usage:**
```python
from mqtools.quiver import Quiver, QuiverNode
from mqtools.deformation.subtraction import QuiverSubtraction
from mqtools.generation.dynkin import AffineDynkinQuivers

# Construct an E6^(1) quiver and scale its ranks by 2
q = AffineDynkinQuivers("SU").get_e6()
for n in q.graph.nodes:
    q.graph.nodes[n]["data"].rank *= 2

subtractor = QuiverSubtraction(q)
name, sub, template = next(subtractor.find_subtractions())

q_new = subtractor.apply_subtraction(sub, template)

print("Nodes in subtracted quiver:")
for n, data in q_new.graph.nodes(data=True):
    node = data["data"]
    print(f"Node {n}: rank={node.rank}, rebalancing={node.is_rebalancing}")
```
**Output:**
```text
Nodes in subtracted quiver:
Node 0: rank=1, rebalancing=False
Node 1: rank=2, rebalancing=False
Node 2: rank=3, rebalancing=False
Node 3: rank=2, rebalancing=False
Node 4: rank=1, rebalancing=False
Node 5: rank=2, rebalancing=False
Node 6: rank=1, rebalancing=False
Node 7: rank=1, rebalancing=True
```


---

# Module: `mqtools.diagrams.base`

**Required Modules:** `mqtools.diagrams.base`, `mqtools.quiver`, `mqtools.generation.dynkin`

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

The `BaseDiagram` class provides the foundational engine for constructing hierarchical directed graphs of theories, such as Hasse diagrams and deformer diagrams. It tracks discrete theories generated via top-down string theory approaches and organizes them into a hierarchy by tracking directed edges representing physical transitions, such as Higgs branch flows or generalized deformations. 

### `__init__`

The diagram engine requires a parent quiver, which acts as the root node of the generated hierarchy. The class internally utilizes Weisfeiler-Lehman hashing to enforce isomorphism checks between quivers during construction, mapping structurally identical theories to single nodes in the directed graph $\mathcal{G} = (\mathcal{V}, \mathcal{E})$. 

For a graph $\mathcal{G}$, we define the vertex set $\mathcal{V}$ where each $v \in \mathcal{V}$ corresponds to an isomorphism class of a quiver theory $\mathcal{T}_v$.

**Arguments:**
- `parent_quiver` (Quiver): The parent quiver theory from which the diagram is generated.

**Example Usage:**
```python
from mqtools.quiver import Quiver
from mqtools.diagrams.base import BaseDiagram
from mqtools.generation.dynkin import AffineDynkinQuivers

generator = AffineDynkinQuivers("su")
q_parent = generator.get_an(2)
diagram = BaseDiagram(q_parent)
```

### `build`

This method constructs the hierarchical directed graph of theories. In the base class, this method is purely abstract and raises an exception. It must be explicitly overridden by subclasses to define the specific generation algorithm. Let $S$ denote the set of algebraic deformations or transitions; the subclasses generate the edge set $\mathcal{E}$ by systematically applying elements $s \in S$. 

**Arguments:**
- `**kwargs`: Additional parameters for the diagram generation.

**Example Usage:**
```python
try:
    diagram.build()
except NotImplementedError as e:
    print(f"Build method raised: {e}")
```
*Output:*
```
Build method raised: Subclasses must implement build.
```

### `plot`

This method renders the directed graph diagram of theories. The layout can be arranged hierarchically by topological levels, or dimensionally according to the Higgs branch dimension $\dim_{\mathbb{H}} \mathcal{H}_v$ of each theory $v \in \mathcal{V}$. The visual representation can optionally embed the full quiver graph $\mathcal{T}_v$ directly inside the diagram nodes.

**Arguments:**
- `filename` (Optional[str]): If provided, saves the plot to this file path. Otherwise, displays the plot interactively. Default is `None`.
- `layout` (str): The graph layout algorithm to use. Options are `'hierarchical'`, `'dimension'`, `'circular'`, or `'spring'`. Default is `'hierarchical'`.
- `draw_quivers` (bool): If `True`, draws mini quiver plots inside the diagram nodes. Default is `False`.
- `quiver_size` (float): The relative size of the mini quivers when `draw_quivers=True`. Default is `0.15`.
- `hide_nodes` (bool): If `True`, hides the underlying networkx nodes when drawing quivers. Default is `False`.
- `title` (str): The title of the plot. Default is `'Diagram'`.
- `node_color` (str): The color of the networkx nodes. Default is `'lightblue'`.

**Example Usage:**
```python
# Assuming nodes and edges have been populated
diagram.plot(
    filename="test_plot.png", layout="hierarchical", draw_quivers=False
)
```
*Output:*
```
Diagram saved to test_plot.png
```

### `get_minimal_theories`

This method computes the subset of theories that reside at the bottom of the hierarchy, corresponding to the leaves of the directed acyclic graph. Specifically, it extracts the subset of vertices $\mathcal{V}_{\text{min}} \subset \mathcal{V}$ such that their out-degree is zero:
\begin{equation}
\mathcal{V}_{\text{min}} = \{ v \in \mathcal{V} \mid \text{deg}^+(v) = 0 \}
\end{equation}
where $\text{deg}^+(v)$ denotes the number of outgoing edges from $v$. Physically, these typically represent theories that admit no further deformations of the considered type.

**Arguments:**
- None.

**Example Usage:**
```python
q_child = generator.get_an(1)
node_parent = diagram._add_quiver_node(q_parent)
node_child = diagram._add_quiver_node(q_child)
diagram.graph.add_edge(node_parent, node_child, types=["higgs"])

print(f"Nodes in diagram: {diagram.graph.nodes()}")
print(f"Minimal theories: {diagram.get_minimal_theories()}")
```
*Output:*
```
Nodes in diagram: [0, 1]
Minimal theories: [1]
```

### `plot_theory_gallery`

This method renders a grid gallery of all distinct theory quivers $\mathcal{T}_v$ discovered and stored in the diagram $\mathcal{G}$. It iterates over the vertex set $\mathcal{V}$ and sequentially plots each associated quiver into a subplot.

**Arguments:**
- `cols` (int): The number of columns in the gallery grid. Default is `3`.
- `filename` (Optional[str]): If provided, saves the gallery to this file. Default is `None`.

**Example Usage:**
```python
diagram.plot_theory_gallery(filename="test_gallery.png")
```
*Output:*
```
Theory gallery saved to test_gallery.png
```


---

# Module: `mqtools.diagrams.deformer`

**Required Modules:** `mqtools.diagrams.deformer`, `mqtools.generation.dynkin`

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

The `mqtools.diagrams.deformer` module constructs the directed graph of allowed quiver deformations. It maps RG flows between interacting superconformal field theories induced by scaled Dynkin subtractions, restricting the network to 'Good' infrared fixed points that conserve the Higgs branch dimension.

### DeformerDiagram

The `DeformerDiagram` class constructs the deformation graph mapping valid transitions originating from a parent quiver theory.

#### build

Applies the `QuiverDeformer` recursively across the accessible theory space. A subtraction transition to a resultant child quiver $\mathcal{T}_d$ is retained as a valid physical deformation strictly when:
1. $\mathcal{T}_d$ is connected.
2. $\mathcal{T}_d$ is classified as a 'Good' theory.
3. The Higgs branch dimension remains invariant: $\dim \mathcal{H}(\mathcal{T}_d) = \dim \mathcal{H}(\mathcal{T}_0)$.
4. $\mathcal{T}_d$ is not a scaled affine quiver (preventing trivial cyclic non-terminating subtractions).

The invariant Higgs branch constraint enforces the conservation of the quaternionic dimension, explicitly computed from the foundational quiver data:
$$
\dim \mathcal{H} = n_H - n_V = \sum_{(i, j) \in E} w_{ij} N_i N_j - \sum_{v \in V_{\text{gauge}}} \dim G_v
$$
where $w_{ij}$ is the edge multiplicity, $N_i$ denotes the fundamental representation dimension of node $i$, and $V_{\text{gauge}}$ restricts the second sum strictly to propagating gauge nodes.

**Arguments:**
- `max_depth` (`Optional[int]`, default: `None`): The depth cutoff for the recursive tree generation.
- `rank_limit` (`int`, default: `10`): The maximum rank considered for the subtracted Dynkin templates.

**Example Usage:**
```python
from mqtools.generation.dynkin import AffineDynkinQuivers
from mqtools.diagrams.deformer import DeformerDiagram

q = AffineDynkinQuivers(6).get_e6()

diagram = DeformerDiagram(q)
diagram.build(max_depth=3)

print(f"Diagram nodes: {diagram.graph.number_of_nodes()}")
print(f"Diagram edges: {diagram.graph.number_of_edges()}")
```
*Output:*
```text
Diagram nodes: 8
Diagram edges: 19
```

#### plot

Renders the visual directed graph structure of the physical deformations. Individual theories constitute the nodes, connected by directed edges parametrised by the specific scaled Dynkin subtractions tracking the RG flows.

**Arguments:**
- `**kwargs`: Keyword arguments passed to the parent `BaseDiagram.plot` method.

**Example Usage:**
```python
from mqtools.generation.dynkin import AffineDynkinQuivers
from mqtools.diagrams.deformer import DeformerDiagram

q = AffineDynkinQuivers(6).get_e6()

diagram = DeformerDiagram(q)
diagram.build(max_depth=3)

# Pass draw_quivers=True to natively utilize mqtools.plotting
# and render the quiver graphs inside the diagram nodes.
diagram.plot(
    title="Deformer Diagram (Affine E6)",
    draw_quivers=True,
    quiver_size=0.15,
    filename="docs/images/mqtools_deformer_diagram.png",
)
```

**Output:**

![Deformer Diagram](images/mqtools_deformer_diagram.png)


---

# Module: `mqtools.diagrams.hasse`

## Required Modules
**Required Modules:** `mqtools.diagrams.hasse`, `mqtools.generation.dynkin`, `mqtools.generation.t_rho_sigma`

- `mqtools.deformation.subtraction`: Provides the core algorithms to subtract affine Dynkin subquivers.
- `mqtools.nilpotent_orbits.catalog`: Supplies the catalog of nilpotent orbits and their dimensions for identification.
- `mqtools.diagrams.base`: Defines the base diagram infrastructure.

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

### HasseDiagram.build
This method constructs a directed acyclic graph mapping the hierarchy of quiver subtractions. It initializes the diagram with a parent quiver at the root and recursively identifies and applies valid affine Dynkin subtractions up to a specified rank or depth limit.

The construction of the Hasse diagram formalizes the partially ordered set (poset) of theories interconnected by Higgs branch renormalization group flows, which map to transitions between symplectic leaves of the moduli space. The subtraction of an affine Dynkin subquiver $\mathcal{T}_{\text{sub}}$ from a parent theory $\mathcal{T}$ yields a descendant theory $\mathcal{T}'$. This transition reflects a generalized Kraft--Procesi transition. The set of reachable theories forms a poset $\mathcal{P}$, where $\mathcal{T}' \le \mathcal{T}$ if there exists a sequence of valid subtractions reducing $\mathcal{T}$ to $\mathcal{T}'$. The algorithm recursively maps this structure by evaluating possible subtractions at each node.

**Arguments:**
- `rank_limit` (int, default: 10): The maximum rank of affine Dynkin templates to consider.
- `algebra` (Optional[List[str]], default: None): Specific algebra families to restrict the search to.
- `max_depth` (Optional[int], default: None): The maximum recursion depth for diagram generation.

**Example Usage:**
```python
from mqtools.generation.dynkin import AffineDynkinQuivers
from mqtools.diagrams.hasse import HasseDiagram
import mqtools.deformation.subtraction
import mqtools.nilpotent_orbits.catalog
import mqtools.diagrams.base

q = AffineDynkinQuivers(rank_algebra="U(1)").get_dn(4)
diagram = HasseDiagram(parent_quiver=q)
diagram.build(rank_limit=4, max_depth=2)

print("Graph Nodes:", diagram.graph.nodes)
print("Graph Edges:", diagram.graph.edges(data=True))
```

**Output:**
```text
Graph Nodes: [0, 1]
Graph Edges: [(0, 1, {'types': ['D4^(1)']})]
```

### HasseDiagram.plot
This method visualizes the Hasse diagram using the underlying plotting backend inherited from `BaseDiagram`.

The visualization assigns spatial coordinates to the elements of the poset $\mathcal{P}$, generating a topological representation of the web of RG flows.

**Arguments:**
- `**kwargs`: Arbitrary keyword arguments parsed to the underlying plotting backend. Overrides default title and color if specified.

**Example Usage:**
```python
from mqtools.generation.dynkin import AffineDynkinQuivers
from mqtools.diagrams.hasse import HasseDiagram
import mqtools.deformation.subtraction
import mqtools.nilpotent_orbits.catalog
import mqtools.diagrams.base

q = AffineDynkinQuivers(rank_algebra="U(1)").get_dn(4)
diagram = HasseDiagram(parent_quiver=q)
diagram.build(rank_limit=4, max_depth=2)

diagram.plot(
    title="Hasse Diagram of Affine D4",
    draw_quivers=True,
    quiver_size=0.15,
    filename="docs/images/mqtools_hasse_diagram.png",
)
```

**Output:**

![Hasse Diagram](images/mqtools_hasse_diagram.png)


### HasseDiagram.identify_nilpotent_orbit
This method identifies the specific nilpotent orbit corresponding to the parent quiver of the Hasse diagram. It computes the complex dimension of the Coulomb branch of the root quiver and matches it against the dimensions of nilpotent orbits in the catalog for a given algebra.

For a theory $\mathcal{T}$ with an associated Coulomb branch $\mathcal{C}$, the complex dimension $\dim_{\mathbb{C}}(\mathcal{C})$ is determined by the gauge group ranks. When the moduli space coincides with the closure of a nilpotent orbit $\mathcal{O}$ in a simple Lie algebra $\mathfrak{g}$, we have
$$
\dim_{\mathbb{C}}(\mathcal{O}) = \dim_{\mathbb{C}}(\mathcal{C}) \, .
$$
This method extracts $\dim_{\mathbb{C}}(\mathcal{C})$ directly from the `parent_quiver` and queries the catalog for partitions or Bala--Carter labels in $\mathfrak{g}$ that reproduce this exact dimension.

**Arguments:**
- `algebra_str` (str): The flavor symmetry algebra (e.g. 'A2', 'B3', 'C4', 'D5', 'E6', 'F4').

**Example Usage:**
```python
from mqtools.generation.t_rho_sigma import TSU
from mqtools.diagrams.hasse import HasseDiagram

# Consider the T(SU(4)) quiver, parameterized by maximal partitions
q = TSU(rho=[1, 1, 1, 1], sigma=[1, 1, 1, 1])
diagram = HasseDiagram(parent_quiver=q)

# The flavor symmetry algebra is A3 for SU(4)
orbit = diagram.identify_nilpotent_orbit("A3")

print("Identified Orbit:", orbit)
```

**Output:**
```text
Identified Orbit: ['[2, 1, 1]']
```


---

# `mqtools.hilbert_series.branches.coulomb.core`

**Required Modules:** `mqtools.hilbert_series.branches.coulomb.core`, `mqtools.core`, `mqtools.quiver`
These modules provide the foundational data structures for quivers (`mqtools.core`, `mqtools.quiver`), the algorithms for evaluating conformal dimensions and classical factors (`mqtools.hilbert_series.branches.coulomb.utils`, `mqtools.hilbert_series.branches.coulomb.numba_compute`), and symmetry analysis utilities for wreathed series (`mqtools.analysis`).

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

### `hilbert_series_coulomb`

Computes the unrefined and refined Coulomb branch Hilbert series of a 3d $\mathcal{N}=4$ quiver gauge theory by explicitly expanding the monopole formula. The algorithm evaluates the graph width of the quiver and dynamically selects either a Depth-First Search (DFS) or a Dynamic Programming (DP) approach to compute the series coefficients. For orthosymplectic quivers, it separates the evaluation into integer and half-integer GNO charge sectors.

The Coulomb branch Hilbert series is defined as
\begin{equation}
    H_C(t) = \sum_{m} t^{\Delta(m)} P(m, t) \, ,
\end{equation}
where the summation extends over the magnetic fluxes $m_v$ associated with each gauge node $v$. For a given configuration of fluxes, the conformal dimension $\Delta(m)$ is given by
\begin{equation}
    \Delta(m) = \frac{1}{2} \sum_{u, v} A_{uv} \sum_{i=1}^{r_u} \sum_{j=1}^{r_v} |m_{u,i} - m_{v,j}| - \sum_{v} \sum_{i < j}^{r_v} |m_{v,i} - m_{v,j}| \, ,
\end{equation}
where $r_v$ is the rank of the gauge group at node $v$, and $A_{uv}$ is the adjacency matrix recording the number of bifundamental hypermultiplets between nodes $u$ and $v$. The classical factor $P(m, t)$ is the product of the Casimir invariants of the residual gauge symmetry preserving the flux configuration $m$. For orthosymplectic quivers, the sum over fluxes incorporates the rank shift $\epsilon_v \in \{0, 1\}$ associated with $\text{SO}(2r_v + \epsilon_v)$ groups.

**Arguments:**
- `quiver` (`Quiver`): The quiver diagram object.
- `max_flux` (`int`, optional): The maximum flux value to truncate the infinite sum. Defaults to `order`.
- `order` (`int`): The maximum order of the $t$ expansion. Defaults to 10.
- `decoupling_node` (`bool`, optional): Whether to apply $\text{U}(1)$ gauge fixing. Automatically determined if None.
- `as_list` (`bool`): If True, returns a list of coefficients. If False, returns a sympy expression. Defaults to True.
- `double_charge` (`bool`): Internal flag for doubling charges. Defaults to False.
- `max_mem_gb` (`int`): Maximum memory in GB allowed for the DP state space. Defaults to 40.
- `dp_width_threshold` (`int`): Max dependency width before switching to DFS. Defaults to 5.
- `dp_state_threshold` (`int`): Max expected DP states before switching to DFS. Defaults to 1000000.
- `num_cpus` (`int`): Number of CPU threads to use for parallel Numba execution. Defaults to 1.
- `force_dfs` (`bool`): If True, forces the use of the DFS algorithm. Defaults to False.
- `refined` (`bool`): If True, retains global symmetry (topological) fugacities. Defaults to False.

**Example Usage:**
```python
from mqtools.core import QuiverNode
from mqtools.quiver import Quiver
from mqtools.hilbert_series.branches.coulomb.core import hilbert_series_coulomb

nodes = [
    QuiverNode(rank=1, is_flavor=False, algebra="U"),
    QuiverNode(rank=2, is_flavor=True, algebra="U"),
]
edges = [(0, 1)]
Q = Quiver(nodes, edges)

hs_coulomb = hilbert_series_coulomb(Q, order=4, as_list=False)
print(hs_coulomb)
```
Output:
```
9*t**4 + 7*t**3 + 5*t**2 + 3*t + 1
```

### `hilbert_series_wreathed_coulomb`

Computes the wreathed Coulomb branch Hilbert series for a 3d $\mathcal{N}=4$ quiver gauge theory admitting a discrete global symmetry $\Gamma$. The symmetry group acts by permuting the gauge nodes and their corresponding magnetic fluxes.

The wreathed Coulomb branch Hilbert series is given by the discrete gauging average
\begin{equation}
    H_{C}^{\Gamma}(t) = \frac{1}{|\Gamma|} \sum_{g \in \Gamma} H_C(g, t) \, ,
\end{equation}
where $H_C(g, t)$ is the Coulomb branch Hilbert series twisted by the group element $g \in \Gamma$. The twisted series restricts the flux summation to configurations that are invariant under the permutation $g$, identifying the variables associated with the gauge nodes in the same cycle of $g$. The topological fugacities are correspondingly transformed according to the action of $g$.

**Arguments:**
- `quiver` (`Quiver`): The quiver diagram object.
- `group` (`list`, optional): The explicit group elements (permutations) to average over.
- `generators` (`list`, optional): Group generators to construct the group if not provided.
- `max_flux` (`int`, optional): The maximum flux value. Defaults to `order`.
- `order` (`int`): The maximum order of the $t$ expansion. Defaults to 10.
- `decoupling_node` (`bool`, optional): Whether to apply $\text{U}(1)$ gauge fixing. Automatically determined if None.
- `as_list` (`bool`): If True, returns a list of coefficients. If False, returns a sympy expression. Defaults to True.
- `max_mem_gb` (`int`): Maximum memory in GB allowed for the DP state space. Defaults to 40.
- `dp_width_threshold` (`int`): Max dependency width before switching to DFS. Defaults to 5.
- `dp_state_threshold` (`int`): Max expected DP states before switching to DFS. Defaults to 1000000.
- `num_cpus` (`int`): Number of CPU threads to use for parallel execution. Defaults to 1.
- `force_dfs` (`bool`): If True, forces the use of the DFS algorithm. Defaults to False.
- `refined` (`bool`): If True, retains global symmetry fugacities. Defaults to False.
- `double_charge` (`bool`): Internal flag for doubling charges. Defaults to False.

**Example Usage:**
```python
from mqtools.core import QuiverNode
from mqtools.quiver import Quiver
from mqtools.hilbert_series.branches.coulomb.core import (
    hilbert_series_wreathed_coulomb,
)

nodes_A2 = [
    QuiverNode(rank=1, is_flavor=False, algebra="U"),
    QuiverNode(rank=1, is_flavor=False, algebra="U"),
    QuiverNode(rank=1, is_flavor=True, algebra="U"),
    QuiverNode(rank=1, is_flavor=True, algebra="U"),
]
edges_A2 = [(0, 1), (0, 2), (1, 3)]
Q_A2 = Quiver(nodes_A2, edges_A2)

hs_wreathed = hilbert_series_wreathed_coulomb(Q_A2, order=4, as_list=False)
print(hs_wreathed)
```
Output:
```
65*t**4 + 30*t**3 + 15*t**2 + 3*t + 1
```


---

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
- `half_int_flag` (Integer): Bit shift flag for half-integer dimension adjustments.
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
    half_int_flag=0,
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
- `half_int_flag` (Integer): Bit shift flag for half-integer dimension adjustments.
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
    half_int_flag=0,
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
- `half_int_flag` (Integer): Bit shift flag for half-integer dimension adjustments.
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
    half_int_flag=0,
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
- `half_int_flag` (Integer): Bit shift flag for half-integer dimension adjustments.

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
    half_int_flag=0,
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
- `half_int_flag` (Integer): Bit shift flag for half-integer dimension adjustments.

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
    half_int_flag=0,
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
- `half_int_flag` (Integer): Bit shift flag for half-integer dimension adjustments.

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
    half_int_flag=0,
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
- `half_int_flag` (Integer): Bit shift flag for half-integer dimension adjustments.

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
    half_int_flag=0,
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
- `half_int_flag` (Integer): Bit shift flag for half-integer dimension adjustments.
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
    half_int_flag=0,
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
- `half_int_flag` (Integer): Bit shift flag for half-integer dimension adjustments.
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
    half_int_flag=0,
)
print("Parallel Refined Branch Keys:", list(res_dfs_ref_par_branch.keys()))
```
**Output:**
```text
Parallel Refined Branch Keys: []
```


---

# `mqtools.hilbert_series.branches.coulomb.utils`

This module provides the core algebraic subroutines necessary for evaluating the Coulomb branch Hilbert series, specifically implementing the monopole dimension calculations, classical Casimir prefactors, and topological factorization criteria.

## Required Modules
**Required Modules:** `mqtools.hilbert_series.branches.coulomb.utils`, `mqtools.core`, `mqtools.quiver`, `sympy`


The module relies on the following components:
- `mqtools.core`: For underlying node configuration and data structures.
- `mqtools.quiver`: For the quiver graph representations.
- `mqtools.hilbert_series.utils.factorization`: For cut-vertex articulation protocols.

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

---

### `prefactor`

Computes the classical Casimir prefactor $P(t, m)$ for a single gauge node in the presence of a magnetic flux configuration.

**Physical Description**

The insertion of magnetic flux $m = (m_1, \dots, m_N)$ breaks the gauge symmetry $G \to H_m \subset G$. For a unitary gauge node $U(N)$, if the flux breaks the group into a product $\prod_k U(n_k)$, the classical prefactor evaluates the Haar measure over the unbroken subgroup:

$$ P(t, m) = \prod_k P_{U(n_k)}(0) = \prod_k \prod_{j=1}^{n_k} \frac{1}{1 - t^j} $$

**Arguments:**
- `m_vec` (`tuple`): A tuple of integers representing the magnetic flux vector.
- `t` (`sympy.Symbol`): The fugacity variable scaling the dimension.

**Example Usage:**
```python
import sympy as sp
from mqtools.hilbert_series.branches.coulomb.utils import prefactor

t = sp.Symbol("t")
m_vec = (2, 2, 0, 0, -1)
print(prefactor(m_vec, t))
```
**Output:**
```
1/((1 - t)**3*(1 - t**2)**2)
```

---

### `delta_contribution`

Evaluates the exact conformal dimension $\Delta(m)$ of the monopole operators defined over the entire quiver gauge theory.

**Physical Description**

The conformal dimension isolates the one-loop shift induced by the BPS monopoles. The implementation exactly follows the split into vector multiplet and hypermultiplet contributions:

$$ \Delta(m) = \Delta_{\text{hyper}} - \Delta_{\text{vector}} $$

For hypermultiplets connecting nodes $u$ and $v$ with link multiplicity $w_{uv}$:
$$ \Delta_{\text{hyper}} = \frac{1}{2} \sum_{u, v} w_{uv} \sum_{i,j} \left( |m_{u,i} - m_{v,j}| + |m_{u,i} + m_{v,j}| \right) $$
Where the weights intrinsically sum over the signed root reflections for orthogonal/symplectic gauge groups, while restricting to $|m_{u,i} - m_{v,j}|$ for pure unitary components. It also properly evaluates the $\epsilon_u$ and $\epsilon_v$ parity indicators for $SO(\text{odd})$ interactions.

The negative vector multiplet contribution is isolated directly from the roots of the corresponding gauge algebra:
$$ \Delta_{\text{vector}} = \sum_u \sum_{\alpha \in \Phi^+_u} |\alpha(m_u)| $$

**Arguments:**
- `quiver` (`Quiver`): The Quiver object parameterizing the gauge theory.
- `m_map` (`dict`): A mapping from integer node indices to their respective magnetic flux tuples $m_u$.

**Example Usage:**
```python
from mqtools.quiver import Quiver
from mqtools.core import QuiverNode
from mqtools.hilbert_series.branches.coulomb.utils import delta_contribution

node_list = [
    QuiverNode(rank=2, algebra="U"),
    QuiverNode(rank=3, algebra="U"),
    QuiverNode(rank=1, algebra="U"),
]
quiver = Quiver(node_list, [(0, 1), (1, 2)])
quiver.graph[0][1]["weight"] = 1
quiver.graph[1][2]["weight"] = 1

m_map = {0: (1, 0), 1: (1, 0, -1), 2: (0,)}
print(delta_contribution(quiver, m_map))
```
**Output:**
```
-3/2
```

---

### `generate_fluxes`

Generates Weyl-ordered magnetic flux vectors constrained by a maximum cutoff limit.

**Physical Description**

The monopole summation over the weight lattice is truncated for numerical evaluation. To avoid double-counting equivalent sectors in the presence of Weyl symmetry, the generated flux configurations $m = (m_1, \dots, m_r)$ are strictly ordered:

$$ m_1 \geq m_2 \geq \dots \geq m_r \quad \text{with} \quad |m_i| \leq m_{\text{limit}} $$

**Arguments:**
- `rank` (`int`): The rank $r$ of the corresponding gauge node.
- `limit` (`int`): The absolute truncation bound $m_{\text{limit}}$.

**Example Usage:**
```python
from mqtools.hilbert_series.branches.coulomb.utils import generate_fluxes

print(list(generate_fluxes(rank=2, limit=1)))
```
**Output:**
```
[(1, 1), (1, 0), (1, -1), (0, 0), (0, -1), (-1, -1)]
```

---

### `mixing_dim_2x`

Computes the 2x rescaled mixing dimension contribution from a bifundamental hypermultiplet.

**Physical Description**

In local computations for dynamic programming evaluation, fractional exponents are avoided by universally rescaling the dimension by a factor of 2. The bifundamental mixing dimension between unitary nodes $u$ and $v$ is given by:

$$ 2 \Delta_{uv} = w_{uv} \sum_{i,j} |m_{u,i} - m_{v,j}| $$

**Arguments:**
- `m_u` (`tuple`): The integer magnetic flux at node $u$.
- `m_v` (`tuple`): The integer magnetic flux at node $v$.
- `weight` (`int`): The multiplicity (number of edges) $w_{uv}$ between $u$ and $v$.

**Example Usage:**
```python
from mqtools.hilbert_series.branches.coulomb.utils import mixing_dim_2x

m_u = (1, 0)
m_v = (0, -1)
print(mixing_dim_2x(m_u, m_v, weight=1))
```
**Output:**
```
4
```

---

### `prefactor_series_2x`

Generates the Taylor expansion of the Casimir prefactor $P(t, m)$ rescaled in terms of $t^2$.

**Physical Description**

To interface with the $2\Delta(m)$ dimension rescaling, the Casimir invariant $P(t, m)$ must be evaluated dynamically in terms of the $t^2$ parameterization. This algorithm isolates the unbroken gauge group contribution and constructs the respective series truncated at $k = \text{order}_{2x}$:

$$ P(t^2, m) = \sum_{k=0}^{\lfloor \text{order}_{2x}/2 \rfloor} c_{2k} (t^2)^{2k} $$

**Arguments:**
- `m_vec` (`tuple`): The magnetic fluxes defining the residual unbroken subgroup.
- `order_2x` (`int`): The maximum truncation order in terms of the $t^2$ expansion.
- `algebra` (`str`): The gauge algebra. Defaults to `"U"`.
- `N` (`int`, optional): The fundamental dimension for SO algebras. Defaults to `None`.

**Example Usage:**
```python
from mqtools.hilbert_series.branches.coulomb.utils import prefactor_series_2x

print(dict(prefactor_series_2x(m_vec=(1, 1, 0), order_2x=10, algebra="U")))
```
**Output:**
```
{0: 1, 2: 2, 4: 4, 6: 6, 8: 9, 10: 12}
```

---

### `local_monopole_dim_2x`

Evaluates the localized monopole conformal dimension contribution isolated to a specific gauge node $u$, rescaled by 2.

**Physical Description**

This function localizes $\Delta(m)$ strictly to the terms structurally tied to node $u$, evaluating the negative vector contribution directly on the positive roots $\Phi^+_u$ and compiling the hypermultiplet contributions intersecting the node from adjacent flavors and self-loops:

$$ 2\Delta_u(m) = 2 \Delta_{\text{hyper}, u}(m) - 2 \Delta_{\text{vector}, u}(m) $$

**Arguments:**
- `quiver` (`Quiver`): The Quiver object defining the gauge theory structure.
- `u` (`int`): The integer index of the target gauge node.
- `m_vec` (`tuple`): The tuple of integers representing the magnetic flux at node $u$.
- `flavor_map` (`dict`): The dictionary mapping adjacent node indices to flavor configurations.

**Example Usage:**
```python
from mqtools.quiver import Quiver
from mqtools.core import QuiverNode
from mqtools.hilbert_series.branches.coulomb.utils import local_monopole_dim_2x

node_list = [
    QuiverNode(rank=2, algebra="U"),
    QuiverNode(rank=3, algebra="U"),
    QuiverNode(rank=1, algebra="U"),
]
quiver = Quiver(node_list, [(0, 1), (1, 2)])

print(local_monopole_dim_2x(quiver, u=0, m_vec=(1, 0), flavor_map={}))
```
**Output:**
```
-2
```

---

### `estimate_hs_complexity`

Estimates if the Coulomb branch Hilbert series computation will deploy the depth-first search (DFS) algorithm or the dynamic programming (DP) algorithm.

**Physical Description**

The choice of evaluation algorithm is structurally tied to the graph topology. By analyzing the maximum graph width constraint and traversing the total state parameter space limit, this function resolves the computational bounds enforcing either DFS (memory-efficient but computationally intensive) or DP (fast but memory-bounded) protocols.

**Arguments:**
- `quiver` (`Quiver`): The target quiver.
- `max_flux` (`int`): The imposed flux limit. Defaults to `10`.
- `force_dfs` (`bool`): Forces the deployment of DFS evaluation. Defaults to `False`.
- `gauge_fix` (`int` or `bool`, optional): Parameterizes the U(1) decoupled fixing node. Defaults to `None`.
- `dp_width_threshold` (`int`): Graph width limit triggering DP. Defaults to `5`.
- `dp_state_threshold` (`int`): Maximum memory state count limit triggering DP. Defaults to `1000000`.

**Example Usage:**
```python
from mqtools.quiver import Quiver
from mqtools.core import QuiverNode
from mqtools.hilbert_series.branches.coulomb.utils import estimate_hs_complexity

node_list = [
    QuiverNode(rank=2, algebra="U"),
    QuiverNode(rank=3, algebra="U"),
    QuiverNode(rank=1, algebra="U"),
]
quiver = Quiver(node_list, [(0, 1), (1, 2)])
print(estimate_hs_complexity(quiver, max_flux=2, dp_state_threshold=10))
```
**Output:**
```
True
```

---

### `get_best_cut_vertex`

Identifies the optimal gauge node for articulation to dynamically factorize the Coulomb branch.

**Physical Description**

For generic star-shaped or dynamically reducible topologies, separating the graph at a specific node $u_{cut}$ systematically decomposes the partition function summation:

$$ HS(t) = \sum_{m} \prod_{k} Z_{\text{branch}_k}(t, m) $$

This function isolates the cut-vertex that maximizes disjoint component sub-quivers upon removal, thereby strictly minimizing evaluation bounds.

**Arguments:**
- `quiver` (`Quiver`): The Quiver object to analyze.

**Example Usage:**
```python
from mqtools.quiver import Quiver
from mqtools.core import QuiverNode
from mqtools.hilbert_series.branches.coulomb.utils import get_best_cut_vertex

star_node_list = [
    QuiverNode(rank=2),
    QuiverNode(rank=1),
    QuiverNode(rank=1),
    QuiverNode(rank=1),
]
star_q = Quiver(star_node_list, [(0, 1), (0, 2), (0, 3)])
print(get_best_cut_vertex(star_q))
```
**Output:**
```
0
```


---

# Module: `mqtools.hilbert_series.branches.higgs.core`

**Required Modules:** `mqtools.hilbert_series.branches.higgs.core`, `mqtools.core`, `mqtools.quiver`
The `evaluation` module implements the character integration routines and the variable elimination scheme required to execute the dynamic programming calculation.

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

### `hilbert_series_higgs`

This function evaluates the Higgs branch Hilbert series of a quiver gauge theory by computing the plethystic exponential of the hypermultiplet generators, subtracting the vector multiplet characters, and integrating out the gauge group parameters using the Haar measure. To control computational complexity, the integration proceeds via variable elimination. It sequentially selects a gauge node, evaluates the integrals over its gauge fugacities (e.g., $x_v$, $y_{v,i}$), and propagates the resulting polynomial to adjacent nodes, preventing the accumulation of large intermediate algebraic expressions.

Setting `refined=False` evaluates flavor fugacities to 1, while `refined=True` preserves the dependence on the global symmetry representations. For a quiver with gauge nodes $V_{\text{gauge}}$, flavor nodes $V_{\text{flavor}}$, and edges $E$, the calculation evaluates the contour integral over the gauge fugacities $z_{v} \in \{x_v\} \cup \{y_{v,i}\}$:

$$
\text{HS}_{\text{HB}}(t) = \left[ \prod_{v \in V_{\text{gauge}}} \oint d\mu(G_v) \right] \text{PE} \left[ \sum_{e=(u,v) \in E} t \, \chi_{e}^{\text{hyper}}(z_u, z_v) - \sum_{v \in V_{\text{gauge}}} t^2 \, \chi_v^{\text{adj}}(z_v) \right]
$$

where $\chi_{e}^{\text{hyper}}$ is the character of the bifundamental matter content associated to the edge $e$, and $\chi_v^{\text{adj}}$ is the adjoint character of the gauge group $G_v$ at node $v$. The integration measure $d\mu(G_v)$ is the Weyl-invariant Haar measure.

**Arguments:**
- `quiver` (Quiver): The quiver diagram object.
- `order` (int): The maximum order of the $t$ expansion. Defaults to `10`.
- `mem_limit` (float): Minimum free memory required to continue computation, in GB. Defaults to `0.0`.
- `max_terms` (int): Maximum number of terms allowed in PolySeries structures to prevent memory exhaustion. Defaults to `10_000_000`.
- `refined` (bool): If True, retains global symmetry fugacities (flavor parameters). If False, evaluates them to 1. Defaults to `True`.
- `as_list` (bool): If True, returns a list of coefficients per $t^n$. Defaults to `False`.
- `verbose` (bool): If True, logs progress. Defaults to `False`.

**Example Usage:**
```python
from mqtools.core import QuiverNode
from mqtools.quiver import Quiver
from mqtools.hilbert_series.branches.higgs.core import hilbert_series_higgs

# Define a quiver with an SU(2) gauge node and an SU(4) global flavor node
nodes = [
    QuiverNode(rank=2, algebra="SU", is_flavor=False),
    QuiverNode(rank=4, algebra="U", is_flavor=True),
]
edges = [(0, 1)]
q = Quiver(nodes, edges)

# Compute the unrefined Higgs branch Hilbert series up to order t^4
res_expr = hilbert_series_higgs(q, order=4, refined=False, as_list=False)
print("Unrefined HS:", res_expr)
```

**Output:**
```text
Unrefined HS: 8918*t**4 + 1925*t**3 + 300*t**2 + 28*t + 1
```


---

# Higgs Branch Evaluation

**Required Modules:** `mqtools.hilbert_series.branches.higgs.evaluation`, `mqtools.core`, `mqtools.quiver`, `sympy`
- `mqtools.hilbert_series.utils.plethystics`: Provides the `PolySeries` implementation for polynomial ring arithmetic and plethystic exponentials.
- `mqtools.liealgebras.characters`: Computes the characters of fundamental, bifundamental, and adjoint representations, along with Haar measure integration.
- `mqtools.hilbert_series.branches.higgs.utils`: Supplies the utility structures for dynkin label extraction and polynomial residual extraction.

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

### `_evaluate_hs_higgs`

Evaluates the Higgs branch Hilbert series of a quiver gauge theory via the Molien--Weyl integral. The function assigns fugacities to the gauge and flavor representations, isolating the abelian components for decoupling. Edges correspond to matter transforming in bifundamental or fundamental representations, while nodes dictate gauge vector multiplet contributions and Haar measures. The character for every multiplet is constructed from the specified algebra and rank, and the plethystic exponential evaluates the symmetric products up to a specified order in the highest weight fugacities. The un-gauging proceeds by projecting onto the gauge singlets via variable integration over the respective Haar measures.

The function `_evaluate_hs_higgs` computes the Molien--Weyl integral over the gauge group $G = \prod_{v \in V_{\text{gauge}}} G_v$, where $V_{\text{gauge}}$ are the gauge nodes, and $V_{\text{flavor}}$ are the flavor nodes. Using the low-level variables $x_v$ for the $\text{U}(1)$ factors and $y_{v, i}$ for the non-abelian roots, the Hilbert series is given by:

$$
\mathrm{HS}(t, \boldsymbol{y}) = \left[ \prod_{v \in V_{\text{gauge}}} \oint d\mu_{G_v}(\boldsymbol{x}_v, \boldsymbol{y}_v) \right] \text{PE} \left[ \sum_{u, v} A_{u, v} f_{\text{hyper}}^{(u, v)}(t, \boldsymbol{x}, \boldsymbol{y}) - \sum_{v \in V_{\text{gauge}}} f_{\text{vector}}^{(v)}(t, \boldsymbol{x}_v, \boldsymbol{y}_v) \right]
$$

where the hypermultiplet character $f_{\text{hyper}}^{(u, v)}$ for an edge $e = (u,v)$ with multiplicity $A_{u, v}$ between unitary groups evaluates to:
$$
f_{\text{hyper}}^{(u, v)}(t, \boldsymbol{x}, \boldsymbol{y}) = t \left( \frac{x_v}{x_u} \chi_{\text{fund}}^{G_u}(\boldsymbol{y}_u) \chi_{\text{antifund}}^{G_v}(\boldsymbol{y}_v) + \frac{x_u}{x_v} \chi_{\text{antifund}}^{G_u}(\boldsymbol{y}_u) \chi_{\text{fund}}^{G_v}(\boldsymbol{y}_v) \right)
$$

For SO/USp gauge nodes, the edge character takes the form:
$$
f_{\text{hyper}}^{(u, v)}(t, \boldsymbol{x}, \boldsymbol{y}) = t \left( x_u x_v \chi_{\text{fund}}^{G_u}(\boldsymbol{y}_u) \chi_{\text{fund}}^{G_v}(\boldsymbol{y}_v) \right)
$$

The vector multiplet character subtracts the adjoint representation of the gauge nodes:
$$
f_{\text{vector}}^{(v)}(t, \boldsymbol{x}_v, \boldsymbol{y}_v) = t^2 \chi_{\text{adj}}^{G_v}(\boldsymbol{x}_v, \boldsymbol{y}_v)
$$

and the Haar measure $d\mu_{G_v}$ incorporates the Weyl integration for each gauge algebra.

**Arguments:**
- `quiver` (`Quiver`): The quiver gauge theory.
- `order` (`int`): The polynomial expansion order. Defaults to `10`.
- `mem_limit` (`float`): Memory limit for Plethystic expansion. Defaults to `0.0`.
- `max_terms` (`int`): Maximum terms to keep in the polynomial series. Defaults to `10_000_000`.
- `refined` (`bool`): Whether to keep the flavor fugacities unrefined. Defaults to `True`.
- `as_list` (`bool`): Whether to return the series as a list of coefficients. Defaults to `False`.
- `verbose` (`bool`): Whether to print progress. Defaults to `False`.

**Example Usage:**
```python
import sympy as sp
from mqtools.core import QuiverNode
from mqtools.quiver import Quiver
from mqtools.hilbert_series.branches.higgs.evaluation import _evaluate_hs_higgs

# Ensure Required Modules are initialized
# (mqtools.hilbert_series.utils.plethystics, mqtools.liealgebras.characters)
# These are loaded internally by _evaluate_hs_higgs.

nodes = [
    QuiverNode(rank=2, algebra="SU", is_flavor=False, epsilon=0),
    QuiverNode(rank=4, algebra="U", is_flavor=True, epsilon=0),
]
q = Quiver(nodes, [(0, 1)])

# Compute unrefined and refined series
hs_unrefined = _evaluate_hs_higgs(q, order=3, refined=False)
hs_refined = _evaluate_hs_higgs(q, order=2, refined=True)

print(f"Unrefined HS: {hs_unrefined}")
print(f"Refined HS: {hs_refined}")
```

**Output:**
```text
Unrefined HS: 1925*t**3 + 300*t**2 + 28*t + 1
Refined HS: t**2*(yf1_1**4/yf1_2**2 + yf1_1**3/(yf1_3*yf1_4) + yf1_1**3*yf1_3/(yf1_2*yf1_4) + yf1_1**3*yf1_4/(yf1_2*yf1_3) + yf1_1**3/(yf1_2*yf1_3*yf1_4) + yf1_1**3*yf1_3*yf1_4/yf1_2**2 + yf1_1**3*yf1_3/(yf1_2**2*yf1_4) + yf1_1**3*yf1_4/(yf1_2**2*yf1_3) + yf1_1**3*yf1_3*yf1_4/yf1_2**3 + yf1_1**2*yf1_2**2/(yf1_3**2*yf1_4**2) + yf1_1**2*yf1_2/yf1_4**2 + yf1_1**2*yf1_2/yf1_3**2 + yf1_1**2*yf1_2/(yf1_3**2*yf1_4**2) + yf1_1**2*yf1_3**2/yf1_4**2 + 2*yf1_1**2 + 2*yf1_1**2/yf1_4**2 + yf1_1**2*yf1_4**2/yf1_3**2 + 2*yf1_1**2/yf1_3**2 + yf1_1**2/(yf1_3**2*yf1_4**2) + yf1_1**2*yf1_3**2/yf1_2 + yf1_1**2*yf1_3**2/(yf1_2*yf1_4**2) + yf1_1**2*yf1_4**2/yf1_2 + 5*yf1_1**2/yf1_2 + yf1_1**2/(yf1_2*yf1_4**2) + yf1_1**2*yf1_4**2/(yf1_2*yf1_3**2) + yf1_1**2/(yf1_2*yf1_3**2) + yf1_1**2*yf1_3**2*yf1_4**2/yf1_2**2 + 2*yf1_1**2*yf1_3**2/yf1_2**2 + yf1_1**2*yf1_3**2/(yf1_2**2*yf1_4**2) + 2*yf1_1**2*yf1_4**2/yf1_2**2 + 2*yf1_1**2/yf1_2**2 + yf1_1**2*yf1_4**2/(yf1_2**2*yf1_3**2) + yf1_1**2*yf1_3**2*yf1_4**2/yf1_2**3 + yf1_1**2*yf1_3**2/yf1_2**3 + yf1_1**2*yf1_4**2/yf1_2**3 + yf1_1**2*yf1_3**2*yf1_4**2/yf1_2**4 + yf1_1*yf1_2**2/(yf1_3*yf1_4) + yf1_1*yf1_2**2/(yf1_3*yf1_4**3) + yf1_1*yf1_2**2/(yf1_3**3*yf1_4) + yf1_1*yf1_2*yf1_3/yf1_4 + yf1_1*yf1_2*yf1_3/yf1_4**3 + yf1_1*yf1_2*yf1_4/yf1_3 + 5*yf1_1*yf1_2/(yf1_3*yf1_4) + yf1_1*yf1_2/(yf1_3*yf1_4**3) + yf1_1*yf1_2*yf1_4/yf1_3**3 + yf1_1*yf1_2/(yf1_3**3*yf1_4) + yf1_1*yf1_3*yf1_4 + 5*yf1_1*yf1_3/yf1_4 + yf1_1*yf1_3/yf1_4**3 + 5*yf1_1*yf1_4/yf1_3 + 5*yf1_1/(yf1_3*yf1_4) + yf1_1*yf1_4/yf1_3**3 + yf1_1*yf1_3**3/(yf1_2*yf1_4) + 5*yf1_1*yf1_3*yf1_4/yf1_2 + 5*yf1_1*yf1_3/(yf1_2*yf1_4) + yf1_1*yf1_4**3/(yf1_2*yf1_3) + 5*yf1_1*yf1_4/(yf1_2*yf1_3) + yf1_1/(yf1_2*yf1_3*yf1_4) + yf1_1*yf1_3**3*yf1_4/yf1_2**2 + yf1_1*yf1_3**3/(yf1_2**2*yf1_4) + yf1_1*yf1_3*yf1_4**3/yf1_2**2 + 5*yf1_1*yf1_3*yf1_4/yf1_2**2 + yf1_1*yf1_3/(yf1_2**2*yf1_4) + yf1_1*yf1_4**3/(yf1_2**2*yf1_3) + yf1_1*yf1_4/(yf1_2**2*yf1_3) + yf1_1*yf1_3**3*yf1_4/yf1_2**3 + yf1_1*yf1_3*yf1_4**3/yf1_2**3 + yf1_1*yf1_3*yf1_4/yf1_2**3 + yf1_2**3/(yf1_3**2*yf1_4**2) + yf1_2**2 + 2*yf1_2**2/yf1_4**2 + yf1_2**2/yf1_4**4 + 2*yf1_2**2/yf1_3**2 + 2*yf1_2**2/(yf1_3**2*yf1_4**2) + yf1_2**2/yf1_3**4 + yf1_2*yf1_3**2/yf1_4**2 + 5*yf1_2 + 5*yf1_2/yf1_4**2 + yf1_2*yf1_4**2/yf1_3**2 + 5*yf1_2/yf1_3**2 + yf1_2/(yf1_3**2*yf1_4**2) + 2*yf1_3**2 + 2*yf1_3**2/yf1_4**2 + 2*yf1_4**2 + 12 + 2/yf1_4**2 + 2*yf1_4**2/yf1_3**2 + 2/yf1_3**2 + yf1_3**2*yf1_4**2/yf1_2 + 5*yf1_3**2/yf1_2 + yf1_3**2/(yf1_2*yf1_4**2) + 5*yf1_4**2/yf1_2 + 5/yf1_2 + yf1_4**2/(yf1_2*yf1_3**2) + yf1_3**4/yf1_2**2 + 2*yf1_3**2*yf1_4**2/yf1_2**2 + 2*yf1_3**2/yf1_2**2 + yf1_4**4/yf1_2**2 + 2*yf1_4**2/yf1_2**2 + yf1_2**(-2) + yf1_3**2*yf1_4**2/yf1_2**3 + yf1_2**3/(yf1_1*yf1_3*yf1_4) + yf1_2**3/(yf1_1*yf1_3*yf1_4**3) + yf1_2**3/(yf1_1*yf1_3**3*yf1_4) + yf1_2**2*yf1_3/(yf1_1*yf1_4) + yf1_2**2*yf1_3/(yf1_1*yf1_4**3) + yf1_2**2*yf1_4/(yf1_1*yf1_3) + 5*yf1_2**2/(yf1_1*yf1_3*yf1_4) + yf1_2**2/(yf1_1*yf1_3*yf1_4**3) + yf1_2**2*yf1_4/(yf1_1*yf1_3**3) + yf1_2**2/(yf1_1*yf1_3**3*yf1_4) + yf1_2*yf1_3*yf1_4/yf1_1 + 5*yf1_2*yf1_3/(yf1_1*yf1_4) + yf1_2*yf1_3/(yf1_1*yf1_4**3) + 5*yf1_2*yf1_4/(yf1_1*yf1_3) + 5*yf1_2/(yf1_1*yf1_3*yf1_4) + yf1_2*yf1_4/(yf1_1*yf1_3**3) + yf1_3**3/(yf1_1*yf1_4) + 5*yf1_3*yf1_4/yf1_1 + 5*yf1_3/(yf1_1*yf1_4) + yf1_4**3/(yf1_1*yf1_3) + 5*yf1_4/(yf1_1*yf1_3) + 1/(yf1_1*yf1_3*yf1_4) + yf1_3**3*yf1_4/(yf1_1*yf1_2) + yf1_3**3/(yf1_1*yf1_2*yf1_4) + yf1_3*yf1_4**3/(yf1_1*yf1_2) + 5*yf1_3*yf1_4/(yf1_1*yf1_2) + yf1_3/(yf1_1*yf1_2*yf1_4) + yf1_4**3/(yf1_1*yf1_2*yf1_3) + yf1_4/(yf1_1*yf1_2*yf1_3) + yf1_3**3*yf1_4/(yf1_1*yf1_2**2) + yf1_3*yf1_4**3/(yf1_1*yf1_2**2) + yf1_3*yf1_4/(yf1_1*yf1_2**2) + yf1_2**4/(yf1_1**2*yf1_3**2*yf1_4**2) + yf1_2**3/(yf1_1**2*yf1_4**2) + yf1_2**3/(yf1_1**2*yf1_3**2) + yf1_2**3/(yf1_1**2*yf1_3**2*yf1_4**2) + yf1_2**2*yf1_3**2/(yf1_1**2*yf1_4**2) + 2*yf1_2**2/yf1_1**2 + 2*yf1_2**2/(yf1_1**2*yf1_4**2) + yf1_2**2*yf1_4**2/(yf1_1**2*yf1_3**2) + 2*yf1_2**2/(yf1_1**2*yf1_3**2) + yf1_2**2/(yf1_1**2*yf1_3**2*yf1_4**2) + yf1_2*yf1_3**2/yf1_1**2 + yf1_2*yf1_3**2/(yf1_1**2*yf1_4**2) + yf1_2*yf1_4**2/yf1_1**2 + 5*yf1_2/yf1_1**2 + yf1_2/(yf1_1**2*yf1_4**2) + yf1_2*yf1_4**2/(yf1_1**2*yf1_3**2) + yf1_2/(yf1_1**2*yf1_3**2) + yf1_3**2*yf1_4**2/yf1_1**2 + 2*yf1_3**2/yf1_1**2 + yf1_3**2/(yf1_1**2*yf1_4**2) + 2*yf1_4**2/yf1_1**2 + 2/yf1_1**2 + yf1_4**2/(yf1_1**2*yf1_3**2) + yf1_3**2*yf1_4**2/(yf1_1**2*yf1_2) + yf1_3**2/(yf1_1**2*yf1_2) + yf1_4**2/(yf1_1**2*yf1_2) + yf1_3**2*yf1_4**2/(yf1_1**2*yf1_2**2) + yf1_2**3/(yf1_1**3*yf1_3*yf1_4) + yf1_2**2*yf1_3/(yf1_1**3*yf1_4) + yf1_2**2*yf1_4/(yf1_1**3*yf1_3) + yf1_2**2/(yf1_1**3*yf1_3*yf1_4) + yf1_2*yf1_3*yf1_4/yf1_1**3 + yf1_2*yf1_3/(yf1_1**3*yf1_4) + yf1_2*yf1_4/(yf1_1**3*yf1_3) + yf1_3*yf1_4/yf1_1**3 + yf1_2**2/yf1_1**4) + t*(yf1_1**2/yf1_2 + yf1_1*yf1_2/(yf1_3*yf1_4) + yf1_1*yf1_3/yf1_4 + yf1_1*yf1_4/yf1_3 + yf1_1/(yf1_3*yf1_4) + yf1_1*yf1_3*yf1_4/yf1_2 + yf1_1*yf1_3/(yf1_2*yf1_4) + yf1_1*yf1_4/(yf1_2*yf1_3) + yf1_1*yf1_3*yf1_4/yf1_2**2 + yf1_2 + yf1_2/yf1_4**2 + yf1_2/yf1_3**2 + 4 + yf1_3**2/yf1_2 + yf1_4**2/yf1_2 + 1/yf1_2 + yf1_2**2/(yf1_1*yf1_3*yf1_4) + yf1_2*yf1_3/(yf1_1*yf1_4) + yf1_2*yf1_4/(yf1_1*yf1_3) + yf1_2/(yf1_1*yf1_3*yf1_4) + yf1_3*yf1_4/yf1_1 + yf1_3/(yf1_1*yf1_4) + yf1_4/(yf1_1*yf1_3) + yf1_3*yf1_4/(yf1_1*yf1_2) + yf1_2/yf1_1**2) + 1
```


---

# `mqtools.hilbert_series.branches.higgs.utils`

**Required Modules:** `mqtools.hilbert_series.branches.higgs.utils`, `sympy`

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

### get_dynkin

Constructs the Dynkin labels for a specific representation of a simple Lie algebra.

For an algebra $G$ of rank $r$, the representation $R$ is identified by a highest weight $\lambda$, written in the basis of fundamental weights $\omega_i$:

$$ \lambda = \sum_{i=1}^{r} a_i \omega_i $$

where $a_i \ge 0$ are the Dynkin labels. This function constructs the array $a = [a_1, \dots, a_r]$ for the fundamental, antifundamental, or adjoint representations of the classical series $A_r, B_r, C_r, D_r$.

**Arguments:**
- `algebra_fam` (`str`): The Lie algebra family (`'A'`, `'B'`, `'C'`, `'D'`).
- `rank` (`int`): The rank $r$ of the algebra.
- `rep_type` (`str`, default: `"fundamental"`): The representation type (`"fundamental"`, `"antifundamental"`, or `"adjoint"`).

**Example Usage:**
```python
from mqtools.hilbert_series.branches.higgs.utils import get_dynkin

print("SU(3) fundamental (A2):", get_dynkin("A", 2, "fundamental"))
print("SO(5) adjoint (B2):", get_dynkin("B", 2, "adjoint"))
print("Sp(2) antifundamental (C2):", get_dynkin("C", 2, "antifundamental"))
```
```text
SU(3) fundamental (A2): [1, 0]
SO(5) adjoint (B2): [0, 1]
Sp(2) antifundamental (C2): [1, 0]
```

### ResPoly

A dictionary-backed representation of multivariate polynomials over character fugacities. It stores polynomial expansions as mappings from exponent tuples to numerical coefficients, used to track terms prior to constant-term extraction in Higgs branch contour integrals.

For a multivariate polynomial $P(\mathbf{z})$ in complex character parameters $\mathbf{z} = (z_1, \dots, z_n)$ over the maximal torus $T \subset G$, it maps exponent vectors $\mathbf{k} = (k_1, \dots, k_n) \in \mathbb{Z}^n$ to coefficients $c_{\mathbf{k}} \in \mathbb{C}$:

$$ P(\mathbf{z}) = \sum_{\mathbf{k}} c_{\mathbf{k}} \prod_{i=1}^n z_i^{k_i} $$

**Arguments:**
- `data_dict` (`dict`): The mapping from exponent tuples $\mathbf{k}$ to numerical coefficients $c_{\mathbf{k}}$.
- `actual_vars` (`list`): The list of algebraic variables $\mathbf{z}$ corresponding to each exponent entry.

**Example Usage:**
```python
import sympy as sp
from mqtools.hilbert_series.branches.higgs.utils import ResPoly

x, y = sp.symbols("x y")
data = {(0, 0): 5.0 + 0j, (1, 0): 2.0 + 1e-11j, (0, 2): 3.0, (1, 1): 1.5}
poly = ResPoly(data_dict=data, actual_vars=[x, y])
print("ResPoly initialized with data:", poly.data_dict)
```
```text
ResPoly initialized with data: {(0, 0): (5+0j), (1, 0): (2+1e-11j), (0, 2): 3.0, (1, 1): 1.5}
```

### get_constant_term

Extracts the constant term (zero-weight coefficient) of the polynomial, corresponding to the gauge-invariant residue evaluated over the maximal torus.

Evaluates the term at $\mathbf{k} = \mathbf{0}$, which mathematically evaluates the contour integral:

$$ c_{\mathbf{0}} = \oint_{|z_i|=1} \prod_{i=1}^n \frac{dz_i}{2 \pi i z_i} P(\mathbf{z}) $$

**Arguments:**
- `self`: The `ResPoly` instance.

**Example Usage:**
```python
print("Constant term:", poly.get_constant_term())
```
```text
Constant term: (5+0j)
```

### to_sympy

Converts the dictionary-based polynomial into a `sympy` algebraic expression, applying exact integer casting for numerical coefficients evaluated within machine precision bounds.

Constructs the algebraic expression:

$$ P_{\text{sym}} = \sum_{\mathbf{k}} c_{\mathbf{k}} \prod_{i=1}^n z_i^{k_i} $$

where $c_{\mathbf{k}}$ are exactly cast to $\mathbb{Z}$ or $\mathbb{R}$ when imaginary components satisfy $\text{Im}(c_{\mathbf{k}}) < 10^{-10}$ or when the absolute numerical deviation from integers drops below the threshold.

**Arguments:**
- `self`: The `ResPoly` instance.

**Example Usage:**
```python
print("Sympy expression:", poly.to_sympy())
```
```text
Sympy expression: 1.5*x*y + 2*x + 3.0*y**2 + 5
```


---

# `mqtools.liealgebras.characters`

**Required Modules:** `mqtools.liealgebras.characters`, `sympy`

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

### `StarProduct`

Given a matrix `A_matrix` where each row corresponds to a root or weight vector $\alpha$, this function computes the monomial $\prod_i T_i^{\alpha_i}$ for each row.

**Formula:**
$$ \prod_j (T_{\text{vars}})_j^{(A_{\text{matrix}})_{ij}} $$

**Arguments:**
- `A_matrix` (`list` or `numpy.ndarray`): The matrix of exponent vectors.
- `T_vars` (`list` of `sympy.Symbol`): The list of variables $T_i$.

**Example Usage:**
```python
import sympy as sp
from mqtools.liealgebras.characters import StarProduct

A = [[1, 0], [0, 1], [-1, 1]]
T = [sp.Symbol("t1"), sp.Symbol("t2")]
print(StarProduct(A, T))
```
**Output:**
```text
[t1, t2, t2/t1]
```

### `FugRoots`

Evaluates the sum over all non-zero roots $\alpha \in \Phi$ of the corresponding fugacity monomials $\prod_i x_i^{\alpha_i}$. Cartan elements (which evaluate to $1$) are explicitly excluded from the summation.

**Formula:**
$$ \sum_{\alpha \in \Phi \setminus \{0\}} \prod_i x_i^{\alpha_i} $$

**Arguments:**
- `G` (`str` or `RootSpace`): The Lie algebra identifier or instance.
- `x_vars` (`list` of `sympy.Symbol`): The list of variables $x_i$.

**Example Usage:**
```python
import sympy as sp
from mqtools.liealgebras.characters import FugRoots

x = [sp.Symbol("x1"), sp.Symbol("x2")]
print(sp.expand(FugRoots("A2", x)))
```
**Output:**
```text
x1**2/x2 + x1*x2 + x1/x2**2 + x2**2/x1 + 1/(x1*x2) + x2/x1**2
```

### `FugRep`

Generates the list of weight monomials $\prod_i x_i^{w_i}$ for a representation of the Lie algebra $G$ characterized by the highest weight `highest_weight`. The weights are expanded according to their multiplicities.

**Formula:**
$$ \left\{ \prod_i x_i^{w_i} \right\}_{w \in R} $$
where each weight appears according to its multiplicity $m_w$.

**Arguments:**
- `G` (`str` or `RootSpace`): The Lie algebra identifier or instance.
- `highest_weight` (`list` of `int`): The Dynkin labels for the highest weight.
- `x_vars` (`list` of `sympy.Symbol`): The list of variables $x_i$.

**Example Usage:**
```python
import sympy as sp
from mqtools.liealgebras.characters import FugRep

x = [sp.Symbol("x1"), sp.Symbol("x2")]
print([sp.expand(item) for item in FugRep("A2", [1, 0], x)])
```
**Output:**
```text
[x1, x2/x1, 1/x2]
```

### `TFRep`

Computes the character $\chi_R$ of the representation $R$ of the Lie algebra $G$ characterized by the highest weight `highest_weight`. If no variables are provided, generic variables $z_i$ are generated.

**Formula:**
$$ \chi_R(z) = \sum_{w \in R} m_w \prod_i z_i^{w_i} $$

**Arguments:**
- `G` (`str` or `RootSpace`): The Lie algebra identifier or instance.
- `highest_weight` (`list` of `int`): The Dynkin labels for the highest weight.
- `vars` (`list` of `sympy.Symbol`, optional): The list of variables $z_i$.

**Example Usage:**
```python
import sympy as sp
from mqtools.liealgebras.characters import TFRep

x = [sp.Symbol("x1"), sp.Symbol("x2")]
print(sp.expand(TFRep("A2", [1, 0], x)))
```
**Output:**
```text
x1 + 1/x2 + x2/x1
```

### `GetAdjointChar`

Computes the character of the adjoint representation for the specified Lie algebra `alg_str`. It evaluates the sum over all roots and includes the Cartan elements by adding the rank of the algebra.

**Formula:**
$$ \chi_{\text{adj}}(x) = \text{rank}(G) + \sum_{\alpha \in \Phi \setminus \{0\}} \prod_i x_i^{\alpha_i} $$

**Arguments:**
- `alg_str` (`str`): The Lie algebra string identifier.
- `x_vars` (`list` of `sympy.Symbol`): The list of variables $x_i$.

**Example Usage:**
```python
import sympy as sp
from mqtools.liealgebras.characters import GetAdjointChar

x = [sp.Symbol("x1"), sp.Symbol("x2")]
print(sp.expand(GetAdjointChar("A2", x)))
```
**Output:**
```text
x1**2/x2 + x1*x2 + x1/x2**2 + 2 + x2**2/x1 + 1/(x1*x2) + x2/x1**2
```

### `MakeItCharacter`

Evaluates the composite adjoint character for a list of algebra configurations (e.g., `["A2 + B2"]`). It partitions the flattened list `vars_list` according to the rank of each component algebra and sums the individual adjoint characters.

**Formula:**
$$ \sum_{a} \chi_{\text{adj}, a}(v^{(a)}) $$
where $v^{(a)}$ represents the subset of variables allocated to the $a$-th algebra component.

**Arguments:**
- `configs` (`list` of `str`): The algebra configuration strings.
- `vars_list` (`list` of `sympy.Symbol`): The flattened list of variables.

**Example Usage:**
```python
import sympy as sp
from mqtools.liealgebras.characters import MakeItCharacter

vars_list = [sp.Symbol("v1"), sp.Symbol("v2"), sp.Symbol("v3")]
print([sp.expand(item) for item in MakeItCharacter(["A2 + U1"], vars_list)])
```
**Output:**
```text
[v1**2/v2 + v1*v2 + v1/v2**2 + 3 + v2**2/v1 + 1/(v1*v2) + v2/v1**2]
```

### `IdentifyAndMap`

Identifies the Lie algebra corresponding to the character polynomial `poly` and computes the Weyl mapping from `vars_source` to `vars_target`. It determines the dimension by evaluating the character at $1$, determines candidate algebras, and attempts to find a matching simple root basis.

**Formula:**
$$ \chi(x)\Big|_{x=1} = \dim(R) $$
followed by the identification of the permutation matrix matching $\text{vars}_{\text{source}}$ to $\text{vars}_{\text{target}}$.

**Arguments:**
- `poly` (`sympy.Expr`): The character polynomial.
- `vars_source` (`list` of `sympy.Symbol`): The source variables.
- `vars_target` (`list` of `sympy.Symbol`): The target variables.

**Example Usage:**
```python
import sympy as sp
from mqtools.liealgebras.characters import IdentifyAndMap, GetAdjointChar

x = [sp.Symbol("x1"), sp.Symbol("x2")]
y_vars = [sp.Symbol("y1"), sp.Symbol("y2")]
poly_src = GetAdjointChar("A2", x)
print(IdentifyAndMap(poly_src, x, y_vars))
```
**Output:**
```text
Input Source Rank (found): 2 | Init Target Rank: 2 | Dimension: 8
Testing configurations for rank 3...
Testing configurations for rank 2...
  -> Testing config: A2
Match Found with A2!
{'config': 'A2', 'mapping': {x1: y1, x2: y2}}
```

### `monomial_coefficient`

Extracts the coefficient of the specified monomial from the polynomial expression `expr`.

**Formula:**
Extracts the coefficient of $\prod_i \text{vars}_i^{\text{exponents}_i}$.

**Arguments:**
- `expr` (`sympy.Expr`): The polynomial expression.
- `vars` (`list` of `sympy.Symbol`): The list of variables.
- `exponents` (`list` of `int`): The target exponents for each variable.

**Example Usage:**
```python
import sympy as sp
from mqtools.liealgebras.characters import monomial_coefficient

x = [sp.Symbol("x1"), sp.Symbol("x2")]
expr = 3 * x[0] ** 2 * x[1] + 5 * x[0] * x[1] ** 2
print(monomial_coefficient(expr, x, [2, 1]))
```
**Output:**
```text
3
```

### `highest_weights_from`

Identifies the highest weights of the character polynomial `expr` for the specified `algebra`. It extracts all weight vectors and determines the maximal elements under the partial ordering induced by the simple roots.

**Formula:**
Extracts $w$ such that $w \ge w'$ for all weights $w'$ in the support of the character polynomial.

**Arguments:**
- `expr` (`sympy.Expr`): The character polynomial.
- `vars` (`list` of `sympy.Symbol`): The list of variables.
- `algebra` (`str` or `RootSpace`): The Lie algebra identifier. Default is `"A"`.

**Example Usage:**
```python
import sympy as sp
from mqtools.liealgebras.characters import highest_weights_from, GetAdjointChar

x = [sp.Symbol("x1"), sp.Symbol("x2")]
char_adj = GetAdjointChar("A2", x)
print(highest_weights_from(char_adj, x, "A2"))
```
**Output:**
```text
[(1, 1)]
```

### `character_decomposition`

Decomposes a polynomial `expr` into a sum of irreducible characters of the specified `algebra`. It iteratively identifies highest weights, extracts their coefficients, and subtracts the corresponding irreducible characters.

**Formula:**
$$ \chi(x) = \sum_{R} m_R \chi_R(x) $$
Returns a dictionary mapping the highest weight of $R$ to its multiplicity $m_R$.

**Arguments:**
- `expr` (`sympy.Expr`): The character polynomial.
- `vars` (`list` of `sympy.Symbol`): The list of variables.
- `algebra` (`str` or `RootSpace`): The Lie algebra identifier. Default is `"A"`.
- `max_iter` (`int`): Maximum decomposition iterations. Default is `30`.

**Example Usage:**
```python
import sympy as sp
from mqtools.liealgebras.characters import character_decomposition, TFRep

x = [sp.Symbol("x1"), sp.Symbol("x2")]
expr2 = TFRep("A2", [1, 0], x) * TFRep("A2", [0, 1], x)
print(character_decomposition(expr2, x, "A2"))
```
**Output:**
```text
{(1, 1): 1, (0, 0): 1}
```

### `higgs_bifundamental_character`

Evaluates the character lists for the representations of $U$ and $V$. For a bifundamental hypermultiplet, the full character would sum to $\chi_U \chi_{\bar{V}} + \chi_{\bar{U}} \chi_V$, but this function exposes the individual character lists for further manipulation.

**Formula:**
Evaluates and returns $\chi_U$ and $\chi_V$.

**Arguments:**
- `u_algebra` (`str`): The Lie algebra string for $U$.
- `u_highest_weight` (`list` of `int`): The Dynkin labels for $U$.
- `v_algebra` (`str`): The Lie algebra string for $V$.
- `v_highest_weight` (`list` of `int`): The Dynkin labels for $V$.
- `x_vars_u` (`list` of `sympy.Symbol`): The variables for $U$.
- `x_vars_v` (`list` of `sympy.Symbol`): The variables for $V$.

**Example Usage:**
```python
import sympy as sp
from mqtools import higgs_bifundamental_character

x = [sp.Symbol("x1"), sp.Symbol("x2")]
y = [sp.Symbol("y1")]
char_u, char_v = higgs_bifundamental_character("A2", [1, 0], "A1", [1], x, y)
print("char_u:", [sp.expand(item) for item in char_u])
print("char_v:", [sp.expand(item) for item in char_v])
```
**Output:**
```text
char_u: [x1, x2/x1, 1/x2]
char_v: [y1, 1/y1]
```

### `FindWeylMapping`

Determines the variable transformation from `vars_src` to `vars_tgt` that maps the character polynomial `poly_src` to `poly_tgt`. It extracts the exponent matrices for both polynomials and reconstructs the corresponding simple root bases to identify the permutation matrix.

**Formula:**
Finds a mapping $M$ such that $\chi(x_1, \dots, x_n) = \chi(y_{M(1)}, \dots, y_{M(n)})$.

**Arguments:**
- `poly_src` (`sympy.Expr`): The source character polynomial.
- `vars_src` (`list` of `sympy.Symbol`): The source variables.
- `poly_tgt` (`sympy.Expr`): The target character polynomial.
- `vars_tgt` (`list` of `sympy.Symbol`): The target variables.

**Example Usage:**
```python
import sympy as sp
from mqtools.liealgebras.characters import FindWeylMapping, GetAdjointChar

x = [sp.Symbol("x1"), sp.Symbol("x2")]
y_vars = [sp.Symbol("y1"), sp.Symbol("y2")]
poly_src = GetAdjointChar("A2", x)
poly_tgt = GetAdjointChar("A2", y_vars)
print(FindWeylMapping(poly_src, x, poly_tgt, y_vars))
```
**Output:**
```text
{x1: y1, x2: y2}
```

### `haar_measure`

Returns the Haar measure and the variables for the specified group. Implementation matches LieART positive roots mapping.

**Formula:**
$$ \prod_{\alpha \in \Phi^+} \left(1 - \prod_i z_i^{\alpha_i}\right) $$
Constructs the SymPy product over positive roots.

**Arguments:**
- `group_type` (`str`): The Lie group identifier (e.g., `"U"`, `"SU"`, `"USp"`, `"SO"`).
- `rank` (`int`): The rank of the group.
- `epsilon` (`int`, optional): Topology paramenter used primarily for distinguishing $B_r$ and $D_r$ families for SO groups (e.g., epsilon=1 corresponds to $B$, epsilon=-1 corresponds to $D$). Default is 0.
- `vars_prefix` (`str`, optional): The prefix for the generated variables (default is `"z"`).

**Example Usage:**
```python
import sympy as sp
from mqtools.liealgebras.characters import haar_measure

measure, vars = haar_measure("USp", 2, vars_prefix="z")
```
**Output:**
```text
Variables: [z_1, z_2, z_3]
Measure: z_1**3 - z_1**2*z_2**2 - z_1**2/z_2 + z_2**3 + 1 - z_2**2/z_1
```


---

# `mqtools.liealgebras.lieart`

**Required Modules:** `mqtools.liealgebras.lieart`

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

### RootSpace
The `RootSpace` class provides the algebraic structure of semi-simple Lie algebras, encapsulating their Cartan matrix, simple roots, positive roots, and Weyl reflections. 
We consider a Lie algebra $\mathfrak{g}$ of rank $r$. Its root system is specified by the Cartan matrix $A_{ij} = \frac{2 \langle \alpha_i, \alpha_j \rangle}{\langle \alpha_j, \alpha_j \rangle}$, where $\alpha_i$ are the simple roots. This class implements these objects natively, computing the positive roots both in the basis of simple roots and Dynkin labels. The positive roots $\Phi^+$ are constructed by adding simple roots to each other and verifying that the resulting element $r$ satisfies $\langle r, r \rangle \leq 2$, avoiding the explicit construction of the full root system. We construct an orthogonal basis for the roots, embedding them into $\mathbb{R}^n$, which allows for explicit representation of the simple roots, positive roots, and the associated fundamental weights (via the matrix $\Omega$).

**Arguments:**
- `alg_str` (`str`): A string identifying the Lie algebra, e.g., `"A2"`, `"B3"`, `"G2"`.

**Note on LieART Representation indexing (especially D-family):** 
The construction of the Cartan matrix in `RootSpace` follows a specific labeling convention that can impact the location of the vector representation for $D_r$ families:
- For $D_r$ with $r \ge 4$, the nodes are labeled such that node `0` is an end node, corresponding to the vector representation (`[1, 0, ..., 0]`).
- For $D_3$ ($SO(6) \simeq SU(4)$), the nodes are labeled such that node `0` is the **central** node connecting the other two. As a result, the vector representation is actually on node `1`, corresponding to the Dynkin label `[0, 1, 0]`.
- For $D_2$ ($SO(4) \simeq SU(2) \times SU(2)$), the vector representation splits into two representations and maps to Dynkin labels `[1, 1]`.

**Example Usage:**
```python
from mqtools.liealgebras.lieart import RootSpace

rs = RootSpace("A2")
print("Simple roots:", rs.get_positive_roots_simple())
```
Output:
```
Simple roots: [(1, 0), (1, np.int64(1)), (0, 1)]
```

### get_positive_roots_simple
Constructs the positive roots $\Phi^+$ expressed in the basis of simple roots $\alpha_i$. For each root $r = \sum_{i=1}^r c_i \alpha_i$, it performs iterative additions of the simple roots, verifying that the new root remains within the root system.

$$
r_{new, i} = r_i - \sum_{j} r_j A_{ji}
$$

**Arguments:** None

**Example Usage:**
```python
from mqtools.liealgebras.lieart import RootSpace

rs = RootSpace("A2")
print(rs.get_positive_roots_simple())
```
Output:
```
[(1, 0), (1, np.int64(1)), (0, 1)]
```

### get_positive_roots_dynkin
Constructs the positive roots $\Phi^+$ expressed in Dynkin labels. A root $r = \sum c_i \alpha_i$ in the simple basis is converted to Dynkin labels by taking the inner product with the simple coroots $\alpha_i^\vee$:

$$
\lambda_i = \langle r, \alpha_i^\vee \rangle = \sum_{j} c_j A_{ji}
$$

**Arguments:** None

**Example Usage:**
```python
from mqtools.liealgebras.lieart import RootSpace

rs = RootSpace("A2")
print(rs.get_positive_roots_dynkin())
```
Output:
```
[(np.int64(2), np.int64(-1)), (np.int64(1), np.int64(1)), (np.int64(-1), np.int64(2))]
```

### weyl_reflect
Applies the Weyl reflection $s_{\alpha_i}$ corresponding to the simple root $\alpha_i$ on a given weight $w$ represented in Dynkin labels. The reflection acts via:

$$
s_{\alpha_i}(w) = w - w_i \alpha_i
$$
where $\alpha_i$ is expressed in Dynkin labels (which is simply the $i$-th row of the Cartan matrix).

**Arguments:**
- `weight` (`tuple` or `list`): The weight vector in Dynkin labels.
- `i` (`int`): The index of the simple root used for the reflection.

**Example Usage:**
```python
from mqtools.liealgebras.lieart import RootSpace

rs = RootSpace("A2")
print(rs.weyl_reflect([1, 0], 0))
```
Output:
```
(-1, 1)
```

### dominant_weight_system
Constructs the system of dominant weights $\Lambda^+$ bounded by a highest weight $\lambda$. A dominant weight $\mu$ is iteratively generated by subtracting positive roots $\alpha \in \Phi^+$ from the current dominant weight $w$, ensuring that all Dynkin labels of the new weight remain non-negative:

$$
\mu = w - \alpha \quad \text{such that} \quad \mu_i \geq 0 \ \forall i
$$

**Arguments:**
- `highest_weight` (`tuple` or `list`): The highest weight $\lambda$ in Dynkin labels.

**Example Usage:**
```python
from mqtools.liealgebras.lieart import RootSpace

rs = RootSpace("A2")
print(rs.dominant_weight_system([1, 0]))
```
Output:
```
[(1, 0)]
```

### get_orthogonal_simple_roots
Constructs an explicit matrix of simple roots embedded in an orthogonal basis in $\mathbb{R}^n$.

**Arguments:** None

**Example Usage:**
```python
from mqtools.liealgebras.lieart import RootSpace

rs = RootSpace("A2")
print(rs.get_orthogonal_simple_roots())
```
Output:
```
Matrix([[1, -1, 0], [0, 1, -1]])
```

### get_omega_matrix
Computes the $\Omega$ matrix, which maps weights from the Dynkin basis to the orthogonal basis. It is defined as the transposed pseudo-inverse of the transposed simple coroots matrix in the orthogonal basis.

**Arguments:** None

**Example Usage:**
```python
from mqtools.liealgebras.lieart import RootSpace

rs = RootSpace("A2")
print(rs.get_omega_matrix())
```
Output:
```
Matrix([[2/3, -1/3, -1/3], [1/3, 1/3, -2/3]])
```

### get_orthogonal_positive_roots
Returns the set of positive roots evaluated in the orthogonal basis.

**Arguments:** None

**Example Usage:**
```python
from mqtools.liealgebras.lieart import RootSpace

rs = RootSpace("A2")
print(rs.get_orthogonal_positive_roots())
```
Output:
```
[(1, -1, 0), (1, 0, -1), (0, 1, -1)]
```

### Representation
The `Representation` class implements the computation of weights and their multiplicities for a finite-dimensional representation of a Lie algebra, determined by its highest weight $\lambda$. 
We associate to the representation an inner product matrix $G = A^{-1} D$, where $A$ is the Cartan matrix and $D$ is the symmetrizing diagonal matrix. The multiplicities of the weights are computed using Freudenthal's multiplicity formula. 

**Arguments:**
- `root_space` (`RootSpace`): An instantiated `RootSpace` object.
- `highest_weight` (`list`): The highest weight $\lambda$ defining the representation in Dynkin labels.

**Example Usage:**
```python
from mqtools.liealgebras.lieart import RootSpace, Representation

rep = Representation(RootSpace("A2"), [1, 0])
print("Multiplicity:", rep.weight_multiplicity_dominant((0, 0)))
```
Output:
```
Multiplicity: 0
```

### inner_product
Computes the inner product $\langle w_1, w_2 \rangle$ between two weights $w_1$ and $w_2$ in the Dynkin basis using the metric $G$.

$$
\langle w_1, w_2 \rangle = w_1^T G w_2
$$

**Arguments:**
- `w1` (`tuple` or `list`): The first weight.
- `w2` (`tuple` or `list`): The second weight.

**Example Usage:**
```python
from mqtools.liealgebras.lieart import RootSpace, Representation

rep = Representation(RootSpace("A2"), [1, 0])
print(rep.inner_product([1, 0], [1, 0]))
```
Output:
```
2/3
```

### reflect_to_dominant
Given a weight $w$, it sequentially applies Weyl reflections on coordinates with negative Dynkin labels until the resulting weight lies in the dominant Weyl chamber (i.e., all labels are non-negative).

$$
w \to s_{\alpha_i}(w) \quad \text{for each} \quad w_i < 0
$$

**Arguments:**
- `w` (`tuple` or `list`): The weight vector.

**Example Usage:**
```python
from mqtools.liealgebras.lieart import RootSpace, Representation

rep = Representation(RootSpace("A2"), [1, 0])
print(rep.reflect_to_dominant([-1, 1]))
```
Output:
```
(1, 0)
```

### weight_multiplicity_dominant
Computes the multiplicity $m(\mu)$ of a dominant weight $\mu$ within a representation of highest weight $\lambda$ using Freudenthal's formula:

$$
\left( \langle \lambda + \rho, \lambda + \rho \rangle - \langle \mu + \rho, \mu + \rho \rangle \right) m(\mu) = 2 \sum_{\alpha \in \Phi^+} \sum_{k=1}^\infty m(\mu + k \alpha) \langle \mu + k \alpha, \alpha \rangle
$$
where $\rho$ is the Weyl vector. This is evaluated recursively, reflecting $\mu + k \alpha$ back to the dominant chamber to evaluate $m$.

**Arguments:**
- `dom_w` (`tuple` or `list`): The dominant weight $\mu$.

**Example Usage:**
```python
from mqtools.liealgebras.lieart import RootSpace, Representation

rep = Representation(RootSpace("A2"), [1, 0])
print(rep.weight_multiplicity_dominant((0, 0)))
```
Output:
```
0
```

### generate_full_weight_system
Generates the complete set of weights and their associated multiplicities for the representation. It computes the dominant weights and subsequently generates their full Weyl orbits.

**Arguments:** None

**Example Usage:**
```python
from mqtools.liealgebras.lieart import RootSpace, Representation

rep = Representation(RootSpace("A2"), [1, 0])
print(rep.generate_full_weight_system())
```
Output:
```
[((1, 0), 1), ((-1, 1), 1), ((0, -1), 1)]
```

### generate_orthogonal_weight_system
Maps the full weight system (weights and multiplicities) from the Dynkin basis to the orthogonal basis using the $\Omega$ matrix.

$$
w_{\text{ort}} = w^T \Omega
$$

**Arguments:** None

**Example Usage:**
```python
from mqtools.liealgebras.lieart import RootSpace, Representation

rep = Representation(RootSpace("A2"), [1, 0])
print(rep.generate_orthogonal_weight_system())
```
Output:
```
[((2/3, -1/3, -1/3), 1), ((-1/3, 2/3, -1/3), 1), ((-1/3, -1/3, 2/3), 1)]
```

### parse_algebra
Instantiates a `RootSpace` object given the standard string name of the algebra. Provides a simple handler for `U1`.

**Arguments:**
- `alg_str` (`str`): The algebra identifier, e.g., `"A2"`, `"U1"`.

**Example Usage:**
```python
from mqtools.liealgebras.lieart import parse_algebra

print(type(parse_algebra("A2")).__name__)
```
Output:
```
RootSpace
```

### dim_of
Returns the dimension of the specified Lie algebra.

**Arguments:**
- `algebra_name` (`str`): The algebra identifier.

**Example Usage:**
```python
from mqtools.liealgebras.lieart import dim_of

print(dim_of("A2"))
```
Output:
```
8
```

### rank_of
Returns the rank of the specified Lie algebra or a direct sum of Lie algebras.

**Arguments:**
- `algebra_name` (`str`): The algebra identifier (e.g., `"A2"` or `"A1 + A1"`).

**Example Usage:**
```python
from mqtools.liealgebras.lieart import rank_of

print(rank_of("A2"))
```
Output:
```
2
```

### find_lie_algebras_by_dimension
Given an integer dimension $d$, this function identifies combinations of semi-simple Lie algebras (and optionally $\mathfrak{u}(1)$ factors) such that their total dimension equals $d$. An optional parameter restricts the total rank to $r$.

**Arguments:**
- `d` (`int`): The target dimension.
- `r` (`int`, default: `None`): The optional target rank.
- `include_u1` (`bool`, default: `False`): Flag to include $\mathfrak{u}(1)$ in the search.

**Example Usage:**
```python
from mqtools.liealgebras.lieart import find_lie_algebras_by_dimension

print(find_lie_algebras_by_dimension(8))
```
Output:
```
['A2']
```


---

# `mqtools.nilpotent_orbits.catalog`

**Required Modules:** `mqtools.nilpotent_orbits.catalog`

The `mqtools.nilpotent_orbits.catalog` module catalogs nilpotent orbits for classical and exceptional algebras, computes their complex dimensions, and identifies specific orbits based on their dimensions.

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*


### `NilpotentOrbitCatalog.dim_su`

The `dim_su` method computes the complex dimension of a nilpotent orbit in the algebra $\mathfrak{su}(N)$ associated with a partition $\lambda$ of $N$. The function requires $\sum_{i} \lambda_i = N$, returning $-1$ otherwise.

The dimension of the nilpotent orbit $\mathcal{O}_\lambda \subset \mathfrak{su}(N)$ is
\begin{equation}
    \dim_{\mathbb{C}}(\mathcal{O}_\lambda) = N^2 - \sum_{i} (\lambda^D_i)^2 \,,
\end{equation}
where $\lambda^D$ is the dual partition of $\lambda$.

**Arguments:**
- `n` (`int`): The algebra rank parameter $N$ for $\mathfrak{su}(N)$.
- `partition` (`List[int]`): The partition of $N$.

**Example Usage:**
```python
from mqtools.nilpotent_orbits.catalog import NilpotentOrbitCatalog

n = 6
p_su = [3, 2, 1]
print(NilpotentOrbitCatalog.dim_su(n, p_su))
```
```text
22
```

### `NilpotentOrbitCatalog.dim_so`

The `dim_so` method computes the complex dimension of a nilpotent orbit in the algebra $\mathfrak{so}(N)$ associated with a partition $\lambda$ of $N$. The partition must satisfy the parity constraint that even parts appear with even multiplicity.

The dimension of the nilpotent orbit $\mathcal{O}_\lambda \subset \mathfrak{so}(N)$ is
\begin{equation}
    \dim_{\mathbb{C}}(\mathcal{O}_\lambda) = \frac{1}{2} \left( N^2 - N - \sum_{i} (\lambda^D_i)^2 + n_{\text{odd}} \right) \,,
\end{equation}
where $\lambda^D$ is the dual partition of $\lambda$ and $n_{\text{odd}} = \sum_{j \mid \lambda_j \pmod 2 \neq 0} 1$ is the number of odd parts in $\lambda$.

**Arguments:**
- `n` (`int`): The algebra rank parameter $N$ for $\mathfrak{so}(N)$.
- `partition` (`List[int]`): The partition of $N$.

**Example Usage:**
```python
from mqtools.nilpotent_orbits.catalog import NilpotentOrbitCatalog

n_so = 7
p_so = [3, 2, 2]
print(NilpotentOrbitCatalog.dim_so(n_so, p_so))
```
```text
12
```

### `NilpotentOrbitCatalog.dim_usp`

The `dim_usp` method computes the complex dimension of a nilpotent orbit in the algebra $\mathfrak{usp}(2N)$ associated with a partition $\lambda$ of $2N$. The partition must satisfy the parity constraint that odd parts appear with even multiplicity.

The dimension of the nilpotent orbit $\mathcal{O}_\lambda \subset \mathfrak{usp}(2N)$ is
\begin{equation}
    \dim_{\mathbb{C}}(\mathcal{O}_\lambda) = \frac{1}{2} \left( (2N)^2 + 2N - \sum_{i} (\lambda^D_i)^2 - n_{\text{odd}} \right) \,,
\end{equation}
where $\lambda^D$ is the dual partition of $\lambda$ and $n_{\text{odd}} = \sum_{j \mid \lambda_j \pmod 2 \neq 0} 1$ is the number of odd parts in $\lambda$.

**Arguments:**
- `n_2` (`int`): The parameter $2N$ for $\mathfrak{usp}(2N)$.
- `partition` (`List[int]`): The partition of $2N$.

**Example Usage:**
```python
from mqtools.nilpotent_orbits.catalog import NilpotentOrbitCatalog

n_usp = 6
p_usp = [2, 2, 1, 1]
print(NilpotentOrbitCatalog.dim_usp(n_usp, p_usp))
```
```text
10
```

### `NilpotentOrbitCatalog.get_classical_partitions`

The `get_classical_partitions` method generates all integer partitions $\lambda$ of an integer $N$. It constructs partitions such that $\sum_i \lambda_i = N$, ordered descendingly.

The constructed set is
\begin{equation}
    \mathcal{P}(N) = \left\{ \lambda = (\lambda_1, \dots, \lambda_k) \mid \sum_{i=1}^k \lambda_i = N, \lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_k > 0 \right\} \,.
\end{equation}

**Arguments:**
- `n` (`int`): The integer to partition.

**Example Usage:**
```python
from mqtools.nilpotent_orbits.catalog import NilpotentOrbitCatalog

n_part = 4
print(NilpotentOrbitCatalog.get_classical_partitions(n_part))
```
```text
[[4], [3, 1], [2, 2], [2, 1, 1], [1, 1, 1, 1]]
```

### `NilpotentOrbitCatalog.identify_classical`

The `identify_classical` method identifies the partitions $\lambda$ corresponding to classical nilpotent orbits of a given algebra type ($A$, $B$, $C$, or $D$) and a specified target complex dimension $d_{\text{target}}$.

The method isolates the subset
\begin{equation}
    \{ \lambda \in \mathcal{P}(N) \mid \dim_{\mathbb{C}}(\mathcal{O}_\lambda) = d_{\text{target}} \text{ and } \lambda \text{ satisfies constraints} \} \,,
\end{equation}
by generating all partitions via `get_classical_partitions` and filtering them based on the algebraic dimension formulas in `dim_su`, `dim_so`, or `dim_usp`.

**Arguments:**
- `algebra_type` (`str`): The classical algebra family (`'A'`, `'B'`, `'C'`, `'D'`).
- `n` (`int`): The parameter characterizing the rank/size.
- `target_dim` (`int`): The target complex dimension of the orbit.

**Example Usage:**
```python
from mqtools.nilpotent_orbits.catalog import NilpotentOrbitCatalog

print(NilpotentOrbitCatalog.identify_classical("A", 4, 12))
```
```text
[[4]]
```

### `NilpotentOrbitCatalog.get_exceptional_orbits`

The `get_exceptional_orbits` method provides a dictionary mapping exceptional Lie algebras ($G_2$, $F_4$, $E_6$, etc.) to the Bala--Carter labels of their nilpotent orbits and the corresponding complex dimensions.

The dimension map $D_{\mathfrak{g}}$ for an exceptional algebra $\mathfrak{g}$ assigns the complex dimension to a given Bala--Carter label $\mathcal{L}$:
\begin{equation}
    D_{\mathfrak{g}}(\mathcal{L}) = \dim_{\mathbb{C}}(\mathcal{O}_{\mathcal{L}}) \,.
\end{equation}

**Example Usage:**
```python
from mqtools.nilpotent_orbits.catalog import NilpotentOrbitCatalog

orbits = NilpotentOrbitCatalog.get_exceptional_orbits()
print(orbits.get("G2"))
```
```text
{'A1': 6, '~A1': 8, 'G2(a1)': 10, 'G2': 12}
```

### `NilpotentOrbitCatalog.identify_exceptional`

The `identify_exceptional` method filters the Bala--Carter labels for an exceptional algebra to find the orbits that match a specified target dimension $d_{\text{target}}$.

The labels are selected via
\begin{equation}
    \{ \mathcal{L} \mid D_{\mathfrak{g}}(\mathcal{L}) = d_{\text{target}} \} \,,
\end{equation}
using the dictionary provided by `get_exceptional_orbits`.

**Arguments:**
- `algebra` (`str`): The exceptional algebra name.
- `target_dim` (`int`): The target complex dimension of the orbit.

**Example Usage:**
```python
from mqtools.nilpotent_orbits.catalog import NilpotentOrbitCatalog

print(NilpotentOrbitCatalog.identify_exceptional("G2", 10))
```
```text
['G2(a1)']
```

### `NilpotentOrbitCatalog.identify_orbit`

The `identify_orbit` method identifies nilpotent orbits by a target complex dimension for a generic algebra string identifier (e.g., $A_3$, $B_3$, $E_6$). It delegates the computation to `identify_classical` or `identify_exceptional` based on the algebra family.

For an algebra $\mathfrak{g}$ with rank $r$, the method returns the string representation of partitions $\lambda$ or Bala--Carter labels $\mathcal{L}$ matching the target dimension $d_{\text{target}}$:
\begin{equation}
    \text{Labels}(d_{\text{target}}) = \begin{cases}
    \{ \lambda \mid \dim_{\mathbb{C}}(\mathcal{O}_\lambda) = d_{\text{target}} \} & \mathfrak{g} \in \{A_r, B_r, C_r, D_r\} \\
    \{ \mathcal{L} \mid D_{\mathfrak{g}}(\mathcal{L}) = d_{\text{target}} \} & \mathfrak{g} \in \{E_r, F_4, G_2\}
    \end{cases} \,.
\end{equation}

**Arguments:**
- `algebra_str` (`str`): The algebra name (e.g., `'A2'`, `'B3'`, `'E6'`).
- `target_dim` (`int`): The complex dimension of the orbit closure.

**Example Usage:**
```python
from mqtools.nilpotent_orbits.catalog import NilpotentOrbitCatalog

print(NilpotentOrbitCatalog.identify_orbit("A3", 12))
print(NilpotentOrbitCatalog.identify_orbit("G2", 10))
```
```text
['[4]']
['G2(a1)']
```


---

# `mqtools.hilbert_series.utils.factorization`

**Required Modules:** `mqtools.hilbert_series.utils.factorization`, `mqtools.core`, `mqtools.quiver`

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

This module identifies factorizable sub-structures within quiver gauge theories.

### `find_cut_vertices`

The algorithm isolates gauge nodes and determines the set of articulation points (cut vertices) within the gauge graph. Removing an articulation point disconnects the gauge graph, indicating that the moduli space geometry factorizes over this node.

The set of cut vertices $V_{\text{cut}}$ is defined as:

\begin{equation}
V_{\text{cut}} = \{ v \in V_{\text{gauge}} \mid \pi_0(G \setminus \{v\}) > \pi_0(G) \}
\end{equation}

where $G = (V_{\text{gauge}}, E_{\text{gauge}})$ is the induced subgraph of gauge nodes and $\pi_0$ counts the number of connected components.

**Arguments:**
- `quiver` (`Quiver`): The quiver gauge theory.

**Example Usage:**
```python
from mqtools.core import QuiverNode
from mqtools.quiver import Quiver
from mqtools.hilbert_series.utils.factorization import find_cut_vertices

node_list = [
    QuiverNode(rank=2, is_flavor=True),
    QuiverNode(rank=2, is_flavor=False),
    QuiverNode(rank=2, is_flavor=False),
    QuiverNode(rank=2, is_flavor=False),
    QuiverNode(rank=2, is_flavor=True),
    QuiverNode(rank=2, is_flavor=False),
    QuiverNode(rank=2, is_flavor=True),
]
edges = [(0, 1), (1, 2), (2, 3), (3, 4), (2, 5), (5, 6)]
q = Quiver(node_list, edges)

cuts = find_cut_vertices(q)
print("Cut vertices:", cuts)
```
```text
Cut vertices: {2}
```

### `decompose_branches`

This function takes a cut vertex and partitions the quiver into disjoint branches that meet only at the cut vertex. Each branch represents an independent sector of the geometry.

For a cut vertex $v \in V_{\text{cut}}$, the gauge graph $G = (V_{\text{gauge}}, E_{\text{gauge}})$ is split into connected components $\mathcal{C}_i$ of $G \setminus \{v\}$. The $i$-th branch is defined as:

\begin{equation}
B_i = \mathcal{C}_i \cup \{v\}
\end{equation}

**Arguments:**
- `quiver` (`Quiver`): The quiver gauge theory.
- `cut_vertex` (`int`): The index of the cut vertex.

**Example Usage:**
```python
from mqtools.core import QuiverNode
from mqtools.quiver import Quiver
from mqtools.hilbert_series.utils.factorization import decompose_branches

node_list = [
    QuiverNode(rank=2, is_flavor=True),
    QuiverNode(rank=2, is_flavor=False),
    QuiverNode(rank=2, is_flavor=False),
    QuiverNode(rank=2, is_flavor=False),
    QuiverNode(rank=2, is_flavor=True),
    QuiverNode(rank=2, is_flavor=False),
    QuiverNode(rank=2, is_flavor=True),
]
edges = [(0, 1), (1, 2), (2, 3), (3, 4), (2, 5), (5, 6)]
q = Quiver(node_list, edges)

branches = decompose_branches(q, 2)
print("Branches:", branches)
```
```text
Branches: [{1, 2}, {2, 3}, {2, 5}]
```

### `group_isomorphic_branches`

To optimize Hilbert series computations, we group structurally identical branches. Two branches $B_i$ and $B_j$ are isomorphic if there exists a graph isomorphism $\phi: B_i \to B_j$ that preserves node ranks, algebras, flavor properties, background fluxes, and edge weights.

The function identifies equivalence classes $[B_k]$ of isomorphic branches and returns the representative branch along with the explicit isomorphism mappings.

**Arguments:**
- `quiver` (`Quiver`): The quiver gauge theory.
- `branches` (`List[Set[int]]`): The list of branch nodes.

**Example Usage:**
```python
from mqtools.core import QuiverNode
from mqtools.quiver import Quiver
from mqtools.hilbert_series.utils.factorization import (
    decompose_branches,
    group_isomorphic_branches,
)

node_list = [
    QuiverNode(rank=2, is_flavor=True),
    QuiverNode(rank=2, is_flavor=False),
    QuiverNode(rank=2, is_flavor=False),
    QuiverNode(rank=2, is_flavor=False),
    QuiverNode(rank=2, is_flavor=True),
    QuiverNode(rank=2, is_flavor=False),
    QuiverNode(rank=2, is_flavor=True),
]
edges = [(0, 1), (1, 2), (2, 3), (3, 4), (2, 5), (5, 6)]
q = Quiver(node_list, edges)

branches = decompose_branches(q, 2)
grouped = group_isomorphic_branches(q, branches)
for rep, mappings in grouped:
    print(f"Rep: {rep} Mappings: {mappings}")
```
```text
Rep: {1, 2} Mappings: [{1: 1, 2: 2}, {2: 1, 3: 2}, {2: 1, 5: 2}]
```


---

# `mqtools.hilbert_series.utils.plethystics`

## Required Modules
**Required Modules:** `mqtools.hilbert_series.utils.plethystics`, `sympy`

There are no required modules for `mqtools.hilbert_series.utils.plethystics`.

## Functions and Methods
*Note: All functions and the `PolySeries` class include native Python docstrings accessible via the `help()` function.*

### `PE`
The function `PE` computes the plethystic exponential of a given function $f(t)$. The plethystic exponential is defined as:
\begin{equation}
\text{PE}[f(t)] = \exp\left( \sum_{k=1}^{\infty} \frac{1}{k} f(t^k) \right)
\end{equation}
The implementation supports multiple input types via single dispatch: lists of series coefficients, symbolic `sympy.Expr` functions, and `PolySeries` objects. For list inputs, the code uses a Newton--Girard recurrence relation on the coefficients $c_n$ to compute the plethystic exponential up to a given order $N$. For symbolic expressions, it extracts the Taylor series coefficients up to the desired order and delegates to the list implementation, subsequently recombining the series into a polynomial in the main variable. For `PolySeries`, it leverages sparse dictionary representations of multivariate polynomials and computes the recurrence relation on the coefficient dictionaries.

**Arguments:**
- `f` (list, `sympy.Expr`, or `PolySeries`): The input function $f(t)$ to transform.
- `vars_or_order` (list or int, default: `None`): If `f` is a symbolic `sympy.Expr`, this must be a list of `sympy` variables where the first element is the main expansion variable $t$. If `f` is a `PolySeries`, this can optionally specify the number of variables.
- `order` (int, default: `10`): The truncation order $N$ for the series expansion.
- `as_list` (bool, default: `False`): If `True` when `f` is a `sympy.Expr`, returns the list of coefficients instead of a recombined symbolic expression.
- `fugacities` (list, default: `None`): An optional list of fugacity variables to scale as $v \to v^k$ during the plethystic substitution. Automatically inferred from `sympy.Expr` free symbols if not provided.

```python
import sympy as sp
from mqtools.hilbert_series.utils.plethystics import PE

t = sp.Symbol("t")
f_list = [0, 1, 1, 1]
print("PE list:", PE(f_list))

f_expr = t + t**2
print("PE expr:", PE(f_expr, vars_or_order=[t], order=3, as_list=False))
```
Output:
```text
PE list: [1, 1, 2, 3]
PE expr: 2*t**3 + 2*t**2 + t + 1
```

### `PL`
The function `PL` evaluates the plethystic logarithm, which is the inverse of the plethystic exponential. The plethystic logarithm is given by:
\begin{equation}
\text{PL}[f(t)] = \sum_{k=1}^{\infty} \frac{\mu(k)}{k} \log(f(t^k))
\end{equation}
where $\mu(k)$ denotes the Möbius function. The implementation requires the constant term of the series to be non-zero (theoretically $1$). It computes the formal logarithm of the series using the recurrence $L_n = A_n - \frac{1}{n} \sum_{k=1}^{n-1} k L_k A_{n-k}$ and subsequently applies the Möbius inversion to obtain the plethystic logarithm coefficients. This operation applies across list, `sympy.Expr`, and `PolySeries` types.

**Arguments:**
- `f` (list, `sympy.Expr`, or `PolySeries`): The input function $f(t)$ to transform.
- `vars_or_order` (list or int, default: `None`): If `f` is a symbolic `sympy.Expr`, this must be a list of `sympy` variables where the first element is the main expansion variable $t$. If `f` is a `PolySeries`, this can optionally specify the number of variables.
- `order` (int, default: `10`): The truncation order $N$ for the series expansion.
- `as_list` (bool, default: `False`): If `True` when `f` is a `sympy.Expr`, returns the list of coefficients instead of a recombined symbolic expression.
- `fugacities` (list, default: `None`): An optional list of fugacity variables to scale as $v \to v^k$ during the plethystic substitution. Automatically inferred from `sympy.Expr` free symbols if not provided.

```python
import sympy as sp
from mqtools.hilbert_series.utils.plethystics import PE, PL

t = sp.Symbol("t")
f_list = [0, 1, 1, 1]
print("PL list:", PL(PE(f_list)))

f_expr = t + t**2
print(
    "PL expr:",
    PL(
        PE(f_expr, vars_or_order=[t], order=3, as_list=False),
        vars_or_order=[t],
        order=3,
        as_list=False,
    ),
)
```
Output:
```text
PL list: [0, 1, 1, 1]
PL expr: t**2 + t
```

### `PEF`
The function `PEF` computes the fermionic plethystic exponential of a function $f(t)$. The fermionic plethystic exponential is defined with an alternating sign:
\begin{equation}
\text{PEF}[f(t)] = \exp\left( \sum_{k=1}^{\infty} \frac{(-1)^{k+1}}{k} f(t^k) \right)
\end{equation}
The implementation mirrors that of `PE`, but weights the $k$-th term in the exponent by a factor of $(-1)^{k+1}$. This operation incorporates Fermi statistics, which dictate antisymmetrization, when enumerating invariants involving fermionic operators. The code supports lists, `sympy.Expr`, and `PolySeries` inputs.

**Arguments:**
- `f` (list, `sympy.Expr`, or `PolySeries`): The input function $f(t)$ to transform.
- `vars_or_order` (list or int, default: `None`): If `f` is a symbolic `sympy.Expr`, this must be a list of `sympy` variables where the first element is the main expansion variable $t$. If `f` is a `PolySeries`, this can optionally specify the number of variables.
- `order` (int, default: `10`): The truncation order $N$ for the series expansion.
- `as_list` (bool, default: `False`): If `True` when `f` is a `sympy.Expr`, returns the list of coefficients instead of a recombined symbolic expression.
- `fugacities` (list, default: `None`): An optional list of fugacity variables to scale as $v \to v^k$ during the plethystic substitution. Automatically inferred from `sympy.Expr` free symbols if not provided.

```python
import sympy as sp
from mqtools.hilbert_series.utils.plethystics import PEF

t = sp.Symbol("t")
f_list = [0, 1, 1, 1]
print("PEF list:", PEF(f_list))

f_expr = t + t**2
print("PEF expr:", PEF(f_expr, vars_or_order=[t], order=3, as_list=False))
```
Output:
```text
PEF list: [1, 1, 1, 2]
PEF expr: t**3 + t**2 + t + 1
```

### `PLF`
The function `PLF` evaluates the fermionic plethystic logarithm, which is the inverse of `PEF`. The formula for the fermionic plethystic logarithm is:
\begin{equation}
\text{PLF}[f(t)] = \sum_{k=1}^{\infty} \frac{\mu(k) (-1)^{k+1}}{k} \log(f(t^k))
\end{equation}
The code calculates the formal logarithm $L_n$ via the standard recurrence relation and subsequently applies the Möbius inversion equipped with the alternating sign factor $(-1)^{k+1}$. It supports inputs of type list, `sympy.Expr`, and `PolySeries`.

**Arguments:**
- `f` (list, `sympy.Expr`, or `PolySeries`): The input function $f(t)$ to transform.
- `vars_or_order` (list or int, default: `None`): If `f` is a symbolic `sympy.Expr`, this must be a list of `sympy` variables where the first element is the main expansion variable $t$. If `f` is a `PolySeries`, this can optionally specify the number of variables.
- `order` (int, default: `10`): The truncation order $N$ for the series expansion.
- `as_list` (bool, default: `False`): If `True` when `f` is a `sympy.Expr`, returns the list of coefficients instead of a recombined symbolic expression.
- `fugacities` (list, default: `None`): An optional list of fugacity variables to scale as $v \to v^k$ during the plethystic substitution. Automatically inferred from `sympy.Expr` free symbols if not provided.

```python
import sympy as sp
from mqtools.hilbert_series.utils.plethystics import PEF, PLF

t = sp.Symbol("t")
f_list = [0, 1, 1, 1]
print("PLF list:", PLF(PEF(f_list)))

f_expr = t + t**2
print(
    "PLF expr:",
    PLF(
        PEF(f_expr, vars_or_order=[t], order=3, as_list=False),
        vars_or_order=[t],
        order=3,
        as_list=False,
    ),
)
```
Output:
```text
PLF list: [0, 1, 1, 1]
PLF expr: t**2 + t
```

### `PolySeries.__init__`
The `PolySeries` class represents a truncated power series in a formal variable $t$, where the coefficient at order $n$ is a sparse multivariate polynomial. The series is represented as:
\begin{equation}
P(t; x_1, \dots, x_N) = \sum_{n=0}^{n_{\text{max}}} c_n(x_1, \dots, x_N) t^n
\end{equation}
where each coefficient $c_n(x_1, \dots, x_N)$ is stored as a dictionary mapping a tuple of exponents $(k_1, \dots, k_N)$ to its numerical coefficient. The `__init__` method instantiates the object with a list of these coefficient dictionaries, the maximum truncation order `max_order`, a memory guard parameter `min_free_gb`, and a maximum term limit `max_terms`.

**Arguments:**
- `coeffs` (list[dict]): A list of length $n_{\text{max}} + 1$, where the $n$-th element is a dictionary representing the sparse multivariate polynomial coefficient $c_n(x_1, \dots, x_N)$.
- `max_order` (int): The truncation order $n_{\text{max}}$.
- `min_free_gb` (float, default: `0.0`): The minimum free system RAM (in GB) required before raising a `MemoryError`.
- `max_terms` (int, default: `10_000_000`): The maximum allowed sum of all non-zero terms across all coefficient dictionaries before raising a `MemoryError`.

```python
from mqtools.hilbert_series.utils.plethystics import PolySeries

ps = PolySeries([{}, {(0,): 1.0, (1,): 2.0}], max_order=1)
print("PolySeries coeffs:", ps.coeffs)
```
Output:
```text
PolySeries coeffs: [{}, {(0,): 1.0, (1,): 2.0}]
```

### `PolySeries.zero`
The `zero` class method instantiates a `PolySeries` object representing the zero series up to a specified maximum order. The mathematical definition is:
\begin{equation}
P(t; x_1, \dots, x_N) = \sum_{n=0}^{n_{\text{max}}} 0 \cdot t^n = 0
\end{equation}
The code constructs a list of `max_order + 1` empty dictionaries and returns the corresponding `PolySeries` instance.

**Arguments:**
- `max_order` (int, default: `10`): The truncation order $n_{\text{max}}$.
- `min_free_gb` (float, default: `0.0`): Memory guard parameter.
- `max_terms` (int, default: `10_000_000`): Memory guard parameter.

```python
from mqtools.hilbert_series.utils.plethystics import PolySeries

ps_zero = PolySeries.zero(max_order=2)
print("ps_zero:", ps_zero.coeffs)
```
Output:
```text
ps_zero: [{}, {}, {}]
```

### `PolySeries.from_scalar`
The `from_scalar` class method initializes a `PolySeries` object representing a constant scalar value. The generated series takes the form:
\begin{equation}
P(t; x_1, \dots, x_N) = c_0 + \sum_{n=1}^{n_{\text{max}}} 0 \cdot t^n
\end{equation}
where the coefficient $c_0$ is mapped to the zero-exponent tuple $(0, \dots, 0)$ of length `num_vars`.

**Arguments:**
- `scalar` (float/complex): The constant value $c_0$.
- `num_vars` (int): The number of formal variables $N$ in the polynomial ring.
- `max_order` (int, default: `10`): The truncation order $n_{\text{max}}$.
- `min_free_gb` (float, default: `0.0`): Memory guard parameter.
- `max_terms` (int, default: `10_000_000`): Memory guard parameter.

```python
from mqtools.hilbert_series.utils.plethystics import PolySeries

ps_scalar = PolySeries.from_scalar(1.5, num_vars=2, max_order=2)
print("ps_scalar:", ps_scalar.coeffs)
```
Output:
```text
ps_scalar: [{(0, 0): 1.5}, {}, {}]
```

### `PolySeries.check_memory`
The `check_memory` method ensures that the memory footprint of the `PolySeries` object remains within specified boundaries. It evaluates the total number of non-zero terms across all coefficient dictionaries, $\sum_{n=0}^{n_{\text{max}}} |c_n|$, and checks it against `max_terms`. It also queries the system for available RAM and ensures it exceeds `min_free_gb`. If either condition is violated, a `MemoryError` is raised.

**Arguments:** None.

```python
from mqtools.hilbert_series.utils.plethystics import PolySeries

ps = PolySeries.from_scalar(1.5, num_vars=2, max_order=2)
ps.check_memory()  # Returns silently if memory is sufficient
print("Memory check passed.")
```
Output:
```text
Memory check passed.
```

### `PolySeries.prune_tol`
The `prune_tol` method truncates elements from the sparse coefficient dictionaries whose absolute values are below a given threshold $\text{tol}$. For a given coefficient tuple $k = (k_1, \dots, k_N)$ at order $n$, the element is removed if:
\begin{equation}
|c_n(k_1, \dots, k_N)| < \text{tol}
\end{equation}
This procedure removes negligible floating-point artifacts during algebraic manipulations.

**Arguments:**
- `tol` (float, default: `1e-12`): The numerical tolerance threshold.

```python
from mqtools.hilbert_series.utils.plethystics import PolySeries

ps = PolySeries([{(0,): 1.0, (1,): 1e-15}], order=0)
ps.prune_tol(tol=1e-12)
print("ps pruned:", ps.coeffs)
```
Output:
```text
ps pruned: [{(0,): 1.0}]
```

### `PolySeries.integrate_vars`
The `integrate_vars` method extracts the constant term of the series with respect to a specified subset of variables. Given a subset of variable indices $I = \{i_1, \dots, i_m\}$, the integration corresponds to extracting terms where the respective exponents $k_i$ are zero:
\begin{equation}
c_n'(x_1, \dots, x_N) = \oint \left( \prod_{i \in I} \frac{dx_i}{2 \pi i x_i} \right) c_n(x_1, \dots, x_N)
\end{equation}
In the implementation, this is achieved by filtering the sparse dictionaries at each order, retaining only the keys $(k_1, \dots, k_N)$ satisfying $k_i = 0$ for all $i \in I$.

**Arguments:**
- `var_indices` (list[int]): A list of integer indices corresponding to the variables $x_i$ to integrate over (i.e., extracting the zero-exponent terms).

```python
import sympy as sp
from mqtools.hilbert_series.utils.plethystics import PolySeries

x = sp.Symbol("x")
ps_sympy = PolySeries.from_sympy(
    x**2 + 2 * x + 1, variables=[x], t_power=1, num_vars=1, max_order=2
)
ps_integrated = ps_sympy.integrate_vars([0])
print("ps_integrated:", ps_integrated.coeffs)
```
Output:
```text
ps_integrated: [{}, {(0,): (1+0j)}, {}]
```

### `PolySeries.get_constant_term_series`
The `get_constant_term_series` method extracts the fully unrefined Hilbert series from the `PolySeries` object. It isolates the coefficients associated with the zero-exponent tuple for all variables:
\begin{equation}
c_n' = c_n(0, \dots, 0)
\end{equation}
The method returns a list of these scalar coefficients $[c_0', c_1', \dots, c_{n_{\text{max}}}']$.

**Arguments:** None.

```python
import sympy as sp
from mqtools.hilbert_series.utils.plethystics import PolySeries

x = sp.Symbol("x")
ps_sympy = PolySeries.from_sympy(
    x**2 + 2 * x + 1, variables=[x], t_power=1, num_vars=1, max_order=2
)
print("ps_constant_term_series:", ps_sympy.get_constant_term_series())
```
Output:
```text
ps_constant_term_series: [0.0, (1+0j), 0.0]
```

### `PolySeries.from_sympy`
The `from_sympy` class method converts a symbolic `sympy` expression into a sparse dictionary representation within a `PolySeries` object. Given an expression $E(x_1, \dots, x_N)$, the method decomposes it into monomials:
\begin{equation}
E(x_1, \dots, x_N) = \sum_{k_1, \dots, k_N} a_{k_1, \dots, k_N} \prod_{i=1}^{N} x_i^{k_i}
\end{equation}
It assigns this polynomial as the coefficient of $t^{n_{\text{power}}}$ in the constructed `PolySeries`.

**Arguments:**
- `expr` (`sympy.Expr`): The symbolic polynomial $E(x_1, \dots, x_N)$.
- `variables` (list): The list of `sympy` variables corresponding to $x_1, \dots, x_N$.
- `t_power` (int): The exponent $n_{\text{power}}$ of $t$ for which this polynomial is the coefficient.
- `num_vars` (int): The total number of variables $N$.
- `max_order` (int, default: `10`): The truncation order $n_{\text{max}}$.
- `min_free_gb` (float, default: `0.0`): Memory guard parameter.
- `max_terms` (int, default: `10_000_000`): Memory guard parameter.

```python
import sympy as sp
from mqtools.hilbert_series.utils.plethystics import PolySeries

x = sp.Symbol("x")
ps_sympy = PolySeries.from_sympy(
    x**2 + 2 * x + 1, variables=[x], t_power=1, num_vars=1, max_order=2
)
print("ps_sympy:", ps_sympy.coeffs)
```
Output:
```text
ps_sympy: [{}, {(0,): (1+0j), (2,): (1+0j), (1,): (2+0j)}, {}]
```


---

# `mqtools.hilbert_series.utils.utils`

## Required Modules
**Required Modules:** `mqtools.hilbert_series.utils.utils`, `mqtools.hilbert_series.utils.plethystics`, `sympy`

- `mqtools.hilbert_series.utils.plethystics`: Provides core plethystic exponential logic, specifically the `PL` function required by the `resume_it` implementation to extract algebraic generators from truncated series expansions.

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

### collect_expansion
Regroups the terms of a generic Hilbert series expansion with respect to a specific fugacity variable. The function resolves fractional powers over topological fugacities and simplifies the overall expression. 

For a series $\mathcal{H}(t, \mathbf{x})$, the implementation extracts the coefficients for each polynomial order in $t$, performing the decomposition:
\begin{equation}
\mathcal{H}(t, \mathbf{x}) = \sum_{k=0}^{\infty} c_k(\mathbf{x}) t^k
\end{equation}
where $c_k(\mathbf{x})$ are polynomials in the remaining fugacities $\mathbf{x}$.

**Arguments:**
- `expr`: The SymPy expression or polynomial to collect.
- `var`: The SymPy symbol with respect to which the expression should be collected (e.g., $t$).

```python
import sympy as sp
from mqtools.hilbert_series.utils.utils import collect_expansion

t, x = sp.symbols("t x")
expr = t**2 * x + t**2 * x**2 + t * x + t ** (sp.Rational(1, 2)) * x
print(collect_expansion(expr, t))
```
**Output:**
```text
sqrt(t)*x + t**2*(x**2 + x) + t*x
```

### omega_z2_replace
Implements a $\mathbb{Z}_2$ symmetry reduction on a polynomial expression by restricting integer powers of a selected parity fugacity, denoted as $\omega$. 

Physically, $\omega$ tracks a $\mathbb{Z}_2$ topological symmetry, such as the $\mathbb{Z}_2$ center of a gauge group. The function iteratively enforces the relation:
\begin{equation}
\omega^n \to \begin{cases} 1 & n \text{ is even} \\ \omega & n \text{ is odd} \end{cases}
\end{equation}

**Arguments:**
- `expr`: The SymPy expression on which to apply the reduction.
- `omega_var`: The SymPy symbol corresponding to the $\mathbb{Z}_2$ fugacity.

```python
import sympy as sp
from mqtools.hilbert_series.utils.utils import omega_z2_replace

t, omega = sp.symbols("t omega")
expr2 = omega**4 + omega**3 * t**2 + omega**2 * t + omega * t**3
print(omega_z2_replace(expr2, omega))
```
**Output:**
```text
omega*t**3 + omega*t**2 + t + 1
```

### to_latex
Converts a SymPy expression or polynomial into a LaTeX formatted string. The function ensures that numbered fugacity variables (e.g., $x_1, z_0$) are rendered with proper subscript formatting in the mathematical output.

**Arguments:**
- `expr`: The SymPy expression to convert to LaTeX.

```python
import sympy as sp
from mqtools.hilbert_series.utils.utils import to_latex

t, x_1, z_0 = sp.symbols("t x_1 z_0")
expr3 = t**2 * x_1 + 3 * z_0**2
print(to_latex(expr3))
```
**Output:**
```text
3 z_{0}^{2} + t^{2} x_{1}
```

### to_mathematica
Converts a SymPy expression or polynomial into a format directly parsable by Mathematica. The function transforms indexed fugacity variables into Mathematica array syntax (e.g., $z_0 \to z[0]$).

**Arguments:**
- `expr`: The SymPy expression to convert to Mathematica syntax.

```python
import sympy as sp
from mqtools.hilbert_series.utils.utils import to_mathematica

t, x_1, z_0 = sp.symbols("t x_1 z_0")
expr3 = t**2 * x_1 + 3 * z_0**2
print(to_mathematica(expr3))
```
**Output:**
```text
t^2*x[1] + 3*z[0]^2
```

### resume_it
Reconstructs the exact rational function representation of a truncated Hilbert series expansion. The algorithm relies on the assumption that the unrefined Hilbert series evaluates to a rational function whose numerator is palindromic.

The algorithm factors out the leading non-zero term and extracts the algebraic generators by computing the plethystic logarithm of the normalized series up to the truncation order. Letting the normalized, truncated series be $\mathcal{H}_{\text{trunc}}(t)$, the function tests candidate denominators constructed from subsets of the generators $\{(d_i, c_i)\}$, where $d_i$ is the degree and $c_i>0$ the coefficient in the plethystic logarithm. For a chosen set of denominator exponents $a_i$, it computes the tentative numerator:
\begin{equation}
\mathcal{N}_{\text{trunc}}(t) = \mathcal{H}_{\text{trunc}}(t) \prod_i \left( 1 - t^{d_i} \right)^{a_i}
\end{equation}
The algorithm searches for a palindromic (or anti-palindromic) prefix of degree $D$ within the coefficients of $\mathcal{N}_{\text{trunc}}(t)$. If such a structure is detected, it symbolically reconstructs the full rational function $\mathcal{H}(t)$.

**Arguments:**
- `poly`: A SymPy polynomial in `var` representing the truncated series.
- `var`: The SymPy symbol with respect to which the series is expanded.
- `max_order` (Default: `None`): The maximum order to which the polynomial is truncated. If `None`, the degree of the polynomial is used.
- `min_zeros` (Default: `0`): The minimum number of identically zero terms required at the tail of the polynomial to declare termination.
- `max_denom_power` (Default: `50`): The maximum sum of exponents in the trial denominator to restrict the combinatorial search space.

```python
import sympy as sp
from mqtools.hilbert_series.utils.utils import resume_it
from mqtools.hilbert_series.utils.plethystics import PL

t = sp.symbols("t")
f = (1 + t**3) / ((1 - t) * (1 - t**2))
poly = sp.series(f, t, 0, 10).removeO()

print(resume_it(poly, t, max_order=9))
```
**Output:**
```text
t + 1
```


---

