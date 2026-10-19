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
