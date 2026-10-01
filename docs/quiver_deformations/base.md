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
    0: {'name': 'SU(2)', 'type': 'gauge', 'rank': 2},
    1: {'name': 'SU(4)', 'type': 'flavor', 'rank': 4}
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

### `_find_external_legs`

The method `_find_external_legs` traces the topological structure of the quiver graph to extract all external legs. An external leg constitutes a one-dimensional sub-quiver extending from a leaf node to the nearest junction node. We initiate a depth-first search starting from every node $n_i$ with degree $\text{deg}(n_i) = 1$. The walk proceeds strictly along adjacent nodes $n_j$ satisfying $\text{deg}(n_j) \leq 2$. It terminates immediately upon intersecting a junction node $n_k$ where $\text{deg}(n_k) > 2$.

**Returns:**
- `List[List[int]]`: A collection of paths, explicitly delineating the topological sequence $n_i \to \dots \to n_k$ for each leg.

**Example Usage:**
```python
from mqtools.core import Quiver, QuiverNode
from mqtools.deformation.base import BaseDeformer

# Construct a D4 affine-like star quiver (1 central node, 4 legs)
nodes = [QuiverNode(rank=2) for _ in range(5)]
edges = [(0, 1, 1), (0, 2, 1), (0, 3, 1), (0, 4, 1)]
q = Quiver(node_list=nodes, edges_list=edges)

deformer = BaseDeformer(quiver=q)
legs = deformer._find_external_legs()

for leg in legs:
    print(leg)
```

**Output:**
```text
[1, 0]
[2, 0]
[3, 0]
[4, 0]
```
