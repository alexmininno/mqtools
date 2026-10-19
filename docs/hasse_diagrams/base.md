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
