# Module: `mqtools.diagrams.base`

## Class `BaseDiagram`


Base class for hierarchical diagram generation (e.g., Hasse and Deformer diagrams).

This class provides the core engine for maintaining a directed graph of `Quiver` 
objects (theories). It handles isomorphism checking, Weisfeiler-Lehman hashing 
for fast node lookups, and provides robust layout and plotting capabilities 
(hierarchical, dimensional, circular, spring).


### `__init__`

**Signature:** `__init__(self, parent_quiver: mqtools.quiver.Quiver)`

#### Example
```python
instance = BaseDiagram(parent_quiver=None)
```
**Output:**
```
<mqtools.diagrams.base.BaseDiagram object at 0x108319550>
```

### `build`

**Signature:** `build(self, **kwargs)`

#### Example
```python
# Assumes `instance` is an object of type `BaseDiagram`
output = instance.build()
```
**Output:**
```
Exception: Subclasses must implement build.
```

### `get_minimal_theories`

**Signature:** `get_minimal_theories(self) -> List[int]`


Returns the node IDs of the minimal theories in the diagram.
A minimal theory is defined as a node with no outgoing edges (out-degree 0).

Returns:
    List[int]: A list of node IDs corresponding to minimal theories.


#### Example
```python
# Assumes `instance` is an object of type `BaseDiagram`
output = instance.get_minimal_theories()
```
**Output:**
```
[]
```

### `plot`

**Signature:** `plot(self, filename: Optional[str] = None, layout: str = 'hierarchical', draw_quivers: bool = False, quiver_size: float = 0.15, hide_nodes: bool = False, title: str = 'Diagram', node_color: str = 'lightblue')`


Plots the directed graph diagram of theories.

Args:
    filename (str, optional): If provided, saves the plot to this file path. 
        Otherwise, displays the plot interactively.
    layout (str): The graph layout algorithm to use. Options are 'hierarchical', 
        'dimension', 'circular', or 'spring'. Defaults to 'hierarchical'.
    draw_quivers (bool): If True, draws mini quiver plots inside the diagram nodes.
    quiver_size (float): The relative size of the mini quivers when `draw_quivers=True`.
    hide_nodes (bool): If True, hides the underlying networkx nodes when drawing quivers.
    title (str): The title of the plot.
    node_color (str): The color of the networkx nodes.


#### Example
```python
# Assumes `instance` is an object of type `BaseDiagram`
output = instance.plot(filename='docs/index.md', layout='A3', draw_quivers=False, quiver_size=1.0, hide_nodes=False, title='A3', node_color='A3')
```
**Output:**
```
Exception: Format 'md' is not supported (supported formats: eps, jpeg, jpg, pdf, pgf, png, ps, raw, rgba, svg, svgz, tif, tiff, webp)
```

**Plot generated:**
![BaseDiagram_plot Output](images/mqtools_diagrams_base_BaseDiagram_plot.png)

### `plot_theory_gallery`

**Signature:** `plot_theory_gallery(self, cols: int = 3, filename: Optional[str] = None)`


Plots a grid gallery of all the distinct theory quivers discovered in the diagram.

Args:
    cols (int): The number of columns in the gallery grid. Defaults to 3.
    filename (str, optional): If provided, saves the gallery to this file.


#### Example
```python
# Assumes `instance` is an object of type `BaseDiagram`
output = instance.plot_theory_gallery(cols=1, filename='docs/index.md')
```
**Output:**
```
Exception: Number of rows must be a positive integer, not 0
```
