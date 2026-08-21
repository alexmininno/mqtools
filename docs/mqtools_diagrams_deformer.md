# Module: `mqtools.diagrams.deformer`

## Class `DeformerDiagram`


Constructs a directed graph of valid quiver deformations (transitions).

This diagram represents the flow from a parent quiver to smaller quivers 
via scaled Dynkin subtractions. The resulting diagram maps the landscape 
of accessible Good theories with matching Higgs Branch dimensions.


### `__init__`

**Signature:** `__init__(self, parent_quiver: mqtools.quiver.Quiver)`

#### Example
```python
instance = DeformerDiagram(parent_quiver=None)
```
**Output:**
```
<mqtools.diagrams.deformer.DeformerDiagram object at 0x108410440>
```

### `build`

**Signature:** `build(self, max_depth: Optional[int] = None, rank_limit: int = 10)`


Recursively builds the deformation diagram by applying `QuiverDeformer`.

Valid transitions are retained only if the resulting quiver is:
1. Connected.
2. Classified as a 'Good' theory.
3. Possesses the exact same Higgs Branch dimension as the original parent quiver.
4. Is not a scaled affine quiver (to prevent infinite looping or trivial deformations).

Args:
    max_depth (int, optional): The maximum depth to traverse in the deformation tree.
    rank_limit (int): The maximum rank of Dynkin templates to consider for subtraction.


#### Example
```python
# Assumes `instance` is an object of type `DeformerDiagram`
output = instance.build(max_depth=None, rank_limit=1)
```
**Output:**
```
Exception: 'NoneType' object has no attribute 'graph'
```

### `get_minimal_theories`

**Signature:** `get_minimal_theories(self) -> List[int]`


Returns the node IDs of the minimal theories in the diagram.
A minimal theory is defined as a node with no outgoing edges (out-degree 0).

Returns:
    List[int]: A list of node IDs corresponding to minimal theories.


#### Example
```python
# Assumes `instance` is an object of type `DeformerDiagram`
output = instance.get_minimal_theories()
```
**Output:**
```
[]
```

### `plot`

**Signature:** `plot(self, **kwargs)`

#### Example
```python
# Assumes `instance` is an object of type `DeformerDiagram`
output = instance.plot()
```
**Output:**
```
None
```

**Plot generated:**
![DeformerDiagram_plot Output](images/mqtools_diagrams_deformer_DeformerDiagram_plot.png)

### `plot_theory_gallery`

**Signature:** `plot_theory_gallery(self, cols: int = 3, filename: Optional[str] = None)`


Plots a grid gallery of all the distinct theory quivers discovered in the diagram.

Args:
    cols (int): The number of columns in the gallery grid. Defaults to 3.
    filename (str, optional): If provided, saves the gallery to this file.


#### Example
```python
# Assumes `instance` is an object of type `DeformerDiagram`
output = instance.plot_theory_gallery(cols=1, filename='docs/index.md')
```
**Output:**
```
Exception: Number of rows must be a positive integer, not 0
```
