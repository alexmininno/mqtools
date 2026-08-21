# Module: `mqtools.diagrams.hasse`

## Class `HasseDiagram`


Constructs a Hasse diagram of quiver subtractions.

This diagram represents the partially ordered set of theories reachable via 
affine Dynkin quiver subtractions. It is often used to map out the symplectic 
leaves of the moduli space (e.g., nilpotent orbit closures).


### `__init__`

**Signature:** `__init__(self, parent_quiver: mqtools.quiver.Quiver)`

#### Example
```python
instance = HasseDiagram(parent_quiver=None)
```
**Output:**
```
<mqtools.diagrams.hasse.HasseDiagram object at 0x108319010>
```

### `build`

**Signature:** `build(self, rank_limit: int = 10, algebra: Optional[List[str]] = None, max_depth: Optional[int] = None)`


Recursively builds the Hasse diagram by applying `QuiverSubtraction`.

It starts with the parent quiver at the root and recursively finds all valid 
affine subtractions. The result is a directed acyclic graph mapping the 
hierarchy of accessible quivers.

Args:
    rank_limit (int): The maximum rank of affine Dynkin templates to consider. Defaults to 10.
    algebra (List[str], optional): Specific algebra families to restrict the search to.
    max_depth (int, optional): The maximum recursion depth for diagram generation.


#### Example
```python
# Assumes `instance` is an object of type `HasseDiagram`
output = instance.build(rank_limit=1, algebra='A3', max_depth=None)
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
# Assumes `instance` is an object of type `HasseDiagram`
output = instance.get_minimal_theories()
```
**Output:**
```
[]
```

### `identify_nilpotent_orbit`

**Signature:** `identify_nilpotent_orbit(self, algebra_str: str) -> List[str]`


Attempts to identify the nilpotent orbit that this Hasse diagram represents.
It does this by calculating the complex dimension of the Coulomb branch
(which is the dimension of the orbit closure) and searching the catalog.

Args:
    algebra_str: The flavor symmetry algebra (e.g. 'A2', 'B3', 'C4', 'D5', 'E6', 'F4').
Returns:
    A list of matching partitions or Bala-Carter labels.


#### Example
```python
# Assumes `instance` is an object of type `HasseDiagram`
output = instance.identify_nilpotent_orbit(algebra_str='A3')
```
**Output:**
```
Exception: 'NoneType' object has no attribute 'dimCB'
```

### `plot`

**Signature:** `plot(self, **kwargs)`

#### Example
```python
# Assumes `instance` is an object of type `HasseDiagram`
output = instance.plot()
```
**Output:**
```
None
```

**Plot generated:**
![HasseDiagram_plot Output](images/mqtools_diagrams_hasse_HasseDiagram_plot.png)

### `plot_theory_gallery`

**Signature:** `plot_theory_gallery(self, cols: int = 3, filename: Optional[str] = None)`


Plots a grid gallery of all the distinct theory quivers discovered in the diagram.

Args:
    cols (int): The number of columns in the gallery grid. Defaults to 3.
    filename (str, optional): If provided, saves the gallery to this file.


#### Example
```python
# Assumes `instance` is an object of type `HasseDiagram`
output = instance.plot_theory_gallery(cols=1, filename='docs/index.md')
```
**Output:**
```
Exception: Number of rows must be a positive integer, not 0
```
