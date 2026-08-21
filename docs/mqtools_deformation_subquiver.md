# Module: `mqtools.deformation.subquiver`

## Class `SubQuiver`


Represents a connected subgraph of a parent `Quiver`.

This dataclass holds the indices of the parent quiver's nodes that make up 
the subgraph, as well as the induced `networkx.Graph` itself.

Attributes:
    parent_quiver (Quiver): The original quiver from which this subquiver was extracted.
    node_indices (List[int]): The original node indices from the parent quiver.
    graph (nx.Graph): The induced subgraph containing the subquiver topology.


### `__init__`

**Signature:** `__init__(self, parent_quiver: mqtools.quiver.Quiver, node_indices: List[int], graph: networkx.classes.graph.Graph) -> None`

#### Example
```python
instance = SubQuiver(parent_quiver=None, node_indices=None, graph=nx.DiGraph())
```
**Output:**
```
SubQuiver(parent_quiver=None, node_indices=None, graph=<networkx.classes.digraph.DiGraph object at 0x1083192b0>)
```

### `get_quiver`

**Signature:** `get_quiver(self, ranks: Union[int, List[int]] = None) -> mqtools.quiver.Quiver`


Converts the subgraph into a standalone `Quiver` object.

By default, it preserves the node ranks, algebras, and flavor status from the parent.

Args:
    ranks (Union[int, List[int]], optional):
        New ranks to assign to the subquiver nodes.
        - If int: the same rank is assigned to all nodes.
        - If list: assigned individually (order must match the sorted `node_indices`).
        - If None: original ranks from the parent are preserved.

Returns:
    Quiver: A new standalone Quiver instance.

Raises:
    ValueError: If `ranks` is a list and its length does not match the number of nodes.


#### Example
```python
# Assumes `instance` is an object of type `SubQuiver`
output = instance.get_quiver(ranks=None)
```
**Output:**
```
Exception: 'NoneType' object is not iterable
```

## Class `SubQuiverIterator`

### `__init__`

**Signature:** `__init__(self, quiver: mqtools.quiver.Quiver, min_nodes: int = 2, max_nodes: int = None)`

Initialize the iterator.

Args:
    quiver (Quiver): The parent quiver.
    min_nodes (int, optional): Minimum size of subquivers. Defaults to 2.
    max_nodes (int, optional): Maximum size of subquivers. Defaults to None (all).


#### Example
```python
instance = SubQuiverIterator(quiver=Quiver(node_list=[QuiverNode(1, algebra='SO'), QuiverNode(1, algebra='USp'), QuiverNode(2, is_flavor=True, algebra='SO')], edges_list=[(0, 1), (1, 2)]), min_nodes=1, max_nodes=1)
```
**Output:**
```
<mqtools.deformation.subquiver.SubQuiverIterator object at 0x108319400>
```

### `count`

**Signature:** `count(self) -> int`

#### Example
```python
# Assumes `instance` is an object of type `SubQuiverIterator`
output = instance.count()
```
**Output:**
```
3
```

### `to_list`

**Signature:** `to_list(self) -> List[mqtools.deformation.subquiver.SubQuiver]`

#### Example
```python
# Assumes `instance` is an object of type `SubQuiverIterator`
output = instance.to_list()
```
**Output:**
```
[SubQuiver(parent_quiver=<mqtools.quiver.Quiver object at 0x107481220>, node_indices=[0], graph=<networkx.classes.graph.Graph object at 0x10830e120>), SubQuiver(parent_quiver=<mqtools.quiver.Quiver object at 0x107481220>, node_indices=[1], graph=<networkx.classes.graph.Graph object at 0x10830e030>), SubQuiver(parent_quiver=<mqtools.quiver.Quiver object at 0x107481220>, node_indices=[2], graph=<networkx.classes.graph.Graph object at 0x10830e300>)]
```
