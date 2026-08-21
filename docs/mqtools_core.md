# Module: `mqtools.core`

## Class `Quiver`


Core Quiver class handling graph structure and basic operations.

This class serves as the foundational data structure for a quiver, represented
as a `networkx` Graph where nodes contain `QuiverNode` instances and edges 
have a `weight` attribute representing the multiplicity.


### `__init__`

**Signature:** `__init__(self, node_list: List[mqtools.core.QuiverNode], edges_list: List[Union[Tuple[int, int], Tuple[int, int, int]]], strict_validation: bool = False)`


Initialize the Quiver.

Args:
    node_list (List[QuiverNode]): List of `QuiverNode` objects or integers (which will be cast to ranks).
    edges_list (List[Union[Tuple[int, int], Tuple[int, int, int]]]): List of edges.
        Each edge can be a tuple `(u, v)` (default weight 1) or `(u, v, weight)`.
    strict_validation (bool): If True, triggers strict validation of the quiver properties (implemented in subclasses). Defaults to False.


#### Example
```python
instance = Quiver(node_list=[QuiverNode(1), QuiverNode(1)], edges_list=[(0, 1)], strict_validation=False)
```
**Output:**
```
<mqtools.core.Quiver object at 0x1083192b0>
```

### `drop_zeros`

**Signature:** `drop_zeros(self) -> None`


Remove nodes with rank 0 from the graph and continuously re-index the remaining nodes.

Note:
    This method does NOT automatically recompute excess or connection properties.
    Subclasses may override this to include those computations.


#### Example
```python
# Assumes `instance` is an object of type `Quiver`
output = instance.drop_zeros()
```
**Output:**
```
None
Node 0: rank=1, e=None, cluster=None
Node 1: rank=1, e=None, cluster=None
```

### `get_adj_matrix`

**Signature:** `get_adj_matrix(self) -> List[List[float]]`


Returns the adjacency matrix representation of the quiver.

Legacy convention is maintained: absent edges are represented by `np.inf` 
instead of `0`, and the diagonal elements are `0`.

Returns:
    List[List[float]]: A 2D list representing the adjacency matrix.


#### Example
```python
# Assumes `instance` is an object of type `Quiver`
output = instance.get_adj_matrix()
```
**Output:**
```
[[0.0, 1.0], [1.0, 0.0]]
```

## Class `QuiverNode`


Data class representing a single node in a quiver.

Attributes:
    rank (int): The rank of the node (e.g., N in U(N)).
    is_flavor (bool): True if the node is a flavor node (typically denoted with a square). Defaults to False.
    is_rebalancing (bool): True if the node is used for rebalancing. Defaults to False.
    excess_number (Optional[int]): The excess number of the node, computed based on its neighbors and algebra. Defaults to None.
    cluster (Optional[str]): The identifier of the cluster the node belongs to. Defaults to None.
    algebra (str): The gauge algebra associated with the node. Defaults to "U" (options: "U", "SO", "USp").


### `__init__`

**Signature:** `__init__(self, rank: int, is_flavor: bool = False, is_rebalancing: bool = False, excess_number: Optional[int] = None, cluster: Optional[str] = None, algebra: str = 'U', epsilon: int = 0) -> None`

#### Example
```python

```
**Output:**
```
Exception: epsilon can only be 1 for SO gauge groups (SO(odd))
```
