# Module: `mqtools.quiver`

## Class `Quiver`


Full-featured Quiver class providing analytical, physical, and visual operations.

This class inherits from `CoreQuiver` and acts as the primary user-facing class
for Quiver representations. It integrates logic from the `physics`, `analysis`, 
and `plotting` modules directly as instance methods for convenience.


### `__init__`

**Signature:** `__init__(self, node_list: List[mqtools.core.QuiverNode], edges_list: List[Union[Tuple[int, int], Tuple[int, int, int]]], strict_validation: bool = False)`

#### Example
```python
instance = Quiver(node_list=[QuiverNode(1), QuiverNode(1)], edges_list=[(0, 1)], strict_validation=False)
```
**Output:**
```
<mqtools.quiver.Quiver object at 0x108406b70>
```

### `classify_quiver`

**Signature:** `classify_quiver(self) -> str`


Classifies the quiver balance ('Good', 'Bad', or 'Ugly') based on excess numbers.

Returns:
    str: The classification.


#### Example
```python
q_ortho = Quiver(
    node_list=[
        QuiverNode(rank=2, algebra="USp"),           # 0: Center (4)
        QuiverNode(rank=2, algebra="SO", epsilon=0), # 1: Left 1 (4)
        QuiverNode(rank=2, algebra="SO", epsilon=0), # 2: Right 1 (4)
        QuiverNode(rank=1, algebra="USp"),           # 3: Left 2 (2)
        QuiverNode(rank=1, algebra="USp"),           # 4: Right 2 (2)
        QuiverNode(rank=1, algebra="SO", epsilon=0), # 5: Left 3 (2)
        QuiverNode(rank=1, algebra="SO", epsilon=0), # 6: Right 3 (2)
        QuiverNode(rank=1, algebra="SO", epsilon=0), # 7: Top (2)
    ],
    edges_list=[
        (5, 3), (3, 1), (1, 0), # Left leg
        (0, 2), (2, 4), (4, 6), # Right leg
        (0, 7)                  # Top leg
    ]
)
output = q_ortho.classify_quiver()
```
**Output:**
```
'Good'
```

### `compute_connection`

**Signature:** `compute_connection(self) -> None`


Assigns cluster IDs to connected components of the quiver graph.
Updates `self.ncc` with the total number of connected components.


#### Example
```python
q_uni = Quiver(
    node_list=[
        QuiverNode(3), QuiverNode(2), QuiverNode(1), 
        QuiverNode(2), QuiverNode(1), 
        QuiverNode(2), QuiverNode(1)
    ],
    edges_list=[(0,1), (1,2), (0,3), (3,4), (0,5), (5,6)]
)
output = q_uni.compute_connection()
```
**Output:**
```
None
Node 0: rank=3, e=0, cluster=0
Node 1: rank=2, e=0, cluster=0
Node 2: rank=1, e=0, cluster=0
Node 3: rank=2, e=0, cluster=0
Node 4: rank=1, e=0, cluster=0
Node 5: rank=2, e=0, cluster=0
Node 6: rank=1, e=0, cluster=0
```

### `compute_excess`

**Signature:** `compute_excess(self) -> None`


Computes and assigns excess numbers to all nodes in the quiver.


#### Example
```python
q_uni = Quiver(
    node_list=[
        QuiverNode(3), QuiverNode(2), QuiverNode(1), 
        QuiverNode(2), QuiverNode(1), 
        QuiverNode(2), QuiverNode(1)
    ],
    edges_list=[(0,1), (1,2), (0,3), (3,4), (0,5), (5,6)]
)
output = q_uni.compute_excess()
```
**Output:**
```
None
Node 0: rank=3, e=0, cluster=0
Node 1: rank=2, e=0, cluster=0
Node 2: rank=1, e=0, cluster=0
Node 3: rank=2, e=0, cluster=0
Node 4: rank=1, e=0, cluster=0
Node 5: rank=2, e=0, cluster=0
Node 6: rank=1, e=0, cluster=0
```

### `dimCB`

**Signature:** `dimCB(self) -> int`


Computes the dimension of the Coulomb Branch.

Returns:
    int: The dimension of the Coulomb Branch.


#### Example
```python
q_ortho = Quiver(
    node_list=[
        QuiverNode(rank=2, algebra="USp"),           # 0: Center (4)
        QuiverNode(rank=2, algebra="SO", epsilon=0), # 1: Left 1 (4)
        QuiverNode(rank=2, algebra="SO", epsilon=0), # 2: Right 1 (4)
        QuiverNode(rank=1, algebra="USp"),           # 3: Left 2 (2)
        QuiverNode(rank=1, algebra="USp"),           # 4: Right 2 (2)
        QuiverNode(rank=1, algebra="SO", epsilon=0), # 5: Left 3 (2)
        QuiverNode(rank=1, algebra="SO", epsilon=0), # 6: Right 3 (2)
        QuiverNode(rank=1, algebra="SO", epsilon=0), # 7: Top (2)
    ],
    edges_list=[
        (5, 3), (3, 1), (1, 0), # Left leg
        (0, 2), (2, 4), (4, 6), # Right leg
        (0, 7)                  # Top leg
    ]
)
output = q_ortho.dimCB()
```
**Output:**
```
11
```

### `dimHB`

**Signature:** `dimHB(self) -> int`


Computes the dimension of the Higgs Branch.

Returns:
    int: The dimension of the Higgs Branch.


#### Example
```python
q_ortho = Quiver(
    node_list=[
        QuiverNode(rank=2, algebra="USp"),           # 0: Center (4)
        QuiverNode(rank=2, algebra="SO", epsilon=0), # 1: Left 1 (4)
        QuiverNode(rank=2, algebra="SO", epsilon=0), # 2: Right 1 (4)
        QuiverNode(rank=1, algebra="USp"),           # 3: Left 2 (2)
        QuiverNode(rank=1, algebra="USp"),           # 4: Right 2 (2)
        QuiverNode(rank=1, algebra="SO", epsilon=0), # 5: Left 3 (2)
        QuiverNode(rank=1, algebra="SO", epsilon=0), # 6: Right 3 (2)
        QuiverNode(rank=1, algebra="SO", epsilon=0), # 7: Top (2)
    ],
    edges_list=[
        (5, 3), (3, 1), (1, 0), # Left leg
        (0, 2), (2, 4), (4, 6), # Right leg
        (0, 7)                  # Top leg
    ]
)
output = q_ortho.dimHB()
```
**Output:**
```
1
```

### `drop_zeros`

**Signature:** `drop_zeros(self) -> None`


Removes nodes with rank 0, re-indexes the graph, and recomputes
excess numbers and connected components.


#### Example
```python
q_uni = Quiver(
    node_list=[
        QuiverNode(3), QuiverNode(2), QuiverNode(1), 
        QuiverNode(2), QuiverNode(1), 
        QuiverNode(2), QuiverNode(1)
    ],
    edges_list=[(0,1), (1,2), (0,3), (3,4), (0,5), (5,6)]
)
output = q_uni.drop_zeros()
```
**Output:**
```
None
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
q_uni = Quiver(
    node_list=[
        QuiverNode(3), QuiverNode(2), QuiverNode(1), 
        QuiverNode(2), QuiverNode(1), 
        QuiverNode(2), QuiverNode(1)
    ],
    edges_list=[(0,1), (1,2), (0,3), (3,4), (0,5), (5,6)]
)
output = q_uni.get_adj_matrix()
```
**Output:**
```
[[0.0, 1.0, inf, 1.0, inf, 1.0, inf], [1.0, 0.0, 1.0, inf, inf, inf, inf], [inf, 1.0, 0.0, inf, inf, inf, inf], [1.0, inf, inf, 0.0, 1.0, inf, inf], [inf, inf, inf, 1.0, 0.0, inf, inf], [1.0, inf, inf, inf, inf, 0.0, 1.0], [inf, inf, inf, inf, inf, 1.0, 0.0]]
```

### `get_generating_partitions`

**Signature:** `get_generating_partitions(self) -> List[List[int]]`

Recovers the partitions rho that generate the tails (legs).

#### Example
```python
q_uni = Quiver(
    node_list=[
        QuiverNode(3), QuiverNode(2), QuiverNode(1), 
        QuiverNode(2), QuiverNode(1), 
        QuiverNode(2), QuiverNode(1)
    ],
    edges_list=[(0,1), (1,2), (0,3), (3,4), (0,5), (5,6)]
)
output = q_uni.get_generating_partitions()
```
**Output:**
```
[[1, 1, 1], [1, 1, 1], [1, 1, 1]]
```

### `get_legs_lengths`

**Signature:** `get_legs_lengths(self) -> List[int]`

Returns a sorted list of the lengths of the legs connected to the central node.

#### Example
```python
q_uni = Quiver(
    node_list=[
        QuiverNode(3), QuiverNode(2), QuiverNode(1), 
        QuiverNode(2), QuiverNode(1), 
        QuiverNode(2), QuiverNode(1)
    ],
    edges_list=[(0,1), (1,2), (0,3), (3,4), (0,5), (5,6)]
)
output = q_uni.get_legs_lengths()
```
**Output:**
```
[2, 2, 2]
```

### `get_subgroups`

**Signature:** `get_subgroups(self) -> List[List[List[Tuple[int, ...]]]]`


Computes the structural automorphism group of the quiver and returns
a list of all possible subgroups. 

Each subgroup is represented as a list of permutations (disjoint cycle tuples), 
sorted by subgroup order.

Returns:
    List[List[List[Tuple[int, ...]]]]: A list of all closed subgroups.


#### Example
```python
q_uni = Quiver(
    node_list=[
        QuiverNode(3), QuiverNode(2), QuiverNode(1), 
        QuiverNode(2), QuiverNode(1), 
        QuiverNode(2), QuiverNode(1)
    ],
    edges_list=[(0,1), (1,2), (0,3), (3,4), (0,5), (5,6)]
)
output = q_uni.get_subgroups()
```
**Output:**
```
[[[]], [[], [(3, 5), (4, 6)]], [[], [(1, 5), (2, 6)]], [[(1, 3), (2, 4)], []], [[(1, 5, 3), (2, 6, 4)], [], [(1, 3, 5), (2, 4, 6)]], [[(1, 5, 3), (2, 6, 4)], [(1, 5), (2, 6)], [(1, 3), (2, 4)], [], [(1, 3, 5), (2, 4, 6)], [(3, 5), (4, 6)]]]
```

### `is_E_shaped`

**Signature:** `is_E_shaped(self, series: str) -> bool`

Checks if the quiver matches the specified E-series leg structure (e.g., 'E6', 'E7', 'E8').

#### Example
```python
q_uni = Quiver(
    node_list=[
        QuiverNode(3), QuiverNode(2), QuiverNode(1), 
        QuiverNode(2), QuiverNode(1), 
        QuiverNode(2), QuiverNode(1)
    ],
    edges_list=[(0,1), (1,2), (0,3), (3,4), (0,5), (5,6)]
)
output = q_uni.is_E_shaped(series='E6')
```
**Output:**
```
False
```

### `is_scaled_affine`

**Signature:** `is_scaled_affine(self) -> bool`

Checks if the quiver is a non-trivially scaled affine Dynkin diagram.

#### Example
```python
q_uni = Quiver(
    node_list=[
        QuiverNode(3), QuiverNode(2), QuiverNode(1), 
        QuiverNode(2), QuiverNode(1), 
        QuiverNode(2), QuiverNode(1)
    ],
    edges_list=[(0,1), (1,2), (0,3), (3,4), (0,5), (5,6)]
)
output = q_uni.is_scaled_affine()
```
**Output:**
```
False
```

### `is_star_shaped`

**Signature:** `is_star_shaped(self) -> bool`

Checks if the quiver is star-shaped.

#### Example
```python
q_uni = Quiver(
    node_list=[
        QuiverNode(3), QuiverNode(2), QuiverNode(1), 
        QuiverNode(2), QuiverNode(1), 
        QuiverNode(2), QuiverNode(1)
    ],
    edges_list=[(0,1), (1,2), (0,3), (3,4), (0,5), (5,6)]
)
output = q_uni.is_star_shaped()
```
**Output:**
```
True
```

### `plot`

**Signature:** `plot(self, label: str = 'rank', ax=None, node_size: int = 500, font_size: int = 12) -> None`


Plots the quiver using NetworkX and Matplotlib.

Args:
    label (str): The node attribute to display as label (e.g., 'rank' or 'excess_number').
    ax (matplotlib.axes.Axes, optional): The axes to plot on. If None, uses current axes.
    node_size (int): Size of the nodes.
    font_size (int): Size of the font for node labels.


#### Example
```python
q_uni = Quiver(
    node_list=[
        QuiverNode(3), QuiverNode(2), QuiverNode(1), 
        QuiverNode(2), QuiverNode(1), 
        QuiverNode(2), QuiverNode(1)
    ],
    edges_list=[(0,1), (1,2), (0,3), (3,4), (0,5), (5,6)]
)
q_ortho = Quiver(
    node_list=[
        QuiverNode(rank=2, algebra="USp"),           # 0: Center (4)
        QuiverNode(rank=2, algebra="SO", epsilon=0), # 1: Left 1 (4)
        QuiverNode(rank=2, algebra="SO", epsilon=0), # 2: Right 1 (4)
        QuiverNode(rank=1, algebra="USp"),           # 3: Left 2 (2)
        QuiverNode(rank=1, algebra="USp"),           # 4: Right 2 (2)
        QuiverNode(rank=1, algebra="SO", epsilon=0), # 5: Left 3 (2)
        QuiverNode(rank=1, algebra="SO", epsilon=0), # 6: Right 3 (2)
        QuiverNode(rank=1, algebra="SO", epsilon=0), # 7: Top (2)
    ],
    edges_list=[
        (5, 3), (3, 1), (1, 0), # Left leg
        (0, 2), (2, 4), (4, 6), # Right leg
        (0, 7)                  # Top leg
    ]
)
```python
import matplotlib.pyplot as plt
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
q_uni.plot(ax=ax1)
q_ortho.plot(ax=ax2)
plt.savefig('docs/images/mqtools_quiver_Quiver_plot_dual.png')
```
**Output:**
```
None
```

**Plots generated:**
![Quiver_plot Output Dual](images/mqtools_quiver_Quiver_plot_dual.png)



### `validate_excess`

**Signature:** `validate_excess(self, strict: bool = False) -> None`


Validates if the quiver has any underbalanced gauge nodes.

Args:
    strict (bool): If True, raises a ValueError when underbalanced nodes are present. Defaults to False.


#### Example
```python
q_uni = Quiver(
    node_list=[
        QuiverNode(3), QuiverNode(2), QuiverNode(1), 
        QuiverNode(2), QuiverNode(1), 
        QuiverNode(2), QuiverNode(1)
    ],
    edges_list=[(0,1), (1,2), (0,3), (3,4), (0,5), (5,6)]
)
output = q_uni.validate_excess(strict=False)
```
**Output:**
```
None
Node 0: rank=3, e=0, cluster=0
Node 1: rank=2, e=0, cluster=0
Node 2: rank=1, e=0, cluster=0
Node 3: rank=2, e=0, cluster=0
Node 4: rank=1, e=0, cluster=0
Node 5: rank=2, e=0, cluster=0
Node 6: rank=1, e=0, cluster=0
```
