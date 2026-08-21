# Module: `mqtools.physics`

## Function `classify_quiver`

**Signature:** `classify_quiver(quiver: mqtools.core.Quiver) -> str`


Classifies the quiver balance based on the excess numbers of its gauge nodes.

Classes:
    - 'Good': No underbalanced nodes (all gauge nodes have excess >= 0).
    - 'Ugly': At least one node has excess == -1, but no node has excess < -1.
    - 'Bad': At least one node has excess < -1.

Args:
    quiver (Quiver): The quiver object to classify.

Returns:
    str: The classification string ('Good', 'Bad', or 'Ugly').


#### Example
```python
from mqtools.physics import classify_quiver
output = classify_quiver(quiver=Quiver(node_list=[1, QuiverNode(4, is_flavor=True)], edges_list=[(0, 1)]))
```
**Output:**
```
'Good'
```

## Function `compute_excess`

**Signature:** `compute_excess(quiver: mqtools.core.Quiver) -> None`


Computes and assigns excess numbers to all nodes in the quiver.

This function iterates through all nodes in the quiver and updates their
`excess_number` attribute in place.

Args:
    quiver (Quiver): The quiver object to update.


#### Example
```python
from mqtools.physics import compute_excess
output = compute_excess(quiver=Quiver(node_list=[QuiverNode(1, algebra='SO'), QuiverNode(1, algebra='USp'), QuiverNode(2, is_flavor=True, algebra='SO')], edges_list=[(0, 1), (1, 2)]))
```
**Output:**
```
None
```

## Function `dim_cb`

**Signature:** `dim_cb(quiver: mqtools.core.Quiver) -> int`


Compute the dimension of the Coulomb Branch of the quiver.

Formula for Unitary: sum(rank_v for gauge nodes) - decouple
(Where decouple is 1 if there are no flavor nodes).
Formula for Orthosymplectic: sum(rank_v for gauge nodes) (no decouple).

Args:
    quiver (Quiver): The quiver object.

Returns:
    int: The dimension of the Coulomb Branch.


#### Example
```python
from mqtools.physics import dim_cb
output = dim_cb(quiver=Quiver(node_list=[1,1,1,1,1], edges_list=[(0,1), (1,2), (2,3), (3,4), (4,0)]))
```
**Output:**
```
4
```

## Function `dim_hb`

**Signature:** `dim_hb(quiver: mqtools.core.Quiver) -> int`


Compute the dimension of the Higgs Branch of the quiver.

Args:
    quiver (Quiver): The quiver object.

Returns:
    int: The dimension of the Higgs Branch.


#### Example
```python
from mqtools.physics import dim_hb
output = dim_hb(quiver=Quiver(node_list=[2, 1, 1, 1, 1], edges_list=[(0,1), (0,2), (0,3), (0,4)]))
```
**Output:**
```
1
```

## Function `validate_excess`

**Signature:** `validate_excess(quiver: mqtools.core.Quiver, strict: bool = False)`


Validates if any gauge node in the quiver has a negative excess (underbalanced).

Args:
    quiver (Quiver): The quiver object.
    strict (bool): If True, raises a ValueError when underbalanced nodes are found. Defaults to False.

Raises:
    ValueError: If strict is True and the quiver is underbalanced.


#### Example
```python
from mqtools.physics import validate_excess
output = validate_excess(quiver=Quiver(node_list=[3, 2, 1, 2, 1, 2, 1], edges_list=[(0,1), (1,2), (0,3), (3,4), (0,5), (5,6)]), strict=False)
```
**Output:**
```
None
```
