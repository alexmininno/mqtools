# Module: `mqtools.deformation.base`

## Class `BaseDeformer`


Base class for Quiver deformations and subtractions.

This class provides shared logic for identifying subquivers and matching them 
against finite or affine Dynkin templates. It is intended to be subclassed by 
specific deformation implementations (e.g., `QuiverSubtraction`, `QuiverDeformer`).


### `__init__`

**Signature:** `__init__(self, quiver: mqtools.quiver.Quiver)`

#### Example
```python
instance = BaseDeformer(quiver=Quiver(node_list=[3, 2, 1, 2, 1, 2, 1], edges_list=[(0,1), (1,2), (0,3), (3,4), (0,5), (5,6)]))
```
**Output:**
```
<mqtools.deformation.base.BaseDeformer object at 0x108319160>
```
