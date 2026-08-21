# Module: `mqtools.deformation.deformer`

## Class `QuiverDeformer`


Engine for identifying and performing Quiver Deformations (Transitions).

A deformation occurs when a finite or affine Dynkin subquiver can be scaled by 
a multiplier `m` and subtracted from the parent quiver. A new U(m) node is 
introduced to rebalance the quiver.


### `__init__`

**Signature:** `__init__(self, quiver: mqtools.quiver.Quiver)`

#### Example
```python
instance = QuiverDeformer(quiver=Quiver(node_list=[1, QuiverNode(4, is_flavor=True)], edges_list=[(0, 1)]))
```
**Output:**
```
<mqtools.deformation.deformer.QuiverDeformer object at 0x108319160>
```

### `apply_subtraction`

**Signature:** `apply_subtraction(self, sub: mqtools.deformation.subquiver.SubQuiver, template: mqtools.quiver.Quiver, m: int, check_hb: bool = True) -> Optional[mqtools.quiver.Quiver]`


Performs the scaled subtraction and rebalances with a U(m) node.

The ranks of the target nodes are reduced by `m * template_ranks`. A new 
U(m) node is added and connected to the remaining nodes to restore their 
original excess numbers. The connecting edge weight is `(target_excess - current_excess) // m`.

Args:
    sub (SubQuiver): The matched subquiver containing the mapping.
    template (Quiver): The template to subtract.
    m (int): The multiplier for the template ranks.
    check_hb (bool): If True and the resulting Higgs Branch dimension differs 
        from the original, returns None.

Returns:
    Quiver or None: The deformed Quiver, or None if `check_hb` fails.


#### Example
```python
# Assumes `instance` is an object of type `QuiverDeformer`
output = instance.apply_subtraction(sub=None, template=None, m=1, check_hb=False)
```
**Output:**
```
Exception: SubQuiver must have mapping. Use find_subtractions.
```

### `find_subtractions`

**Signature:** `find_subtractions(self, m: int = None, rank_limit: int = 10, algebra: Union[str, List[str]] = None, keep_connected: bool = False, include_affine: bool = True, check_hb: bool = True) -> Generator[Tuple[str, mqtools.deformation.subquiver.SubQuiver, mqtools.quiver.Quiver, int, mqtools.quiver.Quiver], NoneType, NoneType]`


Yields all valid quiver deformations (transitions).

A deformation is valid if the target subquiver matches a Dynkin template and
the node ranks are >= `m * template_rank`.

Args:
    m (int, optional): The multiplier. If None, sweeps from 1 up to the max rank.
    rank_limit (int): The maximum rank size of templates to consider. Defaults to 10.
    algebra (Union[str, List[str]], optional): Specific algebra families to search for.
    keep_connected (bool): If True, only yield deformations that do not disconnect the parent quiver. Defaults to False.
    include_affine (bool): Whether to include affine templates. Defaults to True.
    check_hb (bool): If True, filters out transitions that inadvertently change the Higgs Branch dimension. Defaults to True.

Yields:
    Tuple[str, SubQuiver, Quiver, int, Quiver]: 
        (algebra_name, subquiver_obj, template_quiver, multiplier, result_quiver)


#### Example
```python
# Assumes `instance` is an object of type `QuiverDeformer`
output = instance.find_subtractions(m=1, rank_limit=1, algebra='A3', keep_connected=False, include_affine=False, check_hb=False)
```
**Output:**
```
<generator object QuiverDeformer.find_subtractions at 0x10812ad90>
```
