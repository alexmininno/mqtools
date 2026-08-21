# Module: `mqtools.generation.dynkin`

## Class `AffineDynkinQuivers`


Database of Affine Dynkin Quivers up to a given algebra rank.

This class generates `Quiver` objects representing affine Dynkin diagrams 
for families A, B, C, D, E, F, and G.


### `__init__`

**Signature:** `__init__(self, rank_algebra: int, min_hb: int = None, max_hb: int = None, min_cb: int = None, max_cb: int = None, algebra: Union[str, List[str]] = None, unique: bool = True)`


Initialize the affine Dynkin quiver generator.

Args:
    rank_algebra (int): Maximum rank of the algebras to generate.
    min_hb (int, optional): Minimum Higgs Branch dimension.
    max_hb (int, optional): Maximum Higgs Branch dimension.
    min_cb (int, optional): Minimum Coulomb Branch dimension.
    max_cb (int, optional): Maximum Coulomb Branch dimension.
    algebra (Union[str, List[str]], optional): Specific algebra families to include.
    unique (bool): If True, filters out isomorphic quivers using Weisfeiler-Lehman hashes.


#### Example
```python
instance = AffineDynkinQuivers(rank_algebra=2, min_hb=1, max_hb=1, min_cb=1, max_cb=1, algebra='A3', unique=False)
```
**Output:**
```
<mqtools.generation.dynkin.AffineDynkinQuivers object at 0x108410440>
```

### `count`

**Signature:** `count(self) -> int`

#### Example
```python
# Assumes `instance` is an object of type `AffineDynkinQuivers`
output = instance.count()
```
**Output:**
```
0
```

### `get_an`

**Signature:** `get_an(n: int) -> mqtools.quiver.Quiver`

#### Example
```python
# Assumes `instance` is an object of type `AffineDynkinQuivers`
output = instance.get_an(n=2)
```
**Output:**
```
<mqtools.quiver.Quiver object at 0x108309e10>
```

### `get_bn`

**Signature:** `get_bn(n: int) -> mqtools.quiver.Quiver`

#### Example
```python
# Assumes `instance` is an object of type `AffineDynkinQuivers`
output = instance.get_bn(n=2)
```
**Output:**
```
None
```

### `get_cn`

**Signature:** `get_cn(n: int) -> mqtools.quiver.Quiver`

#### Example
```python
# Assumes `instance` is an object of type `AffineDynkinQuivers`
output = instance.get_cn(n=2)
```
**Output:**
```
<mqtools.quiver.Quiver object at 0x108309e10>
```

### `get_dn`

**Signature:** `get_dn(n: int) -> mqtools.quiver.Quiver`

#### Example
```python
# Assumes `instance` is an object of type `AffineDynkinQuivers`
output = instance.get_dn(n=2)
```
**Output:**
```
None
```

### `get_e6`

**Signature:** `get_e6() -> mqtools.quiver.Quiver`

#### Example
```python
# Assumes `instance` is an object of type `AffineDynkinQuivers`
output = instance.get_e6()
```
**Output:**
```
<mqtools.quiver.Quiver object at 0x108438a50>
```

### `get_e7`

**Signature:** `get_e7() -> mqtools.quiver.Quiver`

#### Example
```python
# Assumes `instance` is an object of type `AffineDynkinQuivers`
output = instance.get_e7()
```
**Output:**
```
<mqtools.quiver.Quiver object at 0x108438b50>
```

### `get_e8`

**Signature:** `get_e8() -> mqtools.quiver.Quiver`

#### Example
```python
# Assumes `instance` is an object of type `AffineDynkinQuivers`
output = instance.get_e8()
```
**Output:**
```
<mqtools.quiver.Quiver object at 0x10847ad50>
```

### `get_f4`

**Signature:** `get_f4() -> mqtools.quiver.Quiver`

#### Example
```python
# Assumes `instance` is an object of type `AffineDynkinQuivers`
output = instance.get_f4()
```
**Output:**
```
<mqtools.quiver.Quiver object at 0x10847af30>
```

### `get_g2`

**Signature:** `get_g2() -> mqtools.quiver.Quiver`

#### Example
```python
# Assumes `instance` is an object of type `AffineDynkinQuivers`
output = instance.get_g2()
```
**Output:**
```
<mqtools.quiver.Quiver object at 0x10856c830>
```

### `to_list`

**Signature:** `to_list(self) -> List[mqtools.quiver.Quiver]`

#### Example
```python
# Assumes `instance` is an object of type `AffineDynkinQuivers`
output = instance.to_list()
```
**Output:**
```
[]
```

## Class `DynkinDiagram`


Database of Finite Dynkin Diagrams.

Finite Dynkin diagrams are derived from Affine Dynkin diagrams by 
removing the affine extension node.


### `get_an`

**Signature:** `get_an(n: int) -> mqtools.quiver.Quiver`

#### Example
```python
# Assumes `instance` is an object of type `DynkinDiagram`
output = instance.get_an(n=2)
```
**Output:**
```
'Skipped because class instance could not be created.'
```

### `get_bn`

**Signature:** `get_bn(n: int) -> mqtools.quiver.Quiver`

#### Example
```python
# Assumes `instance` is an object of type `DynkinDiagram`
output = instance.get_bn(n=2)
```
**Output:**
```
'Skipped because class instance could not be created.'
```

### `get_cn`

**Signature:** `get_cn(n: int) -> mqtools.quiver.Quiver`

#### Example
```python
# Assumes `instance` is an object of type `DynkinDiagram`
output = instance.get_cn(n=2)
```
**Output:**
```
'Skipped because class instance could not be created.'
```

### `get_dn`

**Signature:** `get_dn(n: int) -> mqtools.quiver.Quiver`

#### Example
```python
# Assumes `instance` is an object of type `DynkinDiagram`
output = instance.get_dn(n=2)
```
**Output:**
```
'Skipped because class instance could not be created.'
```

### `get_e6`

**Signature:** `get_e6() -> mqtools.quiver.Quiver`

#### Example
```python
# Assumes `instance` is an object of type `DynkinDiagram`
output = instance.get_e6()
```
**Output:**
```
'Skipped because class instance could not be created.'
```

### `get_e7`

**Signature:** `get_e7() -> mqtools.quiver.Quiver`

#### Example
```python
# Assumes `instance` is an object of type `DynkinDiagram`
output = instance.get_e7()
```
**Output:**
```
'Skipped because class instance could not be created.'
```

### `get_e8`

**Signature:** `get_e8() -> mqtools.quiver.Quiver`

#### Example
```python
# Assumes `instance` is an object of type `DynkinDiagram`
output = instance.get_e8()
```
**Output:**
```
'Skipped because class instance could not be created.'
```

### `get_f4`

**Signature:** `get_f4() -> mqtools.quiver.Quiver`

#### Example
```python
# Assumes `instance` is an object of type `DynkinDiagram`
output = instance.get_f4()
```
**Output:**
```
'Skipped because class instance could not be created.'
```

### `get_g2`

**Signature:** `get_g2() -> mqtools.quiver.Quiver`

#### Example
```python
# Assumes `instance` is an object of type `DynkinDiagram`
output = instance.get_g2()
```
**Output:**
```
'Skipped because class instance could not be created.'
```
