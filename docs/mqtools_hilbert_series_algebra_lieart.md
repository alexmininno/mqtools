# Module: `mqtools.hilbert_series.algebra.lieart`


Lie algebra and representation theory toolkit.

This module implements root systems, Weyl reflections, weight generation, and 
character computation for semi-simple Lie algebras. It mirrors much of the 
functionality found in the Mathematica LieART package.


## Class `Representation`

### `__init__`

**Signature:** `__init__(self, root_space: mqtools.hilbert_series.algebra.lieart.RootSpace, highest_weight: list)`

#### Example
```python

```
**Output:**
```
Exception: 'NoneType' object is not iterable
```

### `generate_full_weight_system`

**Signature:** `generate_full_weight_system(self)`

#### Example
```python
# Assumes `instance` is an object of type `Representation`
output = instance.generate_full_weight_system()
```
**Output:**
```
'Skipped because class instance could not be created.'
```

### `generate_orthogonal_weight_system`

**Signature:** `generate_orthogonal_weight_system(self)`

#### Example
```python
# Assumes `instance` is an object of type `Representation`
output = instance.generate_orthogonal_weight_system()
```
**Output:**
```
'Skipped because class instance could not be created.'
```

### `inner_product`

**Signature:** `inner_product(self, w1, w2)`

#### Example
```python
# Assumes `instance` is an object of type `Representation`
output = instance.inner_product(w1=None, w2=None)
```
**Output:**
```
'Skipped because class instance could not be created.'
```

### `reflect_to_dominant`

**Signature:** `reflect_to_dominant(self, w)`

#### Example
```python
# Assumes `instance` is an object of type `Representation`
output = instance.reflect_to_dominant(w=None)
```
**Output:**
```
'Skipped because class instance could not be created.'
```

### `weight_multiplicity_dominant`

**Signature:** `weight_multiplicity_dominant(self, dom_w)`

#### Example
```python
# Assumes `instance` is an object of type `Representation`
output = instance.weight_multiplicity_dominant(dom_w=None)
```
**Output:**
```
'Skipped because class instance could not be created.'
```

## Class `RootSpace`

### `__init__`

**Signature:** `__init__(self, alg_str)`

#### Example
```python

```
**Output:**
```
Exception: Argument must be a string (e.g. 'A3') or a list (e.g. ['A', 3])
```

### `dominant_weight_system`

**Signature:** `dominant_weight_system(self, highest_weight)`

#### Example
```python
# Assumes `instance` is an object of type `RootSpace`
output = instance.dominant_weight_system(highest_weight=None)
```
**Output:**
```
'Skipped because class instance could not be created.'
```

### `get_omega_matrix`

**Signature:** `get_omega_matrix(self)`

#### Example
```python
# Assumes `instance` is an object of type `RootSpace`
output = instance.get_omega_matrix()
```
**Output:**
```
'Skipped because class instance could not be created.'
```

### `get_orthogonal_positive_roots`

**Signature:** `get_orthogonal_positive_roots(self)`

#### Example
```python
# Assumes `instance` is an object of type `RootSpace`
output = instance.get_orthogonal_positive_roots()
```
**Output:**
```
'Skipped because class instance could not be created.'
```

### `get_orthogonal_simple_roots`

**Signature:** `get_orthogonal_simple_roots(self)`

#### Example
```python
# Assumes `instance` is an object of type `RootSpace`
output = instance.get_orthogonal_simple_roots()
```
**Output:**
```
'Skipped because class instance could not be created.'
```

### `get_positive_roots_dynkin`

**Signature:** `get_positive_roots_dynkin(self)`

#### Example
```python
# Assumes `instance` is an object of type `RootSpace`
output = instance.get_positive_roots_dynkin()
```
**Output:**
```
'Skipped because class instance could not be created.'
```

### `get_positive_roots_simple`

**Signature:** `get_positive_roots_simple(self)`

#### Example
```python
# Assumes `instance` is an object of type `RootSpace`
output = instance.get_positive_roots_simple()
```
**Output:**
```
'Skipped because class instance could not be created.'
```

### `weyl_reflect`

**Signature:** `weyl_reflect(self, weight, i)`

#### Example
```python
# Assumes `instance` is an object of type `RootSpace`
output = instance.weyl_reflect(weight=None, i=None)
```
**Output:**
```
'Skipped because class instance could not be created.'
```

## Function `FindWeylMapping`

**Signature:** `FindWeylMapping(poly_src, vars_src, poly_tgt, vars_tgt)`


Finds a mapping from vars_src to vars_tgt that equates poly_src to poly_tgt.
This reconstructs the exponent matrices and simple root bases to find permutations.


#### Example
```python
from mqtools.hilbert_series.algebra.lieart import FindWeylMapping
output = FindWeylMapping(poly_src=sympy.Symbol('t1')**2, vars_src=[sympy.Symbol('t1'), sympy.Symbol('t2'), sympy.Symbol('t3')], poly_tgt=sympy.Symbol('t1')**2, vars_tgt=[sympy.Symbol('t1'), sympy.Symbol('t2'), sympy.Symbol('t3')])
```
**Output:**
```
None
```

## Function `FugRep`

**Signature:** `FugRep(G, dynkin, x_vars)`

#### Example
```python
from mqtools.hilbert_series.algebra.lieart import FugRep
output = FugRep(G=None, dynkin=None, x_vars=None)
```
**Output:**
```
*Note: The automated mock generator could not provide the specific input required to execute this function ('NoneType' object is not iterable). It has been documented without execution output.*
```

## Function `FugRoots`

**Signature:** `FugRoots(G, x_vars)`


Computes \sum_{\alpha \in \Phi} \prod x_i^{\alpha_i}
excluding the Cartan elements (which evaluate to 1).
Matches Mathematica: DeleteCases[StarProduct[roots, fug], 1]


#### Example
```python
from mqtools.hilbert_series.algebra.lieart import FugRoots
output = FugRoots(G=None, x_vars=None)
```
**Output:**
```
*Note: The automated mock generator could not provide the specific input required to execute this function ('NoneType' object has no attribute 'get_positive_roots_dynkin'). It has been documented without execution output.*
```

## Function `GetAdjointChar`

**Signature:** `GetAdjointChar(alg_str, x_vars)`

#### Example
```python
from mqtools.hilbert_series.algebra.lieart import GetAdjointChar
output = GetAdjointChar(alg_str=None, x_vars=None)
```
**Output:**
```
*Note: The automated mock generator could not provide the specific input required to execute this function (Argument must be a string (e.g. 'A3') or a list (e.g. ['A', 3])). It has been documented without execution output.*
```

## Function `IdentifyAndMap`

**Signature:** `IdentifyAndMap(poly, vars_source, vars_target)`

#### Example
```python
from mqtools.hilbert_series.algebra.lieart import IdentifyAndMap
output = IdentifyAndMap(poly=None, vars_source=None, vars_target=None)
```
**Output:**
```
*Note: The automated mock generator could not provide the specific input required to execute this function ('NoneType' object has no attribute 'expand'). It has been documented without execution output.*
```

## Function `MakeItCharacter`

**Signature:** `MakeItCharacter(configs, vars_list)`


Takes configs e.g. ["A2 + B2", "G2"]
and a list of sympy variables, flat.
Returns composite polynomial string/expr.


#### Example
```python
from mqtools.hilbert_series.algebra.lieart import MakeItCharacter
output = MakeItCharacter(configs=None, vars_list=None)
```
**Output:**
```
*Note: The automated mock generator could not provide the specific input required to execute this function ('NoneType' object is not iterable). It has been documented without execution output.*
```

## Function `StarProduct`

**Signature:** `StarProduct(A_matrix, T_vars)`


Computes Inner[Power, T, #, Times] & /@ A
Basically, for each row in A (which is a root or a weight),
computes the product T_i^A_i.
Returns a list of these products.


#### Example
```python
from mqtools.hilbert_series.algebra.lieart import StarProduct
output = StarProduct(A_matrix=None, T_vars=None)
```
**Output:**
```
*Note: The automated mock generator could not provide the specific input required to execute this function ('NoneType' object is not iterable). It has been documented without execution output.*
```

## Function `TFRep`

**Signature:** `TFRep(G, dynkin, x_vars)`

#### Example
```python
from mqtools.hilbert_series.algebra.lieart import TFRep
output = TFRep(G=None, dynkin=None, x_vars=None)
```
**Output:**
```
*Note: The automated mock generator could not provide the specific input required to execute this function ('NoneType' object is not iterable). It has been documented without execution output.*
```

## Function `dim_of`

**Signature:** `dim_of(algebra_name: str) -> int`

#### Example
```python
from mqtools.hilbert_series.algebra.lieart import dim_of
output = dim_of(algebra_name='A3')
```
**Output:**
```
15
```

## Function `find_lie_algebras_by_dimension`

**Signature:** `find_lie_algebras_by_dimension(d: int, r: int = None, include_u1: bool = False)`

#### Example
```python
from mqtools.hilbert_series.algebra.lieart import find_lie_algebras_by_dimension
output = find_lie_algebras_by_dimension(d=1, r=1, include_u1=False)
```
**Output:**
```
[]
```

## Function `parse_algebra`

**Signature:** `parse_algebra(alg_str)`

E.g. A2 -> RootSpace("A2")

#### Example
```python
from mqtools.hilbert_series.algebra.lieart import parse_algebra
output = parse_algebra(alg_str=None)
```
**Output:**
```
*Note: The automated mock generator could not provide the specific input required to execute this function (Argument must be a string (e.g. 'A3') or a list (e.g. ['A', 3])). It has been documented without execution output.*
```

## Function `rank_of`

**Signature:** `rank_of(algebra_name: str) -> int`

#### Example
```python
from mqtools.hilbert_series.algebra.lieart import rank_of
output = rank_of(algebra_name='A3')
```
**Output:**
```
3
```
