# Module: `mqtools.hilbert_series.branches.higgs`

## Class `ResPoly`


Utility class to manage polynomials in character parameters for Higgs Branch Hilbert Series.


### `__init__`

**Signature:** `__init__(self, data_dict, actual_vars)`

#### Example
```python
instance = ResPoly(data_dict={(0,): 1.0}, actual_vars=[sympy.Symbol('t1'), sympy.Symbol('t2'), sympy.Symbol('t3')])
```
**Output:**
```
<mqtools.hilbert_series.branches.higgs.ResPoly object at 0x1083196a0>
```

### `get_constant_term`

**Signature:** `get_constant_term(self)`

#### Example
```python
# Assumes `instance` is an object of type `ResPoly`
output = instance.get_constant_term()
```
**Output:**
```
0.0
```

### `to_sympy`

**Signature:** `to_sympy(self)`

#### Example
```python
# Assumes `instance` is an object of type `ResPoly`
output = instance.to_sympy()
```
**Output:**
```
Exception: tuple index out of range
```

## Function `get_su_dynkin`

**Signature:** `get_su_dynkin(rep_type, rank)`

#### Example
```python
from mqtools.hilbert_series.branches.higgs import get_su_dynkin
output = get_su_dynkin(rep_type='fundamental', rank=2)
```
**Output:**
```
[1, 0]
```

## Function `hilbert_series_higgs`

**Signature:** `hilbert_series_higgs(quiver, order=10, mem_limit=0.0, max_terms=10000000, gauge_groups=None, refined=True, as_list=False, verbose=False)`


High-performance Higgs Branch Hilbert Series computation using Dynamic Programming (Variable Elimination).

This function computes the Higgs Branch Hilbert series of a given quiver theory by performing 
a plethystic exponential of the hypermultiplet operators, minus the vector multiplet operators, 
and integrating out the gauge groups using Haar measures.

The integration is performed sequentially node-by-node (variable elimination), which dramatically 
reduces the computational complexity compared to computing the full integrand first.

Args:
    quiver (Quiver): The quiver diagram object.
    order (int): The maximum order of the t expansion. Defaults to 10.
    mem_limit (float): Minimum free memory required to continue computation, in GB. Defaults to 0.0.
    max_terms (int): Maximum number of terms allowed in PolySeries structures to prevent memory exhaustion. Defaults to 10_000_000.
    gauge_groups (dict or str, optional): Dictionary mapping node indices to 'U', 'SU', 'USp', or 'SO'. Defaults to 'U' for all nodes.
    refined (bool): If True, retains global symmetry fugacities (flavor parameters). If False, evaluates them to 1. Defaults to True.
    as_list (bool): If True, returns a list of coefficients per t^n. Defaults to False.
    verbose (bool): If True, logs progress. Defaults to False.
    
Returns:
    sympy.Expr or List: The Higgs Branch Hilbert series, either as a sympy expression or a list of coefficients.


#### Example
```python
from mqtools.hilbert_series.branches.higgs import hilbert_series_higgs
output = hilbert_series_higgs(quiver=Quiver(node_list=[3, 2, 1, 2, 1, 2, 1], edges_list=[(0,1), (1,2), (0,3), (3,4), (0,5), (5,6)]), order=2, mem_limit=0.0, max_terms=None, gauge_groups=None, refined=False, as_list=False, verbose=False)
```
**Output:**
```
*Note: The automated mock generator could not provide the specific input required to execute this function ('>' not supported between instances of 'NoneType' and 'int'). It has been documented without execution output.*
```
