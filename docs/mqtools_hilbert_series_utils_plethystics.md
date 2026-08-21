# Module: `mqtools.hilbert_series.utils.plethystics`

## Class `PolySeries`


Fast power series in `t` whose coefficients are sparse multivariate
polynomials stored as dicts  ``{(exp_1, ..., exp_N): float}``.

Used internally by :func:`hilbert_series_higgs` for the Variable
Elimination (Dynamic Programming) Higgs Branch computation, but can
be used standalone for any truncated PE/PL calculation on polynomials.

Parameters
----------
coeffs : list[dict]
    ``coeffs[n]`` is the coefficient of ``t^n``.
max_order : int
    Truncation order.
max_terms : int, optional
    Memory guard: raises ``MemoryError`` if total number of monomial
    entries in *all* ``coeffs`` dicts exceeds this threshold.


### `__init__`

**Signature:** `__init__(self, coeffs, max_order, min_free_gb=0.0, max_terms=10000000)`

#### Example
```python
instance = PolySeries(coeffs=None, max_order=None, min_free_gb=None, max_terms=None)
```
**Output:**
```
<mqtools.hilbert_series.utils.plethystics.PolySeries object at 0x10850b750>
```

### `check_memory`

**Signature:** `check_memory(self)`

Raise MemoryError if actual free RAM is below min_free_gb,
or if term count exceeds the hard max_terms safety cap.

#### Example
```python
# Assumes `instance` is an object of type `PolySeries`
output = instance.check_memory()
```
**Output:**
```
Exception: '>' not supported between instances of 'NoneType' and 'int'
```

### `get_constant_term_series`

**Signature:** `get_constant_term_series(self)`

List of scalar constants (one per ``t^n``) at zero exponent.

#### Example
```python
# Assumes `instance` is an object of type `PolySeries`
output = instance.get_constant_term_series()
```
**Output:**
```
Exception: 'NoneType' object is not iterable
```

### `integrate_vars`

**Signature:** `integrate_vars(self, var_indices)`


Return a new series keeping only terms where the exponents at
*var_indices* are all zero (i.e., the constant term w.r.t. those
variables).


#### Example
```python
# Assumes `instance` is an object of type `PolySeries`
output = instance.integrate_vars(var_indices=None)
```
**Output:**
```
<mqtools.hilbert_series.utils.plethystics.PolySeries object at 0x10850b750>
```

### `prune_eps`

**Signature:** `prune_eps(self, eps=1e-12)`

Drop near-zero coefficients.

#### Example
```python
# Assumes `instance` is an object of type `PolySeries`
output = instance.prune_eps(eps=None)
```
**Output:**
```
Exception: unsupported operand type(s) for +: 'NoneType' and 'int'
```

## Function `PE`

**Signature:** `PE(f, vars_or_order=None, order=10)`


Plethystic Exponential.  Works on two types of input:

**Sympy expression** (symbolic path)::

    t = sp.Symbol('t')
    PE(t + t**2, [t], order=6)  # returns Sympy polynomial

**PolySeries** (fast numerical path)::

    ps = PolySeries(...)         # pre-built series in the t variable
    PE(ps, order=6, num_vars=2)  # returns a new PolySeries

For the Sympy path ``vars_or_order`` should be a list/tuple of variables
(or a single variable).  For the PolySeries path pass the keyword
``num_vars`` instead (or let it be inferred from the series).

PE[f(t)] = exp( sum_{k>=1} f(t^k) / k )


#### Example
```python
from mqtools.hilbert_series.utils.plethystics import PE
output = PE(f=sympy.Symbol('x')*sympy.Symbol('t') + sympy.Symbol('t')/sympy.Symbol('x'), vars_or_order=[sympy.Symbol('t1'), sympy.Symbol('t2'), sympy.Symbol('t3')], order=2)
```
**Output:**
```
1
```

## Function `PEF`

**Signature:** `PEF(f, vars_or_order=None, order=10)`


Fermionic Plethystic Exponential.

PEF[f(t)] = exp( sum_{k>=1} (-1)^(k+1) f(t^k) / k )

Accepts either a **Sympy expression** (pass ``vars``) or a **PolySeries**.


#### Example
```python
from mqtools.hilbert_series.utils.plethystics import PEF
output = PEF(f=sympy.Symbol('x')*sympy.Symbol('t') + sympy.Symbol('t')/sympy.Symbol('x'), vars_or_order=[sympy.Symbol('t1'), sympy.Symbol('t2'), sympy.Symbol('t3')], order=2)
```
**Output:**
```
1
```

## Function `PL`

**Signature:** `PL(f, vars_or_order=None, order=10)`


Plethystic Logarithm — inverse of :func:`PE`.

PL[f(t)] = sum_{k>=1} mu(k)/k * log(f(t^k))

Accepts either a **Sympy expression** (pass ``vars``) or a
**PolySeries** with constant term 1 (pass ``order`` only).


#### Example
```python
from mqtools.hilbert_series.utils.plethystics import PL
output = PL(f=sympy.Symbol('x')*sympy.Symbol('t') + sympy.Symbol('t')/sympy.Symbol('x'), vars_or_order=[sympy.Symbol('t1'), sympy.Symbol('t2'), sympy.Symbol('t3')], order=2)
```
**Output:**
```
*Note: The automated mock generator could not provide the specific input required to execute this function (HS list must start with 1 (the constant term), got t*x + t/x.). It has been documented without execution output.*
```

## Function `PLF`

**Signature:** `PLF(f, vars_or_order=None, order=10)`


Fermionic Plethystic Logarithm — inverse of :func:`PEF`.

PLF[f(t)] = sum_{k>=1} mu(k) * (-1)^(k+1) / k * log(f(t^k))

Accepts either a **Sympy expression** (pass ``vars``) or a **PolySeries**.


#### Example
```python
from mqtools.hilbert_series.utils.plethystics import PLF
output = PLF(f=sympy.Symbol('x')*sympy.Symbol('t') + sympy.Symbol('t')/sympy.Symbol('x'), vars_or_order=[sympy.Symbol('t1'), sympy.Symbol('t2'), sympy.Symbol('t3')], order=2)
```
**Output:**
```
0
```

## Function `fermionic_exponential_list`

**Signature:** `fermionic_exponential_list(hs_list)`

#### Example
```python
from mqtools.hilbert_series.utils.plethystics import fermionic_exponential_list
output = fermionic_exponential_list(hs_list=None)
```
**Output:**
```
*Note: The automated mock generator could not provide the specific input required to execute this function (object of type 'NoneType' has no len()). It has been documented without execution output.*
```

## Function `fermionic_logarithm_list`

**Signature:** `fermionic_logarithm_list(hs_list)`

#### Example
```python
from mqtools.hilbert_series.utils.plethystics import fermionic_logarithm_list
output = fermionic_logarithm_list(hs_list=None)
```
**Output:**
```
*Note: The automated mock generator could not provide the specific input required to execute this function (object of type 'NoneType' has no len()). It has been documented without execution output.*
```

## Function `plethystic_exponential_list`

**Signature:** `plethystic_exponential_list(hs_list)`

#### Example
```python
from mqtools.hilbert_series.utils.plethystics import plethystic_exponential_list
output = plethystic_exponential_list(hs_list=None)
```
**Output:**
```
*Note: The automated mock generator could not provide the specific input required to execute this function (object of type 'NoneType' has no len()). It has been documented without execution output.*
```

## Function `plethystic_logarithm_list`

**Signature:** `plethystic_logarithm_list(hs_list)`


Computes the Plethystic Logarithm directly from a list of coefficients.

Given the Hilbert Series HS(t) = 1 + sum_{n=1}^N a_n t^{n/2},
computes the PL coefficients PL(t) = sum_{n=1}^N b_n t^{n/2}.

Args:
    hs_list: A list of length N+1 where hs_list[k] is the coeff of t^{k/2}.
             Must have hs_list[0] == 1.
             
Returns:
    List of length N+1 where the k-th entry is the PL coeff of t^{k/2}.


#### Example
```python
from mqtools.hilbert_series.utils.plethystics import plethystic_logarithm_list
output = plethystic_logarithm_list(hs_list=None)
```
**Output:**
```
*Note: The automated mock generator could not provide the specific input required to execute this function (HS list is empty.). It has been documented without execution output.*
```
