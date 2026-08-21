# Module: `mqtools.hilbert_series.algebra.characters`

## Function `FindWeylMapping`

**Signature:** `FindWeylMapping(poly_src, vars_src, poly_tgt, vars_tgt)`


Finds an isomorphic variable mapping between two characters by aligning
their simple roots using Weyl permutations.


#### Example
```python
from mqtools.hilbert_series.algebra.characters import FindWeylMapping
output = FindWeylMapping(poly_src=sympy.Symbol('t1')**2, vars_src=[sympy.Symbol('t1'), sympy.Symbol('t2'), sympy.Symbol('t3')], poly_tgt=sympy.Symbol('t1')**2, vars_tgt=[sympy.Symbol('t1'), sympy.Symbol('t2'), sympy.Symbol('t3')])
```
**Output:**
```
'Failed: Extracted 1 and 0 simple roots instead of 3.'
```

## Function `char`

**Signature:** `char(algebra, weights, vars=None)`


Returns the character of the representation with given highest weights.
algebra: str (e.g. "A2") or RootSpace object.
weights: list of integers (Dynkin labels).
vars: list of sympy variables. If None, uses default variables.


#### Example
```python
from mqtools.hilbert_series.algebra.characters import char
output = char(algebra='A3', weights=[1, 0, 0], vars=[sympy.Symbol('t1'), sympy.Symbol('t2'), sympy.Symbol('t3')])
```
**Output:**
```
t1 + 1/t3 + t3/t2 + t2/t1
```

## Function `character_decomposition`

**Signature:** `character_decomposition(expr, vars, algebra='A', max_iter=30)`


Decomposes a polynomial into a sum of characters of the given algebra.
Returns an association (dictionary) of {weight: multiplicity}.
Matches Mathematica's CharacterDecomposition.


#### Example
```python
from mqtools.hilbert_series.algebra.characters import character_decomposition
output = character_decomposition(expr=sympy.Symbol('t1')**2, vars=[sympy.Symbol('t1'), sympy.Symbol('t2'), sympy.Symbol('t3')], algebra='A3', max_iter=30)
```
**Output:**
```
{(2, 0, 0): 1, (0, 1, 0): -1}
```

## Function `higgs_bifundamental_character`

**Signature:** `higgs_bifundamental_character(u_rep_str, u_dynkin, v_rep_str, v_dynkin, x_vars_u, x_vars_v)`


Computes \sum_a \sum_b (u_a/v_b + v_b/u_a)
using the characters FugRep.
Actually, character of Bifundamental is Character(U) * Character(V_bar)
For hypermultiplet it is T * (Char(U)Char(Vbar) + Char(Ubar)Char(V)).


#### Example
```python
from mqtools.hilbert_series.algebra.characters import higgs_bifundamental_character
output = higgs_bifundamental_character(u_rep_str=None, u_dynkin=None, v_rep_str=None, v_dynkin=None, x_vars_u=None, x_vars_v=None)
```
**Output:**
```
*Note: The automated mock generator could not provide the specific input required to execute this function ('NoneType' object is not iterable). It has been documented without execution output.*
```

## Function `highest_weights_from`

**Signature:** `highest_weights_from(expr, vars, algebra='A')`


Identifies the highest weights of a polynomial given the algebra.
Matches Mathematica's HighestWeightsFrom.


#### Example
```python
from mqtools.hilbert_series.algebra.characters import highest_weights_from
output = highest_weights_from(expr=sympy.Symbol('t1')**2, vars=[sympy.Symbol('t1'), sympy.Symbol('t2'), sympy.Symbol('t3')], algebra='A3')
```
**Output:**
```
[(2, 0, 0)]
```

## Function `monomial_coefficient`

**Signature:** `monomial_coefficient(expr, vars, exponents)`


Extracts the coefficient of the monomial product(vars[i]**exponents[i]) from expr.
Matches Mathematica's MonomialCoefficient.


#### Example
```python
from mqtools.hilbert_series.algebra.characters import monomial_coefficient
output = monomial_coefficient(expr=sympy.Symbol('t1')**2, vars=[sympy.Symbol('t1'), sympy.Symbol('t2'), sympy.Symbol('t3')], exponents=[2])
```
**Output:**
```
*Note: The automated mock generator could not provide the specific input required to execute this function (Length of variables (3) and exponents (1) do not match.). It has been documented without execution output.*
```
