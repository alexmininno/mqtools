# `mqtools.hilbert_series.algebra.characters`

**Required Modules:** `mqtools.hilbert_series.algebra.characters`, `sympy`

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

### `StarProduct`

Given a matrix `A_matrix` where each row corresponds to a root or weight vector $\alpha$, this function computes the monomial $\prod_i T_i^{\alpha_i}$ for each row.

**Formula:**
$$ \prod_j (T_{\text{vars}})_j^{(A_{\text{matrix}})_{ij}} $$

**Arguments:**
- `A_matrix` (`list` or `numpy.ndarray`): The matrix of exponent vectors.
- `T_vars` (`list` of `sympy.Symbol`): The list of variables $T_i$.

**Example Usage:**
```python
import sympy as sp
from mqtools.hilbert_series.algebra.characters import StarProduct

A = [[1, 0], [0, 1], [-1, 1]]
T = [sp.Symbol('t1'), sp.Symbol('t2')]
print(StarProduct(A, T))
```
**Output:**
```text
[t1, t2, t2/t1]
```

### `FugRoots`

Evaluates the sum over all non-zero roots $\alpha \in \Phi$ of the corresponding fugacity monomials $\prod_i x_i^{\alpha_i}$. Cartan elements (which evaluate to $1$) are explicitly excluded from the summation.

**Formula:**
$$ \sum_{\alpha \in \Phi \setminus \{0\}} \prod_i x_i^{\alpha_i} $$

**Arguments:**
- `G` (`str` or `RootSpace`): The Lie algebra identifier or instance.
- `x_vars` (`list` of `sympy.Symbol`): The list of variables $x_i$.

**Example Usage:**
```python
import sympy as sp
from mqtools.hilbert_series.algebra.characters import FugRoots

x = [sp.Symbol('x1'), sp.Symbol('x2')]
print(sp.expand(FugRoots("A2", x)))
```
**Output:**
```text
x1**2/x2 + x1*x2 + x1/x2**2 + x2**2/x1 + 1/(x1*x2) + x2/x1**2
```

### `FugRep`

Generates the list of weight monomials $\prod_i x_i^{w_i}$ for a representation of the Lie algebra $G$ characterized by the highest weight `dynkin`. The weights are expanded according to their multiplicities.

**Formula:**
$$ \left\{ \prod_i x_i^{w_i} \right\}_{w \in R} $$
where each weight appears according to its multiplicity $m_w$.

**Arguments:**
- `G` (`str` or `RootSpace`): The Lie algebra identifier or instance.
- `dynkin` (`list` of `int`): The Dynkin labels for the highest weight.
- `x_vars` (`list` of `sympy.Symbol`): The list of variables $x_i$.

**Example Usage:**
```python
import sympy as sp
from mqtools.hilbert_series.algebra.characters import FugRep

x = [sp.Symbol('x1'), sp.Symbol('x2')]
print([sp.expand(item) for item in FugRep("A2", [1, 0], x)])
```
**Output:**
```text
[x1, x2/x1, 1/x2]
```

### `TFRep`

Computes the character $\chi_R$ of the representation $R$ of the Lie algebra $G$ characterized by the highest weight `dynkin`. If no variables are provided, generic variables $z_i$ are generated.

**Formula:**
$$ \chi_R(z) = \sum_{w \in R} m_w \prod_i z_i^{w_i} $$

**Arguments:**
- `G` (`str` or `RootSpace`): The Lie algebra identifier or instance.
- `dynkin` (`list` of `int`): The Dynkin labels for the highest weight.
- `vars` (`list` of `sympy.Symbol`, optional): The list of variables $z_i$.

**Example Usage:**
```python
import sympy as sp
from mqtools.hilbert_series.algebra.characters import TFRep

x = [sp.Symbol('x1'), sp.Symbol('x2')]
print(sp.expand(TFRep("A2", [1, 0], x)))
```
**Output:**
```text
x1 + 1/x2 + x2/x1
```

### `GetAdjointChar`

Computes the character of the adjoint representation for the specified Lie algebra `alg_str`. It evaluates the sum over all roots and includes the Cartan elements by adding the rank of the algebra.

**Formula:**
$$ \chi_{\text{adj}}(x) = \text{rank}(G) + \sum_{\alpha \in \Phi \setminus \{0\}} \prod_i x_i^{\alpha_i} $$

**Arguments:**
- `alg_str` (`str`): The Lie algebra string identifier.
- `x_vars` (`list` of `sympy.Symbol`): The list of variables $x_i$.

**Example Usage:**
```python
import sympy as sp
from mqtools.hilbert_series.algebra.characters import GetAdjointChar

x = [sp.Symbol('x1'), sp.Symbol('x2')]
print(sp.expand(GetAdjointChar("A2", x)))
```
**Output:**
```text
x1**2/x2 + x1*x2 + x1/x2**2 + 2 + x2**2/x1 + 1/(x1*x2) + x2/x1**2
```

### `MakeItCharacter`

Evaluates the composite adjoint character for a list of algebra configurations (e.g., `["A2 + B2"]`). It partitions the flattened list `vars_list` according to the rank of each component algebra and sums the individual adjoint characters.

**Formula:**
$$ \sum_{a} \chi_{\text{adj}, a}(v^{(a)}) $$
where $v^{(a)}$ represents the subset of variables allocated to the $a$-th algebra component.

**Arguments:**
- `configs` (`list` of `str`): The algebra configuration strings.
- `vars_list` (`list` of `sympy.Symbol`): The flattened list of variables.

**Example Usage:**
```python
import sympy as sp
from mqtools.hilbert_series.algebra.characters import MakeItCharacter

vars_list = [sp.Symbol('v1'), sp.Symbol('v2'), sp.Symbol('v3')]
print([sp.expand(item) for item in MakeItCharacter(["A2 + U1"], vars_list)])
```
**Output:**
```text
[v1**2/v2 + v1*v2 + v1/v2**2 + 3 + v2**2/v1 + 1/(v1*v2) + v2/v1**2]
```

### `IdentifyAndMap`

Identifies the Lie algebra corresponding to the character polynomial `poly` and computes the Weyl mapping from `vars_source` to `vars_target`. It determines the dimension by evaluating the character at $1$, determines candidate algebras, and attempts to find a matching simple root basis.

**Formula:**
$$ \chi(x)\Big|_{x=1} = \dim(R) $$
followed by the identification of the permutation matrix matching $\text{vars}_{\text{source}}$ to $\text{vars}_{\text{target}}$.

**Arguments:**
- `poly` (`sympy.Expr`): The character polynomial.
- `vars_source` (`list` of `sympy.Symbol`): The source variables.
- `vars_target` (`list` of `sympy.Symbol`): The target variables.

**Example Usage:**
```python
import sympy as sp
from mqtools.hilbert_series.algebra.characters import IdentifyAndMap, GetAdjointChar

x = [sp.Symbol('x1'), sp.Symbol('x2')]
y_vars = [sp.Symbol('y1'), sp.Symbol('y2')]
poly_src = GetAdjointChar("A2", x)
print(IdentifyAndMap(poly_src, x, y_vars))
```
**Output:**
```text
Input Source Rank (found): 2 | Init Target Rank: 2 | Dimension: 8
Testing configurations for rank 3...
Testing configurations for rank 2...
  -> Testing config: A2
Match Found with A2!
{'config': 'A2', 'mapping': {x1: y1, x2: y2}}
```

### `monomial_coefficient`

Extracts the coefficient of the specified monomial from the polynomial expression `expr`.

**Formula:**
Extracts the coefficient of $\prod_i \text{vars}_i^{\text{exponents}_i}$.

**Arguments:**
- `expr` (`sympy.Expr`): The polynomial expression.
- `vars` (`list` of `sympy.Symbol`): The list of variables.
- `exponents` (`list` of `int`): The target exponents for each variable.

**Example Usage:**
```python
import sympy as sp
from mqtools.hilbert_series.algebra.characters import monomial_coefficient

x = [sp.Symbol('x1'), sp.Symbol('x2')]
expr = 3 * x[0]**2 * x[1] + 5 * x[0] * x[1]**2
print(monomial_coefficient(expr, x, [2, 1]))
```
**Output:**
```text
3
```

### `highest_weights_from`

Identifies the highest weights of the character polynomial `expr` for the specified `algebra`. It extracts all weight vectors and determines the maximal elements under the partial ordering induced by the simple roots.

**Formula:**
Extracts $w$ such that $w \ge w'$ for all weights $w'$ in the support of the character polynomial.

**Arguments:**
- `expr` (`sympy.Expr`): The character polynomial.
- `vars` (`list` of `sympy.Symbol`): The list of variables.
- `algebra` (`str` or `RootSpace`): The Lie algebra identifier. Default is `"A"`.

**Example Usage:**
```python
import sympy as sp
from mqtools.hilbert_series.algebra.characters import highest_weights_from, GetAdjointChar

x = [sp.Symbol('x1'), sp.Symbol('x2')]
char_adj = GetAdjointChar("A2", x)
print(highest_weights_from(char_adj, x, "A2"))
```
**Output:**
```text
[(1, 1)]
```

### `character_decomposition`

Decomposes a polynomial `expr` into a sum of irreducible characters of the specified `algebra`. It iteratively identifies highest weights, extracts their coefficients, and subtracts the corresponding irreducible characters.

**Formula:**
$$ \chi(x) = \sum_{R} m_R \chi_R(x) $$
Returns a dictionary mapping the highest weight of $R$ to its multiplicity $m_R$.

**Arguments:**
- `expr` (`sympy.Expr`): The character polynomial.
- `vars` (`list` of `sympy.Symbol`): The list of variables.
- `algebra` (`str` or `RootSpace`): The Lie algebra identifier. Default is `"A"`.
- `max_iter` (`int`): Maximum decomposition iterations. Default is `30`.

**Example Usage:**
```python
import sympy as sp
from mqtools.hilbert_series.algebra.characters import character_decomposition, TFRep

x = [sp.Symbol('x1'), sp.Symbol('x2')]
expr2 = TFRep("A2", [1, 0], x) * TFRep("A2", [0, 1], x)
print(character_decomposition(expr2, x, "A2"))
```
**Output:**
```text
{(1, 1): 1, (0, 0): 1}
```

### `higgs_bifundamental_character`

Evaluates the character lists for the representations of $U$ and $V$. For a bifundamental hypermultiplet, the full character would sum to $\chi_U \chi_{\bar{V}} + \chi_{\bar{U}} \chi_V$, but this function exposes the individual character lists for further manipulation.

**Formula:**
Evaluates and returns $\chi_U$ and $\chi_V$.

**Arguments:**
- `u_rep_str` (`str`): The Lie algebra string for $U$.
- `u_dynkin` (`list` of `int`): The Dynkin labels for $U$.
- `v_rep_str` (`str`): The Lie algebra string for $V$.
- `v_dynkin` (`list` of `int`): The Dynkin labels for $V$.
- `x_vars_u` (`list` of `sympy.Symbol`): The variables for $U$.
- `x_vars_v` (`list` of `sympy.Symbol`): The variables for $V$.

**Example Usage:**
```python
import sympy as sp
from mqtools.hilbert_series.algebra.characters import higgs_bifundamental_character

x = [sp.Symbol('x1'), sp.Symbol('x2')]
y = [sp.Symbol('y1')]
char_u, char_v = higgs_bifundamental_character("A2", [1, 0], "A1", [1], x, y)
print("char_u:", [sp.expand(item) for item in char_u])
print("char_v:", [sp.expand(item) for item in char_v])
```
**Output:**
```text
char_u: [x1, x2/x1, 1/x2]
char_v: [y1, 1/y1]
```

### `FindWeylMapping`

Determines the variable transformation from `vars_src` to `vars_tgt` that maps the character polynomial `poly_src` to `poly_tgt`. It extracts the exponent matrices for both polynomials and reconstructs the corresponding simple root bases to identify the permutation matrix.

**Formula:**
Finds a mapping $M$ such that $\chi(x_1, \dots, x_n) = \chi(y_{M(1)}, \dots, y_{M(n)})$.

**Arguments:**
- `poly_src` (`sympy.Expr`): The source character polynomial.
- `vars_src` (`list` of `sympy.Symbol`): The source variables.
- `poly_tgt` (`sympy.Expr`): The target character polynomial.
- `vars_tgt` (`list` of `sympy.Symbol`): The target variables.

**Example Usage:**
```python
import sympy as sp
from mqtools.hilbert_series.algebra.characters import FindWeylMapping, GetAdjointChar

x = [sp.Symbol('x1'), sp.Symbol('x2')]
y_vars = [sp.Symbol('y1'), sp.Symbol('y2')]
poly_src = GetAdjointChar("A2", x)
poly_tgt = GetAdjointChar("A2", y_vars)
print(FindWeylMapping(poly_src, x, poly_tgt, y_vars))
```
**Output:**
```text
{x1: y1, x2: y2}
```

### `haar_measure`

Returns the Haar measure and the variables for the specified group. Implementation matches LieART positive roots mapping.

**Formula:**
$$ \prod_{\alpha \in \Phi^+} \left(1 - \prod_i z_i^{\alpha_i}\right) $$
Constructs the SymPy product over positive roots.

**Arguments:**
- `group_type` (`str`): The Lie group identifier (e.g., `"U"`, `"SU"`, `"USp"`, `"SO"`).
- `rank` (`int`): The rank of the group.
- `epsilon` (`int`, optional): Topology paramenter used primarily for distinguishing $B_r$ and $D_r$ families for SO groups (e.g., epsilon=1 corresponds to $B$, epsilon=-1 corresponds to $D$). Default is 0.
- `vars_prefix` (`str`, optional): The prefix for the generated variables (default is `"z"`).

**Example Usage:**
```python
import sympy as sp
from mqtools.hilbert_series.algebra.characters import haar_measure

measure, vars = haar_measure("USp", 2, vars_prefix="z")
```
**Output:**
```text
Variables: [z_1, z_2, z_3]
Measure: z_1**3 - z_1**2*z_2**2 - z_1**2/z_2 + z_2**3 + 1 - z_2**2/z_1
```
