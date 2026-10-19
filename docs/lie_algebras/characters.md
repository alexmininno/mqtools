# `mqtools.liealgebras.characters`

**Required Modules:** `mqtools.liealgebras.characters`, `sympy`

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

### `star_product`

Given a matrix `matrix` where each row corresponds to a root or weight vector $\alpha$, this function computes the monomial $\prod_i x_i^{\alpha_i}$ for each row.

**Formula:**
$$ \prod_j (\text{fugacities})_j^{(\text{matrix})_{ij}} $$

**Arguments:**
- `matrix` (`list` or `numpy.ndarray`): The matrix or iterable of exponent vectors.
- `fugacities` (`list` of `sympy.Symbol`): The list of fugacity variables $x_i$.

**Example Usage:**
```python
import sympy as sp
from mqtools.liealgebras.characters import star_product

matrix = [[1, 0], [0, 1], [-1, 1]]
fugacities = [sp.Symbol("t1"), sp.Symbol("t2")]
print(star_product(matrix, fugacities))
```
**Output:**
```text
[t1, t2, t2/t1]
```

### `_fug_roots`

Evaluates the sum over all non-zero roots $\alpha \in \Phi$ of the corresponding fugacity monomials $\prod_i x_i^{\alpha_i}$. Cartan elements (which evaluate to $1$) are explicitly excluded from the summation. (Internal helper).

**Formula:**
$$ \sum_{\alpha \in \Phi \setminus \{0\}} \prod_i x_i^{\alpha_i} $$

**Arguments:**
- `algebra` (`str` or `RootSpace`): The Lie algebra identifier or instance.
- `fugacities` (`list` of `sympy.Symbol`): The list of fugacity variables $x_i$.
- `slansky` (`bool`, optional): Whether to use the Slansky convention. Defaults to `False`.

**Example Usage:**
```python
import sympy as sp
from mqtools.liealgebras.characters import _fug_roots

fugacities = [sp.Symbol("x1"), sp.Symbol("x2")]
print(sp.expand(_fug_roots("A2", fugacities)))
```
**Output:**
```text
x1**2/x2 + x1*x2 + x1/x2**2 + x2**2/x1 + 1/(x1*x2) + x2/x1**2
```

### `_fug_rep`

Generates the list of weight monomials $\prod_i x_i^{w_i}$ for a representation of the Lie algebra characterized by the highest weight `highest_weight`. The weights are expanded according to their multiplicities. (Internal helper).

**Formula:**
$$ \left\{ \prod_i x_i^{w_i} \right\}_{w \in R} $$
where each weight appears according to its multiplicity $m_w$.

**Arguments:**
- `algebra` (`str` or `RootSpace`): The Lie algebra identifier or instance.
- `highest_weight` (`list` of `int`): The Dynkin labels for the highest weight.
- `fugacities` (`list` of `sympy.Symbol`): The list of fugacity variables $x_i$.
- `slansky` (`bool`, optional): Whether to use the Slansky convention. Defaults to `False`.

**Example Usage:**
```python
import sympy as sp
from mqtools.liealgebras.characters import _fug_rep

fugacities = [sp.Symbol("x1"), sp.Symbol("x2")]
print([sp.expand(item) for item in _fug_rep("A2", [1, 0], fugacities)])
```
**Output:**
```text
[x1, x2/x1, 1/x2]
```

### `irrep_character`

Computes the character $\chi_R$ of the representation $R$ of the Lie algebra characterized by the highest weight `highest_weight`. If no variables are provided, generic variables $z_i$ are generated.

**Formula:**
$$ \chi_R(z) = \sum_{w \in R} m_w \prod_i z_i^{w_i} $$

**Arguments:**
- `algebra` (`str` or `RootSpace`): The Lie algebra identifier or instance.
- `highest_weight` (`list` of `int`): The Dynkin labels for the highest weight.
- `fugacities` (`list` of `sympy.Symbol`, optional): The list of fugacity variables $z_i$. Defaults to None.
- `slansky` (`bool`, optional): Whether to use the Slansky convention. Defaults to `False`.

**Example Usage:**
```python
import sympy as sp
from mqtools.liealgebras.characters import irrep_character

fugacities = [sp.Symbol("x1"), sp.Symbol("x2")]
print(sp.expand(irrep_character("A2", [1, 0], fugacities)))
```
**Output:**
```text
x1 + 1/x2 + x2/x1
```

### `adjoint_character`

Computes the character of the adjoint representation for the specified Lie algebra `algebra`. Supports simple algebras (e.g., `"A2"`) as well as composite direct sums (e.g., `"A1 + A2"`). When fugacities are omitted, standard default variables are generated.

**Formula:**
$$ \chi_{\text{adj}}(x) = \text{rank}(G) + \sum_{\alpha \in \Phi \setminus \{0\}} \prod_i x_i^{\alpha_i} $$

**Arguments:**
- `algebra` (`str`): The Lie algebra string identifier.
- `fugacities` (`list` of `sympy.Symbol`, optional): The list of fugacity variables $x_i$.
- `slansky` (`bool`, optional): Whether to use the Slansky convention. Defaults to `False`.

**Example Usage:**
```python
import sympy as sp
from mqtools.liealgebras.characters import adjoint_character

fugacities = [sp.Symbol("x1"), sp.Symbol("x2")]
print(sp.expand(adjoint_character("A2", fugacities)))
```
**Output:**
```text
x1**2/x2 + x1*x2 + x1/x2**2 + 2 + x2**2/x1 + 1/(x1*x2) + x2/x1**2
```

### `make_character`

Evaluates the composite adjoint character for a list of algebra configurations (e.g., `["A2 + B2"]`). It partitions the flattened list `vars_list` according to the rank of each component algebra and sums the individual adjoint characters. (Note: `adjoint_character` can also be called directly on composite strings like `"A2 + B2"`).

**Formula:**
$$ \sum_{a} \chi_{\text{adj}, a}(v^{(a)}) $$
where $v^{(a)}$ represents the subset of variables allocated to the $a$-th algebra component.

**Arguments:**
- `configs` (`list` of `str`): The algebra configuration strings.
- `vars_list` (`list` of `sympy.Symbol`): The flattened list of variables.

**Example Usage:**
```python
import sympy as sp
from mqtools.liealgebras.characters import make_character

vars_list = [sp.Symbol("v1"), sp.Symbol("v2"), sp.Symbol("v3")]
print([sp.expand(item) for item in make_character(["A2 + U1"], vars_list)])
```
**Output:**
```text
[v1**2/v2 + v1*v2 + v1/v2**2 + 3 + v2**2/v1 + 1/(v1*v2) + v2/v1**2]
```

### `identify_algebra`

Identifies the Lie algebra $\mathfrak{g}$ corresponding to an unrefined or refined character polynomial $\chi(z)$ and computes the coordinate isomorphism mapping the source quiver fugacities $z_i$ to simple root target fugacities $y_j$. The representation dimension is determined by the unrefined evaluation:
$$ \dim(R) = \lim_{z \to 1} \chi(z_1, \dots, z_k) $$

The identification algorithm systematically traverses four computational search depths:
1. **Depth 1 (Simple Lie algebras):** Evaluates simple Cartan types having $\mathrm{rank}(\mathfrak{g}) = k$ and $\dim(\mathfrak{g}) = \dim(R)$.
2. **Depth 2 (Direct sum decompositions):** Evaluates semisimple direct sums $\mathfrak{g} = \bigoplus_a \mathfrak{g}_a$ with $\sum_a \mathrm{rank}(\mathfrak{g}_a) = k$ and $\sum_a \dim(\mathfrak{g}_a) = \dim(R)$.
3. **Depth 3 (Subalgebra branching):** Identifies embeddings $H \subset G$ where $\mathrm{rank}(G) > k$ and $\mathrm{rank}(H) = k$ via breadth-first search over Dynkin--McKay projection matrices $P \in \mathbb{Q}^{k \times R_G}$. Characters of $H$ are evaluated by analytical substitution:
$$ x_i \mapsto \prod_{j=1}^k y_j^{P_{ji}} $$
4. **Depth 4 (Partial unrefinements):** Reconstructs unrefinements where the source polynomial depends on fewer fugacities than the flavor symmetry rank ($k < \mathrm{rank}(\mathfrak{g})$). Such reductions occur in outer-automorphism wreathed quivers and twisted Coulomb branches. For each candidate parent algebra $G$ satisfying $\dim(G) = \dim(R)$, target simple-root fugacities $y_j$ receive assignments from a monomial pool:
$$ \mathcal{P} = \{1\} \cup \bigcup_{i=1}^k \{z_i, z_i^2, z_i^{1/2}\} \cup \bigcup_{i=1}^k \{z_i^{-1}, z_i^{-2}, z_i^{-1/2}\} $$
Root-lattice quadratic and square-root powers reflect the weight conversion between simple root coordinates ($y^2$) and unitary gauge node fugacities ($z$). If $\chi(z)$ contains fractional powers with denominator 3, the pool incorporates $\{z_i^{\pm 1/3}\}$. Numerical screening under prime substitutions $\nu: z_i \mapsto p_i$ prunes the product space $\mathcal{P}^{\mathrm{rank}(G)}$ before symbolic validation:
$$ \chi_G(y_j \mapsto p_j(z)) - \chi(z) = 0 $$

Providing `nodes` (either the node count $n$ or a `Quiver` instance) physically constrains the maximal global flavor rank $\mathrm{rank}(G) \le n - 1$ (or $\le n$ when flavor nodes are present) and restricts abelian factors to at most $\mathrm{U}(1)^{n-1}$.

**Arguments:**
- `poly` (`sympy.Expr`): Character polynomial expanded in source fugacities.
- `vars_source` (`list`): Sequence of symbolic or string variables representing source fugacities.
- `vars_target` (`list`, optional): Sequence of target variables to receive the simple root coordinate basis. Defaults to `[y1, ..., yk]`.
- `depth` (`int`, optional): Search depth cutoff ($1$ to $4$). Defaults to $2$.
- `nodes` (`int` or `Quiver`, optional): Quiver node count or `Quiver` instance used to physically bound the flavor symmetry rank. Defaults to `None`.
- `allow_inverses` (`bool`, optional): If `True`, includes inverse monomials $z_i^{-1}$ into Depth 4 unrefinement pools. Defaults to `False`.
- `return_all` (`bool`, optional): If `True`, returns all matching configurations rather than terminating on the first match. Defaults to `False`.
- `verbose` (`bool`, optional): If `True`, prints diagnostic logging across search depths. Defaults to `False`.

**Returns:**
- `dict` or `list[dict]` or `str`: A dictionary containing `'config'`, `'mapping'`, `'depth'`, and optional branching or unrefinement metadata. Returns `"No match found"` (or `[]`) if unmatched.

**Example Usage:**
```python
import sympy as sp
from mqtools.liealgebras.characters import identify_algebra, make_character
from mqtools.liealgebras.branching_rules import projection_matrix

# Depth 1: Simple algebra isomorphism
z1, z2 = sp.symbols("z1 z2")
c_a2 = make_character(["A2"], [z1, z2])[0]
print(identify_algebra(c_a2, [z1, z2], depth=1))

# Depth 2: Direct sum isomorphism
z1, z2, z3 = sp.symbols("z1 z2 z3")
c_sum = make_character(["A1 + A2"], [z1, z2, z3])[0]
print(identify_algebra(c_sum, [z1, z2, z3], depth=2))

# Depth 3: Subalgebra branching embedding (C4 in E6)
P = projection_matrix("E6", "F4")
x = [sp.Symbol(f"x{i + 1}") for i in range(6)]
y = [sp.Symbol(f"y{j + 1}") for j in range(4)]
c_e6 = make_character(["E6"], x)[0]
rules = {
    x[i]: sp.Mul(*[y[j] ** int(round(P[j, i])) for j in range(4)])
    for i in range(6)
}
c_branched = sp.expand(c_e6.subs(rules))
print(identify_algebra(c_branched, y, depth=3, nodes=7))

# Depth 4: Partial unrefinement with root-lattice fractional powers (SO(4) x SO(4) in D5 wreathed quiver)
z2 = sp.Symbol("z2")
c_wreathed = 4 * z2 + 4 + 4 / z2
print(identify_algebra(c_wreathed, [z2], depth=4, allow_inverses=True))
```
**Output:**
```text
{'config': 'A2', 'mapping': {z1: 1/y1, z2: 1/y2}, 'depth': 1}
{'config': 'A1 + A2', 'mapping': {z1: 1/y1, z2: y2/y3, z3: 1/y3}, 'depth': 2}
{'config': 'C4', 'parent': 'E6', 'branching': 'E6 -> C4', 'projection_matrix': [[0, 0, 1, 0, 1, 0], [1, 0, 0, 0, 0, 1], [0, 0, 1, 2, 1, 0], [0, 1, 0, 0, 0, 0]], 'mapping': {y1: y1**2*y4/y2**2, y2: y1**4*y3**2/y2**4, y3: y1**2*y3**2/y2**3, y4: y1*y3/y2**2}, 'depth': 3}
{'config': 'D2 + D2', 'parent': 'D2 + D2', 'mapping': {y1: sqrt(z2), y2: sqrt(z2), y3: sqrt(z2), y4: sqrt(z2)}, 'depth': 4, 'unrefinement': True}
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
from mqtools.liealgebras.characters import monomial_coefficient

x = [sp.Symbol("x1"), sp.Symbol("x2")]
expr = 3 * x[0] ** 2 * x[1] + 5 * x[0] * x[1] ** 2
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
from mqtools.liealgebras.characters import (
    highest_weights_from,
    adjoint_character,
)

x = [sp.Symbol("x1"), sp.Symbol("x2")]
char_adj = adjoint_character("A2", x)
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
from mqtools.liealgebras.characters import (
    character_decomposition,
    irrep_character,
)

x = [sp.Symbol("x1"), sp.Symbol("x2")]
expr2 = irrep_character("A2", [1, 0], x) * irrep_character("A2", [0, 1], x)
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
- `u_algebra` (`str`): The Lie algebra string for $U$.
- `u_highest_weight` (`list` of `int`): The Dynkin labels for $U$.
- `v_algebra` (`str`): The Lie algebra string for $V$.
- `v_highest_weight` (`list` of `int`): The Dynkin labels for $V$.
- `x_vars_u` (`list` of `sympy.Symbol`): The variables for $U$.
- `x_vars_v` (`list` of `sympy.Symbol`): The variables for $V$.

**Example Usage:**
```python
import sympy as sp
from mqtools import higgs_bifundamental_character

x = [sp.Symbol("x1"), sp.Symbol("x2")]
y = [sp.Symbol("y1")]
char_u, char_v = higgs_bifundamental_character("A2", [1, 0], "A1", [1], x, y)
print("char_u:", [sp.expand(item) for item in char_u])
print("char_v:", [sp.expand(item) for item in char_v])
```
**Output:**
```text
char_u: [x1, x2/x1, 1/x2]
char_v: [y1, 1/y1]
```

### `find_fugacity_mapping`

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
from mqtools.liealgebras.characters import (
    find_fugacity_mapping,
    adjoint_character,
)

x = [sp.Symbol("x1"), sp.Symbol("x2")]
y_vars = [sp.Symbol("y1"), sp.Symbol("y2")]
poly_src = adjoint_character("A2", x)
poly_tgt = adjoint_character("A2", y_vars)
print(find_fugacity_mapping(poly_src, x, poly_tgt, y_vars))
```
**Output:**
```text
{x1: y1, x2: y2}
```

### `haar_measure`

Returns the Haar measure and the variables for the specified algebra. Implementation matches LieART positive roots mapping.

**Formula:**
$$ \prod_{\alpha \in \Phi^+} \left(1 - \prod_i z_i^{\alpha_i}\right) $$
Constructs the SymPy product over positive roots.

**Arguments:**
- `algebra` (`str`): The Lie algebra identifier (e.g., `"U"`, `"SU"`, `"USp"`, `"SO"`).
- `rank` (`int`): The rank of the algebra.
- `epsilon` (`int`, optional): Topology paramenter used primarily for distinguishing $B_r$ and $D_r$ families for SO algebras (e.g., epsilon=1 corresponds to $B$, epsilon=-1 corresponds to $D$). Default is 0.
- `vars_prefix` (`str`, optional): The prefix for the generated variables (default is `"z"`).

**Example Usage:**
```python
import sympy as sp
from mqtools.liealgebras.characters import haar_measure

measure, vars = haar_measure("USp", 2, vars_prefix="z")
```
**Output:**
```text
Variables: [z_1, z_2, z_3]
Measure: z_1**3 - z_1**2*z_2**2 - z_1**2/z_2 + z_2**3 + 1 - z_2**2/z_1
```
