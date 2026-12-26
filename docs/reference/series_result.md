# Reference: SeriesResult Class

In this reference, we document `mqtools.SeriesResult`, which represents Hilbert series of $3\text{d}\ \mathcal{N}=4$ moduli spaces and Lie algebra characters in `mqtools`. Truncated Coulomb- and Higgs-branch computations produce polynomials in integer or half-integer powers of the $R$-charge fugacity $t$. Two $R$-charge conventions are supported. Operators carry weights $t^\Delta$ by default, whereas `double_charge=True` substitutes $t \mapsto t^2$ to weight them by integer spin $t^{2\Delta}$ without changing the truncation bound $\Delta \le N$. Since $3\text{d}\ \mathcal{N}=4$ Coulomb and Higgs branches are symplectic singularities and hence Gorenstein cones, unrefined series also admit rational forms $P(t)/\prod_a (1 - t^{d_a})$ with palindromic numerator $t^{\deg P} P(t^{-1}) = P(t)$. Plethystic logarithms and Highest Weight Generating Functions (HWGs) are stored in the same class. Each object records a SymPy expression together with node-indexed fugacities and symmetry labels, while indexing a rational expression at degree $k$ expands it around $t = 0$. One can therefore pass from a refined monopole sum to chiral-ring generators or Weyl characters without manual type conversions.

The top-level Hilbert-series routines and sparse polynomial classes (`PolySeries` and `ResPoly`) are documented in [Hilbert Series, Plethystics & Integration](hilbert_series.md) and [Lie Algebras, Representations & Global Groups](lie_algebras.md). For derivations and worked examples, see [Hilbert Series](../guides/03_hilbert_series.md) and [Plethystic Calculus](../guides/04_plethystics.md) together with [Global Symmetries & HWGs](../guides/10_global_symmetries_and_hwg.md).

---

## 1. Constructor, Attributes & Arithmetic

<a id="mqtools.SeriesResult"></a>

### 1.1 `SeriesResult`

```python
class mqtools.SeriesResult(
    expr: Any,
    grading_var: str | sp.Symbol | None = None,
    fugacities: Any = None,
    order: int | float | None = None,
    branch: str | None = None,
    node_fugacities: dict[int, tuple[sp.Symbol, ...]] | None = None,
    double_charge: bool | None = None,
    decompositions: list | dict | None = None,
    algebra: str | None = None,
    slansky: bool = False,
) -> None
```

`SeriesResult` represents a multi-graded power series or rational generating function ordered in ascending powers of the $R$-charge variable $t$, namely

$$
\mathrm{HS}(t; \mathbf{z}) = \sum_{k \ge 0} c_k(\mathbf{z})\, t^k \, ,
$$

where $k \in \frac{1}{2}\mathbb{Z}_{\ge 0}$ denotes the $\mathrm{SU}(2)_{C/H}$ R-charge of operators in the chiral ring. Setting `double_charge=True` substitutes $t \mapsto t^2$ so that exponents record integer spins $2\Delta$ instead. Each coefficient $c_k(\mathbf{z}) \in \mathbb{Z}[\mathbf{z}^{\pm 1}]$ is a Laurent polynomial in the topological or flavor fugacities $\mathbf{z} = (z_1, \dots, z_r)$, while `.node_fugacities` records which symbols belong to each quiver vertex. Rational generating functions $P(t)/Q(t)$ remain in closed form until an index query or truncation expands their Taylor series around $t = 0$. Weyl character multiplicities are cached in `.decompositions`. Since `_sympy_()` returns the SymPy expression `.expr` while arithmetic operators preserve branch and fugacity attributes, truncated series and rational Gorenstein functions can be combined in ring expressions.

##### Parameters

- **`expr`** (`sp.Expr | Sequence[Any] | dict[str, Any] | SeriesResult | int | float`): SymPy expression, coefficient sequence `[c_0, c_1, ...]`, dictionary returned by `to_dict()`, or existing `SeriesResult`.
- **`grading_var`** (`str | sp.Symbol | None`, default `None`): Grading variable symbol or name (`t` when `None`).
- **`fugacities`** (`Sequence[sp.Symbol | str] | str | None`, default `None`): Non-grading fugacity symbols; inferred from `expr.free_symbols` excluding `grading_var` when `None`.
- **`order`** (`int | float | None`, default `None`): Truncation degree in `grading_var`.
- **`branch`** (`str | None`, default `None`): Moduli-space branch label (`"coulomb"`, `"higgs"`, `"wreathed_coulomb"`, `"wreathed_higgs"`, or `None`).
- **`node_fugacities`** (`dict[int, tuple[sp.Symbol, ...]] | None`, default `None`): Mapping from quiver node indices to their topological or flavor fugacity tuples.
- **`double_charge`** (`bool`, default `False`): Whether exponents of `grading_var` record doubled $R$-charges $2\Delta$ rather than $\Delta$.
- **`decompositions`** (`list | dict | None`, default `None`): Cached Lie algebra character decompositions (`{degree: RepSum}`) indexed by $t$-degree.
- **`algebra`** (`str | None`, default `None`): Standard Cartan--Killing global symmetry label (e.g., `"A2"`, `"E6 + U1"`) attached to the series.
- **`slansky`** (`bool`, default `False`): Whether Dynkin weight labels or fundamental-weight fugacities follow Slansky ordering rather than Bourbaki ordering.

```python
import mqtools as mq


t, z = mq.symbols("t z")
hs = mq.SeriesResult(
    1 + (z + 1 + 1 / z) * t, grading_var=t, order=1, branch="coulomb"
)
print("Series:", hs)
print("Fugacities:", hs.fugacities, "| Branch:", hs.branch)
```

```text
Series: 1 + (z + 1 + 1/z)*t
Fugacities: (z,) | Branch: coulomb
```

---

### 1.2 Attributes, Indexing & Arithmetic

| Member / Operator | Type | Description |
| :--- | :--- | :--- |
| `expr` | `sp.Expr` | SymPy polynomial, Laurent series, or rational expression. |
| `grading_var` | `sp.Symbol` | Grading variable symbol $t$. |
| `fugacities` | `tuple[sp.Symbol, ...]` | Ordered tuple of topological, flavor, or highest-weight fugacity symbols. |
| `order` | `int \| float \| None` | Truncation degree $N$ in `grading_var`, or `None` when untruncated. |
| `branch` | `str \| None` | Moduli-space branch label (`"coulomb"`, `"higgs"`, `"wreathed_coulomb"`, `"wreathed_higgs"`, or `None`). |
| `node_fugacities` | `dict[int, tuple[sp.Symbol, ...]]` | Mapping `{node_id: (sym_1, ...)}` from quiver node indices to fugacity symbols (`{}` when unset). |
| `double_charge` | `bool` | `True` when `grading_var` exponents record doubled $R$-charges $2\Delta$. |
| `decompositions` | `dict[int, Any] \| list \| None` | Cached character decompositions per $t$-degree populated by `decompose()`, or `None`. |
| `algebra` | `str \| None` | Standard Lie algebra label attached to the series, or `None`. |
| `slansky` | `bool` | `True` when Dynkin labels or fundamental-weight fugacities follow Slansky ordering. |
| `hs[k]` | `int \| sp.Expr` | Coefficient $c_k(\mathbf{z})$ at $t^k$ for integer, float, or `sp.Rational` degree $k$ (expanding rational functions around $t = 0$ on demand). |
| `hs[a:b]` | `list[int \| sp.Expr]` | List of integer-degree coefficients $[c_a, c_{a+1}, \dots, c_{b-1}]$. |
| `+`, `-`, `*`, `/`, `**` | `SeriesResult` | Ring arithmetic with scalars, SymPy expressions, or other `SeriesResult` objects, matching symbol names between operands. |
| `==`, `bool(hs)` | `bool` | Algebraic equality check (`sp.expand` / `sp.cancel` difference test) and non-zero truth check (`self.expr != 0`). |

```python
import mqtools as mq


hs = mq.hilbert_series_coulomb_branch(mq.Quiver("1-[2]"), order=3, refined=True)
sq = (hs * hs).truncate(2)
print("order:", hs.order, "| node_fugs:", hs.node_fugacities)
print("hs[1]:", hs[1])
print("unrefined slice:", hs.unrefine()[0:4], "| sq[1]:", sq.unrefine()[1])
```

```text
order: 3 | node_fugs: {0: (z0,)}
hs[1]: z0 + 1 + 1/z0
unrefined slice: [1, 3, 5, 7] | sq[1]: 6
```

---

## 2. Builders and Classmethods

<a id="mqtools.SeriesResult.from_list"></a>

### 2.1 `SeriesResult.from_list`

```python
SeriesResult.from_list(
    coeffs: Sequence[Any],
    grading_var: str | sp.Symbol | None = None,
    order: int | float | None = None,
    double_charge: bool = False,
    half_steps: bool | None = None,
    **kwargs: Any,
) -> SeriesResult
```

We build a polynomial `SeriesResult` from a sequence of coefficients with `from_list()`. Entry $k$ is assigned degree $t^{k/2}$ when `double_charge=False` unless `half_steps=False` is passed or the sequence has length $N + 1$ for an integer bound $N$, whereas `double_charge=True` assigns integer powers $t^k$ at every position.

```python
import mqtools as mq


sr_half = mq.SeriesResult.from_list([1, 0, 3, 0, 5])
sr_int = mq.SeriesResult.from_list([1, 3, 5], half_steps=False)
print("half-step:", sr_half, "| order:", sr_half.order)
print("int-step: ", sr_int, "| equal:", sr_half == sr_int)
```

```text
half-step: 1 + 3*t + 5*t**2 | order: 2
int-step:  1 + 3*t + 5*t**2 | equal: True
```

---

<a id="mqtools.SeriesResult.from_dict"></a>

### 2.2 `SeriesResult.from_dict`

```python
SeriesResult.from_dict(
    data: dict[str, Any],
    **kwargs: Any,
) -> SeriesResult
```

From a dictionary produced by `to_dict()`, `from_dict()` reconstructs a `SeriesResult` by reading either integer coefficient lists or symbolic expressions together with the grading variable and branch attributes. Keyword arguments in `**kwargs` override the dictionary fields.

```python
import mqtools as mq


payload = {"coefficients": [1, 0, 8, 0, 35], "order": 2, "branch": "coulomb"}
hs = mq.SeriesResult.from_dict(payload)
print("Hydrated:", hs, "| branch:", hs.branch, "| order:", hs.order)
```

```text
Hydrated: 1 + 8*t + 35*t**2 | branch: coulomb | order: 2
```

---

## 3. Degree Shifting & Coefficient Extraction

<a id="mqtools.SeriesResult.at_degree"></a>

### 3.1 `SeriesResult.at_degree`

```python
SeriesResult.at_degree(
    degree: int | float = 1,
) -> SeriesResult
```

Multiplying the expression by $t^{\text{degree}}$, `at_degree()` places a $t$-independent Lie algebra character $\chi_R(\mathbf{z})$ or Laurent polynomial at a chosen integer or rational power of $t$ before one takes a plethystic exponential or sums graded sectors. Fugacity tuples on the series are preserved.

```python
import mqtools as mq


chi_adj = mq.adjoint_character("A2")
graded = chi_adj.at_degree(1)
print("Unrefined at t^0:", chi_adj.unrefine(), "| at t^1:", graded.unrefine())
```

```text
Unrefined at t^0: 8 | at t^1: 8*t
```

---

<a id="mqtools.SeriesResult.coeff"></a>

### 3.2 `SeriesResult.coeff`

```python
SeriesResult.coeff(
    var_or_deg: Any,
    n: Any = None,
) -> Any
```

Here, `coeff()` extracts a single coefficient by $R$-charge degree or by a fugacity-exponent pair. Passing one number $k$ returns `self[k]` at $t^k$, whereas passing a pair such as `("z0", m)` isolates the $z_0^m$ subseries over all powers of $t$ and returns a `SeriesResult` whenever $t$-dependence remains.

```python
import mqtools as mq


hs = mq.hilbert_series_coulomb_branch(mq.Quiver("1-[2]"), order=2, refined=True)
print("t^1 coeff:", hs.coeff(1))
print("z0^1 series:", hs.coeff("z0", 1))
```

```text
t^1 coeff: z0 + 1 + 1/z0
z0^1 series: t + t**2
```

---

<a id="mqtools.SeriesResult.coefficients"></a>

### 3.3 `SeriesResult.coefficients`

```python
SeriesResult.coefficients(
    as_sympy: bool = False,
    order: int | float | None = None,
) -> dict[int | sp.Rational, Any]
```

Up to `order` (using `.order` when omitted, or degree $10$ on unbounded rational functions), `coefficients()` returns an ordered dictionary from each non-zero integer or half-integer power of $t$ to its scalar or Laurent-polynomial coefficient. When `as_sympy=False`, integer scalars become Python `int` while fractions stay `sp.Rational`.

```python
import mqtools as mq


hs = mq.hilbert_series_coulomb_branch(mq.t_su(3), order=3)
print(hs.coefficients())
```

```text
{0: 1, 1: 8, 2: 35, 3: 111}
```

---

<a id="mqtools.SeriesResult.to_list"></a>

### 3.4 `SeriesResult.to_list`

```python
SeriesResult.to_list(
    order: int | float | None = None,
    half_steps: bool | None = None,
) -> list[Any]
```

`to_list()` returns a list of coefficients from $t^0$ up to `order`. Series with only integer powers of $t$ return $N + 1$ entries $[c_0, c_1, \dots, c_N]$, whereas series containing half-integer exponents $t^{k/2}$ return $2N + 1$ half-step entries so that half-integer $R$-charge sectors are kept.

```python
import mqtools as mq


t = mq.symbols("t")
rat = mq.SeriesResult((1 + t**2) / (1 - t) ** 2, order=4)
print(rat.to_list())
```

```text
[1, 2, 4, 6, 8]
```

---

## 4. Series Expansion, Substitution & Unrefinement

<a id="mqtools.SeriesResult.expand"></a>

### 4.1 `SeriesResult.expand`

```python
SeriesResult.expand(
    order: int | float | None = None,
    **kwargs: Any,
) -> SeriesResult
```

Around $t = 0$, `expand()` computes the Taylor series of rational generating functions $P(t)/Q(t)$ and factored products up to `order`, handling half-integer powers of $t$ by substituting $t = u^2$ before collecting terms. Omitting `order` uses `self.order` (or degree $10$).

```python
import mqtools as mq


t = mq.symbols("t")
rat = mq.SeriesResult((1 + t) / (1 - t) ** 3, order=3)
print("Rational:", rat)
print("Expanded:", rat.expand(order=3))
```

```text
Rational: (1 + t)/(1 - t)**3
Expanded: 1 + 4*t + 9*t**2 + 16*t**3
```

---

<a id="mqtools.SeriesResult.truncate"></a>

### 4.2 `SeriesResult.truncate`

```python
SeriesResult.truncate(
    order: int | float | None = None,
) -> SeriesResult
```

We drop all terms above degree `order` with `truncate()`. Rational expressions are expanded around $t = 0$ up to that bound (using `self.order` whenever `order` is omitted), and the new truncation order is stored on the returned `SeriesResult`.

```python
import mqtools as mq


hs = mq.hilbert_series_coulomb_branch(mq.t_su(3), order=4)
print("Truncated to t^2:", hs.truncate(2))
```

```text
Truncated to t^2: 1 + 8*t + 35*t**2
```

---

<a id="mqtools.SeriesResult.subs"></a>

### 4.3 `SeriesResult.subs`

```python
SeriesResult.subs(
    *args: Any,
    **kwargs: Any,
) -> SeriesResult
```

`subs()` substitutes variables or subexpressions from a dictionary, an `(old, new)` pair, or keyword arguments such as `z0=1`, matching string names against free symbols in both plain and subscripted notation while preserving `SeriesResult` attributes. Passing more than two positional arguments raises a `TypeError`.

```python
import mqtools as mq


hs = mq.hilbert_series_coulomb_branch(mq.Quiver("1-[2]"), order=2, refined=True)
print("Keyword subs z0=q:", hs.subs(z0="q")[1])
print("Pair subs z0=1:   ", hs.subs("z0", 1))
```

```text
Keyword subs z0=q: q + 1 + 1/q
Pair subs z0=1:    1 + 3*t + 5*t**2
```

---

<a id="mqtools.SeriesResult.unrefine"></a>

### 4.4 `SeriesResult.unrefine`

```python
SeriesResult.unrefine(
    *nodes_or_fugacities: Any,
    **subs: Any,
) -> SeriesResult
```

When called with no arguments, `unrefine()` sets every non-grading fugacity to $1$. Passing quiver node indices or fugacity prefixes sets only those symmetry fugacities to $1$ and updates `node_fugacities`, while on character-decomposed expansions written in terms of `chi(G,[...])` each irreducible character is replaced by its Weyl dimension $\dim V_{\boldsymbol{\lambda}}$.

```python
import mqtools as mq


hs = mq.hilbert_series_coulomb_branch(mq.t_su(3), order=2, refined=True)
print("Node 0 unrefined:", hs.unrefine(0)[1])
print("Fully unrefined: ", hs.unrefine())
```

```text
Node 0 unrefined: 2*z1 + 4 + 2/z1
Fully unrefined:  1 + 8*t + 35*t**2
```

---

<a id="mqtools.SeriesResult.collect"></a>

### 4.5 `SeriesResult.collect`

```python
SeriesResult.collect(
    grading_var: str | sp.Symbol | None = None,
) -> SeriesResult
```

Ordered in ascending powers of `grading_var` (or `.grading_var` when omitted), `collect()` groups terms of equal degree and simplifies fractional exponents in each fugacity coefficient. Branch and symmetry metadata stay unchanged.

```python
import mqtools as mq


t, z = mq.symbols("t z")
raw = mq.SeriesResult(t * z + 1 + t / z + t + 5 * t**2)
print(raw.collect())
```

```text
1 + (z + 1 + 1/z)*t + 5*t**2
```

---

## 5. Plethystic Calculus & Rational Resummation

<a id="mqtools.SeriesResult.pl"></a>

### 5.1 `SeriesResult.pl`

```python
SeriesResult.pl(
    order: int | float | None = None,
    variables: Any = None,
    as_list: bool = False,
    fugacities: Any = None,
    *,
    warn: bool = True,
) -> SeriesResult | list
```

From a Hilbert series $f(t; \mathbf{z})$ with $f(0; \mathbf{z}) = 1$, `pl()` computes the bosonic Plethystic Logarithm up to `order` by Möbius inversion,

$$
\mathrm{PL}[f](t; \mathbf{z}) = \sum_{k=1}^\infty \frac{\mu(k)}{k} \log f(t^k; \mathbf{z}^k) \, .
$$

Here, $\mu(k)$ denotes the Möbius function. Positive terms at degree $t^k$ count chiral-ring generators in their global-symmetry representations, whereas negative terms of lowest degree count first-order relations among those generators. The expansion terminates as a finite polynomial if and only if the moduli space is a complete intersection; otherwise alternating terms at higher degree record higher syzygies. On $T[\mathrm{SU}(3)]$, we obtain $\mathrm{PL}[\mathrm{HS}(t)] = 8t - t^2 - t^3$, corresponding to the $8$ generators of $\mathfrak{sl}_3$ subject to its quadratic and cubic Casimir relations on the nilpotent cone $\mathcal{N}(\mathfrak{sl}_3)$. A vanishing constant term ($c_0 = 0$) raises a `ValueError`. Whenever $c_0 \neq 1$, the routine normalizes $f / c_0$ before taking the logarithm and issues an [`MqtoolsWarning`](core.md#mqtools.MqtoolsWarning) unless `warn=False`.

```python
import mqtools as mq


hs = mq.hilbert_series_coulomb_branch(mq.t_su(3), order=4)
print("PL:", hs.pl())
```

```text
PL: 8*t - t**2 - t**3
```

---

<a id="mqtools.SeriesResult.pe"></a>

### 5.2 `SeriesResult.pe`

```python
SeriesResult.pe(
    order: int | float | None = None,
    variables: Any = None,
    as_list: bool = False,
    fugacities: Any = None,
    degree: int | float | None = None,
) -> SeriesResult | list
```

We compute the bosonic Plethystic Exponential $\mathrm{PE}[\text{self}] = \exp\bigl(\sum_{k=1}^\infty f(t^k; \mathbf{z}^k)/k\bigr)$ up to `order` with `pe()`, generating the symmetric-algebra character $\sum_{n \ge 0} \mathrm{Sym}^n(V)\, t^n$ from a series vanishing at $t = 0$. Whenever `self` is a $t$-independent character $\chi_V(\mathbf{z})$ and `degree=None`, the character is placed at $t^1$ before exponentiation.

```python
import mqtools as mq


chi_fund = mq.irrep_character("A1", [1])
sym_alg = chi_fund.pe(order=3, degree=1)
print("Refined PE:  ", sym_alg)
print("Unrefined PE:", sym_alg.unrefine())
```

```text
Refined PE:   1 + (z1 + 1/z1)*t + (z1**2 + 1 + z1**(-2))*t**2 + (z1**3 + z1 + 1/z1 + z1**(-3))*t**3
Unrefined PE: 1 + 2*t + 3*t**2 + 4*t**3
```

---

<a id="mqtools.SeriesResult.pef"></a>

### 5.3 `SeriesResult.pef`

```python
SeriesResult.pef(
    order: int | float | None = None,
    variables: Any = None,
    as_list: bool = False,
    fugacities: Any = None,
    degree: int | float | None = None,
) -> SeriesResult | list
```

`pef()` computes the fermionic Plethystic Exponential $\mathrm{PEF}[\text{self}] = \exp\bigl(\sum_{k=1}^\infty (-1)^{k-1} f(t^k; \mathbf{z}^k) / k\bigr)$ up to `order`, generating the graded exterior algebra $\bigoplus_{p=0}^{\dim V} \Lambda^p(V)\, t^p$ for Grassmann-odd generators in a representation $V$. For the $3$-dimensional adjoint of $A_1$, the unrefined sum gives $(1 + t)^3$.

```python
import mqtools as mq


chi_adj = mq.adjoint_character("A1")
ext_alg = chi_adj.pef(order=4, degree=1)
print("Unrefined PEF:", ext_alg.unrefine())
```

```text
Unrefined PEF: 1 + 3*t + 3*t**2 + t**3
```

---

<a id="mqtools.SeriesResult.plf"></a>

### 5.4 `SeriesResult.plf`

```python
SeriesResult.plf(
    order: int | float | None = None,
    variables: Any = None,
    as_list: bool = False,
    fugacities: Any = None,
    *,
    warn: bool = True,
) -> SeriesResult | list
```

`plf()` inverts `pef()` by recovering the spectrum of Grassmann-odd generators through Dirichlet inversion $\sum_{k=1}^\infty \frac{h(k)}{k} \log g(t^k; \mathbf{z}^k)$, where $h(m) = \mu(m)$ for odd $m$ while $h(2^a m) = 2^{a-1}\mu(m)$ for $a \ge 1$. A constant term $c_0 = 0$ raises a `ValueError` (and $c_0 \neq 1$ triggers normalization warnings).

```python
import mqtools as mq


t = mq.symbols("t")
ext = mq.SeriesResult(1 + 3 * t + 3 * t**2 + t**3, order=3)
print("PLF:", ext.plf())
```

```text
PLF: 3*t
```

---

<a id="mqtools.SeriesResult.resum"></a>

### 5.5 `SeriesResult.resum`

```python
SeriesResult.resum(
    grading_var: str | sp.Symbol | None = None,
    order: int | float | None = None,
    max_denom_power: int = 50,
    strict: bool = False,
    *,
    warn: bool = True,
) -> SeriesResult | None
```

`resum()` reconstructs a closed rational generating function $P(t)/\prod_i (1 - t^{d_i})^{a_i}$ from a univariate expansion truncated at finite order. Reading candidate denominator weights $d_i$ from the positive terms of $\mathrm{PL}[\text{self}]$ up to $\sum_i a_i \le \text{max\_denom\_power}$, the routine solves a Padé linear system for a palindromic or anti-palindromic numerator $t^{\deg P} P(t^{-1}) = \pm P(t)$, as holds on Gorenstein cones. If no palindromic fit exists within the truncation order, `None` is returned; when fewer than two trailing zero coefficients above $\deg P$ confirm termination, an [`MqtoolsWarning`](core.md#mqtools.MqtoolsWarning) is issued unless `strict=True` rejects the unconfirmed fit and returns `None`. On $\mathrm{SQED}(2) = \mathrm{U}(1) - [\mathrm{U}(2)]$ ($\mathbb{C}^2 / \mathbb{Z}_2$), resummation gives $(1 + t) / (1 - t)^2$.

```python
import mqtools as mq


hs = mq.hilbert_series_coulomb_branch(mq.Quiver("1-[2]"), order=6)
closed = hs.resum()
print("Truncated:", hs)
print("Resummed: ", closed)
```

```text
Truncated: 1 + 3*t + 5*t**2 + 7*t**3 + 9*t**4 + 11*t**5 + 13*t**6
Resummed:  (1 + t)/(1 - t)**2
```

---

## 6. Global Symmetries, Characters, HWGs & Gauging

<a id="mqtools.SeriesResult.identify_algebra"></a>

### 6.1 `SeriesResult.identify_algebra`

```python
SeriesResult.identify_algebra(
    source_fugacities: Any = None,
    target_fugacities: Any = None,
    depth: int = 3,
    nodes: Any = None,
    allow_inverses: bool = False,
    return_all: bool = False,
    verbose: bool = False,
    power: int | float | None = None,
    use_pl: bool = False,
    orthosymplectic: bool = False,
    warn: bool = True,
) -> Any
```

`identify_algebra()` determines the global symmetry Lie algebra $\mathfrak{g}_F$ from the spin-$1$ moment-map character (at $t^1$, or $t^2$ under `double_charge=True`, after subtracting any spin-$1/2$ free hypermultiplets) and returns an [`AlgebraMatch`](lie_algebras.md#mqtools.AlgebraMatch) mapping quiver fugacities onto fundamental-weight coordinates $(y_1, \dots, y_r)$. Abelian $\mathfrak{u}(1)$ factors are tracked together with semisimple summands.

```python
import mqtools as mq


hs = mq.hilbert_series_coulomb_branch(mq.t_su(3), order=2, refined=True)
match = hs.identify_algebra()
print("Algebra:", match.algebra, "| Map:", match.mapping)
```

```text
Algebra: A2 | Map: {z0: 1/(y1*y2), z1: y2**2/y1}
```

---

<a id="mqtools.SeriesResult.rewrite_in_fugacities"></a>

### 6.2 `SeriesResult.rewrite_in_fugacities`

```python
SeriesResult.rewrite_in_fugacities(
    fugacity_map: Any,
    fugacities: Any = None,
    target_fugacities: Any = None,
    slansky: bool = False,
) -> SeriesResult
```

We change the fugacity basis of a refined series with `rewrite_in_fugacities()`, accepting either a substitution dictionary or an [`AlgebraMatch`](lie_algebras.md#mqtools.AlgebraMatch) from `identify_algebra()`. Passing a Cartan--Killing label such as `"A2"` extracts the root-lattice map from the spin-$1$ adjoint character first.

```python
import mqtools as mq


hs = mq.hilbert_series_coulomb_branch(mq.Quiver("1-[2]"), order=2, refined=True)
rew = hs.rewrite_in_fugacities("A1")
print("Simple-root A1 series:", rew)
```

```text
Simple-root A1 series: 1 + (y1**2 + 1 + y1**(-2))*t + (y1**4 + y1**2 + 1 + y1**(-2) + y1**(-4))*t**2
```

---

<a id="mqtools.SeriesResult.decompose"></a>
<a id="mqtools.SeriesResult.decompose_characters"></a>
<a id="mqtools.SeriesResult.character_decomposition"></a>
<a id="mqtools.SeriesResult.decompose_series_characters"></a>

### 6.3 `SeriesResult.decompose`

```python
SeriesResult.decompose(
    algebra: str | Any = None,
    fugacities: Any = None,
    grading_var: str | sp.Symbol | None = None,
    slansky: bool = False,
    as_list: bool = False,
    order: int | float | None = None,
    max_t: int | float | None = None,
    max_order: int | float | None = None,
) -> SeriesResult | list

SeriesResult.decompose_characters(
    algebra: str | Any = None,
    fugacities: Any = None,
    grading_var: str | sp.Symbol | None = None,
    slansky: bool = False,
    as_list: bool = False,
    order: int | float | None = None,
    max_t: int | float | None = None,
    max_order: int | float | None = None,
) -> SeriesResult | list

SeriesResult.character_decomposition(
    algebra: str | Any = None,
    fugacities: Any = None,
    grading_var: str | sp.Symbol | None = None,
    slansky: bool = False,
    as_list: bool = False,
    order: int | float | None = None,
    max_t: int | float | None = None,
    max_order: int | float | None = None,
) -> SeriesResult | list

SeriesResult.decompose_series_characters(
    algebra: str | Any = None,
    fugacities: Any = None,
    grading_var: str | sp.Symbol | None = None,
    slansky: bool = False,
    as_list: bool = False,
    order: int | float | None = None,
    max_t: int | float | None = None,
    max_order: int | float | None = None,
) -> SeriesResult | list
```

Once the global symmetry algebra $\mathfrak{g}_F$ is fixed, `decompose()` (or any of its three aliases listed above) expands each $t^k$ Laurent coefficient of a refined series into irreducible Weyl characters $\chi_{\boldsymbol{\lambda}}^{\mathfrak{g}_F}$. Whenever the series still depends on raw topological or flavor variables rather than fundamental-weight fugacities, the root-lattice map is first determined from the spin-$1$ adjoint character. Omitting the target algebra infers $\mathfrak{g}_F$ from that spin-$1$ sector and raises a `ValueError` if no match succeeds. Each graded order is written by default as a linear combination of symbolic characters `chi(G,[...])`. At the same time, `.decompositions` caches the [`RepSum`](lie_algebras.md#mqtools.RepSum) multiplicity dictionaries indexed by degree. Requesting list output returns the ordered sequence of multiplicity sums instead. Setting all fugacities to $1$ on a character-decomposed series replaces every character symbol by its Weyl dimension $\dim V_{\boldsymbol{\lambda}}$ so that total operator counts can be checked order by order.

```python
import mqtools as mq


hs = mq.hilbert_series_coulomb_branch(mq.t_su(3), order=2, refined=True)
dec = hs.decompose("A2")
print("Character series:", dec)
print("Order 2 RepSum:  ", dec.decompositions[2])
```

```text
Character series: 1 + chi(A2,[1,1])*t + (chi(A2,[1,1]) + chi(A2,[2,2]))*t**2
Order 2 RepSum:   1*(2, 2) + 1*(1, 1)
```

---

<a id="mqtools.SeriesResult.to_hwg"></a>

### 6.4 `SeriesResult.to_hwg`

```python
SeriesResult.to_hwg(
    algebra: str | Any = None,
    hw_fugacities: Any = "m",
    fugacities: Any = None,
    grading_var: str | sp.Symbol | None = None,
    slansky: bool | None = None,
    order: int | float | None = None,
    max_t: int | float | None = None,
    max_order: int | float | None = None,
) -> SeriesResult
```

`to_hwg()` converts a refined or character-decomposed Hilbert series into its Highest Weight Generating Function by mapping each irreducible character $\chi_{[\lambda_1, \dots, \lambda_r]}(\mathbf{y})$ at degree $t^k$ to the highest-weight monomial $\prod_{i=1}^r \mu_i^{\lambda_i}\, t^k$ in fundamental-weight fugacities. Factor-indexed symbols `m1_1, ..., m1_r` are used by default.

```python
import mqtools as mq


hs = mq.hilbert_series_coulomb_branch(mq.t_su(3), order=3, refined=True)
hwg = hs.to_hwg("A2")
print("HWG:", hwg)
```

```text
HWG: 1 + m1_1*m1_2*t + (m1_1**2*m1_2**2 + m1_1*m1_2)*t**2 + (m1_1**3*m1_2**3 + m1_1**3 + m1_1**2*m1_2**2 + m1_2**3)*t**3
```

---

<a id="mqtools.SeriesResult.to_hs"></a>

### 6.5 `SeriesResult.to_hs`

```python
SeriesResult.to_hs(
    algebra: str | Any = None,
    hw_fugacities: Any = "m",
    fugacities: Any = None,
    grading_var: str | sp.Symbol | None = None,
    order: int | float | None = None,
    max_t: int | float | None = None,
    max_order: int | float | None = None,
    as_list: bool = False,
    slansky: bool | None = None,
) -> SeriesResult | list
```

Conversely, `to_hs()` inverts an HWG expansion back into a Weyl character series up to `order` (defaulting to the bound of the series or $10$ when omitted) by substituting the Weyl character polynomial $\chi_{[\lambda_1, \dots, \lambda_r]}(\mathbf{z})$ for each highest-weight monomial $\prod_{i=1}^r \mu_i^{\lambda_i}$. Omitting `algebra` when no algebra tag is recorded raises a `ValueError`.

```python
import mqtools as mq


hs = mq.hilbert_series_coulomb_branch(mq.Quiver("1-[2]"), order=3, refined=True)
hwg = hs.to_hwg("A1")
rec = hwg.to_hs("A1", order=3)
print("HWG:", hwg, "| Unrefined HS:", rec.unrefine())
```

```text
HWG: 1 + m1_1**2*t + m1_1**4*t**2 + m1_1**6*t**3 | Unrefined HS: 1 + 3*t + 5*t**2 + 7*t**3
```

---

<a id="mqtools.SeriesResult.integrate"></a>

### 6.6 `SeriesResult.integrate`

```python
SeriesResult.integrate(
    group: str,
    fugacities: Any = None,
    *,
    vector_factor: bool = False,
    vector_power: int | float | None = None,
    representation: str = "fundamental",
    conjugacy_classes: list[tuple[int, list[Any]]] | None = None,
    irrep_chi: list[Any] | None = None,
    grading_var: str | sp.Symbol | None = None,
    slansky: bool = False,
) -> SeriesResult
```

We gauge a continuous or discrete symmetry acting on `self` with `integrate()`. For continuous Lie groups (such as $\mathrm{U}(1)$ or $\mathrm{SU}(N)$, as well as orthogonal and symplectic groups), the method projects onto gauge-invariant operators by Molien--Weyl residue integration and includes the $\mathcal{N}=4$ vector-multiplet factor whenever `vector_factor=True`. Discrete abelian groups and finite subgroups of $\mathrm{SU}(2)$ or $S_n$ are averaged over conjugacy classes instead.

```python
import mqtools as mq


chi_bif = mq.higgs_bifundamental_character("SU(2)", "SU(2)", "z", "x")
mesons = chi_bif.pe(order=4, degree=1).integrate("SU(2)", fugacities="z")
print("SU(2)-invariant mesons:", mesons.unrefine("x"))
```

```text
SU(2)-invariant mesons: 1 + 6*t**2 + 20*t**4
```

---

<a id="mqtools.SeriesResult.convolve_free_hypers"></a>

### 6.7 `SeriesResult.convolve_free_hypers`

```python
SeriesResult.convolve_free_hypers(
    n_hypers: int,
    *,
    quotient: Any = None,
    order: int | float | None = None,
) -> SeriesResult
```

When an interacting cone $\mathcal{M}$ factorizes with a decoupled hypermultiplet sector $\mathbb{H}^H / G$, `convolve_free_hypers` multiplies `self` by [`free_hypers_hilbert_series`](hilbert_series.md#mqtools.free_hypers_hilbert_series) and truncates the product at `order` (or `self.order` when omitted), while keeping `branch`, `grading_var`, `double_charge`, and all stored fugacity mappings intact. Passing `n_hypers=0` returns `self` unchanged. On $\overline{\mathcal{O}}_{\min}(\mathfrak{sl}_3) \times (\mathbb{H}^4 / \mathbb{Z}_2)$, the spin-$1$ coefficient adds $\dim\mathfrak{su}(3) = 8$ and $\dim\mathfrak{usp}(8) = 36$ to give $44$.

##### Parameters

- **`n_hypers`** (`int`): Number $H \ge 0$ of decoupled hypermultiplets (or twisted hypermultiplets).
- **`quotient`** (`Any`, default `None`): Finite abelian quotient $G \subset \mathrm{USp}(2H)$ (`None`, integer $k \ge 1$, sequence `(k_1, ..., k_r)`, or `{"orders": ..., "charges": ...}`).
- **`order`** (`int | float | None`, default `None`): Truncation bound in `self.grading_var` overriding `self.order`.

```python
import mqtools as mq


hs_a2 = mq.hilbert_series_coulomb_branch(
    mq.affine_dynkin_quiver("A2"), order=2
)
hs_prod = hs_a2.convolve_free_hypers(4, quotient=2)
print("O_min(sl3)             :", hs_a2)
print("O_min(sl3) x (H^4/Z_2) :", hs_prod)
```

```text
O_min(sl3)             : 1 + 8*t + 27*t**2
O_min(sl3) x (H^4/Z_2) : 1 + 44*t + 645*t**2
```

---

## 7. LaTeX, Mathematica & File Export

<a id="mqtools.SeriesResult.to_latex"></a>

### 7.1 `SeriesResult.to_latex`

```python
SeriesResult.to_latex(
    grading_var: str | sp.Symbol | None = None,
) -> str
```

`to_latex()` formats `.expr` as a LaTeX math string ordered in ascending powers of `grading_var`, converting numbered fugacities into subscripted symbols and writing symbolic Weyl characters as `\chi^{A_{2}}_{[1,1]}`. Omitting `grading_var` uses `.grading_var`.

```python
import mqtools as mq


hs = mq.hilbert_series_coulomb_branch(mq.Quiver("1-[2]"), order=2, refined=True)
print(hs.to_latex())
```

```text
1 + \left(z_{0} + 1 + \frac{1}{z_{0}}\right) t + \left(z_{0}^{2} + z_{0} + 1 + \frac{1}{z_{0}} + \frac{1}{z_{0}^{2}}\right) t^{2}
```

---

<a id="mqtools.SeriesResult.to_mathematica"></a>

### 7.2 `SeriesResult.to_mathematica`

```python
SeriesResult.to_mathematica(
    grading_var: str | sp.Symbol | None = None,
) -> str
```

`to_mathematica()` formats `.expr` in Wolfram Language syntax ordered in ascending powers of `grading_var`, converting numbered fugacities such as $z_0$ or $m_{1,2}$ into bracketed expressions (`z[0]` and `m[1, 2]`) for Mathematica. Omitting `grading_var` keeps `.grading_var`.

```python
import mqtools as mq


hs = mq.hilbert_series_coulomb_branch(mq.Quiver("1-[2]"), order=2, refined=True)
print(hs.to_mathematica())
```

```text
1 + (z[0] + 1 + z[0]^(-1))*t + (z[0]^2 + z[0] + 1 + z[0]^(-1) + z[0]^(-2))*t^2
```

---

<a id="mqtools.SeriesResult.to_dict"></a>

### 7.3 `SeriesResult.to_dict`

```python
SeriesResult.to_dict() -> dict[str, Any]
```

`to_dict()` converts the series into a JSON-compatible dictionary. Unrefined polynomials with non-negative integer or half-integer exponents store integer lists under `"coefficients"` (using half-steps in $t^\Delta$ grading and integer steps when `double_charge=True`), whereas Laurent expansions with fugacities and rational functions store their symbolic `"expr"` string together with fugacity tuples and branch labels.

```python
import mqtools as mq


hs = mq.hilbert_series_coulomb_branch(mq.Quiver("1-[2]"), order=2)
print(hs.to_dict())
```

```text
{'coefficients': [1, 0, 3, 0, 5], 'order': 2, 'branch': 'coulomb'}
```

---

<a id="mqtools.SeriesResult.to_json"></a>

### 7.4 `SeriesResult.to_json`

```python
SeriesResult.to_json(
    path: Any = None,
    *,
    indent: int = 2,
) -> str
```

When `path=None`, `to_json()` formats the dictionary from `to_dict()` as a JSON string. Passing a file path writes that dictionary to disk and returns the written path string.

```python
import mqtools as mq


hs = mq.SeriesResult.from_list([1, 3, 5], double_charge=True, branch="coulomb")
print(hs.to_json(indent=None))
```

```text
{"coefficients": [1, 3, 5], "order": 2, "branch": "coulomb", "double_charge": true}
```

---

<a id="mqtools.SeriesResult.to_pickle"></a>

### 7.5 `SeriesResult.to_pickle`

```python
SeriesResult.to_pickle(
    path: Any,
    *,
    compress: bool = False,
) -> Any
```

For refined Laurent expansions at high order where reparsing symbolic strings is slow, `to_pickle()` writes the series to a pickle file at `path` (applying gzip compression whenever `compress=True` or the filename ends in `.gz`). It returns the output `Path`.

```python
from pathlib import Path
import mqtools as mq


hs = mq.hilbert_series_coulomb_branch(mq.Quiver("1-[2]"), order=3)
out = hs.to_pickle("a1_cb.pkl", compress=True)
restored = mq.read_pickle(out)
print("Saved:", Path(out).name, "| Match:", restored == hs)
```

```text
Saved: a1_cb.pkl | Match: True
```

---

<a id="mqtools.SeriesResult.save"></a>

### 7.6 `SeriesResult.save`

```python
SeriesResult.save(
    path: Any,
    format: str | None = None,
    **kwargs: Any,
) -> Any
```

`save()` writes the series to disk in `.mqdb`, JSON, or pickle format, inferring the output format from the file extension of `path` whenever `format` is omitted. Saved series can be read back with `mqtools.load()`.

```python
from pathlib import Path
import mqtools as mq


hs = mq.hilbert_series_coulomb_branch(mq.t_su(3), order=3)
out = hs.save("tsu3_cb.mqdb")
restored = mq.load(out)
print("Saved:", Path(out).name, "| Match:", restored == hs)
```

```text
Saved: tsu3_cb.mqdb | Match: True
```
