# Reference: SeriesResult Class

In this reference page, we document `mqtools.SeriesResult`, the main class representing graded moduli-space Hilbert series and Lie algebra character expansions in `mqtools`. Let us outline the algebraic forms that share this representation. Truncated Coulomb- and Higgs-branch computations produce Puiseux polynomials in integer or half-integer powers of the $R$-charge variable $t$, whereas closed-form Gorenstein reconstructions keep rational generating functions $P(t)/Q(t)$ with palindromic numerators. We also use the same class for plethystic logarithms and Highest Weight Generating Functions (HWGs). Every instance wraps an underlying SymPy expression together with quiver-node fugacity dictionaries and global-symmetry labels so that ring arithmetic preserves the physical branch attributes. Indexing at rational degrees expands closed rational expressions on demand around $t = 0$. One can therefore move from a refined monopole sum to its chiral-ring generator spectrum or to a Weyl character decomposition without manual type conversions between intermediate steps. Each method appears below with a reproducible example.

The standalone Hilbert-series routines and sparse polynomial classes (`PolySeries` and `ResPoly`) appear in [Hilbert Series, Plethystics & Integration](hilbert_series.md) together with [Lie Algebras, Representations & Global Groups](lie_algebras.md). For step-by-step physical derivations, see the [Hilbert Series guide](../guides/03_hilbert_series.md) and the [Plethystic Calculus guide](../guides/04_plethystics.md) as well as the [Global Symmetries & HWGs guide](../guides/10_global_symmetries_and_hwg.md).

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

`SeriesResult` represents a multi-graded power series or rational generating function ordered in ascending powers of the $R$-charge grading variable $t$, namely

$$
\mathrm{HS}(t; \mathbf{z}) = \sum_{k \ge 0} c_k(\mathbf{z})\, t^k \, ,
$$

where $k \in \frac{1}{2}\mathbb{Z}_{\ge 0}$ denotes the $\mathrm{SU}(2)_R$ spin grading of the chiral ring. Setting `double_charge=True` rescales all exponents of $t$ to doubled integer $R$-charges $2\Delta$ instead. Each coefficient $c_k(\mathbf{z}) \in \mathbb{Z}[\mathbf{z}^{\pm 1}]$ is a Laurent polynomial in the active topological or flavor fugacities $\mathbf{z} = (z_1, \dots, z_r)$, while `.node_fugacities` records which symbols belong to each quiver vertex. Closed rational expressions $P(t)/Q(t)$ remain unexpanded until a degree query or truncation requests their Taylor series around $t = 0$. Cached Weyl character multiplicities live in `.decompositions`. Instances convert into native SymPy objects through `_sympy_()` without losing symbol definitions, and other algebraic operations forward to the underlying expression while wrapping SymPy outputs so that branch attributes carry over through ring arithmetic. Both polynomial truncations and resummed Gorenstein cones can therefore be combined in one algebraic expression.

##### Parameters

- **`expr`** (`sp.Expr | Sequence[Any] | dict[str, Any] | SeriesResult | int | float`): Underlying SymPy expression, coefficient sequence `[c_0, c_1, ...]`, dictionary returned by `to_dict()`, or existing `SeriesResult`.
- **`grading_var`** (`str | sp.Symbol | None`, default `None`): Grading variable symbol or name (`t` when `None`).
- **`fugacities`** (`Sequence[sp.Symbol | str] | str | None`, default `None`): Active non-grading fugacity variables; inferred from `expr.free_symbols` excluding `grading_var` when `None`.
- **`order`** (`int | float | None`, default `None`): Truncation degree in `grading_var`.
- **`branch`** (`str | None`, default `None`): Moduli-space branch tag (`"coulomb"`, `"higgs"`, `"wreathed_coulomb"`, `"wreathed_higgs"`, or `None`).
- **`node_fugacities`** (`dict[int, tuple[sp.Symbol, ...]] | None`, default `None`): Mapping from quiver node indices to their associated topological or flavor fugacity tuples.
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
| `expr` | `sp.Expr` | Underlying SymPy polynomial, Laurent, or rational expression. |
| `grading_var` | `sp.Symbol` | Grading variable symbol $t$. |
| `fugacities` | `tuple[sp.Symbol, ...]` | Ordered tuple of non-grading topological, flavor, or highest-weight fugacity symbols. |
| `order` | `int \| float \| None` | Truncation degree $N$ in `grading_var`, or `None` when untruncated. |
| `branch` | `str \| None` | Originating moduli-space branch identifier (`"coulomb"`, `"higgs"`, etc.). |
| `node_fugacities` | `dict[int, tuple[sp.Symbol, ...]]` | Mapping `{node_id: (sym_1, ...)}` from quiver node indices to fugacity symbols (`{}` when unset). |
| `double_charge` | `bool` | `True` when `grading_var` exponents correspond to doubled $R$-charges $2\Delta$. |
| `decompositions` | `dict[int, Any] \| list \| None` | Cached character decompositions per $t$-degree populated by `decompose()`, or `None`. |
| `algebra` | `str \| None` | Standard Lie algebra string associated with the series, or `None`. |
| `slansky` | `bool` | `True` when Dynkin labels or fundamental-weight fugacities follow Slansky ordering. |
| `hs[k]` | `int \| sp.Expr` | Coefficient $c_k(\mathbf{z})$ at $t^k$ for integer, float, or `sp.Rational` degree $k$ (Taylor-expanding rational functions on demand). |
| `hs[a:b]` | `list[int \| sp.Expr]` | Dense list of integer-degree coefficients $[c_a, c_{a+1}, \dots, c_{b-1}]$. |
| `+`, `-`, `*`, `/`, `**` | `SeriesResult` | Algebraic operations with scalars, SymPy expressions, or other `SeriesResult` objects, aligning symbol names between operands. |
| `==`, `bool(hs)` | `bool` | Equivalence check (`sp.expand` / `sp.cancel` difference test) and non-zero truth value (`self.expr != 0`). |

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

## 2. Factory Classmethods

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

We construct a polynomial `SeriesResult` from an ordered coefficient sequence with `from_list()`. Entry $k$ is placed at half-integer degree $t^{k/2}$ when `double_charge=False` unless `half_steps=False` is set or the sequence length equals $N + 1$ for an integer bound $N$, whereas `double_charge=True` assigns integer powers $t^k$ at every entry.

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

Note that `from_dict()` reconstructs a `SeriesResult` from a JSON-compatible dictionary produced by `to_dict()`, reading either compact integer coefficient arrays or stored symbolic expressions together with the grading variable and branch attributes. Keyword overrides in `**kwargs` take precedence.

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

In particular, `at_degree()` multiplies the series by $t^{\text{degree}}$, shifting a $t$-independent Lie algebra character $\chi_R(\mathbf{z})$ or Laurent polynomial onto a chosen integer or rational $R$-charge power before one takes a plethystic exponential or adds graded sectors. Attached fugacity tuples remain intact.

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

Here, `coeff()` extracts one polynomial coefficient by $R$-charge degree or by a fugacity-exponent pair. Passing a single number $k$ returns `self[k]` at $t^k$, whereas passing a pair such as `("z0", m)` isolates the $z_0^m$ subseries at every degree and wraps it in a `SeriesResult` whenever $t$-dependence remains.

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

Let us inspect non-vanishing series terms through `coefficients()`. The method returns an ordered dictionary mapping each non-zero integer or half-integer exponent of $t$ up to `order` (defaulting to the stored series bound, or degree $10$ on untruncated rational functions) to its scalar or Laurent-polynomial weight. Integer scalars become Python `int` values when `as_sympy=False`, while non-integer rationals remain `sp.Rational` instances.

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

`to_list()` returns a dense coefficient vector up to `order`. Integer-graded expansions produce $N + 1$ integer-step entries $[c_0, c_1, \dots, c_N]$, whereas Puiseux series containing half-integer exponents $t^{k/2}$ produce $2N + 1$ half-step entries from $t^0$ through $t^N$ so that odd spin sectors are preserved without loss.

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

Notice that `expand()` computes the Taylor expansion of rational generating functions $P(t)/Q(t)$ and factored products around $t = 0$ up to `order`, handling half-integer Puiseux exponents through the internal substitution $t = u^2$ before recollecting terms. Omitting `order` uses `self.order` (or degree $10$).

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

We discard all terms above degree `order` with `truncate()`. Closed rational expressions are Taylor-expanded around $t = 0$ up to the requested bound (using `self.order` whenever `order` is omitted) and the new degree cap is recorded on the returned `SeriesResult`.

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

`subs()` specializes variables or subexpressions from a dictionary, an old-to-new pair, or keyword arguments such as `z0=1`, matching string names against free symbols in both plain and subscripted conventions while preserving all attached `SeriesResult` attributes. More than two positional arguments raise a `TypeError`.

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

Here, `unrefine()` sets every non-grading fugacity to $1$ when no arguments are given. Passing quiver node indices or fugacity prefixes specializes only that selected flavor subgroup to $1$ while updating `node_fugacities` on the returned series, and on character-decomposed expansions written in `chi(G,[...])` tokens each irreducible character becomes its Weyl dimension $\dim V_{\boldsymbol{\lambda}}$.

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

`collect()` regroups an uncollected sum in ascending powers of `grading_var` (defaulting to the attached grading symbol when omitted) and simplifies fractional exponents inside each fugacity coefficient so that every $t$-degree sits in clean Laurent-polynomial form. Existing branch tags stay unchanged.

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

Let us extract the single-trace chiral-ring spectrum from a graded Hilbert series $f(t; \mathbf{z})$ through the bosonic Plethystic Logarithm `pl()`, defined up to `order` by Möbius inversion as

$$
\mathrm{PL}[f](t; \mathbf{z}) = \sum_{k=1}^\infty \frac{\mu(k)}{k} \log f(t^k; \mathbf{z}^k) \, .
$$

Here, $\mu(k)$ denotes the arithmetic Möbius function. Positive terms at degree $t^k$ count minimal chiral-ring generators in their global-symmetry representations, whereas the first negative terms identify the lowest-degree algebraic relations among those generators. For a complete intersection, `pl()` terminates at finite degree; on non-complete intersections, higher alternating terms encode syzygies of arbitrarily high order. In the self-mirror theory $T[\mathrm{SU}(3)]$, we obtain $\mathrm{PL}[\mathrm{HS}(t)] = 8t - t^2 - t^3$, which reflects the $8$ adjoint $\mathfrak{su}_3$ moment-map generators subject to the quadratic and cubic Casimir constraints cutting out the nilpotent cone $\mathcal{N}(\mathfrak{sl}_3)$. A vanishing constant term ($c_0 = 0$) raises a `ValueError`. Whenever $c_0 \neq 1$, the routine normalizes $f / c_0$ before taking the logarithm and issues an [`MqtoolsWarning`](core.md#mqtools.MqtoolsWarning) unless `warn=False`.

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

We compute the bosonic Plethystic Exponential $\mathrm{PE}[\text{self}]$ up to `order` with `pe()`, generating the symmetric-algebra character $\sum_{n \ge 0} \mathrm{Sym}^n(V)\, t^n$ from a generator series vanishing at $t = 0$. Whenever `self` is a $t$-independent character $\chi_V(\mathbf{z})$ and `degree=None`, the character is placed at $t^1$ prior to exponentiation.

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

`plf()` inverts `pef()` by recovering the Grassmann-odd generator spectrum through Dirichlet inversion $\sum_{k=1}^\infty \frac{h(k)}{k} \log g(t^k; \mathbf{z}^k)$, where $h(m) = \mu(m)$ for odd $m$ while $h(2^a m) = 2^{a-1}\mu(m)$ for $a \ge 1$. A zero constant term raises a `ValueError` (and $c_0 \neq 1$ triggers normalization warnings).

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

Let us reconstruct a closed rational generating function from a truncated univariate expansion with `resum()`. Reading candidate pole degrees $d_i$ from the positive generator terms of $\mathrm{PL}[\text{self}]$, the routine searches for a denominator $\prod_i (1 - t^{d_i})^{a_i}$ with $\sum_i a_i \le \text{max\_denom\_power}$ whose numerator $P(t)$ is palindromic or anti-palindromic, as required on Gorenstein symplectic cones. If no palindromic fit terminates within the available truncation window, `None` is returned. For the Kleinian singularity $\mathbb{C}^2 / \mathbb{Z}_2$ (`1-[2]`), resummation gives $(1 + t) / (1 - t)^2$.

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

`identify_algebra()` determines the infrared global symmetry Lie algebra $\mathfrak{g}_F$ from the spin-$1$ moment-map character (at degree $1$, or degree $2$ under `double_charge=True`, after stripping decoupled spin-$1/2$ free hypermultiplets) and returns an [`AlgebraMatch`](lie_algebras.md#mqtools.AlgebraMatch) mapping quiver fugacities onto fundamental-weight coordinates $(y_1, \dots, y_r)$. Abelian factors are tracked together with semisimple roots.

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

We change the fugacity basis of a refined series with `rewrite_in_fugacities()`, accepting either an explicit substitution mapping or an [`AlgebraMatch`](lie_algebras.md#mqtools.AlgebraMatch) returned by `identify_algebra()`. Passing a Cartan--Killing label such as `"A2"` extracts the root-lattice map from the spin-$1$ adjoint character first.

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

Once the global symmetry algebra $\mathfrak{g}_F$ is known, `decompose()` expands each $t^k$ Laurent coefficient of a refined series into irreducible Weyl characters $\chi_{\boldsymbol{\lambda}}^{\mathfrak{g}_F}$. Three method aliases share the same signature above in user scripts. Whenever the series still depends on raw topological or flavor variables rather than fundamental-weight fugacities, the method first aligns the root lattice from the spin-$1$ adjoint character (or infers the target Lie algebra when omitted, raising a `ValueError` if no isomorphism succeeds). By default, each graded order is written as a linear combination of symbolic `chi(G,[...])` tokens. At the same time, `.decompositions` caches the corresponding [`RepSum`](lie_algebras.md#mqtools.RepSum) multiplicity dictionaries indexed by degree. Requesting list output returns the ordered sequence of multiplicity sums instead. Specializing a character-decomposed series to $1$ replaces every symbolic character token by its Weyl dimension $\dim V_{\boldsymbol{\lambda}}$ so that total state counts can be checked order by order.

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

Conversely, `to_hs()` inverts an HWG expansion back into a refined Weyl character series up to `order` (defaulting to the attached series degree or $10$ when omitted) by substituting the Weyl character polynomial $\chi_{[\lambda_1, \dots, \lambda_r]}(\mathbf{z})$ for each highest-weight monomial $\prod_{i=1}^r \mu_i^{\lambda_i}$. Omitting `algebra` without a cached algebra tag raises a `ValueError`.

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

We gauge a continuous or discrete symmetry acting on `self` with `integrate()`. For continuous Lie groups (such as $\mathrm{U}(1)$ or $\mathrm{SU}(N)$, as well as orthogonal and symplectic factors), the method extracts the gauge-invariant sector via Molien--Weyl Haar residue projection and includes the $\mathcal{N}=4$ vector-multiplet dressing factor whenever `vector_factor=True`. Abelian discrete products and finite non-abelian subgroups of $\mathrm{SU}(2)$ or $S_n$ are averaged over conjugacy classes instead.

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

## 7. Computer Algebra Export & Serialization

<a id="mqtools.SeriesResult.to_latex"></a>

### 7.1 `SeriesResult.to_latex`

```python
SeriesResult.to_latex(
    grading_var: str | sp.Symbol | None = None,
) -> str
```

Note that `to_latex()` formats the underlying expression as a LaTeX math string ordered in ascending powers of `grading_var`, converting numbered fugacity names into subscripted symbols while rendering character tokens in `\chi^{A_{2}}_{[1,1]}` notation. Omitting `grading_var` uses the attached grading variable.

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

`to_mathematica()` formats the underlying expression in Wolfram Language syntax ordered in ascending powers of `grading_var`, rewriting numbered fugacity symbols such as $z_0$ or $m_{1,2}$ into bracketed expressions (`z[0]` and `m[1, 2]`) ready for Mathematica evaluation. Omitting `grading_var` keeps the stored grading symbol.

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

Let us inspect how `to_dict()` builds a JSON-compatible dictionary from the series. Unrefined polynomials with non-negative integer or half-integer exponents pack compact integer arrays under `"coefficients"` (using half-steps under standard spin grading and integer steps when `double_charge=True`). Refined Laurent expansions and closed rational functions keep their symbolic `"expr"` string instead, together with active fugacity tuples and branch labels.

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

Let us export a Hilbert series or HWG in plain-text JSON form. Leaving `path=None` returns the formatted string built from `to_dict()`, whereas passing a file path writes that dictionary to disk so scan tables of rational series or Puiseux coefficients can be archived and returns the written path string.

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

For high-order multi-fugacity Laurent expansions where reparsing text expressions is slow, `to_pickle()` writes the series to a Python pickle file at `path` (applying gzip compression whenever `compress=True` or the filename ends in `.gz`). It returns the target `Path`.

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

`save()` writes the series to disk in `.mqdb` or JSON format (as well as binary pickle archives), inferring the output serializer from the file extension of `path` whenever the format keyword is omitted. We can reload the archived series with `mqtools.load()`.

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
