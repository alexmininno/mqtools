# API Reference: SeriesResult Facade

This reference page documents `mqtools.SeriesResult`, the primary symbolic container representing graded moduli-space Hilbert series, plethystic logarithms, Lie algebra characters, and Highest Weight Generating Functions (HWGs). Every factory classmethod, coefficient extractor, fugacity transformation, plethystic operator, global-symmetry identifier, Weyl/Molien integration wrapper, and Computer Algebra System exporter is listed under its own searchable heading with a standalone executable example.

For the underlying functional evaluators and sparse polynomial engines (`PolySeries`, `ResPoly`, `hilbert_series`, `pe`, `pl`, `integrate_series`), see [Hilbert Series, Plethystics & Integration](hilbert_series.md). For quiver construction and representation-theoretic containers (`AlgebraMatch`, `RepSum`, `RootSpace`), see [Quiver Facade](quiver.md), [Lie Algebras, Representations & Global Groups](lie_algebras.md), [3. Hilbert Series & SeriesResult Workflows](../guides/03_hilbert_series.md), [4. Plethystic Calculus & Rational Resummation](../guides/04_plethystics.md), and [10. Global Symmetries, Characters & HWGs](../guides/10_global_symmetries_and_hwg.md).

---

## 1. Constructor, Attributes & Arithmetic

<a id="mqtools.SeriesResult"></a>

### `SeriesResult`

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

SymPy-interoperable wrapper representing a multi-graded power series, rational generating function, or representation-ring expansion ordered in ascending powers of the $R$-charge grading variable $t$, namely

$$
\mathrm{HS}(t; \mathbf{z}) = \sum_{k \ge 0} c_k(\mathbf{z})\, t^k \, ,
$$

where $k \in \frac{1}{2}\mathbb{Z}_{\ge 0}$ denotes the $\mathrm{SU}(2)_R$ spin grading (or doubled integer charge $2\Delta$ when `double_charge=True`) and $c_k(\mathbf{z}) \in \mathbb{Z}[\mathbf{z}^{\pm 1}]$ is a Laurent polynomial in the topological or flavor fugacities $\mathbf{z} = (z_1, \dots, z_r)$. Instances coerce into native SymPy workflows via `_sympy_()` and forward unknown symbolic methods to `self.expr` via `__getattr__`, re-wrapping `sympy.Expr` results while preserving series metadata.

#### Parameters

- **`expr`** (`sp.Expr | Sequence[Any] | dict[str, Any] | SeriesResult | int | float`): Underlying SymPy expression, dense coefficient sequence `[c_0, c_1, ...]`, serialized dictionary produced by `to_dict()`, or existing `SeriesResult`.
- **`grading_var`** (`str | sp.Symbol | None`, default `None`): Grading variable symbol or name (resolved to `t` when `None`).
- **`fugacities`** (`Sequence[sp.Symbol | str] | str | None`, default `None`): Active non-grading fugacity variables; inferred from `expr.free_symbols` excluding `grading_var` when `None`.
- **`order`** (`int | float | None`, default `None`): Truncation degree in `grading_var`.
- **`branch`** (`str | None`, default `None`): Moduli-space branch tag (`"coulomb"`, `"higgs"`, `"wreathed_coulomb"`, `"wreathed_higgs"`, or `None`).
- **`node_fugacities`** (`dict[int, tuple[sp.Symbol, ...]] | None`, default `None`): Mapping from quiver node indices to their associated topological or flavor fugacity tuples.
- **`double_charge`** (`bool`, default `False`): Whether exponents of `grading_var` record doubled $R$-charges $2\Delta$ rather than $\Delta$.
- **`decompositions`** (`list | dict | None`, default `None`): Optional cached Lie algebra character decompositions (`{degree: RepSum}`) indexed by $t$-degree.
- **`algebra`** (`str | None`, default `None`): Canonical Cartan--Killing global symmetry label (e.g., `"A2"`, `"E6 + U1"`) attached to the series.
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

### Attributes, Indexing & Arithmetic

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
| `algebra` | `str \| None` | Canonical Lie algebra string associated with the series, or `None`. |
| `slansky` | `bool` | `True` when Dynkin labels or fundamental-weight fugacities follow Slansky ordering. |
| `hs[k]` | `int \| sp.Expr` | Coefficient $c_k(\mathbf{z})$ at $t^k$ for integer, float, or `sp.Rational` degree $k$ (Taylor-expanding rational functions on demand). |
| `hs[a:b]` | `list[int \| sp.Expr]` | Dense list of integer-degree coefficients $[c_a, c_{a+1}, \dots, c_{b-1}]$. |
| `+`, `-`, `*`, `/`, `**` | `SeriesResult` | Algebraic operations with scalars, SymPy expressions, or other `SeriesResult` objects, aligning symbol names across operands. |
| `==`, `bool(hs)` | `bool` | Symbolic equivalence check (`sp.expand` / `sp.cancel` difference test) and non-zero truthiness (`self.expr != 0`). |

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

### `SeriesResult.from_list`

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

Construct a polynomial `SeriesResult` from a dense sequence of expansion coefficients `[c_0, c_1, ...]`. When `double_charge=False` (matching the output convention of `hilbert_series_coulomb_branch(..., as_list=True)`), entry `k` is placed at half-integer step $t^{k/2}$ unless `half_steps=False` is set or `order` is supplied with `len(coeffs) == int(order) + 1`; when `double_charge=True`, entry `k` is placed at integer power $t^k$.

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

### `SeriesResult.from_dict`

```python
SeriesResult.from_dict(
    data: dict[str, Any],
    **kwargs: Any,
) -> SeriesResult
```

Reconstruct a `SeriesResult` from a JSON-compatible dictionary produced by `SeriesResult.to_dict()`, restoring integer `"coefficients"` arrays or symbolic `"expr"` / `"srepr"` strings together with `"order"`, `"grading_var"`, `"fugacities"`, `"node_fugacities"`, `"branch"`, `"double_charge"`, and `"algebra"` metadata. Keyword overrides in `**kwargs` take precedence over fields in `data`.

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

### `SeriesResult.at_degree`

```python
SeriesResult.at_degree(
    degree: int | float = 1,
) -> SeriesResult
```

Multiply the series by `self.grading_var ** degree`, placing a static Lie algebra character $\chi_R(\mathbf{z})$ or polynomial at a chosen integer or rational $R$-charge power $t^{\text{degree}}$ without manual symbol construction.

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

### `SeriesResult.coeff`

```python
SeriesResult.coeff(
    var_or_deg: Any,
    n: Any = None,
) -> Any
```

Extract a polynomial coefficient by $t$-degree or by `(variable, exponent)`. Passing a single numeric `k` returns `self[k]` (the coefficient of $t^k$); passing `("z0", m)` or `(m, "z0")` extracts the coefficient of $z_0^m$ across the expanded series, returning a `SeriesResult` whenever the result still depends on `self.grading_var`.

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

### `SeriesResult.coefficients`

```python
SeriesResult.coefficients(
    as_sympy: bool = False,
    order: int | float | None = None,
) -> dict[int | sp.Rational, Any]
```

Return an ordered dictionary `{degree: coeff}` mapping each non-zero integer or half-integer exponent of `self.grading_var` up to `order` (defaulting to `self.order` or `10` for rational functions) to its scalar or Laurent-polynomial coefficient. Scalar integer coefficients are cast to Python `int` when `as_sympy=False` and kept as `sp.Integer` when `as_sympy=True`, while non-integer rational scalars remain exact `sp.Rational` instances in both modes.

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

### `SeriesResult.to_list`

```python
SeriesResult.to_list(
    order: int | float | None = None,
    half_steps: bool | None = None,
) -> list[Any]
```

Return the dense list of Taylor expansion coefficients up to `order` (defaulting to `self.order` or the highest polynomial degree). Series with integer powers return `[c_0, c_1, ..., c_order]`, whereas series containing half-integer powers $t^{k/2}$ return `[c_0, c_{1/2}, c_1, ..., c_order]` of length `2 * order + 1`.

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

### `SeriesResult.expand`

```python
SeriesResult.expand(
    order: int | float | None = None,
    **kwargs: Any,
) -> SeriesResult
```

Expand products or rational denominators in `self.grading_var` and truncate terms above `order` when specified. Rational generating functions $P(t)/Q(t)$ are Taylor-expanded around $t = 0$ up to `order` (defaulting to `self.order` or `10`), supporting both integer and half-integer Puiseux exponents via the substitution $t = u^2$.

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

### `SeriesResult.truncate`

```python
SeriesResult.truncate(
    order: int | float | None = None,
) -> SeriesResult
```

Truncate the series to terms of degree at most `order` (defaulting to `self.order`) in `self.grading_var`, expanding rational expressions if needed and updating `order` on the returned `SeriesResult`.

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

### `SeriesResult.subs`

```python
SeriesResult.subs(
    *args: Any,
    **kwargs: Any,
) -> SeriesResult
```

Substitute variables or algebraic expressions using a dictionary (`hs.subs({"z0": 1})`), an `(old, new)` pair (`hs.subs("z0", 1)`), an iterable of pairs, or keyword arguments (`hs.subs(z0=2)`). String keys are matched against free symbols in `self.expr` (handling `z0` / `z_0` subscript aliases) while preserving `SeriesResult` metadata; raises `TypeError` if more than two positional arguments are passed.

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

### `SeriesResult.unrefine`

```python
SeriesResult.unrefine(
    *nodes_or_fugacities: Any,
    **subs: Any,
) -> SeriesResult
```

Set all non-grading fugacities to $1$ when called with no arguments (`hs.unrefine()`), or specialize selected quiver node indices (`int`), fugacity prefixes/names (`str`), or `sp.Symbol` objects to $1$ while pruning `node_fugacities`. On character-decomposed series containing `chi(G,[...])` symbols, `hs.unrefine()` replaces each irreducible character symbol by its Weyl dimension $\dim V_\lambda$.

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

### `SeriesResult.collect`

```python
SeriesResult.collect(
    grading_var: str | sp.Symbol | None = None,
) -> SeriesResult
```

Group an uncollected symbolic sum by ascending powers of `grading_var` (defaulting to `self.grading_var`), simplifying rational exponents on fugacity coefficients at each $t$-degree.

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

### `SeriesResult.pl`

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

Evaluate the bosonic Plethystic Logarithm $\mathrm{PL}[\text{self}]$ up to `order` (defaulting to `self.order` or `10`), isolating single-trace chiral-ring generators with positive coefficients and syzygies with negative coefficients via Möbius inversion

$$
\mathrm{PL}[f](t; \mathbf{z}) = \sum_{k=1}^\infty \frac{\mu(k)}{k} \log f(t^k; \mathbf{z}^k) \, .
$$

For $T[\mathrm{SU}(3)]$, $\mathrm{PL}[\mathrm{HS}(t)] = 8t - t^2 - t^3$ exposes the $8$ adjoint $\mathfrak{su}_3$ generators minus the quadratic and cubic Casimir relations cutting out $\mathcal{N}(\mathfrak{sl}_3)$. Raises `ValueError` if the constant term vanishes ($c_0 = 0$) and emits an [`MqtoolsWarning`](core.md#mqtools.MqtoolsWarning) when normalizing $c_0 \neq 1$ (`warn=True`, suppressible via `warn=False`).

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

### `SeriesResult.pe`

```python
SeriesResult.pe(
    order: int | float | None = None,
    variables: Any = None,
    as_list: bool = False,
    fugacities: Any = None,
    degree: int | float | None = None,
) -> SeriesResult | list
```

Evaluate the bosonic Plethystic Exponential $\mathrm{PE}[\text{self}]$ up to `order` (defaulting to `self.order` or `10`), generating the symmetric algebra character $\sum_{n \ge 0} \mathrm{Sym}^n(V)\, t^n$. When `self` is a $t$-independent character $\chi_V(\mathbf{z})$ and `degree` is omitted, `self` is placed at $t^1$ prior to exponentiation.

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

### `SeriesResult.pef`

```python
SeriesResult.pef(
    order: int | float | None = None,
    variables: Any = None,
    as_list: bool = False,
    fugacities: Any = None,
    degree: int | float | None = None,
) -> SeriesResult | list
```

Evaluate the fermionic Plethystic Exponential $\mathrm{PEF}[\text{self}] = \exp\bigl(\sum_{k=1}^\infty (-1)^{k-1} f(t^k; \mathbf{z}^k) / k\bigr)$ up to `order`, generating the graded exterior algebra $\bigoplus_{p=0}^{\dim V} \Lambda^p(V)\, t^p$ for a Grassmann-odd representation $V$. For the $3$-dimensional adjoint of $A_1$, the unrefined exterior series terminates at $(1 + t)^3 = 1 + 3t + 3t^2 + t^3$.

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

### `SeriesResult.plf`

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

Evaluate the fermionic Plethystic Logarithm $\mathrm{PLF}[\text{self}]$ (the exact inverse of `pef`), recovering the underlying Grassmann-odd generator spectrum via Dirichlet inversion $\sum_{k=1}^\infty \frac{h(k)}{k} \log g(t^k; \mathbf{z}^k)$, where $h(m) = \mu(m)$ for odd $m$ and $h(2^a m) = 2^{a-1}\mu(m)$ for $a \ge 1$. Raises `ValueError` if the constant term vanishes ($c_0 = 0$) and emits an [`MqtoolsWarning`](core.md#mqtools.MqtoolsWarning) when normalizing $c_0 \neq 1$ (`warn=True`, suppressible via `warn=False`).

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

### `SeriesResult.resum`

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

Reconstruct a closed-form palindromic (or anti-palindromic) rational generating function $P(t) / \prod_i (1 - t^{d_i})^{a_i}$ from a truncated univariate Hilbert series by reading candidate denominator pole degrees $d_i$ from the positive terms of $\mathrm{PL}[\text{self}]$, returning `None` if no palindromic numerator is found below `max_denom_power`. For the Kleinian singularity $\mathbb{C}^2 / \mathbb{Z}_2$ (`1-[2]`), resummation recovers $(1 + t) / (1 - t)^2$.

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

### `SeriesResult.identify_algebra`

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

Identify the infrared global symmetry Lie algebra $\mathfrak{g}_F$ from the spin-$1$ moment-map character (`self[1]`, or `self[2]` when `self.double_charge=True`, after factoring out any decoupled spin-$1/2$ free hypermultiplets) and construct an [`AlgebraMatch`](lie_algebras.md#mqtools.AlgebraMatch) mapping topological or flavor fugacities onto fundamental-weight fugacities $(y_1, \dots, y_r)$.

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

### `SeriesResult.rewrite_in_fugacities`

```python
SeriesResult.rewrite_in_fugacities(
    fugacity_map: Any,
    fugacities: Any = None,
    target_fugacities: Any = None,
    slansky: bool = False,
) -> SeriesResult
```

Rewrite the refined series in a new fugacity basis specified by an explicit substitution dictionary, an [`AlgebraMatch`](lie_algebras.md#mqtools.AlgebraMatch) returned by `identify_algebra()`, or a target Cartan--Killing string (such as `"A1"` or `"A2"`, for which the root isomorphism is solved from the spin-$1$ adjoint coefficient).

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

### `SeriesResult.decompose`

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

Decompose each $t^k$ coefficient of a refined series into irreducible representations of `algebra` (rewriting topological fugacities into the fundamental-weight basis first when needed; `decompose_characters`, `character_decomposition`, and `decompose_series_characters` are exact aliases). When `as_list=False`, returns a symbolic `SeriesResult` in `chi(G,[...])` symbols with `RepSum` objects stored in `self.decompositions`; raises `ValueError` if `algebra` is `None` and cannot be identified.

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

### `SeriesResult.to_hwg`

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

Convert a refined (or already character-decomposed) Hilbert series into its Highest Weight Generating Function by mapping each irreducible character $\chi_{[\lambda_1, \dots, \lambda_r]}(\mathbf{y})$ at degree $t^k$ to the highest-weight monomial $\prod_{i=1}^r \mu_i^{\lambda_i}\, t^k$ (using factor-indexed symbols `m1_1, ..., m1_r` and abelian `q1, ...` by default).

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

### `SeriesResult.to_hs`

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

Invert an HWG `SeriesResult` back into a refined character expansion up to `order` (defaulting to `self.order` or `10`) by replacing each highest-weight monomial $\prod_{i=1}^r \mu_i^{\lambda_i}$ with its Weyl character polynomial $\chi_{[\lambda_1, \dots, \lambda_r]}(\mathbf{z})$; raises `ValueError` if `algebra` is neither supplied nor stored on `self.algebra`.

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

### `SeriesResult.integrate`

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

Project `self` onto invariants of a continuous Lie group (`"U(1)"`, `"SU(2)"`, `"A2"`, `"SO(4)"`, `"USp(4)"`) via Molien--Weyl Haar residue extraction (multiplying by the $\mathcal{N}=4$ vector-multiplet / $F$-term factor when `vector_factor=True`), an abelian discrete group (`"Z2"`, `"Z2 x Z2"`), or a non-abelian finite group (`"BD2"`, `"2T"`, `"2O"`, `"2I"`, `"S3"`).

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

### `SeriesResult.to_latex`

```python
SeriesResult.to_latex(
    grading_var: str | sp.Symbol | None = None,
) -> str
```

Format `self.expr` as a LaTeX math string ordered in ascending powers of `grading_var` (defaulting to `self.grading_var`), converting numbered fugacities (`z0`, `m1_2`) into subscripted symbols (`z_{0}`, `m_{1,2}`) and character tokens `chi(A2,[1,1])` into `\chi^{A_{2}}_{[1,1]}`.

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

### `SeriesResult.to_mathematica`

```python
SeriesResult.to_mathematica(
    grading_var: str | sp.Symbol | None = None,
) -> str
```

Format `self.expr` in Wolfram Language syntax ordered in ascending powers of `grading_var` (defaulting to `self.grading_var`), converting numbered symbols (`z0`, `m1_2`) into indexed expressions (`z[0]`, `m[1, 2]`).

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

### `SeriesResult.to_dict`

```python
SeriesResult.to_dict() -> dict[str, Any]
```

Serialize `self` into a JSON-compatible dictionary. Unrefined polynomials with non-negative integer or half-integer exponents store compact integer arrays under `"coefficients"` (indexed in half-steps when `double_charge=False` and integer steps when `double_charge=True`), whereas refined Laurent series and rational functions store `"expr"` alongside active fugacity and branch metadata.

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

### `SeriesResult.to_json`

```python
SeriesResult.to_json(
    path: Any = None,
    *,
    indent: int = 2,
) -> str
```

Export `self.to_dict()` as a JSON string when `path=None`, or write the formatted JSON payload to `path` on disk and return the resolved path string.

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

### `SeriesResult.to_pickle`

```python
SeriesResult.to_pickle(
    path: Any,
    *,
    compress: bool = False,
) -> Any
```

Serialize `self` to a binary Python pickle file at `path` (using `gzip` stream compression when `compress=True` or `path` ends in `.gz`) and return the output `Path`.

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

### `SeriesResult.save`

```python
SeriesResult.save(
    path: Any,
    format: str | None = None,
    **kwargs: Any,
) -> Any
```

Persist `self` to disk in `.mqdb` (native envelope), `.json`, or `.pkl` format (inferred from the file extension of `path` when `format=None`), round-tripping losslessly via `mqtools.load()`.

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
