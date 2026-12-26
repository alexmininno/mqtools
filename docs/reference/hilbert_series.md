# Reference: Hilbert Series, Plethystics & Integration

We begin with the power-series classes and Hilbert-series functions for moduli spaces of 3d $\mathcal{N}=4$ quivers in `mqtools`. Two branches of vacua are treated here. On the Coulomb branch $\mathcal{M}_C(Q)$, the monopole formula sums dressed Goddard--Nuyts--Olive (GNO) magnetic fluxes over the Weyl chamber and factorizes tree-like or star-shaped quivers along cut vertices of the gauge graph. On the Higgs branch $\mathcal{M}_H(Q) = \mu_\mathbb{C}^{-1}(0) \sslash G_\mathbb{C}$, by contrast, the Molien--Weyl integral projects the hypermultiplet and $F$-term plethystic exponential onto gauge invariants over the maximal torus $T_G$. Operators carry weight $t^\Delta$ by default, while `double_charge=True` rescales $t \mapsto t^2$ to weight them by integer spin $t^{2\Delta}$. Both branches support $\mathbb{Z}_2^{\mathcal{C}}$ charge-conjugation gauging and Spin or Pin global forms, together with wreathing by diagram automorphisms $\Gamma \subseteq \mathrm{Aut}(Q)$ and $2$-cocycle anomaly checks on quivers of unitary nodes. Once a series is computed, plethystic logarithms isolate chiral-ring generators and syzygies, whereas Padé resummation reconstructs rational functions $P(t)/\prod_a (1 - t^{d_a})$ with palindromic numerators. We also document Weyl Haar kernels and Highest Weight Generating Functions (HWGs) in Sections 5 and 6.

Methods on [`SeriesResult`](series_result.md#mqtools.SeriesResult) are documented in [SeriesResult Class](series_result.md).

For derivations and worked examples, see [Hilbert Series](../guides/03_hilbert_series.md) and [Plethystic Functions](../guides/04_plethystics.md) together with [Monopole Building Blocks](../guides/05_monopole_building_blocks.md) as well as [Gauging & Weyl Integration](../guides/06_gauging_and_integration.md) and [Wreathing & Discrete Quotients](../guides/07_wreathing.md).

---

## 1. Polynomial Series & Residue Classes

<a id="mqtools.SeriesResult"></a>

### 1.1 `SeriesResult`

[`SeriesResult`](series_result.md#mqtools.SeriesResult) represents truncated and rational Hilbert series in `mqtools`, providing fugacity specialization and plethystic maps as well as character decomposition and LaTeX or Mathematica export; see [SeriesResult Class](series_result.md).

In Sections 3 through 6, we document the top-level functions acting on series or SymPy expressions.

---

<a id="mqtools.PolySeries"></a>

### 1.2 `PolySeries`

```python
class mqtools.PolySeries(
    coeffs: list[dict],
    order: int,
    min_free_gb: float = 0.0,
    max_terms: int = 10000000,
    fugacities: list[sp.Symbol] | None = None,
    max_mem_gb: float = 0.0,
) -> None
```

In Laurent fugacities $\boldsymbol{x} = (x_1, \dots, x_r)$, `PolySeries` stores a truncated power series $\sum_{n=0}^{\text{order}} c_n(\boldsymbol{x})\, t^n$, where each coefficient $c_n(\boldsymbol{x})$ maps exponent tuples $(e_1, \dots, e_r) \in \mathbb{Z}^r$ to numerical weights. At every degree, zero monomials are omitted. We use this sparse representation for torus integration by variable elimination on the Higgs branch and for Newton--Girard plethystic recurrences, raising a `MemoryError` whenever the monomial count exceeds `max_terms` or memory usage crosses `max_mem_gb`.

##### Parameters

- **`coeffs`** (`list[dict[tuple[int, ...], float | int | complex]]`): List of length `order + 1` whose `n`-th dictionary stores non-zero exponent-to-coefficient entries at $t^n$.
- **`order`** (`int`): Truncation degree in the grading variable $t$ (also read via `max_order`).
- **`min_free_gb`** (`float`, default `0.0`): Minimum free memory in gigabytes checked by `check_memory()` (`0.0` turns off this check).
- **`max_terms`** (`int`, default `10000000`): Maximum number of non-zero monomials in `coeffs` before raising `MemoryError`.
- **`fugacities`** (`list[sp.Symbol] | None`, default `None`): Ordered fugacity symbols indexing the exponent tuples.
- **`max_mem_gb`** (`float`, default `0.0`): Memory limit in gigabytes checked by `check_memory()` (`0.0` turns off this limit).

```python
import mqtools as mq


z = mq.symbols("z")
ps = mq.PolySeries(
    [{}, {(1,): 1.0, (0,): 1.0, (-1,): 1.0}, {}], order=2, fugacities=[z]
)
print("PolySeries:", ps, "| order:", ps.order)
```

```text
PolySeries: (z + 1 + 1/z)*t | order: 2
```

#### 1.2.1 Classmethods and Properties

```python
PolySeries.zero(
    order: int = 10,
    min_free_gb: float = 0.0,
    max_terms: int = 10000000,
    max_mem_gb: float = 0.0,
) -> PolySeries

PolySeries.from_scalar(
    scalar: int | float | complex,
    num_vars: int,
    order: int = 10,
    min_free_gb: float = 0.0,
    max_terms: int = 10000000,
    max_mem_gb: float = 0.0,
) -> PolySeries

PolySeries.from_sympy(
    expr: Any,
    fugacities: Any,
    t_power: int = 1,
    num_vars: int | None = None,
    order: int = 10,
    min_free_gb: float = 0.0,
    max_terms: int = 10000000,
    max_mem_gb: float = 0.0,
) -> PolySeries
```

These classmethods build a `PolySeries` without assembling exponent dictionaries by hand, while `PolySeries.max_order` returns the truncation degree `self.order`:

- **`PolySeries.zero(order=10, ...)`**: Returns the zero series truncated at degree `order`.
- **`PolySeries.from_scalar(scalar, num_vars, order=10, ...)`**: Places `scalar` at $(0, \dots, 0) \in \mathbb{Z}^{\text{num\_vars}}$ and degree $t^0$.
- **`PolySeries.from_sympy(expr, fugacities, t_power=1, ...)`**: Expands a SymPy Laurent polynomial `expr` in `fugacities` at degree $t^{\text{t\_power}}$.

```python
import mqtools as mq


z1, z2 = mq.symbols("z1 z2")
p0 = mq.PolySeries.zero(order=2)
p_const = mq.PolySeries.from_scalar(1, num_vars=2, order=2)
p_char = mq.PolySeries.from_sympy(
    z1 + 1 / z1 + z2 + 1 / z2, [z1, z2], t_power=1, order=2
)
print("zero:", p0, "| scalar:", p_const, "| max_order:", p_char.max_order)
print("from_sympy:", p_char)
```

```text
zero: 0 | scalar: 1 | max_order: 2
from_sympy: (z1 + z2 + 1/z2 + 1/z1)*t
```

#### 1.2.2 Plethystic & Constant-Term Integration Methods

```python
PolySeries.pe(
    order: int | None = None,
) -> PolySeries

PolySeries.pl(
    order: int | None = None,
    *,
    warn: bool = True,
) -> PolySeries

PolySeries.pef(
    order: int | None = None,
) -> PolySeries

PolySeries.plf(
    order: int | None = None,
    *,
    warn: bool = True,
) -> PolySeries

PolySeries.integrate_vars(
    var_indices: list[int | sp.Symbol | str] | tuple[int | sp.Symbol | str, ...] | set[int | sp.Symbol | str] | int | sp.Symbol | str | None = None,
) -> PolySeries

PolySeries.get_constant_term_series() -> list[int | float | complex]

PolySeries.prune_tol(
    tol: float = 1e-12,
) -> None

PolySeries.check_memory() -> None
```

Bosonic and fermionic plethystic methods run Newton--Girard recurrences up to `order`, defaulting to the truncation degree when omitted. For unit-circle integrals $\oint \prod_{i \in I} \frac{dx_i}{2\pi i x_i}$, `integrate_vars()` projects onto monomials with $e_i = 0$ for all $i \in I$ and removes those variables. One extracts the unrefined $\boldsymbol{x}^0$ coefficients through `get_constant_term_series()`, while `prune_tol()` drops entries with magnitude below `tol` in place.

```python
import mqtools as mq


z = mq.symbols("z")
f = mq.PolySeries.from_sympy(z + 1 / z, [z], t_power=1, order=4)
bos = f.pe()
ferm = f.pef()
inv = bos.integrate_vars([0])
inv.prune_tol()
inv.check_memory()
print("PE constant terms:", bos.get_constant_term_series())
print(
    "Integrated PE:",
    inv,
    "| PL[PE] == f:",
    bos.pl() == f,
    "| PLF[PEF] == f:",
    ferm.plf() == f,
)
```

```text
PE constant terms: [1, 0, 1, 0, 1]
Integrated PE: 1 + t**2 + t**4 | PL[PE] == f: True | PLF[PEF] == f: True
```

#### 1.2.3 Symbolic, LaTeX, and Mathematica Conversion

```python
PolySeries.to_sympy(
    fugacities: Any = None,
    grading_var: str | sp.Symbol = "t",
) -> SeriesResult

PolySeries.to_latex(
    fugacities: Any = None,
    grading_var: str | sp.Symbol = "t",
) -> str

PolySeries.to_mathematica(
    fugacities: Any = None,
    grading_var: str | sp.Symbol = "t",
) -> str
```

After torus integration, `to_sympy()` converts a `PolySeries` into a [`SeriesResult`](series_result.md#mqtools.SeriesResult) written in its fugacity symbols (defaulting to $x_1, \dots, x_r$ when none are set), while `to_latex()` and `to_mathematica()` format the expansion in ascending powers of `grading_var`.

```python
import mqtools as mq


z = mq.symbols("z")
ps = mq.PolySeries.from_sympy(z + 1 / z, [z], t_power=1, order=2).pe()
print("SeriesResult:", ps.to_sympy())
print("LaTeX:       ", ps.to_latex())
print("Mathematica: ", ps.to_mathematica())
```

```text
SeriesResult: 1 + (z + 1/z)*t + (z**2 + 1 + z**(-2))*t**2
LaTeX:        1 + \left(z + \frac{1}{z}\right) t + \left(z^{2} + 1 + \frac{1}{z^{2}}\right) t^{2}
Mathematica:  1 + (z + z^(-1))*t + (z^2 + 1 + z^(-2))*t^2
```

---

<a id="mqtools.ResPoly"></a>

### 1.3 `ResPoly`

```python
class mqtools.ResPoly(
    data_dict: dict[tuple[int, ...], Any] | Any,
    fugacities: Sequence[Any] | str | Any,
) -> None
```

`ResPoly` represents a Laurent polynomial $P(\boldsymbol{z}) = \sum_{\boldsymbol{e} \in \mathbb{Z}^r} c_{\boldsymbol{e}}\, \boldsymbol{z}^{\boldsymbol{e}}$ ungraded in $t$, mapping exponent tuples $\boldsymbol{e} = (e_1, \dots, e_r)$ with $c_{\boldsymbol{e}} \neq 0$ to scalar weights. Contour integration $\oint \prod_{i=1}^r \frac{dz_i}{2\pi i z_i}\, P(\boldsymbol{z})$ against the Weyl Haar kernel then reads off the $\boldsymbol{e} = (0, \dots, 0)$ entry. One can construct a `ResPoly` either from an exponent dictionary or from a symbolic expression in `fugacities`.

##### Parameters

- **`data_dict`** (`dict[tuple[int, ...], Any] | sp.Expr | SeriesResult`): Dictionary `{(e_1, ..., e_r): coeff}` of nonzero Laurent terms, or a symbolic Laurent polynomial to parse.
- **`fugacities`** (`Sequence[sp.Symbol | str] | str`): Ordered coordinate symbols indexing the exponent tuples (stored in `actual_vars`).

```python
import mqtools as mq


z = mq.symbols("z")
rp = mq.ResPoly({(2,): 1, (0,): 3, (-2,): 1}, [z])
print("Constant term:", rp.get_constant_term(), "| SymPy:", rp.to_sympy())
```

```text
Constant term: 3 | SymPy: z**2 + 3 + z**(-2)
```

#### 1.3.1 Conversion & Constant-Term Methods

```python
ResPoly.from_sympy(
    expr: Any,
    fugacities: Sequence[Any] | str | Any,
) -> ResPoly

ResPoly.get_constant_term() -> Any

ResPoly.to_sympy() -> Any

ResPoly.to_latex() -> str

ResPoly.to_mathematica() -> str
```

From a symbolic expression in Laurent variables, `ResPoly.from_sympy()` expands `expr` over the ordered coordinates stored in `actual_vars`, and `get_constant_term()` returns the $\boldsymbol{z}^0$ residue. Formatting back into SymPy, LaTeX, or Mathematica is handled by the three `to_*()` methods.

```python
import mqtools as mq


z1, z2 = mq.symbols("z1 z2")
rp = mq.ResPoly.from_sympy(
    (z1 + 1 / z1) * (z1 * z2 + 5 + 1 / (z1 * z2)) - 5 * (z1 + 1 / z1) + 4,
    [z1, z2],
)
print("vars:", rp.actual_vars, "| CT:", rp.get_constant_term())
print("LaTeX:", rp.to_latex(), "| Mma:", rp.to_mathematica())
```

```text
vars: [z1, z2] | CT: 4
LaTeX: z_{1}^{2} z_{2} + z_{2} + 4 + \frac{1}{z_{2}} + \frac{1}{z_{1}^{2} z_{2}} | Mma: z[1]^2*z[2] + z[2] + 4 + z[2]^(-1) + 1/(z[1]^2*z[2])
```

---

## 2. Moduli Space Hilbert Series Routines

<a id="mqtools.hilbert_series"></a>

### 2.1 `hilbert_series`

```python
mqtools.hilbert_series(
    quiver: Quiver | QuiverUnion,
    branch: str = "coulomb",
    order: int | float | None = 10,
    refined: bool | Sequence[int] | set[int] | str | None = None,
    as_list: bool = False,
    group: str | list | bool | None = None,
    subgroup: str | list | bool | None = None,
    generators: list | None = None,
    wreathed: bool | str | list | None = False,
    max_flux: int | dict[int, int] | None = None,
    decoupling_node: int | bool | None = None,
    double_charge: bool = False,
    max_mem_gb: float = 0.0,
    dp_width_threshold: int = 5,
    dp_state_threshold: int = 1000000,
    num_cpus: int = 1,
    force_dfs: bool = False,
    max_terms: int = 10000000,
    verbose: bool = False,
    slansky: bool = False,
    unrefine_nodes: Sequence[int] | int | None = None,
    fugacities: dict | Sequence | None = None,
    ungauge_mode: str = "standard",
    lattice_constraints: Sequence[dict] | None = None,
    discrete_gauging: dict | Sequence[dict] | None = None,
    half_integer: bool | Sequence[int] | set[int] | frozenset[int] | dict[int, int | bool] | None = None,
    cyclic_quotient: int | Sequence[int] | Mapping[int, int] | None = None,
    baryonic_flux: Mapping[int, int] | Sequence[int] | bool | None = None,
    method: str = "auto",
    warn: bool = True,
    **kwargs: Any,
) -> list | SeriesResult | tuple | None
```

For a 3d $\mathcal{N}=4$ quiver $Q$, `hilbert_series` computes the unwreathed or wreathed Hilbert series on $\mathcal{M}_C(Q)$ and $\mathcal{M}_H(Q)$ (or by inclusion-exclusion over cone intersections when `quiver` is a [`QuiverUnion`](core.md#mqtools.QuiverUnion)), where keyword arguments override any defaults stored in `quiver.hs_kwargs`. When `branch="both"`, we obtain the pair `(hs_coulomb, hs_higgs)` under a shared convention for $\mathrm{U}(1)_{\text{diag}}$ decoupling on unframed quivers of unitary nodes, so that three-dimensional mirror relations $\mathrm{HS}_C(Q) = \mathrm{HS}_H(Q^\vee)$ can be checked at once. Here, magnetic-lattice and Hall--Littlewood options act on the Coulomb sum, whereas monomial limits apply to the Higgs integral.

Whenever a Higgs branch is non-Lagrangian or has incomplete Higgsing, `hilbert_series` gives `None` for that branch, while issuing an [`MqtoolsWarning`](core.md#mqtools.MqtoolsWarning) on $\mathbb{Z}_2$ parity anomalies, bad balance, or $c_0 > 1$. Setting `warn=False` mutes these warnings.

##### Parameters

- **`quiver`** (`Quiver | QuiverUnion`): Input [`Quiver`](quiver.md#mqtools.Quiver) or multi-cone [`QuiverUnion`](core.md#mqtools.QuiverUnion).
- **`branch`** (`str`, default `"coulomb"`): Moduli-space branch: `"coulomb"` (`"cb"`), `"wreathed_coulomb"` (`"wreathed_cb"`), `"higgs"` (`"hb"`), `"wreathed_higgs"` (`"wreathed_hb"`), or `"both"` (`"all"`, `"wreathed_both"`).
- **`order`** (`int | float | None`, default `10`): Maximum truncation degree in $t$.
- **`refined`** (`bool | Sequence[int] | set[int] | str | None`, default `None`): Keep topological and Hall--Littlewood tail fugacities (Coulomb) or flavor fugacities (Higgs) on all nodes (`True`), on selected node indices, or on the discrete $\mathbb{Z}_2$ parity fugacity alone (`"w"` on orthosymplectic Coulomb branches; `None` defaults to `False` unless `fugacities` is given).
- **`as_list`** (`bool`, default `False`): Return a coefficient list rather than a [`SeriesResult`](series_result.md#mqtools.SeriesResult).
- **`group`**, **`subgroup`**, **`generators`**, **`wreathed`**: Diagram-automorphism subgroup $\Gamma \subseteq \mathrm{Aut}(Q)$ used for wreathing, given by label, permutation cycles, or a `SymmetryGroup`.
- **`max_flux`** (`int | dict[int, int] | None`, default `None`): Magnetic flux cutoff on the Coulomb branch (`None` derives per-node bounds from `order`).
- **`decoupling_node`** (`int | bool | None`, default `None`): Unitary gauge node where $\mathrm{U}(1)_{\text{diag}}$ is decoupled on unframed quivers (`False` keeps the overall $\mathrm{U}(1)$ gauged).
- **`double_charge`** (`bool`, default `False`): Substitute $t \mapsto t^2$ to weight operators by integer spin $t^{2\Delta}$ without changing the truncation bound $\Delta \le \text{order}$.
- **`max_mem_gb`** (`float`, default `0.0`): Memory limit in gigabytes (`0.0` turns off `MemoryError` caps).
- **`dp_width_threshold`** (`int`, default `5`): Maximum cutwidth on leaf-reduced components before Coulomb summation switches from dynamic programming to depth-first search.
- **`dp_state_threshold`** (`int`, default `1000000`): Maximum flux-state count on leaf-reduced components before switching to depth-first search.
- **`num_cpus`** (`int`, default `1`): Number of CPU cores used for parallel Coulomb-branch summation (see [Parallel Hilbert Series](../guides/18_parallel_hilbert_series.md)); Higgs-branch integration uses a single core.
- **`force_dfs`** (`bool`, default `False`): Use depth-first flux summation on the Coulomb branch.
- **`max_terms`** (`int`, default `10000000`): Maximum non-zero monomials per `PolySeries` on the Higgs branch before raising `MemoryError`.
- **`verbose`** (`bool`, default `False`): Print torus-integration progress on the Higgs branch.
- **`slansky`** (`bool`, default `False`): Use Slansky Dynkin label ordering on Higgs-branch flavor characters.
- **`unrefine_nodes`** (`Sequence[int] | int | None`, default `None`): Node indices excluded from fugacity refinement.
- **`fugacities`** (`dict | Sequence | None`, default `None`): Custom `{node_id: symbol}` dictionary or symbol sequence.
- **`half_integer`** (`bool | Sequence[int] | set[int] | frozenset[int] | dict[int, int | bool] | None`, default `None`): Half-integer magnetic coset $(\mathbb{Z} + \tfrac{1}{2})^{r_v}$ control on the Coulomb branch (`None` includes Dirac-admissible cosets on orthosymplectic quivers).
- **`cyclic_quotient`** (`int | Sequence[int] | Mapping[int, int] | None`, default `None`): Fractional $\mathbb{Z}_k$ magnetic-flux coset selector on the Coulomb branch ($k \ge 1$, sequence of gauge-node indices, or `{node_id: divisor}` mapping).
- **`baryonic_flux`** (`Mapping[int, int] | Sequence[int] | bool | None`, default `None`): Background $\mathrm{U}(1)_B$ flux `{node_id: m_B}` or baryonic fugacity selector (`True` or node sequence) on $\mathrm{SU}(N)$ gauge nodes of the Coulomb branch.
- **`ungauge_mode`** (`str`, default `"standard"`): Overall $\mathrm{U}(1)$ decoupling convention (`"standard"` or `"fixed-charge"`).
- **`lattice_constraints`**, **`discrete_gauging`**: Linear constraints on magnetic fluxes together with $\mathbb{Z}_2^{\mathcal{C}}$ charge-conjugation or $\mathrm{O}(1)$ parity gauging.
- **`method`** (`str`, default `"auto"`): Coulomb-branch evaluation strategy (`"auto"`, `"monopole"`, or `"hall_littlewood"`); ignored on the Higgs branch.
- **`warn`** (`bool`, default `True`): Issue [`MqtoolsWarning`](core.md#mqtools.MqtoolsWarning) notices for 3d $\mathbb{Z}_2$ parity anomalies, bad balance, or $c_0 > 1$.

##### Returns

- **`list | SeriesResult | tuple[SeriesResult, SeriesResult | None] | None`**: Computed Hilbert series, `(hs_coulomb, hs_higgs)` when `branch="both"`, or `None` when the Higgs branch is undefined.

##### Raises

- **`TypeError`**: If `branch` is not a `str`, or `order` / `max_mem_gb` / `num_cpus` has an invalid type.
- **`ValueError`**: If `branch` is not recognized, or `order` / `max_mem_gb` / `num_cpus` is negative or non-finite.
- **`MemoryError`**: If Coulomb summation or Higgs `PolySeries` storage exceeds a positive `max_mem_gb` limit.

```python
import mqtools as mq


q = mq.t_su(3)
hs_cb, hs_hb = mq.hilbert_series(q, branch="both", order=3)
print("CB:", hs_cb)
print("HB:", hs_hb, "| Mirror:", hs_cb == hs_hb)
```

```text
CB: 1 + 8*t + 35*t**2 + 111*t**3
HB: 1 + 8*t + 35*t**2 + 111*t**3 | Mirror: True
```

---

<a id="mqtools.hilbert_series_coulomb_branch"></a>

### 2.2 `hilbert_series_coulomb_branch`

```python
mqtools.hilbert_series_coulomb_branch(
    quiver: Quiver | QuiverUnion,
    order: int | float | None = 10,
    refined: bool | Sequence[int] | set[int] | str | None = None,
    as_list: bool = False,
    max_flux: int | dict[int, int] | None = None,
    decoupling_node: int | bool | None = None,
    double_charge: bool = False,
    max_mem_gb: float = 0.0,
    dp_width_threshold: int = 5,
    dp_state_threshold: int = 1000000,
    num_cpus: int = 1,
    force_dfs: bool = False,
    unrefine_nodes: Sequence[int] | int | None = None,
    fugacities: dict | Sequence | None = None,
    half_integer: bool | Sequence[int] | set[int] | frozenset[int] | dict[int, int | bool] | None = None,
    cyclic_quotient: int | Sequence[int] | Mapping[int, int] | None = None,
    baryonic_flux: Mapping[int, int] | Sequence[int] | bool | None = None,
    group: str | list | bool | None = None,
    subgroup: str | list | bool | None = None,
    generators: list | None = None,
    wreathed: bool | str | list | None = False,
    ungauge_mode: str = "standard",
    lattice_constraints: Sequence[dict[str, Any]] | None = None,
    discrete_gauging: dict[str, Any] | Sequence[dict[str, Any]] | None = None,
    method: str = "auto",
    *,
    warn: bool = True,
) -> list | SeriesResult
```

For a good or ugly quiver $Q$ with gauge group $G = \prod_{v \in V_{\text{gauge}}} G_v$, `hilbert_series_coulomb_branch` computes the monopole formula

$$
\mathrm{HS}_C(Q; t, \boldsymbol{z}) = \sum_{\boldsymbol{m} \in \Lambda_m(G) / \mathcal{W}_G} t^{\Delta(\boldsymbol{m})} \prod_{v \in V_{\text{gauge}}} P_{G_v}(t; \boldsymbol{m}_v)\, z_v^{J_v(\boldsymbol{m}_v)} \, ,
$$

where $\Lambda_m(G)$ is the GNO magnetic lattice modded out by the Weyl group $\mathcal{W}_G$, while $\Delta(\boldsymbol{m})$ denotes the monopole conformal dimension and $P_{G_v}(t; \boldsymbol{m}_v) = \prod_{k=1}^{r_v} (1 - t^{d_k(\boldsymbol{m}_v)})^{-1}$ is the Casimir factor of $G_v(\boldsymbol{m}_v) \subseteq G_v$. Each fugacity $z_v$ refines the topological charge $J_v(\boldsymbol{m}_v) = \sum_{a=1}^{N_v} m_{v,a}$ on unitary nodes. On tree-like and star-shaped quivers, the sum factorizes along cut vertices of the gauge graph—computing one leg per isomorphism class—and runs over the remaining components by dynamic programming or depth-first search (or in parallel on multiple cores when `num_cpus > 1`).

Under `method="auto"` or `"hall_littlewood"`, two Hall--Littlewood reductions accelerate or regularize the monopole sum. First (Mode A), linear unitary and orthosymplectic $T_\rho[G]$ tails attached to cut-vertex pivots are replaced by closed dual Hall--Littlewood gluing factors: `"auto"` collapses bad tails together with tails of length at least $3$ and interior rank sum at least $6$, whereas `"hall_littlewood"` collapses every recognized $T_\rho[G]$ tail. Second (Mode B), standalone $T_\rho^\sigma[G]$ chains (including bad regimes where the naive monopole sum diverges) and $[\mathrm{SO}(2N+1)]$-bridged orthosymplectic chains are summed over the dual root lattice through [`t_rho_sigma_coulomb_hs`](#mqtools.t_rho_sigma_coulomb_hs). Setting `method="monopole"` turns off both reductions and sums the magnetic lattice on every gauge node.

Shifted magnetic cosets implement center quotients of the gauge group. Whenever a diagonal $\mathbb{Z}_2$ center of an orthosymplectic quiver acts as the identity on all matter fields, `half_integer=None` (or `True`) adds the admissible cosets $(\mathbb{Z} + \tfrac{1}{2})^{r_v}$ to $\Lambda_m(G)$. On orthosymplectic quivers with recognized $T_\rho[G]$ tails, `refined=True` (under `"auto"` or `"hall_littlewood"`) keeps continuous Hall--Littlewood Cartan fugacities `x{head}` on each collapsed tail together with the discrete $\mathbb{Z}_2$ fugacity $w$ ($w^2 = 1$), whereas `refined="w"` or `method="monopole"` refines by $w$ alone. Orthogonal nodes also distinguish $\mathrm{Spin}(N)$ and $\mathrm{Pin}^\pm(N)$ coroot restrictions $\sum_a m_a \in 2\mathbb{Z}$ from $\mathrm{O}^\pm(N)$ parity projections on Casimir invariants. On quivers mixing orthosymplectic and unitary nodes, refinement keeps $w$ (together with any collapsed orthosymplectic Hall--Littlewood tail fugacities) and issues a warning. `mqtools` checks beforehand that half-hypermultiplets at zero Chern--Simons level satisfy $\sum_{j \in \text{half}} I_{\text{long}}(G_v, \mathcal{R}_j\rvert_{G_v}) \in 2\mathbb{Z}$ so that the parity anomaly in 3d cancels. It likewise warns if a good quiver gives $c_0 > 1$. We obtain $\overline{\mathcal{O}}_{\min}(\mathfrak{sl}_3)$ for $A_2^{(1)}$ with $\mathrm{U}(1)_{\text{diag}}$ decoupled at node $0$ below, whose $t^1$ term reproduces the $8$-dimensional adjoint character of $\mathfrak{su}(3)$.

##### Parameters

- **`quiver`** (`Quiver | QuiverUnion`): Input [`Quiver`](quiver.md#mqtools.Quiver) (inheriting defaults from `quiver.hs_kwargs`) or multi-cone [`QuiverUnion`](core.md#mqtools.QuiverUnion) evaluated by inclusion-exclusion over pairwise and higher-order cone intersections.
- **`order`** (`int | float | None`, default `10`): Maximum conformal-dimension truncation order $N$ in $t$ (reaching $t^{2N}$ when `double_charge=True`).
- **`refined`** (`bool | Sequence[int] | set[int] | str | None`, default `None`): Keep topological fugacities (`z0, z1, ...` on unitary nodes, or continuous Hall--Littlewood tail fugacities `x{head}` together with `w` on orthosymplectic quivers) on all or selected gauge nodes; pass `"w"` to refine by the discrete $\mathbb{Z}_2$ parity fugacity alone.
- **`as_list`** (`bool`, default `False`): Return the half-step coefficient list rather than a [`SeriesResult`](series_result.md#mqtools.SeriesResult).
- **`max_flux`** (`int | dict[int, int] | None`, default `None`): Global magnetic cutoff or per-node `{node_id: M_i}` bounds (`None` derives chamber bounds from `order` and lacing weights).
- **`decoupling_node`** (`int | Sequence[int] | bool | None`, default `None`): Unitary node (or sequence of $k$ nodes) where a central $\mathrm{U}(1)^k$ subgroup acting trivially on matter is decoupled (`None` chooses unimodular nodes; `False` disables decoupling).
- **`double_charge`** (`bool`, default `False`): Weight operators by integer spin $t^{2\Delta}$ rather than conformal dimension $t^{\Delta}$.
- **`max_mem_gb`** (`float`, default `0.0`): Memory limit in gigabytes (`0.0` disables `MemoryError` caps).
- **`dp_width_threshold`** (`int`, default `5`): Maximum cutwidth on leaf-reduced components before switching from dynamic programming to depth-first search.
- **`dp_state_threshold`** (`int`, default `1000000`): Maximum flux-state count on leaf-reduced components before switching to depth-first search.
- **`num_cpus`** (`int`, default `1`): Number of CPU cores used in parallel Coulomb-branch loops.
- **`force_dfs`** (`bool`, default `False`): Use depth-first search even when `estimate_hs_complexity` allows dynamic programming.
- **`unrefine_nodes`**, **`fugacities`**: Node indices specialized to $1$, or custom `{node_id: expr}` / sequence fugacity overrides.
- **`half_integer`** (`bool | Sequence[int] | set[int] | frozenset[int] | dict[int, int | bool] | None`, default `None`): Sum all Dirac-admissible half-integer flux cosets (`True`), restrict to integer fluxes (`False`), or restrict shifted cosets to listed nodes (`None` includes admissible cosets on orthosymplectic quivers and defaults to `False` on unitary `@sym`/`@asym` quivers).
- **`cyclic_quotient`** (`int | Sequence[int] | Mapping[int, int] | None`, default `None`): Sum over Dirac-admissible fractional cosets $(\mathbb{Z} + r/k)$ implementing cyclic center quotients (`PSU(N)`, `SU(N)/Zd`, `U(N)/Zk`, or an integer divisor $k \ge 1$ / `{node_id: k}` mapping).
- **`baryonic_flux`** (`Mapping[int, int] | Sequence[int] | bool | None`, default `None`): Fix a background baryonic $\mathrm{U}(1)_B$ flux `{node_id: m_B}` on $\mathrm{SU}(N)$ gauge nodes, or sum over all baryonic sectors weighted by fugacities `b{u}` (`True` or a sequence of $\mathrm{SU}(N)$ node indices).
- **`group`**, **`subgroup`**, **`generators`**, **`wreathed`**: Subgroup options forwarded to `hilbert_series_coulomb_branch_wreathed` whenever discrete wreathing is active.
- **`ungauge_mode`**, **`lattice_constraints`**, **`discrete_gauging`**: Sets the decoupling mode (`"standard"` or `"fixed-charge"`), linear flux constraints, and $\mathbb{Z}_2^{\mathcal{C}}$ discrete gauging.
- **`method`** (`str`, default `"auto"`): Coulomb-branch evaluation strategy (`"auto"` for automatic Mode A tail collapse and Mode B standalone $T_\rho^\sigma[G]$ evaluation, `"hall_littlewood"` to collapse all recognized $T_\rho[G]$ tails, or `"monopole"` for lattice summation on all gauge nodes).
- **`warn`** (`bool`, default `True`): Issue [`MqtoolsWarning`](core.md#mqtools.MqtoolsWarning) notices (`warn=False` mutes them).

##### Returns

- **`list | SeriesResult`**: By default, we obtain a `SeriesResult` truncated in $t$, whereas `as_list=True` returns the half-step `list[int]` of coefficients.

##### Raises

- **`TypeError`**: When `quiver`, `order`, `max_mem_gb`, or `num_cpus` has an invalid type.
- **`ValueError`**: If `order < 0`, `num_cpus < 1`, `decoupling_node` or `ungauge_mode` is invalid, or Dirac quantization is violated (e.g., fundamental $\mathbf{27}$ or $\mathbf{56}$ matter coupled to adjoint `E6_Ad` or `E7_Ad`).
- **`MemoryError`**: If `max_mem_gb > 0` and summation exceeds `max_mem_gb`.

```python
import mqtools as mq


q = mq.affine_dynkin_quiver("A2")
hs = mq.hilbert_series_coulomb_branch(q, order=3, refined=True)
print("Unrefined A2^(1) CB:", hs.unrefine())
print("Spin-1 character:   ", hs[1])
```

```text
Unrefined A2^(1) CB: 1 + 8*t + 27*t**2 + 64*t**3
Spin-1 character:    z1*z2 + z1 + z2 + 2 + 1/z2 + 1/z1 + 1/(z1*z2)
```

---

<a id="mqtools.hilbert_series_coulomb_branch_wreathed"></a>

### 2.3 `hilbert_series_coulomb_branch_wreathed`

```python
mqtools.hilbert_series_coulomb_branch_wreathed(
    quiver: Quiver,
    order: int | float | None = 10,
    refined: bool | Sequence[int] | set[int] | str | None = None,
    as_list: bool = False,
    group: str | list | None = None,
    subgroup: str | list | None = None,
    generators: list | None = None,
    max_flux: int | dict[int, int] | None = None,
    decoupling_node: int | bool | None = None,
    double_charge: bool = False,
    max_mem_gb: float = 0.0,
    dp_width_threshold: int = 5,
    dp_state_threshold: int = 1000000,
    num_cpus: int = 1,
    force_dfs: bool = False,
    unrefine_nodes: Sequence[int] | int | None = None,
    fugacities: dict | Sequence | None = None,
    half_integer: bool | Sequence[int] | set[int] | frozenset[int] | dict[int, int | bool] | None = None,
    cyclic_quotient: int | Sequence[int] | Mapping[int, int] | None = None,
    ungauge_mode: str = "standard",
    lattice_constraints: Sequence[dict[str, Any]] | None = None,
    discrete_gauging: dict[str, Any] | Sequence[dict[str, Any]] | None = None,
    method: str = "auto",
    *,
    warn: bool = True,
) -> list | SeriesResult
```

Given a diagram-automorphism subgroup $\Gamma \subseteq \mathrm{Aut}(Q)$, `hilbert_series_coulomb_branch_wreathed` computes the Coulomb-branch Hilbert series of the wreathed quiver $Q \rtimes \Gamma$ with disconnected gauge group $(\prod_v G_v) \rtimes \Gamma$, which reads

$$
\mathrm{HS}_C(Q \rtimes \Gamma; t, \boldsymbol{z}_\Gamma) = \frac{(1 - t)^{\delta_{\text{dec}}}}{\lvert\Gamma\rvert} \sum_{\gamma \in \Gamma} \sum_{[\boldsymbol{m}] \in \Lambda_m^\gamma / \mathcal{W}_G^\gamma} \epsilon_\gamma(\boldsymbol{m})\, \boldsymbol{z}_\Gamma^{\,\boldsymbol{J}(\boldsymbol{m})}\, t^{\Delta(\boldsymbol{m})} \prod_{c \in \mathcal{C}(\gamma)} \widetilde{P}_{G_{u_c}}\!\big(t^{\lvert c\rvert}; \boldsymbol{m}_c\big) \, .
$$

Here, $\mathcal{C}(\gamma)$ partitions $V_{\text{gauge}}$ into disjoint $\gamma$-cycles $c$ of length $\lvert c\rvert$ carrying cycle-constant flux $\boldsymbol{m}_c$, while $\widetilde{P}_{G_{u_c}}$ denotes the Casimir factor prior to $\mathrm{U}(1)_{\text{diag}}$ decoupling. We set $\delta_{\text{dec}} = 1$ on connected unframed quivers of unitary nodes (where the $\gamma$-invariant $\mathrm{U}(1)_{\text{diag}}$ factor contributes $1 - t$ outside the cycle product, or $1 - t^2$ when doubled) and $\delta_{\text{dec}} = 0$ otherwise. Under `method="auto"` or `"hall_littlewood"`, $\Gamma$-orbits of recognized $T_\rho[G]$ tails attached to $\Gamma$-fixed cut vertices collapse by Pólya cycle substitution, evaluating each $\gamma$-cycle $c$ of tails at $(t^{\lvert c\rvert}, \mathbf{x}_{\mathcal{O}}^{\lvert c\rvert})$; on orthosymplectic quivers, `refined=True` retains both the orbit-folded Hall--Littlewood Cartan fugacities $\mathbf{x}_{\mathcal{O}}$ and the $\mathbb{Z}_2$ fugacity $w$, whereas `refined="w"` or `method="monopole"` tracks $w$ alone.

Distinct embeddings inside $\mathrm{Aut}(Q)$ need not be equivalent. Isomorphic subgroups $\Gamma_1 \cong \Gamma_2 \subseteq \mathrm{Aut}(Q)$ in separate conjugacy classes act with different cycle structures on $Q$ and define inequivalent wreathed theories. The monopole parity $\epsilon_\gamma(\boldsymbol{m}) = \prod_{c \in \mathcal{C}(\gamma)} (-1)^{w_{\text{eff}}(\gamma, c)\sum_p m_{c,p}}$ on quivers of unitary nodes follows from solving the $2$-cocycle equation of the chiral ring in $H^2\big(\Gamma, \mathrm{Hom}(\Lambda_{\text{top}}, \mathbb{F}_2)\big)$, combining antipodal chord parities on $2$-primary cycles with Weisfeiler--Lehman equalization of symmetric $1$-cycles. Unconstrained $1$-cycles on framed quivers carry zero parity. If the obstruction class $[\delta s_0] \neq 0$ does not vanish—as for $\mathbb{Z}_4 \subset \mathrm{Aut}(K_4^{(1)})$—a `ValueError` reports the discrete anomaly before summation, whereas unobstructed quotients such as $K_5^{(1)} \rtimes \mathbb{Z}_4$ proceed normally. A primitive $\gamma$-cycle is decoupled in each twisted sector whenever no $\Gamma$-fixed long $\mathrm{U}(N)$ node exists on an unframed quiver (see [Wreathing & Discrete Quotients](../guides/07_wreathing.md)). Folding two $\mathrm{U}(1)$ legs of $D_4^{(1)}$ under $\Gamma = \mathbb{Z}_2$ lowers the spin-$1$ coefficient from $\dim \mathfrak{so}(8) = 28$ to $\dim \mathfrak{so}(7) = 21$, matching $\overline{\mathcal{O}}_{\min}(\mathfrak{so}_7)$.

##### Parameters

- **`quiver`** (`Quiver`): Input [`Quiver`](quiver.md#mqtools.Quiver).
- **`order`**, **`refined`**, **`as_list`**, **`double_charge`**: Truncation order, orbit-folded topological or Hall--Littlewood tail refinement ($z_u \mapsto z_{\mathcal{O}}$ on each $\Gamma$-orbit $\mathcal{O}$, or `"w"` for the orthosymplectic $\mathbb{Z}_2$ fugacity alone), coefficient-list output, and doubled $R$-charge grading.
- **`group`**, **`subgroup`**, **`generators`**: Subgroup $\Gamma \subseteq \mathrm{Aut}(Q)$ given by label (`"S2"`, `"double_transposition"`, `"Z3"`, `"S3"`, `"full"`), `SymmetryGroup`, or disjoint-cycle generators (defaulting to $\mathrm{Aut}(Q)$ when omitted).
- **`max_flux`**, **`decoupling_node`**, **`ungauge_mode`**, **`half_integer`**, **`cyclic_quotient`**: Magnetic flux bounds, overall $\mathrm{U}(1)$ decoupling choice (`None` or `True` picks a $\Gamma$-fixed long $\mathrm{U}(N)$ node when present or per-sector $\gamma$-cycle decoupling otherwise), decoupling mode, half-integer coset control, and $\mathbb{Z}_k$ center-quotient coset selector.
- **`max_mem_gb`**, **`dp_width_threshold`**, **`dp_state_threshold`**, **`num_cpus`**, **`force_dfs`**: Controls the memory cap (`0.0` disables `MemoryError` limits), dynamic-programming frontier bounds, CPU core count (`num_cpus >= 1`), and depth-first search override.
- **`unrefine_nodes`**, **`fugacities`**, **`lattice_constraints`**, **`discrete_gauging`**: When refinement or discrete symmetries are active, specifies fugacity specializations, linear flux constraints, and $\mathbb{Z}_2^{\mathcal{C}}$ discrete gauging.
- **`method`** (`str`, default `"auto"`): Coulomb-branch evaluation strategy (`"auto"`, `"monopole"`, or `"hall_littlewood"`).
- **`warn`** (`bool`, default `True`): Issue [`MqtoolsWarning`](core.md#mqtools.MqtoolsWarning) notices (`warn=False` mutes them).

##### Returns

- **`list | SeriesResult`**: After averaging over $\Gamma$, returns the wreathed Coulomb-branch Hilbert series.

##### Raises

- **`ValueError`**: When `subgroup` or `generators` do not define a subgroup of $\mathrm{Aut}(Q)$, when $\Gamma$ carries a discrete wreathing anomaly ($H^2(\Gamma, \mathrm{Hom}(\Lambda_{\text{top}}, \mathbb{F}_2)) \neq 0$, such as `"Z4"` on $K_4^{(1)}$), or when `order` / `num_cpus` is out of range.
- **`MemoryError`**: If `max_mem_gb > 0` and twisted-sector summation exceeds `max_mem_gb`.

```python
import mqtools as mq


q_d4 = mq.Quiver.star(2, [[1], [1], [1], [1]])
hs_std = mq.hilbert_series_coulomb_branch(q_d4, order=2)
hs_z2 = mq.hilbert_series_coulomb_branch_wreathed(
    q_d4, order=2, generators=[[(1, 2)]]
)
print("Unwreathed D4^(1) CB:", hs_std)
print("Z2-wreathed CB:      ", hs_z2)
```

```text
Unwreathed D4^(1) CB: 1 + 28*t + 300*t**2
Z2-wreathed CB:       1 + 21*t + 195*t**2
```

---

<a id="mqtools.hilbert_series_higgs_branch"></a>

### 2.4 `hilbert_series_higgs_branch`

```python
mqtools.hilbert_series_higgs_branch(
    quiver: Quiver | QuiverUnion,
    order: int = 10,
    refined: bool | list[int] | set[int] | tuple[int, ...] | None = None,
    unrefine_nodes: list[int] | set[int] | tuple[int, ...] | None = None,
    fugacities: Any = None,
    as_list: bool = False,
    group: Any = None,
    subgroup: Any = None,
    generators: list | None = None,
    wreathed: bool | Any = False,
    decoupling_node: int | bool | None = None,
    double_charge: bool = False,
    max_mem_gb: float = 0.0,
    max_terms: int = 10000000,
    verbose: bool = False,
    slansky: bool = False,
    ungauge_mode: str = "standard",
    lattice_constraints: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None = None,
    discrete_gauging: dict[str, Any] | Sequence[dict[str, Any]] | None = None,
    *,
    warn: bool = True,
) -> list | SeriesResult | None
```

On the Higgs branch $\mathcal{M}_H(Q) = \mu_\mathbb{C}^{-1}(0) \sslash G_\mathbb{C}$ (or on a multi-cone [`QuiverUnion`](core.md#mqtools.QuiverUnion) summed by inclusion-exclusion over intersecting cones), `hilbert_series_higgs_branch` computes the Molien--Weyl contour integral over the maximal torus $T_G$, which takes the form

$$
\mathrm{HS}_H(Q; t, \boldsymbol{x}) = \oint_{T_G} \prod_{v \in V_{\text{gauge}}} \left(\prod_{i=1}^{r_v} \frac{dw_{v,i}}{2\pi i w_{v,i}}\, \Delta_{+, G_v}(\boldsymbol{w}_v)\right) \mathrm{PE}\!\Big[\chi_{\mathcal{R}_{\text{half}}}(\boldsymbol{w}, \boldsymbol{x})\, t^{1/2} - \chi_{\text{adj}(G)}(\boldsymbol{w})\, t\Big] \, ,
$$

where $\Delta_{+, G_v}(\boldsymbol{w}_v) = \prod_{\alpha \in \Phi^+(G_v)} (1 - \boldsymbol{w}_v^\alpha)$ is the positive-root Haar kernel, while $\boldsymbol{x}$ collects flavor fugacities and $-\chi_{\text{adj}(G)}(\boldsymbol{w})\, t$ subtracts the $F$-term relations. Gauge coordinates $w_{v,i}$ are integrated out one variable at a time on `PolySeries`. We can also gauge $\mathbb{Z}_2^{\mathcal{C}}$ charge conjugation on $\mathrm{U}(N)$ or $\mathrm{SO}(N)$ nodes through `discrete_gauging`, promoting $\mathrm{U}(N)$ to its principal extension $\mathrm{U}(N) \rtimes \mathbb{Z}_2^{\mathcal{C}}$ and $\mathrm{SO}(N)$ to $\mathrm{O}(N)$. If $Q$ is non-Lagrangian or incompletely Higgsed, an `MqtoolsWarning` is issued and `None` is returned. Decoupled hypermultiplets require separate care. Whenever $k_{\text{free}} > 0$ free hypermultiplets are recorded on the quiver, they multiply the series by $(1 - t^{1/2})^{-2 k_{\text{free}}}$ (or $(1 - t)^{-2 k_{\text{free}}}$ under doubled $R$-charge) without introducing spurious $\mathrm{USp}(2 k_{\text{free}})$ fugacities.

For $\mathrm{SQED}(3) = \mathrm{U}(1) - [\mathrm{U}(3)]$, we recover $\overline{\mathcal{O}}_{\min}(\mathfrak{sl}_3)$ below.

```python
import mqtools as mq


q = mq.Quiver("1-[3]")
hs = mq.hilbert_series_higgs_branch(q, order=3, refined=True)
print("Unrefined O_min(sl3):", hs.unrefine())
print("PL[HS_H]:            ", hs.unrefine().pl())
```

```text
Unrefined O_min(sl3): 1 + 8*t + 27*t**2 + 64*t**3
PL[HS_H]:             8*t - 9*t**2 + 16*t**3
```

---

<a id="mqtools.hilbert_series_higgs_branch_wreathed"></a>

### 2.5 `hilbert_series_higgs_branch_wreathed`

```python
mqtools.hilbert_series_higgs_branch_wreathed(
    quiver: Quiver,
    order: int = 10,
    refined: bool | list[int] | set[int] | tuple[int, ...] | None = None,
    unrefine_nodes: list[int] | set[int] | tuple[int, ...] | None = None,
    fugacities: Any = None,
    as_list: bool = False,
    group: Any = None,
    subgroup: Any = None,
    generators: list | None = None,
    decoupling_node: int | bool | None = None,
    double_charge: bool = False,
    max_mem_gb: float = 0.0,
    max_terms: int = 10000000,
    verbose: bool = False,
    slansky: bool = False,
    ungauge_mode: str = "standard",
    lattice_constraints: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None = None,
    discrete_gauging: dict[str, Any] | Sequence[dict[str, Any]] | None = None,
    *,
    warn: bool = True,
) -> list | SeriesResult | None
```

Let us now turn to quiver wreathing on the Higgs branch. Given a subgroup $\Gamma \subseteq \mathrm{Aut}(Q)$, `hilbert_series_higgs_branch_wreathed` integrates over the disconnected group $G \rtimes \Gamma$, so that we obtain

$$
\mathrm{HS}_H(Q \rtimes \Gamma; t, \boldsymbol{x}) = \frac{1}{\lvert\Gamma\rvert} \sum_{\gamma \in \Gamma} \oint_{T_{G^\gamma}} d\mu_{G^\gamma}(\boldsymbol{w})\, \frac{\det_{\mathfrak{g}_\mathbb{C}}\!\big(\mathbf{1} - t\, P(\gamma)\rho_{\text{adj}}(\boldsymbol{w})\big)}{\det_{\mathcal{R}_{\text{half}}}\!\big(\mathbf{1} - t^{1/2}\, P(\gamma)\rho_{\text{half}}(\boldsymbol{w}, \boldsymbol{x})\big)} \, ,
$$

where $P(\gamma)$ permutes gauge and matter copies along $\gamma$-orbits. Each gauge cycle $c$ enters the $F$-term numerator at $t^{\lvert c\rvert}$, whereas an undirected hypermultiplet orbit $\mathcal{O}$ enters the denominator at $t^{\ell_{\mathcal{O}}/2}$ (rescaled by $t \mapsto t^2$ when `double_charge=True`), with $\ell_{\mathcal{O}}$ doubled whenever $\gamma^{\ell_{\text{undir}}}$ swaps the endpoints of the edge. Omitting both `group` and `generators` gauges the full automorphism group $\mathrm{Aut}(Q)$. Decoupled free hypermultiplets contribute the overall factor $(1 - t^{1/2})^{-2 k_{\text{free}}}$.

```python
import mqtools as mq


q_d4 = mq.Quiver.star(2, [[1], [1], [1], [1]])
hs_std = mq.hilbert_series_higgs_branch(q_d4, order=4)
hs_z2 = mq.hilbert_series_higgs_branch_wreathed(
    q_d4, order=4, generators=[[(1, 2)]]
)
print("Unwreathed D4^(1) HB:", hs_std)
print("Z2-wreathed HB:      ", hs_z2)
```

```text
Unwreathed D4^(1) HB: 1 + 2*t**2 + t**3 + 3*t**4
Z2-wreathed HB:       1 + t**2 + 2*t**4
```

---

<a id="mqtools.free_hypers_hilbert_series"></a>

### 2.6 `free_hypers_hilbert_series`

```python
mqtools.free_hypers_hilbert_series(
    n_hypers: int,
    *,
    order: int | float | None = 10,
    quotient: Any = None,
    double_charge: bool = False,
    refined: bool = False,
    grading_var: Any = "t",
    branch: str | None = None,
) -> SeriesResult
```

For $H \ge 0$ decoupled hypermultiplets (or twisted hypermultiplets) subject to a finite abelian subgroup $G = \mathbb{Z}_{k_1} \times \dots \times \mathbb{Z}_{k_r} \subset \mathrm{USp}(2H)$, `free_hypers_hilbert_series` computes the Molien--Weyl orbifold sum on $\mathbb{H}^H / G \cong \mathbb{C}^{2H} / G$, which is given by

$$
\mathrm{HS}\!\left(\mathbb{H}^H / G;\, t, \boldsymbol{y}\right) = \frac{1}{\lvert G\rvert} \sum_{g \in G} \prod_{j=1}^{H} \frac{1}{\left(1 - \omega_j(g)\, y_j\, t^{1/2}\right)\left(1 - \omega_j(g)^{-1}\, y_j^{-1}\, t^{1/2}\right)} \, ,
$$

where $\omega_j(g)$ is the root-of-unity eigenvalue of $g$ on the $j$-th hypermultiplet pair and $y_j$ denotes its $\mathrm{U}(1)_j$ flavor fugacity. Here, `quotient=None` (or `1`) reproduces $(1 - t^{1/2})^{-2H}$. Instead of floating-point roots of unity, the series is accumulated by integer dynamic programming in the group ring $\mathbb{Z}[G]$, while `order=None` returns the closed-form rational function. Let us verify two symplectic-quotient benchmarks from the magnetic-quiver literature, namely $\mathbb{H}^4 / \mathbb{Z}_2$ (`arXiv:2105.08064`, Section 5.3), whose spin-$1$ coefficient gives $\dim \mathfrak{usp}(8) = 36$, and $\mathbb{H}^9 / \mathbb{Z}_3$ (`arXiv:2203.16550`, Section 4.1.3), where $\mathrm{SU}(9)$ generators at $t^1$ (`81`, including the trace) sit beside $2\times \binom{9}{3} + 162$ baryonic invariants (`330` at $t^{3/2}$).

##### Parameters

- **`n_hypers`** (`int`): Number $H \ge 0$ of hypermultiplets.
- **`order`** (`int | float | None`, default `10`): Maximum conformal-dimension truncation $\Delta \le \text{order}$ (reaching $t^{2\,\text{order}}$ when `double_charge=True`), or `None` for the rational closed form.
- **`quotient`** (`Any`, default `None`): Finite abelian quotient $G \subset \mathrm{USp}(2H)$, given as `None`, an integer $k \ge 1$ (acting diagonally with charges $(+1, -1)$ mod $k$), a sequence `(k_1, ..., k_r)`, or a dictionary `{"orders": ..., "charges": ...}`.
- **`double_charge`** (`bool`, default `False`): Rescale $t^{1/2} \mapsto t$ so that each half-hypermultiplet carries degree $1$.
- **`refined`** (`bool`, default `False`): Keep $\mathrm{U}(1)^H$ fugacities `yf0, ..., yf{H-1}` on the $H$ hypermultiplet pairs.
- **`grading_var`** (`Any`, default `"t"`): Grading variable name or SymPy symbol.
- **`branch`** (`str | None`, default `None`): Moduli-branch tag (`"higgs"`, `"coulomb"`, or `None`) stored on the returned [`SeriesResult`](series_result.md#mqtools.SeriesResult).

##### Returns

- **`SeriesResult`**: Truncated polynomial expansion or rational closed form of $\mathrm{HS}(\mathbb{H}^H / G)$.

##### Raises

- **`TypeError`**: If `n_hypers`, `order`, or `quotient` has an invalid type.
- **`ValueError`**: If `n_hypers < 0`, `order < 0`, or `quotient` specifies non-positive orders or mismatched charge rows.

```python
import mqtools as mq


hs_h4_z2 = mq.free_hypers_hilbert_series(4, quotient=2, order=3)
hs_h4_rat = mq.free_hypers_hilbert_series(4, quotient=2, order=None)
hs_h9_z3 = mq.free_hypers_hilbert_series(9, quotient=3, order=2)
print("H^4 / Z_2 (order=3) :", hs_h4_z2)
print("H^4 / Z_2 closed    :", hs_h4_rat)
print("H^9 / Z_3 (order=2) :", hs_h9_z3)
print("PL[H^9 / Z_3]       :", hs_h9_z3.pl())
```

```text
H^4 / Z_2 (order=3) : 1 + 36*t + 330*t**2 + 1716*t**3
H^4 / Z_2 closed    : (1 + 28*t + 70*t**2 + 28*t**3 + t**4)/(1 - t)**8
H^9 / Z_3 (order=2) : 1 + 81*t + 330*t**(3/2) + 2025*t**2
PL[H^9 / Z_3]       : 81*t + 330*t**(3/2) - 1296*t**2
```

---

## 3. Plethystic Functions & Rational Resummation

<a id="mqtools.pe"></a>

### 3.1 `pe`

```python
mqtools.pe(
    expr: Any,
    variables: Any = None,
    order: int | float | None = None,
    as_list: bool = False,
    fugacities: Any = None,
    degree: int | float | None = None,
) -> Any
```

For a formal power series or character $f(t, \boldsymbol{z})$ satisfying $f(0, \boldsymbol{z}) = 0$, `pe` computes the bosonic Plethystic Exponential

$$
\mathrm{PE}\big[f(t, \boldsymbol{z})\big] = \exp\!\left(\sum_{k=1}^\infty \frac{f(t^k, \boldsymbol{z}^k)}{k}\right) \, ,
$$

where $\boldsymbol{z}^k = (z_1^k, \dots, z_r^k)$. Whenever `expr` is a character polynomial independent of $t$ and `degree` is omitted, it is placed at $t^1$ before exponentiation. Unsupported input types raise a `TypeError`.

```python
import mqtools as mq


chi_adj = mq.adjoint_character("A1")
print("Refined PE:  ", mq.pe(chi_adj, order=2, degree=1))
print("List mode PE:", mq.pe([0, 3, -1], as_list=True))
```

```text
Refined PE:   1 + (z1**2 + 1 + z1**(-2))*t + (z1**4 + z1**2 + 2 + z1**(-2) + z1**(-4))*t**2
List mode PE: [1, 3, 5]
```

---

<a id="mqtools.pl"></a>

### 3.2 `pl`

```python
mqtools.pl(
    expr: Any,
    variables: Any = None,
    order: int | float | None = None,
    as_list: bool = False,
    fugacities: Any = None,
    *,
    warn: bool = True,
) -> Any
```

Inverting `pe` on formal power series with $g(0, \boldsymbol{z}) = 1$, `pl` computes the bosonic Plethystic Logarithm

$$
\mathrm{PL}\big[g(t, \boldsymbol{z})\big] = \sum_{k=1}^\infty \frac{\mu(k)}{k} \log g(t^k, \boldsymbol{z}^k) \, .
$$

Here, $\mu(k)$ denotes the Möbius function. In $\mathrm{PL}[\mathrm{HS}(t, \boldsymbol{z})]$, positive coefficients count chiral-ring generators whereas negative coefficients count first-order relations, so that we obtain a finite polynomial if and only if the moduli space is a complete intersection. Whenever $c_0 = 0$, `pl` raises a `ValueError`, while for $c_0 \neq 1$ it divides $g$ by $c_0$ and issues an `MqtoolsWarning` unless `warn=False`. On the Coulomb branch $\mathbb{C}^2 / \mathbb{Z}_3$ of $\mathrm{SQED}(3) = \mathrm{U}(1) - [\mathrm{U}(3)]$, we find $t + 2t^{3/2} - t^3$, matching the hypersurface $uv = w^3$.

```python
import mqtools as mq


hs = mq.hilbert_series_coulomb_branch(mq.Quiver("1-[3]"), order=4)
print("HS:", hs)
print("PL:", mq.pl(hs))
```

```text
HS: 1 + t + 2*t**(3/2) + t**2 + 2*t**(5/2) + 3*t**3 + 2*t**(7/2) + 3*t**4
PL: t + 2*t**(3/2) - t**3
```

---

<a id="mqtools.pef"></a>

### 3.3 `pef`

```python
mqtools.pef(
    expr: Any,
    variables: Any = None,
    order: int | float | None = None,
    as_list: bool = False,
    fugacities: Any = None,
    degree: int | float | None = None,
) -> Any
```

`pef` computes the fermionic Plethystic Exponential $\mathrm{PEF}[f(t, \boldsymbol{z})] = \exp\bigl(\sum_{k=1}^\infty (-1)^{k-1} f(t^k, \boldsymbol{z}^k) / k\bigr)$ generating exterior powers $\bigoplus_{k \ge 0} \Lambda^k(V)$ up to `order` (placing $t$-independent characters at $t^1$ when `degree=None`, and raising a `TypeError` on unsupported inputs).

```python
import mqtools as mq


chi_fund = mq.irrep_character("A2", [1, 0])
ext = mq.pef(chi_fund, order=4, degree=1)
print("Unrefined Lambda^*(C^3):", ext.unrefine())
```

```text
Unrefined Lambda^*(C^3): 1 + 3*t + 3*t**2 + t**3
```

---

<a id="mqtools.plf"></a>

### 3.4 `plf`

```python
mqtools.plf(
    expr: Any,
    variables: Any = None,
    order: int | float | None = None,
    as_list: bool = False,
    fugacities: Any = None,
    *,
    warn: bool = True,
) -> Any
```

We invert `pef` through the fermionic Plethystic Logarithm $\mathrm{PLF}[g(t, \boldsymbol{z})] = \sum_{k=1}^\infty \frac{h(k)}{k}\log g(t^k, \boldsymbol{z}^k)$, where $h$ is the Dirichlet inverse of $(-1)^{k-1}$ given by $h(m) = \mu(m)$ for odd $m$ and $h(2^a m) = 2^{a-1}\mu(m)$ for $a \ge 1$. A vanishing constant term ($c_0 = 0$) raises a `ValueError`, whereas $c_0 \neq 1$ normalizes the series and issues an [`MqtoolsWarning`](core.md#mqtools.MqtoolsWarning).

```python
import mqtools as mq


t = mq.symbols("t")
ext = mq.SeriesResult(1 + 4 * t + 6 * t**2 + 4 * t**3 + t**4, order=4)
print("PLF:", mq.plf(ext))
```

```text
PLF: 4*t
```

---

<a id="mqtools.resum_hilbert_series"></a>

### 3.5 `resum_hilbert_series`

```python
mqtools.resum_hilbert_series(
    expr: Any,
    grading_var: str | sp.Symbol | None = None,
    order: int | float | None = None,
    max_denom_power: int = 50,
    strict: bool = False,
    *,
    warn: bool = True,
) -> SeriesResult | None
```

Every unrefined Hilbert series of a 3d $\mathcal{N}=4$ quiver branch admits a rational form. Since Coulomb and Higgs branches are symplectic singularities and hence Gorenstein cones, any unrefined series equals $P(t) / \prod_i (1 - t^{d_i})^{a_i}$ with palindromic numerator $t^{\deg P} P(t^{-1}) = P(t)$. Given a truncated expansion in integer or half-integer powers of $t$, `resum_hilbert_series` extracts candidate denominator weights from $\mathrm{PL}[\mathrm{HS}(t)]$ and solves a Padé linear system once the truncation order exceeds both degrees. No fit within $\sum_i a_i \le \text{max\_denom\_power}$ returns `None`. When fewer than two trailing zeros above $\deg P$ confirm termination, an [`MqtoolsWarning`](core.md#mqtools.MqtoolsWarning) is issued unless `strict=True` requests `None`. On $\mathbb{C}^2 / \mathbb{Z}_3$, we recover $(1 + t^{3/2}) / ((1 - t)(1 - t^{3/2}))$.

```python
import mqtools as mq


hs = mq.hilbert_series_coulomb_branch(mq.Quiver("1-[3]"), order=6)
print("Resummed C^2/Z_3:", mq.resum_hilbert_series(hs))
```

```text
Resummed C^2/Z_3: (1 + t**(3/2))/((1 - t)*(1 - t**(3/2)))
```

---

## 4. Monopole Building Blocks & Cut-Vertex Factorization

<a id="mqtools.generate_fluxes"></a>

### 4.1 `generate_fluxes`

```python
mqtools.generate_fluxes(
    rank: int,
    max_flux: int,
    *,
    algebra: str = "U",
    N: int | None = None,
    global_form: str | None = None,
    half_integer: bool = False,
    flux_scale: int | None = None,
    flux_residue: int = 0,
    trace_target: int = 0,
) -> Iterator[tuple[int | sp.Rational, ...]]
```

`generate_fluxes` produces an iterator over dominant magnetic fluxes $\boldsymbol{m} = (m_1, \dots, m_{\text{rank}}) \in \Lambda_m(G) / \mathcal{W}_G$ bounded by `max_flux`. For $\mathrm{U}(N)$ with integer fluxes, it enumerates all $\binom{2\,\text{max\_flux} + \text{rank}}{\text{rank}}$ non-increasing integer tuples $m_1 \ge m_2 \ge \dots \ge m_{\text{rank}}$ with $\lvert m_a \rvert \le \text{max\_flux}$. Other Lie algebras, Spin or Pin and cyclic-quotient global forms, half-integer cosets (`half_integer=True`), and fractional $\mathbb{Z}_k$ cosets $m_a = M_a / k$ with $M_a \equiv r \pmod{k}$ (`flux_scale=k`, `flux_residue=r`, and $\sum_a M_a = \text{trace\_target}$ on $\mathrm{SU}(N)$ nodes) iterate over Weyl-chamber coweights as integers or `sp.Rational` entries.

##### Parameters

- **`rank`** (`int`): Cartan rank $r$ ($N - 1$ for $\mathrm{SU}(N)$).
- **`max_flux`** (`int`): Bound $\lvert m_a \rvert \le \text{max\_flux}$ on dominant coweight coordinates.
- **`algebra`** (`str`, default `"U"`): Lie algebra, Cartan label, or node string (`"U"`, `"SU"`, `"PSU(N)"`, `"SO"`, `"USp"`, `"Spin"`, `"G2"`, `"E8"`, etc.).
- **`N`** (`int | None`, default `None`): Defining dimension $N$ (distinguishing $\mathrm{SO}(2r)$ from $\mathrm{SO}(2r+1)$ and setting tuple length $N$ on $\mathrm{SU}(N)$).
- **`global_form`** (`str | None`, default `None`): Global group form (`"Spin"`, `"O+"`, `"O-"`, `"Pin+"`, `"Pin-"`, `"Ad"`, `"PSU"`, `"SU/Z{d}"`, `"U/Z{k}"`, or `None`).
- **`half_integer`** (`bool`, default `False`): When `True` (and `flux_scale` is `None`), enumerates the shifted coset $(\mathbb{Z} + \tfrac{1}{2})^r$.
- **`flux_scale`** (`int | None`, default `None`): Positive denominator $k \ge 1$ for fractional cosets $m_a = M_a / k$.
- **`flux_residue`** (`int`, default `0`): Residue $0 \le r < k$ such that $M_a \equiv r \pmod{k}$ when `flux_scale=k` is given.
- **`trace_target`** (`int`, default `0`): Scaled trace constraint $\sum_{a=1}^N M_a = \text{trace\_target}$ on $\mathrm{SU}(N)$ nodes.

```python
import mqtools as mq


f_u = list(mq.generate_fluxes(rank=2, max_flux=1))
f_psu = list(
    mq.generate_fluxes(
        rank=2,
        max_flux=1,
        algebra="SU",
        N=3,
        flux_scale=3,
        flux_residue=1,
        trace_target=0,
    )
)
print("U(2) integer :", f_u)
print("PSU(3) r=1/3 :", f_psu)
```

```text
U(2) integer : [(1, 1), (1, 0), (1, -1), (0, 0), (0, -1), (-1, -1)]
PSU(3) r=1/3 : [(1/3, 1/3, -2/3)]
```

---

<a id="mqtools.local_monopole_dim_2x"></a>

### 4.2 `local_monopole_dim_2x`

```python
mqtools.local_monopole_dim_2x(
    quiver: Quiver,
    node_idx: int,
    m_vec: Sequence[int] | int,
    flavor_map: dict[int, int] | None = None,
) -> int
```

At a single gauge node `node_idx` of `quiver`, `local_monopole_dim_2x` computes the doubled local conformal dimension $2\Delta_{\text{loc}}(u; \boldsymbol{m}_u) \in \mathbb{Z}$ by adding hypermultiplet weights from attached flavor nodes and self-loops to the vector-multiplet term $-2\sum_{\alpha \in \Phi^+(G_u)} \lvert\alpha(\boldsymbol{m}_u)\rvert$. Violating Dirac quantization raises a `ValueError`.

```python
import mqtools as mq


q = mq.t_su(3)
d0 = mq.local_monopole_dim_2x(q, 0, (1,))
d1 = mq.local_monopole_dim_2x(q, 1, (1, 0))
print("2*Delta_loc(node 0, m=(1,)):", d0, "| 2*Delta_loc(node 1, m=(1,0)):", d1)
```

```text
2*Delta_loc(node 0, m=(1,)): 0 | 2*Delta_loc(node 1, m=(1,0)): 1
```

---

<a id="mqtools.mixing_dim_2x"></a>

### 4.3 `mixing_dim_2x`

```python
mqtools.mixing_dim_2x(
    m_u: Quiver | Sequence[int | float | sp.Rational] | int,
    m_v: Sequence[int | float | sp.Rational] | int,
    edge_weight: Any = 1,
    *extra_args: Any,
    u_algebra: str = "U",
    v_algebra: str = "U",
    u_n: int | None = None,
    v_n: int | None = None,
    **kwargs: Any,
) -> int
```

On an edge joining gauge nodes $u$ and $v$, `mixing_dim_2x` computes the doubled bifundamental contribution $2\Delta_{\text{mix}}(u, v; \boldsymbol{m}_u, \boldsymbol{m}_v) \in \mathbb{Z}$. One can call it either with `(m_u, m_v, edge_weight)` or with `(quiver, u, v, m_u, m_v)` so that endpoint Lie algebras and orthosymplectic half-hypermultiplet factors are read from `quiver`.

```python
import mqtools as mq


mix_std = mq.mixing_dim_2x((1,), (1, -1), edge_weight=1)
mix_mult = mq.mixing_dim_2x((1,), (0,), edge_weight=2)
print("Bifundamental 2*Delta_mix:", mix_std, "| Multiplicity-2:", mix_mult)
```

```text
Bifundamental 2*Delta_mix: 2 | Multiplicity-2: 2
```

---

<a id="mqtools.delta_contribution"></a>

### 4.4 `delta_contribution`

```python
mqtools.delta_contribution(
    quiver: Quiver,
    m_map: dict[int, Sequence[int] | int] | Sequence[Sequence[int] | int],
    grading_var: str | sp.Symbol | None = None,
    as_exponent: bool = False,
) -> int | float | sp.Rational | SeriesResult
```

Given a flux assignment `m_map` on `quiver` (with omitted gauge nodes set to zero flux), `delta_contribution` computes the monopole conformal dimension

$$
\Delta(\boldsymbol{m}) = -\sum_{\alpha \in \Phi^+(G)} \lvert\alpha(\boldsymbol{m})\rvert + \frac{1}{4}\sum_{\rho \in \mathcal{R}_{\text{half}}} \lvert\rho(\boldsymbol{m})\rvert \, .
$$

It returns the numerical value of $\Delta(\boldsymbol{m})$ when `as_exponent=True` or `grading_var=None`, and wraps the monomial $t^{\Delta(\boldsymbol{m})}$ in a [`SeriesResult`](series_result.md#mqtools.SeriesResult) when a grading symbol is passed.

```python
import mqtools as mq


q = mq.t_su(3)
dim_val = mq.delta_contribution(q, {0: 1, 1: (1, 0)}, as_exponent=True)
monom = mq.delta_contribution(q, {0: 1, 1: (1, 0)}, grading_var="t")
print("Delta(m):", dim_val, "| Monomial:", monom)
```

```text
Delta(m): 1 | Monomial: t
```

---

<a id="mqtools.prefactor"></a>

### 4.5 `prefactor`

```python
mqtools.prefactor(
    m_vec: Sequence[int] | int,
    grading_var: str | sp.Symbol | None = None,
    algebra: str = "U",
    N: int | None = None,
    global_form: str | None = None,
    parity_eta: int = 0,
) -> SeriesResult
```

For a GNO magnetic flux $\boldsymbol{m}$ with residual gauge subgroup $G(\boldsymbol{m}) \subseteq G$, `prefactor` computes the Casimir factor $P_G(t; \boldsymbol{m}) = \prod_{k=1}^r (1 - t^{d_k(\boldsymbol{m})})^{-1}$ as a rational [`SeriesResult`](series_result.md#mqtools.SeriesResult). Classical and exceptional Lie algebras are supported together with disconnected $\mathrm{O}^\pm(N)$ and $\mathrm{Pin}^\pm(N)$ parity projections controlled by `global_form` and `parity_eta`.

```python
import mqtools as mq


print("U(2) m=(0,0):", mq.prefactor((0, 0), algebra="U"))
print("U(2) m=(1,0):", mq.prefactor((1, 0), algebra="U"))
print("SO(5) m=(0,0):", mq.prefactor((0, 0), algebra="SO", N=5))
```

```text
U(2) m=(0,0): 1/((1 - t)*(1 - t**2))
U(2) m=(1,0): 1/(1 - t)**2
SO(5) m=(0,0): 1/((1 - t**2)*(1 - t**4))
```

---

<a id="mqtools.prefactor_series_2x"></a>

### 4.6 `prefactor_series_2x`

```python
mqtools.prefactor_series_2x(
    m_vec: Sequence[int],
    order_2x: int,
    algebra: str = "U",
    N: int | None = None,
    global_form: str | None = None,
    parity_eta: int = 0,
) -> dict[int, int]
```

In doubled-charge units $t^{2\Delta}$, `prefactor_series_2x` expands the Casimir factor $P_G(t; \boldsymbol{m})$ up to integer degree `order_2x` and returns a dictionary `{deg_2x: coeff}` of non-zero Taylor coefficients.

```python
import mqtools as mq


p_u2 = mq.prefactor_series_2x((0, 0), order_2x=6, algebra="U")
p_br = mq.prefactor_series_2x((1, -1), order_2x=6, algebra="U")
print("U(2) unbroken:", p_u2)
print("U(1)^2 broken:", p_br)
```

```text
U(2) unbroken: {0: 1, 2: 1, 4: 2, 6: 2}
U(1)^2 broken: {0: 1, 2: 2, 4: 3, 6: 4}
```

---

<a id="mqtools.estimate_hs_complexity"></a>

### 4.7 `estimate_hs_complexity`

```python
mqtools.estimate_hs_complexity(
    quiver: Quiver,
    max_flux: int | dict[int, int] | None = None,
    force_dfs: bool = False,
    decoupling_node: int | bool | None = None,
    dp_width_threshold: int = 5,
    dp_state_threshold: int = 1000000,
    order: int | float = 10,
    refined: bool | Sequence[int] | set[int] | None = False,
) -> bool
```

`estimate_hs_complexity` eliminates degree-$1$ gauge leaves on `quiver` and checks whether the remaining cutwidth and flux-state count stay within the bounds for dynamic programming (deriving per-node flux cutoffs from the truncation degree when no flux cutoff is given). It returns `True` when summation on the Coulomb branch selects depth-first search—including whenever `force_dfs=True`, topological refinement is active, or a hyperedge couples two or more gauge nodes—and `False` when dynamic programming applies.

Note that `hilbert_series_coulomb_branch` splits a quiver at its cut vertices into components without cut vertices before running this test.

##### Parameters

- **`quiver`** (`Quiver`): Input [`Quiver`](quiver.md#mqtools.Quiver) (also available as `quiver.estimate_hs_complexity(...)`).
- **`max_flux`** (`int | dict[int, int] | None`, default `None`): Global or per-node magnetic flux bound (`None` derives per-node bounds from `order`).
- **`force_dfs`** (`bool`, default `False`): Return `True` when set.
- **`decoupling_node`** (`int | bool | None`, default `None`): Gauge node index decoupled on unframed components of unitary nodes (`False` disables decoupling).
- **`dp_width_threshold`** (`int`, default `5`): Maximum leaf-reduced cutwidth allowed for dynamic programming (`False`).
- **`dp_state_threshold`** (`int`, default `1000000`): Maximum leaf-reduced flux-state count allowed for dynamic programming (`False`).
- **`order`** (`int | float`, default `10`): Truncation order used when `max_flux=None`.
- **`refined`** (`bool | Sequence[int] | set[int] | None`, default `False`): Whether topological refinement is active (`True` or a non-empty node subset selects depth-first search).

##### Returns

- **`bool`**: `True` if Coulomb summation selects depth-first search; `False` if it selects dynamic programming.

##### Raises

- **`TypeError`**: If `quiver` is not a `Quiver` or numeric bounds have invalid types.
- **`ValueError`**: If `order < 0`, `max_flux < 0`, or `decoupling_node` is out of range.

```python
import mqtools as mq


q_star = mq.affine_dynkin_quiver("D4")
use_dfs_default = mq.estimate_hs_complexity(q_star, max_flux=4)
use_dfs_forced = mq.estimate_hs_complexity(q_star, max_flux=4, force_dfs=True)
print("Default DFS?:", use_dfs_default, "| Forced DFS?:", use_dfs_forced)
```

```text
Default DFS?: False | Forced DFS?: True
```

---

<a id="mqtools.find_cut_vertices"></a>

### 4.8 `find_cut_vertices`

```python
mqtools.find_cut_vertices(
    quiver: Quiver,
) -> set[int]
```

`find_cut_vertices` returns the set of gauge-node indices whose removal increases the number of connected gauge components of `quiver` (treating flavor nodes as external attachments and keeping multi-node hyperedges intact, or returning an empty set when no cut vertex exists).

##### Raises

- **`TypeError`**: If `quiver` is not a [`Quiver`](quiver.md#mqtools.Quiver).

```python
import mqtools as mq


q_d4 = mq.Quiver.star(2, [[1], [1], [1], [1]])
q_a2 = mq.affine_dynkin_quiver("A2")
print(
    "D4^(1) cut vertices:",
    mq.find_cut_vertices(q_d4),
    "| A2^(1):",
    mq.find_cut_vertices(q_a2),
)
```

```text
D4^(1) cut vertices: {0} | A2^(1): set()
```

---

<a id="mqtools.get_best_cut_vertex"></a>

### 4.9 `get_best_cut_vertex`

```python
mqtools.get_best_cut_vertex(
    quiver: Quiver,
) -> int | None
```

Among all cut vertices of the gauge graph of `quiver`, `get_best_cut_vertex` returns the gauge node whose removal splits its connected component into the largest number of legs, breaking ties in favor of pivots attached to bad or collapsible Hall--Littlewood $T_\rho[G]$ tails, higher pivot rank when $T_\rho[G]$ tails are present, and the lowest node index (or `None` if no cut vertex exists).

##### Raises

- **`TypeError`**: If `quiver` is not a [`Quiver`](quiver.md#mqtools.Quiver).

```python
import mqtools as mq


q_e6 = mq.affine_dynkin_quiver("E6")
print("Best cut vertex of E6^(1):", mq.get_best_cut_vertex(q_e6))
```

```text
Best cut vertex of E6^(1): 2
```

---

<a id="mqtools.decompose_branches"></a>

### 4.10 `decompose_branches`

```python
mqtools.decompose_branches(
    quiver: Quiver,
    cut_vertex: int,
) -> list[set[int]]
```

`decompose_branches` splits the gauge component of `quiver` around `cut_vertex` into one vertex-index set per leg, each containing its own gauge and attached flavor nodes together with `cut_vertex`.

##### Raises

- **`TypeError`**: If `quiver` is not a [`Quiver`](quiver.md#mqtools.Quiver).
- **`ValueError`**: If `cut_vertex` is missing from `quiver.graph` or is a flavor node.

```python
import mqtools as mq


q_star = mq.Quiver.star(2, [[1], [1], [1]])
cv = mq.get_best_cut_vertex(q_star)
branches = mq.decompose_branches(q_star, cv)
print("Cut vertex:", cv, "| Branches:", [sorted(b) for b in branches])
```

```text
Cut vertex: 0 | Branches: [[0, 1], [0, 2], [0, 3]]
```

---

<a id="mqtools.group_isomorphic_branches"></a>

### 4.11 `group_isomorphic_branches`

```python
mqtools.group_isomorphic_branches(
    quiver: Quiver,
    branches: list[set[int]],
    cut_vertex: int | None = None,
) -> list[tuple[set[int], list[dict[int, int]]]]
```

Given the leg sets produced by `decompose_branches`, `group_isomorphic_branches` groups legs that are isomorphic as rooted subquivers—matching gauge algebras and global forms together with edge multiplicities and refinement choices—so that `hilbert_series_coulomb_branch` computes one representative per isomorphism class and raises its series to the leg multiplicity.

##### Raises

- **`TypeError`**: If `quiver` is not a [`Quiver`](quiver.md#mqtools.Quiver).
- **`ValueError`**: If any branch node index or `cut_vertex` is absent from `quiver.graph`.

```python
import mqtools as mq


q_star = mq.Quiver.star(2, [[1, 1], [1, 1], [1]])
branches = mq.decompose_branches(q_star, 0)
groups = mq.group_isomorphic_branches(q_star, branches)
print(
    "Isomorphism classes:", [(sorted(rep), len(maps)) for rep, maps in groups]
)
```

```text
Isomorphism classes: [([0, 1, 2], 2), ([0, 5], 1)]
```

---

## 5. Gauging, Haar Measures & Bifundamental Characters

<a id="mqtools.integrate_series"></a>

### 5.1 `integrate_series`

```python
mqtools.integrate_series(
    series: SeriesResult | sp.Expr,
    group: str | None = None,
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

We gauge continuous or finite flavor symmetries on any refined series with `integrate_series`. For a compact Lie group $G_F$, setting `vector_factor=True` inserts the $F$-term factor $\mathrm{PE}[-\chi_{\text{adj}(G_F)}\, t]$ (or $t^2$ under doubled $R$-charge) and integrates over the maximal torus against the Haar kernel $\Delta_{+, G_F}$. Integrating a node-refined series over $\mathrm{U}(N)$ thus decouples that flavor node as a gauge vertex, whereas fixing its baryonic $\mathrm{U}(1)$ fugacity to $1$ beforehand gauges $\mathrm{SU}(N)$. Finite groups work on the same series. For cyclic, permutation ($S_n$ or $A_n$), or binary polyhedral ($\mathrm{BD}_n$, $\mathrm{BT}$, $\mathrm{BO}$, $\mathrm{BI} \subset \mathrm{SU}(2)$) groups—as well as custom conjugacy-class tables and character weights—the $\rho$-isotypic Molien projection is

$$
\mathrm{HS}_\rho^\Gamma(t) = \frac{1}{\lvert\Gamma\rvert} \sum_{C \subset \Gamma} \lvert C\rvert\, \overline{\chi_\rho(C)}\, \mathrm{HS}\!\big(t, g(C)\cdot \boldsymbol{z}\big) \, ,
$$

where $g(C)$ is a representative of the conjugacy class $C \subset \Gamma$ and $\chi_\rho$ is the character of $\rho$ (with $\chi_\rho = 1$ when projecting onto $\Gamma$-invariants). Projecting the $\mathbb{C}^2$ doublet $\mathrm{PE}[\chi_{[1]}^{\mathfrak{su}(2)}(z)\, t^{1/2}]$ over $\mathrm{BD}_2$ ($\lvert\mathrm{BD}_2\rvert = 8$) gives the $D_4$ Kleinian singularity $\mathbb{C}^2 / \mathrm{BD}_2$.

```python
import mqtools as mq


chi = mq.irrep_character("A1", [1], fugacities="z")
c2 = mq.pe(chi, order=4, degree=0.5)
klein_d4 = mq.integrate_series(c2, group="BD2", fugacities="z")
print("C^2 / BD_2 HS:", klein_d4)
```

```text
C^2 / BD_2 HS: 1 + 2*t**2 + t**3 + 3*t**4
```

---

<a id="mqtools.haar_measure"></a>

### 5.2 `haar_measure`

```python
mqtools.haar_measure(
    algebra: str | RootSpace,
    rank: int | None = None,
    epsilon: int = 0,
    fugacity_prefix: str = "z",
    slansky: bool = False,
) -> tuple[SeriesResult, list[sp.Symbol]]
```

`haar_measure` returns the Haar kernel $\Delta_{+, G}(\boldsymbol{z}) = \prod_{\alpha \in \Phi^+(G)} (1 - \boldsymbol{z}^\alpha)$ over positive roots together with its torus fugacities. In two-argument calls, the integer rank specifies the defining dimension $N$ for $\mathrm{U}(N)$ and $\mathrm{SU}(N)$ ($N$ and $N - 1$ torus coordinates, respectively) and the half-dimension $r = \lfloor M/2 \rfloor$ for orthogonal groups (with $\epsilon = 1$ selecting $\mathrm{SO}(2r+1)$), whereas symplectic and Cartan-labeled algebras take the Cartan rank $r$. We can also pass group strings such as `"SU(3)"` or [`RootSpace`](lie_algebras.md#mqtools.RootSpace) objects.

Out-of-range ranks raise a `ValueError`, while unrecognized algebra names raise a `NotImplementedError`.

```python
import mqtools as mq


mu_su3, vars_su3 = mq.haar_measure("SU(3)", fugacity_prefix="z")
print("Variables:", vars_su3, "| Measure:", mu_su3)
```

```text
Variables: [z_1, z_2] | Measure: (1 - z_2**2/z_1)*(-z_1*z_2 + 1)*(-z_1**2/z_2 + 1)
```

---

<a id="mqtools.get_dynkin"></a>

### 5.3 `get_dynkin`

```python
mqtools.get_dynkin(
    algebra: str,
    rank: int | str | None = None,
    irrep: str = "fundamental",
    slansky: bool = False,
) -> list[int]
```

For a classical or exceptional Lie algebra, `get_dynkin` returns the highest-weight Dynkin labels `[a_1, ..., a_r]` of the fundamental, antifundamental, adjoint, or singlet representation in Bourbaki node ordering (or Slansky ordering when `slansky=True`). In two-argument unitary calls, `rank` specifies the defining dimension $N$ rather than $N - 1$.

```python
import mqtools as mq


print("SU(4) fund:", mq.get_dynkin("SU(4)", irrep="fundamental"))
print("SU(4) adj: ", mq.get_dynkin("SU(4)", irrep="adjoint"))
print("E6 adj:    ", mq.get_dynkin("E6", irrep="adjoint"))
```

```text
SU(4) fund: [1, 0, 0]
SU(4) adj:  [1, 0, 1]
E6 adj:     [0, 1, 0, 0, 0, 0]
```

---

<a id="mqtools.higgs_bifundamental_character"></a>

### 5.4 `higgs_bifundamental_character`

```python
mqtools.higgs_bifundamental_character(
    u_algebra: str,
    u_highest_weight: Sequence[int] | Mapping[str, Any] | int | str = "fundamental",
    v_algebra: str | Any = None,
    v_highest_weight: Sequence[int] | Mapping[str, Any] | int | str | Any = None,
    u_fugacities: Sequence[Any] | str | Any = None,
    v_fugacities: Sequence[Any] | str | Any = None,
    slansky: bool = False,
) -> SeriesResult
```

On an edge coupling gauge or flavor algebras $\mathfrak{g}_u$ and $\mathfrak{g}_v$, `higgs_bifundamental_character` computes the hypermultiplet character $\chi_{R_u}^{\mathfrak{g}_u}(\boldsymbol{u})\, \chi_{\bar{R}_v}^{\mathfrak{g}_v}(\boldsymbol{v}) + \chi_{\bar{R}_u}^{\mathfrak{g}_u}(\boldsymbol{u})\, \chi_{R_v}^{\mathfrak{g}_v}(\boldsymbol{v})$ as a [`SeriesResult`](series_result.md#mqtools.SeriesResult). Fundamental representations are used whenever weight vectors are omitted. Passing `1` for an endpoint fugacity list replaces its character by the Weyl dimension, while omitting `v_algebra` raises a `ValueError`.

```python
import mqtools as mq


chi_dim = mq.higgs_bifundamental_character(
    "SU(2)", "SU(3)", u_fugacities=1, v_fugacities=1
)
chi_ref = mq.higgs_bifundamental_character("SU(2)", "U(1)", "u", "v")
print("Unrefined dim:", chi_dim, "| Refined:", chi_ref)
```

```text
Unrefined dim: 12 | Refined: u_1*v + u_1/v + v/u_1 + 1/(u_1*v)
```

---

## 6. Series Manipulation, Characters, HWGs & Export

<a id="mqtools.unrefine"></a>

### 6.1 `unrefine`

```python
mqtools.unrefine(
    hs: SeriesResult | sp.Expr,
    *nodes_or_fugacities: Any,
    **subs: Any,
) -> SeriesResult
```

`unrefine` specializes all (or selected) flavor and topological fugacities or quiver node indices in `hs` to $1$ while keeping the $R$-charge variable $t$; see also [`SeriesResult.unrefine`](series_result.md#mqtools.SeriesResult.unrefine). Symbolic Weyl characters reduce to their representation dimensions.

```python
import mqtools as mq


hs = mq.hilbert_series_coulomb_branch(mq.Quiver("1-[2]"), order=2, refined=True)
print("Refined:  ", hs)
print("Unrefined:", mq.unrefine(hs))
```

```text
Refined:   1 + (z0 + 1 + 1/z0)*t + (z0**2 + z0 + 1 + 1/z0 + z0**(-2))*t**2
Unrefined: 1 + 3*t + 5*t**2
```

---

<a id="mqtools.collect_expansion"></a>

### 6.2 `collect_expansion`

```python
mqtools.collect_expansion(
    expr: Any,
    grading_var: str | sp.Symbol | None = None,
) -> SeriesResult
```

`collect_expansion` collects a symbolic expression or coefficient sequence in ascending powers of `grading_var` (`t` when omitted) and simplifies fugacity exponents inside each graded coefficient, returning a [`SeriesResult`](series_result.md#mqtools.SeriesResult).

```python
import mqtools as mq


t, y = mq.symbols("t y")
messy = 1 + t * y**2 + 5 * t**2 + t + t / y**2
print(mq.collect_expansion(messy, grading_var=t))
```

```text
1 + (y**2 + 1 + y**(-2))*t + 5*t**2
```

---

<a id="mqtools.omega_z2_replace"></a>

### 6.3 `omega_z2_replace`

```python
mqtools.omega_z2_replace(
    expr: Any,
    omega_var: str | sp.Symbol = "w",
) -> SeriesResult
```

In orthosymplectic and $\mathbb{Z}_2^{\mathcal{C}}$-graded series, `omega_z2_replace` reduces integer powers of a $\mathbb{Z}_2$ fugacity `omega_var` modulo $w^2 = 1$ ($w^{2k} \mapsto 1$, $w^{2k+1} \mapsto w$), leaving all other fugacities unchanged.

```python
import mqtools as mq


t, w = mq.symbols("t w")
expr = 1 + (2 + w**3) * t + (3 + w**2 + w**4) * t**2
print(mq.omega_z2_replace(expr, omega_var="w"))
```

```text
1 + (w + 2)*t + 5*t**2
```

---

<a id="mqtools.rewrite_in_fugacities"></a>

### 6.4 `rewrite_in_fugacities`

```python
mqtools.rewrite_in_fugacities(
    series: Any,
    fugacity_map: Any,
    fugacities: Any = None,
    target_fugacities: Any = None,
    slansky: bool = False,
) -> Any
```

We map a refined series or coefficient list into fundamental-weight fugacities with `rewrite_in_fugacities`, accepting a substitution dictionary, an [`AlgebraMatch`](lie_algebras.md#mqtools.AlgebraMatch), or a Cartan--Killing string whose root isomorphism is identified from the spin-$1$ adjoint character. Unmatched root systems raise a `ValueError`, whereas invalid map arguments raise a `TypeError`.

```python
import mqtools as mq


hs = mq.hilbert_series_coulomb_branch(mq.t_su(3), order=1, refined=True)
rew = mq.rewrite_in_fugacities(hs, "A2")
print("Rewritten spin-1:", rew[1])
```

```text
Rewritten spin-1: y1**2/y2 + y1*y2 + y1/y2**2 + 2 + y2**2/y1 + 1/(y1*y2) + y2/y1**2
```

---

<a id="mqtools.decompose_series_characters"></a>

### 6.5 `decompose_series_characters`

```python
mqtools.decompose_series_characters(
    series: Any,
    fugacities: Any = None,
    algebra: Any = None,
    grading_var: str | sp.Symbol | None = None,
    slansky: bool = False,
    order: int | float | None = None,
    max_t: int | float | None = None,
    max_order: int | float | None = None,
    _return_deg_pairs: bool = False,
) -> Any
```

We decompose each $t$-graded coefficient of a refined series (or coefficient list) into irreducible Weyl characters of `algebra` represented by [`RepSum`](lie_algebras.md#mqtools.RepSum) sums with `decompose_series_characters`, supporting both explicit fugacity lists and the two-argument `(series, algebra)` shorthand.

Omitting the Lie algebra when none is stored on `series` raises a `ValueError`.

```python
import mqtools as mq


hs = mq.hilbert_series_coulomb_branch(mq.Quiver("1-[2]"), order=2, refined=True)
rew = mq.rewrite_in_fugacities(hs, "A1")
print(mq.decompose_series_characters(rew, "A1"))
```

```text
[1, 1*(2,), 1*(4,)]
```

---

<a id="mqtools.highest_weight_generating_function"></a>

### 6.6 `highest_weight_generating_function`

```python
mqtools.highest_weight_generating_function(
    series: Any,
    hw_fugacities: Any = "m",
    grading_var: str | sp.Symbol | None = None,
    algebra: Any = None,
    fugacities: Any = None,
    slansky: bool | None = None,
    order: int | float | None = None,
    max_t: int | float | None = None,
    max_order: int | float | None = None,
) -> SeriesResult
```

From a character-decomposed series or a refined series paired with `algebra`, `highest_weight_generating_function` constructs

$$
\mathrm{HWG}(t, \boldsymbol{\mu}) = \sum_{k,\, \boldsymbol{\lambda}} c_{k, \boldsymbol{\lambda}} \left(\prod_{i=1}^r \mu_i^{\lambda_i}\right) t^k \, ,
$$

where $\mu_i$ are Dynkin-label fugacities and $c_{k, \boldsymbol{\lambda}}$ counts copies of the irreducible representation of highest weight $\boldsymbol{\lambda}$ at degree $t^k$. Omitting `algebra` on an undecomposed series raises a `ValueError`. On $\overline{\mathcal{O}}_{\min}(\mathfrak{sl}_3)$, we obtain $\mathrm{PE}[m_{1,1} m_{1,2} t]$.

```python
import mqtools as mq


hs = mq.hilbert_series_coulomb_branch(
    mq.affine_dynkin_quiver("A2"), order=3, refined=True
)
rew = mq.rewrite_in_fugacities(hs, "A2")
hwg = mq.highest_weight_generating_function(rew, algebra="A2")
print("O_min(sl3) HWG:", hwg)
```

```text
O_min(sl3) HWG: 1 + m1_1*m1_2*t + m1_1**2*m1_2**2*t**2 + m1_1**3*m1_2**3*t**3
```

---

<a id="mqtools.hwg_to_hs"></a>

### 6.7 `hwg_to_hs`

```python
mqtools.hwg_to_hs(
    expr: Any,
    algebra: Any = None,
    hw_fugacities: Any = "m",
    fugacities: Any = None,
    grading_var: str | sp.Symbol | None = None,
    order: int | float | None = None,
    as_list: bool = False,
    max_t: int | float | None = None,
    max_order: int | float | None = None,
    slansky: bool | None = None,
) -> SeriesResult | list
```

Conversely, `hwg_to_hs` expands a polynomial, rational, or string HWG up to degree `order` in $t$ by replacing each highest-weight monomial $\prod_{i=1}^r \mu_i^{\lambda_i}$ with the Weyl character $\chi_{\boldsymbol{\lambda}}(\boldsymbol{z})$ of `algebra` (raising a `ValueError` if no algebra is given or stored on the input).

```python
import mqtools as mq


t, m1, m2 = mq.symbols("t m1 m2")
hwg = 1 / (1 - m1 * m2 * t)
hs = mq.hwg_to_hs(hwg, algebra="A2", hw_fugacities=[m1, m2], order=3)
print("Unrefined O_min(sl3) HS:", hs.unrefine())
```

```text
Unrefined O_min(sl3) HS: 1 + 8*t + 27*t**2 + 64*t**3
```

---

<a id="mqtools.to_latex"></a>

### 6.8 `to_latex`

```python
mqtools.to_latex(
    expr: Any,
    grading_var: str | sp.Symbol | None = None,
) -> str
```

`to_latex` formats a series, SymPy expression, or coefficient sequence in ascending powers of `grading_var` as a LaTeX string, keeping leading signs positive in the denominator while writing subscripted fugacities and `\chi` notation for Weyl characters.

```python
import mqtools as mq


hs = mq.hilbert_series_coulomb_branch(
    mq.affine_dynkin_quiver("A2"), order=6
).resum()
print(mq.to_latex(hs))
```

```text
\frac{1 + 4 t + t^{2}}{\left(1 - t\right)^{4}}
```

---

<a id="mqtools.to_mathematica"></a>

### 6.9 `to_mathematica`

```python
mqtools.to_mathematica(
    expr: Any,
    grading_var: str | sp.Symbol | None = None,
) -> str
```

`to_mathematica` exports a series or symbolic expression in ascending powers of `grading_var` in Wolfram Language syntax, formatting numbered fugacities as `z[i]` while leaving unnumbered names untouched.

```python
import mqtools as mq


hs = mq.hilbert_series_coulomb_branch(mq.Quiver("1-[2]"), order=6).resum()
print(mq.to_mathematica(hs))
```

```text
(1 + t)/(1 - t)^2
```

---

## 7. Hall--Littlewood Polynomials, Slodowy Slices & Class S Indices

<a id="mqtools.hall_littlewood_polynomial"></a>

### 7.1 `hall_littlewood_polynomial`

```python
mqtools.hall_littlewood_polynomial(
    algebra: str | RootSpace,
    weight: Sequence[int],
    *,
    order: int | float = 10,
    fugacities: Sequence[Any] | Mapping[int, Any] | None = None,
    refined: bool = True,
    basis: str = "orthogonal",
    double_charge: bool = False,
    grading_var: Any = "t",
    slansky: bool | None = None,
    max_weyl_terms: int = 250000,
) -> SeriesResult
```

We compute the normalized Hall--Littlewood polynomial of $\mathrm{U}(N)$ or any simple Lie algebra $G$ from $A_r$ to $E_8$ at a dominant weight $\boldsymbol{\lambda}$ with `hall_littlewood_polynomial`, which is defined as

$$
P_{\boldsymbol{\lambda}}^G(\mathbf{x}; t) = \frac{1}{W_{\boldsymbol{\lambda}}(t)} \sum_{w \in \mathcal{W}_G} w\!\left(\mathbf{x}^{\boldsymbol{\lambda}} \prod_{\alpha \in \Phi^+} \frac{1 - t\,\mathbf{x}^{-\alpha}}{1 - \mathbf{x}^{-\alpha}}\right) \, , \qquad W_{\boldsymbol{\lambda}}(t) = \sum_{w \in \mathcal{W}_{\boldsymbol{\lambda}}} t^{\ell(w)} \, ,
$$

where $\Phi^+$ denotes the positive roots of $G$ and $\mathcal{W}_{\boldsymbol{\lambda}} \subseteq \mathcal{W}_G$ is the stabilizer of $\boldsymbol{\lambda}$ with Poincaré polynomial $W_{\boldsymbol{\lambda}}(t)$. On $\mathrm{U}(N)$, dynamic programming over Gelfand--Tsetlin horizontal strips constructs $P_{\boldsymbol{\lambda}}^{\mathrm{U}(N)}(\mathbf{x}; t)$ without Weyl denominators; on general root systems, Kostant--Weyl character straightening followed by polynomial division by $W_{\boldsymbol{\lambda}}(t)$ avoids intermediate root poles even when fugacities are specialized (`refined=False`). The Hall--Littlewood variable $t_{\mathrm{HL}} = \tau^2$ equals $t$ when `double_charge=False`, whereas `double_charge=True` sets $t_{\mathrm{HL}} = t^2$.

##### Parameters

- **`algebra`** (`str | RootSpace`): Unitary group or simple Lie algebra (`"U(N)"`, `"SU(N)"`, `"SO(M)"`, `"USp(2N)"`, `"A_r"`--`"E8"`, or a [`RootSpace`](lie_algebras.md#mqtools.RootSpace)).
- **`weight`** (`Sequence[int]`): Dominant weight $\boldsymbol{\lambda}$ in `"orthogonal"` or `"dynkin"` coordinates.
- **`order`** (`int | float`, default `10`): Conformal-dimension truncation bound $\Delta \le \text{order}$.
- **`fugacities`** (`Sequence[Any] | Mapping[int, Any] | None`, default `None`): Custom Cartan fugacity symbols or expressions.
- **`refined`** (`bool`, default `True`): Keep Cartan fugacities when `True`, or set $x_i \to 1$ when `False`.
- **`basis`** (`str`, default `"orthogonal"`): Weight and fugacity coordinate basis (`"orthogonal"` or `"dynkin"`).
- **`double_charge`** (`bool`, default `False`): Rescale $t_{\mathrm{HL}} \mapsto t^2$ when `True`.
- **`grading_var`** (`Any`, default `"t"`): Grading variable name or SymPy symbol.
- **`slansky`** (`bool | None`, default `None`): Slansky Dynkin numbering override in `"dynkin"` basis.
- **`max_weyl_terms`** (`int`, default `250000`): Upper bound on Kostant--Weyl terms before raising `MemoryError`.

##### Returns

- **`SeriesResult`**: Normalized Hall--Littlewood polynomial $P_{\boldsymbol{\lambda}}^G(\mathbf{x}; t)$.

```python
import mqtools as mq


p_u2 = mq.hall_littlewood_polynomial("U(2)", [2, 0], order=3)
p_a2 = mq.hall_littlewood_polynomial(
    "A2", [1, 1], basis="dynkin", order=2, refined=False
)
print("P_[2,0]^U(2):", p_u2)
print("P_[1,1]^A_2 :", p_a2)
```

```text
P_[2,0]^U(2): x1**2 + x1*x2 + x2**2 - x1*x2*t
P_[1,1]^A_2 : 8 - t - t**2
```

---

<a id="mqtools.dual_hall_littlewood_polynomial"></a>

### 7.2 `dual_hall_littlewood_polynomial`

```python
mqtools.dual_hall_littlewood_polynomial(
    algebra: str | RootSpace,
    weight: Sequence[int],
    *,
    sigma: Sequence[int] | str | NilpotentOrbit | None = None,
    order: int | float = 10,
    fugacities: Sequence[Any] | Mapping[int, Any] | None = None,
    refined: bool = True,
    basis: str = "orthogonal",
    double_charge: bool = False,
    grading_var: Any = "t",
    slansky: bool | None = None,
    max_weyl_terms: int = 250000,
) -> SeriesResult
```

Given a Levi subgroup $L(\sigma) \subseteq G$ determined by a nilpotent orbit or partition $\sigma$ and a $\mathcal{W}_{L(\sigma)}$-invariant weight $\mathbf{n}$, `dual_hall_littlewood_polynomial` computes the modified dual Hall--Littlewood polynomial

$$
\widehat{Q}_{\sigma, G}^{\mathbf{n}}(\mathbf{x}; t) = \sum_{w \in \mathcal{W}_G / \mathcal{W}_{L(\sigma)}} w\!\left(\mathbf{x}^{\mathbf{n}} \prod_{\alpha \in \Phi^+ \setminus \Phi_{L(\sigma)}^+} \frac{1 - t\,\mathbf{x}^{-\alpha}}{1 - \mathbf{x}^{-\alpha}}\right) \, .
$$

Here, $\Phi_{L(\sigma)}^+ \subseteq \Phi^+$ is the positive-root system of $L(\sigma)$. When `sigma=None` (or $\sigma$ is the trivial orbit, so that $L(\sigma)$ reduces to the maximal torus), $\widehat{Q}_{\sigma, G}^{\mathbf{n}}(\mathbf{x}; t)$ coincides with the unnormalized dual Hall--Littlewood polynomial $\Psi_G^{\mathbf{n}}(\mathbf{x}; t) = W_{\mathbf{n}}(t)\, P_{\mathbf{n}}^G(\mathbf{x}; t)$ (`arXiv:1403.0585`), satisfying $\Psi_G^{\mathbf{0}}(\mathbf{x}; t) = \prod_{i=1}^r (1 - t^{d_i(G)})/(1 - t)$ at zero weight.

##### Parameters

- **`algebra`** (`str | RootSpace`): Unitary group or simple Lie algebra (`"U(N)"`, `"A_r"`--`"E8"`, or a [`RootSpace`](lie_algebras.md#mqtools.RootSpace)).
- **`weight`** (`Sequence[int]`): Dominant $\mathcal{W}_{L(\sigma)}$-invariant weight $\mathbf{n}$ in `"orthogonal"` or `"dynkin"` coordinates.
- **`sigma`** (`Sequence[int] | str | NilpotentOrbit | None`, default `None`): Partition, Bala--Carter label, or [`NilpotentOrbit`](nilpotent_orbits.md#mqtools.NilpotentOrbit) fixing the Levi subgroup $L(\sigma)$ (`None` selects the trivial Levi).
- **`order`**, **`fugacities`**, **`refined`**, **`basis`**, **`double_charge`**, **`grading_var`**, **`slansky`**, **`max_weyl_terms`**: Truncation bound, custom fugacities, Cartan refinement flag, weight basis (`"orthogonal"` or `"dynkin"`), doubled $R$-charge grading, grading symbol, Slansky numbering override, and Kostant--Weyl term cap.

##### Returns

- **`SeriesResult`**: Dual Hall--Littlewood polynomial $\widehat{Q}_{\sigma, G}^{\mathbf{n}}(\mathbf{x}; t)$ (or $\Psi_G^{\mathbf{n}}(\mathbf{x}; t)$ when `sigma` is trivial).

```python
import mqtools as mq


q_a1 = mq.dual_hall_littlewood_polynomial("A1", [2], basis="dynkin", order=2)
q_lev = mq.dual_hall_littlewood_polynomial(
    "U(3)", [1, 1, -2], sigma=[2, 1], order=3, refined=False
)
print("Psi_A1^[2]     :", q_a1)
print("Q_hat_[2,1]^U3 :", q_lev)
```

```text
Psi_A1^[2]     : z1**2 + 1 + z1**(-2) - t
Q_hat_[2,1]^U3 : 10 - 25*t + 21*t**2 - 7*t**3
```

---

<a id="mqtools.slodowy_slice_hs"></a>

### 7.3 `slodowy_slice_hs`

```python
mqtools.slodowy_slice_hs(
    algebra: str | RootSpace,
    orbit: Sequence[int] | str | NilpotentOrbit,
    *,
    background_flux: Sequence[int] | None = None,
    spinor: str | int | None = None,
    order: int | float = 10,
    refined: bool = True,
    fugacities: Sequence[Any] | Mapping[int, Any] | None = None,
    basis: str = "dynkin",
    double_charge: bool = False,
    grading_var: Any = "t",
    slansky: bool | None = None,
    max_weyl_terms: int = 250000,
) -> SeriesResult
```

Let us consider a nilpotent orbit $\rho \subset \mathcal{N}_G$ of a classical or exceptional Lie algebra $G$. In the presence of a background magnetic flux $\mathbf{n}$ for $G^\vee$, `slodowy_slice_hs` computes the Hilbert series of the nilpotent Slodowy slice $\mathcal{S}_{\mathcal{N}, \rho}^G = \mathcal{S}_\rho \cap \mathcal{N}_G$ (matching the Coulomb branch of $T_\rho[G^\vee]$), which reads

$$
\mathrm{HS}\!\left(\mathcal{S}_{\mathcal{N}, \rho}^G;\, \mathbf{y}, t; \mathbf{n}\right) = t^{\delta(\mathbf{n})}\, (1 - t)^r\, K_\rho^G(\mathbf{y}; t)\, \Psi_G^{\mathbf{n}}\!\left(\mathbf{a}_\rho(t^{1/2}, \mathbf{y});\, t\right) \, .
$$

Here, $r = \mathrm{rk}(G)$ denotes the Cartan rank of $G$. When `background_flux=None` (so that $\mathbf{n} = \mathbf{0}$), $\Psi_G^{\mathbf{0}}$ gives the Casimir numerators of $G$ and the formula reduces to the complete-intersection product $K_\rho^G(\mathbf{y}; t)\prod_{i=1}^r (1 - t^{d_i(G)})$, where $K_\rho^G(\mathbf{y}; t)$ is the plethystic exponential over the $\mathfrak{su}(2)_\rho \times \mathfrak{f}_\rho$ decomposition of $\mathfrak{g}$. The `spinor` option selects between the `"I"` and `"II"` orbit branches whenever $\rho$ is a very-even $D_{2m}$ partition.

##### Parameters

- **`algebra`** (`str | RootSpace`): Classical or exceptional Lie algebra $G$ (`"U(N)"`, `"SU(N)"`, `"SO(M)"`, `"USp(2N)"`, `"A_r"`--`"E8"`, or a [`RootSpace`](lie_algebras.md#mqtools.RootSpace)).
- **`orbit`** (`Sequence[int] | str | NilpotentOrbit`): Nilpotent orbit $\rho$ of $G$ given as a partition, Bala--Carter label, or [`NilpotentOrbit`](nilpotent_orbits.md#mqtools.NilpotentOrbit).
- **`background_flux`** (`Sequence[int] | None`, default `None`): Dominant background magnetic flux $\mathbf{n}$ for $G^\vee$ in `basis` coordinates (`None` sets $\mathbf{n} = \mathbf{0}$).
- **`spinor`** (`str | int | None`, default `None`): Spinor branch selector (`"I"`, `"II"`, `1`, or `2`) for very-even $D_{2m}$ orbits.
- **`order`**, **`refined`**, **`fugacities`**, **`basis`**, **`double_charge`**, **`grading_var`**, **`slansky`**, **`max_weyl_terms`**: Truncation bound, commutant flavor refinement flag, custom fugacities, coordinate basis (default `"dynkin"`), doubled $R$-charge grading, grading symbol, Slansky numbering override, and Kostant--Weyl term cap.

##### Returns

- **`SeriesResult`**: Hilbert series of $\mathcal{S}_{\mathcal{N}, \rho}^G$ truncated to degree `order`.

```python
import mqtools as mq


s_g2 = mq.slodowy_slice_hs("G2", "G2(a1)", order=4, refined=False)
s_e6 = mq.slodowy_slice_hs("E6", "E6(a1)", order=3, refined=False)
print("S_{N, G2(a1)} :", s_g2)
print("S_{N, E6(a1)} :", s_e6)
```

```text
S_{N, G2(a1)} : 1 + 2*t**2 + t**3 + 3*t**4
S_{N, E6(a1)} : 1 + t**3
```

---

<a id="mqtools.t_rho_sigma_coulomb_hs"></a>

### 7.4 `t_rho_sigma_coulomb_hs`

```python
mqtools.t_rho_sigma_coulomb_hs(
    algebra: str | RootSpace,
    rho: Sequence[int] | str | NilpotentOrbit | None = None,
    sigma: Sequence[int] | None = None,
    *,
    background_flux: Sequence[int] | None = None,
    ortho_global_form: str | None = None,
    spinor: str | int | None = None,
    order: int | float = 10,
    refined: bool = True,
    fugacities: Sequence[Any] | Mapping[int, Any] | None = None,
    basis: str = "orthogonal",
    double_charge: bool = False,
    grading_var: Any = "t",
    warn: bool = True,
    max_weyl_terms: int = 250000,
) -> SeriesResult
```

We obtain the Coulomb-branch Hilbert series of a Gaiotto--Witten theory $T_\rho^\sigma[G_{\text{label}}]$ with flavor-head group $G_{\text{label}} = G^\vee$ from `t_rho_sigma_coulomb_hs` as

$$
\mathrm{HS}_C\!\left(T_\rho^\sigma[G^\vee];\, \mathbf{y}, t; \mathbf{n}\right) = t^{\tfrac{1}{2} p_\sigma(\mathbf{n})}\, (1 - t)^r\, K_\rho^G(\mathbf{y}; t)\, \widehat{Q}_{\sigma, G}^{\mathbf{n}}\!\left(\mathbf{a}_\rho(t^{1/2}, \mathbf{y});\, t\right) \, ,
$$

where $\rho$ is an orbit of the Langlands dual $G$, while $\sigma$ specifies the Levi subgroup $L(\sigma) \subseteq G$ and $p_\sigma(\mathbf{n})$ denotes the signed-block dimension exponent of the background flux $\mathbf{n}$. Even when the electric quiver of $T_\rho^\sigma[G^\vee]$ is bad—so that the naive monopole sum over gauge nodes diverges—the dual root-lattice formula remains convergent and reproduces the Slodowy intersection on $\mathcal{M}_C$. We instead delegate zero-flux evaluation ($\mathbf{n} = \mathbf{0}$) to the Higgs-branch integral of the 3d mirror $T_\sigma^\rho[G]$ in the five orthosymplectic regimes that fall outside the Hall--Littlewood Levi ansatz.

##### Parameters

- **`algebra`** (`str | RootSpace`): Flavor-head group label $G_{\text{label}} = G^\vee$ (`"U(N)"`, `"SU(N)"`, `"SO(2N)"`, `"SO(2N+1)"`, `"USp(2N)"`, `"USp'(2N)"`, or `"A_r"`--`"E8"`).
- **`rho`** (`Sequence[int] | str | NilpotentOrbit | None`, default `None`): Partition or nilpotent orbit of $G = G_{\text{label}}^\vee$ (`None` selects the trivial orbit).
- **`sigma`** (`Sequence[int] | None`, default `None`): Partition or Bala--Carter label of $G_{\text{label}} = G^\vee$ (`None` selects the trivial orbit).
- **`background_flux`** (`Sequence[int] | None`, default `None`): Background magnetic flux $\mathbf{n}$ for the unbroken $\sigma$-commutant flavor group (`None` sets $\mathbf{n} = \mathbf{0}$).
- **`ortho_global_form`** (`str | None`, default `None`): Orthosymplectic global-form selector (`"O+"` or `"SO"`).
- **`spinor`** (`str | int | None`, default `None`): Spinor branch (`"I"` or `"II"`) on very-even $D_{2m}$ orbits.
- **`order`**, **`refined`**, **`fugacities`**, **`basis`**, **`double_charge`**, **`grading_var`**, **`warn`**, **`max_weyl_terms`**: Truncation bound, flavor refinement flag, custom fugacities, coordinate basis (default `"orthogonal"`), doubled $R$-charge grading, grading symbol, warning toggle, and Kostant--Weyl term cap.

##### Returns

- **`SeriesResult`**: Coulomb-branch Hilbert series of $T_\rho^\sigma[G_{\text{label}}]$.

```python
import mqtools as mq


hs_su3 = mq.t_rho_sigma_coulomb_hs(
    "SU(3)", rho=[1, 1, 1], sigma=[2, 1], order=3, refined=False
)
hs_g2 = mq.t_rho_sigma_coulomb_hs(
    "G2", rho="0", sigma="A1", order=3, refined=False
)
print("T_[1,1,1]^[2,1](SU(3)) :", hs_su3)
print("T_0^A1(G2)             :", hs_g2)
```

```text
T_[1,1,1]^[2,1](SU(3)) : 1 + 8*t + 27*t**2 + 64*t**3
T_0^A1(G2)             : 1 + 14*t + 104*t**2 + 539*t**3
```

---

<a id="mqtools.hilbert_series_star_quiver"></a>

### 7.5 `hilbert_series_star_quiver`

```python
mqtools.hilbert_series_star_quiver(
    central_algebra: str | RootSpace,
    legs: Sequence[Any],
    *,
    genus: int = 0,
    extra_fundamentals: int = 0,
    central_antisymmetrics: int = 0,
    free_twisted_hypers: int = 0,
    central_global_form: str | None = None,
    central_quotient: int = 1,
    baryonic_flux: int | bool | None = None,
    order: int | float = 10,
    refined: bool = True,
    double_charge: bool = False,
    grading_var: Any = "t",
    warn: bool = True,
    max_weyl_terms: int = 250000,
) -> SeriesResult
```

Let us now consider a 3d $\mathcal{N}=4$ star-shaped quiver built by gluing $n$ untwisted or twisted $T_{\rho^{(a)}}[G_a]$ legs onto a central gauge node $G_{\text{cent}}$ with $g$ adjoint loops. Since every leg collapses into its Hall--Littlewood factor, `hilbert_series_star_quiver` sums over the central Weyl chamber alone (`arXiv:1403.0585`), and we obtain

$$
\mathrm{HS}_C(Q_{\text{star}}; t, \mathbf{y}) = \sum_{\mathbf{m} \in \Lambda_m(G_{\text{cent}}) / \mathcal{W}} t^{\Delta_{\text{cent}}(\mathbf{m})}\, P_{G_{\text{cent}}}(t; \mathbf{m}) \prod_{a=1}^n \mathcal{H}_{\rho^{(a)}}^{G_a^\vee}\!\left(\mathbf{m}\rvert_{G_a};\, \mathbf{y}_a, t\right) \, .
$$

Here, $\Delta_{\text{cent}}(\mathbf{m})$ accounts for the central vector multiplet together with the $g$ adjoint loops and any fundamental or antisymmetric hypermultiplets attached to the center. Because each leg is replaced by $\mathcal{H}_{\rho^{(a)}}^{G_a^\vee}$, exceptional Class $\mathcal{S}$ 3d mirrors (including twisted $D_N \to B_{N-1}$, $A_{2r-1} \to C_r$, $A_{2n}$, $E_6 \to F_4$, and $D_4 \to G_2$ fixtures) reduce to a finite-simplex sum of rank $\mathrm{rk}(G_{\text{cent}})$.

##### Parameters

- **`central_algebra`** (`str | RootSpace`): Central gauge group or Lie algebra (`"U(N)"`, `"SU(N)"`, `"SO(M)"`, `"USp(2N)"`, or `"A_r"`--`"E8"`).
- **`legs`** (`Sequence[Any]`): Sequence of $T_\rho[G]$ leg partitions, Bala--Carter labels, or `(twist_algebra, partition_or_orbit)` pairs.
- **`genus`** (`int`, default `0`): Number of adjoint hypermultiplet loops $g \ge 0$ on the central gauge node.
- **`extra_fundamentals`** (`int`, default `0`): Additional fundamental flavors attached to the central node.
- **`central_antisymmetrics`** (`int`, default `0`): Antisymmetric hypermultiplets on the central node.
- **`free_twisted_hypers`** (`int`, default `0`): Decoupled free twisted hypermultiplets multiplying the series by $(1 - t^{1/2})^{-2 h_{\text{tw}}}$.
- **`central_global_form`** (`str | None`, default `None`): Global form of the central gauge group (`"Spin"`, `"SO"`, `"O+"`, `"SU"`, `"PSU"`, etc.).
- **`central_quotient`** (`int`, default `1`): Cyclic center-quotient order $k \ge 1$ on unitary central nodes.
- **`baryonic_flux`** (`int | bool | None`, default `None`): When central $\mathrm{SU}(N)$ nodes are present, fixes a $\mathrm{U}(1)_B$ flux or enables baryonic fugacities.
- **`order`**, **`refined`**, **`double_charge`**, **`grading_var`**, **`warn`**, **`max_weyl_terms`**: Sets the conformal-dimension truncation bound, leg and topological refinement flag, doubled $R$-charge grading, grading symbol, warning toggle, and Kostant--Weyl term cap.

##### Returns

- **`SeriesResult`**: Truncated Coulomb-branch Hilbert series of $Q_{\text{star}}$ up to degree `order` in $t$, where `refined=True` keeps leg and topological fugacities.

```python
import mqtools as mq


hs_e6 = mq.hilbert_series_star_quiver(
    "SU(3)", [[1, 1, 1]] * 3, order=2, refined=False
)
hs_tw = mq.hilbert_series_star_quiver(
    "USp(4)",
    [("B2", [1] * 5), ("B2", [1] * 5), ("A3", [2, 2])],
    order=2,
    refined=False,
)
print("E6 star     :", hs_e6)
print("Twisted A3  :", hs_tw)
```

```text
E6 star     : 1 + 78*t + 2430*t**2
Twisted A3  : 1 + 39*t + 878*t**2
```

---

<a id="mqtools.class_s_hl_index"></a>

### 7.6 `class_s_hl_index`

```python
mqtools.class_s_hl_index(
    algebra: str | RootSpace,
    punctures: Sequence[Any],
    *,
    genus: int = 0,
    order: int | float = 10,
    refined: bool = True,
    double_charge: bool = False,
    grading_var: Any = "t",
    slansky: bool | None = None,
    max_weyl_terms: int = 250000,
) -> SeriesResult
```

For a 4d $\mathcal{N}=2$ Class $\mathcal{S}$ theory engineered by compactifying the 6d $(2, 0)$ theory of simply-laced type $J \in \{A_r, D_r, E_6, E_7, E_8\}$ on a genus-$g$ Riemann surface $\mathcal{C}_{g, n}$ with $n$ untwisted or outer-automorphism-twisted punctures (`arXiv:1110.3740`), `class_s_hl_index` computes the Hall--Littlewood superconformal index in the 2d TQFT formulation, which is given by

$$
\mathcal{I}_{\mathrm{HL}}\!\left(\mathcal{T}_J[\mathcal{C}_{g, n}];\, \mathbf{y}, t\right) = \sum_{\boldsymbol{\lambda}} \left(\mathcal{N}_{\boldsymbol{\lambda}}^J(t)\right)^{2g - 2 + n} \prod_{a=1}^n K_{\rho^{(a)}}^{G_a}(\mathbf{y}_a; t)\, P_{\boldsymbol{\lambda}}^{G_a}\!\left(\mathbf{a}_{\rho^{(a)}}(t^{1/2}, \mathbf{y}_a);\, t\right) \, ,
$$

where the sum runs over dominant representations $\boldsymbol{\lambda}$ invariant under all twist monodromies around the punctures and $\mathcal{N}_{\boldsymbol{\lambda}}^J(t)$ denotes the Hall--Littlewood structure-constant normalization factor. At genus $g = 0$ (and for good fixtures without extra Goldstone modes), $\mathcal{I}_{\mathrm{HL}}$ matches the Higgs-branch Hilbert series of $\mathcal{T}_J[\mathcal{C}_{0, n}]$ and therefore agrees with the Coulomb-branch Hilbert series of its 3d mirror star quiver.

##### Parameters

- **`algebra`** (`str | RootSpace`): Simply-laced 6d $(2, 0)$ parent Lie algebra $J$ (`"A_r"`, `"D_r"`, `"E6"`, `"E7"`, `"E8"`, or a [`RootSpace`](lie_algebras.md#mqtools.RootSpace)).
- **`punctures`** (`Sequence[Any]`): Untwisted partitions or Bala--Carter labels of $J$, or `(twisted_algebra, partition_or_orbit)` tuples for $D_N \to B_{N-1}$, $A_{2r-1} \to C_r$, $A_{2n} \to B_n$, $E_6 \to F_4$, and $D_4 \to G_2$.
- **`genus`** (`int`, default `0`): Genus $g \ge 0$ of the Riemann surface $\mathcal{C}_{g, n}$.
- **`order`** (`int | float`, default `10`): Conformal-dimension truncation bound $\Delta \le \text{order}$ (with $t = \tau^2$ when `double_charge=False`).
- **`refined`** (`bool`, default `True`): Keep puncture commutant flavor fugacities when `True`.
- **`double_charge`**, **`grading_var`**, **`slansky`**, **`max_weyl_terms`**: Doubled exponent grading ($\tau \mapsto t$), grading symbol, Slansky Dynkin numbering override, and Kostant--Weyl term cap.

##### Returns

- **`SeriesResult`**: Truncated Hall--Littlewood superconformal index of $\mathcal{T}_J[\mathcal{C}_{g, n}]$.

##### Raises

- **`ValueError`**: If `algebra` is not simply-laced, `genus < 0`, outer-automorphism twist monodromies around $\mathcal{C}_{g, n}$ fail to close to the identity, or the TQFT sum diverges.

```python
import mqtools as mq


idx_t3 = mq.class_s_hl_index(
    "A2", [[1, 1, 1]] * 3, order=2, refined=False
)
idx_tw = mq.class_s_hl_index(
    "A3",
    [("B2", [1] * 5), ("B2", [1] * 5), ("A3", [2, 2])],
    order=2,
    refined=False,
)
print("T_3 HL index       :", idx_t3)
print("Twisted A3 fixture :", idx_tw)
```

```text
T_3 HL index       : 1 + 78*t + 2430*t**2
Twisted A3 fixture : 1 + 39*t + 878*t**2
```
