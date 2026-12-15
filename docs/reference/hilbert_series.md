# Reference: Hilbert Series, Plethystics & Integration

In this reference page, we document the polynomial series classes and moduli-space Hilbert-series routines of `mqtools`. Let us contrast the two physical calculations first. On the Coulomb branch $\mathcal{M}_C(Q)$ of a $3\text{d}\ \mathcal{N}=4$ quiver $Q$, the monopole formula sums dressed magnetic fluxes over dominant Weyl chambers and factorizes biconnected blocks at articulation vertices of the gauge graph. On the Higgs branch $\mathcal{M}_H(Q)$, by contrast, the Molien--Weyl contour integral projects hypermultiplet and vector-multiplet plethystic exponentials onto gauge invariants through variable elimination on sparse Laurent accumulators. Both branches admit discrete wreathing by diagram automorphisms $\Gamma \subseteq \mathrm{Aut}(Q)$, including twisted-sector $\mathrm{U}(1)$ cycle decoupling and $2$-cocycle anomaly checks on unitary graphs. Once a graded expansion is obtained, plethystic logarithms isolate single-trace chiral-ring generators and syzygies while Gorenstein resummation reconstructs closed palindromic rational functions $P(t)/Q(t)$. We also document Weyl Haar measures together with character and Highest Weight Generating Function (HWG) transformations. Every function below includes a self-contained example.

Let us point out where the companion classes and tutorials live. Instance methods on [`SeriesResult`](series_result.md#mqtools.SeriesResult) are documented in [SeriesResult Class](series_result.md), whereas physical derivations and worked examples appear in the [Hilbert Series guide](../guides/03_hilbert_series.md) and the [Plethystic Calculus guide](../guides/04_plethystics.md) as well as the [Monopole Building Blocks guide](../guides/05_monopole_building_blocks.md). Gauging and wreathing constructions follow in [Gauging & Weyl Integration](../guides/06_gauging_and_integration.md) and [Wreathing & Discrete Quotients](../guides/07_wreathing.md).

---

## 1. Polynomial Series & Residue Classes

<a id="mqtools.SeriesResult"></a>

### 1.1 `SeriesResult`

The power-series class `mqtools.SeriesResult`, together with its algebraic operators and plethystic or character methods, is documented in [SeriesResult Class](series_result.md). Functional counterparts for standalone expressions appear in Sections 3 through 6 below.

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

`PolySeries` represents a sparse multivariate Laurent power series $\sum_{n=0}^{\text{order}} c_n(\mathbf{x})\, t^n$ truncated at degree `order`, where each graded slice $c_n(\mathbf{x})$ maps integer exponent tuples $(e_1, \dots, e_r) \in \mathbb{Z}^r$ to numerical weights. We use this representation during variable-elimination Higgs-branch contour integration and multivariate Newton--Girard plethystic recurrences. Zero monomials are omitted at every degree. To prevent runaway intermediate swell on high-rank quivers, a `MemoryError` is raised whenever active monomials exceed `max_terms` or system memory crosses the configured gigabyte bounds.

##### Parameters

- **`coeffs`** (`list[dict[tuple[int, ...], float | int | complex]]`): List of length `order + 1` whose `n`-th dictionary stores exponent-to-coefficient entries at $t^n$.
- **`order`** (`int`): Truncation degree in the grading variable $t$ (also accessible as `max_order`).
- **`min_free_gb`** (`float`, default `0.0`): Minimum free system RAM threshold in gigabytes checked by `check_memory()` (`0.0` turns off the RAM floor).
- **`max_terms`** (`int`, default `10000000`): Maximum total monomial count in `coeffs` before raising `MemoryError`.
- **`fugacities`** (`list[sp.Symbol] | None`, default `None`): Symbol list labeling the coordinates of the exponent tuples.
- **`max_mem_gb`** (`float`, default `0.0`): Maximum process or delta memory limit in gigabytes checked by `check_memory()` (`0.0` turns off the memory limit).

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

#### 1.2.1 Factory Classmethods & Properties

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

Constructs sparse `PolySeries` instances without assembling exponent dictionaries by hand (the read-only property `PolySeries.max_order` returns `self.order`):

- **`PolySeries.zero(order=10, ...)`**: Returns the zero series `[{} for _ in range(order + 1)]`.
- **`PolySeries.from_scalar(scalar, num_vars, order=10, ...)`**: Places `scalar` on the zero-weight tuple `(0,) * num_vars` at $t^0$.
- **`PolySeries.from_sympy(expr, fugacities, t_power=1, ...)`**: Expands a SymPy Laurent polynomial `expr` in `fugacities` and places it at degree $t^{\text{t\_power}}$.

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

Let us consider the plethystic and contour-projection operations defined on `PolySeries`. Bosonic and fermionic Newton--Girard recurrences run up to `order` (defaulting to the attached series degree when omitted), while `integrate_vars()` computes unit-circle contour integrals $\oint \prod_{i \in I} \frac{dx_i}{2\pi i x_i}$ by keeping only exponent tuples with $e_i = 0$ on the eliminated coordinates. Scalar $\mathbf{x}^0$ coefficients are extracted by `get_constant_term_series()`, and `prune_tol()` drops numerical entries below the cutoff threshold in place.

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

#### 1.2.3 Symbolic & CAS Conversion Methods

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

Once torus integration finishes, `to_sympy()` converts a sparse `PolySeries` back into a symbolic [`SeriesResult`](series_result.md#mqtools.SeriesResult) using the stored fugacity symbols (or fallback coordinates $x_1, \dots, x_N$ when unset). Direct LaTeX and Wolfram Language formatters are also available.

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

Here, `ResPoly` stores a single ungraded sparse Laurent polynomial mapping integer exponent tuples $(e_1, \dots, e_r) \in \mathbb{Z}^r$ to scalar weights without a separate $t$-degree array. During Weyl Haar residue integration, constant-term extraction $\mathrm{CT}_{\mathbf{z}}[P(\mathbf{z})]$ reduces to an $\mathcal{O}(1)$ dictionary lookup at the zero-weight tuple $(0, \dots, 0)$. One can initialize an instance either from a prebuilt exponent dictionary or from a symbolic Laurent expression.

##### Parameters

- **`data_dict`** (`dict[tuple[int, ...], Any] | sp.Expr | SeriesResult`): Exponent-tuple dictionary `{(e_1, ..., e_r): coeff}` or Laurent polynomial expression to parse.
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

From a symbolic Laurent expression, `ResPoly.from_sympy()` builds the sparse exponent map over the ordered variables stored in `.actual_vars`, while `get_constant_term()` returns the gauge-invariant residue at $(0, \dots, 0)$. Export methods format the polynomial for SymPy or Mathematica as well as LaTeX.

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
    quiver: Quiver,
    branch: str = "coulomb",
    order: int | float | None = 10,
    refined: bool | Sequence[int] | set[int] | None = None,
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
    warn: bool = True,
    **kwargs: Any,
) -> list | SeriesResult | tuple | None
```

`hilbert_series` is the top-level entry point for computing unwreathed or discrete-wreathed Coulomb- and Higgs-branch Hilbert series on a $3\text{d}\ \mathcal{N}=4$ quiver $Q$. Let us summarize how options are routed. Default settings stored in `quiver.hs_kwargs` are merged first, with passed keyword arguments taking precedence. When `branch` selects a single moduli space, the call routes to the corresponding monopole-formula or Molien--Weyl routine. Passing `branch="both"` computes both expansions in sequence while separating magnetic-lattice options (such as flux bounds and shifted half-integer cosets) from Higgs-branch variable-elimination caps, so that three-dimensional mirror pairs $\mathrm{HS}_{\mathcal{C}}(Q) = \mathrm{HS}_{\mathcal{H}}(Q^\vee)$ can be checked in one call. Overall $\mathrm{U}(1)$ decoupling on unframed unitary quivers is aligned between the two branches. If the Higgs branch is non-Lagrangian or incompletely Higgsed, its slot returns `None` with a warning notice.

##### Parameters

- **`quiver`** (`Quiver`): Target [`Quiver`](quiver.md#mqtools.Quiver) instance.
- **`branch`** (`str`, default `"coulomb"`): Moduli-space branch: `"coulomb"` (`"cb"`), `"wreathed_coulomb"` (`"wreathed_cb"`), `"higgs"` (`"hb"`), `"wreathed_higgs"` (`"wreathed_hb"`), or `"both"` (`"all"`, `"wreathed_both"`).
- **`order`** (`int | float | None`, default `10`): Maximum truncation degree in $t$.
- **`refined`** (`bool | Sequence[int] | set[int] | None`, default `None`): Keep topological fugacities $z_i$ (Coulomb) or flavor fugacities (Higgs) on all nodes (`True`) or on selected node indices (`None` defaults to `False` unless `fugacities` is given).
- **`as_list`** (`bool`, default `False`): Return a dense coefficient list rather than a [`SeriesResult`](series_result.md#mqtools.SeriesResult).
- **`group`**, **`subgroup`**, **`generators`**, **`wreathed`**: Diagram automorphism subgroup $\Gamma \subseteq \mathrm{Aut}(Q)$ used when wreathing the gauge group, specified either through an isomorphism label or through permutation cycles and `SymmetryGroup` objects.
- **`max_flux`** (`int | dict[int, int] | None`, default `None`): Magnetic flux cutoff on the Coulomb branch (`None` calibrates per-node lacing bounds).
- **`decoupling_node`** (`int | bool | None`, default `None`): Unitary gauge vertex where an overall free $\mathrm{U}(1)$ vector multiplet is decoupled on unframed quivers, whereas passing `False` keeps the ungauged $\mathrm{U}(1)$ factor active.
- **`double_charge`** (`bool`, default `False`): Rescale grading exponents $t \mapsto t^2$ so half-integer conformal dimensions become integers.
- **`max_mem_gb`** (`float`, default `0.0`): Process or delta memory limit in gigabytes (`<= 0.0` turns off hard `MemoryError` checks, while Coulomb DP still uses an internal `3.5 GB` soft fallback limit to DFS).
- **`dp_width_threshold`** (`int`, default `5`): Maximum active-frontier cutwidth allowed before Coulomb solver selection switches from DP to DFS.
- **`dp_state_threshold`** (`int`, default `1000000`): Maximum active-frontier Weyl-box state count allowed before Coulomb solver selection switches from DP to DFS.
- **`num_cpus`** (`int`, default `1`): Number of in-process Numba worker threads (`numba.prange`) used for parallel Coulomb-branch computations; Higgs-branch computations run on a single thread (see [18. Parallel Hilbert Series Computations](../guides/18_parallel_hilbert_series.md)).
- **`force_dfs`** (`bool`, default `False`): Skip degree-1 leaf elimination DP and use Depth-First Search on the Coulomb branch.
- **`max_terms`** (`int`, default `10000000`): Maximum active monomial count per `PolySeries` accumulator on the Higgs branch before raising `MemoryError`.
- **`verbose`** (`bool`, default `False`): Print intermediate variable-elimination progress on the Higgs branch.
- **`slansky`** (`bool`, default `False`): Use Slansky Dynkin label ordering on Higgs-branch flavor characters.
- **`unrefine_nodes`** (`Sequence[int] | int | None`, default `None`): Node indices excluded from fugacity refinement.
- **`fugacities`** (`dict | Sequence | None`, default `None`): Custom `{node_id: symbol}` mapping or symbol sequence.
- **`half_integer`** (`bool | Sequence[int] | set[int] | frozenset[int] | dict[int, int | bool] | None`, default `None`): Shifted half-integer magnetic flux coset control $(\mathbb{Z} + \tfrac{1}{2})^r$ on the Coulomb branch (`None` enables Dirac-admissible half-integer cosets on orthosymplectic quivers).
- **`ungauge_mode`** (`str`, default `"standard"`): Overall $\mathrm{U}(1)$ decoupling convention (`"standard"` or `"fixed-charge"`).
- **`lattice_constraints`**, **`discrete_gauging`**: Linear magnetic trace or determinant restrictions on the coweight lattice together with $\mathbb{Z}_2$ charge-conjugation or $\mathrm{O}(1)$ parity projections.
- **`warn`** (`bool`, default `True`): Issue [`MqtoolsWarning`](core.md#mqtools.MqtoolsWarning) notices on bad balance.

##### Returns

- **`list | SeriesResult | tuple[SeriesResult, SeriesResult | None] | None`**: Computed branch series, `(hs_coulomb, hs_higgs)` when `branch="both"`, or `None` when the Higgs branch is undefined.

##### Raises

- **`TypeError`**: If `branch` is not a `str`, or `order` / `max_mem_gb` / `num_cpus` has an invalid type.
- **`ValueError`**: If `branch` is not a recognized branch name, or `order` / `max_mem_gb` / `num_cpus` is negative or non-finite.
- **`MemoryError`**: If Coulomb DP/DFS or Higgs `PolySeries` state memory exceeds a positive `max_mem_gb` cap.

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
    quiver: Quiver,
    order: int | float | None = 10,
    refined: bool | Sequence[int] | set[int] | None = None,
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
    group: str | list | bool | None = None,
    subgroup: str | list | bool | None = None,
    generators: list | None = None,
    wreathed: bool | str | list | None = False,
    ungauge_mode: str = "standard",
    lattice_constraints: Sequence[dict[str, Any]] | None = None,
    discrete_gauging: dict[str, Any] | Sequence[dict[str, Any]] | None = None,
    *,
    warn: bool = True,
) -> list | SeriesResult
```

We compute the $3\text{d}\ \mathcal{N}=4$ Coulomb-branch Hilbert series from the monopole formula

$$
\mathrm{HS}_{\mathcal{C}}(Q; t, \mathbf{z}) = \sum_{\mathbf{m} \in \Lambda_w^\vee / \mathcal{W}} t^{\Delta(\mathbf{m})} \mathbf{z}^{\mathbf{J}(\mathbf{m})} P_G(\mathbf{m}; t) \, ,
$$

where $\mathbf{m}$ runs over dominant Weyl-ordered GNO magnetic fluxes in $\Lambda_w^\vee / \mathcal{W}$, while $\Delta(\mathbf{m})$ denotes the monopole conformal dimension and $P_G(\mathbf{m}; t)$ is the classical Casimir dressing factor of the residual stabilizer. We first decompose tree and star quivers at gauge articulation vertices and group isomorphic legs so that identical branches are computed once and raised to multiplicity powers. On each biconnected unrefined block, `estimate_hs_complexity` chooses between leaf-elimination dynamic programming and branch-and-bound depth-first search (while active topological refinement always runs multivariate DFS). Dirac-admissible half-integer cosets in the $\mathbb{F}_2$-nullspace $\ker_{\mathbb{F}_2}(\rho) \cong \mathbb{Z}_2^m$ are summed on orthosymplectic quivers whenever `half_integer` is left at `None`, and on all gauge nodes (including pure unitary `@sym`/`@asym` quivers) when `half_integer=True`. Under `refined=True`, shifted orthosymplectic sectors carry the discrete $\mathbb{Z}_2$ fugacity $w$ satisfying $w^2 = 1$. On mixed orthosymplectic-unitary quivers, a warning notes that refinement tracks $w$ without continuous unitary fugacities. Let us recall a standard check. For the untwisted affine $\widehat{A}_2$ quiver with one overall $\mathrm{U}(1)$ decoupled at node $0$, the Coulomb branch is $\overline{\mathcal{O}}_{\min}(\mathfrak{sl}_3)$ of complex dimension $4$, whose spin-$1$ term reproduces the $8$-dimensional adjoint character of $\mathfrak{su}_3$.

##### Parameters

- **`quiver`** (`Quiver`): Target [`Quiver`](quiver.md#mqtools.Quiver) instance (inheriting defaults from `quiver.hs_kwargs`).
- **`order`** (`int | float | None`, default `10`): Maximum conformal-dimension truncation order $N$ in $t$ (expanding up to $t^{2N}$ when `double_charge=True`).
- **`refined`** (`bool | Sequence[int] | set[int] | None`, default `None`): Enable topological fugacities (`z0, z1, ...` on unitary quivers, or discrete $\mathbb{Z}_2$ fugacity `w` on orthosymplectic quivers) on all or selected gauge nodes; active refinement routes biconnected blocks to the multivariate DFS solver.
- **`as_list`** (`bool`, default `False`): Return the half-step coefficient list rather than a [`SeriesResult`](series_result.md#mqtools.SeriesResult).
- **`max_flux`** (`int | dict[int, int] | None`, default `None`): Global magnetic cutoff or per-node `{node_id: M_i}` bounds, whereas leaving `None` calibrates chamber cutoffs from the truncation degree and lacing weights.
- **`decoupling_node`** (`int | Sequence[int] | bool | None`, default `None`): Unitary pivot vertex (or sequence of $k$ vertices) used to decouple the central $\mathrm{U}(1)^k$ matter kernel (`None` selects unimodular kernel pivots; `False` disables decoupling).
- **`double_charge`** (`bool`, default `False`): Grade by integer $R$-charge $t^{2\Delta}$ rather than conformal dimension $t^{\Delta}$.
- **`max_mem_gb`** (`float`, default `0.0`): Process or table RAM limit in gigabytes (`<= 0.0` turns off hard `MemoryError` checks, while DP still falls back softly to DFS when estimated table memory exceeds `3.5 GB`).
- **`dp_width_threshold`** (`int`, default `5`): Maximum reduced-core active-frontier cutwidth for DP before switching to DFS.
- **`dp_state_threshold`** (`int`, default `1000000`): Maximum reduced-core Weyl-box state count for DP before switching to DFS.
- **`num_cpus`** (`int`, default `1`): Number of in-process Numba threads (`numba.prange`) used in Coulomb-branch DP and DFS loops.
- **`force_dfs`** (`bool`, default `False`): Use Depth-First Search even when `estimate_hs_complexity` selects DP.
- **`unrefine_nodes`**, **`fugacities`**: Node indices set to $1$, or custom `{node_id: expr}` / sequence fugacity overrides.
- **`half_integer`** (`bool | Sequence[int] | set[int] | frozenset[int] | dict[int, int | bool] | None`, default `None`): Sum all $2^m$ Dirac-admissible $\mathbb{Z}_2^m$ half-integer magnetic flux cosets (`True`), restrict to the integer lattice (`False`), or restrict shifted cosets to listed node indices / a `{node_id: flag}` mapping (`None` enables $\mathbb{Z}_2^m$ cosets on orthosymplectic quivers and defaults to `False` on pure unitary `@sym`/`@asym` quivers).
- **`group`**, **`subgroup`**, **`generators`**, **`wreathed`**: Wreathing options forwarded to `hilbert_series_coulomb_branch_wreathed`.
- **`ungauge_mode`**, **`lattice_constraints`**, **`discrete_gauging`**, **`warn`**: Gauge-fixing scheme (`"standard"` or `"fixed-charge"`) and linear determinant constraints together with $\mathbb{Z}_2$ discrete gauging and [`MqtoolsWarning`](core.md#mqtools.MqtoolsWarning) control.

##### Returns

- **`list | SeriesResult`**: Truncated Coulomb-branch Hilbert series (`SeriesResult` by default, or `list[int]` when `as_list=True`).

##### Raises

- **`TypeError`**: If `quiver`, `order`, `max_mem_gb`, or `num_cpus` has an invalid type.
- **`ValueError`**: If `order < 0`, `num_cpus < 1`, `decoupling_node` or `ungauge_mode` is invalid, or Dirac quantization is violated (such as fundamental $\mathbf{27}$/$\mathbf{56}$ matter on `E6_Ad`/`E7_Ad`).
- **`MemoryError`**: If `max_mem_gb > 0` and DP/DFS allocation exceeds `max_mem_gb`.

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
    refined: bool | Sequence[int] | set[int] | None = None,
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
    ungauge_mode: str = "standard",
    lattice_constraints: Sequence[dict[str, Any]] | None = None,
    discrete_gauging: dict[str, Any] | Sequence[dict[str, Any]] | None = None,
    *,
    warn: bool = True,
) -> list | SeriesResult
```

Let us consider discrete gauging of a diagram symmetry $\Gamma \subseteq \mathrm{Aut}(Q)$ on the Coulomb branch. `hilbert_series_coulomb_branch_wreathed` computes $\mathrm{HS}_{\mathcal{C}}(Q \rtimes \Gamma; t, \mathbf{z})$ by averaging twisted monopole sums over the $\gamma$-fixed magnetic coweight sublattices $(\Lambda_w^\vee)^\gamma / \mathcal{W}^\gamma$ representing the conjugacy classes of $\Gamma$. On unitary quivers, per-cycle magnetic trace parities $(-1)^{w_{\text{eff}}(\gamma, c)\sum_a m_{c,a}}$ follow from the abelianized Coulomb-branch chiral-ring $2$-cocycle in $H^2\!\big(\Gamma, \mathrm{Hom}(\Lambda_{\text{top}}, \mathbb{Z}_2)\big)$ with $2$-primary antipodal chord parity and Weisfeiler--Lehman equalization of symmetric fixed $1$-cycles. Unconstrained fixed $1$-cycles on framed quivers have $w_{\text{eff}}(\gamma, (u)) = 0$. Whenever no $\Gamma$-fixed primitive long $\mathrm{U}(N)$ vertex exists and decoupling is active, `mqtools` decouples an admissible primitive $\gamma$-cycle in each twisted sector (see the [Wreathing & Discrete Quotients guide](../guides/07_wreathing.md)). If $\Gamma$ carries a non-trivial $2$-cocycle obstruction, a `ValueError` is raised before summation. Folding two outer $\mathrm{U}(1)$ legs of the affine $\widehat{D}_4$ star quiver under $\Gamma = \mathbb{Z}_2$ lowers the spin-$1$ coefficient from $\dim \mathfrak{so}_8 = 28$ to $\dim \mathfrak{so}_7 = 21$, reproducing $\overline{\mathcal{O}}_{\min}(\mathfrak{so}_7)$.

##### Parameters

- **`quiver`** (`Quiver`): Target [`Quiver`](quiver.md#mqtools.Quiver) instance.
- **`order`**, **`refined`**, **`as_list`**, **`double_charge`**: Truncation order, orbit-folded topological refinement (`z_u -> z_{min(O)}` or orthosymplectic $\mathbb{Z}_2$ fugacity `w`), dense list output, and doubled $R$-charge grading.
- **`group`**, **`subgroup`**, **`generators`**: Wreathing subgroup $\Gamma \subseteq \mathrm{Aut}(Q)$ name (`"S2"`, `"double_transposition"`, `"Z3"`, `"S3"`, `"full"`), `SymmetryGroup`, or disjoint-cycle generator list (using the full automorphism group when omitted).
- **`max_flux`**, **`decoupling_node`**, **`ungauge_mode`**, **`half_integer`**: Magnetic flux bounds, overall $\mathrm{U}(1)$ decoupling choice (`None` or `True` chooses a $\Gamma$-fixed long $\mathrm{U}(N)$ node when present or per-element $\gamma$-cycle decoupling on fixed-point-free actions), ungauging mode, and shifted $(\mathbb{Z} + \tfrac{1}{2})^r$ coset control.
- **`max_mem_gb`**, **`dp_width_threshold`**, **`dp_state_threshold`**, **`num_cpus`**, **`force_dfs`**: Memory cap (`<= 0.0` disables hard `MemoryError` checks while keeping the `3.5 GB` soft DP-to-DFS fallback) and DP frontier bounds together with Numba thread count (`num_cpus >= 1`) and DFS override.
- **`unrefine_nodes`**, **`fugacities`**, **`lattice_constraints`**, **`discrete_gauging`**, **`warn`**: Fugacity specializations and linear determinant restrictions together with $\mathbb{Z}_2^{\mathcal{C}}$ discrete gauging and [`MqtoolsWarning`](core.md#mqtools.MqtoolsWarning) control.

##### Returns

- **`list | SeriesResult`**: $\Gamma$-averaged wreathed Coulomb-branch Hilbert series.

##### Raises

- **`ValueError`**: If `subgroup` or `generators` do not define an automorphism subgroup of `quiver`, if $\Gamma$ has a discrete wreathing anomaly ($H^2(\Gamma, \mathrm{Hom}(\Lambda_{\text{top}}, \mathbb{Z}_2)) \neq 0$, such as `"Z4"` on $K_4^{(1)}$), or if `order` / `num_cpus` is out of range.
- **`MemoryError`**: If `max_mem_gb > 0` and twisted-sector computation exceeds `max_mem_gb`.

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
    quiver: Quiver,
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

We compute the $3\text{d}\ \mathcal{N}=4$ Higgs-branch Hilbert series from the Molien--Weyl plethystic contour integral

$$
\mathrm{HS}_{\mathcal{H}}(Q; t, \mathbf{f}) = \oint_{\lvert x_a \rvert = 1} d\mu_G(\mathbf{x})\, \mathrm{PE}\!\left[\chi_{\text{hyper}}(\mathbf{x}, \mathbf{f})\, t^{1/2} - \chi_{\mathrm{adj}(G)}(\mathbf{x})\, t\right] ,
$$

where $d\mu_G(\mathbf{x})$ is the reduced positive-root Weyl Haar measure of the gauge group $G$ and $\mathbf{f}$ collects external flavor fugacities. Gauge torus variables $x_a$ are integrated out one at a time by greedy minimum-degree elimination on `PolySeries` accumulators, inheriting memory and monomial bounds stored on the quiver unless overridden by keyword arguments. If $Q$ is non-Lagrangian or suffers from incomplete Higgsing, an `MqtoolsWarning` is issued and the call returns `None`. Decoupled free hypermultiplets require separate care. Whenever `quiver.free_hypers` equals $k_{\text{free}} > 0$, those $2 k_{\text{free}}$ complex half-hypermultiplets contribute the unrefined prefactor $(1 - t^{1/2})^{-2 k_{\text{free}}}$ (or $(1 - t)^{-2 k_{\text{free}}}$ under doubled $R$-charge grading) even when refinement is active, avoiding spurious $\mathrm{USp}(2 k_{\text{free}})$ fugacities. For $\mathrm{U}(1)$ SQED with $3$ flavors, we obtain $\mathrm{HS}_{\mathcal{H}}(t) = 1 + 8t + 27t^2 + 64t^3 + \mathcal{O}(t^4)$ on $\overline{\mathcal{O}}_{\min}(\mathfrak{sl}_3)$.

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

On a quiver with diagram symmetry $\Gamma \subseteq \mathrm{Aut}(Q)$, `hilbert_series_higgs_branch_wreathed` computes the wreathed Higgs-branch Hilbert series $\mathrm{HS}_{\mathcal{H}}(Q \rtimes \Gamma; t, \mathbf{f})$ over the disconnected gauge group $G \rtimes \Gamma$. Let us trace how each conjugacy class $\gamma \in \Gamma$ enters the Molien--Weyl integrand. Every node $\gamma$-cycle $c$ of length $L_c$ folds into a single diagonal gauge factor whose complex $F$-term constraint sits at degree $t^{L_c}$ rather than $t^1$. Similarly, each hypermultiplet edge orbit $\mathcal{O}$ of length $L_{\mathcal{O}}$ shifts its plethystic denominator to $t^{L_{\mathcal{O}}/2}$ (or $t^{2 L_c}$ and $t^{L_{\mathcal{O}}}$ when `double_charge=True`). We integrate each folded sector over the diagonal gauge torus and average the resulting series over $\Gamma$ weighted by conjugacy-class sizes. Omitting both `group` and `generators` uses the full automorphism group of `quiver`. Any decoupled free hypermultiplets multiply the final average by $(1 - t^{1/2})^{-2 k_{\text{free}}}$.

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

## 3. Plethystic Calculus & Rational Resummation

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

For a series or character $f(t; \mathbf{z})$ vanishing at $t = 0$, `pe` computes the bosonic Plethystic Exponential defined by

$$
\mathrm{PE}[f(t; \mathbf{z})] = \exp\!\left(\sum_{k=1}^\infty \frac{f(t^k; \mathbf{z}^k)}{k}\right) .
$$

Whenever `expr` is a $t$-independent character polynomial and `degree` is omitted, `expr` is placed at $t^1$ before exponentiation. Unsupported input objects raise a `TypeError`.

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

We invert `pe` through the bosonic Plethystic Logarithm $\mathrm{PL}[g] = \sum_{k=1}^\infty \frac{\mu(k)}{k} \log g(t^k; \mathbf{z}^k)$ on symbolic series, dense coefficient lists, or `PolySeries` instances. Here, $\mu(k)$ is the Möbius function. A vanishing constant term raises a `ValueError`, whereas $c_0 \neq 1$ normalizes $g / c_0$ with a warning notice unless warnings are silenced. On the Coulomb branch $\mathbb{C}^2 / \mathbb{Z}_3$ of `1-[3]`, we find $\mathrm{PL}[\mathrm{HS}_{\mathcal{C}}] = t + 2t^{3/2} - t^3$, matching the hypersurface $u v = w^3$.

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

`pef` computes the fermionic Plethystic Exponential $\mathrm{PEF}[f(t; \mathbf{z})] = \exp\bigl(\sum_{k=1}^\infty (-1)^{k-1} f(t^k; \mathbf{z}^k) / k\bigr)$, generating exterior powers of `expr` up to `order` (defaulting to the attached series bound or degree $10$ when omitted). Any $t$-independent character sits at $t^1$ when `degree=None`, while unsupported inputs raise a `TypeError`.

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

We invert `pef` by computing the fermionic Plethystic Logarithm $\mathrm{PLF}[g] = \sum_{k=1}^\infty \frac{h(k)}{k}\log g(t^k; \mathbf{z}^k)$ on symbolic series or `PolySeries` accumulators, where $h$ is the Dirichlet inverse of $\tilde{g}(k) = (-1)^{k-1}$ satisfying $h(m) = \mu(m)$ for odd $m$ and $h(2^a m) = 2^{a-1}\mu(m)$ for $a \ge 1$. A zero constant term ($c_0 = 0$) raises a `ValueError` (while $c_0 \neq 1$ triggers normalization with an [`MqtoolsWarning`](core.md#mqtools.MqtoolsWarning)).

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

Let us reconstruct a closed rational generating function $P(t) / \prod_i (1 - t^{d_i})^{a_i}$ with palindromic or anti-palindromic numerator from a truncated univariate expansion using `resum_hilbert_series`. Both integer and half-integer $t$-gradings are supported, and `None` is returned whenever no palindromic fit exists with $\sum_i a_i \le \text{max\_denom\_power}$. If fewer than two trailing zero coefficients above $\deg P$ confirm numerator termination, an [`MqtoolsWarning`](core.md#mqtools.MqtoolsWarning) notice is issued (or `None` is returned under strict mode). On $\mathbb{C}^2 / \mathbb{Z}_3$ (`1-[3]`), resummation recovers $(1 + t^{3/2}) / ((1 - t)(1 - t^{3/2}))$.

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
) -> Iterator[tuple[int | sp.Rational, ...]]
```

`generate_fluxes` streams dominant Weyl-ordered GNO magnetic flux tuples $\mathbf{m} = (m_1, \dots, m_{\text{rank}})$ bounded by `max_flux`. In the standard unitary case, it generates all $\binom{2\,\text{max\_flux} + \text{rank}}{\text{rank}}$ ordered tuples $m_1 \ge m_2 \ge \dots \ge m_{\text{rank}}$ with $\lvert m_a \rvert \le \text{max\_flux}$ in constant memory, whereas other Lie algebras, global group forms, or `half_integer=True` use the Weyl-chamber coweight generator (producing `sp.Rational(k, 2)` entries on shifted cosets).

```python
import mqtools as mq


fluxes = list(mq.generate_fluxes(rank=2, max_flux=1))
print("Count:", len(fluxes), "| Fluxes:", fluxes)
```

```text
Count: 6 | Fluxes: [(1, 1), (1, 0), (1, -1), (0, 0), (0, -1), (-1, -1)]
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

At a single gauge vertex `node_idx` of `quiver`, `local_monopole_dim_2x` computes the doubled integer local monopole conformal dimension $2\Delta_{\text{loc}}(u; \mathbf{m}_u)$ by adding positive hypermultiplet weights from attached flavor nodes and self-loops to the negative vector-multiplet root sum $-2\sum_{\alpha \in \Delta_+(G_u)} \lvert\alpha(\mathbf{m}_u)\rvert$. Violating Dirac quantization raises a `ValueError`.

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

On an edge joining gauge vertices $u$ and $v$, `mixing_dim_2x` gives the doubled integer bifundamental hypermultiplet contribution $2\Delta_{\text{mix}}(u, v; \mathbf{m}_u, \mathbf{m}_v)$. Raw flux vectors can be passed as `(m_u, m_v, edge_weight)`, or one can pass `(quiver, u, v, m_u, m_v)` so endpoint algebras and half-hypermultiplet factors on self-conjugate orthosymplectic pairs are read from `quiver`.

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

Let us sum the full monopole conformal dimension $\Delta(\mathbf{m})$. From a node-to-flux mapping `m_map` on `quiver` (with omitted vertices set to zero flux), `delta_contribution` returns a numeric exponent when `as_exponent=True` or no grading variable is given, whereas supplying a grading symbol wraps $t^{\Delta(\mathbf{m})}$ in a [`SeriesResult`](series_result.md#mqtools.SeriesResult).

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

Here, $H(\mathbf{m}) \subseteq G$ denotes the residual gauge stabilizer of the GNO flux $\mathbf{m}$. For classical or exceptional algebras (together with spin and pin global forms fixed by `global_form` and `parity_eta`), `prefactor` gives the Casimir dressing factor $P_G(\mathbf{m}; t) = \prod_a (1 - t^{d_a})^{-1}$ as a rational [`SeriesResult`](series_result.md#mqtools.SeriesResult).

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

In doubled-charge grading $t^{2\Delta}$, `prefactor_series_2x` expands the Casimir factor $P_G(\mathbf{m}; t)$ up to integer degree `order_2x` and returns a sparse dictionary `{deg_2x: coeff}` of non-vanishing Taylor weights. Zero coefficients are omitted.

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

`estimate_hs_complexity` inspects the active-frontier cutwidth and Weyl-box state count together with the 62-bit packed key width after bottom-up degree-$1$ leaf elimination on `quiver` (inferring per-node flux bounds from the requested truncation degree whenever no cutoff is passed). Boolean `True` indicates that Coulomb-branch summation chooses Depth-First Search (DFS), whereas `False` indicates that Dynamic Programming (DP) fits within the frontier bounds. In particular, DFS is chosen whenever `force_dfs=True` or topological refinement is active, as well as on graphs containing multi-gauge hyperedges with $p \ge 3$ gauge endpoints. Note that the Coulomb-branch calculation decomposes cut-vertex quivers into biconnected blocks before applying this check.

##### Parameters

- **`quiver`** (`Quiver`): Target [`Quiver`](quiver.md#mqtools.Quiver) instance (also available as `quiver.estimate_hs_complexity(...)`).
- **`max_flux`** (`int | dict[int, int] | None`, default `None`): Global or per-node magnetic flux bound (`None` infers per-node bounds from `order`).
- **`force_dfs`** (`bool`, default `False`): Return `True` when set.
- **`decoupling_node`** (`int | bool | None`, default `None`): Gauge node index decoupled in unframed unitary components (`False` turns off decoupling).
- **`dp_width_threshold`** (`int`, default `5`): Maximum active-frontier cutwidth for DP (`False`).
- **`dp_state_threshold`** (`int`, default `1000000`): Maximum active-frontier Weyl-box state count for DP (`False`).
- **`order`** (`int | float`, default `10`): Truncation order used to resolve `max_flux=None`.
- **`refined`** (`bool | Sequence[int] | set[int] | None`, default `False`): Whether topological refinement is active (`True` or a non-empty node subset selects DFS).

##### Returns

- **`bool`**: `True` if solver selection chooses DFS; `False` if it chooses DP.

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

`find_cut_vertices` identifies all gauge node indices that act as articulation points of the gauge subgraph of `quiver`, taking multi-node hyperedge connectivity into account while treating flavor nodes as external boundary attachments. Biconnected cyclic quivers return an empty set.

##### Raises

- **`TypeError`**: If `quiver` is not a [`Quiver`](quiver.md#mqtools.Quiver) instance.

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

Among all gauge articulation points of `quiver`, `get_best_cut_vertex` selects the vertex whose removal splits its connected gauge component into the largest number of disconnected gauge branches. Biconnected gauge subgraphs return `None`.

##### Raises

- **`TypeError`**: If `quiver` is not a [`Quiver`](quiver.md#mqtools.Quiver) instance.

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

We split the connected gauge component of `quiver` around `cut_vertex` with `decompose_branches`, obtaining a list of node-index sets for the individual legs. Each returned set keeps its own gauge vertices and attached flavor nodes together with the shared `cut_vertex`.

##### Raises

- **`TypeError`**: If `quiver` is not a [`Quiver`](quiver.md#mqtools.Quiver) instance.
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

Let us exploit leg symmetries around a gauge cut vertex. Given the branch sets from `decompose_branches`, `group_isomorphic_branches` groups legs by directed charge-graph isomorphism (matching endpoint algebras and global forms together with edge multiplicities and refinement flags) so that identical branches are computed once and raised to multiplicity powers.

##### Raises

- **`TypeError`**: If `quiver` is not a [`Quiver`](quiver.md#mqtools.Quiver) instance.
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

We project a graded series onto gauge or orbifold invariants with `integrate_series`, supporting continuous Lie groups (such as unitary, orthogonal, or symplectic factors) and abelian discrete products as well as non-abelian finite subgroups of $\mathrm{SU}(2)$ or $S_n$ (including custom `conjugacy_classes` and `irrep_chi` weights). Averaging the $\mathbb{C}^2$ doublet $\mathrm{PE}[\chi_{[1]}^{\mathfrak{su}_2}(z)\, t^{1/2}]$ over the order-$8$ binary dihedral group $\mathrm{BD}_2$ reproduces the $D_4$ Kleinian series $1 + 2t^2 + t^3 + 3t^4 + \mathcal{O}(t^5)$.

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

Let us inspect the reduced positive-root Weyl Haar factor $\Delta_+(\mathbf{z}) = \prod_{\alpha \in \Phi_+} (1 - \mathbf{z}^\alpha)$ returned by `haar_measure` as a pair of the measure series and its active torus variables. In two-argument calls, the integer rank argument gives the defining dimension $N$ for unitary or special-unitary groups ($N$ and $N - 1$ torus coordinates, respectively) and the half-dimension $\lfloor M/2 \rfloor$ for orthogonal groups (where $\epsilon = 1$ selects $\mathrm{SO}(2r+1)$), while symplectic and Cartan-labeled families take the Cartan rank $r$. One can also pass combined group strings such as `"SU(3)"` or [`RootSpace`](lie_algebras.md#mqtools.RootSpace) instances. Out-of-range ranks raise a `ValueError` (and unknown families raise a `NotImplementedError`).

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

Let us look up highest-weight vectors for standard representations. Given a classical or exceptional algebra, `get_dynkin` returns the Dynkin label list `[a_1, ..., a_r]` of the fundamental, antifundamental, adjoint, or singlet representation in Bourbaki node numbering (or Slansky numbering when `slansky=True`). In two-argument unitary calls, `rank` denotes the defining dimension $N$ rather than $N - 1$.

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

On an edge coupling gauge or flavor algebras $\mathfrak{g}_u$ and $\mathfrak{g}_v$, `higgs_bifundamental_character` gives the full hypermultiplet character $\chi_{R_u}^{\mathfrak{g}_u}(\mathbf{u})\, \chi_{\bar{R}_v}^{\mathfrak{g}_v}(\mathbf{v}) + \chi_{\bar{R}_u}^{\mathfrak{g}_u}(\mathbf{u})\, \chi_{R_v}^{\mathfrak{g}_v}(\mathbf{v})$ as a [`SeriesResult`](series_result.md#mqtools.SeriesResult). Fundamental representations are used whenever weight vectors are omitted. Passing `1` in place of a fugacity list specializes that endpoint to its Weyl dimension (while omitting `v_algebra` raises a `ValueError`).

```python
import mqtools as mq


chi_dim = mq.higgs_bifundamental_character(
    "SU(2)", "SU(3)", u_fugacities=1, v_fugacities=1
)
chi_ref = mq.higgs_bifundamental_character("SU(2)", "U(1)", "u", "v")
print("Unrefined dim:", chi_dim, "| Refined:", chi_ref)
```

```text
Unrefined dim: 12 | Refined: u*v + u/v + v/u + 1/(u*v)
```

---

## 6. Series Manipulation, Characters, HWGs & CAS Export

<a id="mqtools.unrefine"></a>

### 6.1 `unrefine`

```python
mqtools.unrefine(
    hs: SeriesResult | sp.Expr,
    *nodes_or_fugacities: Any,
    **subs: Any,
) -> SeriesResult
```

As the functional counterpart of [`SeriesResult.unrefine`](series_result.md#mqtools.SeriesResult.unrefine), `unrefine` sets all (or selected) non-grading fugacities and quiver node indices in `hs` to $1$ while preserving the $R$-charge variable $t$. Symbolic Weyl characters become their representation dimensions.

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

`collect_expansion` regroups an expanded symbolic expression or coefficient sequence in ascending powers of `grading_var` (`t` when omitted) and simplifies fugacity exponents inside each graded coefficient. The collected expansion is returned as a [`SeriesResult`](series_result.md#mqtools.SeriesResult).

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

In orthosymplectic and charge-conjugation-graded expansions, `omega_z2_replace` reduces all integer powers of a discrete $\mathbb{Z}_2$ parity fugacity `omega_var` modulo $\omega^2 = 1$, mapping even powers $\omega^{2k} \mapsto 1$ and odd powers $\omega^{2k+1} \mapsto \omega$. Other fugacities stay untouched.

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

We transform a refined series or coefficient list into a new fugacity basis with `rewrite_in_fugacities`, accepting a substitution dictionary, an [`AlgebraMatch`](lie_algebras.md#mqtools.AlgebraMatch) match object, or a target Cartan--Killing string whose root isomorphism is read from the spin-$1$ adjoint character. Missing isomorphisms raise a `ValueError` (while invalid map types raise a `TypeError`).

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

We expand a refined series or coefficient list order by order in $t$ into [`RepSum`](lie_algebras.md#mqtools.RepSum) irreducible character multiplicities of `algebra` with `decompose_series_characters`, accepting either the explicit fugacity form or the two-argument `(series, algebra)` shorthand. Omitting the target Lie algebra when none is stored on the input raises a `ValueError`.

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

From a character-decomposed sequence or a refined series paired with `algebra`, `highest_weight_generating_function` builds $\mathrm{HWG}(t, \boldsymbol{\mu}) = \sum_{k, \boldsymbol{\lambda}} c_{k, \boldsymbol{\lambda}} \bigl(\prod_{i=1}^r \mu_i^{\lambda_i}\bigr) t^k$ (raising a `ValueError` if an undecomposed input lacks `algebra`). On $\overline{\mathcal{O}}_{\min}(\mathfrak{sl}_3)$, we obtain $\mathrm{HWG}(t, m_{1,1}, m_{1,2}) = \mathrm{PE}[m_{1,1} m_{1,2} t]$.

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

Conversely, `hwg_to_hs` expands a polynomial, rational, or string HWG `expr` up to degree `order` in $t$ by substituting the Weyl character polynomial $\chi_{\boldsymbol{\lambda}}(\mathbf{z})$ of `algebra` for every highest-weight monomial $\prod_{i=1}^r \mu_i^{\lambda_i}$. Omitting the Lie algebra label when the input carries no cached algebra raises a `ValueError`.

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

`to_latex` formats a series, symbolic expression, or coefficient sequence as a LaTeX math string ordered in ascending powers of `grading_var`, normalizing rational denominator factors to positive leading signs while converting numbered fugacities into subscripted symbols. Symbolic Weyl characters are written with `\chi` super- and subscripts.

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

We export a series or symbolic expression in Wolfram Language syntax ordered in ascending powers of `grading_var` with `to_mathematica`, where numbered fugacities are formatted as indexed expressions `z[i]` ready for symbolic manipulation in Mathematica. Unnumbered variables keep their plain names.

```python
import mqtools as mq


hs = mq.hilbert_series_coulomb_branch(mq.Quiver("1-[2]"), order=6).resum()
print(mq.to_mathematica(hs))
```

```text
(1 + t)/(1 - t)^2
```
