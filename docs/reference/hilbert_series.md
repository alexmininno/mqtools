# API Reference: Hilbert Series, Plethystics & Integration

This reference page documents the sparse polynomial series containers (`PolySeries`, `ResPoly`), Coulomb and Higgs branch Hilbert series evaluators (`hilbert_series`, `hilbert_series_coulomb_branch`, `hilbert_series_coulomb_branch_wreathed`, `hilbert_series_higgs_branch`, `hilbert_series_higgs_branch_wreathed`), plethystic and rational-resummation functions (`pe`, `pl`, `pef`, `plf`, `resum_hilbert_series`), monopole-formula and cut-vertex factorization primitives, continuous and finite-group gauging kernels (`integrate_series`, `haar_measure`, `get_dynkin`, `higgs_bifundamental_character`), and series-level character, HWG, and Computer Algebra System utilities.

For the high-level symbolic `SeriesResult` wrapper and all of its fluent methods, see [SeriesResult Facade](series_result.md). For step-by-step workflows and physical derivations, see [3. Hilbert Series & SeriesResult Workflows](../guides/03_hilbert_series.md), [4. Plethystic Calculus & Rational Resummation](../guides/04_plethystics.md), [5. Monopole Building Blocks & Cut-Vertices](../guides/05_monopole_building_blocks.md), [6. Gauging, Haar Measures & Weyl Integration](../guides/06_gauging_and_integration.md), and [7. Wreathing & Discrete Quotients](../guides/07_wreathing.md).

---

## 1. Polynomial Series & Residue Containers

<a id="mqtools.SeriesResult"></a>

### `SeriesResult`

The primary symbolic power-series container `mqtools.SeriesResult`—together with its constructor, properties, arithmetic operators, plethystic methods, character/HWG transformations, and serializers—is documented on its dedicated page at [SeriesResult Facade](series_result.md).

---

<a id="mqtools.PolySeries"></a>

### `PolySeries`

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

Dictionary-backed sparse multivariate Laurent polynomial power series $\sum_{n=0}^{\text{order}} c_n(\mathbf{x})\, t^n$, where each degree-$n$ coefficient $c_n(\mathbf{x})$ maps integer exponent tuples $(e_1, \dots, e_r) \in \mathbb{Z}^r$ to numerical scalars. Used by the variable-elimination Higgs-branch integrator and fast multivariate plethystic recurrences (`pe`, `pl`, `pef`, `plf`), with safety caps raising `MemoryError` whenever total monomial entries exceed `max_terms`, series/delta memory usage exceeds `max_mem_gb`, or available system RAM falls below `min_free_gb`.

#### Parameters

- **`coeffs`** (`list[dict[tuple[int, ...], float | int | complex]]`): Dense list of length `order + 1` whose `n`-th dictionary stores exponent-to-coefficient entries at $t^n$.
- **`order`** (`int`): Truncation degree in the grading variable $t$ (also exposed via the `max_order` property).
- **`min_free_gb`** (`float`, default `0.0`): Minimum free system RAM threshold in gigabytes enforced by `check_memory()` (`0.0` disables the RAM floor).
- **`max_terms`** (`int`, default `10000000`): Maximum total monomial count in `coeffs` before raising `MemoryError`.
- **`fugacities`** (`list[sp.Symbol] | None`, default `None`): Optional symbol list labeling the coordinates of the exponent tuples.
- **`max_mem_gb`** (`float`, default `0.0`): Maximum process/delta memory allocation cap in gigabytes enforced by `check_memory()` (`0.0` disables the allocation cap).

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

#### Factory Classmethods & Properties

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

Construct sparse `PolySeries` instances without assembling raw exponent dictionaries by hand (the read-only property `PolySeries.max_order` aliases `self.order`):

- **`PolySeries.zero(order=10, ...)`**: Return the zero series `[{} for _ in range(order + 1)]`.
- **`PolySeries.from_scalar(scalar, num_vars, order=10, ...)`**: Place `scalar` on the zero-weight tuple `(0,) * num_vars` at $t^0$.
- **`PolySeries.from_sympy(expr, fugacities, t_power=1, ...)`**: Expand a SymPy Laurent polynomial `expr` in `fugacities` and place it at degree $t^{\text{t\_power}}$.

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

#### Plethystic & Constant-Term Integration Methods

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

Evaluate Newton--Girard plethystic recurrences (`pe`, `pl`, `pef`, `plf`) up to `order` (defaulting to `self.order`), project onto unit-circle contour residues $\oint \prod_{i \in I} \frac{dx_i}{2\pi i x_i}$ by filtering exponent tuples with $e_i = 0$ via `integrate_vars` (`None` integrates all variables), extract the scalar $\mathbf{x}^0$ series `[c_0(0), ..., c_order(0)]` via `get_constant_term_series()`, drop numerical noise below `tol` in place via `prune_tol()`, and enforce RAM/monomial bounds via `check_memory()`.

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

#### Symbolic & CAS Conversion Methods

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

Convert a sparse `PolySeries` back into a symbolic [`SeriesResult`](series_result.md#mqtools.SeriesResult) (using `self.fugacities` or `x1, ..., xN` when `fugacities=None`), or format it in ascending powers of `grading_var` as LaTeX or Wolfram Language code.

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

### `ResPoly`

```python
class mqtools.ResPoly(
    data_dict: dict[tuple[int, ...], Any] | Any,
    fugacities: Sequence[Any] | str | Any,
) -> None
```

Lightweight sparse Laurent polynomial container mapping integer exponent tuples $(e_1, \dots, e_r) \in \mathbb{Z}^r$ to numerical coefficients without an auxiliary $t$-grading array, providing $\mathcal{O}(1)$ constant-term lookup $\mathrm{CT}_{\mathbf{z}}[P(\mathbf{z})]$ during Weyl residue integration. Accepts either an explicit exponent dictionary or a symbolic Laurent expression (`sp.Expr` or `SeriesResult`).

#### Parameters

- **`data_dict`** (`dict[tuple[int, ...], Any] | sp.Expr | SeriesResult`): Exponent-tuple dictionary `{(e_1, ..., e_r): coeff}` or symbolic Laurent polynomial to parse.
- **`fugacities`** (`Sequence[sp.Symbol | str] | str`): Ordered coordinate symbols indexing the exponent tuples (exposed via `actual_vars`).

```python
import mqtools as mq


z = mq.symbols("z")
rp = mq.ResPoly({(2,): 1, (0,): 3, (-2,): 1}, [z])
print("Constant term:", rp.get_constant_term(), "| SymPy:", rp.to_sympy())
```

```text
Constant term: 3 | SymPy: z**2 + 3 + z**(-2)
```

#### Conversion & Constant-Term Methods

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

Construct a `ResPoly` from a symbolic Laurent polynomial via `ResPoly.from_sympy(expr, fugacities)`, read off the zero-weight gauge-invariant residue $(0, \dots, 0)$ via `get_constant_term()`, or export the Laurent polynomial as a SymPy expression, LaTeX string, or Wolfram Language expression (with `rp.actual_vars` returning the resolved symbol list).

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

## 2. Moduli Space Hilbert Series Evaluators

<a id="mqtools.hilbert_series"></a>

### `hilbert_series`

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

Unified multi-branch entry point dispatching to standard or discrete-wreathed Coulomb-branch and Higgs-branch evaluators for a $3\text{d}\ \mathcal{N}=4$ quiver $Q$, merging any default options stored in `quiver.hs_kwargs` while partitioning Coulomb-specific (`half_integer`, `max_flux`, `dp_width_threshold`, `dp_state_threshold`, `num_cpus`, `force_dfs`) and Higgs-specific (`max_terms`, `verbose`, `slansky`) keyword arguments when `branch="both"`.

#### Parameters

- **`quiver`** (`Quiver`): Target [`Quiver`](quiver.md#mqtools.Quiver) instance.
- **`branch`** (`str`, default `"coulomb"`): Branch selector: `"coulomb"` (`"cb"`), `"wreathed_coulomb"` (`"wreathed_cb"`), `"higgs"` (`"hb"`), `"wreathed_higgs"` (`"wreathed_hb"`), or `"both"` (`"all"`, `"wreathed_both"`).
- **`order`** (`int | float | None`, default `10`): Maximum truncation degree in $t$.
- **`refined`** (`bool | Sequence[int] | set[int] | None`, default `None`): Retain topological fugacities $z_i$ (Coulomb) or flavor fugacities (Higgs) on all nodes (`True`) or a subset of node indices (`None` defaults to `False` unless `fugacities` is supplied).
- **`as_list`** (`bool`, default `False`): Return a dense coefficient list rather than a [`SeriesResult`](series_result.md#mqtools.SeriesResult).
- **`group`**, **`subgroup`**, **`generators`**, **`wreathed`**: Wreathing subgroup $\Gamma \subseteq \mathrm{Aut}(Q)$ specification (isomorphism label, permutation list, `SymmetryGroup`, or generator cycles).
- **`max_flux`** (`int | dict[int, int] | None`, default `None`): Uniform magnetic flux bound, per-node `{node_id: M_i}` dictionary, or `None` for lacing-scaled bounds on the Coulomb branch.
- **`decoupling_node`** (`int | bool | None`, default `None`): Gauge node index where an overall $\mathrm{U}(1)$ factor is decoupled in unframed unitary quivers (`False` disables decoupling).
- **`double_charge`** (`bool`, default `False`): Rescale grading exponents $t \mapsto t^2$ so half-integer conformal dimensions become integers.
- **`max_mem_gb`** (`float`, default `0.0`): Explicit process/delta memory allocation cap in gigabytes (`<= 0.0` disables hard `MemoryError` enforcement, while Coulomb DP still applies an internal `3.5 GB` soft DP-to-DFS fallback ceiling).
- **`dp_width_threshold`** (`int`, default `5`): Maximum active-frontier cutwidth allowed before Coulomb routing switches from DP to DFS.
- **`dp_state_threshold`** (`int`, default `1000000`): Maximum active-frontier Weyl-box state count allowed before Coulomb routing switches from DP to DFS.
- **`num_cpus`** (`int`, default `1`): Number of in-process Numba worker threads (`numba.prange`) used for parallel Coulomb-branch evaluation; Higgs-branch evaluation runs single-threaded (see [18. Parallel Hilbert Series Verification](../guides/18_parallel_hilbert_series.md)).
- **`force_dfs`** (`bool`, default `False`): Bypass leaf-peeled DP and force Depth-First Search on the Coulomb branch.
- **`max_terms`** (`int`, default `10000000`): Maximum active monomial count per `PolySeries` accumulator on the Higgs branch before raising `MemoryError`.
- **`verbose`** (`bool`, default `False`): Print intermediate variable-elimination progress on the Higgs branch.
- **`slansky`** (`bool`, default `False`): Use Slansky Dynkin label ordering on Higgs-branch flavor characters.
- **`unrefine_nodes`** (`Sequence[int] | int | None`, default `None`): Node indices excluded from fugacity refinement.
- **`fugacities`** (`dict | Sequence | None`, default `None`): Custom `{node_id: symbol}` mapping or symbol sequence.
- **`half_integer`** (`bool | Sequence[int] | set[int] | frozenset[int] | dict[int, int | bool] | None`, default `None`): Shifted half-integer magnetic flux coset control $(\mathbb{Z} + \tfrac{1}{2})^r$ on the Coulomb branch (`None` auto-enables Dirac-admissible half-integer cosets on orthosymplectic quivers).
- **`ungauge_mode`** (`str`, default `"standard"`): Overall $\mathrm{U}(1)$ gauge-fixing scheme (`"standard"` or `"fixed-charge"`).
- **`lattice_constraints`**, **`discrete_gauging`**: Optional magnetic trace/determinant constraints and $\mathbb{Z}_2$ charge-conjugation or $\mathrm{O}(1)$ parity gauging specifications.
- **`warn`** (`bool`, default `True`): Emit diagnostic [`MqtoolsWarning`](core.md#mqtools.MqtoolsWarning) notices for ugly/bad balance or incomplete Higgsing.

#### Returns

- **`list | SeriesResult | tuple[SeriesResult, SeriesResult | None] | None`**: Evaluated branch series, `(hs_coulomb, hs_higgs)` when `branch="both"`, or `None` when the Higgs branch is undefined.

#### Raises

- **`TypeError`**: If `branch` is not a `str`, or `order` / `max_mem_gb` / `num_cpus` has an invalid type.
- **`ValueError`**: If `branch` is not a recognized branch selector, or `order` / `max_mem_gb` / `num_cpus` is negative or non-finite.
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

### `hilbert_series_coulomb_branch`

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

Evaluate the $3\text{d}\ \mathcal{N}=4$ Coulomb-branch Hilbert series via the Cremonesi--Hanany--Zaffaroni monopole formula

$$
\mathrm{HS}_{\mathcal{C}}(Q; t, \mathbf{z}) = \sum_{\mathbf{m} \in \Lambda_w^\vee / \mathcal{W}} t^{\Delta(\mathbf{m})} \mathbf{z}^{\mathbf{J}(\mathbf{m})} P_G(\mathbf{m}; t) \, ,
$$

factorizing tree and star quivers along cut-vertices, routing each biconnected unrefined block between leaf-peeled Dynamic Programming and branch-and-bound Depth-First Search (while routing `refined` evaluations through DFS), and summing Dirac-admissible half-integer flux cosets on orthosymplectic quivers (`half_integer`). On orthosymplectic quivers with `refined=True`, the half-integer magnetic coset is weighted by the discrete $\mathbb{Z}_2$ fugacity `w` ($w^2 = 1$); on mixed orthosymplectic-unitary quivers, an [`MqtoolsWarning`](core.md#mqtools.MqtoolsWarning) notes that refinement is evaluated only via `w` without continuous unitary `z_i` fugacities. For the untwisted affine $\widehat{A}_2$ quiver with an overall $\mathrm{U}(1)$ decoupled at node $0$, the Coulomb branch is $\overline{\mathcal{O}}_{\min}(\mathfrak{sl}_3)$ of dimension $\dim_{\mathbb{C}} = 4$ with spin-$1$ character $\mathbf{8}$ of $\mathfrak{su}_3$.

#### Parameters

- **`quiver`** (`Quiver`): Target [`Quiver`](quiver.md#mqtools.Quiver) instance (inheriting defaults from `quiver.hs_kwargs`).
- **`order`** (`int | float | None`, default `10`): Maximum conformal-dimension truncation order $N$ in $t$ (expanding up to $t^{2N}$ when `double_charge=True`).
- **`refined`** (`bool | Sequence[int] | set[int] | None`, default `None`): Enable topological fugacities (`z0, z1, ...` on unitary quivers, or discrete $\mathbb{Z}_2$ fugacity `w` on orthosymplectic quivers) on all or selected gauge nodes; active refinement routes biconnected blocks to the multivariate DFS engine.
- **`as_list`** (`bool`, default `False`): Return the half-step coefficient list `[c_0, c_{1/2}, ..., c_order]` rather than a [`SeriesResult`](series_result.md#mqtools.SeriesResult).
- **`max_flux`** (`int | dict[int, int] | None`, default `None`): Global magnetic flux cutoff, per-node `{node_id: M_i}` overrides, or `None` for automatic lacing- and chamber-calibrated bounds.
- **`decoupling_node`** (`int | bool | None`, default `None`): Unitary gauge node index used to decouple an overall $\mathrm{U}(1)$ (`None`/`True` selects an optimal long node; `False` disables decoupling).
- **`double_charge`** (`bool`, default `False`): Grade by integer $R$-charge $t^{2\Delta}$ rather than conformal dimension $t^{\Delta}$.
- **`max_mem_gb`** (`float`, default `0.0`): Explicit process/table RAM limit in gigabytes (`<= 0.0` disables hard `MemoryError` caps, while flat-slab DP still falls back softly to DFS when estimated table memory exceeds `3.5 GB`).
- **`dp_width_threshold`** (`int`, default `5`): Maximum peeled-core active-frontier cutwidth for DP before routing to DFS.
- **`dp_state_threshold`** (`int`, default `1000000`): Maximum peeled-core Weyl-box state count for DP before routing to DFS.
- **`num_cpus`** (`int`, default `1`): Number of in-process Numba threads (`numba.prange`) used for Coulomb-branch DP and DFS kernels.
- **`force_dfs`** (`bool`, default `False`): Force Depth-First Search even when `estimate_hs_complexity` selects DP.
- **`unrefine_nodes`**, **`fugacities`**: Node indices to specialize to $1$, or custom `{node_id: expr}` / sequence fugacity overrides.
- **`half_integer`** (`bool | Sequence[int] | set[int] | frozenset[int] | dict[int, int | bool] | None`, default `None`): Include shifted $(\mathbb{Z} + \tfrac{1}{2})^r$ magnetic flux cosets globally (`True`/`False`), on listed node indices, or via per-node `{node_id: flag}` dictionary (`None` auto-detects Dirac-admissible orthosymplectic cosets).
- **`group`**, **`subgroup`**, **`generators`**, **`wreathed`**: Optional wreathing forwarding parameters delegating to `hilbert_series_coulomb_branch_wreathed`.
- **`ungauge_mode`**, **`lattice_constraints`**, **`discrete_gauging`**, **`warn`**: Gauge-fixing scheme (`"standard"` or `"fixed-charge"`), linear determinant constraints, $\mathbb{Z}_2$ discrete gauging, and [`MqtoolsWarning`](core.md#mqtools.MqtoolsWarning) toggle.

#### Returns

- **`list | SeriesResult`**: Truncated Coulomb-branch Hilbert series (`SeriesResult` by default, or `list[int]` when `as_list=True`).

#### Raises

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

### `hilbert_series_coulomb_branch_wreathed`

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

Evaluate the wreathed Coulomb-branch Hilbert series $\mathrm{HS}_{\mathcal{C}}(Q \rtimes \Gamma; t, \mathbf{z})$ by averaging over the $\gamma$-fixed magnetic coweight sublattices $(\Lambda_w^\vee)^\gamma / \mathcal{W}^\gamma$ for conjugacy classes of $\Gamma \subseteq \mathrm{Aut}(Q)$. On unitary quivers, per-cycle magnetic trace parities $(-1)^{w_{\text{eff}}(\gamma, c)\sum_a m_{c,a}}$ are computed from the abelianized Bullimore--Dimofte--Gaiotto chiral-ring 2-cocycle in $H^2\!\big(\Gamma, \mathrm{Hom}(\Lambda_{\text{top}}, \mathbb{Z}_2)\big)$ with $2$-primary antipodal chord parity and Weisfeiler--Lehman equalization of symmetric fixed $1$-cycles (defaulting unconstrained fixed $1$-cycles on framed quivers to $w_{\text{eff}}(\gamma, (u)) = 0$ in the node flux basis), and when no $\Gamma$-fixed primitive long $\mathrm{U}(N)$ node exists (`decoupling_node=None` or `True`), `mqtools` decouples an admissible primitive $\gamma$-cycle per twisted sector (see [07. Wreathing & Discrete Quotients](../guides/07_wreathing.md)). Folding two outer $\mathrm{U}(1)$ legs of the $\widehat{D}_4$ affine star quiver under $\Gamma = \mathbb{Z}_2$ reduces the spin-$1$ adjoint dimension from $\dim \mathfrak{so}_8 = 28$ to $\dim \mathfrak{so}_7 = 21$, matching $\overline{\mathcal{O}}_{\min}(\mathfrak{so}_7)$.

#### Parameters

- **`quiver`** (`Quiver`): Target [`Quiver`](quiver.md#mqtools.Quiver) instance.
- **`order`**, **`refined`**, **`as_list`**, **`double_charge`**: Truncation order, orbit-folded topological refinement (`z_u -> z_{min(O)}` or orthosymplectic $\mathbb{Z}_2$ fugacity `w`), dense list output, and doubled $R$-charge grading.
- **`group`**, **`subgroup`**, **`generators`**: Wreathing subgroup $\Gamma \subseteq \mathrm{Aut}(Q)$ name (`"S2"`, `"double_transposition"`, `"Z3"`, `"S3"`, `"full"`), `SymmetryGroup`, or disjoint-cycle generator list (defaulting to the full automorphism group when omitted).
- **`max_flux`**, **`decoupling_node`**, **`ungauge_mode`**, **`half_integer`**: Magnetic flux bounds, overall $\mathrm{U}(1)$ decoupling selector (`None`/`True` uses a $\Gamma$-fixed long $\mathrm{U}(N)$ node when present or per-element $\gamma$-cycle decoupling on fixed-point-free actions), ungauging mode, and shifted $(\mathbb{Z} + \tfrac{1}{2})^r$ coset specification.
- **`max_mem_gb`**, **`dp_width_threshold`**, **`dp_state_threshold`**, **`num_cpus`**, **`force_dfs`**: Memory cap (`<= 0.0` disables hard `MemoryError` while keeping the `3.5 GB` soft DP-to-DFS fallback), DP cutwidth/state thresholds, Coulomb-only Numba thread count (`num_cpus >= 1`), and explicit DFS override.
- **`unrefine_nodes`**, **`fugacities`**, **`lattice_constraints`**, **`discrete_gauging`**, **`warn`**: Fugacity specializations, linear determinant constraints, simultaneous $\mathbb{Z}_2^{\mathcal{C}}$ discrete gauging, and [`MqtoolsWarning`](core.md#mqtools.MqtoolsWarning) control.

#### Returns

- **`list | SeriesResult`**: $\Gamma$-averaged wreathed Coulomb-branch Hilbert series.

#### Raises

- **`ValueError`**: If `subgroup`/`generators` do not define a valid automorphism subgroup of `quiver`, if $\Gamma$ has a discrete wreathing anomaly ($H^2(\Gamma, \mathrm{Hom}(\Lambda_{\text{top}}, \mathbb{Z}_2)) \neq 0$, such as `"Z4"` on $K_4^{(1)}$), or if `order` / `num_cpus` is out of range.
- **`MemoryError`**: If `max_mem_gb > 0` and twisted-sector evaluation exceeds `max_mem_gb`.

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

### `hilbert_series_higgs_branch`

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

Evaluate the $3\text{d}\ \mathcal{N}=4$ Higgs-branch Hilbert series via the Molien--Weyl plethystic contour integral

$$
\mathrm{HS}_{\mathcal{H}}(Q; t, \mathbf{f}) = \oint_{\lvert x_a \rvert = 1} d\mu_G(\mathbf{x})\, \mathrm{PE}\!\left[\chi_{\text{hyper}}(\mathbf{x}, \mathbf{f})\, t^{1/2} - \chi_{\mathrm{adj}(G)}(\mathbf{x})\, t\right] ,
$$

eliminating gauge torus variables by greedy minimum-degree variable elimination on `PolySeries` accumulators (inheriting default `max_mem_gb`, `max_terms`, and `verbose` values from `quiver.hs_kwargs`, and returning `None` with an `MqtoolsWarning` if $Q$ is non-Lagrangian or incompletely Higgsed). Whenever `quiver.free_hypers = k_free > 0`, the $2 k_{\text{free}}$ decoupled complex half-hypermultiplets contribute the unrefined factor $(1 - t^{1/2})^{-2 k_{\text{free}}}$ (or $(1 - t)^{-2 k_{\text{free}}}$ when `double_charge=True`) even when `refined=True`, avoiding extra $\mathrm{USp}(2 k_{\text{free}})$ fugacities that would overload the refined flavor fugacity tuple of the interacting quiver. For $\mathrm{U}(1)$ SQED with $3$ flavors (`1-[3]`), the Higgs branch is $\overline{\mathcal{O}}_{\min}(\mathfrak{sl}_3)$ with $\mathrm{HS}_{\mathcal{H}}(t) = 1 + 8t + 27t^2 + 64t^3 + \mathcal{O}(t^4)$.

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

### `hilbert_series_higgs_branch_wreathed`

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

Evaluate the wreathed Higgs-branch Hilbert series $\mathrm{HS}_{\mathcal{H}}(Q \rtimes \Gamma; t, \mathbf{f})$ over the disconnected gauge group $G \rtimes \Gamma$ by folding each $\gamma$-cycle $c$ of length $L_c$ into a diagonal gauge factor with $F$-term numerator at $t^{L_c}$ and hypermultiplet orbit denominator at $t^{L_{\mathcal{O}}/2}$ (or $t^{2 L_c}$ and $t^{L_{\mathcal{O}}}$ when `double_charge=True`) and averaging the twisted Weyl integrals over $\Gamma$ (defaulting to the full `quiver.get_symmetries()` group when `group` and `generators` are `None`, inheriting `max_mem_gb`, `max_terms`, and `verbose` from `quiver.hs_kwargs`, and multiplying any `quiver.free_hypers = k_free > 0` sector by the unrefined factor $(1 - t^{1/2})^{-2 k_{\text{free}}}$ without adding extra $\mathrm{USp}(2 k_{\text{free}})$ fugacities).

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

### `pe`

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

Evaluate the bosonic Plethystic Exponential of a `SeriesResult`, `sp.Expr`, string, dense coefficient `list`, or `PolySeries`, defined for $f(0; \mathbf{z}) = 0$ by

$$
\mathrm{PE}[f(t; \mathbf{z})] = \exp\!\left(\sum_{k=1}^\infty \frac{f(t^k; \mathbf{z}^k)}{k}\right) .
$$

When `expr` is a $t$-independent character polynomial and `degree` is omitted, `expr` is multiplied by $t^1$; raises `TypeError` for unsupported input types.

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

### `pl`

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

Evaluate the bosonic Plethystic Logarithm $\mathrm{PL}[g] = \sum_{k=1}^\infty \frac{\mu(k)}{k} \log g(t^k; \mathbf{z}^k)$ (the exact inverse of `pe`) on a `SeriesResult`, `sp.Expr`, string, coefficient `list`, or `PolySeries`. Raises `ValueError` if the constant term vanishes and emits an `MqtoolsWarning` when normalizing $c_0 \neq 1$ (`warn=True`). For the Coulomb branch $\mathbb{C}^2 / \mathbb{Z}_3$ of `1-[3]`, $\mathrm{PL}[\mathrm{HS}_{\mathcal{C}}] = t + 2t^{3/2} - t^3$ encodes the defining hypersurface $u v = w^3$.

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

### `pef`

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

Evaluate the fermionic Plethystic Exponential $\mathrm{PEF}[f(t; \mathbf{z})] = \exp\bigl(\sum_{k=1}^\infty (-1)^{k-1} f(t^k; \mathbf{z}^k) / k\bigr)$ generating exterior powers of `expr` up to `order` (defaulting to `expr.order` or `10`), placing $t$-independent characters at $t^1$ when `degree=None`; raises `TypeError` on unsupported types.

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

### `plf`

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

Evaluate the fermionic Plethystic Logarithm $\mathrm{PLF}[g] = \sum_{k=1}^\infty \frac{h(k)}{k}\log g(t^k; \mathbf{z}^k)$ satisfying $\mathrm{PLF}[\mathrm{PEF}[f]] = f$ on a `SeriesResult`, `sp.Expr`, string, coefficient `list`, or `PolySeries`, where $h = \tilde{g}^{-1}$ is the Dirichlet inverse of $\tilde{g}(k) = (-1)^{k-1}$ ($h(m) = \mu(m)$ and $h(2^a m) = 2^{a-1}\mu(m)$ for $a \ge 1$ and odd $m$). Raises `ValueError` if the constant term vanishes ($c_0 = 0$) and emits an [`MqtoolsWarning`](core.md#mqtools.MqtoolsWarning) when normalizing $c_0 \neq 1$ (`warn=True`, suppressible via `warn=False`).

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

### `resum_hilbert_series`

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

Reconstruct a closed rational generating function $P(t) / \prod_i (1 - t^{d_i})^{a_i}$ with palindromic (or anti-palindromic) numerator from a truncated univariate `SeriesResult`, `sp.Expr`, or coefficient sequence, supporting both integer and half-integer $t$-gradings and returning `None` if no palindromic fit exists with $\sum_i a_i \le \text{max\_denom\_power}$. When fewer than two trailing zero orders above $\deg P$ confirm numerator termination, an [`MqtoolsWarning`](core.md#mqtools.MqtoolsWarning) is emitted (controlled by `warn`) and `None` is returned when `strict=True`. For $\mathbb{C}^2 / \mathbb{Z}_3$ (`1-[3]`), resummation recovers $(1 + t^{3/2}) / ((1 - t)(1 - t^{3/2})) = (1 - t^3) / ((1 - t)(1 - t^{3/2})^2)$.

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

### `generate_fluxes`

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

Return an iterator over dominant Weyl-ordered GNO magnetic flux tuples $\mathbf{m} = (m_1, \dots, m_{\text{rank}})$ bounded by $\text{max\_flux}$. For default unitary calls (`algebra="U"`, `global_form=None`, `half_integer=False`), returns a zero-allocation `itertools.combinations_with_replacement` iterator over $m_1 \ge m_2 \ge \dots \ge m_{\text{rank}}$ with $\lvert m_a \rvert \le \text{max\_flux}$ (containing $\binom{2\,\text{max\_flux} + \text{rank}}{\text{rank}}$ tuples); for non-default `algebra` (`"SU"`, `"SO"`, `"USp"`, `"G2"`..`"E8"`, or physics strings such as `"SO(4)"` and `"Spin(5)"`), `global_form` (`"Spin"`, `"O+"`, `"O-"`, `"Pin+"`, `"Pin-"`, `"Ad"`), or `half_integer=True`, delegates to the exact Weyl-chamber lattice generator (returning `sp.Rational(k, 2)` tuples on shifted half-integer cosets).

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

### `local_monopole_dim_2x`

```python
mqtools.local_monopole_dim_2x(
    quiver: Quiver,
    node_idx: int,
    m_vec: Sequence[int] | int,
    flavor_map: dict[int, int] | None = None,
) -> int
```

Compute the integer doubled local monopole conformal dimension $2\Delta_{\text{loc}}(u; \mathbf{m}_u)$ at gauge node `node_idx` of `quiver`, combining the negative vector-multiplet root sum $-2\sum_{\alpha \in \Delta_+(G_u)} \lvert\alpha(\mathbf{m}_u)\rvert$ with positive hypermultiplet contributions from adjacent flavor nodes and self-loops; raises `ValueError` if Dirac quantization is violated.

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

### `mixing_dim_2x`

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

Compute the integer doubled bifundamental hypermultiplet conformal dimension $2\Delta_{\text{mix}}(u, v; \mathbf{m}_u, \mathbf{m}_v)$ on an edge connecting gauge nodes $u$ and $v$. Accepts either `(m_u, m_v, edge_weight=1, *, u_algebra="U", v_algebra="U", u_N=None, v_N=None)` (where `edge_weight` may be `w`, `(q_u, q_v)`, or `(w, q_u, q_v)`) or the quiver-aware form `mixing_dim_2x(quiver, u, v, m_u, m_v[, edge_weight])` reading endpoint algebras, defining dimensions, and edge multiplicities from `quiver` for unitary, orthosymplectic (including the $1/2$ half-hypermultiplet factor on self-conjugate pairs), and exceptional gauge nodes.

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

### `delta_contribution`

```python
mqtools.delta_contribution(
    quiver: Quiver,
    m_map: dict[int, Sequence[int] | int] | Sequence[Sequence[int] | int],
    grading_var: str | sp.Symbol | None = None,
    as_exponent: bool = False,
) -> int | float | sp.Rational | SeriesResult
```

Evaluate the total monopole conformal dimension $\Delta(\mathbf{m})$ over `quiver` for a node-to-flux mapping `m_map` (filling missing nodes with zero flux), returning the numeric dimension when `as_exponent=True` or `grading_var=None`, and the symbolic monomial $t^{\Delta(\mathbf{m})}$ wrapped in [`SeriesResult`](series_result.md#mqtools.SeriesResult) when `grading_var` is provided with `as_exponent=False`.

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

### `prefactor`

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

Compute the classical Casimir dressing factor $P_G(\mathbf{m}; t) = \prod_a (1 - t^{d_a})^{-1}$ of the residual gauge stabilizer $H(\mathbf{m}) \subseteq G$ as a rational [`SeriesResult`](series_result.md#mqtools.SeriesResult) for classical (`"U"`, `"SU"`, `"USp"`, `"SO"`, `"O"`), spin/pin (`global_form` in `{"Spin", "O", "O+", "O-", "Pin+", "Pin-"}` with parity `parity_eta`), and exceptional (`"G2"`..`"E8"`, including `"Ad"` on `E6`/`E7`) gauge groups.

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

### `prefactor_series_2x`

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

Compute the sparse dictionary `{deg_2x: coeff}` of non-zero Taylor expansion coefficients of the Casimir prefactor $P_G(\mathbf{m}; t)$ in doubled-charge grading $t^{2\Delta}$ up to `order_2x`.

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

### `estimate_hs_complexity`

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

Inspect the active-frontier cutwidth, Weyl-box state count, and 62-bit packed key width after bottom-up degree-$1$ leaf peeling on `quiver`, resolving `max_flux=None` via `order` and `quiver.classify_quiver()` and returning `True` when Coulomb-branch routing selects Depth-First Search (DFS) and `False` when it selects Dynamic Programming (DP). Returns `True` whenever `force_dfs=True`, `refined` is active (`True` or a non-empty node collection), or multi-gauge hyperedges ($p \ge 3$ gauge endpoints) are present; note that `coulomb_hs` first decomposes cut-vertex quivers via `decompose_branches` before applying this routing predicate to each biconnected block.

#### Parameters

- **`quiver`** (`Quiver`): Target [`Quiver`](quiver.md#mqtools.Quiver) instance (also available as `quiver.estimate_hs_complexity(...)`).
- **`max_flux`** (`int | dict[int, int] | None`, default `None`): Global or per-node magnetic flux cutoff (`None` infers per-node bounds from `order`).
- **`force_dfs`** (`bool`, default `False`): Return `True` unconditionally when set.
- **`decoupling_node`** (`int | bool | None`, default `None`): Gauge node index decoupled in unframed unitary components (`False` disables decoupling).
- **`dp_width_threshold`** (`int`, default `5`): Maximum active-frontier cutwidth for DP (`False`).
- **`dp_state_threshold`** (`int`, default `1000000`): Maximum active-frontier Weyl-box state count for DP (`False`).
- **`order`** (`int | float`, default `10`): Truncation order used to resolve `max_flux=None`.
- **`refined`** (`bool | Sequence[int] | set[int] | None`, default `False`): Whether topological refinement is active (`True` or non-empty node subset routes to DFS).

#### Returns

- **`bool`**: `True` if solver routing selects DFS; `False` if it selects leaf-peeled DP.

#### Raises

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

### `find_cut_vertices`

```python
mqtools.find_cut_vertices(
    quiver: Quiver,
) -> set[int]
```

Return the set of gauge node indices that act as articulation points (cut-vertices) of the gauge subgraph of `quiver` (including multi-node hyperedge adjacency while treating flavor nodes as boundary attachments).

#### Raises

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

### `get_best_cut_vertex`

```python
mqtools.get_best_cut_vertex(
    quiver: Quiver,
) -> int | None
```

Identify the gauge cut-vertex whose removal splits its connected gauge component in `quiver` into the maximum number of disconnected gauge branches, or return `None` when the gauge subgraph has no articulation point.

#### Raises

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

### `decompose_branches`

```python
mqtools.decompose_branches(
    quiver: Quiver,
    cut_vertex: int,
) -> list[set[int]]
```

Partition the connected gauge component of `cut_vertex` in `quiver` around `cut_vertex`, returning a list of node-index sets in which each branch contains its gauge component, any flavor nodes attached to those gauge nodes, and the shared `cut_vertex` itself.

#### Raises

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

### `group_isomorphic_branches`

```python
mqtools.group_isomorphic_branches(
    quiver: Quiver,
    branches: list[set[int]],
    cut_vertex: int | None = None,
) -> list[tuple[set[int], list[dict[int, int]]]]
```

Group isomorphic branch sets returned by `decompose_branches` via directed charge-graph isomorphism (matching node ranks, algebras, global forms, refinement flags, and edge multiplicities), returning `(representative_branch_set, list_of_node_mappings)` pairs so identical legs are evaluated once and raised to multiplicity powers.

#### Raises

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

### `integrate_series`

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

Project a graded `SeriesResult` or `sp.Expr` onto invariants of a continuous Lie group (`"U(1)"`, `"SU(N)"`, `"SO(N)"`, `"USp(2N)"`, or Cartan `"A_r"`..`"G_2"`), an abelian discrete product (`"Zn"`, `"Z2 x Z2"`), or a non-abelian finite subgroup (`"BDn"`, `"2T"`/`"BT"`, `"2O"`/`"BO"`, `"2I"`/`"BI"`, `"Sn"`, `"Altn"`, or custom `conjugacy_classes` with optional `irrep_chi` character projection). Averaging the $\mathbb{C}^2$ doublet $\mathrm{PE}[\chi_{[1]}^{\mathfrak{su}_2}(z)\, t^{1/2}]$ over the binary dihedral group $\mathrm{BD}_2$ of order $8$ reproduces the $D_4$ Kleinian Hilbert series $1 + 2t^2 + t^3 + 3t^4 + \mathcal{O}(t^5)$.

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

### `haar_measure`

```python
mqtools.haar_measure(
    algebra: str | RootSpace,
    rank: int | None = None,
    epsilon: int = 0,
    fugacity_prefix: str = "z",
    slansky: bool = False,
) -> tuple[SeriesResult, list[sp.Symbol]]
```

Return `(measure_series, variables_list)` for the reduced positive-root Weyl Haar kernel $\Delta_+(\mathbf{z}) = \prod_{\alpha \in \Phi_+} (1 - \mathbf{z}^\alpha)$ of a classical, exceptional, or direct-sum algebra. When called with two arguments `(algebra, rank)`, `rank` denotes the defining unitary dimension $N$ for `"U"` ($N$ variables) and `"SU"` ($N - 1$ variables), half-dimension $\lfloor M/2 \rfloor$ for `"SO"` (with `epsilon=1` selecting $\mathrm{SO}(2r+1)$), symplectic rank $n$ for `"USp"` ($\mathrm{USp}(2n)$), and the Cartan rank $r$ for `"A"`..`"G"`; also accepts single Cartan/physics strings (`"A2"`, `"SU(3)"`, `"SO(5)"`, `"USp(4)"`, `"E6"`, `"A2 + U1"`) and [`RootSpace`](lie_algebras.md#mqtools.RootSpace) instances, raising `ValueError` on missing/invalid ranks or odd symplectic dimensions and `NotImplementedError` on unknown families.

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

### `get_dynkin`

```python
mqtools.get_dynkin(
    algebra: str,
    rank: int | str | None = None,
    irrep: str = "fundamental",
    slansky: bool = False,
) -> list[int]
```

Return the highest-weight Dynkin label list `[a_1, ..., a_r]` for `irrep` (`"fundamental"` / `"fund"`, `"antifundamental"` / `"antifund"`, `"adjoint"` / `"adj"`, or `"trivial"` / `"singlet"` returning `[0, ..., 0]`) of `(algebra, rank)` in Bourbaki (`slansky=False`) or Slansky (`slansky=True`) node numbering, where `rank` denotes the defining dimension $N$ for two-argument `"U"` and `"SU"` calls, the Cartan rank $r$ for two-argument `"A"`..`"G"` / `"SO"` / `"USp"` calls, or the `irrep` selector when `algebra` is a complete string (`"SU(N)"`, `"SO(M)"`, `"O+(M)"`, `"Pin+(M)"`, `"USp(2n)"`, `"E6"`); raises `ValueError` for unsupported `(algebra, rank, irrep)` combinations.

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

### `higgs_bifundamental_character`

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

Evaluate the full hypermultiplet character $\chi_{R_u}^{\mathfrak{g}_u}(\mathbf{u})\, \chi_{\bar{R}_v}^{\mathfrak{g}_v}(\mathbf{v}) + \chi_{\bar{R}_u}^{\mathfrak{g}_u}(\mathbf{u})\, \chi_{R_v}^{\mathfrak{g}_v}(\mathbf{v})$ as a [`SeriesResult`](series_result.md#mqtools.SeriesResult), supporting the 6-argument form `(u_alg, u_hw, v_alg, v_hw, u_fugs, v_fugs)`, the 4-argument shorthand `(u_alg, v_alg, u_fugs, v_fugs)` with fundamental endpoints, the 2-argument shorthand `(u_alg, v_alg)` (assigning default fugacity prefixes `"u"` and `"v"`), and unrefined `1` specializations; raises `ValueError` when `v_algebra` is omitted.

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

### `unrefine`

```python
mqtools.unrefine(
    hs: SeriesResult | sp.Expr,
    *nodes_or_fugacities: Any,
    **subs: Any,
) -> SeriesResult
```

Functional wrapper around [`SeriesResult.unrefine`](series_result.md#mqtools.SeriesResult.unrefine) setting all (or specified) non-grading fugacities or quiver node IDs in `hs` to $1$ while preserving the grading variable $t$.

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

### `collect_expansion`

```python
mqtools.collect_expansion(
    expr: Any,
    grading_var: str | sp.Symbol | None = None,
) -> SeriesResult
```

Collect an expanded symbolic expression or coefficient sequence in ascending powers of `grading_var` (defaulting to `t`), simplifying fugacity exponents at each degree and returning a [`SeriesResult`](series_result.md#mqtools.SeriesResult).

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

### `omega_z2_replace`

```python
mqtools.omega_z2_replace(
    expr: Any,
    omega_var: str | sp.Symbol = "w",
) -> SeriesResult
```

Reduce integer powers of a $\mathbb{Z}_2$ parity fugacity `omega_var` modulo $\omega^2 = 1$ ($\omega^{2k} \mapsto 1$, $\omega^{2k+1} \mapsto \omega$) in orthosymplectic and charge-conjugation-graded series.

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

### `rewrite_in_fugacities`

```python
mqtools.rewrite_in_fugacities(
    series: Any,
    fugacity_map: Any,
    fugacities: Any = None,
    target_fugacities: Any = None,
    slansky: bool = False,
) -> Any
```

Rewrite a `SeriesResult`, `sp.Expr`, or coefficient `list` in new fugacities given a substitution dictionary, an [`AlgebraMatch`](lie_algebras.md#mqtools.AlgebraMatch) from `identify_algebra`, or a target Lie algebra string (solving for the fundamental-weight fugacity isomorphism from the spin-$1$ adjoint character); raises `ValueError` if no isomorphism exists and `TypeError` if `fugacity_map` is neither a mapping nor a `str`.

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

### `decompose_series_characters`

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

Decompose a graded `SeriesResult`, `sp.Expr`, or coefficient `list` order-by-order into [`RepSum`](lie_algebras.md#mqtools.RepSum) multiplicity dictionaries of `algebra` (accepting both `(series, fugacities, algebra)` and the 2-argument shorthand `(series, algebra)`); raises `ValueError` if `algebra` is omitted and not stored on `series`.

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

### `highest_weight_generating_function`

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

Construct the Highest Weight Generating Function $\mathrm{HWG}(t, \boldsymbol{\mu}) = \sum_{k, \boldsymbol{\lambda}} c_{k, \boldsymbol{\lambda}} \bigl(\prod_{i=1}^r \mu_i^{\lambda_i}\bigr) t^k$ from a character-decomposed list/dict or a refined `SeriesResult` / `sp.Expr` paired with `algebra`; raises `ValueError` if an undecomposed symbolic series is passed without `algebra`. For $\overline{\mathcal{O}}_{\min}(\mathfrak{sl}_3)$ (`affine_dynkin_quiver("A2")`), $\mathrm{HWG}(t, m_{1,1}, m_{1,2}) = \sum_{k \ge 0} (m_{1,1} m_{1,2} t)^k = \mathrm{PE}[m_{1,1} m_{1,2} t]$.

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

### `hwg_to_hs`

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

Invert a polynomial, rational, or string Highest Weight Generating Function `expr` up to $t^{\text{order}}$ by replacing each highest-weight monomial $\prod_{i=1}^r \mu_i^{\lambda_i}$ with its Weyl character polynomial $\chi_{\boldsymbol{\lambda}}(\mathbf{z})$ of `algebra`; raises `ValueError` if `algebra` is neither supplied nor attached to `expr`.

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

### `to_latex`

```python
mqtools.to_latex(
    expr: Any,
    grading_var: str | sp.Symbol | None = None,
) -> str
```

Convert a `SeriesResult`, `sp.Expr`, or coefficient sequence into a LaTeX math string ordered in ascending powers of `grading_var` (with normalized positive-leading denominator factors for rational functions and subscripted fugacities).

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

### `to_mathematica`

```python
mqtools.to_mathematica(
    expr: Any,
    grading_var: str | sp.Symbol | None = None,
) -> str
```

Convert a `SeriesResult`, `sp.Expr`, or coefficient sequence into Wolfram Language syntax ordered in ascending powers of `grading_var`, formatting numbered fugacities as indexed expressions `z[i]`.

```python
import mqtools as mq


hs = mq.hilbert_series_coulomb_branch(mq.Quiver("1-[2]"), order=6).resum()
print(mq.to_mathematica(hs))
```

```text
(1 + t)/(1 - t)^2
```
