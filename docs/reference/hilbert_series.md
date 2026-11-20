# Hilbert Series, Plethystics & Integration Reference

This module documents the public classes and functions in `mqtools.hilbert_series` (all hoisted to the top-level `mqtools` namespace) for evaluating Coulomb and Higgs branch Hilbert series, performing plethystic calculus and rational resummation, inspecting monopole formula building blocks, decomposing cut-vertices, and integrating over continuous or discrete gauge groups.

---

## 1. Series Result & Polynomial Engine Classes

### `SeriesResult` {: #mqtools.SeriesResult }

```python
class mqtools.SeriesResult(
    expr: Any,
    grading_var: str | sp.Symbol | None = None,
    fugacities: Any = None,
    order: int | float | None = None,
    branch: str | None = None,
    node_fugacities: dict[int, tuple[sp.Symbol, ...]] | None = None,
    double_charge: bool = False,
    decompositions: list | dict | None = None,
    algebra: str | None = None,
)
```

Rich symbolic container wrapping a SymPy Hilbert series, Plethystic Logarithm, or Highest Weight Generating Function (HWG). Supports arithmetic (`+`, `-`, `*`, `/`, `**`), degree indexing (`hs[k]`, `hs[a:b]`), fugacity unrefinement, plethystic transformations, rational resummation, Lie algebra character decomposition, Weyl/Molien integration, and LaTeX/Mathematica export.

#### Attributes & Properties

| Property | Type | Description |
| :--- | :--- | :--- |
| `expr` | `sympy.Expr` | Underlying SymPy polynomial or rational expression |
| `grading_var` | `sympy.Symbol` | Grading variable $t$ (defaults to `Symbol('t')`) |
| `fugacities` | `list[sympy.Symbol]` | Active topological or flavor fugacity symbols |
| `order` | `int \| float \| None` | Truncation order $N$ in `grading_var` |
| `branch` | `str \| None` | Moduli space branch (`"coulomb"` or `"higgs"`) |
| `node_fugacities` | `dict[int, tuple[sp.Symbol, ...]] \| None` | Mapping from quiver node IDs to assigned fugacity symbols |
| `double_charge` | `bool` | Whether exponents represent doubled $R$-charges $2\Delta$ |
| `decompositions` | `list \| dict \| None` | Optional cached character decompositions per $t$-degree |
| `algebra` | `str \| None` | Associated global symmetry Lie algebra(s) |

#### Indexing, Slicing & Coefficient Methods

| Method | Signature | Description |
| :--- | :--- | :--- |
| `__getitem__` | `hs[key: int \| slice] -> Expr \| list[Expr]` | Extracts the coefficient of $t^{\text{key}}$ for an integer, or a list of coefficients $[c_{\text{start}}, \dots, c_{\text{stop}-1}]$ for a slice |
| `at_degree` | `at_degree(degree: int = 1) -> Expr` | Extracts the symbolic coefficient at $t^{\text{degree}}$ |
| `coeff` | `coeff(var_or_deg: Any, n: int \| None = None) -> Expr` | If passed an integer `k`, returns the coefficient of $t^k$; if passed `(var, n)`, returns `self.expr.coeff(var, n)` |
| `coefficients` | `coefficients(as_sympy: bool = False, order: int \| None = None) -> list[int \| float \| Expr]` | Returns the dense Taylor coefficient list $[c_0, c_1, \dots, c_{\text{order}}]$ |
| `to_list` | `to_list(order: int \| None = None) -> list[int \| float \| Expr]` | Alias for `coefficients(as_sympy=False, order=order)` |
| `from_list` | `SeriesResult.from_list(coeffs: Sequence[Any], grading_var=None, order=None, double_charge=False, **kwargs) -> SeriesResult` | Reconstructs a symbolic polynomial in $t$ from a coefficient list $[c_0, c_1, \dots]$ (where index $k$ is $t^{k/2}$ when `double_charge=False` or $t^k$ when `double_charge=True`) |

#### Expansion, Substitution & Unrefinement Methods

| Method | Signature | Description |
| :--- | :--- | :--- |
| `expand` | `expand(order: int \| None = None, **kwargs) -> SeriesResult` | Expands rational or factored expressions into a Taylor polynomial up to `order` |
| `truncate` | `truncate(order: int \| None = None) -> SeriesResult` | Truncates terms above $t^{\text{order}}$ |
| `subs` | `subs(*args, **kwargs) -> SeriesResult` | Applies SymPy `.subs(...)` while preserving `SeriesResult` metadata |
| `unrefine` | `unrefine(*nodes_or_fugacities: int \| str \| Symbol, **subs: Any) -> SeriesResult` | Sets all fugacities to $1$ when called with no arguments, or unrefines specified quiver node IDs / fugacity symbols |
| `collect` | `collect(grading_var: Symbol \| str \| None = None) -> SeriesResult` | Groups Laurent coefficients by powers of `grading_var` |

#### Plethystic & Rational Resummation Methods

| Method | Signature | Description |
| :--- | :--- | :--- |
| `pl` | `pl(order=None, variables=None, as_list=False, fugacities=None, *, warn=True) -> SeriesResult \| list[int]` | Evaluates the bosonic Plethystic Logarithm $\mathrm{PL}[\text{self}]$ |
| `pe` | `pe(order=None, variables=None, as_list=False, fugacities=None, degree=None) -> SeriesResult \| list[int]` | Evaluates the bosonic Plethystic Exponential $\mathrm{PE}[\text{self}]$ |
| `pef` | `pef(order=None, variables=None, as_list=False, fugacities=None, degree=None) -> SeriesResult \| list[int]` | Evaluates the fermionic Plethystic Exponential $\mathrm{PEF}[\text{self}]$ |
| `plf` | `plf(order=None, variables=None, as_list=False, fugacities=None, *, warn=True) -> SeriesResult \| list[int]` | Evaluates the fermionic Plethystic Logarithm $\mathrm{PLF}[\text{self}]$ |
| `resum` | `resum(grading_var=None, order=None, max_denom_power=50) -> SeriesResult \| None` | Reconstructs a palindromic rational generating function $P(t) / \prod_a (1 - t^{d_a})$ from the truncated Taylor expansion |

#### Global Symmetry, Character & Integration Methods

| Method | Signature | Description |
| :--- | :--- | :--- |
| `identify_algebra` | `identify_algebra(source_fugacities=None, target_fugacities=None, depth=2, nodes=None, allow_inverses=False, return_all=False, verbose=False, power=None, use_pl=False, orthosymplectic=False) -> AlgebraMatch \| list[AlgebraMatch]` | Identifies the global symmetry Lie algebra $\mathfrak{g}$ from the $\mathcal{O}(t)$ (or $\mathcal{O}(t^{\text{power}})$) character and constructs the [`AlgebraMatch`](lie_algebras.md#mqtools.AlgebraMatch) fugacity map into standard Dynkin coordinates |
| `rewrite_in_fugacities` | `rewrite_in_fugacities(fugacity_map, fugacities=None, target_fugacities=None) -> SeriesResult` | Rewrites the refined series using a monomial fugacity dictionary obtained from `identify_algebra` |
| `decompose` | `decompose(algebra=None, fugacities=None, grading_var=None, slansky=False, as_list=False, order=None, max_t=None, max_order=None) -> SeriesResult \| dict[int, RepSum]` | Decomposes each $t^k$ coefficient into irreducible representations ([`RepSum`](lie_algebras.md#mqtools.RepSum)) of `algebra` (aliases: `decompose_characters`, `character_decomposition`, `decompose_series_characters`) |
| `to_hwg` | `to_hwg(algebra=None, hw_fugacities="m", fugacities=None, grading_var=None, slansky=False, order=None, max_t=None, max_order=None) -> SeriesResult` | Converts a refined Hilbert series into its Highest Weight Generating Function $\mathrm{HWG}(t, \mu_1, \dots, \mu_r)$ |
| `to_hs` | `to_hs(algebra=None, hw_fugacities="m", fugacities=None, grading_var=None, order=None, max_t=None, max_order=None, as_list=False) -> SeriesResult \| list[int]` | Expands a Highest Weight Generating Function back into a refined (or unrefined) Hilbert series |
| `integrate` | `integrate(group, fugacities=None, *, vector_factor=False, vector_power=None, representation="fundamental", conjugacy_classes=None, irrep_chi=None, grading_var=None, slansky=False) -> SeriesResult` | Integrates or averages `self` over a continuous Lie group or finite discrete group $\Gamma$ |

#### Export Methods

| Method | Signature | Description |
| :--- | :--- | :--- |
| `to_latex` | `to_latex(grading_var: Symbol \| str \| None = None) -> str` | Formats the series or character decomposition as a LaTeX math string |
| `to_mathematica` | `to_mathematica(grading_var: Symbol \| str \| None = None) -> str` | Formats the series or character decomposition in Wolfram Language syntax |

---

### `PolySeries` {: #mqtools.PolySeries }

```python
class mqtools.PolySeries(
    coeffs: list[dict[tuple[int, ...], float | int]],
    order: int,
    min_free_gb: float = 0.0,
    max_terms: int = 10000000,
    fugacities: Sequence[sp.Symbol] | None = None,
)
```

Sparse multivariate Laurent polynomial Taylor series engine $\sum_{k=0}^{\text{order}} c_k(\mathbf{z})\, t^k$, where each degree-$k$ coefficient $c_k(\mathbf{z})$ is stored as a dictionary mapping integer exponent tuples $(e_1, \dots, e_r) \in \mathbb{Z}^r$ to numerical coefficients. Used internally by the high-speed plethystic and Molien--Weyl integration routines.

- **Classmethods**: `PolySeries.zero(order=10, ...)`, `PolySeries.from_scalar(scalar, num_vars, order=10, ...)`, `PolySeries.from_sympy(expr, fugacities, t_power=1, num_vars=None, order=10, ...)`
- **Plethystic & Integration Methods**: `.pe(order=None)`, `.pl(order=None)`, `.pef(order=None)`, `.plf(order=None)`, `.integrate_vars(var_indices=None)`, `.get_constant_term_series()`, `.prune_tol(tol=1e-12)`, `.check_memory()`
- **Export Methods**: `.to_sympy(fugacities=None, grading_var="t")`, `.to_latex(fugacities=None, grading_var="t")`, `.to_mathematica(fugacities=None, grading_var="t")`

---

### `ResPoly` {: #mqtools.ResPoly }

```python
class mqtools.ResPoly(
    data_dict: dict[tuple[int, ...], Any],
    fugacities: Sequence[sp.Symbol],
)
```

Lightweight sparse Laurent polynomial container mapping exponent tuples $(e_1, \dots, e_r) \in \mathbb{Z}^r$ to coefficients without an auxiliary $t$-grading array. Used for constant-term extraction $\mathrm{CT}_{\mathbf{z}}[\,\cdot\,]$ in pure character integrals.

- **Methods**: `ResPoly.from_sympy(expr, fugacities)`, `.get_constant_term()`, `.to_sympy()`, `.to_latex()`, `.to_mathematica()`

---

## 2. Hilbert Series Evaluators

### `hilbert_series` {: #mqtools.hilbert_series }

```python
mqtools.hilbert_series(
    quiver: Quiver,
    branch: str = "coulomb",
    order: int | float | None = 10,
    refined: bool | Sequence[int] | set[int] = False,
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
    warn: bool = True,
    **kwargs: Any,
) -> list | SeriesResult | tuple | None
```

Unified entry point dispatching to Coulomb or Higgs branch evaluators (both standard and wreathed).

- **Parameters**:
  - `quiver`: Target [`Quiver`](core.md#quiver) instance.
  - `branch`: `"coulomb"` (monopole formula) or `"higgs"` (Molien--Weyl contour integral).
  - `order`: Maximum expansion degree in `grading_var`.
  - `refined`: If `True` (or a sequence of node indices), introduces topological fugacities $z_i$ (Coulomb) or flavor fugacities $x_{f,a}$ (Higgs).
  - `as_list`: If `True`, returns the dense coefficient list `[c_0, c_1, ..., c_order]`.
  - `group`, `subgroup`, `generators`, `wreathed`: Subgroup specification for wreathing (`wreathed=True` or a subgroup key from `quiver.get_subgroups()`, or explicit permutation `generators`).
  - `max_flux`: Optional integer or `{node_id: M_i}` dict bounding magnetic fluxes on the Coulomb branch.
  - `decoupling_node`: Explicit gauge node ID where a $\mathrm{U}(1)$ flux is fixed to zero in unframed unitary quivers (`False` to disable automatic $\mathrm{U}(1)$ decoupling).
  - `double_charge`: If `True`, grades the Coulomb branch by $t^{2\Delta(\mathbf{m})}$.
  - `num_cpus`: Number of in-process Numba worker threads (`numba.prange`) used to parallelize Dynamic Programming (leaf-peeling transfer matrices and active-frontier state transitions) and Depth-First Search (3-level flux decomposition and worker-bucketed reduction) across both full quivers and cut-vertex branches (for both `refined=False` and `refined=True`; see [Guide 18](../guides/18_parallel_hilbert_series.md)). Defaults to `1`.
  - `force_dfs`: If `True`, bypasses Dynamic Programming and forces Depth-First Search on the Coulomb branch.
  - `dp_width_threshold`, `dp_state_threshold`, `max_mem_gb`: Cutwidth, active-frontier state count, and free-memory thresholds controlling automatic DP vs. DFS routing.
  - `unrefine_nodes`: Sequence of node IDs whose fugacities are fixed to $1$.
  - `fugacities`: Optional custom fugacity dictionary or symbol sequence.
  - `ungauge_mode`: `"standard"` or `"fixed-charge"` (see [Guide 16](../guides/16_exotic_gauge_groups.md)).
  - `lattice_constraints`: Optional linear magnetic flux lattice constraints `[{"nodes": [...], "coefficients": [...]}]`.
  - `discrete_gauging`: Optional $\mathbb{Z}_2$ charge-conjugation or magnetic mirror discrete gauging specification.

---

### `hilbert_series_coulomb_branch` {: #mqtools.hilbert_series_coulomb_branch }

```python
mqtools.hilbert_series_coulomb_branch(
    quiver: Quiver,
    order: int | float | None = 10,
    refined: bool | Sequence[int] | set[int] = False,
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

Evaluates the $3\mathrm{d}\ \mathcal{N}=4$ Coulomb branch Hilbert series via the Cremonesi--Hanany--Zaffaroni monopole formula, automatically routing tree/star quivers through cut-vertex branch factorization when advantageous.

---

### `hilbert_series_coulomb_branch_wreathed` {: #mqtools.hilbert_series_coulomb_branch_wreathed }

```python
mqtools.hilbert_series_coulomb_branch_wreathed(
    quiver: Quiver,
    order: int | float | None = 10,
    refined: bool | Sequence[int] | set[int] = False,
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

Evaluates the wreathed Coulomb branch Hilbert series $\mathrm{HS}_{\mathcal{C}}(Q \rtimes \Gamma; t, \mathbf{z})$ by averaging over the $\gamma$-invariant magnetic flux sublattices $(\Lambda_w^\vee)^\gamma / \mathcal{W}^\gamma$ for $\gamma \in \Gamma$.

---

### `hilbert_series_higgs_branch` {: #mqtools.hilbert_series_higgs_branch }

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

Evaluates the $3\mathrm{d}\ \mathcal{N}=4$ Higgs branch Hilbert series via the Molien--Weyl plethystic contour integral over all gauge nodes, including optional discrete $\mathbb{Z}_2$ charge-conjugation or $\mathrm{O}(1)$ parity gauging (`discrete_gauging`).

---

### `hilbert_series_higgs_branch_wreathed` {: #mqtools.hilbert_series_higgs_branch_wreathed }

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

Evaluates the wreathed Higgs branch Hilbert series $\mathrm{HS}_{\mathcal{H}}(Q \rtimes \Gamma; t, \mathbf{x})$ by folding gauge and hypermultiplet cycle orbits for each automorphism $\gamma \in \Gamma$ (and optional `discrete_gauging` $\mathbb{Z}_2$ outer-automorphism sectors) and averaging the twisted Weyl integrals.

---

## 3. Plethystic Calculus & Rational Resummation Functions

### `pe` {: #mqtools.pe }

```python
mqtools.pe(
    expr: Any,
    variables: Any = None,
    order: int = 10,
    as_list: bool = False,
    fugacities: Any = None,
    degree: int | None = None,
) -> Any
```

Computes the bosonic Plethystic Exponential $\mathrm{PE}[f] = \exp\!\left(\sum_{k=1}^\infty \frac{1}{k} f(t^k, \mathbf{z}^k)\right)$ up to $t^{\text{order}}$ (or total Laurent degree `degree` when no grading variable is present).

---

### `pl` {: #mqtools.pl }

```python
mqtools.pl(
    expr: Any,
    variables: Any = None,
    order: int | None = None,
    as_list: bool = False,
    fugacities: Any = None,
    *,
    warn: bool = True,
) -> Any
```

Computes the bosonic Plethystic Logarithm $\mathrm{PL}[g] = \sum_{k=1}^\infty \frac{\mu(k)}{k} \log g(t^k, \mathbf{z}^k)$ from a SymPy expression, [`SeriesResult`](#mqtools.SeriesResult), or coefficient list `[1, c_1, c_2, ...]`.

---

### `pef` {: #mqtools.pef }

```python
mqtools.pef(
    expr: Any,
    variables: Any = None,
    order: int = 10,
    as_list: bool = False,
    fugacities: Any = None,
    degree: int | None = None,
) -> Any
```

Computes the fermionic Plethystic Exponential $\mathrm{PEF}[f] = \exp\!\left(\sum_{k=1}^\infty \frac{(-1)^{k-1}}{k} f(t^k, \mathbf{z}^k)\right)$.

---

### `plf` {: #mqtools.plf }

```python
mqtools.plf(
    expr: Any,
    variables: Any = None,
    order: int | None = None,
    as_list: bool = False,
    fugacities: Any = None,
    *,
    warn: bool = True,
) -> Any
```

Computes the fermionic Plethystic Logarithm $\mathrm{PLF}[g] = \sum_{k=1}^\infty \frac{(-1)^{k-1}\mu(k)}{k} \log g(t^k, \mathbf{z}^k)$ satisfying $\mathrm{PLF}[\mathrm{PEF}[f]] = f$.

---

### `resum_hilbert_series` {: #mqtools.resum_hilbert_series }

```python
mqtools.resum_hilbert_series(
    expr: Any,
    grading_var: str | sp.Symbol | None = None,
    order: int | float | None = None,
    max_denom_power: int = 50,
) -> SeriesResult | None
```

Reconstructs an exact closed-form palindromic rational function $P(t) / \prod_a (1 - t^{d_a})$ from a truncated univariate Hilbert series by reading candidate pole degrees $d_a$ from the positive terms of $\mathrm{PL}[\mathrm{HS}(t)]$ and enforcing palindromic symmetry on $P(t)$.

---

## 4. Monopole Building Blocks & Cut-Vertex Factorization

### `generate_fluxes` {: #mqtools.generate_fluxes }

```python
mqtools.generate_fluxes(
    rank: int,
    max_flux: int,
) -> itertools.combinations_with_replacement[tuple[int, ...]]
```

Generates all dominant Weyl-chamber unitary GNO magnetic flux tuples $\mathbf{m} = (m_1 \le m_2 \le \dots \le m_{\text{rank}})$ bounded by $|m_a| \le \text{max\_flux}$ for a rank-`rank` unitary gauge node.

---

### `local_monopole_dim_2x` {: #mqtools.local_monopole_dim_2x }

```python
mqtools.local_monopole_dim_2x(
    quiver: Quiver,
    node_idx: int,
    m_vec: Sequence[int],
    flavor_map: dict[int, int] | None = None,
) -> int
```

Computes the exact integer doubled local conformal dimension $2\Delta_{\text{local}}(u; \mathbf{m}_u)$ at gauge node `node_idx` of `quiver`, combining the vector multiplet root sum, self-loop matter, and adjacent flavor hypermultiplets.

---

### `mixing_dim_2x` {: #mqtools.mixing_dim_2x }

```python
mqtools.mixing_dim_2x(
    m_u: Sequence[int],
    m_v: Sequence[int],
    edge_weight: Any = 1,
) -> int
```

Computes the exact integer doubled bifundamental hypermultiplet conformal dimension $2\Delta_{\text{mix}}(u, v; \mathbf{m}_u, \mathbf{m}_v)$ across an edge of weight `edge_weight`.

---

### `delta_contribution` {: #mqtools.delta_contribution }

```python
mqtools.delta_contribution(
    quiver: Quiver,
    m_map: dict[int, Sequence[int]],
    grading_var: str | sp.Symbol | None = None,
    as_exponent: bool = False,
) -> Any
```

Computes the total monopole conformal dimension $\Delta(\mathbf{m})$ (when `as_exponent=True`) or symbolic monomial $t^{\Delta(\mathbf{m})}$ across the entire `quiver` for a dictionary `m_map = {node_id: flux_tuple}` mapping gauge node IDs to magnetic flux tuples.

---

### `prefactor` {: #mqtools.prefactor }

```python
mqtools.prefactor(
    m_vec: Sequence[int] | int,
    grading_var: str | sp.Symbol | None = None,
    algebra: str = "U",
    N: int | None = None,
    global_form: str | None = None,
    parity_eta: int = 0,
) -> sp.Expr
```

Computes the classical residual gauge dressing rational function $P_G(\mathbf{m}; t) = \prod_k (1 - t^{d_k})^{-1}$ for the stabilizer subgroup $H(\mathbf{m}) \subseteq G$.

---

### `prefactor_series_2x` {: #mqtools.prefactor_series_2x }

```python
mqtools.prefactor_series_2x(
    m_vec: Sequence[int],
    order_2x: int,
    algebra: str = "U",
    N: int | None = None,
    global_form: str | None = None,
    parity_eta: int = 0,
) -> numpy.ndarray
```

Computes the 1D `numpy.int64` Taylor coefficient array of length `order_2x + 1` for the classical dressing factor $P_G(\mathbf{m}; t)$ in doubled-charge grading $t^{2\Delta}$.

---

### `estimate_hs_complexity` {: #mqtools.estimate_hs_complexity }

```python
mqtools.estimate_hs_complexity(
    quiver: Quiver,
    max_flux: int | dict[int, int] | None = 10,
    force_dfs: bool = False,
    decoupling_node: int | bool | None = None,
    dp_width_threshold: int = 5,
    dp_state_threshold: int = 1000000,
) -> bool
```

Evaluates the active-frontier cutwidth, unpruned Weyl-chamber state count, and 64-bit packed key width after bottom-up degree-1 leaf peeling, returning `True` when the solver routes to Depth-First Search (DFS) and `False` when it routes to Dynamic Programming (DP). Both the DP and DFS Numba kernels support multi-threaded execution via `num_cpus > 1`.

---

### `find_cut_vertices` {: #mqtools.find_cut_vertices }

```python
mqtools.find_cut_vertices(quiver: Quiver) -> set[int]
```

Returns the set of gauge node IDs that are articulation points (cut-vertices) of the gauge subgraph of `quiver`.

---

### `get_best_cut_vertex` {: #mqtools.get_best_cut_vertex }

```python
mqtools.get_best_cut_vertex(quiver: Quiver) -> int | None
```

Selects the optimal gauge cut-vertex minimizing the maximum branch complexity, or returns `None` if the gauge subgraph is biconnected.

---

### `decompose_branches` {: #mqtools.decompose_branches }

```python
mqtools.decompose_branches(
    quiver: Quiver,
    cut_vertex: int,
) -> list[set[int]]
```

Partitions the connected components of $Q_{\text{gauge}} \setminus \{v_c\}$ into a list of gauge node-ID sets representing the independent branches attached to `cut_vertex`.

---

### `group_isomorphic_branches` {: #mqtools.group_isomorphic_branches }

```python
mqtools.group_isomorphic_branches(
    quiver: Quiver,
    branches: list[set[int]],
) -> list[tuple[set[int], list[dict[int, int]]]]
```

Groups branches in `branches` that are graph-isomorphic (preserving node labels and edge weights), returning `(representative_branch_set, list_of_node_isomorphisms)` pairs.

---

## 5. Gauging, Haar Measures & Bifundamental Helpers

### `integrate_series` {: #mqtools.integrate_series }

```python
mqtools.integrate_series(
    series: Any,
    group: str,
    fugacities: Sequence[Symbol | str] | Symbol | str | None = None,
    *,
    vector_factor: bool = False,
    vector_power: int | None = None,
    representation: str = "fundamental",
    conjugacy_classes: Sequence[tuple[int, Sequence[Any]]] | None = None,
    irrep_chi: Sequence[Any] | None = None,
    grading_var: Symbol | str = "t",
    slansky: bool = False,
) -> Expr | SeriesResult
```

Integrates or averages a formal power series or Laurent polynomial over a continuous compact Lie group (`"U(N)"`, `"SU(N)"`, `"SO(N)"`, `"USp(2N)"`, or Cartan--Killing `"A_r"`..`"G_2"`) via constant-term extraction with the reduced Weyl Haar measure, or over a finite discrete group (`"Zn"`, `"BDn"`, `"BT"`, `"BO"`, `"BI"`, `"Sn"`, `"Altn"`, or custom `conjugacy_classes`) via Molien's formula.

---

### `haar_measure` {: #mqtools.haar_measure }

```python
mqtools.haar_measure(
    algebra: str,
    rank: int | None = None,
    epsilon: int = 0,
    fugacity_prefix: str = "z",
    slansky: bool = False,
) -> tuple[sp.Expr, list[sp.Symbol]]
```

Returns `(measure_expr, fugacity_symbols)` for the reduced positive-root Weyl Haar measure $\Delta_+(\mathbf{z}) = \prod_{\alpha \in \Delta_+(G)}(1 - \mathbf{z}^\alpha)$ of `(algebra, rank, epsilon)`.

---

### `get_dynkin` {: #mqtools.get_dynkin }

```python
mqtools.get_dynkin(
    algebra: str,
    rank: int | str | None = None,
    irrep: str = "fundamental",
    slansky: bool = False,
) -> list[int]
```

Returns the highest-weight Dynkin label list `[a_1, ..., a_r]` for standard named representation `irrep` (`"fundamental"`, `"antifundamental"`, `"adjoint"`, `"symmetric"`, `"antisymmetric"`, `"spinor"`, `"cospinor"`) of `(algebra, rank)`.

---

### `higgs_bifundamental_character` {: #mqtools.higgs_bifundamental_character }

```python
mqtools.higgs_bifundamental_character(
    u_algebra: str,
    u_highest_weight: Sequence[int] | str = "fundamental",
    v_algebra: str | Any = None,
    v_highest_weight: Sequence[int] | str | Any = None,
    u_fugacities: Sequence[Any] | str | Any = None,
    v_fugacities: Sequence[Any] | str | Any = None,
    slansky: bool = False,
) -> Any
```

Constructs the bilinear hypermultiplet character $\chi^{\mathfrak{g}_u}_{R_u}(\mathbf{z}_u) \chi^{\mathfrak{g}_v}_{R_v}(\mathbf{z}_v)$ coupling representations `u_highest_weight` of `u_algebra` and `v_highest_weight` of `v_algebra`.

---

## 6. Series Manipulation, Character & Export Utilities

### `unrefine` {: #mqtools.unrefine }

```python
mqtools.unrefine(
    hs: SeriesResult | sp.Expr,
    *nodes_or_fugacities: Any,
    **subs: Any,
) -> SeriesResult
```

Sets all (or specified) fugacity symbols or node IDs in `hs` to $1$ while preserving the grading variable.

---

### `collect_expansion` {: #mqtools.collect_expansion }

```python
mqtools.collect_expansion(
    expr: Any,
    grading_var: Symbol | str = "t",
) -> Expr
```

Collects a multi-variable polynomial or Laurent series by powers of `grading_var`.

---

### `omega_z2_replace` {: #mqtools.omega_z2_replace }

```python
mqtools.omega_z2_replace(
    expr: Any,
    omega_var: str | sp.Symbol = "w",
) -> SeriesResult
```

Applies the $\mathbb{Z}_2$ parity replacement $\omega^{2k} \mapsto 1$, $\omega^{2k+1} \mapsto \omega$ modulo $1 - \omega^2 = 0$ on powers of `omega_var`.

---

### `rewrite_in_fugacities` {: #mqtools.rewrite_in_fugacities }

```python
mqtools.rewrite_in_fugacities(
    series: Any,
    fugacity_map: Any,
    fugacities: Any = None,
    target_fugacities: Any = None,
) -> Any
```

Substitutes a monomial fugacity mapping (such as the `fugacity_map` returned by [`SeriesResult.identify_algebra`](#mqtools.SeriesResult)) into a refined Hilbert series.

---

### `decompose_series_characters` {: #mqtools.decompose_series_characters }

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

Decomposes each $t^k$ coefficient of a refined Hilbert series into a direct sum of irreducible representations ([`RepSum`](lie_algebras.md#mqtools.RepSum)) of the simple or semisimple Lie algebra `algebra` (see [Guide 10](../guides/10_global_symmetries_and_hwg.md)).

---

### `highest_weight_generating_function` {: #mqtools.highest_weight_generating_function }

```python
mqtools.highest_weight_generating_function(
    series: Any,
    hw_fugacities: Any = "m",
    grading_var: str | sp.Symbol | None = None,
    algebra: Any = None,
    fugacities: Any = None,
    slansky: bool = False,
    order: int | float | None = None,
    max_t: int | float | None = None,
    max_order: int | float | None = None,
) -> SeriesResult
```

Transforms a refined Hilbert series into its Highest Weight Generating Function $\mathrm{HWG}(t, m_1, \dots, m_r)$ by replacing each irreducible character $\chi_{[\lambda_1, \dots, \lambda_r]}(\mathbf{z})$ with the highest-weight monomial $\prod_{i=1}^r m_i^{\lambda_i}$ (see [Guide 10](../guides/10_global_symmetries_and_hwg.md)).

---

### `hwg_to_hs` {: #mqtools.hwg_to_hs }

```python
mqtools.hwg_to_hs(
    expr: Any,
    algebra: Any = None,
    hw_fugacities: Any = "m",
    fugacities: Any = None,
    grading_var: str | sp.Symbol | None = None,
    order: int | None = None,
    as_list: bool = False,
    max_t: int | None = None,
    max_order: int | None = None,
) -> SeriesResult | list
```

Expands a Highest Weight Generating Function (given in polynomial, rational, or `"PE[...]"` string form) back into a refined or unrefined Hilbert series up to $t^{\text{order}}$ by replacing each highest-weight monomial $\prod_i m_i^{\lambda_i}$ with its Weyl character $\chi_{[\lambda_1, \dots, \lambda_r]}(\mathbf{z})$.

---

### `to_latex` {: #mqtools.to_latex }

```python
mqtools.to_latex(
    expr: Any,
    grading_var: str | sp.Symbol | None = None,
) -> str
```

Converts a [`SeriesResult`](#mqtools.SeriesResult), SymPy expression, or character decomposition dictionary `{deg: RepSum}` into a clean LaTeX mathematical string ordered by powers of `grading_var`.

---

### `to_mathematica` {: #mqtools.to_mathematica }

```python
mqtools.to_mathematica(
    expr: Any,
    grading_var: str | sp.Symbol | None = None,
) -> str
```

Converts a [`SeriesResult`](#mqtools.SeriesResult), SymPy expression, or character decomposition dictionary into Wolfram Mathematica input syntax.
