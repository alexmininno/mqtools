# API Reference: Catalogs, Star Mergers & Parallel Pipelines

This reference documents finite, affine, and hyperkähler quotient quiver template catalogs, star-shaped $T_\rho[G]$ quiver mergers, non-isomorphic connected multigraph and Class $\mathcal{S}$ databases, out-of-core two-layer BFS disk queues, and parallel quiver deformation pipelines. For end-to-end workflows, see [17. Catalogs, Star Mergers & Parallel Pipelines](../guides/17_catalogs_and_star_mergers.md), [Quiver Facade](quiver.md#mqtools.Quiver), and [Quiver Subtractions, Deformations & Quotients](deformations.md).

---

## 1. Finite, Affine & Quotient Template Catalogs

<a id="mqtools.DynkinDiagram"></a>
### `DynkinDiagram`

```python
class mqtools.DynkinDiagram(
    rank_limit: int | None = None,
    min_hb: int | str | list[str] | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    algebra: str | list[str] | None = None,
    unique: bool = True,
    *,
    rank_algebra: int | None = None,
    unit_ranks: bool = False,
    k: int = 1,
)
```

Filterable, sliceable catalog and factory of finite Dynkin quivers $\mathsf{Q}_{\mathfrak{g}}$ for $A_n, B_n, C_n, D_n, E_6, E_7, E_8, F_4, G_2$, where node ranks default to dual Kac comarks $a_i^\vee$ (or all-unit $\mathrm{U}(1)$ ranks when `unit_ranks=True`), optionally scaled by `k`.

Key methods and properties include `.get(algebra, n=None, k=1, unit_ranks=False)`, `.get_an`..`.get_g2`, `.get_templates(rank_limit=8, algebra=None, unit_ranks=False, k=1)`, `.names`, `.items()`, `.to_list()`, `.count()`, `.summary(max_rows=None)`, `.save(path, format=None)`, and string/integer lookup `cat["E6"]` or `cat[0]`.

#### Parameters

- **`rank_limit`** (`int | None`, default `None`): Maximum Cartan rank $r$ included in catalog iteration (`8` when `None`).
- **`min_hb`**, **`max_hb`**, **`min_cb`**, **`max_cb`** (`int | None`, default `None`): Optional Higgs or Coulomb branch quaternionic dimension bounds (`min_hb` also accepts an algebra filter string/list for positional shorthand).
- **`algebra`** (`str | list[str] | None`, default `None`): Cartan series or ranked label filter (such as `"A"` or `["D", "E"]`).
- **`unique`** (`bool`, default `True`): Deduplicate low-rank Cartan isomorphisms (such as $B_1 \cong C_1 \cong A_1$, $D_3 \cong A_3$).
- **`rank_algebra`** (`int | None`, default `None`): Legacy alias for `rank_limit`.
- **`unit_ranks`** (`bool`, default `False`): If `True`, assign rank $1$ (scaled by `k`) to all gauge nodes on non-$A$ templates.
- **`k`** (`int`, default `1`): Positive integer rank multiplier applied to all template node ranks.

```python
import mqtools as mq

cat = mq.DynkinDiagram(rank_limit=3, algebra=["A", "G"])
q_g2 = mq.DynkinDiagram.get("G2")
print(cat.names, "G2 nodes:", [str(n) for n in q_g2.nodes])
```

```text
['A1', 'A2', 'A3', 'G2'] G2 nodes: ['U(2)', 'U(1)']
```

---

<a id="mqtools.dynkin_quivers"></a>
### `dynkin_quivers`

```python
mqtools.dynkin_quivers(
    rank_limit: int | None = None,
    min_hb: int | str | list[str] | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    algebra: str | list[str] | None = None,
    unique: bool = True,
    *,
    rank_algebra: int | None = None,
    unit_ranks: bool = False,
    k: int = 1,
) -> DynkinDiagram
```

Construct a filterable [`DynkinDiagram`](#mqtools.DynkinDiagram) catalog of finite Dynkin quivers.

#### Parameters

- **`rank_limit`**, **`min_hb`**, **`max_hb`**, **`min_cb`**, **`max_cb`**, **`algebra`**, **`unique`**, **`rank_algebra`**, **`unit_ranks`**, **`k`**: Forwarded to [`DynkinDiagram`](#mqtools.DynkinDiagram).

#### Returns

- **[`DynkinDiagram`](#mqtools.DynkinDiagram)**: Configured finite Dynkin quiver catalog.

```python
import mqtools as mq

cat = mq.dynkin_quivers(rank_limit=4, algebra="D")
print(cat.names, "D4 ranks:", [n.rank for n in cat["D4"].nodes])
```

```text
['D4'] D4 ranks: [1, 2, 1, 1]
```

---

<a id="mqtools.AffineDynkinQuivers"></a>
### `AffineDynkinQuivers`

```python
class mqtools.AffineDynkinQuivers(
    rank_limit: int | None = None,
    min_hb: int | str | list[str] | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    algebra: str | list[str] | None = None,
    unique: bool = True,
    *,
    rank_algebra: int | None = None,
    k: int = 1,
)
```

Catalog and factory of untwisted affine Dynkin quivers $\mathsf{Q}_{\mathfrak{g}^{(1)}}$ whose gauge node ranks match the dual Kac comarks $(a_0^\vee, a_1^\vee, \dots, a_r^\vee)$ (scaled by `k`) and whose unframed $k = 1$ Coulomb branch realizes the minimal nilpotent orbit closure $\overline{\mathcal{O}}_{\min}(\mathfrak{g})$ of quaternionic dimension $h^\vee(\mathfrak{g}) - 1$.

Exposes `.get(algebra, n=None, k=1)`, `.get_an`..`.get_g2`, `.get_templates(rank_limit=8, algebra=None, k=1)`, `.names`, `.items()`, `.to_list()`, `.count()`, `.summary(max_rows=None)`, and `.save(path, format=None)`.

#### Parameters

- **`rank_limit`** (`int | None`, default `None`): Maximum Cartan rank $r$ (`8` when `None`).
- **`min_hb`**, **`max_hb`**, **`min_cb`**, **`max_cb`** (`int | None`, default `None`): Optional branch dimension filters (`min_hb` also accepts an algebra filter string/list for positional shorthand).
- **`algebra`** (`str | list[str] | None`, default `None`): Optional Cartan series or ranked algebra filter.
- **`unique`** (`bool`, default `True`): Deduplicate low-rank Cartan coincidences.
- **`rank_algebra`** (`int | None`, default `None`): Legacy alias for `rank_limit`.
- **`k`** (`int`, default `1`): Positive integer rank multiplier applied to all dual Kac comarks.

```python
import mqtools as mq

aff = mq.AffineDynkinQuivers(rank_limit=6, algebra="E")
q_e6 = aff["E6^(1)"]
print(aff.names, "E6^(1) unframed dim_CB:", q_e6.dim_cb)
```

```text
['E6^(1)'] E6^(1) unframed dim_CB: 11
```

---

<a id="mqtools.affine_dynkin_quivers"></a>
### `affine_dynkin_quivers`

```python
mqtools.affine_dynkin_quivers(
    rank_limit: int | None = None,
    min_hb: int | str | list[str] | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    algebra: str | list[str] | None = None,
    unique: bool = True,
    *,
    rank_algebra: int | None = None,
    k: int = 1,
) -> AffineDynkinQuivers
```

Construct a filterable [`AffineDynkinQuivers`](#mqtools.AffineDynkinQuivers) catalog of untwisted affine Dynkin quivers $\mathfrak{g}^{(1)}$.

#### Parameters

- **`rank_limit`**, **`min_hb`**, **`max_hb`**, **`min_cb`**, **`max_cb`**, **`algebra`**, **`unique`**, **`rank_algebra`**, **`k`**: Forwarded to [`AffineDynkinQuivers`](#mqtools.AffineDynkinQuivers).

#### Returns

- **[`AffineDynkinQuivers`](#mqtools.AffineDynkinQuivers)**: Configured affine Dynkin quiver catalog.

```python
import mqtools as mq

cat = mq.affine_dynkin_quivers(rank_limit=4, min_cb=5, algebra=["D", "F"])
print(cat.names)
```

```text
['D4^(1)', 'F4^(1)']
```

---

<a id="mqtools.QuotientQuivers"></a>
### `QuotientQuivers`

```python
class mqtools.QuotientQuivers(
    rank_limit: int | None = None,
    min_hb: int | str | list[str] | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    algebra: str | list[str] | None = None,
    orthosymplectic: bool = False,
    unique: bool = True,
    *,
    rank_algebra: int | None = None,
    k: int = 1,
)
```

Catalog and factory of unframed linear quotient quiver templates used in unitary, classical, and orthosymplectic hyperkähler quotient subtractions ($\mathrm{SU}(n)$, $\mathrm{SO}(2n)$, $\mathrm{SO}(2n+1)$, $\mathrm{USp}(2n)$, and orthosymplectic $\mathrm{SU}(2)$, $\mathrm{SU}(3)$, $G_2$, $\mathrm{SO}(7)$).

Exposes `.get(algebra, n=None, orthosymplectic=False, k=1)`, `.get_su_n(n)`, `.get_so_2n(n)`, `.get_so_2n_plus_1(n)`, `.get_usp_2n(n)`, `.get_orthosymplectic(group)`, `.get_templates(..., k=1)`, `.names`, `.items()`, `.to_list()`, `.count()`, `.summary(max_rows=None)`, and `.save(path, format=None)`.

#### Parameters

- **`rank_limit`** (`int | None`, default `None`): Maximum template Cartan rank (`10` when `None`).
- **`min_hb`**, **`max_hb`**, **`min_cb`**, **`max_cb`** (`int | None`, default `None`): Optional branch dimension bounds (`min_hb` also accepts an algebra filter string/list for positional shorthand).
- **`algebra`** (`str | list[str] | None`, default `None`): Quotient family filter (`"SU"`, `"SO"`, `"USp"`, etc.).
- **`orthosymplectic`** (`bool`, default `False`): If `True`, catalog alternating $\mathrm{SO}/\mathrm{USp}$ quotient templates.
- **`unique`** (`bool`, default `True`): Deduplicate isomorphic templates within each quotient engine family (`(family, wl_hash)`), keeping `USp(2n)` and `SO(2n+1)` templates distinct even though both share the linear chain `U(1)-...-U(2n)`.
- **`rank_algebra`** (`int | None`, default `None`): Legacy alias for `rank_limit`.
- **`k`** (`int`, default `1`): Positive integer rank multiplier applied to all template nodes.

```python
import mqtools as mq

qcat = mq.QuotientQuivers(rank_limit=3, algebra="SU")
os_cat = mq.QuotientQuivers(orthosymplectic=True)
print("Unitary:", qcat.names, "OS:", os_cat.names)
```

```text
Unitary: ['SU(2)', 'SU(3)', 'SU(4)'] OS: ['SU(2)', 'SU(3)', 'G2', 'SO(7)']
```

---

<a id="mqtools.quotient_quivers"></a>
### `quotient_quivers`

```python
mqtools.quotient_quivers(
    rank_limit: int | None = None,
    min_hb: int | str | list[str] | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    algebra: str | list[str] | None = None,
    orthosymplectic: bool = False,
    unique: bool = True,
    *,
    rank_algebra: int | None = None,
    k: int = 1,
) -> QuotientQuivers
```

Construct a filterable [`QuotientQuivers`](#mqtools.QuotientQuivers) catalog of hyperkähler quotient quiver templates.

#### Parameters

- **`rank_limit`**, **`min_hb`**, **`max_hb`**, **`min_cb`**, **`max_cb`**, **`algebra`**, **`orthosymplectic`**, **`unique`**, **`rank_algebra`**, **`k`**: Forwarded to [`QuotientQuivers`](#mqtools.QuotientQuivers).

#### Returns

- **[`QuotientQuivers`](#mqtools.QuotientQuivers)**: Configured quotient template catalog.

```python
import mqtools as mq

cat = mq.quotient_quivers(rank_limit=2, algebra=["SU", "USp"])
print(cat.names)
```

```text
['SU(2)', 'SU(3)', 'USp(2)', 'USp(4)']
```

---

<a id="mqtools.quotient_quiver"></a>
### `quotient_quiver`

```python
mqtools.quotient_quiver(
    algebra: str | tuple[str, int],
    n: int | None = None,
    *,
    orthosymplectic: bool = False,
    k: int = 1,
) -> Quiver
```

Construct a single unframed quotient template [`Quiver`](quiver.md#mqtools.Quiver) by Lie group or Cartan name, with optional uniform rank multiplier `k`.

#### Parameters

- **`algebra`** (`str | tuple[str, int]`): Group or Cartan identifier (`"SU(3)"`, `"A2"`, `"SO(4)"`, `"USp(4)"`, `"G2"`, or `("SU", 3)`).
- **`n`** (`int | None`, default `None`): Optional group parameter when `algebra` is a bare family name (`"SU"`, `"SO"`, `"USp"`).
- **`orthosymplectic`** (`bool`, default `False`): If `True`, build the alternating $\mathrm{SO}/\mathrm{USp}$ quotient template.
- **`k`** (`int`, default `1`): Positive integer rank multiplier applied to all template nodes.

#### Returns

- **[`Quiver`](quiver.md#mqtools.Quiver)**: Unframed quotient template quiver.

```python
import mqtools as mq

q_su3 = mq.quotient_quiver("SU(3)")
q_g2_os = mq.quotient_quiver("G2", orthosymplectic=True)
print(
    "SU(3):",
    [str(n) for n in q_su3.nodes],
    "G2_OS:",
    [str(n) for n in q_g2_os.nodes],
)
```

```text
SU(3): ['U(1)', 'U(2)', 'U(3)', 'U(2)', 'U(1)'] G2_OS: ['SO(2)', 'USp(2)', 'SO(4)', 'USp(4)', 'SO(6)', 'USp(6)', 'SO(4)', 'USp(2)']
```

---

<a id="mqtools.sort_algebra_labels"></a>
### `sort_algebra_labels`

```python
mqtools.sort_algebra_labels(
    labels: list[str],
) -> list[str]
```

Sort Lie algebra, affine Dynkin, or Kraft--Procesi slice labels in canonical Cartan--Killing series order ($A, B, C, D, E, F, G$) and ascending integer rank rather than lexicographic string order (placing `"A2"` before `"A10"`).

#### Parameters

- **`labels`** (`list[str]`): Sequence of algebra or slice strings.

#### Returns

- **`list[str]`**: Canonically ordered copy of `labels`.

```python
import mqtools as mq

print(mq.sort_algebra_labels(["E6^(1)", "A10", "A2", "G2", "D4"]))
```

```text
['A2', 'A10', 'D4', 'E6^(1)', 'G2']
```

---

## 2. Star-Shaped Quiver Mergers, Connected Multigraphs & Class $\mathcal{S}$ Databases

<a id="mqtools.TRhoSigmaMerger"></a>
### `TRhoSigmaMerger`

```python
class mqtools.TRhoSigmaMerger()
```

Stateless merger utility gluing multiple $T_\rho[G]$ boundary tails (or arbitrary framed [`Quiver`](quiver.md#mqtools.Quiver) legs sharing a common flavor group) into a single 3d $\mathcal{N}=4$ star-shaped magnetic quiver by gauging the diagonal flavor symmetry at a central node (`index 0`); also exposed via [`mqtools.star_quiver`](core.md#mqtools.star_quiver) and `Quiver.star_quiver`.

```python
import mqtools as mq

q_e6 = mq.TRhoSigmaMerger().merge([[1, 1, 1], [1, 1, 1], [1, 1, 1]])
print(
    [str(n) for n in q_e6.nodes], "dim_CB:", q_e6.dim_cb, "dim_HB:", q_e6.dim_hb
)
```

```text
['U(3)', 'U(1)', 'U(2)', 'U(1)', 'U(2)', 'U(1)', 'U(2)'] dim_CB: 11 dim_HB: 1
```

#### Star Gauging via `TRhoSigmaMerger.merge`

```python
TRhoSigmaMerger.merge(
    partitions: Sequence[Sequence[int] | Quiver] | Quiver,
    central_node_type: str = "U",
    *,
    algebra: str | None = None,
    ortho_global_form: OrthoGlobalFormSpec = None,
    flavor_global_form: OrthoGlobalFormSpec = None,
    central_global_form: str | None = None,
    central_discrete_theta: str | int | bool | None = None,
) -> Quiver
```

Gauge the common flavor node over a sequence of partitions $\rho^{(1)}, \dots, \rho^{(k)}$ or pre-built tail [`Quiver`](quiver.md#mqtools.Quiver) instances for unitary (`"U"`) and orthosymplectic (`"SO_even"`, `"SO_odd"`, `"USp"`, `"USp_prime"`, or explicit global-form tokens such as `"Spin(8)"` / `"O+(6)"`, whose defining dimension is validated against the partition flavor dimension) central nodes, preserving [`QuiverNode`](core.md#mqtools.QuiverNode) global forms, discrete theta angles, self-loops, `hyperedges`, `free_hypers`, and compatible `hs_kwargs` dictionaries on pre-built `Quiver` legs (trivial $[N]$ punctures with $0$ gauge tail nodes contribute zero hypermultiplets and are skipped). Legacy low-level tuple helpers `mqtools.generation.t_*_ranks` are deprecated (`DeprecationWarning`) in favor of `t_su`, `t_so_even`, `t_so_odd`, `t_usp`, `t_usp_prime`, and `t_rho_sigma`.

```python
import mqtools as mq

q_os = mq.TRhoSigmaMerger.merge(
    [[1, 1, 1, 1, 1], [1, 1, 1, 1, 1], [3, 1, 1]],
    central_node_type="USp",
    ortho_global_form="O+",
)
print(
    [str(n) for n in q_os.nodes],
    "status:",
    q_os.status,
    "dim_CB:",
    q_os.dim_cb,
)
```

```text
['USp(4)', 'O+(2)', 'USp(2)', 'O+(4)', 'O+(2)', 'USp(2)', 'O+(4)', 'O+(2)'] status: Good dim_CB: 11
```

---

<a id="mqtools.generate_connected_multigraphs"></a>
### `generate_connected_multigraphs`

```python
mqtools.generate_connected_multigraphs(
    n_nodes: int,
    max_edges: int = 1,
    *,
    max_loops: int | None = None,
    max_total_edges: int | None = None,
    as_networkx: bool = False,
) -> list[np.ndarray] | list[nx.Graph]
```

Enumerate all non-isomorphic connected loop-free undirected multigraphs on `n_nodes` unlabeled vertices with pair edge multiplicity bounded by `max_edges`, optional cycle-rank bound `max_loops`, and optional total edge-multiplicity budget `max_total_edges`.

#### Parameters

- **`n_nodes`** (`int`): Number of vertices ($n \ge 1$).
- **`max_edges`** (`int`, default `1`): Maximum edge multiplicity between any distinct vertex pair $(u, v)$.
- **`max_loops`** (`int | None`, default `None`): Maximum cycle rank (first Betti number) $b_1 = |E_{\text{simple}}| - \texttt{n\_nodes} + 1$ on loop-free multigraphs (`0` restricts to trees; `None` allows unbounded cycle rank).
- **`max_total_edges`** (`int | None`, default `None`): Optional upper bound on total edge multiplicity $\sum_{u < v} A_{uv}$.
- **`as_networkx`** (`bool`, default `False`): If `True`, return `networkx.Graph` objects; if `False`, return symmetric `int32` adjacency matrices (`np.ndarray`).

#### Returns

- **`list[np.ndarray] | list[nx.Graph]`**: Complete deduplicated list of non-isomorphic connected multigraphs.

```python
import mqtools as mq

graphs = mq.generate_connected_multigraphs(3, max_edges=2)
print("Non-isomorphic 3-node multigraphs (max_edges=2):", len(graphs))
```

```text
Non-isomorphic 3-node multigraphs (max_edges=2): 7
```

---

<a id="mqtools.ConnectedQuiverDatabase"></a>
### `ConnectedQuiverDatabase`

```python
class mqtools.ConnectedQuiverDatabase(
    n_nodes: int,
    max_rank: int,
    max_edges: int = 1,
    *,
    with_flavors: bool = False,
    canonical_flavors: bool = True,
    include_ugly: bool = False,
    exclude_scaled_affine: bool = True,
    max_loops: int | None = None,
    max_total_edges: int | None = None,
    min_hb: int | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    as_quivers: bool = True,
) -> None
```

Search database enumerating non-isomorphic connected loop-free 3d $\mathcal{N}=4$ unitary magnetic quivers on `n_nodes` total vertices (gauge nodes only when `with_flavors=False`, or gauge plus flavor vertices when `with_flavors=True`) with node ranks $1 \le N_i \le \text{max\_rank}$, filtered by balance status (`"Good"` by default, plus `"Ugly"` when `include_ugly=True`), optional flavor framing, cycle-rank bounds, and Coulomb/Higgs dimension windows.

Exposes `.count()`, `.iter_quivers()`, `.iter_specs()`, `.to_quivers()`, `.to_specs()`, `.to_list()`, `.generate(as_quivers=None)`, `.summary(max_rows=25)`, and `.save(path, format=None)`.

#### Parameters

- **`n_nodes`** (`int`): Total number of vertices in each connected quiver (all gauge vertices when `with_flavors=False`, or gauge plus flavor vertices when `with_flavors=True`).
- **`max_rank`** (`int`): Maximum rank $\max_i N_i$ assigned to any gauge or flavor vertex.
- **`max_edges`** (`int`, default `1`): Maximum bifundamental edge multiplicity between distinct vertices.
- **`with_flavors`** (`bool`, default `False`): Enumerate mixed gauge and flavor node assignments with no adjacent flavor nodes and connected gauge subgraphs.
- **`canonical_flavors`** (`bool`, default `True`): When `with_flavors=True`, restrict every flavor vertex to a degree-$1$, unit-weight leaf of rank $\le \text{max\_rank}$ with at most one $\mathrm{U}(F_i)$ flavor leaf attached to each gauge node (`False` also admits bridging flavor vertices of degree $\ge 2$ while unifying degree-$1$ flavor leaves and twin flavor vertices).
- **`include_ugly`** (`bool`, default `False`): Retain `"Ugly"` quivers together with `"Good"` quivers.
- **`exclude_scaled_affine`** (`bool`, default `True`): Exclude rank-scaled affine Dynkin quivers ($k \ge 2$).
- **`max_loops`** (`int | None`, default `None`): Maximum cycle rank (first Betti number) $b_1 = |E_{\text{simple}}| - \texttt{n\_nodes} + 1$ on the loop-free multigraph (`0` for trees; `None` for unbounded cycle rank).
- **`max_total_edges`** (`int | None`, default `None`): Optional upper bound on total edge multiplicity $\sum_{u < v} A_{uv}$.
- **`min_hb`**, **`max_hb`**, **`min_cb`**, **`max_cb`** (`int | None`, default `None`): Branch dimension filters.
- **`as_quivers`** (`bool`, default `True`): Default output mode for iteration and `.to_list()`.

```python
import mqtools as mq

db = mq.ConnectedQuiverDatabase(3, max_rank=2, max_edges=2)
qs = db.to_quivers()
print("Count:", len(qs), "CB dims:", sorted(q.dim_cb for q in qs))
```

```text
Count: 17 CB dims: [2, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 4, 4, 5, 5, 5, 5]
```

---

<a id="mqtools.connected_quiver_database"></a>
### `connected_quiver_database`

```python
mqtools.connected_quiver_database(
    n_nodes: int,
    max_rank: int,
    max_edges: int = 1,
    *,
    with_flavors: bool = False,
    canonical_flavors: bool = True,
    include_ugly: bool = False,
    exclude_scaled_affine: bool = True,
    max_loops: int | None = None,
    max_total_edges: int | None = None,
    min_hb: int | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    as_quivers: bool = True,
) -> ConnectedQuiverDatabase
```

Functional constructor returning a [`ConnectedQuiverDatabase`](#mqtools.ConnectedQuiverDatabase) over connected `n_nodes` unitary magnetic quivers.

#### Parameters

- **`n_nodes`**, **`max_rank`**, **`max_edges`**, **`with_flavors`**, **`canonical_flavors`**, **`include_ugly`**, **`exclude_scaled_affine`**, **`max_loops`**, **`max_total_edges`**, **`min_hb`**, **`max_hb`**, **`min_cb`**, **`max_cb`**, **`as_quivers`**: Forwarded to [`ConnectedQuiverDatabase`](#mqtools.ConnectedQuiverDatabase).

#### Returns

- **[`ConnectedQuiverDatabase`](#mqtools.ConnectedQuiverDatabase)**: Configured connected quiver generator.

```python
import mqtools as mq

db = mq.connected_quiver_database(
    2, max_rank=2, max_edges=2, with_flavors=True, canonical_flavors=True
)
print("2-node framed Good quivers:", db.count())
```

```text
2-node framed Good quivers: 2
```

---

<a id="mqtools.StarQuiverDatabase"></a>
### `StarQuiverDatabase`

```python
class mqtools.StarQuiverDatabase(
    N: int,
    k: int,
    min_hb: int | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    central_node_type: str = "U",
    as_quivers: bool = True,
    *,
    good_only: bool = True,
    unique: bool = True,
    ortho_global_form: OrthoGlobalFormSpec = None,
    central_global_form: str | None = None,
    central_discrete_theta: str | int | bool | None = None,
)
```

Generator enumerating 3d $\mathcal{N}=4$ Class $\mathcal{S}$ genus-$0$, $k$-punctured star-shaped magnetic quivers obtained by merging $k$ non-trivial $T_{\rho^{(a)}}[G]$ tails at a central gauge node of parameter `N`.

Exposes `.count()`, `.iter_quivers()`, `.iter_partitions()`, `.to_quivers()`, `.to_partitions()`, `.to_list()`, `.generate(as_quivers=None)`, `.summary(max_rows=None)`, and `.save(path, format=None)`.

#### Parameters

- **`N`** (`int`): Defining dimension of the central gauge node ($N$ for `"U"`, $2n$ for `"SO_even"` / `"USp"` / `"USp_prime"`, $2n + 1$ for `"SO_odd"`).
- **`k`** (`int`): Number of non-trivial $T_\rho[G]$ tails ($k \ge 1$).
- **`min_hb`**, **`max_hb`**, **`min_cb`**, **`max_cb`** (`int | None`, default `None`): Optional Higgs and Coulomb branch dimension filters.
- **`central_node_type`** (`str`, default `"U"`): Central gauge family (`"U"`, `"SO_even"`, `"SO_odd"`, `"USp"`, `"USp_prime"`, or explicit group tokens such as `"Spin(8)"` or `"O+(5)"`, validated against `N`).
- **`as_quivers`** (`bool`, default `True`): Yield merged [`Quiver`](quiver.md#mqtools.Quiver) objects (`True`) or raw partition tuples `list[list[int]]` (`False`).
- **`good_only`** (`bool`, default `True`): Retain only `"Good"` star quivers (excluding scaled affine diagrams).
- **`unique`** (`bool`, default `True`): Deduplicate leg permutations.
- **`ortho_global_form`** (`OrthoGlobalFormSpec`, default `None`): Global group form forwarded to orthogonal gauge nodes of generated tails.
- **`central_global_form`** (`str | None`, default `None`): Global group form for the central gauge node (overrides any form inferred from `central_node_type`).
- **`central_discrete_theta`** (`str | int | bool | None`, default `None`): Discrete theta angle (`"+"`, `"-"`, or `None`) for the central gauge node.

```python
import mqtools as mq

sdb = mq.StarQuiverDatabase(4, 3)
print("Count:", sdb.count(), "Partitions:", sdb.to_partitions())
```

```text
Count: 3 Partitions: [[[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]], [[1, 1, 1, 1], [1, 1, 1, 1], [2, 1, 1]], [[1, 1, 1, 1], [1, 1, 1, 1], [2, 2]]]
```

---

<a id="mqtools.star_quiver_database"></a>
### `star_quiver_database`

```python
mqtools.star_quiver_database(
    N: int,
    k: int,
    min_hb: int | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    central_node_type: str = "U",
    as_quivers: bool = True,
    *,
    good_only: bool = True,
    unique: bool = True,
    ortho_global_form: OrthoGlobalFormSpec = None,
    central_global_form: str | None = None,
    central_discrete_theta: str | int | bool | None = None,
) -> StarQuiverDatabase
```

Functional constructor returning a [`StarQuiverDatabase`](#mqtools.StarQuiverDatabase) for $k$-punctured Class $\mathcal{S}$ star quivers at rank parameter `N`.

#### Parameters

- **`N`**, **`k`**, **`min_hb`**, **`max_hb`**, **`min_cb`**, **`max_cb`**, **`central_node_type`**, **`as_quivers`**, **`good_only`**, **`unique`**, **`ortho_global_form`**, **`central_global_form`**, **`central_discrete_theta`**: Forwarded to [`StarQuiverDatabase`](#mqtools.StarQuiverDatabase).

#### Returns

- **[`StarQuiverDatabase`](#mqtools.StarQuiverDatabase)**: Configured $k$-tail star quiver database.

```python
import mqtools as mq

sdb = mq.star_quiver_database(3, 4, min_hb=4)
print("Count:", sdb.count(), "HB dims:", [q.dim_hb for q in sdb.to_quivers()])
```

```text
Count: 1 HB dims: [4]
```

---

<a id="mqtools.E7QuiverDatabase"></a>
### `E7QuiverDatabase`

```python
class mqtools.E7QuiverDatabase(
    N: int,
    min_hb: int | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    central_node_type: str = "U",
    as_quivers: bool = True,
    *,
    good_only: bool = True,
    unique: bool = True,
    ortho_global_form: OrthoGlobalFormSpec = None,
    central_global_form: str | None = None,
    central_discrete_theta: str | int | bool | None = None,
)
```

Specialized 3-tail star quiver database enumerating $E_7$-family magnetic quivers whose three $T_\rho[G]$ legs have gauge leg lengths `(1, >= 3, >= 3)` on unitary hubs (`central_node_type="U"`) and `(2, >= 4, >= 4)` on orthosymplectic hubs (`central_node_type != "U"`). Inherited `.summary(max_rows=None)` and `.save(path, format=None)` methods match [`StarQuiverDatabase`](#mqtools.StarQuiverDatabase).

#### Parameters

- **`N`** (`int`): Defining central dimension parameter.
- **`min_hb`**, **`max_hb`**, **`min_cb`**, **`max_cb`**, **`central_node_type`**, **`as_quivers`**, **`good_only`**, **`unique`**, **`ortho_global_form`**, **`central_global_form`**, **`central_discrete_theta`**: Same filtering and global-form controls as [`StarQuiverDatabase`](#mqtools.StarQuiverDatabase).

```python
import mqtools as mq

e7db = mq.E7QuiverDatabase(4)
print("Count:", e7db.count(), "Partitions:", e7db.to_partitions())
```

```text
Count: 1 Partitions: [[[2, 2], [1, 1, 1, 1], [1, 1, 1, 1]]]
```

---

<a id="mqtools.e7_quiver_database"></a>
### `e7_quiver_database`

```python
mqtools.e7_quiver_database(
    N: int,
    min_hb: int | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    central_node_type: str = "U",
    as_quivers: bool = True,
    *,
    good_only: bool = True,
    unique: bool = True,
    ortho_global_form: OrthoGlobalFormSpec = None,
    central_global_form: str | None = None,
    central_discrete_theta: str | int | bool | None = None,
) -> E7QuiverDatabase
```

Functional constructor returning an [`E7QuiverDatabase`](#mqtools.E7QuiverDatabase) at parameter `N`.

#### Parameters

- **`N`**, **`min_hb`**, **`max_hb`**, **`min_cb`**, **`max_cb`**, **`central_node_type`**, **`as_quivers`**, **`good_only`**, **`unique`**, **`ortho_global_form`**, **`central_global_form`**, **`central_discrete_theta`**: Forwarded to [`E7QuiverDatabase`](#mqtools.E7QuiverDatabase).

#### Returns

- **[`E7QuiverDatabase`](#mqtools.E7QuiverDatabase)**: Configured $E_7$-family star quiver database.

```python
import mqtools as mq

qs = mq.e7_quiver_database(5).to_quivers()
print("N=5 count:", len(qs), "CB dims:", [q.dim_cb for q in qs])
```

```text
N=5 count: 1 CB dims: [26]
```

---

<a id="mqtools.E8QuiverDatabase"></a>
### `E8QuiverDatabase`

```python
class mqtools.E8QuiverDatabase(
    N: int,
    min_hb: int | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    central_node_type: str = "U",
    as_quivers: bool = True,
    *,
    good_only: bool = True,
    unique: bool = True,
    ortho_global_form: OrthoGlobalFormSpec = None,
    central_global_form: str | None = None,
    central_discrete_theta: str | int | bool | None = None,
)
```

Specialized 3-tail star quiver database enumerating $E_8$-family magnetic quivers whose three $T_\rho[G]$ legs have gauge leg lengths `(1, 2, >= 5)` on unitary hubs (`central_node_type="U"`) and `(1, >= 6, >= 6)` on orthosymplectic hubs (`central_node_type != "U"`). Inherited `.summary(max_rows=None)` and `.save(path, format=None)` methods match [`StarQuiverDatabase`](#mqtools.StarQuiverDatabase).

#### Parameters

- **`N`** (`int`): Defining central dimension parameter.
- **`min_hb`**, **`max_hb`**, **`min_cb`**, **`max_cb`**, **`central_node_type`**, **`as_quivers`**, **`good_only`**, **`unique`**, **`ortho_global_form`**, **`central_global_form`**, **`central_discrete_theta`**: Same filtering and global-form controls as [`StarQuiverDatabase`](#mqtools.StarQuiverDatabase).

```python
import mqtools as mq

e8db = mq.E8QuiverDatabase(6)
print("Count:", e8db.count(), "Partitions:", e8db.to_partitions())
```

```text
Count: 1 Partitions: [[[3, 3], [2, 2, 2], [1, 1, 1, 1, 1, 1]]]
```

---

<a id="mqtools.e8_quiver_database"></a>
### `e8_quiver_database`

```python
mqtools.e8_quiver_database(
    N: int,
    min_hb: int | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    central_node_type: str = "U",
    as_quivers: bool = True,
    *,
    good_only: bool = True,
    unique: bool = True,
    ortho_global_form: OrthoGlobalFormSpec = None,
    central_global_form: str | None = None,
    central_discrete_theta: str | int | bool | None = None,
) -> E8QuiverDatabase
```

Functional constructor returning an [`E8QuiverDatabase`](#mqtools.E8QuiverDatabase) at parameter `N`.

#### Parameters

- **`N`**, **`min_hb`**, **`max_hb`**, **`min_cb`**, **`max_cb`**, **`central_node_type`**, **`as_quivers`**, **`good_only`**, **`unique`**, **`ortho_global_form`**, **`central_global_form`**, **`central_discrete_theta`**: Forwarded to [`E8QuiverDatabase`](#mqtools.E8QuiverDatabase).

#### Returns

- **[`E8QuiverDatabase`](#mqtools.E8QuiverDatabase)**: Configured $E_8$-family star quiver database.

```python
import mqtools as mq

qs = mq.e8_quiver_database(10).to_quivers()
print("N=10 count:", len(qs), "CB dims:", [q.dim_cb for q in qs])
```

```text
N=10 count: 2 CB dims: [67, 68]
```

---

## 3. Out-of-Core Disk Queue & Parallel BFS Deformation Pipeline

<a id="mqtools.DiskQueue"></a>
### `DiskQueue`

```python
class mqtools.DiskQueue(
    directory: str | None = None,
    N: int | None = None,
    hb: int = 0,
    *,
    n_val: int | None = None,
) -> None
```

Out-of-core two-layer pickle stream queue for memory-bounded breadth-first quiver searches, maintaining an active `current` frontier file (`queue_current_n{N}_hb{hb}.pkl`) for batch reads and an output `next` buffer (`queue_next_n{N}_hb{hb}.pkl`) for appended discoveries. Supports `with DiskQueue(...) as dq:` context management for deterministic file handle closure and cleanup.

Key methods and properties include `.enqueue(item)`, `.swap_layers() -> bool`, `.fetch_batch(batch_size) -> list[Any]`, `.path_for(filename) -> str`, `.cleanup()`, `len(dq)`, and `.n_val` (compatibility alias for `.N`).

#### Parameters

- **`directory`** (`str | None`, default `None`): Workspace directory for queue layer files (`None` allocates a self-managed temporary directory removed on `cleanup()` or `with`-block exit).
- **`N`** (`int | None`, default `None`): Stratum rank label in queue filenames (`0` when omitted).
- **`hb`** (`int`, default `0`): Higgs branch dimension label in queue filenames.
- **`n_val`** (`int | None`, default `None`): Legacy keyword alias for `N`.

```python
import tempfile
import mqtools as mq

with tempfile.TemporaryDirectory() as tmpdir:
    with mq.DiskQueue(tmpdir, N=4, hb=1) as dq:
        dq.enqueue(("seed_A", 0))
        dq.enqueue(("seed_B", 0))
        ready = dq.swap_layers()
        print("Ready:", ready, "Batch:", dq.fetch_batch(2))
```

```text
Ready: True Batch: [('seed_A', 0), ('seed_B', 0)]
```

---

<a id="mqtools.disk_queue"></a>
### `disk_queue`

```python
mqtools.disk_queue(
    directory: str | None = None,
    N: int | None = None,
    hb: int = 0,
    *,
    n_val: int | None = None,
) -> DiskQueue
```

Functional constructor returning an out-of-core two-layer [`DiskQueue`](#mqtools.DiskQueue).

#### Parameters

- **`directory`**, **`N`**, **`hb`**, **`n_val`**: Forwarded to [`DiskQueue`](#mqtools.DiskQueue).

#### Returns

- **[`DiskQueue`](#mqtools.DiskQueue)**: Configured disk-backed frontier queue.

```python
import os
import mqtools as mq

with mq.disk_queue(N=3, hb=2) as dq:
    artifact = dq.path_for("checkpoint.json")
    print("Basename:", os.path.basename(artifact), "Pending:", len(dq))
```

```text
Basename: checkpoint.json Pending: 0
```

---

<a id="mqtools.DatabaseGraph"></a>
### `DatabaseGraph`

```python
class mqtools.DatabaseGraph(
    *args,
    backend=None,
    **kwargs,
)
```

`networkx.DiGraph` subclass storing Weisfeiler--Lehman deduplicated magnetic quivers and directed deformation edges `(parent_id, child_id)` with `"deformation"` and `"multiplier"` edge attributes.

```python
import mqtools as mq

g = mq.DatabaseGraph()
q1 = mq.star_quiver([[1, 1, 1, 1], [1, 1, 1, 1], [2, 2]])
q2 = mq.deform_quiver(q1, "A3", multiplicity=3)
g.add_transition(q1, q2, "A3", multiplier=3)
print(g)
```

```text
DatabaseGraph(quivers=2, transitions=1)
```

#### Quiver Insertion, Reconstruction & Transition Queries

```python
DatabaseGraph.add_quiver(
    quiver: Quiver,
    dim_hb: int | None = None,
    *,
    quiver_id: str | None = None,
) -> str

DatabaseGraph.add_transition(
    parent: str | Quiver,
    child: str | Quiver,
    deformation: str,
    multiplier: int = 1,
) -> None

DatabaseGraph.to_quiver(node_id: str) -> Quiver

DatabaseGraph.quivers() -> dict[str, Quiver]

DatabaseGraph.quiver_list() -> list[Quiver]

DatabaseGraph.transitions() -> list[tuple[str, str, str, int]]

DatabaseGraph.save(
    filename: str | os.PathLike[str],
    format: str | None = None,
    **kwargs: Any,
) -> str

DatabaseGraph.summary() -> str
```

Insert [`Quiver`](quiver.md#mqtools.Quiver) nodes (stripping `is_rebalancing` markers before Weisfeiler--Lehman hashing), record directed transitions, reconstruct `Quiver` instances ordered by descending `dim_cb`, and persist to `.json`, `.mqdb`, or `.pkl` files.

```python
import mqtools as mq

g = mq.DatabaseGraph()
q1 = mq.star_quiver([[1, 1, 1, 1], [1, 1, 1, 1], [2, 2]])
q2 = mq.deform_quiver(q1, "A3", multiplicity=3)
g.add_transition(q1, q2, "A3", multiplier=3)
print(
    "CB dims:",
    [q.dim_cb for q in g.quiver_list()],
    "Edges:",
    [(d, m) for _, _, d, m in g.transitions()],
)
```

```text
CB dims: [17, 11] Edges: [('A3', 3)]
```

---

<a id="mqtools.database_graph"></a>
### `database_graph`

```python
mqtools.database_graph(
    filename: str | None = None,
) -> DatabaseGraph
```

Construct an empty [`DatabaseGraph`](#mqtools.DatabaseGraph) when `filename` is `None` (or does not yet exist on disk), or hydrate an existing transition graph from `filename`.

#### Parameters

- **`filename`** (`str | None`, default `None`): Optional path to an existing `.json`, `.mqdb`, or `.pkl` transition graph file.

#### Returns

- **[`DatabaseGraph`](#mqtools.DatabaseGraph)**: Empty or hydrated transition graph.

```python
import mqtools as mq

g = mq.database_graph()
qid = g.add_quiver(mq.t_su(3))
print(g, "Reconstructed dim_CB:", g.to_quiver(qid).dim_cb)
```

```text
DatabaseGraph(quivers=1, transitions=0) Reconstructed dim_CB: 3
```

---

<a id="mqtools.process_hb_seeds"></a>
### `process_hb_seeds`

```python
mqtools.process_hb_seeds(
    hb: int,
    seeds: list[Quiver],
    current_max_depth: int,
    output_dir: str | DiskQueue,
    *,
    rank_limit: int | None = None,
    algebra: str | list[str] | None = None,
    include_affine: bool = True,
    fi_only: bool = False,
) -> str
```

Expand a list of star-shaped seed quivers at fixed quaternionic Higgs branch dimension `hb` via in-memory BFS, tunneling through up to `current_max_depth` consecutive non-star `"Good"` quivers before re-entering the star-shaped landscape, and write `dataquiver_hb{hb}.json` inside `output_dir`.

#### Parameters

- **`hb`** (`int`): Target quaternionic Higgs branch dimension $\dim_{\mathbb{H}}\mathcal{M}_H$.
- **`seeds`** (`list[Quiver]`): Seed star-shaped quivers with $\dim_{\mathbb{H}}\mathcal{M}_H = \text{hb}$.
- **`current_max_depth`** (`int`): Maximum consecutive non-star tunnel depth (`0` restricts to direct star-to-star moves).
- **`output_dir`** (`str | DiskQueue`): Destination directory (or active [`DiskQueue`](#mqtools.DiskQueue) workspace) for `dataquiver_hb{hb}.json`.
- **`rank_limit`**, **`algebra`**, **`include_affine`**, **`fi_only`**: Deformation template filters forwarded to [`QuiverDeformer`](deformations.md#mqtools.QuiverDeformer).

#### Returns

- **`str`**: Status summary reporting the processed state count and output JSON path.

```python
from pathlib import Path
import tempfile
import mqtools as mq

seed = mq.star_quiver([[1, 1, 1, 1], [1, 1, 1, 1], [2, 2]])
with tempfile.TemporaryDirectory() as tmpdir:
    status = mq.process_hb_seeds(1, [seed], 0, tmpdir)
    loaded = mq.load_database_graph(Path(tmpdir) / "dataquiver_hb1.json")
print(status.split("Saved to")[0].strip(), "|", loaded)
```

```text
HB=1: Processed 2 items. | DatabaseGraph(quivers=2, transitions=3)
```

---

<a id="mqtools.expand_batch"></a>
### `expand_batch`

```python
mqtools.expand_batch(
    batch_data: tuple[list[tuple[Quiver, int, str | None, str]], int, int, int]
    | tuple[
        list[tuple[Quiver, int, str | None, str]],
        int,
        int,
        int,
        dict[str, Any],
    ],
) -> list[dict[str, Any]]
```

Stateless multiprocessing worker routine expanding a batch of frontier tuples `(quiver, tunnel_depth, ancestor_id, path_str)` at fixed Higgs branch dimension `hb_val` and returning discovered `"star"` and `"tunnel"` transition dictionaries for [`run_bfs_pipeline`](#mqtools.run_bfs_pipeline).

#### Parameters

- **`batch_data`** (`tuple`): 4-tuple `(quiver_list, n_val, hb_val, max_depth)` or 5-tuple `(quiver_list, n_val, hb_val, max_depth, deform_opts)` where `deform_opts` supplies keyword filters for `QuiverDeformer.find_subtractions`.

#### Returns

- **`list[dict[str, Any]]`**: Deduplicated `"star"` and `"tunnel"` discovery records.

```python
import mqtools as mq

seed = mq.star_quiver([[1, 1, 1, 1], [1, 1, 1, 1], [2, 2]])
qid = mq.get_quiver_id(seed)
records = mq.expand_batch(([(seed, 0, qid, "")], 4, 1, 0))
print([(r["type"], r["edge_info"], r["res_q"].dim_cb) for r in records])
```

```text
[('star', ('A3', 3), 11), ('star', ('A4', 2), 11), ('star', ('A7', 1), 11)]
```

---

<a id="mqtools.run_bfs_pipeline"></a>
### `run_bfs_pipeline`

```python
mqtools.run_bfs_pipeline(
    seeds: list[Quiver],
    *,
    hb: int | None = None,
    max_tunnel_depth: int = 1,
    batch_size: int = 32,
    workers: int = 1,
    executor: str = "auto",
    directory: str | None = None,
    output_file: str | None = None,
    rank_limit: int | None = None,
    algebra: str | list[str] | None = None,
    include_affine: bool = True,
    fi_only: bool = False,
) -> DatabaseGraph
```

Execute an out-of-core layer-wise BFS quiver deformation pipeline coupling [`DiskQueue`](#mqtools.DiskQueue) frontier rotation with [`expand_batch`](#mqtools.expand_batch) (in-process when `workers == 1`, or over a process/thread pool when `workers > 1`) to map all `"Good"` star-shaped quivers reachable from `seeds` via direct deformations and non-star tunnels up to `max_tunnel_depth`.

#### Parameters

- **`seeds`** (`list[Quiver]`): Non-empty list of seed quivers sharing a common Higgs branch dimension.
- **`hb`** (`int | None`, default `None`): Target Higgs branch dimension (`seeds[0].dim_hb` when `None`).
- **`max_tunnel_depth`** (`int`, default `1`): Maximum consecutive non-star intermediate steps (`0` for star-to-star moves only).
- **`batch_size`** (`int`, default `32`): Frontier states dispatched per `expand_batch` call.
- **`workers`** (`int`, default `1`): Parallel worker count (`1` runs in-process without pool overhead).
- **`executor`** (`str`, default `"auto"`): Pool backend when `workers > 1` (`"auto"`, `"process"`, or `"thread"`).
- **`directory`** (`str | None`, default `None`): Optional workspace directory for `DiskQueue` layer files.
- **`output_file`** (`str | None`, default `None`): Optional destination path where the resulting `DatabaseGraph` is saved.
- **`rank_limit`**, **`algebra`**, **`include_affine`**, **`fi_only`**: Deformation template filters.

#### Returns

- **[`DatabaseGraph`](#mqtools.DatabaseGraph)**: Populated transition graph of discovered star quivers and deformation edges.

```python
from pathlib import Path
import tempfile
import mqtools as mq

seed = mq.star_quiver([[1, 1, 1, 1], [1, 1, 1, 1], [2, 2]])
with tempfile.TemporaryDirectory() as tmpdir:
    out_json = Path(tmpdir) / "bfs_out.json"
    g = mq.run_bfs_pipeline(
        [seed], max_tunnel_depth=0, workers=1, output_file=str(out_json)
    )
print(g, "CB dims:", [q.dim_cb for q in g.quiver_list()])
```

```text
DatabaseGraph(quivers=2, transitions=3) CB dims: [17, 11]
```

---

<a id="mqtools.save_database_graph"></a>
### `save_database_graph`

```python
mqtools.save_database_graph(
    graph: nx.DiGraph,
    filename: str,
) -> str
```

Serialize a `networkx.DiGraph` or [`DatabaseGraph`](#mqtools.DatabaseGraph) to `filename` in JSON node-link format via a process-stamped temporary file (`f"{filename}.tmp.{os.getpid()}"`) followed by atomic `os.replace`.

#### Parameters

- **`graph`** (`nx.DiGraph`): Directed transition graph to persist.
- **`filename`** (`str`): Target JSON path on disk.

#### Returns

- **`str`**: Written filesystem path `filename`.

```python
from pathlib import Path
import tempfile
import mqtools as mq

g = mq.DatabaseGraph()
g.add_quiver(mq.t_su(3))
with tempfile.TemporaryDirectory() as tmpdir:
    out_json = Path(tmpdir) / "db_graph.json"
    saved = mq.save_database_graph(g, str(out_json))
    print("Saved:", Path(saved).name, "Exists:", Path(saved).is_file())
```

```text
Saved: db_graph.json Exists: True
```

---

<a id="mqtools.load_database_graph"></a>
### `load_database_graph`

```python
mqtools.load_database_graph(
    filename: str | os.PathLike[str] | None = None,
) -> DatabaseGraph
```

Deserialize a [`DatabaseGraph`](#mqtools.DatabaseGraph) from a `.json`, `.mqdb`, or `.pkl` file on disk, returning an empty `DatabaseGraph` if `filename` is `None` or does not yet exist.

#### Parameters

- **`filename`** (`str | os.PathLike[str] | None`, default `None`): Source file path on disk.

#### Returns

- **[`DatabaseGraph`](#mqtools.DatabaseGraph)**: Reconstructed directed transition graph.

```python
from pathlib import Path
import tempfile
import mqtools as mq

g = mq.DatabaseGraph()
g.add_quiver(mq.star_quiver([[1, 1, 1], [1, 1, 1], [1, 1, 1]]))
with tempfile.TemporaryDirectory() as tmpdir:
    out_json = Path(tmpdir) / "e6_graph.json"
    mq.save_database_graph(g, str(out_json))
    restored = mq.load_database_graph(out_json)
print(restored, "Restored dim_CB:", restored.quiver_list()[0].dim_cb)
```

```text
DatabaseGraph(quivers=1, transitions=0) Restored dim_CB: 11
```

---

<a id="mqtools.load_visited_ids"></a>
### `load_visited_ids`

```python
mqtools.load_visited_ids(
    filename: str,
) -> set[str]
```

Read only the `"id"` strings of stored nodes from a JSON node-link database graph file without constructing the full `networkx.DiGraph` or hydrating [`Quiver`](quiver.md#mqtools.Quiver) instances (returning `set()` if `filename` is absent or malformed).

#### Parameters

- **`filename`** (`str`): Path to a JSON node-link graph file on disk.

#### Returns

- **`set[str]`**: Set of visited Weisfeiler--Lehman quiver node identifiers.

```python
from pathlib import Path
import tempfile
import mqtools as mq

q = mq.t_su(3)
g = mq.DatabaseGraph()
qid = g.add_quiver(q)
with tempfile.TemporaryDirectory() as tmpdir:
    out_json = Path(tmpdir) / "visited.json"
    mq.save_database_graph(g, str(out_json))
    ids = mq.load_visited_ids(str(out_json))
print("Count:", len(ids), "Contains qid:", qid in ids)
```

```text
Count: 1 Contains qid: True
```
