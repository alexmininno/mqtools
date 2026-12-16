# Reference: Catalogs, Star Mergers & Parallel Searches

In this reference, we document the catalogs of quivers and star-shaped $T_\rho[G]$ mergers together with the breadth-first searches for deformations in `mqtools.generation`. Let us outline the three sections of this module. Section 1 builds finite and affine Dynkin quivers $\mathsf{Q}_{\mathfrak{g}^{(1)}}$ weighted by dual comarks $a_i^\vee$, together with unframed unitary and orthosymplectic templates for hyperkähler quotients in elementary subtractions. In Section 2, star-shaped magnetic quivers are assembled by gauging the common flavor node of multiple $T_\rho[G]$ boundary legs, while bounded-rank generators enumerate connected multigraphs up to isomorphism and Class $\mathcal{S}$ databases. Large transition networks follow in Section 3. Paired buffers on disk keep resident memory bounded during breadth-first searches for quiver subtractions with multiple workers, recording Weisfeiler--Lehman deduplicated states and directed edges inside a [`DatabaseGraph`](#mqtools.DatabaseGraph). For worked examples, see [17. Catalogs, Star Mergers & Parallel Searches](../guides/17_catalogs_and_star_mergers.md) and [`Quiver`](quiver.md#mqtools.Quiver) as well as [Quiver Subtractions, Deformations & Quotients](deformations.md).

---

## 1. Finite, Affine & Quotient Template Catalogs

<a id="mqtools.DynkinDiagram"></a>
### 1.1 `DynkinDiagram`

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

`DynkinDiagram` catalogs finite Dynkin quivers $\mathsf{Q}_{\mathfrak{g}}$ for $A_n$--$G_2$. Unless `unit_ranks=True` assigns unit $\mathrm{U}(1)$ ranks on non-simply-laced diagrams, each gauge node receives the dual comark $a_i^\vee$ multiplied by `k`, and entries can be restricted by Cartan rank or moduli-space dimensions. We can fetch a single quiver through `.get(...)` or string indexing, or save the table with `.save(path)`.

##### Parameters

- **`rank_limit`** (`int | None`, default `None`): Maximum Cartan rank $r$ included in catalog iteration (`8` when `None`).
- **`min_hb`**, **`max_hb`**, **`min_cb`**, **`max_cb`** (`int | None`, default `None`): Higgs or Coulomb branch quaternionic dimension bounds (`min_hb` also accepts an algebra string or list as positional shorthand).
- **`algebra`** (`str | list[str] | None`, default `None`): Cartan series or ranked label selection (such as `"A"` or `["D", "E"]`).
- **`unique`** (`bool`, default `True`): Deduplicate low-rank Cartan isomorphisms (such as $B_1 \cong C_1 \cong A_1$, $D_3 \cong A_3$).
- **`rank_algebra`** (`int | None`, default `None`): Compatibility synonym for `rank_limit`.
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
### 1.2 `dynkin_quivers`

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

`dynkin_quivers` constructs a [`DynkinDiagram`](#mqtools.DynkinDiagram) catalog of finite Dynkin quivers subject to the requested rank and branch-dimension bounds.

##### Parameters

- **`rank_limit`**, **`min_hb`**, **`max_hb`**, **`min_cb`**, **`max_cb`**, **`algebra`**, **`unique`**, **`rank_algebra`**, **`unit_ranks`**, **`k`**: Forwarded to [`DynkinDiagram`](#mqtools.DynkinDiagram).

##### Returns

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
### 1.3 `AffineDynkinQuivers`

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

`AffineDynkinQuivers` constructs affine quivers $\mathsf{Q}_{\mathfrak{g}^{(1)}}$ of untwisted type with gauge ranks $k\, a_i^\vee$, whose unframed Coulomb branch at $k = 1$ realizes the minimal nilpotent orbit closure $\overline{\mathcal{O}}_{\min}(\mathfrak{g})$ of quaternionic dimension $h^\vee(\mathfrak{g}) - 1$. Each template is accessed by string key or through `.get(...)` and `.summary()`.

##### Parameters

- **`rank_limit`** (`int | None`, default `None`): Maximum Cartan rank $r$ (`8` when `None`).
- **`min_hb`**, **`max_hb`**, **`min_cb`**, **`max_cb`** (`int | None`, default `None`): Moduli-space branch dimension bounds (`min_hb` also accepts an algebra string or list as positional shorthand).
- **`algebra`** (`str | list[str] | None`, default `None`): Cartan series or ranked algebra selection.
- **`unique`** (`bool`, default `True`): Deduplicate low-rank Cartan coincidences.
- **`rank_algebra`** (`int | None`, default `None`): Compatibility synonym for `rank_limit`.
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
### 1.4 `affine_dynkin_quivers`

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

`affine_dynkin_quivers` returns an [`AffineDynkinQuivers`](#mqtools.AffineDynkinQuivers) catalog of affine quivers for $\mathfrak{g}^{(1)}$.

##### Parameters

- **`rank_limit`**, **`min_hb`**, **`max_hb`**, **`min_cb`**, **`max_cb`**, **`algebra`**, **`unique`**, **`rank_algebra`**, **`k`**: Forwarded to [`AffineDynkinQuivers`](#mqtools.AffineDynkinQuivers).

##### Returns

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
### 1.5 `QuotientQuivers`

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

`QuotientQuivers` catalogs unframed templates subtracted in hyperkähler quotients. More precisely, it covers unitary chains ($\mathrm{SU}(n)$, $\mathrm{SO}(N)$, plus $\mathrm{USp}(2n)$) together with orthosymplectic templates when `orthosymplectic=True`.

##### Parameters

- **`rank_limit`** (`int | None`, default `None`): Maximum template Cartan rank (`10` when `None`).
- **`min_hb`**, **`max_hb`**, **`min_cb`**, **`max_cb`** (`int | None`, default `None`): Moduli-space branch dimension bounds (`min_hb` also accepts an algebra string or list as positional shorthand).
- **`algebra`** (`str | list[str] | None`, default `None`): Quotient family selection (`"SU"`, `"SO"`, `"USp"`, etc.).
- **`orthosymplectic`** (`bool`, default `False`): If `True`, catalog alternating $\mathrm{SO}/\mathrm{USp}$ quotient templates.
- **`unique`** (`bool`, default `True`): Deduplicate isomorphic templates within each quotient family (`(family, wl_hash)`), keeping `USp(2n)` and `SO(2n+1)` distinct even though both share the linear chain `U(1)-...-U(2n)`.
- **`rank_algebra`** (`int | None`, default `None`): Compatibility synonym for `rank_limit`.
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
### 1.6 `quotient_quivers`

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

`quotient_quivers` constructs a [`QuotientQuivers`](#mqtools.QuotientQuivers) catalog of quiver templates for hyperkähler quotients.

##### Parameters

- **`rank_limit`**, **`min_hb`**, **`max_hb`**, **`min_cb`**, **`max_cb`**, **`algebra`**, **`orthosymplectic`**, **`unique`**, **`rank_algebra`**, **`k`**: Forwarded to [`QuotientQuivers`](#mqtools.QuotientQuivers).

##### Returns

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
### 1.7 `quotient_quiver`

```python
mqtools.quotient_quiver(
    algebra: str | tuple[str, int],
    n: int | None = None,
    *,
    orthosymplectic: bool = False,
    k: int = 1,
) -> Quiver
```

`quotient_quiver` builds a single unframed template [`Quiver`](quiver.md#mqtools.Quiver) for quotient subtractions by Lie group or Cartan label, scaling all node ranks by `k`.

##### Parameters

- **`algebra`** (`str | tuple[str, int]`): Group or Cartan label (`"SU(3)"`, `"A2"`, `"SO(4)"`, `"USp(4)"`, `"G2"`, or `("SU", 3)`).
- **`n`** (`int | None`, default `None`): Group parameter when `algebra` is a bare family name (`"SU"`, `"SO"`, `"USp"`).
- **`orthosymplectic`** (`bool`, default `False`): If `True`, build the alternating $\mathrm{SO}/\mathrm{USp}$ quotient template.
- **`k`** (`int`, default `1`): Positive integer rank multiplier applied to all template nodes.

##### Returns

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
### 1.8 `sort_algebra_labels`

```python
mqtools.sort_algebra_labels(
    labels: list[str],
) -> list[str]
```

`sort_algebra_labels` orders Lie algebra and Kraft--Procesi slice strings by standard Cartan--Killing series ($A$ through $G$) and ascending integer rank rather than lexicographic order, placing `"A2"` before `"A10"`.

##### Parameters

- **`labels`** (`list[str]`): Sequence of algebra or slice strings.

##### Returns

- **`list[str]`**: Sorted copy of `labels` in Cartan--Killing order.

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
### 2.1 `TRhoSigmaMerger`

```python
class mqtools.TRhoSigmaMerger()
```

`TRhoSigmaMerger` merges multiple $T_\rho[G]$ boundary tails (or framed [`Quiver`](quiver.md#mqtools.Quiver) legs sharing a common flavor group) into a star-shaped magnetic quiver in 3d $\mathcal{N}=4$ by gauging the diagonal flavor symmetry at central node `0`; it is also available through [`mqtools.star_quiver`](core.md#mqtools.star_quiver).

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

#### 2.1.1 Star Gauging with `TRhoSigmaMerger.merge`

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

We use `TRhoSigmaMerger.merge` to gauge the common flavor node over a sequence of partitions $\rho^{(1)}, \dots, \rho^{(k)}$ or pre-built tail [`Quiver`](quiver.md#mqtools.Quiver) legs into a central node of unitary or orthosymplectic type. Trivial $[N]$ punctures carry zero gauge nodes and are skipped. On pre-built `Quiver` legs, the merger preserves per-node global forms and discrete theta angles together with self-loops and hyperedges as well as free hypermultiplets. When `central_node_type` specifies a ranked group string such as $\mathrm{Spin}(8)$, its vector dimension is checked against the flavor rank of each leg.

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
### 2.2 `generate_connected_multigraphs`

```python
mqtools.generate_connected_multigraphs(
    n_nodes: int,
    max_edges: int = 1,
    *,
    max_loops: int | None = None,
    max_total_edges: int | None = None,
    as_networkx: bool = False,
    as_iterator: bool = False,
) -> list[np.ndarray] | list[nx.Graph] | Iterator[np.ndarray | nx.Graph]
```

`generate_connected_multigraphs` enumerates all connected multigraphs (undirected and loop-free, up to isomorphism) on `n_nodes` unlabeled vertices, subject to the pair-multiplicity bound `max_edges` and optional bounds on cycle rank and total edge count.

##### Parameters

- **`n_nodes`** (`int`): Number of vertices ($n \ge 1$).
- **`max_edges`** (`int`, default `1`): Maximum edge multiplicity between any distinct vertex pair $(u, v)$.
- **`max_loops`** (`int | None`, default `None`): Maximum cycle rank (first Betti number) $b_1 = |E_{\text{simple}}| - \texttt{n\_nodes} + 1$ on loop-free multigraphs (`0` restricts to trees; `None` imposes no cycle-rank bound).
- **`max_total_edges`** (`int | None`, default `None`): Upper bound on total edge multiplicity $\sum_{u < v} A_{uv}$.
- **`as_networkx`** (`bool`, default `False`): If `True`, return `networkx.Graph` objects; if `False`, return symmetric `int32` adjacency matrices (`np.ndarray`).
- **`as_iterator`** (`bool`, default `False`): If `True`, stream topologies depth-first as an iterator in $O(n)$ memory; if `False`, materialize and return a list.

##### Returns

- **`list[np.ndarray] | list[nx.Graph] | Iterator[np.ndarray | nx.Graph]`**: Non-isomorphic connected multigraphs as a list or depth-first iterator.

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
### 2.3 `ConnectedQuiverDatabase`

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
    sort: bool = True,
) -> None
```

`ConnectedQuiverDatabase` enumerates connected magnetic quivers of unitary nodes in 3d $\mathcal{N}=4$ (loop-free and up to isomorphism) on $n$ vertices whose gauge and flavor ranks lie in the interval $1 \le N_i \le N_{\max}$. When `with_flavors=False`, every vertex is an unframed gauge node. On the other hand, enabling flavor vertices enumerates bipartite-free framings with a connected subgraph of gauge nodes, attaching at most one degree-$1$ flavor leaf $\mathrm{U}(F_i)$ per gauge node by default (or admitting bridging flavor nodes otherwise). Let us summarize the balance filters next. By default, only `"Good"` quivers with non-negative excess at every gauge node are kept and affine Dynkin diagrams with scaled ranks ($k \ge 2$) are excluded, though `"Ugly"` theories can be kept on request. We can further restrict the first Betti number $b_1$ (setting $b_1 = 0$ for trees) and impose lower or upper bounds on $\dim_{\mathbb{H}}\mathcal{M}_C$ and $\dim_{\mathbb{H}}\mathcal{M}_H$. Small catalogs can be sorted and materialized in memory. For large scans, however, `.stream_quivers()` (or disabling sorting) produces theories on demand in $O(n)$ memory without caching the full list.

##### Parameters

- **`n_nodes`** (`int`): Total number of vertices in each connected quiver (all gauge vertices when `with_flavors=False`, or gauge plus flavor vertices when `with_flavors=True`).
- **`max_rank`** (`int`): Maximum rank $\max_i N_i$ assigned to any gauge or flavor vertex.
- **`max_edges`** (`int`, default `1`): Maximum bifundamental edge multiplicity between distinct vertices.
- **`with_flavors`** (`bool`, default `False`): Enumerate mixed gauge and flavor node assignments with no adjacent flavor nodes and connected gauge subgraphs.
- **`canonical_flavors`** (`bool`, default `True`): When `with_flavors=True`, restrict every flavor vertex to a degree-$1$, unit-weight leaf of rank $\le \text{max\_rank}$ with at most one $\mathrm{U}(F_i)$ flavor leaf attached to each gauge node (`False` also admits bridging flavor vertices of degree $\ge 2$ while merging degree-$1$ flavor leaves and twin flavor vertices).
- **`include_ugly`** (`bool`, default `False`): Keep `"Ugly"` quivers together with `"Good"` quivers.
- **`exclude_scaled_affine`** (`bool`, default `True`): Exclude rank-scaled affine Dynkin quivers ($k \ge 2$).
- **`max_loops`** (`int | None`, default `None`): Maximum cycle rank (first Betti number) $b_1 = |E_{\text{simple}}| - \texttt{n\_nodes} + 1$ on the loop-free multigraph (`0` for trees; `None` for arbitrary cycle rank).
- **`max_total_edges`** (`int | None`, default `None`): Upper bound on total edge multiplicity $\sum_{u < v} A_{uv}$.
- **`min_hb`**, **`max_hb`**, **`min_cb`**, **`max_cb`** (`int | None`, default `None`): Moduli-space branch dimension bounds.
- **`as_quivers`** (`bool`, default `True`): Default output mode for iteration and `.to_list()`.
- **`sort`** (`bool`, default `True`): If `True`, sort and cache entries by `(dim_cb, dim_hb, ...)`; if `False`, stream entries on demand in $O(n)$ memory without caching.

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
### 2.4 `connected_quiver_database`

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
    sort: bool = True,
) -> ConnectedQuiverDatabase
```

`connected_quiver_database` constructs and returns a [`ConnectedQuiverDatabase`](#mqtools.ConnectedQuiverDatabase) over connected magnetic quivers of unitary nodes on `n_nodes` vertices.

##### Parameters

- **`n_nodes`**, **`max_rank`**, **`max_edges`**, **`with_flavors`**, **`canonical_flavors`**, **`include_ugly`**, **`exclude_scaled_affine`**, **`max_loops`**, **`max_total_edges`**, **`min_hb`**, **`max_hb`**, **`min_cb`**, **`max_cb`**, **`as_quivers`**, **`sort`**: Forwarded to [`ConnectedQuiverDatabase`](#mqtools.ConnectedQuiverDatabase).

##### Returns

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
### 2.5 `StarQuiverDatabase`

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

`StarQuiverDatabase` enumerates genus-$0$ Class $\mathcal{S}$ star-shaped magnetic quivers. For a central gauge node of defining dimension `N`, it merges $k$ non-trivial $T_{\rho^{(a)}}[G]$ boundary legs up to leg permutation while discarding `"Bad"` or scaled-affine configurations whenever `good_only=True`. Here, the central gauge node can belong to either unitary or orthosymplectic families. Entries can be inspected as merged [`Quiver`](quiver.md#mqtools.Quiver) instances or tuples of partitions, and exported to disk in tabular or database formats.

##### Parameters

- **`N`** (`int`): Defining dimension of the central gauge node ($N$ for `"U"`, $2n$ for `"SO_even"` / `"USp"` / `"USp_prime"`, $2n + 1$ for `"SO_odd"`).
- **`k`** (`int`): Number of non-trivial $T_\rho[G]$ tails ($k \ge 1$).
- **`min_hb`**, **`max_hb`**, **`min_cb`**, **`max_cb`** (`int | None`, default `None`): Higgs and Coulomb branch dimension bounds.
- **`central_node_type`** (`str`, default `"U"`): Central gauge family (`"U"`, `"SO_even"`, `"SO_odd"`, `"USp"`, `"USp_prime"`, or group strings such as `"Spin(8)"` or `"O+(5)"`, checked against `N`).
- **`as_quivers`** (`bool`, default `True`): Return merged [`Quiver`](quiver.md#mqtools.Quiver) objects (`True`) or partition tuples `list[list[int]]` (`False`).
- **`good_only`** (`bool`, default `True`): Keep only `"Good"` star quivers (excluding scaled affine diagrams).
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
### 2.6 `star_quiver_database`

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

`star_quiver_database` constructs and returns a [`StarQuiverDatabase`](#mqtools.StarQuiverDatabase) for $k$-punctured Class $\mathcal{S}$ star quivers at central dimension `N`.

##### Parameters

- **`N`**, **`k`**, **`min_hb`**, **`max_hb`**, **`min_cb`**, **`max_cb`**, **`central_node_type`**, **`as_quivers`**, **`good_only`**, **`unique`**, **`ortho_global_form`**, **`central_global_form`**, **`central_discrete_theta`**: Forwarded to [`StarQuiverDatabase`](#mqtools.StarQuiverDatabase).

##### Returns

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
### 2.7 `E7QuiverDatabase`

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

`E7QuiverDatabase` enumerates star quivers with three tails in the $E_7$ family, imposing $T_\rho[G]$ leg lengths $(1, \ge 3, \ge 3)$ on unitary nodes and $(2, \ge 4, \ge 4)$ on orthosymplectic nodes. Note that tabular summaries and file export are inherited from [`StarQuiverDatabase`](#mqtools.StarQuiverDatabase).

##### Parameters

- **`N`** (`int`): Defining central dimension parameter.
- **`min_hb`**, **`max_hb`**, **`min_cb`**, **`max_cb`**, **`central_node_type`**, **`as_quivers`**, **`good_only`**, **`unique`**, **`ortho_global_form`**, **`central_global_form`**, **`central_discrete_theta`**: Same dimension bounds and global-form controls as [`StarQuiverDatabase`](#mqtools.StarQuiverDatabase).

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
### 2.8 `e7_quiver_database`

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

`e7_quiver_database` constructs and returns an [`E7QuiverDatabase`](#mqtools.E7QuiverDatabase) at central dimension `N`.

##### Parameters

- **`N`**, **`min_hb`**, **`max_hb`**, **`min_cb`**, **`max_cb`**, **`central_node_type`**, **`as_quivers`**, **`good_only`**, **`unique`**, **`ortho_global_form`**, **`central_global_form`**, **`central_discrete_theta`**: Forwarded to [`E7QuiverDatabase`](#mqtools.E7QuiverDatabase).

##### Returns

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
### 2.9 `E8QuiverDatabase`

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

`E8QuiverDatabase` catalogs star quivers with three tails in the $E_8$ family. When the central node is unitary, the three $T_\rho[G]$ legs satisfy gauge length bounds $(1, 2, \ge 5)$, whereas orthosymplectic centers use $(1, \ge 6, \ge 6)$ and inherit all [`StarQuiverDatabase`](#mqtools.StarQuiverDatabase) methods.

##### Parameters

- **`N`** (`int`): Defining central dimension parameter.
- **`min_hb`**, **`max_hb`**, **`min_cb`**, **`max_cb`**, **`central_node_type`**, **`as_quivers`**, **`good_only`**, **`unique`**, **`ortho_global_form`**, **`central_global_form`**, **`central_discrete_theta`**: Same dimension bounds and global-form controls as [`StarQuiverDatabase`](#mqtools.StarQuiverDatabase).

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
### 2.10 `e8_quiver_database`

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

`e8_quiver_database` constructs and returns an [`E8QuiverDatabase`](#mqtools.E8QuiverDatabase) at central dimension `N`.

##### Parameters

- **`N`**, **`min_hb`**, **`max_hb`**, **`min_cb`**, **`max_cb`**, **`central_node_type`**, **`as_quivers`**, **`good_only`**, **`unique`**, **`ortho_global_form`**, **`central_global_form`**, **`central_discrete_theta`**: Forwarded to [`E8QuiverDatabase`](#mqtools.E8QuiverDatabase).

##### Returns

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

## 3. Out-of-Core Disk Queue & Parallel BFS Deformation Search

<a id="mqtools.DiskQueue"></a>
### 3.1 `DiskQueue`

```python
class mqtools.DiskQueue(
    directory: str | None = None,
    N: int | None = None,
    hb: int = 0,
    *,
    n_val: int | None = None,
) -> None
```

`DiskQueue` manages a pickle buffer split over two files on disk to bound memory during breadth-first searches over quivers, pairing an active read file (`queue_current_n{N}_hb{hb}.pkl`) with an append file for newly discovered states. A `with` block closes file handles and removes temporary directories on exit.

##### Parameters

- **`directory`** (`str | None`, default `None`): Directory for queue files (`None` allocates a temporary directory removed on `cleanup()` or `with`-block exit).
- **`N`** (`int | None`, default `None`): Rank label in queue filenames (`0` when omitted).
- **`hb`** (`int`, default `0`): Higgs branch dimension label in queue filenames.
- **`n_val`** (`int | None`, default `None`): Compatibility keyword synonym for `N`.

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
### 3.2 `disk_queue`

```python
mqtools.disk_queue(
    directory: str | None = None,
    N: int | None = None,
    hb: int = 0,
    *,
    n_val: int | None = None,
) -> DiskQueue
```

`disk_queue` constructs and returns an out-of-core [`DiskQueue`](#mqtools.DiskQueue) instance.

##### Parameters

- **`directory`**, **`N`**, **`hb`**, **`n_val`**: Forwarded to [`DiskQueue`](#mqtools.DiskQueue).

##### Returns

- **[`DiskQueue`](#mqtools.DiskQueue)**: Configured two-file disk queue.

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
### 3.3 `DatabaseGraph`

```python
class mqtools.DatabaseGraph(
    *args,
    backend=None,
    **kwargs,
)
```

`DatabaseGraph` subclasses `networkx.DiGraph` to store quiver subtraction Hasse and deformation graphs. Since equivalent labelings of a graph often arise along distinct paths of subtraction, we deduplicate vertices by their Weisfeiler--Lehman quiver hash and record `"deformation"` and `"multiplier"` attributes on each directed edge from parent to child. In particular, node payloads store compact specifications of each quiver and reconstruct full [`Quiver`](quiver.md#mqtools.Quiver) objects on demand.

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

#### 3.3.1 Quiver Insertion, Reconstruction & Transition Queries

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

These methods insert [`Quiver`](quiver.md#mqtools.Quiver) vertices after stripping transient `is_rebalancing` flags prior to Weisfeiler--Lehman hashing, while recording directed transitions under subtraction between parent and child identifiers. We order reconstructed quiver lists by descending Coulomb dimension. For persistent storage, `.save(...)` writes the transition network to `.json` or `.mqdb` files (as well as pickle archives).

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
### 3.4 `database_graph`

```python
mqtools.database_graph(
    filename: str | None = None,
) -> DatabaseGraph
```

`database_graph` returns an empty [`DatabaseGraph`](#mqtools.DatabaseGraph) when `filename` is `None` (or absent on disk), and otherwise loads the transition graph from `filename`.

##### Parameters

- **`filename`** (`str | None`, default `None`): Path to an existing `.json`, `.mqdb`, or `.pkl` transition graph file.

##### Returns

- **[`DatabaseGraph`](#mqtools.DatabaseGraph)**: Empty or loaded transition graph.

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
### 3.5 `process_hb_seeds`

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

`process_hb_seeds` expands star-shaped seeds at fixed Higgs dimension $\dim_{\mathbb{H}}\mathcal{M}_H$ by breadth-first search in memory, tunneling through up to `current_max_depth` consecutive non-star `"Good"` quivers before re-entering the star landscape. The transition graph is written to `dataquiver_hb{hb}.json` inside `output_dir`.

##### Parameters

- **`hb`** (`int`): Target quaternionic Higgs branch dimension $\dim_{\mathbb{H}}\mathcal{M}_H$.
- **`seeds`** (`list[Quiver]`): Seed star-shaped quivers with $\dim_{\mathbb{H}}\mathcal{M}_H = \text{hb}$.
- **`current_max_depth`** (`int`): Maximum consecutive non-star tunnel depth (`0` restricts to direct star-to-star moves).
- **`output_dir`** (`str | DiskQueue`): Destination directory (or active [`DiskQueue`](#mqtools.DiskQueue)) for `dataquiver_hb{hb}.json`.
- **`rank_limit`**, **`algebra`**, **`include_affine`**, **`fi_only`**: Deformation template bounds forwarded to [`QuiverDeformer`](deformations.md#mqtools.QuiverDeformer).

##### Returns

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
### 3.6 `expand_batch`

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

`expand_batch` is the worker routine for multiprocessing: it expands a batch of `(quiver, tunnel_depth, ancestor_id, path_str)` states at fixed $\dim_{\mathbb{H}}\mathcal{M}_H$ and returns `"star"` and `"tunnel"` transition records for [`run_bfs_pipeline`](#mqtools.run_bfs_pipeline).

##### Parameters

- **`batch_data`** (`tuple`): 4-tuple `(quiver_list, n_val, hb_val, max_depth)` or 5-tuple `(quiver_list, n_val, hb_val, max_depth, deform_opts)`, where `deform_opts` provides keyword options for `QuiverDeformer.find_subtractions`.

##### Returns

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
### 3.7 `run_bfs_pipeline`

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

`run_bfs_pipeline` drives an out-of-core breadth-first search for quiver deformations by combining [`DiskQueue`](#mqtools.DiskQueue) layer rotation with [`expand_batch`](#mqtools.expand_batch), running in-process for a single worker or over a parallel pool when `workers > 1`. We recover all balanced star quivers reachable within the tunnel depth bound.

##### Parameters

- **`seeds`** (`list[Quiver]`): Non-empty list of seed quivers sharing a common Higgs branch dimension.
- **`hb`** (`int | None`, default `None`): Target Higgs branch dimension (`seeds[0].dim_hb` when `None`).
- **`max_tunnel_depth`** (`int`, default `1`): Maximum consecutive non-star intermediate steps (`0` for star-to-star moves only).
- **`batch_size`** (`int`, default `32`): Number of states processed per `expand_batch` call.
- **`workers`** (`int`, default `1`): Parallel worker count (`1` runs in-process without pool overhead).
- **`executor`** (`str`, default `"auto"`): Pool mode when `workers > 1` (`"auto"`, `"process"`, or `"thread"`).
- **`directory`** (`str | None`, default `None`): Directory for `DiskQueue` files.
- **`output_file`** (`str | None`, default `None`): Destination path where the resulting `DatabaseGraph` is saved.
- **`rank_limit`**, **`algebra`**, **`include_affine`**, **`fi_only`**: Deformation template options.

##### Returns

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
### 3.8 `save_database_graph`

```python
mqtools.save_database_graph(
    graph: nx.DiGraph,
    filename: str,
) -> str
```

`save_database_graph` writes a `networkx.DiGraph` or [`DatabaseGraph`](#mqtools.DatabaseGraph) to `filename` in node-link JSON format, writing first to a temporary file stamped with the process ID before an atomic `os.replace`.

##### Parameters

- **`graph`** (`nx.DiGraph`): Directed transition graph to save.
- **`filename`** (`str`): Target JSON path on disk.

##### Returns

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
### 3.9 `load_database_graph`

```python
mqtools.load_database_graph(
    filename: str | os.PathLike[str] | None = None,
) -> DatabaseGraph
```

`load_database_graph` loads a [`DatabaseGraph`](#mqtools.DatabaseGraph) from a `.json` or `.mqdb` file (or `.pkl` archive) on disk, returning an empty `DatabaseGraph` whenever `filename` is `None` or not yet present.

##### Parameters

- **`filename`** (`str | os.PathLike[str] | None`, default `None`): Source file path on disk.

##### Returns

- **[`DatabaseGraph`](#mqtools.DatabaseGraph)**: Loaded directed transition graph.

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
### 3.10 `load_visited_ids`

```python
mqtools.load_visited_ids(
    filename: str,
) -> set[str]
```

`load_visited_ids` reads only the node `"id"` strings from a graph file in node-link JSON format without instantiating `networkx.DiGraph` or [`Quiver`](quiver.md#mqtools.Quiver) objects, returning `set()` if `filename` is missing or malformed.

##### Parameters

- **`filename`** (`str`): Path to a JSON node-link graph file on disk.

##### Returns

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
