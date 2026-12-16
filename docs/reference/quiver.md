# Reference: Quiver Class

In this reference, we document `mqtools.Quiver`, the central class representing $3\text{d}\ \mathcal{N}=4$ magnetic quivers $Q = (V, E, H)$ with unitary, special-unitary, orthosymplectic, or exceptional gauge and flavor groups. Here, $V$ and $E$ denote vertices and two-node channels. Multi-node couplings reside in $H$, while factory constructors assemble finite or affine Dynkin diagrams together with Gaiotto--Witten linear chains $T_\rho^\sigma[G]$ and Sicilian star-shaped quivers from partition data. We track node excesses $e_v$ and moduli dimensions automatically. Since catalog deduplication and discrete gauging rely on graph symmetries, every quiver also provides Weisfeiler--Lehman isomorphism digests together with the subgroup lattice of its vertex automorphism group $\mathrm{Aut}(Q)$. Monopole and Molien--Weyl solvers return [`SeriesResult`](series_result.md#mqtools.SeriesResult) expansions. Elementary Kraft--Procesi subtractions and Fayet--Iliopoulos flows then populate [`HasseDiagram`](diagrams.md#mqtools.HasseDiagram) and [`DeformerDiagram`](diagrams.md#mqtools.DeformerDiagram) stratifications. Foundational node and database classes are covered in [Core Quivers, Topology & Export](core.md), whereas specialized series and nilpotent-orbit routines appear in [Hilbert Series, Plethystics & Integration](hilbert_series.md) and [Nilpotent Orbits & $T_\rho^\sigma[G]$](nilpotent_orbits.md).

---

## 1. Constructor & Graph Properties

<a id="quiver"></a><a id="mqtools.Quiver"></a>

### 1.1 `Quiver`

```python
class mqtools.Quiver(
    node_list: list[QuiverNode | int | str | dict] | dict[str, Any] | str,
    edges_list: list[tuple[int, int] | tuple[int, int, int | tuple] | Any] | None = None,
    strict: bool = False,
    graph_type: str = "A",
    hyperedges: Sequence[Any] | None = None,
    hs_kwargs: dict[str, Any] | None = None,
    free_hypers: int = 0,
)
```

`Quiver` represents an interacting or free-singlet-dressed $3\text{d}\ \mathcal{N}=4$ magnetic quiver and inherits its multigraph storage from [`CoreQuiver`](core.md#mqtools.CoreQuiver). Upon initialization, vertex specifications in string or dictionary form are parsed into `QuiverNode` instances inside a `networkx.Graph`. At the same time, the constructor computes local Gaiotto--Witten excesses and decomposes the quiver into connected clusters. For a unitary gauge vertex $v \in V_{\text{gauge}}$ of rank $N_v$ with simply-laced bonds and without self-loops or hyperedges, the excess and the quaternionic dimensions of the moduli space read

$$
e_v = \sum_{u \sim v} w_{uv} N_u - 2 N_v \, , \qquad \dim_{\mathbb{H}}\mathcal{M}_C(Q) = \sum_{v \in V_{\text{gauge}}} \mathrm{rk}(\mathfrak{g}_v) - n_{\text{decouple}} \, , \qquad \dim_{\mathbb{H}}\mathcal{M}_H(Q) = n_H - n_V + n_{\text{decouple}} + h_{\text{free}} \, ,
$$

where $w_{uv}$ denotes the edge multiplicity of bifundamental matter and $n_{\text{decouple}} \in \mathbb{Z}_{\ge 0}$ is the dimension $k$ of the central $\mathrm{U}(1)^k$ matter kernel on unitary nodes. Here, $h_{\text{free}} \ge 0$ counts accompanying gauge-singlet free hypermultiplets.

##### Parameters

- **`node_list`** (`list[QuiverNode | int | str | dict] | dict[str, Any] | str`): Sequence of vertex entries (integers $N$ become gauge $\mathrm{U}(N)$ nodes, strings such as `"[SO(8)]"` or `"USp(4)"` are parsed by `QuiverNode.from_str`), a quiver dictionary `{"nodes": [...], "edges": [...]}`, or a linear quiver string such as `"(1)-(2)-(3)-[4]"` when `edges_list` is `None`.
- **`edges_list`** (`list[tuple] | None`, default `None`): Sequence of two-node edges `(u, v)` or `(u, v, weight)` (including non-simply-laced charge tuples `(mult, q_u, q_v)` and self-loops `(u, u, weight)`) or multi-node hyperedge tuples.
- **`strict`** (`bool`, default `False`): If `True`, raises a `ValueError` during initialization when any gauge node is underbalanced ($e_v < 0$).
- **`graph_type`** (`str`, default `"A"`): Quiver family tag (`"A"` for unitary or special-unitary, `"OS"` for orthosymplectic).
- **`hyperedges`** (`Sequence[Any] | None`, default `None`): Sequence of multi-node hypermultiplet or half-hypermultiplet hyperedge entries.
- **`hs_kwargs`** (`dict[str, Any] | None`, default `None`): Default options inherited by `hilbert_series`, `coulomb_hs`, `higgs_hs`, and `wreathed_hs` unless overridden at call time (when `node_list` is a dictionary, `"coulomb_hs_kwargs"` is also accepted for compatibility).
- **`free_hypers`** (`int`, default `0`): Non-negative count $h_{\text{free}}$ of decoupled gauge-singlet free hypermultiplets accompanying the theory.

##### Raises

- **`TypeError`**: If an entry of `node_list` cannot be converted into a `QuiverNode`.
- **`ValueError`**: Raised when `free_hypers < 0` or `node_list` contains a malformed quiver string (and when `strict=True` encounters an underbalanced vertex with $e_v < 0$).

```python
import mqtools as mq

q = mq.Quiver([1, 2, 3, "[4]"], [(0, 1), (1, 2), (2, 3)])
print(repr(q))
```

```text
Quiver(nodes=[0:U(1), 1:U(2), 2:U(3), 3:[U(4)]], edges=[0-1, 1-2, 2-3], dim_cb=6, dim_hb=6, balance='Good')
```

---

### 1.2 Graph & Physical Properties

| Property | Type | Description |
| :--- | :--- | :--- |
| `n` | `int` | Total number of vertices $\lvert V(Q)\rvert$ (gauge plus flavor) in the quiver. |
| `nodes` | `list[QuiverNode]` | Ordered list of `QuiverNode` instances sorted by ascending graph vertex index. |
| `nodes_data` | `list[QuiverNode]` | Compatibility synonym for `nodes` returning `QuiverNode` objects in vertex order. |
| `ranks` | `dict[int, int]` | Mapping `{node_id: rank}` from vertex index to Cartan rank $r_v$. |
| `N_dict` | `dict[int, int]` | Mapping `{node_id: N}` from vertex index to minimal defining dimension $N_v$. |
| `gauge_nodes` | `dict[int, QuiverNode]` | Sub-mapping `{node_id: QuiverNode}` restricted to dynamical gauge vertices. |
| `flavor_nodes` | `dict[int, QuiverNode]` | Sub-mapping `{node_id: QuiverNode}` restricted to background flavor vertices. |
| `edges` | `EdgeList` | Callable `EdgeList` of ordered `(u, v, weight)` triples and hyperedge tuples. |
| `hyperedges` | `list[dict[str, Any]]` | Normalized multi-node hyperedge dictionaries (`nodes`, `multiplicity`, `charges`, `matter`, `reps`). |
| `free_hypers` | `int` | Read/write count $h_{\text{free}} \ge 0$ of decoupled gauge-singlet free hypermultiplets. |
| `hs_kwargs` | `dict[str, Any]` | Read/write dictionary of default options forwarded to Hilbert-series routines. |
| `status` / `classification` | `str` | Gaiotto--Witten balance classification (`'Good'`, `'Ugly'`, or `'Bad'`). |
| `is_good` / `is_ugly` / `is_bad` | `bool` | Boolean predicates testing whether `status` equals `'Good'`, `'Ugly'`, or `'Bad'`. |
| `excess` / `balances` | `dict[int, int \| float]` | Mapping `{gauge_node_id: e_v}` of excess numbers on all gauge vertices. |
| `ncc` | `int` | Number of connected components of the quiver (merging components bridged by hyperedges). |
| `dim_cb` / `coulomb_dim` | `int` | Quaternionic Coulomb-branch dimension $\dim_{\mathbb{H}}\mathcal{M}_C(Q)$ (`dim_cb` is also callable as `q.dim_cb()`). |
| `dim_hb` / `higgs_dim` | `int \| None` | Quaternionic Higgs-branch dimension $\dim_{\mathbb{H}}\mathcal{M}_H(Q)$, or `None` when undefined (`dim_hb` is also callable when integer-valued). |
| `generating_partitions` | `list[list[int]]` | Generating partitions $\rho^{(a)}$ recovered along each leg of a star-shaped quiver. |
| `symmetries` | `SymmetryGroup` | Full vertex automorphism group $\mathrm{Aut}(Q)$ in disjoint cycle notation. |
| `subgroups` | `SubgroupList` | Closed subgroups $H \subseteq \mathrm{Aut}(Q)$ ordered by group cardinality $\lvert H\rvert$. |

```python
import mqtools as mq

q = mq.Quiver.affine("D4")
print("n:", q.n, "ranks:", q.ranks, "status:", q.status, "good:", q.is_good)
print(
    "CB/HB:",
    (int(q.dim_cb), int(q.dim_hb)),
    "Aut:",
    q.symmetries.name,
    "subgroups:",
    len(q.subgroups),
)
```

```text
n: 5 ranks: {0: 1, 1: 1, 2: 2, 3: 1, 4: 1} status: Good good: True
CB/HB: (5, 1) Aut: S4 subgroups: 30
```

---

## 2. Factory Classmethods

<a id="mqtools.Quiver.from_string"></a>

### 2.1 `Quiver.from_string`

```python
Quiver.from_string(
    spec: str,
    strict: bool = False,
    graph_type: str = "A",
    *,
    hyperedges: Sequence[Any] | None = None,
    hs_kwargs: dict[str, Any] | None = None,
    free_hypers: int = 0,
) -> Quiver
```

We parse quiver specifications in ASCII form with `Quiver.from_string`. Classical or exceptional vertices (including Spin and Pin global forms) combine with unitary chains, flavor brackets such as `(2)([3])`, and self-loop tags for rank-2 tensors like `@adj` together with connectors encoding non-simply-laced root lengths. Trailing free-hypermultiplet suffixes accumulate into `free_hypers`.

```python
import mqtools as mq

q = mq.Quiver.from_string("[SO(6)]-(USp(4))-(SO(4))-(USp(2))-(SO(2))")
print(q.n, q.status, (int(q.dim_cb), int(q.dim_hb)))
```

```text
5 Good (6, 6)
```

---

<a id="mqtools.Quiver.from_dynkin"></a>

### 2.2 `Quiver.from_dynkin`

```python
Quiver.from_dynkin(
    algebra: str,
    affine: bool = False,
    k: int = 1,
    *,
    n: int | None = None,
    unit_ranks: bool = False,
) -> Quiver
```

Given a Cartan--Killing or Lie group label, `Quiver.from_dynkin` builds the finite (`affine=False`) or untwisted affine (`affine=True`) Dynkin quiver with ranks multiplied by $k \ge 1$ (or uniform rank $k$ when `unit_ranks=True`). At $k = 1$, $\mathcal{M}_C(\mathfrak{g}^{(1)}) = \overline{\mathcal{O}}_{\min}(\mathfrak{g})$ has quaternionic dimension $h^\vee(\mathfrak{g}) - 1$.

```python
import mqtools as mq

q_aff = mq.Quiver.from_dynkin("E6", affine=True)
q_fin = mq.Quiver.from_dynkin("E6", unit_ranks=True)
print(
    "E6^(1) dim_cb:", int(q_aff.dim_cb), "| finite E6 unit ranks:", q_fin.ranks
)
```

```text
E6^(1) dim_cb: 11 | finite E6 unit ranks: {0: 1, 1: 1, 2: 1, 3: 1, 4: 1, 5: 1}
```

---

<a id="mqtools.Quiver.from_adjacency"></a>

### 2.3 `Quiver.from_adjacency`

```python
Quiver.from_adjacency(
    adj_matrix: Any,
    nodes: list[QuiverNode | int | str | dict[str, Any]],
    strict: bool = False,
    graph_type: str = "A",
    *,
    hyperedges: Sequence[Any] | None = None,
    hs_kwargs: dict[str, Any] | None = None,
    free_hypers: int = 0,
) -> Quiver
```

From a square two-dimensional `adj_matrix` (encoding absent bonds by zero or infinity, integer multiplicities, or directed abelian charge pairs $(q_u, q_v)$) and a matching `nodes` list, `Quiver.from_adjacency` initializes the multigraph quiver.

```python
import mqtools as mq

adj = [[0, 1, 1], [1, 0, 1], [1, 1, 0]]
q = mq.Quiver.from_adjacency(adj, [1, 1, 1])
print(q.edges, "dim_cb:", int(q.dim_cb), "dim_hb:", int(q.dim_hb))
```

```text
[(0, 1, 1), (0, 2, 1), (1, 2, 1)] dim_cb: 2 dim_hb: 1
```

---

<a id="mqtools.Quiver.from_dict"></a>

### 2.4 `Quiver.from_dict`

```python
Quiver.from_dict(
    data: dict[str, Any],
    **kwargs: Any,
) -> Quiver
```

We reconstruct a quiver from a JSON-compatible `"nodes"` and `"edges"` dictionary with `Quiver.from_dict`.

```python
import mqtools as mq

payload = {"nodes": ["U(1)", "U(2)", "[U(3)]"], "edges": [[0, 1, 1], [1, 2, 1]]}
q = mq.Quiver.from_dict(payload)
print(repr(q))
```

```text
Quiver(nodes=[0:U(1), 1:U(2), 2:[U(3)]], edges=[0-1, 1-2], dim_cb=3, dim_hb=3, balance='Good')
```

---

<a id="mqtools.Quiver.linear"></a>

### 2.5 `Quiver.linear`

```python
Quiver.linear(
    nodes: list[int | str | QuiverNode | dict],
    flavors: dict[int, int | str | QuiverNode | list] | None = None,
    edges: list[int | tuple[int, int]] | None = None,
    strict: bool = False,
    graph_type: str = "A",
    *,
    hyperedges: Sequence[Any] | None = None,
    hs_kwargs: dict[str, Any] | None = None,
    free_hypers: int = 0,
) -> Quiver
```

`Quiver.linear` links a sequential `nodes` spine using the bond multiplicities in `edges` (requiring one entry per adjacent vertex pair) and attaches framing nodes at the zero-based positions in `flavors`. Flavor positions out of range or mismatched bond counts raise a `ValueError`.

```python
import mqtools as mq

q = mq.Quiver.linear([1, 2, 3], flavors={2: 4})
print(repr(q))
```

```text
Quiver(nodes=[0:U(1), 1:U(2), 2:U(3), 3:[U(4)]], edges=[0-1, 1-2, 2-3], dim_cb=6, dim_hb=6, balance='Good')
```

---

<a id="mqtools.Quiver.star"></a>

### 2.6 `Quiver.star`

```python
Quiver.star(
    center: int | str | QuiverNode | dict,
    legs: list[list[int | str | QuiverNode | dict]],
    strict: bool = False,
    graph_type: str = "A",
    *,
    hyperedges: Sequence[Any] | None = None,
    hs_kwargs: dict[str, Any] | None = None,
    free_hypers: int = 0,
) -> Quiver
```

`Quiver.star` places `center` at vertex index $0$ and attaches each outward chain in `legs` with single bifundamental bonds.

```python
import mqtools as mq

q = mq.Quiver.star(3, [[2, 1], [2, 1], [2, 1]])
print("n:", q.n, "legs:", q.get_legs_lengths(), "dim_cb:", int(q.dim_cb))
```

```text
n: 7 legs: [2, 2, 2] dim_cb: 11
```

---

<a id="mqtools.Quiver.affine"></a>

### 2.7 `Quiver.affine`

```python
Quiver.affine(
    label: str,
    rank_or_scale: int = 1,
    scale: int | None = None,
    *,
    k: int | None = None,
) -> Quiver
```

We construct the affine Dynkin quiver $k \cdot \mathfrak{g}^{(1)}$ with node ranks $N_i = k a_i^\vee$ through `Quiver.affine`, accepting either a Cartan--Killing string such as `"D4"` or a series letter and rank passed separately. Unrecognized labels or scale factors $k \le 0$ raise a `ValueError`.

```python
import mqtools as mq

q = mq.Quiver.affine("E7", scale=2)
print(
    "n:", q.n, "dim_cb:", int(q.dim_cb), "scaled_affine:", q.is_scaled_affine()
)
```

```text
n: 8 dim_cb: 35 scaled_affine: True
```

---

<a id="mqtools.Quiver.t_rho_sigma"></a>

### 2.8 `Quiver.t_rho_sigma`

```python
Quiver.t_rho_sigma(
    rho: list[int] | int | None = None,
    sigma: list[int] | None = None,
    algebra: str = "SU",
    n: int | None = None,
    framed: bool = True,
    *,
    ortho_global_form: str | Sequence[str | None] | Mapping[int, str | None] | None = None,
    flavor_global_form: str | Sequence[str | None] | Mapping[int, str | None] | None = None,
) -> Quiver
```

We construct the $3\text{d}\ \mathcal{N}=4$ Gaiotto--Witten linear quiver $T_\rho^\sigma[G]$ for any classical group $G$ with `Quiver.t_rho_sigma`. Here, $\rho$ and $\sigma$ denote the electric and magnetic partitions. When $\sigma$ is omitted, the constructor defaults to the trivial partition $[1^N]$ (or its classical $B/C/D$ counterpart) so that the full $T_\rho[G]$ tail with maximal flavor symmetry is obtained. On type-$A$ theories, the Coulomb branch $\mathcal{M}_C$ realizes the intersection $\mathcal{S}_{\sigma^T} \cap \overline{\mathcal{O}}_{\rho}$ or its mirror Slodowy slice inside $\mathfrak{sl}_N$, whereas orthosymplectic families alternate $\mathrm{SO}$ and $\mathrm{USp}$ gauge nodes subject to Barbasch--Vogan $B/C/D$-partition rules. Global orthogonal forms on dynamical and framing vertices can be selected independently. Setting `framed=False` unframes unitary chains by absorbing all flavor nodes into one $\mathrm{U}(1)$ vertex under Crawley--Boevey addition. Note that node ranks and defining dimensions should be read from `.ranks` and `.N_dict` on the returned quiver rather than the deprecated tuple helpers at module level.

```python
import mqtools as mq

q = mq.Quiver.t_rho_sigma([2, 1, 1], [2, 2], algebra="SU")
print(repr(q))
```

```text
Quiver(nodes=[0:U(1), 1:[U(2)]], edges=[0-1], dim_cb=1, dim_hb=1, balance='Good')
```

---

<a id="mqtools.Quiver.t_su"></a>

### 2.9 `Quiver.t_su`

```python
Quiver.t_su(
    rho: list[int] | int,
    sigma: list[int] | None = None,
    _sigma: list[int] | None = None,
    *,
    n: int | None = None,
) -> Quiver
```

For $G = \mathrm{SU}(N)$, `Quiver.t_su` builds the linear chain $T_\rho^\sigma[\mathrm{SU}(N)]$ of unitary nodes whose Coulomb and Higgs branches realize the Slodowy slice $\mathcal{S}_\rho \cap \overline{\mathcal{O}}_{\sigma^T}$ and its symplectic dual in $\mathfrak{sl}_N$.

```python
import mqtools as mq

q = mq.Quiver.t_su([2, 2], [1, 1, 1, 1])
print(repr(q))
```

```text
Quiver(nodes=[0:U(2), 1:[U(4)]], edges=[0-1], dim_cb=2, dim_hb=4, balance='Good')
```

---

<a id="mqtools.Quiver.t_so_even"></a>

### 2.10 `Quiver.t_so_even`

```python
Quiver.t_so_even(
    rho: list[int] | int,
    sigma: list[int] | None = None,
    _sigma: list[int] | None = None,
    *,
    n: int | None = None,
    ortho_global_form: str | Sequence[str | None] | Mapping[int, str | None] | None = None,
    flavor_global_form: str | Sequence[str | None] | Mapping[int, str | None] | None = None,
) -> Quiver
```

`Quiver.t_so_even` returns the orthosymplectic chain of alternating $\mathrm{SO}/\mathrm{USp}$ nodes for $T_\rho^\sigma[\mathrm{SO}(2n)]$ from an even integer $2n$ or $D$-partitions $(\rho, \sigma)$.

```python
import mqtools as mq

q = mq.Quiver.t_so_even(6)
print(repr(q))
```

```text
Quiver(nodes=[0:SO(2), 1:USp(2), 2:SO(4), 3:USp(4), 4:[SO(6)]], edges=[0-1, 1-2, 2-3, 3-4], dim_cb=6, dim_hb=6, balance='Good')
```

---

<a id="mqtools.Quiver.t_usp"></a>

### 2.11 `Quiver.t_usp`

```python
Quiver.t_usp(
    rho: list[int] | int,
    sigma: list[int] | None = None,
    _sigma: list[int] | None = None,
    *,
    n: int | None = None,
    ortho_global_form: str | Sequence[str | None] | Mapping[int, str | None] | None = None,
    flavor_global_form: str | Sequence[str | None] | Mapping[int, str | None] | None = None,
) -> Quiver
```

Given a $B$-partition `rho` of $2n + 1$ (or the even integer $2n$ for $T[\mathrm{USp}(2n)]$) together with an optional $C$-partition `sigma` of $2n$, `Quiver.t_usp` assembles the orthosymplectic magnetic quiver for $T_\rho^\sigma[\mathrm{USp}(2n)]$.

```python
import mqtools as mq

q = mq.Quiver.t_usp(4)
print(repr(q))
```

```text
Quiver(nodes=[0:SO(2), 1:USp(2), 2:SO(4), 3:[USp(4)]], edges=[0-1, 1-2, 2-3], dim_cb=4, dim_hb=4, balance='Good')
```

---

<a id="mqtools.Quiver.t_so_odd"></a>

### 2.12 `Quiver.t_so_odd`

```python
Quiver.t_so_odd(
    rho: list[int] | int,
    sigma: list[int] | None = None,
    _sigma: list[int] | None = None,
    *,
    n: int | None = None,
    ortho_global_form: str | Sequence[str | None] | Mapping[int, str | None] | None = None,
    flavor_global_form: str | Sequence[str | None] | Mapping[int, str | None] | None = None,
) -> Quiver
```

We build $T_\rho^\sigma[\mathrm{SO}(2n + 1)]$ with `Quiver.t_so_odd` from a $C$-partition `rho` of $2n$ (or integer $2n + 1$).

```python
import mqtools as mq

q = mq.Quiver.t_so_odd(5)
print([nd.label for nd in q.nodes], "dims:", (int(q.dim_cb), int(q.dim_hb)))
```

```text
['SO(1)', 'USp(2)', 'SO(3)', 'USp(4)', '[SO(5)]'] dims: (4, 4)
```

---

<a id="mqtools.Quiver.t_usp_prime"></a>

### 2.13 `Quiver.t_usp_prime`

```python
Quiver.t_usp_prime(
    rho: list[int] | int,
    sigma: list[int] | None = None,
    _sigma: list[int] | None = None,
    *,
    n: int | None = None,
    ortho_global_form: str | Sequence[str | None] | Mapping[int, str | None] | None = None,
    flavor_global_form: str | Sequence[str | None] | Mapping[int, str | None] | None = None,
) -> Quiver
```

Under $S$-duality of twisted symplectic boundary conditions, `Quiver.t_usp_prime` constructs the orthosymplectic quiver for $T_\rho^\sigma[\mathrm{USp}'(2n)]$ from a pair of $C$-partitions `rho` and `sigma` of $2n$ (or the even rank $2n$ itself).

```python
import mqtools as mq

q = mq.Quiver.t_usp_prime(4)
print([nd.label for nd in q.nodes], "dims:", (int(q.dim_cb), int(q.dim_hb)))
```

```text
['SO(3)', 'USp(2)', 'SO(5)', '[USp(4)]'] dims: (4, 2)
```

---

<a id="mqtools.Quiver.star_quiver"></a>

### 2.14 `Quiver.star_quiver`

```python
Quiver.star_quiver(
    partitions: Sequence[Sequence[int] | Quiver] | Quiver,
    central_node_type: str = "U",
    *,
    algebra: str | None = None,
    ortho_global_form: str | Sequence[str | None] | Mapping[int, str | None] | None = None,
    flavor_global_form: str | Sequence[str | None] | Mapping[int, str | None] | None = None,
    central_global_form: str | None = None,
    central_discrete_theta: str | int | bool | None = None,
) -> Quiver
```

`Quiver.star_quiver` gauges the common flavor symmetry of a sequence of $T_{\rho^{(a)}}[G]$ tails to form a star-shaped magnetic quiver of Sicilian type. In the case of three maximal $\mathrm{SU}(3)$ punctures $\rho^{(1)} = \rho^{(2)} = \rho^{(3)} = [1^3]$, the $3\text{d}$ mirror Coulomb branch reproduces the Higgs branch $\overline{\mathcal{O}}_{\min}(E_6)$ of the rank-1 $E_6$ Minahan--Nemeschansky theory with quaternionic dimension $11$.

```python
import mqtools as mq

q = mq.Quiver.star_quiver([[1, 1, 1], [1, 1, 1], [1, 1, 1]])
print(
    "n:",
    q.n,
    "dim_cb:",
    int(q.dim_cb),
    "dim_hb:",
    int(q.dim_hb),
    "status:",
    q.status,
)
```

```text
n: 7 dim_cb: 11 dim_hb: 1 status: Good
```

---

## 3. Graph Mutation & Framing Operations

<a id="mqtools.Quiver.add_node"></a>

### 3.1 `Quiver.add_node`

```python
Quiver.add_node(
    node_spec: QuiverNode | int | str | dict[str, Any],
) -> int
```

`Quiver.add_node` appends a new gauge or flavor vertex at the next integer index and refreshes `.excess` and `.ncc`.

```python
import mqtools as mq

q = mq.Quiver("(1)-[2]")
nid = q.add_node("[U(1)]")
q.add_edge(0, nid)
print("new id:", nid, "nodes:", [nd.label for nd in q.nodes], "excess:", q.excess)
```

```text
new id: 2 nodes: ['U(1)', '[U(2)]', '[U(1)]'] excess: {0: 1}
```

---

<a id="mqtools.Quiver.remove_node"></a>

### 3.2 `Quiver.remove_node`

```python
Quiver.remove_node(
    node_id: int,
    *,
    reindex: bool = True,
    inplace: bool = True,
) -> Quiver
```

When `node_id` is deleted through `Quiver.remove_node` (in place by default, or on a copy if `inplace=False`), all incident bonds and multi-node hyperedges are stripped before the surviving vertices are relabeled to $0, \dots, n - 1$ (unless `reindex=False`) and node excesses are recomputed.

```python
import mqtools as mq

q = mq.Quiver("(1)-(2)-[3]")
q.remove_node(0)
print("nodes:", [nd.label for nd in q.nodes], "edges:", q.edges, "excess:", q.excess)
```

```text
nodes: ['U(2)', '[U(3)]'] edges: [(0, 1, 1)] excess: {0: -1}
```

---

<a id="mqtools.Quiver.add_edge"></a>

### 3.3 `Quiver.add_edge`

```python
Quiver.add_edge(
    u_or_spec: Any,
    v_or_mult: Any = None,
    weight: Any = 1,
    *,
    charges: Sequence[int] | None = None,
    matter: str | None = None,
    reps: Sequence[str | None] | None = None,
) -> Quiver
```

`Quiver.add_edge` inserts or merges a two-node bond, self-loop, or multi-node hyperedge in place and refreshes `.excess`.

```python
import mqtools as mq

q = mq.Quiver([1, 2, "[3]"], [(0, 1)])
q.add_edge(1, 2, weight=1)
print(q.edges, "excess:", q.excess)
```

```text
[(0, 1, 1), (1, 2, 1)] excess: {0: 0, 1: 0}
```

---

<a id="mqtools.Quiver.add_hyperedge"></a>

### 3.4 `Quiver.add_hyperedge`

```python
Quiver.add_hyperedge(
    nodes: Sequence[int] | dict[str, Any],
    multiplicity: int = 1,
    charges: Sequence[int] | None = None,
    matter: str = "full",
    reps: Sequence[str | None] | None = None,
    kind: str | None = None,
) -> Quiver
```

To couple three or more gauge and flavor factors, `Quiver.add_hyperedge` attaches `multiplicity` copies of a full hypermultiplet (`matter="full"`) or a pseudoreal half-hypermultiplet (`matter="half"`, verified against the Frobenius--Schur product $\prod_a \mathrm{FS}(R_a) = -1$) on `nodes` and updates the connected clusters.

```python
import mqtools as mq

q = mq.Quiver(["USp(2)", "USp(2)", "[USp(4)]"])
q.add_hyperedge([0, 1, 2], matter="half")
print(
    q.hyperedges[0]["nodes"],
    q.hyperedges[0]["matter"],
    "dim_hb:",
    int(q.dim_hb),
)
```

```text
(0, 1, 2) half dim_hb: 2
```

---

<a id="mqtools.Quiver.add_matter"></a>

### 3.5 `Quiver.add_matter`

```python
Quiver.add_matter(
    node: int,
    rep: str = "adjoint",
    count: int = 1,
    *,
    charge: int = 1,
    traceless: bool = False,
    flavor_algebra: str = "U",
) -> Quiver
```

`Quiver.add_matter` attaches `count` hypermultiplets in representation `rep` (such as adjoint, rank-2 tensor, or fundamental matter) with the abelian charge `charge` to a dynamical gauge vertex `node` of the quiver. Rank-2 tensor and determinant channels become self-loops. Fundamental or antifundamental matter, on the other hand, appends a framing vertex whose dimension matches the flavor multiplicity.

```python
import mqtools as mq

q = mq.Quiver(["U(2)", "[U(2)]"], [(0, 1)])
q.add_matter(0, rep="adjoint", count=1)
print(
    "edges:",
    q.edges,
    "status:",
    q.status,
    "dims:",
    (int(q.dim_cb), int(q.dim_hb)),
)
```

```text
edges: [(0, 0, (1, 1, 'adjoint')), (0, 1, 1)] status: Good dims: (2, 4)
```

---

<a id="mqtools.Quiver.copy"></a>

### 3.6 `Quiver.copy`

```python
Quiver.copy() -> Quiver
```

We duplicate a quiver together with its node attributes and hyperedges via `Quiver.copy`.

```python
import mqtools as mq

q1 = mq.Quiver("(1)-[2]")
q2 = q1.copy()
q2.free_hypers = 3
print("q1 free_hypers:", q1.free_hypers, "| q2 free_hypers:", q2.free_hypers)
```

```text
q1 free_hypers: 0 | q2 free_hypers: 3
```

---

<a id="mqtools.Quiver.drop_zeros"></a>

### 3.7 `Quiver.drop_zeros`

```python
Quiver.drop_zeros(inplace: bool = True) -> Quiver
```

`Quiver.drop_zeros` prunes every vertex whose defining dimension vanishes (`N == 0`, while preserving rank-$0$ $\mathrm{SO}(1)$ and $\mathrm{O}^+(1)$ vertices with $N = 1$), relabels the remaining vertices to $0, \dots, n - 1$ throughout edges and `hs_kwargs`, and recomputes node excesses.

```python
import mqtools as mq

q = mq.Quiver([0, 1, 2, "[3]"], [(0, 1), (1, 2), (2, 3)])
q.drop_zeros(inplace=True)
print("n:", q.n, "ranks:", q.ranks, "edges:", q.edges)
```

```text
n: 3 ranks: {0: 1, 1: 2, 2: 3} edges: [(0, 1, 1), (1, 2, 1)]
```

---

<a id="mqtools.Quiver.frame"></a>

### 3.8 `Quiver.frame`

```python
Quiver.frame(
    node_ids: int | list[int],
    inplace: bool = False,
) -> Quiver
```

`Quiver.frame` converts one or more dynamical gauge vertices specified by `node_ids` into flavor vertices (`is_flavor=True`), recomputing local Gaiotto--Witten excesses on the returned copy (or in place whenever `inplace=True`). Missing vertex indices raise a `KeyError`.

```python
import mqtools as mq

q_unframed = mq.Quiver.affine("A2")
q_framed = q_unframed.frame(0)
print(
    "gauge:",
    list(q_framed.gauge_nodes),
    "flavor:",
    list(q_framed.flavor_nodes),
    "dim_cb:",
    int(q_framed.dim_cb),
)
```

```text
gauge: [1, 2] flavor: [0] dim_cb: 2
```

---

<a id="mqtools.Quiver.unframe"></a>

### 3.9 `Quiver.unframe`

```python
Quiver.unframe(decouple_node: int | None = None) -> Quiver
```

On a unitary quiver with framing, `Quiver.unframe` absorbs all $\mathrm{U}(F_i)$ framing vertices into one $\mathrm{U}(1)$ gauge vertex under Crawley--Boevey addition with root-length-preserving weights (or gauges the single flavor vertex `decouple_node`). Orthosymplectic or non-unitary quivers with framing raise a `ValueError` when `decouple_node` is `None`.

```python
import mqtools as mq

q_framed = mq.Quiver("(1)-(2)-[3]")
q_unframed = q_framed.unframe()
print(
    "nodes:", [nd.label for nd in q_unframed.nodes], "edges:", q_unframed.edges
)
```

```text
nodes: ['U(1)', 'U(2)', 'U(1)'] edges: [(0, 1, 1), (1, 2, 3)]
```

---

<a id="mqtools.Quiver.reset_rebalancing"></a>

### 3.10 `Quiver.reset_rebalancing`

```python
Quiver.reset_rebalancing(inplace: bool = False) -> Quiver
```

After an FI deformation, `Quiver.reset_rebalancing` clears `is_rebalancing` flags so that inserted $\mathrm{U}(m)$ nodes act as ordinary gauge vertices in later transitions.

```python
import mqtools as mq

q = mq.Quiver.affine("D4", scale=2).deform("A1")
print("before:", [nd.is_rebalancing for nd in q.nodes])
q_clean = q.reset_rebalancing()
print("after:", [nd.is_rebalancing for nd in q_clean.nodes])
```

```text
before: [False, False, False, False, True]
after: [False, False, False, False, False]
```

---

<a id="mqtools.Quiver.interacting_quiver"></a>

### 3.11 `Quiver.interacting_quiver`

```python
Quiver.interacting_quiver() -> Quiver
```

`Quiver.interacting_quiver` copies the quiver with `free_hypers` set to zero, isolating the interacting sector.

```python
import mqtools as mq

q = mq.Quiver("(1)-[2]", free_hypers=4)
q_int = q.interacting_quiver()
print(
    "full dim_hb:",
    int(q.dim_hb),
    "| interacting dim_hb:",
    int(q_int.dim_hb),
    "free_hypers:",
    q_int.free_hypers,
)
```

```text
full dim_hb: 5 | interacting dim_hb: 1 free_hypers: 0
```

---

## 4. Balance Checks, Excess & Connectivity

<a id="mqtools.Quiver.classify_quiver"></a>

### 4.1 `Quiver.classify_quiver`

```python
Quiver.classify_quiver() -> str
```

From the local gauge excesses $e_v$ and the conformal dimensions $2\Delta(\mathbf{m})$ of unitary block monopoles, `Quiver.classify_quiver` determines whether the theory is `"Good"`, `"Ugly"`, or `"Bad"` (see [`classify_quiver`](core.md#mqtools.classify_quiver)).

```python
import mqtools as mq

for spec in ["(1)-[2]", "(1)-[1]", "(2)-[2]"]:
    print(spec, "->", mq.Quiver(spec).classify_quiver())
```

```text
(1)-[2] -> Good
(1)-[1] -> Ugly
(2)-[2] -> Bad
```

---

<a id="mqtools.Quiver.compute_excess"></a>

### 4.2 `Quiver.compute_excess`

```python
Quiver.compute_excess() -> dict[int, int | float]
```

We recompute `node.excess_number` on all dynamical vertices with `Quiver.compute_excess`, returning `{gauge_node_id: e_v}`.

```python
import mqtools as mq

q = mq.Quiver("(1)-(2)-[4]")
print(q.compute_excess())
```

```text
{0: 0, 1: 1}
```

---

<a id="mqtools.Quiver.get_node_excess"></a>

### 4.3 `Quiver.get_node_excess`

```python
Quiver.get_node_excess(node_idx: int) -> int | float | None
```

For a single vertex index `node_idx`, `Quiver.get_node_excess` returns the local Gaiotto--Witten excess $e_v$ on a dynamical gauge node and `None` on a background flavor node.

```python
import mqtools as mq

q = mq.Quiver("(1)-(2)-[4]")
print("node 1:", q.get_node_excess(1), "| flavor node 2:", q.get_node_excess(2))
```

```text
node 1: 1 | flavor node 2: None
```

---

<a id="mqtools.Quiver.validate_excess"></a>

### 4.4 `Quiver.validate_excess`

```python
Quiver.validate_excess(strict: bool = False) -> bool
```

`Quiver.validate_excess` tests whether $e_v \ge 0$ holds on every dynamical vertex of the quiver. Passing `strict=True` raises a `ValueError` whenever underbalanced vertices exist.

```python
import mqtools as mq

q_bad = mq.Quiver("(2)-[3]")
print("valid:", q_bad.validate_excess(), "excess:", q_bad.excess)
```

```text
valid: False excess: {0: -1}
```

---

<a id="mqtools.Quiver.compute_connection"></a>

### 4.5 `Quiver.compute_connection`

```python
Quiver.compute_connection() -> int
```

`Quiver.compute_connection` assigns cluster tags (`"0"`, `"1"`, $\dots$) on `node.cluster` (merging hyperedge-coupled vertices) and updates `.ncc`.

```python
import mqtools as mq

q = mq.Quiver([1, "[2]", 1, "[2]"], [(0, 1), (2, 3)])
print(
    "components:",
    q.compute_connection(),
    "clusters:",
    [nd.cluster for nd in q.nodes],
)
```

```text
components: 2 clusters: ['0', '0', '1', '1']
```

---

<a id="mqtools.Quiver.connected_components"></a>

### 4.6 `Quiver.connected_components`

```python
Quiver.connected_components() -> list[Quiver]
```

When a quiver contains multiple disconnected clusters, `Quiver.connected_components` splits it into separate `Quiver` instances ordered by the smallest vertex index in the parent graph and relabeled from $0$ to $k - 1$.

```python
import mqtools as mq

q = mq.Quiver([1, "[2]", 2, "[4]"], [(0, 1), (2, 3)])
comps = q.connected_components()
print(len(comps), [c.ranks for c in comps])
```

```text
2 [{0: 1, 1: 2}, {0: 2, 1: 4}]
```

---

<a id="mqtools.Quiver.adjacency_matrix"></a>

### 4.7 `Quiver.adjacency_matrix`

```python
Quiver.adjacency_matrix(absent_value: float = 0.0) -> np.ndarray
```

`Quiver.adjacency_matrix` returns the $n \times n$ `float64` NumPy matrix of charge sums $\sum_c m_c q_u^{(c)}$ along directed bonds.

```python
import mqtools as mq

q = mq.Quiver.from_dynkin("B2", affine=False)
print(q.adjacency_matrix().astype(int).tolist())
```

```text
[[0, 1], [2, 0]]
```

---

<a id="mqtools.Quiver.get_adj_matrix"></a>

### 4.8 `Quiver.get_adj_matrix`

```python
Quiver.get_adj_matrix() -> list[list[float]]
```

For graph routines in Python without NumPy arrays, `Quiver.get_adj_matrix` builds an $n \times n$ nested list containing `0.0` along the diagonal and `inf` where off-diagonal bonds are absent.

```python
import mqtools as mq

q = mq.Quiver("(1)-(2)")
print(q.get_adj_matrix())
```

```text
[[0.0, 1.0], [1.0, 0.0]]
```

---

## 5. Star Topology, Dynkin Geometry & Partition Inversion

<a id="mqtools.Quiver.is_star_shaped"></a>

### 5.1 `Quiver.is_star_shaped`

```python
Quiver.is_star_shaped() -> bool
```

`Quiver.is_star_shaped` checks that the quiver is connected and forms a simply-laced tree without hyperedges or free singlets, carrying at most one vertex of degree $\ge 3$.

```python
import mqtools as mq

print(
    "D4^(1):",
    mq.Quiver.affine("D4").is_star_shaped(),
    "| A2^(1):",
    mq.Quiver.affine("A2").is_star_shaped(),
)
```

```text
D4^(1): True | A2^(1): False
```

---

<a id="mqtools.Quiver.find_center_node"></a>

### 5.2 `Quiver.find_center_node`

```python
Quiver.find_center_node() -> int | None
```

On a star-shaped or linear quiver, `Quiver.find_center_node` locates the branching vertex of degree $\ge 3$ (or the vertex of maximal dimension $N_v$ along a chain, returning `None` if multiple branching vertices occur).

```python
import mqtools as mq

q = mq.Quiver.affine("E6")
c = q.find_center_node()
print("center idx:", c, "label:", q[c].label)
```

```text
center idx: 2 label: U(3)
```

---

<a id="mqtools.Quiver.get_legs_lengths"></a>

### 5.3 `Quiver.get_legs_lengths`

```python
Quiver.get_legs_lengths() -> list[int]
```

We obtain the vertex counts along each leg in ascending order outward from the center with `Quiver.get_legs_lengths`.

```python
import mqtools as mq

print("E7^(1) legs:", mq.Quiver.affine("E7").get_legs_lengths())
print(
    "E7 finite legs:",
    mq.Quiver.from_dynkin("E7", affine=False).get_legs_lengths(),
)
```

```text
E7^(1) legs: [1, 3, 3]
E7 finite legs: [1, 2, 3]
```

---

<a id="mqtools.Quiver.is_e_shaped"></a>

### 5.4 `Quiver.is_e_shaped`

```python
Quiver.is_e_shaped(algebra: str) -> bool
```

For $E_6$, $E_7$, or $E_8$, `Quiver.is_e_shaped` tests whether the leg lengths in ascending order reproduce the Dynkin triple $(1, 2, 2)$, $(1, 2, 3)$, or $(1, 2, 4)$ of the finite exceptional algebra, respectively.

```python
import mqtools as mq

q = mq.Quiver.from_dynkin("E8", affine=False)
print("E8:", q.is_e_shaped("E8"), "| E7:", q.is_e_shaped("E7"))
```

```text
E8: True | E7: False
```

---

<a id="mqtools.Quiver.is_scaled_affine"></a>

### 5.5 `Quiver.is_scaled_affine`

```python
Quiver.is_scaled_affine() -> bool
```

`Quiver.is_scaled_affine` checks whether $\gcd_{v \in V}(N_v) > 1$ divides all node ranks down to an affine Dynkin quiver $\mathfrak{g}^{(1)}$.

```python
import mqtools as mq

print("k=1:", mq.Quiver.affine("D4", scale=1).is_scaled_affine())
print("k=3:", mq.Quiver.affine("D4", scale=3).is_scaled_affine())
```

```text
k=1: False
k=3: True
```

---

<a id="mqtools.Quiver.get_generating_partitions"></a>

### 5.6 `Quiver.get_generating_partitions`

```python
Quiver.get_generating_partitions() -> list[list[int]]
```

Along each leg of a unitary or orthosymplectic star-shaped quiver, `Quiver.get_generating_partitions` inverts the rank profile outward from the center to recover the integer partitions $\rho^{(a)}$ defining the $T_{\rho^{(a)}}[G]$ tails.

```python
import mqtools as mq

q = mq.Quiver.star_quiver([[2, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]])
print(q.get_generating_partitions())
```

```text
[[2, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]]
```

---

<a id="mqtools.Quiver.find_cut_vertices"></a>

### 5.7 `Quiver.find_cut_vertices`

```python
Quiver.find_cut_vertices() -> set[int]
```

`Quiver.find_cut_vertices` returns the set of cut vertices in the gauge subgraph augmented by hyperedges.

```python
import mqtools as mq

q = mq.Quiver.affine("D4")
print(sorted(q.find_cut_vertices()))
```

```text
[2]
```

---

<a id="mqtools.Quiver.get_best_cut_vertex"></a>

### 5.8 `Quiver.get_best_cut_vertex`

```python
Quiver.get_best_cut_vertex() -> int | None
```

To accelerate monopole summation on tree-like graphs, `Quiver.get_best_cut_vertex` selects the cut vertex in the gauge subgraph whose removal separates its connected component into the largest number of independent branches (or returns `None` when the gauge subgraph is biconnected).

```python
import mqtools as mq

q = mq.Quiver.affine("E6")
print("best cut vertex:", q.get_best_cut_vertex())
```

```text
best cut vertex: 2
```

---

<a id="mqtools.Quiver.decompose_branches"></a>

### 5.9 `Quiver.decompose_branches`

```python
Quiver.decompose_branches(cut_vertex: int) -> list[set[int]]
```

Around a chosen `cut_vertex`, `Quiver.decompose_branches` splits the connected component into branch vertex-index sets.

```python
import mqtools as mq

q = mq.Quiver.affine("D4")
branches = q.decompose_branches(2)
print(len(branches), [sorted(b) for b in sorted(branches, key=min)])
```

```text
4 [[0, 2], [1, 2], [2, 3], [2, 4]]
```

---

<a id="mqtools.Quiver.group_isomorphic_branches"></a>

### 5.10 `Quiver.group_isomorphic_branches`

```python
Quiver.group_isomorphic_branches(
    branches: list[set[int]],
    cut_vertex: int | None = None,
) -> list[tuple[set[int], list[dict[int, int]]]]
```

Whenever several legs attached to `cut_vertex` are graph-isomorphic, `Quiver.group_isomorphic_branches` collects their node sets into `(representative_branch, mappings)` equivalence classes so that Coulomb-branch factorization computes identical leg dressing factors only once.

```python
import mqtools as mq

q = mq.Quiver.affine("D4")
classes = q.group_isomorphic_branches(q.decompose_branches(2), cut_vertex=2)
print("classes:", len(classes), "copies in class 0:", len(classes[0][1]))
```

```text
classes: 1 copies in class 0: 4
```

---

## 6. Isomorphism, Hashing & Automorphism Groups

<a id="mqtools.Quiver.get_wl_hash"></a>

### 6.1 `Quiver.get_wl_hash`

```python
Quiver.get_wl_hash(
    include_rebalancing: bool = True,
    include_free_hypers: bool = True,
) -> str
```

`Quiver.get_wl_hash` returns the 32-character Weisfeiler--Lehman digest of the quiver in hexadecimal form.

```python
import mqtools as mq

q1 = mq.Quiver([1, 2, "[3]"], [(0, 1), (1, 2)])
q2 = mq.Quiver(["[3]", 2, 1], [(0, 1), (1, 2)])
print(
    "equal hashes:",
    q1.get_wl_hash() == q2.get_wl_hash(),
    "len:",
    len(q1.get_wl_hash()),
)
```

```text
equal hashes: True len: 32
```

---

<a id="mqtools.Quiver.is_isomorphic"></a>

### 6.2 `Quiver.is_isomorphic`

```python
Quiver.is_isomorphic(
    other: Quiver,
    include_rebalancing: bool = True,
    include_free_hypers: bool = True,
) -> bool
```

Using VF2 graph matching on directed multigraphs oriented by charge, `Quiver.is_isomorphic` checks whether `self` and `other` coincide up to a permutation of vertex indices (respecting `include_rebalancing` and `include_free_hypers`).

```python
import mqtools as mq

q1 = mq.Quiver("(1)-(2)-[3]")
q2 = mq.Quiver(["[3]", 2, 1], [(0, 1), (1, 2)])
print(q1.is_isomorphic(q2))
```

```text
True
```

---

<a id="mqtools.Quiver.equals"></a>

### 6.3 `Quiver.equals`

```python
Quiver.equals(
    other: Quiver,
    up_to_isomorphism: bool = True,
) -> bool
```

`Quiver.equals` tests equality either modulo relabeling (`up_to_isomorphism=True`) or by labeled vertex and edge indices.

```python
import mqtools as mq

q1 = mq.Quiver("(1)-(2)-[3]")
q2 = mq.Quiver(["[3]", 2, 1], [(0, 1), (1, 2)])
print(
    "iso:",
    q1.equals(q2, up_to_isomorphism=True),
    "| exact:",
    q1.equals(q2, up_to_isomorphism=False),
)
```

```text
iso: True | exact: False
```

---

<a id="mqtools.Quiver.get_symmetries"></a>

### 6.4 `Quiver.get_symmetries`

```python
Quiver.get_symmetries(
    include_rebalancing: bool = True,
) -> SymmetryGroup
```

From the graph structure, `Quiver.get_symmetries` computes the vertex automorphism group $\mathrm{Aut}(Q)$ as a [`SymmetryGroup`](core.md#mqtools.SymmetryGroup) of permutations in disjoint-cycle notation, ignoring FI rebalancing markers whenever `include_rebalancing=False`.

```python
import mqtools as mq

sym = mq.Quiver.affine("E6").get_symmetries()
print("group:", sym.name, "order:", sym.order, "cycles:", sym.cycle_strings())
```

```text
group: S3 order: 6 cycles: ['id', '(0 4)(1 3)', '(0 4 6)(1 3 5)', '(0 6)(1 5)', '(0 6 4)(1 5 3)', '(3 5)(4 6)']
```

---

<a id="mqtools.Quiver.get_subgroups"></a>

### 6.5 `Quiver.get_subgroups`

```python
Quiver.get_subgroups() -> SubgroupList
```

We enumerate all closed subgroups $H \subseteq \mathrm{Aut}(Q)$ sorted by order with `Quiver.get_subgroups`.

```python
import mqtools as mq

subs = mq.Quiver.affine("E6").get_subgroups()
print("count:", len(subs), "names:", subs.names)
```

```text
count: 6 names: ['1', 'Z2', 'Z2', 'Z2', 'Z3', 'S3']
```

---

<a id="mqtools.Quiver.find_all_subgroups"></a>

### 6.6 `Quiver.find_all_subgroups`

```python
Quiver.find_all_subgroups() -> SubgroupList
```

As a convenience alias for [`Quiver.get_subgroups`](#mqtools.Quiver.get_subgroups), `Quiver.find_all_subgroups` returns the full [`SubgroupList`](core.md#mqtools.SubgroupList) of closed subgroups inside $\mathrm{Aut}(Q)$.

```python
import mqtools as mq

reps = mq.Quiver.affine("D4").find_all_subgroups().representatives()
print(reps.names)
```

```text
['1', 'Z2', 'Z3', 'Z4', 'Z2 x Z2', 'S3', 'D4', 'A4', 'S4']
```

---

## 7. Moduli Space Hilbert Series

<a id="mqtools.Quiver.hilbert_series"></a>

### 7.1 `Quiver.hilbert_series`

```python
Quiver.hilbert_series(
    branch: str = "coulomb",
    order: int | float = 10,
    refined: bool | Sequence[int] | set[int] | None = None,
    *,
    warn: bool = True,
    **kwargs: Any,
) -> Any
```

`Quiver.hilbert_series` computes the truncated Hilbert series up to degree `order` in $t$ on the chosen `branch` (Coulomb, Higgs, wreathed, or `"both"`), inheriting any solver defaults from `self.hs_kwargs`. Here, unrefined and fugacity-refined expansions share one entry point. In $3\text{d}$ SQED with $N_f = 2$, mirror symmetry equates both moduli branches with the Kleinian surface $\mathbb{C}^2 / \mathbb{Z}_2$, giving $\mathrm{HS}(t) = (1 + t)/(1 - t)^2 = 1 + 3t + 5t^2 + \dots$.

```python
import mqtools as mq

q = mq.Quiver("(1)-[2]")
hs_cb, hs_hb = q.hilbert_series(branch="both", order=3)
print("CB:", hs_cb, "| HB:", hs_hb)
```

```text
CB: 1 + 3*t + 5*t**2 + 7*t**3 | HB: 1 + 3*t + 5*t**2 + 7*t**3
```

---

<a id="mqtools.Quiver.coulomb_hs"></a>

### 7.2 `Quiver.coulomb_hs`

```python
Quiver.coulomb_hs(
    order: int | float = 10,
    refined: bool | Sequence[int] | set[int] | None = None,
    *,
    warn: bool = True,
    **kwargs: Any,
) -> Any
```

We compute the Coulomb-branch Hilbert series $\mathrm{HS}[\mathcal{M}_C(Q)](t, \mathbf{z})$ up to truncation degree `order` from the monopole formula using `Quiver.coulomb_hs`, supporting both unrefined gradings and topological fugacity refinements. Magnetic-lattice options are documented under [`hilbert_series_coulomb_branch`](hilbert_series.md#mqtools.hilbert_series_coulomb_branch).

```python
import mqtools as mq

q = mq.Quiver.affine("A2")
print(q.coulomb_hs(order=2))
```

```text
1 + 8*t + 27*t**2
```

---

<a id="mqtools.Quiver.higgs_hs"></a>

### 7.3 `Quiver.higgs_hs`

```python
Quiver.higgs_hs(
    order: int = 10,
    refined: bool | Sequence[int] | set[int] | None = None,
    *,
    warn: bool = True,
    **kwargs: Any,
) -> Any
```

`Quiver.higgs_hs` obtains the Higgs-branch Hilbert series $\mathrm{HS}[\mathcal{M}_H(Q)](t, \mathbf{x})$ up to degree `order` by evaluating the Molien--Weyl residue integral over the complexified gauge group and flavor fugacities. Non-Lagrangian or under-Higgsed quivers return `None` (with an `MqtoolsWarning` if `warn=True`).

```python
import mqtools as mq

q = mq.Quiver("(1)-[3]")
print(q.higgs_hs(order=2))
```

```text
1 + 8*t + 27*t**2
```

---

<a id="mqtools.Quiver.wreathed_hs"></a>

### 7.4 `Quiver.wreathed_hs`

```python
Quiver.wreathed_hs(
    group: Any = None,
    order: int | float = 10,
    refined: bool | Sequence[int] | set[int] | None = None,
    branch: str = "coulomb",
    subgroup: Any = None,
    *,
    warn: bool = True,
    **kwargs: Any,
) -> Any
```

We compute the wreathed Coulomb- or Higgs-branch Hilbert series under a discrete permutation subgroup $\Gamma \subseteq \mathrm{Aut}(Q)$ with `Quiver.wreathed_hs`. Passing `group=None` selects the full automorphism group $\mathrm{Aut}(Q)$. Finite-group labels such as $\mathbb{Z}_2$ or $S_3$, on the other hand, resolve against `self.subgroups`, while passing a single positional integer sets the truncation degree and keeps the full automorphism group. On the Coulomb branch, discrete gauging requires the permutation action of $\Gamma$ on the magnetic weight lattice to preserve conformal dimensions and topological charges without sign obstructions. Whenever $\Gamma$ carries a wreathing anomaly in $H^2(\Gamma, \mathrm{Hom}(\Lambda_{\text{top}}, \mathbb{Z}_2))$, the solver raises a `ValueError` (see [`hilbert_series_coulomb_branch_wreathed`](hilbert_series.md#mqtools.hilbert_series_coulomb_branch_wreathed)). Let us consider the affine quiver $D_4^{(1)}$ as an illustration. Wreathing its three outer $\mathrm{U}(1)$ legs by $S_3$ folds the global symmetry $\mathfrak{so}_8 \to \mathfrak{g}_2$, reducing the coefficient of $t^1$ from $\dim(\mathfrak{so}_8) = 28$ down to $\dim(\mathfrak{g}_2) = 14$.

```python
import mqtools as mq

q = mq.Quiver.affine("D4")
print(q.wreathed_hs(group="S3", order=2))
```

```text
1 + 14*t + 104*t**2
```

---

<a id="mqtools.Quiver.estimate_hs_complexity"></a>

### 7.5 `Quiver.estimate_hs_complexity`

```python
Quiver.estimate_hs_complexity(
    max_flux: int | dict[int, int] | None = None,
    force_dfs: bool = False,
    decoupling_node: int | bool | None = None,
    dp_width_threshold: int = 5,
    dp_state_threshold: int = 1000000,
    order: int | float = 10,
    **kwargs: Any,
) -> bool
```

Given the target truncation `order` and treewidth bounds, `Quiver.estimate_hs_complexity` predicts whether monopole summation will run depth-first search (`True`) or dynamic programming over graph frontiers (`False`).

```python
import mqtools as mq

q_chain = mq.Quiver("(1)-(2)-(3)-[4]")
print("DFS selected:", q_chain.estimate_hs_complexity(order=4))
```

```text
DFS selected: False
```

---

## 8. Subquivers, Subtractions, Deformations & Diagrams

<a id="mqtools.Quiver.subquivers"></a>

### 8.1 `Quiver.subquivers`

```python
Quiver.subquivers(
    k: int | None = None,
    connected: bool = True,
    *,
    min_nodes: int = 1,
    max_nodes: int | None = None,
) -> list[Any]
```

`Quiver.subquivers` enumerates induced [`SubQuiver`](deformations.md#mqtools.SubQuiver) subgraphs of size `k` (or within `[min_nodes, max_nodes]`).

```python
import mqtools as mq

q = mq.Quiver("(1)-(2)-(3)-[4]")
subs = q.subquivers(k=2, connected=True)
print(len(subs), [s.node_indices for s in subs])
```

```text
3 [[0, 1], [1, 2], [2, 3]]
```

---

<a id="mqtools.Quiver.available_subtractions"></a>

### 8.2 `Quiver.available_subtractions`

```python
Quiver.available_subtractions(
    rank_limit: int | None = None,
    algebra: str | list[str] | None = None,
    keep_connected: bool = False,
    *,
    templates: Any = None,
    include_kleinian: bool = False,
    allow_bad_quivers: bool = False,
    warn: bool = True,
) -> Any
```

After unframing any unitary components with framing, `Quiver.available_subtractions` identifies every admissible Kraft--Procesi subtraction of affine Dynkin type on the quiver and collects the matches into a [`SubtractionMatchList`](deformations.md#mqtools.SubtractionMatchList).

```python
import mqtools as mq

q = mq.Quiver("[2]-(2)-(2)-[2]")
matches = q.available_subtractions()
print(matches.transitions, [(m.delta_cb, m.delta_hb) for m in matches])
```

```text
['A1^(1)', 'A1^(1)'] [(1, 1), (1, 1)]
```

---

<a id="mqtools.Quiver.subtract"></a>

### 8.3 `Quiver.subtract`

```python
Quiver.subtract(
    target: Any = None,
    rank_limit: int | None = None,
    algebra: str | list[str] | None = None,
    keep_connected: bool = False,
    *,
    template: Quiver | None = None,
    mapping: dict[int, int] | None = None,
    templates: Any = None,
    include_kleinian: bool = False,
    allow_bad_quivers: bool = False,
    warn: bool = True,
) -> Any
```

Given a slice label or `SubtractionMatch` in `target`, `Quiver.subtract` subtracts the affine Kraft--Procesi template and rebalances residual gauge nodes (returning all `(slice_name, child_quiver)` pairs when `target` is omitted).

```python
import mqtools as mq

q = mq.Quiver("[2]-(2)-(2)-[2]")
q_res = q.subtract("A1^(1)")
print(repr(q_res))
```

```text
Quiver(nodes=[0:U(1), 1:U(2), 2:U(1)], edges=[0-1, 1-2(3)], dim_cb=3, dim_hb=3, balance='Good')
```

---

<a id="mqtools.Quiver.available_deformations"></a>

### 8.4 `Quiver.available_deformations`

```python
Quiver.available_deformations(
    multiplicity: int | None = None,
    rank_limit: int | None = None,
    algebra: str | list[str] | None = None,
    keep_connected: bool = False,
    include_affine: bool = True,
    check_hb: bool = True,
    *,
    templates: Any = None,
    fi_only: bool = False,
    freeze_rebalancing: bool = False,
    allow_bad_quivers: bool = False,
    allow_bad_leaves: bool = False,
    unit_ranks: bool | str = False,
    warn: bool = True,
) -> Any
```

We find all deformations by scaled finite and affine Dynkin slices preserving the Higgs branch of the quiver with `Quiver.available_deformations`, returning a [`SubtractionMatchList`](deformations.md#mqtools.SubtractionMatchList).

```python
import mqtools as mq

q = mq.Quiver.affine("D4", scale=2)
matches = q.available_deformations()
print(
    "distinct slices:", sorted(set(matches.transitions)), "total:", len(matches)
)
```

```text
distinct slices: ['A1', 'A3', 'D4'] total: 15
```

---

<a id="mqtools.Quiver.deform"></a>

### 8.5 `Quiver.deform`

```python
Quiver.deform(
    target: Any = None,
    multiplicity: int | None = None,
    rank_limit: int | None = None,
    algebra: str | list[str] | None = None,
    keep_connected: bool = False,
    include_affine: bool = True,
    check_hb: bool = True,
    *,
    template: Quiver | None = None,
    mapping: dict[int, int] | None = None,
    templates: Any = None,
    fi_nodes: Any = None,
    fi_only: bool = False,
    freeze_rebalancing: bool = False,
    allow_bad_quivers: bool = False,
    allow_bad_leaves: bool = False,
    unit_ranks: bool | str = False,
    return_all: bool = False,
    warn: bool = True,
) -> Any
```

Under either a Dynkin template (`target`) scaled by an integer or a multi-node Fayet--Iliopoulos assignment `fi_nodes={i: zeta_i}` subject to $\sum_i N_i \zeta_i = 0$, `Quiver.deform` flows to the IR magnetic quiver while preserving $\dim_{\mathbb{H}}\mathcal{M}_H(Q)$ (or enumerates all admissible deformations when both arguments are `None`).

```python
import mqtools as mq

q = mq.Quiver("(1)-(2)-(3)-[4]")
q_ir = q.deform(fi_nodes={0: 3, 2: -1})
print("UV dims:", (int(q.dim_cb), int(q.dim_hb)), "-> IR:", repr(q_ir))
```

```text
UV dims: (6, 6) -> IR: Quiver(nodes=[0:U(1), 1:U(1)], edges=[0-1(2)], free_hypers=5, dim_cb=1, dim_hb=6, balance='Good')
```

---

<a id="mqtools.Quiver.available_quotients"></a>

### 8.6 `Quiver.available_quotients`

```python
Quiver.available_quotients(
    templates: Any = None,
    rank_limit: int = 10,
    keep_connected: bool = False,
    *,
    algebra: str | list[str] | None = None,
    warn: bool = True,
) -> Any
```

`Quiver.available_quotients` searches for admissible flavor quotients $\mathcal{M}_C /\!\!/\!\!/ G$ on unitary or orthosymplectic quivers.

```python
import mqtools as mq

q = mq.Quiver.affine("E6")
print(q.available_quotients().transitions)
```

```text
['SU(2)', 'SU(2)', 'SU(2)']
```

---

<a id="mqtools.Quiver.quotient"></a>

### 8.7 `Quiver.quotient`

```python
Quiver.quotient(
    templates: Any = None,
    rank_limit: int = 10,
    keep_connected: bool = False,
    *,
    target: Any = None,
    algebra: str | list[str] | None = None,
    mapping: dict[int, int] | None = None,
    return_all: bool = False,
    warn: bool = True,
) -> Any
```

When a slice name or match index is passed through `templates` or `target`, `Quiver.quotient` computes that flavor quotient $\mathcal{M}_C /\!\!/\!\!/ G$ by quiver subtraction (returning all `(quotient_name, child_quiver)` pairs whenever no single target is chosen).

```python
import mqtools as mq

q = mq.Quiver.affine("E6")
q_quot = q.quotient("SU(2)")
print(repr(q_quot))
```

```text
Quiver(nodes=[0:U(2), 1:U(2), 2:U(1), 3:U(2), 4:U(1), 5:U(1)], edges=[0-1, 0-3, 1-2, 1-5, 3-4, 3-5], dim_cb=8, dim_hb=2, balance='Good')
```

---

<a id="mqtools.Quiver.hasse_diagram"></a>

### 8.8 `Quiver.hasse_diagram`

```python
Quiver.hasse_diagram(
    build: bool = True,
    **kwargs: Any,
) -> Any
```

`Quiver.hasse_diagram` builds the Coulomb-branch symplectic leaf [`HasseDiagram`](diagrams.md#mqtools.HasseDiagram). In the case of $T[\mathrm{SU}(4)]$, the nilpotent cone $\mathcal{N}(\mathfrak{sl}_4)$ stratifies into the $5$ partitions of $4$ connected by $4$ elementary transitions.

```python
import mqtools as mq

hd = mq.Quiver("(1)-(2)-(3)-[4]").hasse_diagram()
print("leaves:", len(hd), "transitions:", len(hd.edges))
```

```text
leaves: 5 transitions: 4
```

---

<a id="mqtools.Quiver.deformer_diagram"></a>

### 8.9 `Quiver.deformer_diagram`

```python
Quiver.deformer_diagram(
    build: bool = True,
    **kwargs: Any,
) -> Any
```

Starting from the UV theory, `Quiver.deformer_diagram` constructs (and populates whenever `build=True`) the directed mass and Fayet--Iliopoulos transition graph [`DeformerDiagram`](diagrams.md#mqtools.DeformerDiagram).

```python
import mqtools as mq

dd = mq.t_su(4).unframe().deformer_diagram(max_depth=1)
print("theories:", len(dd), "edges:", len(dd.edges))
```

```text
theories: 3 edges: 2
```

---

<a id="mqtools.Quiver.deformation_diagram"></a>

### 8.10 `Quiver.deformation_diagram`

```python
Quiver.deformation_diagram(
    build: bool = True,
    **kwargs: Any,
) -> Any
```

`Quiver.deformation_diagram` is an alias for [`Quiver.deformer_diagram`](#mqtools.Quiver.deformer_diagram).

```python
import mqtools as mq

dd = mq.Quiver.affine("E6", scale=2).deformation_diagram(max_depth=1)
print("theories:", len(dd), "edges:", len(dd.edges))
```

```text
theories: 2 edges: 1
```

---

## 9. Visualization, CAS Export & Serialization

<a id="mqtools.Quiver.plot"></a>

### 9.1 `Quiver.plot`

```python
Quiver.plot(
    ax: Any = None,
    layout: str | dict[int, tuple[float, float]] = "auto",
    label: str = "N",
    show_legend: bool | None = None,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    filename: str | None = None,
    save_to: str | None = None,
    dpi: int = 300,
    show: bool = True,
    return_fig: bool = False,
    layout_seed: int = 42,
    node_size: int | float | Sequence[int | float] | dict[int, int | float] = 900,
    flavor_node_size: int | float | None = None,
    font_size: int = 10,
    gauge_shape: str = "o",
    flavor_shape: str = "s",
    edge_color: Any = "black",
    edge_width: float = 1.5,
    node_color: Any = None,
    node_alpha: float | None = None,
) -> Any
```

We visualize the quiver in NetworkX and Matplotlib with `Quiver.plot`. Dynamical gauge vertices appear as circles, while flavor vertices appear as squares. Depending on `label`, each node displays its defining dimension $N_v$ or Cartan rank $r_v$ (or its Lie algebra, vertex index, and local excess $e_v$). Custom `node_color` fills accept LaTeX color mixes or RGB values passed as a single shade or through per-node sequences and index- or role-keyed dictionaries. Multi-node hyperedges are drawn through a black hub at the center joined to incident nodes by solid spokes for full hypermultiplets or dashed spokes for half-hypermultiplets, whereas non-simply-laced bonds carry an arrow from the long root to the short root. In batch scripts without an interactive display, set `show=False` together with `return_fig=True`. That combination returns the active Matplotlib figure object without opening a display window.

```python
import matplotlib.pyplot as plt
import mqtools as mq

q = mq.Quiver("SO(8) - USp(6) - [SO(6)]")
fig = q.plot(
    label="rank",
    node_color={(0, 2): "red!65", "USp": "RoyalBlue"},
    show=False,
    return_fig=True,
)
print(type(fig).__name__, len(fig.axes))
plt.close(fig)
```

```text
Figure 1
```

---

<a id="mqtools.Quiver.summary"></a>

### 9.2 `Quiver.summary`

```python
Quiver.summary() -> str
```

`Quiver.summary` formats an ASCII quiver diagram together with the quaternionic Coulomb and Higgs dimensions and the Gaiotto--Witten balance status.

```python
import mqtools as mq

print(mq.Quiver("(1)-(2)-[3]").summary())
```

```text
(1) - (2) - [U(3)]
dim_CB = 3 | dim_HB = 3 | balance = Good (excess: {0:0, 1:0})
```

---

<a id="mqtools.Quiver.to_tikz"></a>

### 9.3 `Quiver.to_tikz`

```python
Quiver.to_tikz(
    include_preamble: bool = False,
    baseline: str = "0",
    font: str = r"\footnotesize",
    style: str = "hanany-witten",
    scale: float = 1.5,
    show_excess: bool = False,
    filename: str | None = None,
    node_color: Any = None,
) -> str
```

`Quiver.to_tikz` exports the quiver as a TikZ environment in LaTeX under Hanany--Witten or colored styling, writing the code to `filename` whenever a destination path is given. Orthogonal and symplectic vertices default to shaded fills. When custom colors are passed through `node_color` (as a uniform shade or an index-keyed mapping), LaTeX color mixes become fill options on the node while hex or RGB specifications generate color definitions inside the scope of the figure. Note that `show_excess=True` prints local excesses beside each gauge node.

```python
import mqtools as mq

tikz = mq.Quiver("(1)-(2)-[3]").to_tikz(
    show_excess=True, node_color={(0, 2): "red!65", 1: "RoyalBlue"}
)
lines = tikz.splitlines()
print(lines[0], "...", lines[-1], f"({len(lines)} lines)")
```

```text
\begin{tikzpicture}[baseline=0,font=\footnotesize] ... \end{tikzpicture} (8 lines)
```

---

<a id="mqtools.Quiver.to_latex"></a>

### 9.4 `Quiver.to_latex`

```python
Quiver.to_latex(
    tikz: bool = True,
    include_preamble: bool = False,
    **kwargs: Any,
) -> str
```

Depending on `tikz`, `Quiver.to_latex` produces either a TikZ figure (`tikz=True`, forwarding keyword options to `to_tikz`) or a mathematical chain (`tikz=False`) for inline math.

```python
import mqtools as mq

print(mq.Quiver("(1)-(2)-[3]").to_latex(tikz=False))
```

```text
\mathrm{U}(1) - \mathrm{U}(2) - [\mathrm{U}(3)]
```

---

<a id="mqtools.Quiver.to_mathematica"></a>

### 9.5 `Quiver.to_mathematica`

```python
Quiver.to_mathematica() -> str
```

`Quiver.to_mathematica` formats the vertex labels and adjacency data of the quiver as a Wolfram Language `Association` string.

```python
import mqtools as mq

print(mq.Quiver("(1)-[2]").to_mathematica())
```

```text
<|"Nodes" -> {"U(1)", "[U(2)]"}, "Adjacency" -> {{0, 1}, {1, 0}}, "Edges" -> {{0, 1, 1}}, "Hyperedges" -> {}, "FreeHypers" -> 0|>
```

---

<a id="mqtools.Quiver.to_dict"></a>

### 9.6 `Quiver.to_dict`

```python
Quiver.to_dict(compact: bool = False) -> dict[str, Any]
```

`Quiver.to_dict` serializes the quiver into a JSON-compatible dictionary of `"nodes"` and `"edges"` (adding non-default singlet counts or Hilbert-series options when present). Passing `compact=True` writes standard vertices as group strings such as `"U(2)"`.

```python
import mqtools as mq

print(mq.Quiver("(1)-[2]", free_hypers=1).to_dict(compact=True))
```

```text
{'nodes': ['U(1)', '[U(2)]'], 'edges': [[0, 1, 1]], 'free_hypers': 1}
```

---

<a id="mqtools.Quiver.to_json"></a>

### 9.7 `Quiver.to_json`

```python
Quiver.to_json(
    path: Any = None,
    *,
    compact: bool = True,
    indent: int = 2,
) -> str
```

When `path` is omitted, `Quiver.to_json` returns a formatted JSON string; otherwise it writes the JSON payload to `path` and returns the filename string.

```python
import mqtools as mq

q = mq.Quiver("(1)-(2)-[3]")
saved = q.to_json("demo_quiver.json")
q_loaded = mq.read_json(saved)
print(saved, q.is_isomorphic(q_loaded))
```

```text
demo_quiver.json True
```

---

<a id="mqtools.Quiver.to_pickle"></a>

### 9.8 `Quiver.to_pickle`

```python
Quiver.to_pickle(
    path: Any,
    *,
    compress: bool = False,
) -> Any
```

We serialize the quiver into a binary or gzip-compressed pickle file (`compress=True`) with `Quiver.to_pickle`.

```python
import mqtools as mq

q = mq.Quiver.affine("D4")
out = q.to_pickle("demo_d4.pkl.gz", compress=True)
print(out.name, mq.read_pickle(out).symmetries.name)
```

```text
demo_d4.pkl.gz S4
```

---

<a id="mqtools.Quiver.save"></a>

### 9.9 `Quiver.save`

```python
Quiver.save(
    path: Any,
    format: str | None = None,
    **kwargs: Any,
) -> Any
```

For persistent storage on disk, `Quiver.save` writes the quiver together with its Hilbert-series options into a compressed `.mqdb` archive or a JSON or pickle file inferred from `path`. It returns the resolved output path.

```python
import mqtools as mq

q = mq.Quiver("(1)-(2)-[3]", hs_kwargs={"refined": True})
out = q.save("demo_quiver.mqdb")
q_back = mq.load(out)
print(out.name, q_back.hs_kwargs, int(q_back.dim_cb))
```

```text
demo_quiver.mqdb {'refined': True} 3
```
