# API Reference: Quiver Facade

This reference page documents `mqtools.Quiver`, the primary object-oriented interface representing $3\text{d}\ \mathcal{N}=4$ unitary, special-unitary, orthosymplectic, and exceptional magnetic quivers $Q = (V, E, H)$. Every factory classmethod, graph mutator, balance diagnostic, topological analyzer, automorphism query, Hilbert-series evaluator, subtraction and deformation engine wrapper, diagram builder, Matplotlib plotter, and serializer is listed under its own searchable heading with a standalone executable example.

For the underlying `CoreQuiver`, `QuiverNode`, `EdgeList`, `SymmetryGroup`, `SubgroupList`, `QuiverRecord`, and `QuiverDatabase` classes and functional equivalents, see [Core Quivers, Topology & Export](core.md). For specialized evaluators and result containers, see [SeriesResult Facade](series_result.md), [Hilbert Series, Plethystics & Integration](hilbert_series.md), [Nilpotent Orbits & $T_\rho^\sigma[G]$](nilpotent_orbits.md), [Quiver Subtractions, Deformations & Quotients](deformations.md), and [Hasse & Deformation Diagrams](diagrams.md).

---

## 1. Constructor & Structural Properties

<a id="quiver"></a><a id="mqtools.Quiver"></a>

### `Quiver`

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

High-level magnetic quiver container inheriting from [`CoreQuiver`](core.md#mqtools.CoreQuiver). Upon initialization, `Quiver` constructs the underlying `networkx.Graph`, parses string or dictionary vertex and edge specifications, evaluates Gaiotto--Witten node excesses, and partitions the graph into connected components. For a simply-laced unitary gauge vertex $v \in V_{\text{gauge}}$ of rank $N_v$ without self-loops or multi-node hyperedges, the node excess and moduli-space quaternionic dimensions take the form

$$
e_v = \sum_{u \sim v} w_{uv} N_u - 2 N_v \, , \qquad \dim_{\mathbb{H}}\mathcal{M}_C(Q) = \sum_{v \in V_{\text{gauge}}} \mathrm{rk}(\mathfrak{g}_v) - \delta_{\text{decouple}} \, , \qquad \dim_{\mathbb{H}}\mathcal{M}_H(Q) = n_H - n_V + \delta_{\text{decouple}} + h_{\text{free}} \, ,
$$

where $w_{uv}$ denotes the bifundamental edge multiplicity, $\delta_{\text{decouple}} \in \{0, 1\}$ accounts for an overall decoupled $\mathrm{U}(1)$ gauge subgroup on unframed all-unitary quivers, and $h_{\text{free}} \ge 0$ counts decoupled gauge-singlet free hypermultiplets.

#### Parameters

- **`node_list`** (`list[QuiverNode | int | str | dict] | dict[str, Any] | str`): Sequence of node specifications (integers $N$ become gauge $\mathrm{U}(N)$ nodes, strings such as `"[SO(8)]"` or `"USp(4)"` are parsed by `QuiverNode.from_str`), a serialized quiver dictionary `{"nodes": [...], "edges": [...]}`, or a linear quiver string such as `"(1)-(2)-(3)-[4]"` when `edges_list` is `None`.
- **`edges_list`** (`list[tuple] | None`, default `None`): Sequence of 2-node edges `(u, v)` or `(u, v, weight)` (including non-simply-laced charge tuples `(mult, q_u, q_v)` and self-loops `(u, u, weight)`) or multi-node hyperedge tuples.
- **`strict`** (`bool`, default `False`): If `True`, raises a `ValueError` during initialization when any gauge node is underbalanced ($e_v < 0$).
- **`graph_type`** (`str`, default `"A"`): Quiver family tag (`"A"` for unitary/special-unitary, `"OS"` for orthosymplectic).
- **`hyperedges`** (`Sequence[Any] | None`, default `None`): Optional sequence of multi-node hypermultiplet or half-hypermultiplet hyperedge specifications.
- **`hs_kwargs`** (`dict[str, Any] | None`, default `None`): Default keyword options inherited by `hilbert_series`, `coulomb_hs`, `higgs_hs`, and `wreathed_hs` unless overridden at call time (when `node_list` is a dictionary, the compatibility key `"coulomb_hs_kwargs"` is also accepted as an alias for `"hs_kwargs"`).
- **`free_hypers`** (`int`, default `0`): Non-negative count $h_{\text{free}}$ of decoupled gauge-singlet free hypermultiplets accompanying the theory.

#### Raises

- **`TypeError`**: If an entry of `node_list` cannot be converted into a `QuiverNode`.
- **`ValueError`**: If `free_hypers < 0`, if `node_list` is a malformed quiver string, or if `strict=True` and any gauge node satisfies $e_v < 0$.

```python
import mqtools as mq

q = mq.Quiver([1, 2, 3, "[4]"], [(0, 1), (1, 2), (2, 3)])
print(repr(q))
```

```text
Quiver(nodes=[0:U(1), 1:U(2), 2:U(3), 3:[U(4)]], edges=[0-1, 1-2, 2-3], dim_cb=6, dim_hb=6, balance='Good')
```

---

### Structural & Physical Properties

| Property | Type | Description |
| :--- | :--- | :--- |
| `n` | `int` | Total number of vertices $\lvert V(Q)\rvert$ (gauge plus flavor) in the quiver. |
| `nodes` | `list[QuiverNode]` | Ordered list of `QuiverNode` instances sorted by ascending graph vertex index. |
| `nodes_data` | `list[QuiverNode]` | Compatibility alias for `nodes` returning `QuiverNode` objects in vertex order. |
| `ranks` | `dict[int, int]` | Mapping `{node_id: rank}` from vertex index to Cartan rank $r_v$. |
| `N_dict` | `dict[int, int]` | Mapping `{node_id: N}` from vertex index to minimal defining dimension $N_v$. |
| `gauge_nodes` | `dict[int, QuiverNode]` | Sub-mapping `{node_id: QuiverNode}` restricted to dynamical gauge vertices. |
| `flavor_nodes` | `dict[int, QuiverNode]` | Sub-mapping `{node_id: QuiverNode}` restricted to background flavor vertices. |
| `edges` | `EdgeList` | Callable `EdgeList` of canonical `(u, v, weight)` triples and hyperedge tuples. |
| `hyperedges` | `list[dict[str, Any]]` | Canonical multi-node hyperedge dictionaries (`nodes`, `multiplicity`, `charges`, `matter`, `reps`). |
| `free_hypers` | `int` | Read/write count $h_{\text{free}} \ge 0$ of decoupled gauge-singlet free hypermultiplets. |
| `hs_kwargs` | `dict[str, Any]` | Read/write dictionary of default keyword arguments forwarded to Hilbert-series evaluators. |
| `status` / `classification` | `str` | Gaiotto--Witten balance classification (`'Good'`, `'Ugly'`, or `'Bad'`). |
| `is_good` / `is_ugly` / `is_bad` | `bool` | Boolean predicates testing whether `status` equals `'Good'`, `'Ugly'`, or `'Bad'`. |
| `excess` / `balances` | `dict[int, int \| float]` | Mapping `{gauge_node_id: e_v}` of excess numbers on all gauge vertices. |
| `ncc` | `int` | Number of connected components of the quiver (merging components bridged by hyperedges). |
| `dim_cb` / `coulomb_dim` | `int` | Quaternionic Coulomb-branch dimension $\dim_{\mathbb{H}}\mathcal{M}_C(Q)$ (`dim_cb` is also callable as `q.dim_cb()`). |
| `dim_hb` / `higgs_dim` | `int \| None` | Quaternionic Higgs-branch dimension $\dim_{\mathbb{H}}\mathcal{M}_H(Q)$, or `None` when undefined (`dim_hb` is also callable when integer-valued). |
| `generating_partitions` | `list[list[int]]` | Generating partitions $\rho^{(a)}$ recovered along each leg of a star-shaped quiver. |
| `symmetries` | `SymmetryGroup` | Full structural vertex automorphism group $\mathrm{Aut}(Q)$ in disjoint cycle notation. |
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

### `Quiver.from_string`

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

Parse a concise ASCII quiver specification string into a `Quiver`. Supports unitary, special-unitary, orthosymplectic (including `Spin`, `O`, `O+`, `O-`, `Pin+`, `Pin-`), and exceptional (`G2`..`E8`, `E6_Ad`, `E7_Ad`) gauge and flavor tokens, inline flavor attachments `(2)([3])`, self-loops (`@`, `@m`, `@adj`, `@asym`, `@sym`, `@det`, `@tradj`, `@(q=2)`), edge connectors (`-`, `=`, `===`, `=m=`, `~k~`, `<=k=`, `=k=>`, `=(q_u,q_v)=`), and `+ k free hypers` singlet suffixes (summed with any explicit `free_hypers` argument).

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

### `Quiver.from_dynkin`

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

Construct a finite (`affine=False`, default, matching [`dynkin_quiver`](core.md#mqtools.dynkin_quiver)) or untwisted affine (`affine=True`, or when `algebra` carries an explicit `"^(1)"` suffix such as `"E6^(1)"`) Dynkin quiver from a Cartan--Killing or physics group label, multiplying all node ranks by $k \ge 1$ (or setting uniform rank $k$ on all finite Dynkin nodes when `unit_ranks=True`). For $k = 1$ and `affine=True` (or [`Quiver.affine`](#mqtools.Quiver.affine)), $\mathcal{M}_C(\mathfrak{g}^{(1)}) = \overline{\mathcal{O}}_{\min}(\mathfrak{g})$ has quaternionic dimension $h^\vee(\mathfrak{g}) - 1$.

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

### `Quiver.from_adjacency`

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

Construct a `Quiver` from a square 2D adjacency matrix (`0` or `np.inf` for absent edges, positive integers for multiplicities, or 2-tuples `(q_u, q_v)` for directed charges) and a matching `nodes` list, forwarding optional `hyperedges`, `hs_kwargs`, and `free_hypers`.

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

### `Quiver.from_dict`

```python
Quiver.from_dict(
    data: dict[str, Any],
    **kwargs: Any,
) -> Quiver
```

Reconstruct a `Quiver` instance from a JSON-compatible dictionary containing `"nodes"` and `"edges"` (as produced by `Quiver.to_dict`, also accepting `"coulomb_hs_kwargs"` as a backward-compatible alias for `"hs_kwargs"`).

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

### `Quiver.linear`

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

Build a linear chain quiver along `nodes` with optional spine edge multiplicities `edges` (length `len(nodes) - 1`), flavor attachments `flavors` mapping `0`-based spine indices to flavor specifications, and optional `hyperedges`, `hs_kwargs`, and `free_hypers`. Raises `ValueError` if `len(edges) != len(nodes) - 1` or a flavor key lies outside `[0, len(nodes) - 1]`.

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

### `Quiver.star`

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

Build a star-shaped quiver with `center` placed at vertex index `0` and each sequence in `legs` radiating outward from `center` to its leaf with unit-multiplicity edges, forwarding optional `hyperedges`, `hs_kwargs`, and `free_hypers`.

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

### `Quiver.affine`

```python
Quiver.affine(
    label: str,
    rank_or_scale: int = 1,
    scale: int | None = None,
    *,
    k: int | None = None,
) -> Quiver
```

Construct the untwisted affine Dynkin quiver $k \cdot \mathfrak{g}^{(1)}$ from either a combined label (`Quiver.affine("D4", scale=2)`) or a series letter and Cartan rank (`Quiver.affine("D", 4, scale=2)`). Raises `ValueError` if `label` or the multiplicative scale factor is invalid.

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

### `Quiver.t_rho_sigma`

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

Construct the $3\text{d}\ \mathcal{N}=4$ Gaiotto--Witten linear theory $T_\rho^\sigma[G]$ for a classical group $G$ (`algebra` in `{"SU", "SO_even", "USp", "SO_odd", "USp_prime"}` or Cartan/group aliases), electric partition `rho`, and magnetic partition `sigma` (defaulting to the trivial partition when omitted). Setting `framed=False` unframes unitary quivers via Crawley--Boevey absorption. Top-level module attribute lookup on `mqtools` also resolves the deprecated rank-tuple helpers `mq.t_su_ranks`, `mq.t_so_even_ranks`, `mq.t_so_odd_ranks`, `mq.t_usp_ranks`, and `mq.t_usp_prime_ranks` via `mqtools.__getattr__` for backward compatibility; new code should inspect `.ranks` and `.N_dict` on `Quiver.t_rho_sigma(...)` or the family classmethods below.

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

### `Quiver.t_su`

```python
Quiver.t_su(
    rho: list[int] | int,
    sigma: list[int] | None = None,
    _sigma: list[int] | None = None,
    *,
    n: int | None = None,
) -> Quiver
```

Construct the unitary linear quiver for $T_\rho^\sigma[\mathrm{SU}(N)]$, whose Coulomb and Higgs branches realize the Slodowy slice $\mathcal{S}_\rho \cap \overline{\mathcal{O}}_{\sigma^T}$ and its symplectic dual in $\mathfrak{sl}_N$ (`_sigma` is a legacy positional slot kept for backward compatibility).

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

### `Quiver.t_so_even`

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

Construct the alternating orthosymplectic magnetic quiver for $T_\rho^\sigma[\mathrm{SO}(2n)]$ from a $D$-partition `rho` of $2n$ (or an even integer $2n$ for $T[\mathrm{SO}(2n)]$) and optional $D$-partition `sigma`.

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

### `Quiver.t_usp`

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

Construct the orthosymplectic magnetic quiver for $T_\rho^\sigma[\mathrm{USp}(2n)]$ from a $B$-partition `rho` of $2n + 1$ (or integer $2n$ for $T[\mathrm{USp}(2n)]$) and optional $C$-partition `sigma` of $2n$.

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

### `Quiver.t_so_odd`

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

Construct the orthosymplectic magnetic quiver for $T_\rho^\sigma[\mathrm{SO}(2n + 1)]$ from a $C$-partition `rho` of $2n$ (or integer $2n + 1$ for $T[\mathrm{SO}(2n + 1)]$) and optional $B$-partition `sigma` of $2n + 1$.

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

### `Quiver.t_usp_prime`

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

Construct the $S$-dual twisted symplectic magnetic quiver for $T_\rho^\sigma[\mathrm{USp}'(2n)]$ from $C$-partitions `rho` and `sigma` of $2n$ (or even integer $2n$).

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

### `Quiver.star_quiver`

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

Construct a Sicilian star-shaped magnetic quiver by gauging the common flavor node across a sequence of $T_{\rho^{(a)}}[G]$ partitions or pre-constructed tail `Quiver` objects. For three maximal punctures $\rho^{(1)} = \rho^{(2)} = \rho^{(3)} = [1^3]$ of $\mathrm{SU}(3)$, the resulting $3\text{d}$ mirror reproduces the rank-1 $E_6$ Minahan--Nemeschansky Higgs branch $\overline{\mathcal{O}}_{\min}(E_6)$ of quaternionic dimension $11$.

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

## 3. Graph Mutation, Framing & Structural Operations

<a id="mqtools.Quiver.add_node"></a>

### `Quiver.add_node`

```python
Quiver.add_node(
    node_spec: QuiverNode | int | str | dict[str, Any],
) -> int
```

Append a dynamical gauge or background flavor vertex (`QuiverNode`, integer Cartan rank $r$ for $\mathrm{U}(r)$, string specification such as `"[SO(4)]"`, or attribute dictionary) at the next contiguous integer vertex index (`max(self.graph.nodes()) + 1` when non-empty, else `0`), refresh `excess` and `ncc`, and return the new vertex ID.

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

### `Quiver.remove_node`

```python
Quiver.remove_node(
    node_id: int,
    *,
    reindex: bool = True,
    inplace: bool = True,
) -> Quiver
```

Remove vertex `node_id` (mutating `self` when `inplace=True` or returning a modified copy when `inplace=False`), prune incident 2-node edges, self-loops, and multi-node `hyperedges`, relabel surviving vertices to `0..n-1` when `reindex=True` (or preserve surviving IDs while dropping `node_id` from `hs_kwargs` when `reindex=False`), and recompute `excess` and `ncc`.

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

### `Quiver.add_edge`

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

Add or merge a 2-node edge `(u, v, weight)`, a single-node self-loop `(u, u, weight)`, or a multi-node hyperedge `([u_1, ..., u_p], multiplicity, ...)` in place, refreshing node excesses and connected components before returning `self`.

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

### `Quiver.add_hyperedge`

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

Attach `multiplicity` copies of a multi-node hypermultiplet (`matter="full"`) or pseudoreal half-hypermultiplet (`matter="half"`, or via alias `kind="half"`, validated via the product of Frobenius--Schur indicators $\prod_a \mathrm{FS}(R_a) = -1$) on vertex indices `nodes`, recompute node excesses and connectivity, and return `self`.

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

### `Quiver.add_matter`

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

Attach `count` hypermultiplets in representation `rep` (`"adjoint"`, `"antisymmetric"`, `"symmetric"`, `"determinant"`, `"fundamental"`, or `"antifundamental"`) with abelian charge `charge` to vertex `node`. Rank-2 and determinant channels are stored as self-loops on `(node, node)`, whereas fundamental channels append a `[flavor_algebra(count)]` vertex.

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

### `Quiver.copy`

```python
Quiver.copy() -> Quiver
```

Return an independent deep copy of `self`, duplicating the underlying `networkx.Graph`, `QuiverNode` metadata, `hyperedges`, `hs_kwargs`, and `free_hypers`.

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

### `Quiver.drop_zeros`

```python
Quiver.drop_zeros(inplace: bool = True) -> Quiver
```

Remove all vertices with defining dimension `N == 0` (retaining orthogonal `SO(1)` / `O+(1)` vertices, which have `rank == 0` and `N == 1`), relabel remaining vertices from `0` to `n - 1` (updating incident edges, hyperedges, and `hs_kwargs`), and recompute node excesses and connected components.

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

### `Quiver.frame`

```python
Quiver.frame(
    node_ids: int | list[int],
    inplace: bool = False,
) -> Quiver
```

Convert one or more gauge vertices specified by `node_ids` into background flavor vertices (`is_flavor = True`, `excess_number = None`), refreshing gauge excesses on the modified copy (or on `self` when `inplace=True`). Raises `KeyError` if an index is absent.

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

### `Quiver.unframe`

```python
Quiver.unframe(decouple_node: int | None = None) -> Quiver
```

Map a framed unitary quiver with $\mathrm{U}(F_i)$ flavor nodes to its unframed Crawley--Boevey form by absorbing all flavor nodes into a single $\mathrm{U}(1)$ gauge vertex with root-length-preserving edge weights (or convert the single flavor vertex `decouple_node` into a gauge vertex). Raises `ValueError` when called with `decouple_node=None` on orthosymplectic or non-unitary framed quivers.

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

### `Quiver.reset_rebalancing`

```python
Quiver.reset_rebalancing(inplace: bool = False) -> Quiver
```

Clear `is_rebalancing` markers on all vertices so that $\mathrm{U}(m)$ nodes inserted during Fayet--Iliopoulos (FI) deformations participate as ordinary gauge nodes in subsequent transitions.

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

### `Quiver.interacting_quiver`

```python
Quiver.interacting_quiver() -> Quiver
```

Return an independent deep copy of `self` with `free_hypers` reset to `0`, isolating the interacting gauge sector while leaving `dim_cb` unchanged.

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

## 4. Balance Diagnostics, Excess & Connectivity

<a id="mqtools.Quiver.classify_quiver"></a>

### `Quiver.classify_quiver`

```python
Quiver.classify_quiver() -> str
```

Classify `self` as `'Good'`, `'Ugly'`, or `'Bad'` from its gauge node excesses $e_v$ and collective unitary block-monopole conformal dimensions $2\Delta(\mathbf{m})$.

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

### `Quiver.compute_excess`

```python
Quiver.compute_excess() -> dict[int, int | float]
```

Recompute and store `node.excess_number` on every gauge node of `self` (`None` on flavor nodes) and return `{gauge_node_id: e_v}`.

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

### `Quiver.get_node_excess`

```python
Quiver.get_node_excess(node_idx: int) -> int | float | None
```

Evaluate and return the Gaiotto--Witten excess $e_v$ of vertex `node_idx`, or `None` if `node_idx` is a flavor vertex.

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

### `Quiver.validate_excess`

```python
Quiver.validate_excess(strict: bool = False) -> bool
```

Return `True` if every gauge vertex satisfies $e_v \ge 0$, and `False` otherwise. When `strict=True`, raises a `ValueError` listing all underbalanced gauge vertex indices.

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

### `Quiver.compute_connection`

```python
Quiver.compute_connection() -> int
```

Assign string component labels (`"0"`, `"1"`, $\dots$) to `node.cluster` on every vertex of `self` (accounting for multi-node hyperedges), update `self.ncc`, and return the number of connected components.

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

### `Quiver.connected_components`

```python
Quiver.connected_components() -> list[Quiver]
```

Split a disconnected quiver into standalone `Quiver` instances ordered by smallest original vertex index, re-indexing each component from `0` to `k - 1` while preserving node metadata, edges, and hyperedges.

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

### `Quiver.adjacency_matrix`

```python
Quiver.adjacency_matrix(absent_value: float = 0.0) -> np.ndarray
```

Return the $n \times n$ `float64` NumPy adjacency matrix with `absent_value` (default `0.0`) on disconnected off-diagonal entries and directed charge sums $\sum_c m_c q_u^{(c)}$ at `(u, v)`.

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

### `Quiver.get_adj_matrix`

```python
Quiver.get_adj_matrix() -> list[list[float]]
```

Return the $n \times n$ nested Python list adjacency matrix using `0.0` on the diagonal and `inf` for absent off-diagonal edges.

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

### `Quiver.is_star_shaped`

```python
Quiver.is_star_shaped() -> bool
```

Return `True` if `self` is a connected, acyclic, simply-laced tree without hyperedges or `free_hypers` and contains at most one branching vertex of degree $\ge 3$.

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

### `Quiver.find_center_node`

```python
Quiver.find_center_node() -> int | None
```

Return the vertex index of the unique branching node of degree $\ge 3$ (or the highest-dimension node on a linear chain), or `None` if multiple vertices have degree $\ge 3$.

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

### `Quiver.get_legs_lengths`

```python
Quiver.get_legs_lengths() -> list[int]
```

Remove `find_center_node()` from `self` and return the sorted vertex counts of the resulting connected leg subtrees (`[]` if no unique center exists).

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

### `Quiver.is_e_shaped`

```python
Quiver.is_e_shaped(algebra: str) -> bool
```

Test whether `get_legs_lengths()` matches the finite exceptional Dynkin leg lengths `[1, 2, 2]` (`"E6"`), `[1, 2, 3]` (`"E7"`), or `[1, 2, 4]` (`"E8"`).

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

### `Quiver.is_scaled_affine`

```python
Quiver.is_scaled_affine() -> bool
```

Return `True` if $\gcd_{v \in V}(N_v) > 1$ and dividing all node ranks by that greatest common divisor gives a quiver isomorphic to an untwisted affine Dynkin quiver $\mathfrak{g}^{(1)}$.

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

### `Quiver.get_generating_partitions`

```python
Quiver.get_generating_partitions() -> list[list[int]]
```

Invert the outward rank profiles along each leg of a unitary or orthosymplectic star-shaped quiver to recover the generating integer partitions $\rho^{(a)}$ defining its $T_{\rho^{(a)}}[G]$ tails.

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

### `Quiver.find_cut_vertices`

```python
Quiver.find_cut_vertices() -> set[int]
```

Identify all gauge articulation points (cut vertices) in the gauge subgraph of `self` (accounting for multi-node hyperedge connectivity).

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

### `Quiver.get_best_cut_vertex`

```python
Quiver.get_best_cut_vertex() -> int | None
```

Return the gauge articulation point whose removal splits its connected gauge component into the largest number of branches, or `None` when no gauge articulation point exists.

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

### `Quiver.decompose_branches`

```python
Quiver.decompose_branches(cut_vertex: int) -> list[set[int]]
```

Decompose the connected gauge component containing `cut_vertex` into branch node-index sets (each containing `cut_vertex` together with its branch gauge and attached flavor vertices).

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

### `Quiver.group_isomorphic_branches`

```python
Quiver.group_isomorphic_branches(
    branches: list[set[int]],
    cut_vertex: int | None = None,
) -> list[tuple[set[int], list[dict[int, int]]]]
```

Group isomorphic branch node sets sharing `cut_vertex` into `(representative_branch, mappings)` equivalence classes so identical legs are evaluated once during Coulomb-branch factorization.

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

### `Quiver.get_wl_hash`

```python
Quiver.get_wl_hash(
    include_rebalancing: bool = True,
    include_free_hypers: bool = True,
) -> str
```

Compute a relabeling-invariant hexadecimal Weisfeiler--Lehman graph hash encoding node algebras, global forms, dimensions, ranks, flavor and rebalancing flags, `free_hypers`, edge charges, and hyperedges.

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

### `Quiver.is_isomorphic`

```python
Quiver.is_isomorphic(
    other: Quiver,
    include_rebalancing: bool = True,
    include_free_hypers: bool = True,
) -> bool
```

Test exact graph isomorphism against `other` via the VF2 algorithm on charge-oriented directed multigraphs.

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

### `Quiver.equals`

```python
Quiver.equals(
    other: Quiver,
    up_to_isomorphism: bool = True,
) -> bool
```

Compare `self` against `other` up to vertex relabeling (`up_to_isomorphism=True`, default) or by exact vertex-by-vertex index, edge, and hyperedge equality (`up_to_isomorphism=False`).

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

### `Quiver.get_symmetries`

```python
Quiver.get_symmetries(
    include_rebalancing: bool = True,
) -> SymmetryGroup
```

Compute the structural vertex automorphism group $\mathrm{Aut}(Q)$ as a [`SymmetryGroup`](core.md#mqtools.SymmetryGroup) of disjoint cycle permutations (set `include_rebalancing=False` to ignore `is_rebalancing` markers during matching).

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

### `Quiver.get_subgroups`

```python
Quiver.get_subgroups() -> SubgroupList
```

Enumerate all closed subgroups $H \subseteq \mathrm{Aut}(Q)$ sorted by order as a [`SubgroupList`](core.md#mqtools.SubgroupList).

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

### `Quiver.find_all_subgroups`

```python
Quiver.find_all_subgroups() -> SubgroupList
```

Alias for [`Quiver.get_subgroups`](#mqtools.Quiver.get_subgroups) returning all closed automorphism subgroups of `self`.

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

### `Quiver.hilbert_series`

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

Evaluate the Hilbert series of `self` up to degree `order` in $t$ on `branch` (`"coulomb"`, `"higgs"`, `"wreathed_coulomb"`, `"wreathed_higgs"`, or `"both"`), inheriting defaults from `self.hs_kwargs`. For $3\text{d}$ SQED with $N_f = 2$ (`"(1)-[2]"`), mirror symmetry equates both branches to $\mathbb{C}^2 / \mathbb{Z}_2$ with $\mathrm{HS}(t) = (1 + t)/(1 - t)^2 = 1 + 3t + 5t^2 + \dots$.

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

### `Quiver.coulomb_hs`

```python
Quiver.coulomb_hs(
    order: int | float = 10,
    refined: bool | Sequence[int] | set[int] | None = None,
    *,
    warn: bool = True,
    **kwargs: Any,
) -> Any
```

Evaluate the Coulomb-branch Hilbert series $\mathrm{HS}[\mathcal{M}_C(Q)](t, \mathbf{z})$ via the Cremonesi--Hanany--Zaffaroni monopole formula. See [`hilbert_series_coulomb_branch`](hilbert_series.md#mqtools.hilbert_series_coulomb_branch) for full routing and lattice keyword options.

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

### `Quiver.higgs_hs`

```python
Quiver.higgs_hs(
    order: int = 10,
    refined: bool | Sequence[int] | set[int] | None = None,
    *,
    warn: bool = True,
    **kwargs: Any,
) -> Any
```

Evaluate the Higgs-branch Hilbert series $\mathrm{HS}[\mathcal{M}_H(Q)](t, \mathbf{x})$ via Molien--Weyl residue integration over the complexified gauge group. Returns `None` (emitting an `MqtoolsWarning` when `warn=True`) if the quiver is non-Lagrangian or under-Higgsed.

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

### `Quiver.wreathed_hs`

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

Evaluate the wreathed Coulomb- or Higgs-branch Hilbert series over a discrete permutation subgroup $\Gamma \subseteq \mathrm{Aut}(Q)$ (`group=None` uses the full automorphism group; isomorphism names such as `"Z2"` or `"S3"` look up `self.subgroups[group]`; passing an integer or float positionally as `q.wreathed_hs(order)` sets `order` while keeping `group=None`). For backward compatibility, `coulomb_hs`, `higgs_hs`, and `wreathed_hs` also accept `"wreathing"` and `"wreath_group"` as keyword aliases for `group` / `subgroup`. On the Coulomb branch, raises `ValueError` if $\Gamma$ has a discrete wreathing anomaly in $H^2(\Gamma, \mathrm{Hom}(\Lambda_{\text{top}}, \mathbb{Z}_2))$ (see [`hilbert_series_coulomb_branch_wreathed`](hilbert_series.md#mqtools.hilbert_series_coulomb_branch_wreathed)). Wreathing $D_4^{(1)}$ by $S_3$ folds $\mathfrak{so}_8 \to \mathfrak{g}_2$, reducing the spin-$1$ adjoint coefficient from $28$ to $\dim(\mathfrak{g}_2) = 14$.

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

### `Quiver.estimate_hs_complexity`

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

Estimate whether Coulomb-branch monopole summation routes `self` to depth-first search (`True`) or frontier dynamic programming (`False`) given `order`, `max_flux`, and threshold parameters.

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

### `Quiver.subquivers`

```python
Quiver.subquivers(
    k: int | None = None,
    connected: bool = True,
    *,
    min_nodes: int = 1,
    max_nodes: int | None = None,
) -> list[Any]
```

Enumerate induced [`SubQuiver`](deformations.md#mqtools.SubQuiver) subgraphs of `self` with vertex count `k` (or in `[min_nodes, max_nodes]` when `k` is `None`).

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

### `Quiver.available_subtractions`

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

Find all admissible elementary Kraft--Procesi affine Dynkin subtractions on `self` (unframing framed unitary quivers prior to matching) and return a [`SubtractionMatchList`](deformations.md#mqtools.SubtractionMatchList).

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

### `Quiver.subtract`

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

Execute an affine Kraft--Procesi subtraction specified by `target` (slice name, match index, `SubtractionMatch`, or template `Quiver`) and rebalance residual gauge nodes, or return all `(slice_name, child_quiver)` pairs when `target` is `None`.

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

### `Quiver.available_deformations`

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

Identify all valid Higgs-branch-preserving (`check_hb=True`) scaled finite and affine Dynkin quiver deformations on `self` as a [`SubtractionMatchList`](deformations.md#mqtools.SubtractionMatchList).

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

### `Quiver.deform`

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

Apply a scaled Dynkin template deformation (`target="D4"`) or a multi-node Fayet--Iliopoulos (FI) flow (`fi_nodes={i: zeta_i}` satisfying $\sum_i N_i \zeta_i = 0$) preserving $\dim_{\mathbb{H}}\mathcal{M}_H(Q)$, or return all `(algebra_name, multiplicity, deformed_quiver)` triples when `target` and `fi_nodes` are `None`.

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

### `Quiver.available_quotients`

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

Find all admissible hyper-Kähler quotient quiver subtractions on `self` (routing unitary quivers to `UnitaryQuotientSubtraction` / `ClassicalQuotientSubtraction` and orthosymplectic quivers to `OrthosymplecticQuotientSubtraction`).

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

### `Quiver.quotient`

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

Execute a single hyper-Kähler quotient quiver subtraction (when `templates` or `target` names a slice, index, `Quiver`, or `SubtractionMatch`) or return all `(quotient_name, child_quiver)` pairs.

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

### `Quiver.hasse_diagram`

```python
Quiver.hasse_diagram(
    build: bool = True,
    **kwargs: Any,
) -> Any
```

Instantiate (and build when `build=True`) the Coulomb-branch symplectic leaf [`HasseDiagram`](diagrams.md#mqtools.HasseDiagram) of `self`. For $T[\mathrm{SU}(4)]$ (`"(1)-(2)-(3)-[4]"`), the nilpotent cone $\mathcal{N}(\mathfrak{sl}_4)$ stratifies into the $5$ partitions of $4$ linked by $4$ elementary transitions.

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

### `Quiver.deformer_diagram`

```python
Quiver.deformer_diagram(
    build: bool = True,
    **kwargs: Any,
) -> Any
```

Instantiate (and build when `build=True`) the directed mass and FI deformation graph [`DeformerDiagram`](diagrams.md#mqtools.DeformerDiagram) rooted at `self`.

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

### `Quiver.deformation_diagram`

```python
Quiver.deformation_diagram(
    build: bool = True,
    **kwargs: Any,
) -> Any
```

Alias for [`Quiver.deformer_diagram`](#mqtools.Quiver.deformer_diagram).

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

### `Quiver.plot`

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

Plot `self` with NetworkX and Matplotlib, drawing gauge vertices as circles (`gauge_shape="o"`) and flavor vertices as squares (`flavor_shape="s"`). Supports `"N"` (defining dimension), `"rank"` (Cartan rank), `"algebra"`, `"index"`, `"excess"`, `"excess_number"`, `"cluster"`, and `"count"` labels, together with custom `node_color` fills (`xcolor` names/mixes, `dvipsnames`, HTML hex, or 8-bit/float RGB/RGBA tuples) given as a uniform color, a per-node sequence, or a dictionary keyed by scalar node ID, non-empty tuple or `frozenset` of node IDs `(0, 2)`, `"rebalancing"` (for `is_rebalancing=True` vertices), algebra or global form (`"U"`, `"SU"`, `"U/SU"`, `"SO"`, `"O"`, `"Spin"`, `"Pin"`, `"USp"`, `"G2"`..`"E8"`), or role (`"gauge"`, `"flavor"`, `"default"` / `"all"`). Pass `show=False, return_fig=True` in non-interactive scripts to retrieve the `matplotlib.figure.Figure` instance.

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

### `Quiver.summary`

```python
Quiver.summary() -> str
```

Format a multi-line ASCII diagram together with Coulomb/Higgs quaternionic dimensions, balance classification, and per-node excesses.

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

### `Quiver.to_tikz`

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

Export `self` as a standalone LaTeX `\begin{tikzpicture}...\end{tikzpicture}` snippet (`style` in `{"hanany-witten", "minimal", "colored"}`; default node fills use `"red"` for `SO`, `"blue"` for `USp`, and `"green!35"` for exceptional `G2`..`E8` algebras), writing to `filename` when provided. Custom `node_color` overrides accept a single color, a per-node sequence, or a dictionary keyed by scalar node ID, non-empty tuple or `frozenset` of node IDs `(0, 2)`, `"rebalancing"`, algebra or global form, or role (`"gauge"`, `"flavor"`, `"default"` / `"all"`), emitting `fill=<name>` on base `xcolor` names/mixes and scoped `\definecolor` lines inside `tikzpicture` for `dvipsnames`, HTML hex, and RGB tuples.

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

### `Quiver.to_latex`

```python
Quiver.to_latex(
    tikz: bool = True,
    include_preamble: bool = False,
    **kwargs: Any,
) -> str
```

Export `self` either as a TikZ `tikzpicture` block (`tikz=True`, forwarding `**kwargs` to `to_tikz`) or as a compact inline LaTeX chain (`tikz=False`).

```python
import mqtools as mq

print(mq.Quiver("(1)-(2)-[3]").to_latex(tikz=False))
```

```text
\mathrm{U}(1) - \mathrm{U}(2) - [\mathrm{U}(3)]
```

---

<a id="mqtools.Quiver.to_mathematica"></a>

### `Quiver.to_mathematica`

```python
Quiver.to_mathematica() -> str
```

Serialize the vertex labels, integer adjacency matrix, edge channels, hyperedges, and `free_hypers` count (plus `DiscreteTheta` when present) of `self` as a Wolfram Language `Association` string.

```python
import mqtools as mq

print(mq.Quiver("(1)-[2]").to_mathematica())
```

```text
<|"Nodes" -> {"U(1)", "[U(2)]"}, "Adjacency" -> {{0, 1}, {1, 0}}, "Edges" -> {{0, 1, 1}}, "Hyperedges" -> {}, "FreeHypers" -> 0|>
```

---

<a id="mqtools.Quiver.to_dict"></a>

### `Quiver.to_dict`

```python
Quiver.to_dict(compact: bool = False) -> dict[str, Any]
```

Serialize `self` into a JSON-compatible dictionary `{"nodes": [...], "edges": [...]}` (plus `"graph_type"`, `"free_hypers"`, and `"hs_kwargs"` when non-default). Setting `compact=True` encodes standard vertices as concise strings such as `"U(2)"` instead of full attribute mappings.

```python
import mqtools as mq

print(mq.Quiver("(1)-[2]", free_hypers=1).to_dict(compact=True))
```

```text
{'nodes': ['U(1)', '[U(2)]'], 'edges': [[0, 1, 1]], 'free_hypers': 1}
```

---

<a id="mqtools.Quiver.to_json"></a>

### `Quiver.to_json`

```python
Quiver.to_json(
    path: Any = None,
    *,
    compact: bool = True,
    indent: int = 2,
) -> str
```

Serialize `self` to a formatted JSON string when `path` is `None`, or write the JSON payload to `path` and return `str(path)`.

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

### `Quiver.to_pickle`

```python
Quiver.to_pickle(
    path: Any,
    *,
    compress: bool = False,
) -> Any
```

Serialize `self` to a binary `.pkl` (or gzip-compressed `.pkl.gz` when `compress=True`) file at `path` and return the resolved `pathlib.Path`.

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

### `Quiver.save`

```python
Quiver.save(
    path: Any,
    format: str | None = None,
    **kwargs: Any,
) -> Any
```

Save `self` to disk in `.mqdb` (compressed native container), `.json`, or `.pkl` format inferred from `path` (or overridden by `format`), returning the output `pathlib.Path`.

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
