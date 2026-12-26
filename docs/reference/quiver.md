# Reference: Quiver Class

In this reference, we describe `mqtools.Quiver`, which represents a $3\text{d}\ \mathcal{N}=4$ quiver $Q = (V_{\text{gauge}} \sqcup V_{\text{flavor}}, E)$ with classical or exceptional Lie groups on its gauge and flavor nodes. Here, circles denote gauge nodes and squares flavor nodes. Edges in $E$ describe bifundamental hypermultiplets together with rank-$2$ tensor or adjoint loops, while multilinear hypermultiplets can couple three or more vertices. Whenever every monopole operator obeys the unitarity bound $\Delta(\mathbf{m}) > 1/2$, the quiver is classified as good, whereas $\min \Delta = 1/2$ and $\min \Delta \le 0$ mark ugly and bad theories, respectively. We can construct finite or affine Dynkin quivers as well as linear $T_\rho^\sigma[G]$ tails and Class $\mathcal{S}$ star quivers from integer partitions. Each quiver records its node excesses $e_v$ and the quaternionic dimensions $(\dim_{\mathbb{H}}\mathcal{M}_C, \dim_{\mathbb{H}}\mathcal{M}_H)$. For quiver wreathing and comparisons up to isomorphism, the class computes Weisfeiler--Lehman hashes together with the diagram automorphism group $\mathrm{Aut}(Q)$ and its subgroups. On either moduli branch, the Hilbert-series methods return [`SeriesResult`](series_result.md#mqtools.SeriesResult) expansions, whereas Kraft--Procesi subtractions and hyperkähler quotients, together with Fayet--Iliopoulos (FI) deformations, build [`HasseDiagram`](diagrams.md#mqtools.HasseDiagram) and [`DeformerDiagram`](diagrams.md#mqtools.DeformerDiagram) graphs.

See [Core Quivers](core.md), [Hilbert Series](hilbert_series.md), and [Nilpotent Orbits](nilpotent_orbits.md) for companion functions.

---

## 1. Quiver Definition & Properties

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
    free_twisted_hypers: int = 0,
    free_hypers_quotient: Any = None,
    free_twisted_hypers_quotient: Any = None,
)
```

`Quiver` represents a $3\text{d}\ \mathcal{N}=4$ quiver $Q = (V_{\text{gauge}} \sqcup V_{\text{flavor}}, E)$ (extending [`CoreQuiver`](core.md#mqtools.CoreQuiver)), optionally accompanied by $h_{\text{free}} \ge 0$ free hypermultiplets and $h_{\text{tw}} \ge 0$ twisted hypermultiplets. Each vertex is stored as a `QuiverNode` recording its Lie algebra $\mathfrak{g}_v$ together with the rank $r_v = \mathrm{rk}(\mathfrak{g}_v)$ and defining dimension $N_v$. We compute connected components and node excesses as soon as the quiver is defined. On a quiver without non-simply-laced bonds on non-abelian nodes (assuming complete Higgsing), the excess of a unitary node $v \in V_{\text{gauge}}$ with simply-laced edges and no self-loops or hyperedges, together with the quaternionic dimensions of the Coulomb and Higgs branches, is given by

$$
e_v = \sum_{u \sim v} w_{uv} N_u - 2 N_v \, , \qquad \dim_{\mathbb{H}}\mathcal{M}_C(Q) = \sum_{v \in V_{\text{gauge}}} r_v - n_{\text{decouple}} + h_{\text{tw}} \, , \qquad \dim_{\mathbb{H}}\mathcal{M}_H(Q) = \frac{1}{2}\dim_{\mathbb{C}}\mathcal{R}_{\text{half}} - \dim(G) + n_{\text{decouple}} + h_{\text{free}} \, ,
$$

where $w_{uv}$ denotes the multiplicity of each bifundamental edge and $\dim(G) = \sum_{v \in V_{\text{gauge}}} \dim(\mathfrak{g}_v)$ counts the $\mathcal{N}=4$ vector multiplets, while $\mathcal{R}_{\text{half}}$ is the pseudo-real representation of all half-hypermultiplets. Here, $n_{\text{decouple}} \in \mathbb{Z}_{\ge 0}$ counts decoupled $\mathrm{U}(1)$ factors acting as the identity on all matter fields.

##### Parameters

- **`node_list`** (`list[QuiverNode | int | str | dict] | dict[str, Any] | str`): Sequence of vertex entries (integers $N$ become gauge $\mathrm{U}(N)$ nodes, while strings such as `"[SO(8)]"`, `"PSU(3)"`, or `"USp(4)"` are parsed by `QuiverNode.from_str`) or a quiver dictionary or string such as `"(1)-(2)-(3)-[4]"` when `edges_list` is `None`.
- **`edges_list`** (`list[tuple] | None`, default `None`): Sequence of edges `(u, v)` or `(u, v, weight)` (including charge tuples `(mult, q_u, q_v)` and self-loops `(u, u, weight)`) or multilinear hyperedge tuples.
- **`strict`** (`bool`, default `False`): If `True`, raises a `ValueError` whenever any gauge node is underbalanced ($e_v < 0$).
- **`graph_type`** (`str`, default `"A"`): Family label (`"A"` for unitary or special-unitary, `"OS"` for orthosymplectic).
- **`hyperedges`** (`Sequence[Any] | None`, default `None`): Sequence of multilinear hypermultiplet or half-hypermultiplet entries coupling three or more nodes.
- **`hs_kwargs`** (`dict[str, Any] | None`, default `None`): Options forwarded to `.hilbert_series()` and the branch-specific series methods unless overridden (when `node_list` is a dictionary, `"coulomb_hs_kwargs"` is also accepted).
- **`free_hypers`** (`int`, default `0`): Number $h_{\text{free}} \ge 0$ of decoupled Higgs-branch free hypermultiplets.
- **`free_twisted_hypers`** (`int`, default `0`): Number $h_{\text{tw}} \ge 0$ of decoupled Coulomb-branch twisted hypermultiplets.
- **`free_hypers_quotient`** (`Any`, default `None`): Abelian quotient acting on `free_hypers` (`None`, integer $k \ge 1$, tuple `(k_1, ..., k_r)`, or `{"orders": ..., "charges": ...}`).
- **`free_twisted_hypers_quotient`** (`Any`, default `None`): Abelian quotient acting on `free_twisted_hypers` (`None`, integer $k \ge 1$, tuple `(k_1, ..., k_r)`, or `{"orders": ..., "charges": ...}`).

##### Raises

- **`TypeError`**: If an entry of `node_list` cannot be converted into a `QuiverNode`.
- **`ValueError`**: If `free_hypers < 0`, `free_twisted_hypers < 0`, or `node_list` contains an invalid quiver string (as well as when `strict=True` encounters an underbalanced node with $e_v < 0$).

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
| `n` | `int` | Total number of vertices $\lvert V(Q)\rvert$ (gauge and flavor) in the quiver. |
| `nodes` | `list[QuiverNode]` | List of `QuiverNode` objects ordered by vertex index. |
| `nodes_data` | `list[QuiverNode]` | Alias for `nodes` returning `QuiverNode` objects in vertex order. |
| `ranks` | `dict[int, int]` | Dictionary `{node_id: r_v}` of Lie algebra ranks $r_v = \mathrm{rk}(\mathfrak{g}_v)$. |
| `N_dict` | `dict[int, int]` | Dictionary `{node_id: N_v}` of defining representation dimensions $N_v$. |
| `gauge_nodes` | `dict[int, QuiverNode]` | Dictionary `{node_id: QuiverNode}` of gauge nodes. |
| `flavor_nodes` | `dict[int, QuiverNode]` | Dictionary `{node_id: QuiverNode}` of flavor nodes. |
| `edges` | `EdgeList` | `EdgeList` of `(u, v, weight)` bonds and multilinear hyperedge tuples (can also be called as `q.edges()`). |
| `hyperedges` | `list[dict[str, Any]]` | List of multilinear hyperedge dictionaries (`nodes`, `multiplicity`, `charges`, `matter`, `reps`). |
| `free_hypers` | `int` | Number $h_{\text{free}} \ge 0$ of decoupled Higgs-branch free hypermultiplets (read/write). |
| `free_twisted_hypers` | `int` | Number $h_{\text{tw}} \ge 0$ of decoupled Coulomb-branch twisted hypermultiplets (read/write). |
| `free_hypers_quotient` | `int \| tuple[int, ...] \| dict[str, Any] \| None` | Normalized abelian quotient acting on `free_hypers`, or `None` (read/write). |
| `free_twisted_hypers_quotient` | `int \| tuple[int, ...] \| dict[str, Any] \| None` | Normalized abelian quotient acting on `free_twisted_hypers`, or `None` (read/write). |
| `hs_kwargs` | `dict[str, Any]` | Dictionary of options forwarded by default to Hilbert-series methods (read/write). |
| `status` / `classification` | `str` | Balance class (`'Good'`, `'Ugly'`, or `'Bad'`) from node excesses and monopole dimensions. |
| `is_good` / `is_ugly` / `is_bad` | `bool` | Tests checking whether `status` equals `'Good'`, `'Ugly'`, or `'Bad'`. |
| `excess` / `balances` | `dict[int, int \| float]` | Dictionary `{gauge_node_id: e_v}` of node excesses on all gauge vertices. |
| `ncc` | `int` | Number of connected components (including vertices coupled by hyperedges). |
| `dim_cb` / `coulomb_dim` | `int` | Quaternionic Coulomb-branch dimension $\dim_{\mathbb{H}}\mathcal{M}_C(Q)$ (`dim_cb` can also be called as `q.dim_cb()`). |
| `dim_hb` / `higgs_dim` | `int \| None` | Quaternionic Higgs-branch dimension $\dim_{\mathbb{H}}\mathcal{M}_H(Q)$, or `None` when undefined (`dim_hb` can also be called as `q.dim_hb()` when integer-valued). |
| `generating_partitions` | `list[list[int]]` | Partitions $\rho^{(a)}$ recovered along the legs of an unframed star quiver (`[]` if framed or non-star). |
| `decorations` | `dict[int, str]` | Mapping `{node_id: label}` of decorated vertices tracked during decorated quiver subtraction. |
| `decoration_groups` | `list[dict[str, Any]]` | Group dictionaries recording vertex sets and optional colors for decorated node orbits. |
| `is_stable` | `bool` | `True` if the quiver admits no non-trivial decays or fissions (an isolated conical singularity on $\mathcal{M}_C$). |
| `symmetries` | `SymmetryGroup` | Diagram automorphism group $\mathrm{Aut}(Q)$ in disjoint-cycle notation. |
| `subgroups` | `SubgroupList` | Subgroups $\Gamma \subseteq \mathrm{Aut}(Q)$ ordered by $\lvert \Gamma \rvert$. |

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

<a id="mqtools.Quiver.free_twisted_hypers"></a><a id="mqtools.Quiver.free_hypers_quotient"></a><a id="mqtools.Quiver.free_twisted_hypers_quotient"></a>

#### 1.2.1 Free-Sector & Quotient Properties

```python
Quiver.free_twisted_hypers: int

Quiver.free_hypers_quotient: Any

Quiver.free_twisted_hypers_quotient: Any
```

Whenever a theory carries decoupled singlets on either moduli branch, `free_twisted_hypers` shifts $\dim_{\mathbb{H}}\mathcal{M}_C$ and multiplies `.coulomb_hs()`, while `free_hypers_quotient` and `free_twisted_hypers_quotient` store the normalized abelian quotients $\mathbb{H}^h / G$ on those sectors. Trivial quotients ($k = 1$) normalize to `None`.

```python
import mqtools as mq

q_free = mq.Quiver.from_string("(1)-[2] + 2 free / Z2 + 1 twisted_free")
print(
    "free:",
    q_free.free_hypers,
    "quot:",
    q_free.free_hypers_quotient,
    "| twisted:",
    q_free.free_twisted_hypers,
    "tw_quot:",
    q_free.free_twisted_hypers_quotient,
)
print("dims (CB, HB):", (int(q_free.dim_cb), int(q_free.dim_hb)))
```

```text
free: 2 quot: 2 | twisted: 1 tw_quot: None
dims (CB, HB): (2, 3)
```

---

## 2. Quiver Builders and Classmethods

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
    free_twisted_hypers: int = 0,
    free_hypers_quotient: Any = None,
    free_twisted_hypers_quotient: Any = None,
) -> Quiver
```

`Quiver.from_string` constructs a quiver from string notation, where hyphens denote bifundamental edges and square brackets `[...]` mark flavor nodes. Classical and exceptional groups (including cyclic quotients such as `(PSU(3))` or `(U(3)/Z3)` together with $\mathrm{Spin}$, $\mathrm{O}^\pm$, and $\mathrm{Pin}^\pm$ global forms) can appear in the same chain with bond multiplicities and non-simply-laced arrows, as well as rank-$2$ tensor or adjoint self-loops such as `@adj`. Trailing `+ k free` and `+ k twisted_free` clauses (optionally quotiented by `/ Z{m}`) are combined with the keyword arguments below.

##### Parameters

- **`spec`** (`str`): Quiver string specification.
- **`strict`** (`bool`, default `False`): If `True`, raises a `ValueError` on underbalanced gauge nodes ($e_v < 0$).
- **`graph_type`** (`str`, default `"A"`): Quiver family label.
- **`hyperedges`** (`Sequence[Any] | None`, default `None`): Multilinear hyperedge specifications.
- **`hs_kwargs`** (`dict[str, Any] | None`, default `None`): Default options forwarded to Hilbert-series routines.
- **`free_hypers`** (`int`, default `0`): Decoupled Higgs-branch hypermultiplets added to any `+ k free` clause in `spec`.
- **`free_twisted_hypers`** (`int`, default `0`): Decoupled Coulomb-branch twisted hypermultiplets added to any `+ k twisted_free` clause in `spec`.
- **`free_hypers_quotient`** (`Any`, default `None`): Abelian quotient acting on `free_hypers`.
- **`free_twisted_hypers_quotient`** (`Any`, default `None`): Abelian quotient acting on `free_twisted_hypers`.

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

Given a Lie algebra or group label, `Quiver.from_dynkin` constructs either the finite or the untwisted affine Dynkin quiver of $\mathfrak{g}$, assigning comark ranks $N_i = k a_i^\vee$ (or uniform ranks $N_i = k$ when `unit_ranks=True` in the finite case; combining `unit_ranks=True` with `affine=True` raises a `ValueError`). For $k = 1$ in the affine case, every node is balanced and $\mathcal{M}_C(\mathfrak{g}^{(1)}) = \overline{\mathcal{O}}_{\min}(\mathfrak{g})$ has quaternionic dimension $h^\vee(\mathfrak{g}) - 1$.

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
    free_twisted_hypers: int = 0,
    free_hypers_quotient: Any = None,
    free_twisted_hypers_quotient: Any = None,
) -> Quiver
```

From an $n \times n$ matrix `adj_matrix` and a list `nodes` of $n$ vertices, `Quiver.from_adjacency` builds the quiver whose off-diagonal entries specify edge multiplicities or directed charge pairs $(q_u, q_v)$ (with `0` or `inf` marking absent edges) and whose diagonal entries attach adjoint self-loops.

##### Parameters

- **`adj_matrix`** (`Any`): Square $n \times n$ list or NumPy array of edge weights or directed charge pairs `(q_u, q_v)`.
- **`nodes`** (`list[QuiverNode | int | str | dict[str, Any]]`): Vertex specifications matched to the rows and columns of `adj_matrix`.
- **`strict`** (`bool`, default `False`): If `True`, raises a `ValueError` on underbalanced gauge nodes ($e_v < 0$).
- **`graph_type`** (`str`, default `"A"`): Quiver family label.
- **`hyperedges`** (`Sequence[Any] | None`, default `None`): Multilinear hyperedge specifications.
- **`hs_kwargs`** (`dict[str, Any] | None`, default `None`): Default options forwarded to Hilbert-series routines.
- **`free_hypers`** (`int`, default `0`): Decoupled Higgs-branch hypermultiplets ($h_{\text{free}} \ge 0$).
- **`free_twisted_hypers`** (`int`, default `0`): Decoupled Coulomb-branch twisted hypermultiplets ($h_{\text{tw}} \ge 0$).
- **`free_hypers_quotient`** (`Any`, default `None`): Abelian quotient acting on `free_hypers`.
- **`free_twisted_hypers_quotient`** (`Any`, default `None`): Abelian quotient acting on `free_twisted_hypers`.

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

We reconstruct a quiver from a dictionary containing `"nodes"` and `"edges"` (as produced by `.to_dict()`) using `Quiver.from_dict`.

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
    free_twisted_hypers: int = 0,
    free_hypers_quotient: Any = None,
    free_twisted_hypers_quotient: Any = None,
) -> Quiver
```

`Quiver.linear` connects a chain of gauge or flavor vertices in `nodes` with the bond multiplicities given in `edges` (using single bonds when omitted) and attaches flavor nodes at the vertex indices in `flavors`. Flavor indices out of range or an edge list of mismatched length raise a `ValueError`.

##### Parameters

- **`nodes`** (`list[int | str | QuiverNode | dict]`): Ordered spine vertices along the linear chain.
- **`flavors`** (`dict[int, int | str | QuiverNode | list] | None`, default `None`): Mapping `{spine_idx: flavor_spec}` attaching flavor vertices along the spine.
- **`edges`** (`list[int | tuple[int, int]] | None`, default `None`): Sequence of `len(nodes) - 1` bond multiplicities or charge pairs (defaults to $1$ on every link).
- **`strict`** (`bool`, default `False`): If `True`, raises a `ValueError` on underbalanced gauge nodes ($e_v < 0$).
- **`graph_type`** (`str`, default `"A"`): Quiver family label.
- **`hyperedges`** (`Sequence[Any] | None`, default `None`): Multilinear hyperedge specifications.
- **`hs_kwargs`** (`dict[str, Any] | None`, default `None`): Default options forwarded to Hilbert-series routines.
- **`free_hypers`** (`int`, default `0`): Decoupled Higgs-branch hypermultiplets ($h_{\text{free}} \ge 0$).
- **`free_twisted_hypers`** (`int`, default `0`): Decoupled Coulomb-branch twisted hypermultiplets ($h_{\text{tw}} \ge 0$).
- **`free_hypers_quotient`** (`Any`, default `None`): Abelian quotient acting on `free_hypers`.
- **`free_twisted_hypers_quotient`** (`Any`, default `None`): Abelian quotient acting on `free_twisted_hypers`.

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
    free_twisted_hypers: int = 0,
    free_hypers_quotient: Any = None,
    free_twisted_hypers_quotient: Any = None,
) -> Quiver
```

`Quiver.star` places the hub vertex `center` at index $0$ and attaches each outward chain in `legs` by single bifundamental edges.

##### Parameters

- **`center`** (`int | str | QuiverNode | dict`): Central hub vertex placed at node index $0$.
- **`legs`** (`list[list[int | str | QuiverNode | dict]]`): Outward leg chains ordered from the neighbor of node $0$ out to each leaf.
- **`strict`** (`bool`, default `False`): If `True`, raises a `ValueError` on underbalanced gauge nodes ($e_v < 0$).
- **`graph_type`** (`str`, default `"A"`): Quiver family label.
- **`hyperedges`** (`Sequence[Any] | None`, default `None`): Multilinear hyperedge specifications.
- **`hs_kwargs`** (`dict[str, Any] | None`, default `None`): Default options forwarded to Hilbert-series routines.
- **`free_hypers`** (`int`, default `0`): Decoupled Higgs-branch hypermultiplets ($h_{\text{free}} \ge 0$).
- **`free_twisted_hypers`** (`int`, default `0`): Decoupled Coulomb-branch twisted hypermultiplets ($h_{\text{tw}} \ge 0$).
- **`free_hypers_quotient`** (`Any`, default `None`): Abelian quotient acting on `free_hypers`.
- **`free_twisted_hypers_quotient`** (`Any`, default `None`): Abelian quotient acting on `free_twisted_hypers`.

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
    label: str | tuple[str, int],
    rank_or_scale: int | None = None,
    scale: int | None = None,
    *,
    n: int | None = None,
    k: int | None = None,
    twist: int = 1,
) -> Quiver
```

We construct the untwisted ($\ell = 1$) or twisted ($\ell \in \{2, 3\}$, `twist`) affine Dynkin quiver $k \cdot \mathfrak{g}^{(\ell)}$ with comark ranks $N_i = k a_i^\vee$ using `Quiver.affine`, which accepts either a single label such as `"E7"` or a Cartan series letter and rank passed separately. Unrecognized labels or scale factors $k \le 0$ raise a `ValueError`.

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

For a classical group $G \in \{\mathrm{SU}(N), \mathrm{SO}(2n), \mathrm{SO}(2n+1), \mathrm{USp}(2n), \mathrm{USp}'(2n)\}$, `Quiver.t_rho_sigma` constructs the $3\text{d}\ \mathcal{N}=4$ Gaiotto--Witten linear quiver $T_\rho^\sigma[G]$ from partitions $\rho$ and $\sigma$. Here, $\rho$ and $\sigma$ specify the electric and magnetic boundary conditions of D3-branes suspended between NS5- and D5-branes. When $\sigma$ is omitted, we set it to the trivial partition $[1^N]$ (or its $B/C/D$ counterpart) to obtain the full $T_\rho[G]$ tail with maximal flavor symmetry. For $G = \mathrm{SU}(N)$, the Coulomb and Higgs branches realize the nilpotent Slodowy intersections $\mathcal{M}_C = \mathcal{S}_\rho \cap \overline{\mathcal{O}}_{\sigma^T}$ and $\mathcal{M}_H = \mathcal{S}_\sigma \cap \overline{\mathcal{O}}_{\rho^T}$ inside $\mathfrak{sl}_N$, exchanged under $3\text{d}$ mirror symmetry by swapping $\rho \leftrightarrow \sigma$. Orthosymplectic theories instead alternate $\mathrm{SO}$ and $\mathrm{USp}$ nodes according to the Barbasch--Vogan duality map on $B$-, $C$-, and $D$-partitions. We can also assign orthogonal global forms independently on gauge and flavor vertices through `ortho_global_form` and `flavor_global_form`. Finally, setting `framed=False` unframes unitary chains by merging all flavor boxes into a single $\mathrm{U}(1)$ node under Crawley--Boevey addition.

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

For $G = \mathrm{SU}(N)$, `Quiver.t_su` constructs the linear quiver $T_\rho^\sigma[\mathrm{SU}(N)]$ of unitary nodes (or $T[\mathrm{SU}(N)]$ when an integer $N$ is passed as `rho`), whose Coulomb and Higgs branches realize $\mathcal{S}_\rho \cap \overline{\mathcal{O}}_{\sigma^T}$ and $\mathcal{S}_\sigma \cap \overline{\mathcal{O}}_{\rho^T}$ inside $\mathfrak{sl}_N$.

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

`Quiver.t_so_even` constructs the orthosymplectic chain of alternating $\mathrm{SO}$ and $\mathrm{USp}$ nodes for $T_\rho^\sigma[\mathrm{SO}(2n)]$ from an even integer $2n$ or a pair of $D$-partitions $(\rho, \sigma)$.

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

Given a $B$-partition `rho` of $2n + 1$ (or the even integer $2n$ for $T[\mathrm{USp}(2n)]$) and an optional $C$-partition `sigma` of $2n$, `Quiver.t_usp` builds the linear quiver of alternating $\mathrm{SO}$ and $\mathrm{USp}$ nodes for $T_\rho^\sigma[\mathrm{USp}(2n)]$.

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

We construct the linear quiver of alternating $\mathrm{SO}$ and $\mathrm{USp}$ nodes for $T_\rho^\sigma[\mathrm{SO}(2n + 1)]$ with `Quiver.t_so_odd` from a $C$-partition `rho` of $2n$ (or the odd integer $2n + 1$) and an optional $B$-partition `sigma` of $2n + 1$.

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

Under $S$-duality with twisted $\mathrm{USp}'(2n)$ boundary conditions, `Quiver.t_usp_prime` constructs the linear quiver for $T_\rho^\sigma[\mathrm{USp}'(2n)]$ from $C$-partitions `rho` and `sigma` of $2n$ (or the even integer $2n$).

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

`Quiver.star_quiver` gauges the common flavor node of a collection of $T_{\rho^{(a)}}[G]$ tails to form a Class $\mathcal{S}$ star quiver (unitary or orthosymplectic, depending on `central_node_type`). In the case of three maximal $\mathrm{SU}(3)$ punctures $\rho^{(1)} = \rho^{(2)} = \rho^{(3)} = [1^3]$, the $3\text{d}$ Coulomb branch reproduces the Higgs branch $\overline{\mathcal{O}}_{\min}(E_6)$ of the rank-$1$ $E_6$ Minahan--Nemeschansky SCFT ($\dim_{\mathbb{H}}\mathcal{M}_C = 11$).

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

## 3. Node, Matter & Framing Operations

<a id="mqtools.Quiver.add_node"></a>

### 3.1 `Quiver.add_node`

```python
Quiver.add_node(
    node_spec: QuiverNode | int | str | dict[str, Any],
) -> int
```

`Quiver.add_node` adds a gauge or flavor vertex at the next integer index, updating `.excess` and `.ncc`.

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

Removing `node_id` with `Quiver.remove_node` deletes all incident edges and multilinear hyperedges in place (or on a copy when `inplace=False`), relabels the remaining vertices to $0, \dots, n - 1$ unless `reindex=False`, and recomputes all node excesses.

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

In place on `self`, `Quiver.add_edge` adds or merges a two-node bond or self-loop (and also accepts hyperedges). Here, `.excess` is recomputed at once.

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

To couple three or more vertices, `Quiver.add_hyperedge` adds `multiplicity` copies of a full hypermultiplet (`matter="full"`) or a pseudo-real half-hypermultiplet (`matter="half"`, where we check $\prod_a \mathrm{FS}(R_a) = -1$) on `nodes`. Here, connected components are updated at the same time.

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

`Quiver.add_matter` couples hypermultiplets in representation `rep` (such as adjoint or rank-$2$ tensor and fundamental matter) of abelian charge `charge` to gauge vertex `node`. Rank-$2$ tensor and determinant hypermultiplets are stored as self-loops. Fundamental or antifundamental matter, on the other hand, attaches a flavor node whose defining dimension equals `count`.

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

We create an independent copy of a quiver (preserving all nodes and edges together with hyperedges and options) with `Quiver.copy`.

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

`Quiver.drop_zeros` removes every vertex with vanishing defining dimension (`N == 0`, while keeping rank-$0$ $\mathrm{SO}(1)$ and $\mathrm{O}^\pm(1)$ nodes of defining dimension $N = 1$), relabels the remaining vertices to $0, \dots, n - 1$ in all edges and `hs_kwargs`, and recomputes `.excess`.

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

`Quiver.frame` turns one or more gauge nodes in `node_ids` into flavor nodes (`is_flavor=True`), recomputing the node excesses on the returned copy (or in place when `inplace=True`). Unknown vertex indices raise a `KeyError`.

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

On a framed quiver of unitary nodes without flavor-incident hyperedges or self-loops charged under the overall $\mathrm{U}(1)$, `Quiver.unframe` merges all flavor nodes $[\mathrm{U}(M_f)]$ into a single $\mathrm{U}(1)$ gauge node—with bond multiplicity $m_e M_f$ on simply-laced edges of multiplicity $m_e$ (and root-length-weighted charges on non-simply-laced bonds), preserving $\mathcal{M}_H$ by Crawley--Boevey addition on simply-laced quivers and $\mathcal{M}_C$ after decoupling the overall $\mathrm{U}(1)$—or gauges the single flavor node `decouple_node`. Non-unitary quivers with framing raise a `ValueError` when `decouple_node` is `None`.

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

After an FI deformation, `Quiver.reset_rebalancing` clears the `is_rebalancing` markers so that inserted $\mathrm{U}(m)$ rebalancing nodes participate on the same footing as all other gauge nodes in further deformations.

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

Since free singlets factor out of the interacting cone, `Quiver.interacting_quiver` returns a copy of the quiver in which `free_hypers` is set to $0$.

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

<a id="mqtools.Quiver.set_decoration"></a>

### 3.12 `Quiver.set_decoration`

```python
Quiver.set_decoration(
    nodes: int | Sequence[int],
    label: str | int | None = "1",
    *,
    color: str | None = None,
) -> Quiver
```

For equal-rank vertices in `nodes`, `Quiver.set_decoration` records their `label` (or clears it if `label=None`) together with any `color` inside `.decorations` and `.decoration_groups`.

```python
import mqtools as mq

q = mq.Quiver("(1)-(2)-(1)").set_decoration([0, 2], label="1")
print("decorations:", q.decorations, "groups:", len(q.decoration_groups))
```

```text
decorations: {0: '1', 2: '1'} groups: 1
```

---

<a id="mqtools.Quiver.clear_decorations"></a>

### 3.13 `Quiver.clear_decorations`

```python
Quiver.clear_decorations() -> Quiver
```

Here, `Quiver.clear_decorations` drops all markers in place on `self`.

```python
import mqtools as mq

q = mq.Quiver("(1)-(2)-(1)").set_decoration([0, 2], label="1")
q.clear_decorations()
print("decorations:", q.decorations)
```

```text
decorations: {}
```

---

<a id="mqtools.Quiver.gauge_node"></a>

### 3.14 `Quiver.gauge_node`

```python
Quiver.gauge_node(node_id: int) -> Quiver
```

On a copy of `self`, `Quiver.gauge_node` promotes flavor vertex `node_id` into a gauge node (`[G] -> (G)`) and recomputes the node excesses.

```python
import mqtools as mq

q_gauged = mq.Quiver("(1)-(2)-[1]").gauge_node(2)
print([nd.label for nd in q_gauged.nodes], "dim_cb:", int(q_gauged.dim_cb))
```

```text
['U(1)', 'U(2)', 'U(1)'] dim_cb: 3
```

---

<a id="mqtools.Quiver.ungauge_node"></a>

### 3.15 `Quiver.ungauge_node`

```python
Quiver.ungauge_node(node_id: int) -> Quiver
```

Conversely, `Quiver.ungauge_node` turns gauge vertex `node_id` into a flavor node (`(G) -> [G]`) on a copy of `self`. Here, `.excess` is refreshed right away.

```python
import mqtools as mq

q_ung = mq.Quiver("(1)-(2)").ungauge_node(1)
print([nd.label for nd in q_ung.nodes], "flavor ids:", list(q_ung.flavor_nodes))
```

```text
['U(1)', '[U(2)]'] flavor ids: [1]
```

---

<a id="mqtools.Quiver.fold"></a>

### 3.16 `Quiver.fold`

```python
Quiver.fold(
    orbits: Sequence[Sequence[int]],
    *,
    copy_quiver: bool = True,
    clear_folded_decoration: bool = False,
) -> Quiver
```

Along disjoint vertex orbits in `orbits`, `Quiver.fold` identifies equal-rank legs into short-root non-simply-laced vertices by diagrammatic folding (see [`fold_quiver`](core.md#mqtools.fold_quiver)).

```python
import mqtools as mq

qf = mq.Quiver.affine("D4").fold([[0, 1, 3]])
print("n:", qf.n, "edges:", qf.edges)
```

```text
n: 3 edges: [(0, 1, (1, 1, 3)), (1, 2, 1)]
```

---

<a id="mqtools.Quiver.fuse"></a>

### 3.17 `Quiver.fuse`

```python
Quiver.fuse(
    other: Quiver | str,
    flavor_node_self: int,
    flavor_node_other: int,
) -> Quiver
```

`Quiver.fuse` identifies compatible flavor vertices `flavor_node_self` on `self` and `flavor_node_other` on `other` and gauges their common flavor group (`[G] -> (G)`); see [`fuse_quivers`](deformations.md#mqtools.fuse_quivers).

```python
import mqtools as mq

qf = mq.Quiver("1-[2]").fuse("1-[2]", 1, 1)
print([nd.label for nd in qf.nodes], "dim_cb:", int(qf.dim_cb))
```

```text
['U(1)', 'U(2)', 'U(1)'] dim_cb: 3
```

---

## 4. Balance Classification, Node Excess & Connectivity

<a id="mqtools.Quiver.classify_quiver"></a>

### 4.1 `Quiver.classify_quiver`

```python
Quiver.classify_quiver() -> str
```

From the node excesses $e_v$ and the conformal dimensions $\Delta(\mathbf{m})$ of monopole fluxes supported on connected gauge subquivers, `Quiver.classify_quiver` classifies the quiver as `"Good"` ($\Delta > 1/2$), `"Ugly"` ($\min \Delta = 1/2$), or `"Bad"` ($\min \Delta \le 0$); see [`classify_quiver`](core.md#mqtools.classify_quiver).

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

We recompute the balance excess $e_v$ on every gauge node with `Quiver.compute_excess`, returning `{gauge_node_id: e_v}`.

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

For a vertex index `node_idx`, `Quiver.get_node_excess` returns the node excess $e_v$ on a gauge node and `None` on a flavor node.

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

`Quiver.validate_excess` checks whether $e_v \ge 0$ holds locally on every gauge node (without testing collective monopoles on subquivers). We can pass `strict=True` to raise a `ValueError` whenever any gauge node has $e_v < 0$.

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

`Quiver.compute_connection` labels each connected component (`"0"`, `"1"`, $\dots$) on `node.cluster` (including vertices linked by multilinear hyperedges) and returns the component count `.ncc`.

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

When a quiver has more than one connected component, `Quiver.connected_components` splits it into separate `Quiver` objects ordered by their smallest vertex index in $Q$ and relabeled from $0$ to $n_c - 1$.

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

`Quiver.adjacency_matrix` returns the $n \times n$ `float64` NumPy matrix whose $(u, v)$ entry sums the directed bond weights $\sum_c m_c q_u^{(c)}$ (setting absent off-diagonal entries to `absent_value`).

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

`Quiver.get_adj_matrix` returns the $n \times n$ adjacency matrix as a nested Python list of floats, with `0.0` on the diagonal (when no self-loops are present) and `inf` on absent off-diagonal edges.

```python
import mqtools as mq

q = mq.Quiver("(1)-(2)")
print(q.get_adj_matrix())
```

```text
[[0.0, 1.0], [1.0, 0.0]]
```

---

## 5. Star Quivers, Dynkin Shapes & Cut-Vertex Factorization

<a id="mqtools.Quiver.is_star_shaped"></a>

### 5.1 `Quiver.is_star_shaped`

```python
Quiver.is_star_shaped() -> bool
```

`Quiver.is_star_shaped` checks whether the quiver is a connected, simply-laced tree without hyperedges or free hypermultiplets and with at most one vertex of degree at least $3$.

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

On a star or linear quiver, `Quiver.find_center_node` returns the index of the multivalent hub of degree at least $3$ (or the vertex of largest defining dimension $N_v$ along a chain, returning `None` when two or more vertices have degree at least $3$).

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

We obtain the number of vertices along each outward leg in ascending order with `Quiver.get_legs_lengths`.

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

For `"E6"`, `"E7"`, or `"E8"`, `Quiver.is_e_shaped` checks whether the quiver is an unframed star-shaped quiver whose sorted leg lengths match $(1, 2, 2)$, $(1, 2, 3)$, or $(1, 2, 4)$, respectively.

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

On an unframed quiver of unitary nodes without hyperedges or free hypermultiplets, `Quiver.is_scaled_affine` checks whether $\gcd_{v \in V} N_v = k > 1$ divides all ranks down to an untwisted affine Dynkin quiver $\mathfrak{g}^{(1)}$ ($Q \cong k \cdot \mathfrak{g}^{(1)}$).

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

Along each leg of length $L$ in an unframed unitary or orthosymplectic star quiver, `Quiver.get_generating_partitions` recovers the integer partitions $\rho^{(a)}$ of the $T_{\rho^{(a)}}[G]$ tails in $O(L)$ steps—from consecutive rank drops on unitary legs, and by backward rank-difference dynamic programming over `SO_even`, `SO_odd`, and `USp` (including `USp_prime` legs) on orthosymplectic tails—while returning `[]` on framed or non-star quivers.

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

`Quiver.find_cut_vertices` returns the set of cut vertices in the gauge subquiver (including multilinear hyperedge couplings).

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

When factorizing the monopole sum along cut vertices, `Quiver.get_best_cut_vertex` selects the vertex in the gauge subquiver whose removal splits its connected component into the most branches, breaking ties in favor of pivots attached to bad or collapsible Hall--Littlewood $T_\rho[G]$ tails, higher pivot rank when $T_\rho[G]$ tails are present, and the lowest node index. If no cut vertex exists, it gives `None`.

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

Around a chosen `cut_vertex`, `Quiver.decompose_branches` partitions the connected component into the vertex sets of its attached branches (each keeping `cut_vertex`).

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

Whenever two or more branches attached to `cut_vertex` are isomorphic, `Quiver.group_isomorphic_branches` groups their vertex sets into `(representative_branch, mappings)` classes so that Coulomb-branch factorization computes identical leg factors only once.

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

## 6. Isomorphism, Hashing & Diagram Automorphisms

<a id="mqtools.Quiver.get_wl_hash"></a>

### 6.1 `Quiver.get_wl_hash`

```python
Quiver.get_wl_hash(
    include_rebalancing: bool = True,
    include_free_hypers: bool = True,
    include_decoration: bool = True,
) -> str
```

`Quiver.get_wl_hash` computes the $32$-character Weisfeiler--Lehman hash of the quiver in hexadecimal form (including rebalancing nodes, `free_hypers`, and node decorations unless disabled).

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
    include_decoration: bool = True,
) -> bool
```

`Quiver.is_isomorphic` checks whether `self` and `other` are isomorphic as labeled quivers (matching Lie groups and global forms together with bond multiplicities and directed charges, as well as rebalancing nodes, `free_hypers`, and decoration groups when enabled).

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

Depending on `up_to_isomorphism`, `Quiver.equals` checks whether `self` and `other` match up to vertex relabeling (`True`) or at fixed vertex indices (`False`).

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
    include_decoration: bool = True,
) -> SymmetryGroup
```

On the vertices of $Q$, `Quiver.get_symmetries` computes the diagram automorphism group $\mathrm{Aut}(Q)$ of permutations preserving group types and edge multiplicities as a [`SymmetryGroup`](core.md#mqtools.SymmetryGroup) in disjoint-cycle notation. Setting `include_rebalancing=False` ignores `is_rebalancing` flags.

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

Ordered by $\lvert \Gamma \rvert$, all subgroups $\Gamma \subseteq \mathrm{Aut}(Q)$ are collected by `Quiver.get_subgroups`, where isomorphic subgroups in distinct conjugacy classes stay separate since they act with different cycle structures under quiver wreathing. Let us check $E_6^{(1)}$ below.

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

`Quiver.find_all_subgroups` is an alias for [`Quiver.get_subgroups`](#mqtools.Quiver.get_subgroups), returning the [`SubgroupList`](core.md#mqtools.SubgroupList) of all subgroups $\Gamma \subseteq \mathrm{Aut}(Q)$.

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
    refined: bool | Sequence[int] | set[int] | str | None = None,
    *,
    warn: bool = True,
    **kwargs: Any,
) -> Any
```

`Quiver.hilbert_series` computes the Hilbert series up to degree `order` in $t$ on the chosen `branch` (Coulomb or Higgs, wreathed, or both branches together), merging any options stored in `self.hs_kwargs` with keyword arguments passed to the call. For $\mathrm{SQED}(2) = \mathrm{U}(1) - [\mathrm{U}(2)]$, $3\text{d}$ mirror symmetry identifies both branches with $\mathbb{C}^2 / \mathbb{Z}_2$, whose series reads $(1 + t)/(1 - t)^2 = 1 + 3t + 5t^2 + 7t^3 + \mathcal{O}(t^4)$.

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
    refined: bool | Sequence[int] | set[int] | str | None = None,
    *,
    cyclic_quotient: int | Sequence[int] | Mapping[int, int] | None = None,
    baryonic_flux: Mapping[int, int] | Sequence[int] | bool | None = None,
    method: str = "auto",
    warn: bool = True,
    **kwargs: Any,
) -> Any
```

`Quiver.coulomb_hs` computes the Coulomb-branch Hilbert series $\mathrm{HS}_C(Q; t, \mathbf{z})$ up to degree `order`. Under `method="auto"`, the monopole formula collapses bad or long recognized $T_\rho[G]$ tails by Hall--Littlewood gluing and delegates standalone $T_\rho^\sigma[G]$ or $[\mathrm{SO}(2N+1)]$-bridged chains to the dual root-lattice sum; setting `method="monopole"` forces lattice summation on every gauge node, whereas `method="hall_littlewood"` collapses all recognized $T_\rho[G]$ tails. On orthosymplectic quivers with recognized $T_\rho[G]$ tails, `refined=True` keeps continuous Hall--Littlewood Cartan fugacities `x{head}` together with the discrete $\mathbb{Z}_2$ fugacity `w`, while `refined="w"` (or `method="monopole"`) refines by `w` alone. Here, `cyclic_quotient` sums over $\mathbb{Z}_k$ flux cosets, and `baryonic_flux` fixes a background $\mathrm{U}(1)_B$ flux or introduces baryonic fugacities on $\mathrm{SU}(N)$ gauge nodes (see [`hilbert_series_coulomb_branch`](hilbert_series.md#mqtools.hilbert_series_coulomb_branch)).

##### Parameters

- **`order`** (`int | float`, default `10`): Maximum truncation degree in $t$.
- **`refined`** (`bool | Sequence[int] | set[int] | str | None`, default `None`): Keeps topological fugacities on unitary nodes—or continuous Hall--Littlewood tail fugacities `x{head}` together with `w` on orthosymplectic quivers—when `True`, restricts refinement to a vertex subset, or tracks the $\mathbb{Z}_2$ parity fugacity alone when `"w"` (`None` inherits `self.hs_kwargs.get("refined", False)`).
- **`cyclic_quotient`** (`int | Sequence[int] | Mapping[int, int] | None`, default `None`): Cyclic center-quotient magnetic flux coset selector ($k \ge 1$, vertex sequence, or `{node_id: divisor}` mapping).
- **`baryonic_flux`** (`Mapping[int, int] | Sequence[int] | bool | None`, default `None`): Background baryonic $\mathrm{U}(1)_B$ flux `{node_id: m_B}` or baryonic fugacity selector on $\mathrm{SU}(N)$ gauge nodes.
- **`method`** (`str`, default `"auto"`): Coulomb-branch evaluation mode (`"auto"`, `"monopole"`, or `"hall_littlewood"`).
- **`warn`** (`bool`, default `True`): Issues `MqtoolsWarning` notices on ugly or bad balance or mixed orthosymplectic-unitary refinement.
- **`**kwargs`** (`Any`): Additional options forwarded to [`hilbert_series_coulomb_branch`](hilbert_series.md#mqtools.hilbert_series_coulomb_branch).

```python
import mqtools as mq

q_star = mq.Quiver.star("SU(2)", [[1], [1], [1], [1]])
print("SU(2) star   :", q_star.coulomb_hs(order=2))
print("Z2 quotient  :", q_star.coulomb_hs(order=2, cyclic_quotient=2))
print(
    "SU(2)-[4] B=1:",
    mq.Quiver("(SU(2))-[4]").coulomb_hs(order=2, baryonic_flux={0: 1}),
)
```

```text
SU(2) star   : 1 + 12*t + 156*t**2
Z2 quotient  : 1 + 28*t + 300*t**2
SU(2)-[4] B=1: t**2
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

`Quiver.higgs_hs` computes the Higgs-branch Hilbert series $\mathrm{HS}_H(Q; t, \mathbf{x})$ up to degree `order` from the Molien--Weyl integral over the maximal torus of the gauge group. Non-simply-laced quivers without a Lagrangian Higgs branch in $3\text{d}$ return `None` (raising an `MqtoolsWarning` when `warn=True`).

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
    refined: bool | Sequence[int] | set[int] | str | None = None,
    branch: str = "coulomb",
    subgroup: Any = None,
    *,
    cyclic_quotient: int | Sequence[int] | Mapping[int, int] | None = None,
    method: str = "auto",
    warn: bool = True,
    **kwargs: Any,
) -> Any
```

For a subgroup $\Gamma \subseteq \mathrm{Aut}(Q)$, `Quiver.wreathed_hs` computes the Coulomb- or Higgs-branch Hilbert series of the wreathed quiver $Q \rtimes \Gamma$ with gauge group $(\prod_v G_v) \rtimes \Gamma$. When `group` is omitted, we take $\Gamma = \mathrm{Aut}(Q)$. Finite-group names such as $\mathbb{Z}_2$ or $S_3$ instead select matching entries from `self.subgroups`, whereas a single integer argument sets the expansion degree while keeping $\Gamma = \mathrm{Aut}(Q)$. On the Coulomb branch, gauging $\Gamma$ folds topological and Hall--Littlewood tail fugacities onto $\Gamma$-orbits (collapsing $\Gamma$-orbits of recognized $T_\rho[G]$ tails by Pólya cycle substitution under `method="auto"` or `"hall_littlewood"`, and summing over $\mathbb{Z}_k$ center-quotient cosets when `cyclic_quotient` is set) and requires a vanishing cohomology class $[\delta s_0] = 0 \in H^2(\Gamma, \mathrm{Hom}(\Lambda_{\text{top}}, \mathbb{F}_2))$ whenever $\Gamma$ reverses edges of odd multiplicity. If $[\delta s_0] \neq 0$, the routine raises a `ValueError` signaling the discrete anomaly (see [`hilbert_series_coulomb_branch_wreathed`](hilbert_series.md#mqtools.hilbert_series_coulomb_branch_wreathed)). On the Higgs branch, the Molien--Weyl integral averages twisted characters over the elements of $\Gamma$. Let us check this on the $\mathrm{SU}(2)$ star quiver with four $\mathrm{U}(1)$ legs, where wreathing three legs by $S_3$ after gauging the diagonal $\mathbb{Z}_2$ center recovers the minimal $\mathfrak{g}_2$ orbit ($[t^1]\,\mathrm{HS}_C = 14$).

##### Parameters

- **`group`** (`Any`, default `None`): Subgroup $\Gamma \subseteq \mathrm{Aut}(Q)$ to wreath by (`None` selects $\mathrm{Aut}(Q)$; passing an integer or float positionally sets `order`).
- **`order`** (`int | float`, default `10`): Maximum truncation degree in $t$.
- **`refined`** (`bool | Sequence[int] | set[int] | str | None`, default `None`): Keeps orbit-folded global-symmetry fugacities when `True` or restricted to a vertex subset, or tracks the discrete $\mathbb{Z}_2$ parity fugacity alone on orthosymplectic quivers when `"w"`.
- **`branch`** (`str`, default `"coulomb"`): Moduli branch selector (`"coulomb"`, `"higgs"`, or `"both"`).
- **`subgroup`** (`Any`, default `None`): Alias for `group`.
- **`cyclic_quotient`** (`int | Sequence[int] | Mapping[int, int] | None`, default `None`): Cyclic center-quotient magnetic flux coset selector on the Coulomb branch.
- **`method`** (`str`, default `"auto"`): Coulomb-branch evaluation mode (`"auto"`, `"monopole"`, or `"hall_littlewood"`).
- **`warn`** (`bool`, default `True`): Issues `MqtoolsWarning` notices when balance or refinement warnings arise.
- **`**kwargs`** (`Any`): Additional options forwarded to the branch-specific wreathed Hilbert-series routine.

```python
import mqtools as mq

q_star = mq.Quiver.star("SU(2)", [[1], [1], [1], [1]])
print("SU(2) star / S3   :", q_star.wreathed_hs(group="S3", order=2))
print(
    "(SU(2) star/Z2)/S3:",
    q_star.wreathed_hs(group="S3", order=2, cyclic_quotient=2),
)
```

```text
SU(2) star / S3   : 1 + 6*t + 56*t**2
(SU(2) star/Z2)/S3: 1 + 14*t + 104*t**2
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

Given `order` and the treewidth bounds `dp_width_threshold` and `dp_state_threshold`, `Quiver.estimate_hs_complexity` determines whether Coulomb-branch summation selects depth-first search (`True`) or dynamic programming over graph separators (`False`).

```python
import mqtools as mq

q_chain = mq.Quiver("(1)-(2)-(3)-[4]")
print("DFS selected:", q_chain.estimate_hs_complexity(order=4))
```

```text
DFS selected: False
```

---

<a id="mqtools.Quiver.hall_littlewood_hs"></a>

### 7.6 `Quiver.hall_littlewood_hs`

```python
Quiver.hall_littlewood_hs(
    order: int | float = 10,
    refined: bool | Sequence[int] | set[int] | str | None = None,
    *,
    cyclic_quotient: int | Sequence[int] | Mapping[int, int] | None = None,
    baryonic_flux: Mapping[int, int] | Sequence[int] | bool | None = None,
    warn: bool = True,
    **kwargs: Any,
) -> Any
```

`Quiver.hall_littlewood_hs` computes the Coulomb-branch Hilbert series with `method="hall_littlewood"` in [`hilbert_series_coulomb_branch`](hilbert_series.md#mqtools.hilbert_series_coulomb_branch). Each recognized $T_{\rho^{(a)}}[G_u]$ tail attached to a pivot gauge node $u$ is collapsed into a closed Hall--Littlewood gluing factor

$$
\mathcal{H}_{\rho^{(a)}}^{G_u^\vee}\!\left(\mathbf{m}_u;\, \mathbf{y}_a, t\right) = t^{\delta(\mathbf{m}_u)}\, (1 - t)^{\mathrm{rk}(G_u)}\, K_{\rho^{(a)}}^{G_u^\vee}(\mathbf{y}_a; t)\, \Psi_{G_u^\vee}^{\mathbf{m}_u}\!\left(\mathbf{a}_{\rho^{(a)}}(t^{1/2}, \mathbf{y}_a);\, t\right) \, ,
$$

while standalone $T_\rho^\sigma[G]$ and $[\mathrm{SO}(2N+1)]$-bridged chains are summed over the dual root lattice through [`t_rho_sigma_coulomb_hs`](hilbert_series.md#mqtools.t_rho_sigma_coulomb_hs). Here, $K_{\rho^{(a)}}^{G_u^\vee}$ is the nilpotent Slodowy plethystic factor and $\Psi_{G_u^\vee}^{\mathbf{m}_u}$ denotes the unnormalized dual Hall--Littlewood polynomial at pivot flux $\mathbf{m}_u$. On orthosymplectic quivers, `refined=True` retains both the continuous tail Cartan fugacities `x{head}` and the discrete $\mathbb{Z}_2$ fugacity `w` ($w^2 = 1$), whereas `refined="w"` keeps `w` alone.

##### Parameters

- **`order`** (`int | float`, default `10`): Maximum truncation degree in $t$.
- **`refined`** (`bool | Sequence[int] | set[int] | str | None`, default `None`): Keeps topological and continuous Hall--Littlewood tail fugacities when `True` (or `"w"` for discrete $\mathbb{Z}_2$ parity alone; `None` inherits `self.hs_kwargs.get("refined", False)`).
- **`cyclic_quotient`** (`int | Sequence[int] | Mapping[int, int] | None`, default `None`): Cyclic center-quotient magnetic flux coset selector ($k \ge 1$, vertex sequence, or `{node_id: divisor}` mapping).
- **`baryonic_flux`** (`Mapping[int, int] | Sequence[int] | bool | None`, default `None`): Background baryonic $\mathrm{U}(1)_B$ flux `{node_id: m_B}` or baryonic fugacity selector on $\mathrm{SU}(N)$ gauge nodes.
- **`warn`** (`bool`, default `True`): Issues `MqtoolsWarning` notices on balance or mixed refinement regimes.
- **`**kwargs`** (`Any`): Additional options forwarded to [`hilbert_series_coulomb_branch`](hilbert_series.md#mqtools.hilbert_series_coulomb_branch).

```python
import mqtools as mq

q_e6 = mq.Quiver.star_quiver([[1, 1, 1]] * 3)
q_osp = mq.Quiver(
    ["SO(2)", "USp(2)", "SO(6)", "USp(2)", "SO(2)", "USp(8)"],
    [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),
        (2, 5),
        (5, 5, (1, 1, "antisymmetric")),
    ],
)
print("E6 star HL :", q_e6.hall_littlewood_hs(order=2))
print("Osp HL fugs:", q_osp.hall_littlewood_hs(order=1, refined=True).fugacities)
print("Osp w-only :", q_osp.hall_littlewood_hs(order=1, refined="w"))
```

```text
E6 star HL : 1 + 78*t + 2430*t**2
Osp HL fugs: (w, x1, x3)
Osp w-only : 1 + (8*w + 7)*t
```

---

## 8. Subquivers, Subtractions, Quotients & FI Deformations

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

`Quiver.subquivers` enumerates induced [`SubQuiver`](deformations.md#mqtools.SubQuiver) subquivers containing `k` vertices (or between `min_nodes` and `max_nodes` vertices).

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
    include_submultiplicity: bool | None = None,
    include_exotic_slices: bool | None = None,
    allow_bad_quivers: bool = False,
    decorated: bool = False,
    branch: str = "coulomb",
    keep_free_loops: bool = False,
    reframe: bool | None = None,
    include_node_merging: bool = True,
    rebalancing_mode: str = "unitary",
    warn: bool = True,
) -> Any
```

After unframing any framed unitary components by Crawley--Boevey addition on the Coulomb branch, `Quiver.available_subtractions` finds all Kraft--Procesi, decorated, or Higgs-branch subtractions (controlled by `decorated` and `branch`) and returns a [`SubtractionMatchList`](deformations.md#mqtools.SubtractionMatchList).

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
    include_submultiplicity: bool | None = None,
    include_exotic_slices: bool | None = None,
    allow_bad_quivers: bool = False,
    decorated: bool = False,
    branch: str = "coulomb",
    keep_free_loops: bool = False,
    reframe: bool | None = None,
    include_node_merging: bool = True,
    rebalancing_mode: str = "unitary",
    warn: bool = True,
) -> Any
```

Given a slice label or match object in `target` (or a slice quiver in `template`), `Quiver.subtract` performs Kraft--Procesi, decorated (`decorated=True`), or Higgs-branch (`branch="higgs"`) subtraction. When neither argument is provided, it returns all `(slice_name, child_quiver)` pairs.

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

We scan rescaled Dynkin subquivers $m \cdot T$ (both finite and affine) for RG flows preserving $\dim_{\mathbb{H}}\mathcal{M}_H(Q)$ with `Quiver.available_deformations`, returning a [`SubtractionMatchList`](deformations.md#mqtools.SubtractionMatchList).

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

Given either a rescaled Dynkin subquiver $m \cdot T$ (`target`) or FI couplings on unitary nodes (`fi_nodes`) subject to $\sum_i \zeta_i N_i = 0$, `Quiver.deform` subtracts $m \cdot T$ and rebalances with $\mathfrak{u}(m)$ carrying $\ell_c(\mathbf{t})$ Kac--Tits adjoint loops for $m \ge 2$ (or `free_hypers` for $m = 1$), preserving $\dim_{\mathbb{H}}\mathcal{M}_H(Q)$. When no single subquiver or FI vector is specified, it returns all `(slice_name, multiplicity, ir_quiver)` triples.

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
    allow_bad_quivers: bool = False,
    framed: bool | None = None,
    warn: bool = True,
) -> Any
```

`Quiver.available_quotients` finds all hyperkähler quotients $\mathcal{M}_C(Q) /\!\!/\!\!/ G_F$ along legs obeying the External Leg and Junction rules on unitary or orthosymplectic quivers (including product-group and framed orthosymplectic quotients).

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
    return_union: bool = True,
    framed: bool | None = None,
    warn: bool = True,
) -> Any
```

When a flavor group label or match index is passed through `templates` or `target`, `Quiver.quotient` constructs the hyperkähler quotient $\mathcal{M}_C(Q) /\!\!/\!\!/ G_F$ of quaternionic dimension $\dim_{\mathbb{H}}\mathcal{M}_C(Q) - \dim G_F$, returning a [`QuiverUnion`](core.md#mqtools.QuiverUnion) on multi-cone outcomes when `return_union=True` (or all `(group_name, result)` pairs when no single target is specified).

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
    *,
    mode: str | None = None,
    branch: str | None = None,
    wreathing: Any = None,
    mitosis: bool | None = None,
    transitive_reduction: bool | None = None,
    **kwargs: Any,
) -> Any
```

`Quiver.hasse_diagram` stratifies the Coulomb or Higgs branch (`branch`, choosing Kraft--Procesi subtraction, decorated subtraction, decay and fission, or Higgs subtraction through `mode`, together with optional wreathing, mitosis, or quotients) to construct the [`HasseDiagram`](diagrams.md#mqtools.HasseDiagram) of symplectic leaves up to isomorphism. In the case of $T[\mathrm{SU}(4)]$, the nilpotent cone $\mathcal{N}_{\mathfrak{sl}_4}$ stratifies into $5$ leaves ordered by the partitions of $4$.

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

Starting from the $\mathrm{UV}$ quiver, `Quiver.deformer_diagram` constructs the RG-flow [`DeformerDiagram`](diagrams.md#mqtools.DeformerDiagram) of FI deformations preserving $\dim_{\mathbb{H}}\mathcal{M}_H(Q)$ (running the breadth-first search when `build=True`).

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

<a id="mqtools.Quiver.available_decorated_subtractions"></a>

### 8.11 `Quiver.available_decorated_subtractions`

```python
Quiver.available_decorated_subtractions(
    rank_limit: int | None = None,
    algebra: str | list[str] | None = None,
    keep_connected: bool = False,
    *,
    templates: Any = None,
    include_kleinian: bool = True,
    include_submultiplicity: bool = True,
    include_exotic_slices: bool = True,
    include_node_merging: bool = True,
    allow_bad_quivers: bool = False,
    rebalancing_mode: str = "unitary",
    warn: bool = True,
) -> Any
```

`Quiver.available_decorated_subtractions` finds all decorated Coulomb-branch subtractions and node-merging transitions on `self`; see [`available_decorated_subtractions`](deformations.md#mqtools.available_decorated_subtractions).

```python
import mqtools as mq

q_c2 = mq.Quiver.affine("C2", scale=2)
print(q_c2.available_decorated_subtractions().transitions)
```

```text
['c2']
```

---

<a id="mqtools.Quiver.decorated_subtract"></a>

### 8.12 `Quiver.decorated_subtract`

```python
Quiver.decorated_subtract(
    target: Any = None,
    rank_limit: int | None = None,
    algebra: str | list[str] | None = None,
    keep_connected: bool = False,
    *,
    template: Quiver | None = None,
    mapping: dict[int, int] | None = None,
    templates: Any = None,
    include_kleinian: bool = True,
    include_submultiplicity: bool = True,
    include_exotic_slices: bool = True,
    include_node_merging: bool = True,
    allow_bad_quivers: bool = False,
    rebalancing_mode: str = "unitary",
    warn: bool = True,
) -> Any
```

`Quiver.decorated_subtract` performs a decorated Coulomb-branch subtraction or decorated node merge on `self`; see [`decorated_subtract`](deformations.md#mqtools.decorated_subtract).

```python
import mqtools as mq

q_c2 = mq.Quiver.affine("C2", scale=2)
print(q_c2.decorated_subtract("c2").ranks)
```

```text
{0: 1, 1: 1, 2: 1}
```

---

<a id="mqtools.Quiver.available_higgs_subtractions"></a>

### 8.13 `Quiver.available_higgs_subtractions`

```python
Quiver.available_higgs_subtractions(
    rank_limit: int | None = None,
    algebra: str | list[str] | None = None,
    keep_connected: bool = False,
    *,
    keep_free_loops: bool = False,
    reframe: bool | None = None,
    warn: bool = True,
) -> Any
```

On a unitary quiver, `Quiver.available_higgs_subtractions` lists all minimal degenerations of the Higgs branch (see [`available_higgs_subtractions`](deformations.md#mqtools.available_higgs_subtractions)).

```python
import mqtools as mq

print(mq.t_su(3).available_higgs_subtractions().transitions)
```

```text
['a2']
```

---

<a id="mqtools.Quiver.higgs_subtract"></a>

### 8.14 `Quiver.higgs_subtract`

```python
Quiver.higgs_subtract(
    target: Any = None,
    rank_limit: int | None = None,
    algebra: str | list[str] | None = None,
    keep_connected: bool = False,
    *,
    keep_free_loops: bool = False,
    reframe: bool | None = None,
    warn: bool = True,
) -> Any
```

To stratify $\mathcal{M}_H(Q)$, `Quiver.higgs_subtract` subtracts a minimal root subquiver on the Crawley--Boevey graph (see [`higgs_subtract`](deformations.md#mqtools.higgs_subtract)).

```python
import mqtools as mq

child = mq.t_su(3).higgs_subtract("a2")
print("child dim_hb:", int(child.dim_hb))
```

```text
child dim_hb: 1
```

---

<a id="mqtools.Quiver.namikawa_weyl_group"></a>

### 8.15 `Quiver.namikawa_weyl_group`

```python
Quiver.namikawa_weyl_group(
    *,
    branch: str = "higgs",
    rank_limit: int | None = None,
) -> dict[str, Any]
```

From the codimension-$1$ Kleinian surface slices at the top of the Hasse diagram on `branch`, `Quiver.namikawa_weyl_group` obtains the Namikawa--Weyl reflection group $W_{\text{Nam}}$. Details appear under [`namikawa_weyl_group`](deformations.md#mqtools.namikawa_weyl_group).

```python
import mqtools as mq

info = mq.t_su(3).namikawa_weyl_group()
print(info["label"], "order:", info["order"])
```

```text
S3 order: 6
```

---

<a id="mqtools.Quiver.quotient_subtract"></a>

### 8.16 `Quiver.quotient_subtract`

```python
Quiver.quotient_subtract(
    templates: Any = None,
    rank_limit: int = 10,
    keep_connected: bool = False,
    *,
    target: Any = None,
    algebra: str | list[str] | None = None,
    mapping: dict[int, int] | None = None,
    return_all: bool = False,
    return_union: bool = True,
    framed: bool | None = None,
    warn: bool = True,
) -> Any
```

As an alias for [`Quiver.quotient`](#mqtools.Quiver.quotient), `Quiver.quotient_subtract` calls [`quotient_subtract`](deformations.md#mqtools.quotient_subtract).

```python
import mqtools as mq

q_sub = mq.Quiver.affine("E6").quotient_subtract("SU(2)")
print("dim_cb:", int(q_sub.dim_cb))
```

```text
dim_cb: 8
```

---

<a id="mqtools.Quiver.hk_quotient"></a>

### 8.17 `Quiver.hk_quotient`

```python
Quiver.hk_quotient(
    group: str,
    other: Quiver | str | None = None,
    *,
    mode: str = "auto",
    **kwargs: Any,
) -> Any
```

On $\mathcal{M}_C$, `Quiver.hk_quotient` takes the hyperkähler quotient by `group` for `self`, or for the diagonal action on `self` and `other` when `other` is given (see [`hk_quotient`](deformations.md#mqtools.hk_quotient)).

```python
import mqtools as mq

q_hk = mq.Quiver.affine("E6").hk_quotient("SU(2)")
print("dim_cb:", int(q_hk.dim_cb))
```

```text
dim_cb: 8
```

---

<a id="mqtools.Quiver.decay_and_fission"></a>

### 8.18 `Quiver.decay_and_fission`

```python
Quiver.decay_and_fission(
    *,
    max_depth: int | None = None,
    **kwargs: Any,
) -> Any
```

Without inserting rebalancing nodes, `Quiver.decay_and_fission` builds the Coulomb-branch [`HasseDiagram`](diagrams.md#mqtools.HasseDiagram) of `self` using [`decay_and_fission`](deformations.md#mqtools.decay_and_fission).

```python
import mqtools as mq

hd = mq.t_su(3).decay_and_fission()
print("leaves:", len(hd), "edges:", len(hd.edges))
```

```text
leaves: 3 edges: 2
```

---

<a id="mqtools.Quiver.decay_fission"></a>

### 8.19 `Quiver.decay_fission`

```python
Quiver.decay_fission(
    *,
    max_depth: int | None = None,
    **kwargs: Any,
) -> Any
```

Here, `Quiver.decay_fission` provides a short alias for [`Quiver.decay_and_fission`](#mqtools.Quiver.decay_and_fission).

```python
import mqtools as mq

print("leaves:", len(mq.t_su(3).decay_fission()))
```

```text
leaves: 3
```

---

<a id="mqtools.Quiver.available_decays"></a>

### 8.20 `Quiver.available_decays`

```python
Quiver.available_decays(**kwargs: Any) -> list[Any]
```

For single-component degenerations $Q \to Q'$, `Quiver.available_decays` collects every elementary transition on `self` as a [`DecayTransition`](deformations.md#mqtools.DecayTransition) object.

```python
import mqtools as mq

print([d.slice for d in mq.t_su(3).available_decays()])
```

```text
['a2']
```

---

<a id="mqtools.Quiver.available_fissions"></a>

### 8.21 `Quiver.available_fissions`

```python
Quiver.available_fissions(**kwargs: Any) -> list[Any]
```

By contrast, rank-conserving splittings $Q \to Q_1 \otimes Q_2$ are listed by `Quiver.available_fissions` as [`DecayTransition`](deformations.md#mqtools.DecayTransition) entries. Here, each transition records two disconnected factors.

```python
import mqtools as mq

fs = mq.Quiver.affine("A1", scale=2).available_fissions()
print([(f.slice, len(f.children)) for f in fs])
```

```text
[('A1', 2)]
```

---

<a id="mqtools.Quiver.is_isolated_singularity"></a>

### 8.22 `Quiver.is_isolated_singularity`

```python
Quiver.is_isolated_singularity() -> bool
```

We check whether $\mathcal{M}_C(Q)$ is an isolated conical symplectic singularity with `Quiver.is_isolated_singularity`, which agrees with `.is_stable` and [`is_isolated_singularity`](deformations.md#mqtools.is_isolated_singularity).

```python
import mqtools as mq

q_e6 = mq.Quiver.affine("E6")
print("stable:", q_e6.is_stable, "isolated:", q_e6.is_isolated_singularity())
```

```text
stable: True isolated: True
```

---

<a id="mqtools.Quiver.maximal_legs"></a>

### 8.23 `Quiver.maximal_legs`

```python
Quiver.maximal_legs(group: str | None = None) -> list[Any]
```

Along external tails of `self`, `Quiver.maximal_legs` finds all balanced [`PolymerizationLeg`](deformations.md#mqtools.PolymerizationLeg) chains, filtering by `group` whenever a group label is given.

```python
import mqtools as mq

legs = mq.Quiver.affine("E6").maximal_legs()
print(len(legs), [leg.group for leg in legs])
```

```text
3 ['SU(3)', 'SU(3)', 'SU(3)']
```

---

<a id="mqtools.Quiver.available_polymerizations"></a>

### 8.24 `Quiver.available_polymerizations`

```python
Quiver.available_polymerizations(
    other: Quiver | str | None = None,
) -> list[dict[str, Any]]
```

`Quiver.available_polymerizations` lists all valid leg pairings for chain polymerization with `other` (`other is not None`) or cyclic polymerization on `self` (`other is None`).

```python
import mqtools as mq

q_e6 = mq.Quiver.affine("E6")
print("chain pairings:", len(q_e6.available_polymerizations(q_e6)))
```

```text
chain pairings: 18
```

---

<a id="mqtools.Quiver.polymerize"></a>

### 8.25 `Quiver.polymerize`

```python
Quiver.polymerize(
    other: Quiver | str | None = None,
    group: str | None = None,
    **kwargs: Any,
) -> Quiver
```

When `other` is supplied, `Quiver.polymerize` fuses `self` with `other` by chain polymerization, whereas `other=None` runs cyclic polymerization on `self` (see [`polymerize_quivers`](deformations.md#mqtools.polymerize_quivers)).

```python
import mqtools as mq

q_e6 = mq.Quiver.affine("E6")
print("dim_cb:", int(q_e6.polymerize(q_e6, "SU(3)").dim_cb))
```

```text
dim_cb: 14
```

---

<a id="mqtools.Quiver.chain_polymerize"></a>

### 8.26 `Quiver.chain_polymerize`

```python
Quiver.chain_polymerize(
    other: Quiver | str,
    group: str | None = None,
    **kwargs: Any,
) -> Quiver
```

Between compatible external legs of `self` and `other`, `Quiver.chain_polymerize` gauges the diagonal subgroup of `group`, as documented under [`chain_polymerize`](deformations.md#mqtools.chain_polymerize).

```python
import mqtools as mq

q_e6 = mq.Quiver.affine("E6")
print("dim_cb:", int(q_e6.chain_polymerize(q_e6, "SU(3)").dim_cb))
```

```text
dim_cb: 14
```

---

<a id="mqtools.Quiver.cyclic_polymerize"></a>

### 8.27 `Quiver.cyclic_polymerize`

```python
Quiver.cyclic_polymerize(
    group: str | None = None,
    **kwargs: Any,
) -> Quiver
```

Along two disjoint balanced legs of `self`, we gauge the diagonal subgroup of `group` with `Quiver.cyclic_polymerize` (see [`cyclic_polymerize`](deformations.md#mqtools.cyclic_polymerize)). Here, `extend=True` first splits a shared central hub.

```python
import mqtools as mq

q_s4 = mq.Quiver.star_quiver([[1, 1, 1], [1, 1, 1], [1, 1, 1], [1, 1, 1]])
print("dim_cb:", int(q_s4.cyclic_polymerize("SU(3)", extend=True).dim_cb))
```

```text
dim_cb: 8
```

---

<a id="mqtools.Quiver.quiver_extend"></a>

### 8.28 `Quiver.quiver_extend`

```python
Quiver.quiver_extend(
    peak_node: int | None = None,
    **kwargs: Any,
) -> Quiver
```

At a shared central $\mathrm{U}(k)$ vertex (`peak_node`), `Quiver.quiver_extend` splits the hub into a $\mathrm{U}(k) - \mathrm{U}(k)$ bond; see [`quiver_extend`](deformations.md#mqtools.quiver_extend).

```python
import mqtools as mq

q_ext = mq.Quiver.affine("E6").quiver_extend()
print("n:", q_ext.n, "dim_cb:", int(q_ext.dim_cb))
```

```text
n: 8 dim_cb: 14
```

---

<a id="mqtools.Quiver.available_additions"></a>

### 8.29 `Quiver.available_additions`

```python
Quiver.available_additions(
    slice_name: str | Sequence[str] | None = None,
    *,
    rebalancing_node: int | None = None,
    rank_limit: int = 8,
) -> list[tuple[str, Quiver]]
```

`Quiver.available_additions` enumerates bottom-up Kraft--Procesi additions `(slice_label, parent_quiver)` on `self`; see [`available_additions`](deformations.md#mqtools.available_additions).

```python
import mqtools as mq

adds = mq.Quiver.affine("A2").available_additions("A1^(1)")
print("count:", len(adds))
```

```text
count: 2
```

---

<a id="mqtools.Quiver.add_slice"></a>

### 8.30 `Quiver.add_slice`

```python
Quiver.add_slice(
    slice_name: str | Quiver,
    *,
    rebalancing_node: int | None = None,
    return_all: bool = False,
) -> Quiver | list[Quiver]
```

`Quiver.add_slice` grows `self` upward by adding the elementary slice `slice_name` onto a $\mathrm{U}(1)$ vertex; see [`add_slice`](deformations.md#mqtools.add_slice).

```python
import mqtools as mq

grown = mq.Quiver.affine("A2").add_slice("A1^(1)")
print("grown dim_cb:", int(grown.dim_cb))
```

```text
grown dim_cb: 3
```

---

<a id="mqtools.Quiver.identify_slice"></a>

### 8.31 `Quiver.identify_slice`

```python
Quiver.identify_slice() -> str | None
```

`Quiver.identify_slice` returns the elementary slice symbol (such as `"a2"`, `"c2"`, or `"ag2"`) if `self` is isomorphic to an elementary slice quiver, or `None` otherwise; see [`identify_elementary_slice`](generation.md#mqtools.identify_elementary_slice).

```python
import mqtools as mq

print(mq.Quiver.affine("A2").identify_slice())
```

```text
a2
```

---

<a id="mqtools.Quiver.brane_lock_cones"></a>

### 8.32 `Quiver.brane_lock_cones`

```python
Quiver.brane_lock_cones(
    lock_sets: Sequence[Sequence[int]] | None = None,
) -> Any
```

`Quiver.brane_lock_cones` decomposes the Higgs branch of a linear $\mathrm{U}/\mathrm{SU}$ quiver into a [`QuiverUnion`](core.md#mqtools.QuiverUnion) by NS5-brane locking; see [`brane_lock_cones`](deformations.md#mqtools.brane_lock_cones).

```python
import mqtools as mq

q_lin = mq.Quiver.linear(["SU(2)", "SU(2)"], flavors={0: 2, 1: 2})
qu = q_lin.brane_lock_cones()
print("cones:", qu.n_cones, "dim_cb:", qu.dim_cb)
```

```text
cones: 1 dim_cb: 6
```

---

<a id="mqtools.Quiver.coulomb_orbifold"></a>

### 8.33 `Quiver.coulomb_orbifold`

```python
Quiver.coulomb_orbifold(
    quotient_order: int,
    *,
    cycle_nodes: Sequence[int] | None = None,
) -> Quiver
```

`Quiver.coulomb_orbifold` applies a diagrammatic cyclic $\mathbb{Z}_q$ (`quotient_order = q`) Coulomb-branch orbifold on an active subset `cycle_nodes` of $\mathrm{U}(1)$ gauge nodes (scaling internal or flavor bonds by $q$ and directed lace factors into neighboring gauge nodes by $q_u \mapsto q\,q_u$, without requiring a graph cycle); see [`coulomb_orbifold_quiver`](deformations.md#mqtools.coulomb_orbifold_quiver).

```python
import mqtools as mq

q_orb = mq.Quiver.affine("A3").coulomb_orbifold(2)
print("n:", q_orb.n, "dim_cb:", int(q_orb.dim_cb))
```

```text
n: 4 dim_cb: 3
```

---

## 9. Plotting, LaTeX/Mathematica Export & Saving to Disk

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

With `Quiver.plot`, we draw the quiver in Matplotlib, where circles denote gauge nodes and squares denote flavor nodes. Here, `label` selects $N_v$, $r_v$, the group label, the vertex index, or $e_v$. Through `node_color`, vertex fills accept LaTeX color mixes or RGB values, applied either to all nodes or by vertex index and algebra family. Whenever multilinear hyperedges are present, a filled central dot joins each incident vertex by solid lines for full hypermultiplets and dashed lines for half-hypermultiplets. Along non-simply-laced bonds, arrows point from the long root to the short root. We can also draw into an existing axis passed in `ax`. In non-interactive scripts, setting `show=False` and `return_fig=True` returns the Matplotlib figure without opening a window.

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

`Quiver.summary` returns a two-line summary showing the quiver string together with $(\dim_{\mathbb{H}}\mathcal{M}_C, \dim_{\mathbb{H}}\mathcal{M}_H)$ and the balance status with node excesses.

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

`Quiver.to_tikz` exports the quiver as a LaTeX `tikzpicture` environment (writing it to `filename` when provided). Unless overridden by `node_color`, orthogonal and symplectic vertices use red and blue fills, where custom colors accept LaTeX mixes or RGB/hex values per node or algebra family. When `show_excess=True`, the excess $e_v$ is printed beside each gauge node.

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

Depending on `tikz`, `Quiver.to_latex` returns either a TikZ diagram (`tikz=True`, forwarding keyword options to `.to_tikz()`) or a LaTeX math string (`tikz=False`) for inline equations.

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

`Quiver.to_mathematica` exports the nodes and adjacency matrix of the quiver, together with its edges, hyperedges, and `free_hypers` count, as a Mathematica `Association` string.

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

`Quiver.to_dict` converts the quiver into a dictionary of nodes and edges (including `free_hypers` and `hs_kwargs` when non-empty). With `compact=True`, vertices are written as group strings such as `"U(1)"`.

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

`Quiver.to_json` returns a JSON string representing the quiver when `path` is `None`, or writes the JSON file to `path` and returns the destination filename.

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

We write the quiver to a pickle file on disk (gzip-compressed when `compress=True`) with `Quiver.to_pickle`.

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

`Quiver.save` writes the quiver and `hs_kwargs` to a `.mqdb` archive (or JSON or pickle from `path`) and returns the saved path.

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
