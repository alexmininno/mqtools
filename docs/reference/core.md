# API Reference: Core Quivers, Topology, Automorphisms & Export

This reference page documents the core data structures (`QuiverNode`, `EdgeList`, `CoreQuiver`, `Quiver`), physical balance and moduli-space dimension evaluators, topological and automorphism analyzers (`SymmetryGroup`, `SubgroupList`), Matplotlib visualization routines, LaTeX TikZ exporters, symbolic variable constructors, and `MqtoolsWarning` controls.

For conceptual workflows and multi-panel figures, see [Guide 1: Quiver Construction & Manipulation](../guides/01_quiver_construction.md) and [Guide 2: Topology, Balance & Automorphisms](../guides/02_topology_and_symmetries.md).

---

## 1. Core Quiver Data Structures

### `QuiverNode`

```python
class mqtools.QuiverNode(
    rank: int | str | None = None,
    is_flavor: bool = False,
    is_rebalancing: bool = False,
    excess_number: int | float | None = None,
    cluster: str | None = None,
    algebra: str = "U",
    epsilon: int | None = None,
    *,
    N: int | None = None,
    global_form: str | None = None,
    discrete_theta: str | int | bool | None = None,
    label: str | None = None,
)
```

Metadata container for a single gauge or flavor vertex $v \in V(Q)$ in a $3\text{d}\ \mathcal{N}=4$ quiver graph.

#### Parameters

- **`rank`** (`int | str`, default `0`): Cartan rank $r_v$ of the node, or a string node specification (such as `"U(2)"`, `"[SU(3)]"`, `"SO(8)"`, `"Spin(7)"`, `"O-(4)"`, `"USp(4)"`, `"G2"`), which is parsed automatically on initialization.
- **`is_flavor`** (`bool`, default `False`): `True` if the node represents a background flavor group $F_v$, `False` if it represents a dynamical gauge group $G_v$.
- **`excess_number`** (`int | float | None`, default `None`): Cached Gaiotto--Witten node excess $e_v$ (`None` for flavor nodes).
- **`cluster`** (`str | None`, default `None`): Connected component cluster identifier assigned by `compute_connection`.
- **`algebra`** (`str`, default `"U"`): Canonical Lie algebra family (`"U"`, `"SU"`, `"SO"`, `"USp"`, `"G2"`, `"F4"`, `"E6"`, `"E7"`, or `"E8"`).
- **`epsilon`** (`int`, default `0`): Parity bit $\epsilon \in \{0, 1\}$ distinguishing even orthogonal $\mathfrak{so}(2r)$ ($\epsilon = 0$) from odd orthogonal $\mathfrak{so}(2r+1)$ ($\epsilon = 1$) when `algebra == "SO"`.
- **`N`** (`int | None`, default `None`): Explicit defining representation dimension $N_v$. When `None`, derived from `(algebra, rank, epsilon)` as follows:

$$
N_v = \begin{cases}
r_v & \text{if } \text{algebra} = \text{"U"}, \\
r_v + 1 & \text{if } \text{algebra} = \text{"SU"}, \\
2r_v + \epsilon & \text{if } \text{algebra} = \text{"SO"}, \\
2r_v & \text{if } \text{algebra} = \text{"USp"}, \\
7, 26, 27, 56, 248 & \text{for } G_2, F_4, E_6, E_7, E_8.
\end{cases}
$$

- **`is_rebalancing`** (`bool`, default `False`): Flag marking $\mathfrak{u}(m)$ nodes introduced to restore gauge balance during Fayet--Iliopoulos (FI) or Kraft--Procesi quiver subtractions.
- **`global_form`** (`str | None`, default `None`): Optional global Lie group form (`"O"`, `"O+"`, `"O-"`, `"Spin"`, `"Pin+"`, `"Pin-"`).
- **`discrete_theta`** (`str | int | bool | None`, default `None`): Optional discrete theta angle or parity sign (`"+"`/`0` vs. `"-"`/`1`).
- **`label`** (`str | None`, default `None`): Optional string node specification used when deserializing a JSON node dictionary `{"label": "..."}`.

#### Attributes & Properties

- **`N`** (`int`): Defining representation dimension $N_v$ (writable; mutating `node.N` updates `node.rank` and `node.epsilon` in tandem).
- **`label`** (`str`): Canonical ASCII label (`"U(3)"`, `"[U(4)]"`, `"SO(8)"`, `"Spin(7)"`, etc.).
- **`latex`** (`str`): LaTeX math string (`r"\mathrm{U}(3)"`, `r"[\mathrm{SO}(8)]"`, etc.).
- **`to_dict() -> dict[str, Any]`**: Serialize the node into a JSON-compatible dictionary executable via `QuiverNode(**d)`.

#### Classmethods

- **`QuiverNode.from_str(spec: str) -> QuiverNode`**: Parse a string specification (`"U(2)"`, `"[SU(3)]"`, `"SO(5)"`, `"Spin(7)"`, `"O+(4)"`, `"Pin+(4)"`, `"USp(4)"`, `"G2"`, `"2"`, `"[3]"`) into a `QuiverNode`.

```python
import mqtools as mq

node = mq.QuiverNode.from_str("[SO(8)]")
print(node.label, node.algebra, node.rank, node.N, node.is_flavor, node.latex)
```

```text
[SO(8)] SO 4 8 True [\mathrm{SO}(8)]
```

---

### `EdgeList`

```python
class mqtools.EdgeList(iterable=())
```

Subclass of `list[tuple[int, int, Any]]` returned by `Quiver.edges`. Stores canonicalized undirected edges `(u, v, weight)` with $u \le v$ and provides rich Jupyter HTML table rendering via `_repr_html_()`.

---

### `CoreQuiver`

<a id="CoreQuiver"></a><a id="mqtools.CoreQuiver"></a><a id="mqtools.QuiverCollection"></a>

```python
class mqtools.CoreQuiver(
    node_list: list[QuiverNode | int | str | dict[str, Any]] | dict[str, Any],
    edges_list: list[tuple[int, int] | tuple[int, int, Any] | Any] | None = None,
    graph_type: str = "A",
    hyperedges: Sequence[Any] | None = None,
    hs_kwargs: dict[str, Any] | None = None,
    free_hypers: int = 0,
)
```

Base graph-theoretic quiver container backed by a `networkx.Graph` (`self.graph`). Manages vertex insertion, canonical edge and hyperedge storage, adjacency matrices, deep copying, and zero-rank node pruning (`drop_zeros`). Inherited by `Quiver`.

#### Key Attributes & Methods

- **`graph`** (`networkx.Graph`): Underlying graph whose vertices store `QuiverNode` instances under `graph.nodes[i]["data"]` and whose edges store multiplicity/charge weights under `graph.edges[u, v]["weight"]`.
- **`n`** (`int`): Total number of nodes $|V(Q)|$.
- **`nodes`** (`list[QuiverNode]`): Ordered list of `QuiverNode` instances.
- **`edges`** (`EdgeList`): Canonical list of `(u, v, weight)` edge triples and `((u_1, ..., u_p), multiplicity, charges, matter, reps)` multi-node hyperedge tuples.
- **`hyperedges`** (`list[dict[str, Any]]`): Active multi-node hyperedge specifications `{"nodes": tuple[int, ...], "multiplicity": int, "charges": tuple[int, ...], "matter": str, "reps": tuple[str, ...]}`.
- **`add_node(node: QuiverNode | int | str) -> int`**: Append a node and return its integer vertex index.
- **`add_edge(u_or_spec: Any, v_or_mult: Any = None, weight: Any = 1, *, charges: Sequence[int] | None = None, matter: str | None = None, reps: Sequence[str | None] | None = None) -> CoreQuiver`**: Add a 2-node edge, self-loop, or multi-node hyperedge and return `self`.
- **`add_hyperedge(nodes: Sequence[int], multiplicity: int = 1, *, charges: Sequence[int] | None = None, matter: str = "half", reps: Sequence[str] | str | None = None) -> dict[str, Any]`**: Attach a multi-node hypermultiplet or half-hypermultiplet hyperedge across `nodes`.
- **`add_matter(node: int, rep: str = "adjoint", count: int = 1, *, charge: int = 1, traceless: bool = False, flavor_algebra: str = "U") -> CoreQuiver`**: Attach `count` hypermultiplets in representation `rep` (`"adjoint"`, `"antisymmetric"`, `"symmetric"`, `"determinant"`, `"fundamental"`, or `"antifundamental"`) to `node`.
- **`to_dict() -> dict[str, Any]`** / **`from_dict(data: dict[str, Any], **kwargs) -> CoreQuiver`**: Serialize to or reconstruct from a JSON-compatible quiver dictionary `{"nodes": [...], "edges": [...]}`.
- **`adjacency_matrix() -> np.ndarray`** / **`get_adj_matrix() -> list[list[int]]`**: Return the $n \times n$ symmetric adjacency matrix $A_{uv}$ (with $A_{uu} = 2 m_{\text{loop}}$ on self-loops).
- **`copy() -> Self`**: Return an independent deep copy of the quiver.
- **`drop_zeros(inplace: bool = True) -> Self`**: Remove nodes with `rank == 0` and re-index remaining nodes contiguously from $0$ to $n - 1$.

---

### `Quiver` {: #mqtools.Quiver }

<a id="quiver"></a><a id="mqtools.Quiver.add_matter"></a><a id="mqtools.Quiver.add_hyperedge"></a>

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

Primary $3\text{d}\ \mathcal{N}=4$ magnetic quiver class subclassing `CoreQuiver`. Evaluates node excesses $e_v$ and connected components upon initialization, and binds physical diagnostics, Hilbert series evaluators, deformation engines, Hasse diagram constructors, Matplotlib plotting, and LaTeX TikZ export as instance methods and properties.

#### Parameters

- **`node_list`** (`list[QuiverNode | int | str | dict] | str`):
  - If a `str` (e.g., `"(1)-(2)-(3)-[4]"` or `"[SO(8)]-(USp(4))-(SO(4))-(USp(2))"`), parsed via the linear quiver String DSL.
  - If a sequence, each element is converted to a `QuiverNode` (integers $N$ become gauge $\mathfrak{u}(N)$ nodes; strings are parsed via `QuiverNode.from_str`).
- **`edges_list`** (`list[tuple] | None`, default `None`): Sequence of `(u, v)` or `(u, v, weight)` tuples.
- **`strict`** (`bool`, default `False`): If `True`, raises a `ValueError` during initialization if any gauge node is underbalanced ($e_v < 0$).
- **`graph_type`** (`str`, default `"A"`): Family tag (`"A"` for unitary/special-unitary, `"OS"` for orthosymplectic). Promoted to `"OS"` when any node has `algebra in ("SO", "USp")`.
- **`hyperedges`** (`Sequence[Any] | None`, default `None`): Optional sequence of multi-node hyperedge specifications.
- **`hs_kwargs`** (`dict[str, Any] | None`, default `None`): Optional default keyword configuration inherited across all Hilbert series evaluations (`hilbert_series`, `hilbert_series_coulomb_branch`, `hilbert_series_coulomb_branch_wreathed`, `hilbert_series_higgs_branch`, `hilbert_series_higgs_branch_wreathed`, `q.hilbert_series()`, `q.coulomb_hs()`, `q.higgs_hs()`, `q.wreathed_hs()`, and `rec.compute_hs()`). Explicit arguments passed to any Hilbert series call override `q.hs_kwargs`.
- **`free_hypers`** (`int`, default `0`): Count of decoupled gauge-singlet free hypermultiplets accompanying the quiver (contributes `+free_hypers` to `dim_hb` and $(1 - t^{1/2})^{-2\,\text{free\_hypers}}$ to `higgs_hs`).

#### Factory Classmethods

- **`Quiver.from_string(quiver_str: str, *, strict: bool = False) -> Quiver`** (alias: `Quiver.from_str`)
- **`Quiver.from_dynkin(algebra: str | tuple[str, int], n: int | None = None, *, affine: bool = True, k: int = 1, unit_ranks: bool = False) -> Quiver`**
- **`Quiver.from_adjacency(adj_matrix: Sequence[Sequence[Any]], nodes: Sequence[Any], *, strict: bool = False, graph_type: str = "A") -> Quiver`**
- **`Quiver.t_rho_sigma(rho=None, sigma=None, algebra="SU", n=None, framed=True, *, ortho_global_form=None, flavor_global_form=None) -> Quiver`**
- **`Quiver.t_su(rho, sigma=None, *, n=None) -> Quiver`**
- **`Quiver.t_so_even(rho, sigma=None, *, n=None, ortho_global_form=None, flavor_global_form=None) -> Quiver`**
- **`Quiver.t_usp(rho, sigma=None, *, n=None, ortho_global_form=None, flavor_global_form=None) -> Quiver`**
- **`Quiver.t_so_odd(rho, sigma=None, *, n=None, ortho_global_form=None, flavor_global_form=None) -> Quiver`**
- **`Quiver.t_usp_prime(rho, sigma=None, *, n=None, ortho_global_form=None, flavor_global_form=None) -> Quiver`**
- **`Quiver.star_quiver(partitions, central_node_type="U", *, algebra=None, ortho_global_form=None, flavor_global_form=None, central_global_form=None, central_discrete_theta=None) -> Quiver`**

#### Physical & Topological Properties and Methods

- **`q.status`** / **`q.classification`** / **`q.classify_quiver()`** $\to$ `str`: Balance classification (`'Good'`, `'Ugly'`, or `'Bad'`).
- **`q.is_good`**, **`q.is_ugly`**, **`q.is_bad`** $\to$ `bool`: Boolean balance predicates.
- **`q.excess`** / **`q.balances`** / **`q.compute_excess()`** $\to$ `dict[int, int | float]`: Mapping `{gauge_node_id: e_i}`.
- **`q.get_node_excess(node_idx: int)`** $\to$ `int | float | None`: Excess $e_i$ of a single node (`None` for flavor nodes).
- **`q.validate_excess(strict: bool = False)`** $\to$ `bool`: `True` if all gauge nodes satisfy $e_i \ge 0$.
- **`q.dim_cb`** / **`q.coulomb_dim`** $\to$ `int`: Quaternionic Coulomb branch dimension $\dim_{\mathbb{H}}\mathcal{M}_C(Q)$ (`q.dim_cb` is an `int` subclass that can also be called as `q.dim_cb()`).
- **`q.dim_hb`** / **`q.higgs_dim`** $\to$ `int | None`: Quaternionic Higgs branch dimension $\dim_{\mathbb{H}}\mathcal{M}_H(Q)$, or `None` (with an `MqtoolsWarning`) when undefined.
- **`q.free_hypers`** (`int`): Number of decoupled gauge-singlet free hypermultiplets attached to `q`; **`q.interacting_quiver() -> Quiver`** returns an independent deep copy with `free_hypers = 0`.
- **`q.frame(node_ids: int | list[int], inplace: bool = False) -> Quiver`**: Convert gauge node(s) into flavor node(s).
- **`q.unframe(decouple_node: int | None = None) -> Quiver`**: Map a framed unitary quiver with $\mathrm{U}(N)$ flavor nodes to its unframed Crawley--Boevey form by absorbing all flavor nodes into a single $\mathrm{U}(1)$ gauge node with edge weights $w f_i$ (or convert a single flavor node `decouple_node` into a gauge node).
- **`q.reset_rebalancing(inplace: bool = False) -> Quiver`**: Clear `is_rebalancing` flags on all nodes.
- **`q.compute_connection() -> int`**: Assign component cluster IDs and return the number of connected components `q.ncc`.
- **`q.connected_components() -> list[Quiver]`**: Decompose `q` into a list of standalone connected-component `Quiver` instances (preserving node metadata, edges, induced hyperedges, and per-branch `free_hypers`).
- **`q.is_star_shaped() -> bool`**, **`q.find_center_node() -> int | None`**, **`q.get_legs_lengths() -> list[int]`**, **`q.is_e_shaped(algebra: str) -> bool`**, **`q.is_scaled_affine() -> bool`**, **`q.get_generating_partitions() -> list[list[int]]`** (`q.generating_partitions`).
- **`q.get_wl_hash(include_rebalancing: bool = True, include_free_hypers: bool = True) -> str`**, **`q.is_isomorphic(other: Quiver, include_rebalancing: bool = True, include_free_hypers: bool = True) -> bool`**, **`q.equals(other: Quiver, up_to_isomorphism: bool = True) -> bool`**.
- **`q.get_symmetries()`** (`q.symmetries`) $\to$ `SymmetryGroup`, **`q.get_subgroups()`** / **`q.find_all_subgroups()`** (`q.subgroups`) $\to$ `SubgroupList`.
- **`q.hilbert_series(...)`**, **`q.coulomb_hs(...)`**, **`q.higgs_hs(...)`**, **`q.wreathed_hs(...)`**: Bound Hilbert series evaluators.
- **`q.available_subtractions(...)`**, **`q.subtract(...)`**, **`q.available_deformations(...)`**, **`q.deform(...)`**, **`q.available_quotients(...)`**, **`q.quotient(...)`**, **`q.subquivers(...)`**, **`q.hasse_diagram(...)`**, **`q.deformer_diagram(...)`**.
- **`q.plot(...)`**, **`q.to_tikz(...)`**, **`q.to_latex(...)`**, **`q.to_mathematica()`**, **`q.summary()`**.

---

## 2. Construction & Matter Functions

### `add_matter` {: #mqtools.add_matter }

```python
mqtools.add_matter(
    quiver: Quiver,
    node: int,
    rep: str = "adjoint",
    count: int = 1,
    *,
    charge: int = 1,
    traceless: bool = False,
    flavor_algebra: str = "U",
) -> Quiver
```

Functional wrapper around `Quiver.add_matter`. Attaches `count` hypermultiplets transforming in representation `rep` (`"adjoint"` / `"adj"`, `"antisymmetric"` / `"asym"`, `"symmetric"` / `"sym"`, `"determinant"` / `"det"`, `"fundamental"` / `"fund"`, or `"antifundamental"` / `"antifund"`) with abelian charge `charge` to vertex `node`, recomputes node excesses and connected components, and returns `quiver`.

---

### `dynkin_quiver`

```python
mqtools.dynkin_quiver(
    algebra: str | tuple[str, int],
    n: int | None = None,
    *,
    affine: bool = False,
    k: int = 1,
    unit_ranks: bool = False,
) -> Quiver
```

Construct a finite (`affine=False`) or untwisted affine (`affine=True`) Dynkin quiver for `algebra`. Accepts Cartan strings (`"A3"`, `"B3"`, `"C3"`, `"D4"`, `"E6"`, `"E7"`, `"E8"`, `"F4"`, `"G2"`), `(series, rank)` tuples, or physics group labels (`"SU(4)"`, `"SO(8)"`, `"SO(7)"`, `"USp(6)"`). Node ranks are multiplied by the integer scaling factor $k \ge 1$ (and set to uniform $1 \cdot k$ across all finite Dynkin nodes when `unit_ranks=True`).

---

### `affine_dynkin_quiver`

```python
mqtools.affine_dynkin_quiver(
    algebra: str | tuple[str, int],
    n: int | None = None,
    *,
    k: int = 1,
) -> Quiver
```

Construct the untwisted affine Dynkin quiver $k \cdot \mathfrak{g}^{(1)}$ whose node ranks equal $k\,a_i^\vee$, where $a_i^\vee$ are the dual Kac comarks of $\mathfrak{g}^{(1)}$. For $k = 1$, $\mathcal{M}_C(\mathfrak{g}^{(1)}) = \overline{\mathcal{O}}_{\min}(\mathfrak{g})$ with $\dim_{\mathbb{H}}\mathcal{M}_C = h^\vee(\mathfrak{g}) - 1$.

---

<a id="mqtools.star_quiver"></a>

### `star_quiver`

```python
mqtools.star_quiver(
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

Construct a star-shaped magnetic quiver by gauging the common flavor node across a sequence of $T_{\rho^{(a)}}[G]$ partitions or pre-constructed tail `Quiver` objects in `partitions`, preserving all `QuiverNode` metadata (`global_form`, `discrete_theta`, `is_rebalancing`), edge charge channels, single-node self-loop matter, `hyperedges`, and `free_hypers`. Supported `central_node_type` (or `algebra`) values include `"U"` (`"SU"`, `"A"`), `"SO_even"` (`"D"`), `"USp"` (`"C"`), `"SO_odd"` (`"B"`), `"USp_prime"`, and explicit group tokens such as `"O+(5)"` or `"Spin(8)"`.

---

## 3. Physical Diagnostics & Moduli Space Dimensions

### `compute_excess`

```python
mqtools.compute_excess(quiver: Quiver) -> dict[int, int | float]
```

Evaluate and store the Gaiotto--Witten excess number $e_v$ on every gauge node of `quiver` (setting `node.excess_number = None` on flavor nodes) and return `{gauge_node_id: e_v}`.

---

### `classify_quiver`

```python
mqtools.classify_quiver(quiver: Quiver) -> str
```

Classify `quiver` as `'Good'`, `'Ugly'`, or `'Bad'` from its gauge node excesses $e_v$ and collective block-monopole spectrum:

- `'Good'`: $e_v \ge 0$ for all gauge nodes and no collective block monopole has $2\Delta = 1$.
- `'Ugly'`: No bad node, and at least one unitary node has $e_v = -1$, at least one orthosymplectic node has $e_v = -1/2$, or a collective unitary block monopole satisfies $2\Delta = 1$.
- `'Bad'`: At least one unitary node has $e_v < -1$ or at least one orthosymplectic node has $e_v \le -1$.

---

### `validate_excess`

```python
mqtools.validate_excess(quiver: Quiver, strict: bool = False) -> bool
```

Return `True` if every gauge node in `quiver` satisfies $e_v \ge 0$, and `False` otherwise. When `strict=True`, raises a `ValueError` listing all underbalanced node indices.

---

### `dim_cb`

```python
mqtools.dim_cb(quiver: Quiver) -> int
```

Compute the quaternionic dimension of the Coulomb branch via

$$
\dim_{\mathbb{H}}\mathcal{M}_C(Q) = \sum_{v \in V_{\text{gauge}}} \mathrm{rk}(\mathfrak{g}_v) - \delta_{\text{decouple}},
$$

where $\delta_{\text{decouple}} = 1$ if `quiver` is an unframed all-$\mathfrak{u}(N)$ quiver with a cycle-consistent $1\text{d}$ decoupled abelian subgroup, and $0$ otherwise.

---

### `dim_hb`

```python
mqtools.dim_hb(quiver: Quiver, *, warn: bool = True) -> int | None
```

Compute the quaternionic dimension of the Higgs branch under full Higgsing, $\dim_{\mathbb{H}}\mathcal{M}_H(Q) = n_H - n_V + \delta_{\text{decouple}} + h_{\text{free}}$. If `quiver` contains a non-Lagrangian non-simply-laced edge on a non-abelian node or satisfies $n_H - n_V + \delta_{\text{decouple}} < 0$, emits an `MqtoolsWarning` (when `warn=True`) and returns `None`. Raises a `ValueError` if an orthosymplectic quiver contains an odd number of half-hypermultiplets (Witten parity anomaly).

---

## 4. Topological Analysis & Partition Inversion

### `compute_connection`

```python
mqtools.compute_connection(quiver: Quiver) -> int
```

Assign string cluster identifiers (`"0"`, `"1"`, $\dots$) to `node.cluster` for each connected component of `quiver` (including hyperedge connectivity) and return the total number of connected components.

---

### `is_star_shaped`

```python
mqtools.is_star_shaped(quiver: Quiver) -> bool
```

Return `True` if `quiver` is a connected acyclic tree with at most one branching vertex of degree $\ge 3$.

---

### `find_center_node`

```python
mqtools.find_center_node(quiver: Quiver) -> int | None
```

Return the vertex index of the unique branching node of degree $\ge 3$ in a star-shaped quiver (or the highest-rank node in a linear chain), or `None` if multiple vertices have degree $\ge 3$.

---

### `get_legs_lengths`

```python
mqtools.get_legs_lengths(quiver: Quiver) -> list[int]
```

Isolate the central node via `find_center_node(quiver)` and return the sorted list of vertex counts in the connected components obtained by removing the central node.

---

### `is_e_shaped`

```python
mqtools.is_e_shaped(quiver: Quiver, algebra: str) -> bool
```

Check whether `get_legs_lengths(quiver)` matches the finite exceptional Dynkin leg lengths: `[1, 2, 2]` for `"E6"`, `[1, 2, 3]` for `"E7"`, or `[1, 2, 4]` for `"E8"`.

---

### `is_scaled_affine`

```python
mqtools.is_scaled_affine(quiver: Quiver) -> bool
```

Return `True` if the greatest common divisor $k = \gcd_{v}(N_v)$ of all node ranks satisfies $k > 1$ and the rank-normalized quiver $Q / k$ is isomorphic to an untwisted affine Dynkin template $\mathfrak{g}^{(1)}$.

---

### `get_generating_partitions`

```python
mqtools.get_generating_partitions(quiver: Quiver) -> list[list[int]]
```

Invert the leg rank sequences of a star-shaped unitary or orthosymplectic quiver outward from its central node to recover the generating integer partitions $\rho^{(a)}$ of each $T_{\rho^{(a)}}[G]$ tail.

---

## 5. Isomorphism Hashing & Automorphism Groups

### `get_wl_hash`

```python
mqtools.get_wl_hash(
    quiver: Quiver,
    include_rebalancing: bool = True,
    include_free_hypers: bool = True,
) -> str
```

Compute a relabeling-invariant hexadecimal Weisfeiler--Lehman graph hash encoding node algebras, global forms, dimensions $N_v$, ranks $r_v$, flavor flags, rebalancing flags (when `include_rebalancing=True`), decoupled `free_hypers` count (when `include_free_hypers=True`), edge multiplicities, directed non-simply-laced charges, and hyperedges.

---

### `get_quiver_id`

```python
mqtools.get_quiver_id(quiver: Quiver, *, include_rebalancing: bool = False) -> str
```

Compute the canonical Weisfeiler--Lehman hash identifier for database indexing (`include_rebalancing=False` by default so isomorphic quivers with or without transient rebalancing markers share a single ID).

---

### `are_isomorphic`

```python
mqtools.are_isomorphic(
    quiver1: Quiver,
    quiver2: Quiver,
    include_rebalancing: bool = True,
    include_free_hypers: bool = True,
) -> bool
```

Test whether `quiver1` and `quiver2` are graph-isomorphic via the VF2 algorithm on their charge-oriented directed multigraphs, matching node algebras, global forms, dimensions, ranks, flavor flags, rebalancing flags (if `include_rebalancing=True`), edge charges, and hyperedges.

---

### `SymmetryGroup`

```python
class mqtools.SymmetryGroup(
    elements: Iterable[list[tuple[int, ...]]] = (),
    nodes: Sequence[int] | None = None,
)
```

Subclass of `list[list[tuple[int, ...]]]` representing a finite group of quiver vertex permutations in disjoint cycle notation.

#### Properties & Methods

- **`order`** (`int`): Group order $|G| = \text{len}(self)$.
- **`name`** (`str`): Identified isomorphism class label (`"1"`, `"Z2"`, `"Z3"`, `"Z4"`, `"Z2 x Z2"`, `"S3"`, `"D4"`, `"A4"`, `"S4"`, etc.).
- **`is_trivial`** (`bool`): `True` if $|G| \le 1$.
- **`nodes`** (`list[int]`): Ordered list of vertex indices acted upon by the group.
- **`cycle_strings() -> list[str]`**: Human-readable cycle strings (e.g., `['id', '(0 1)', '(0 1)(3 4)']`).
- **`to_dicts() -> list[dict[int, int]]`**: Convert each group element into a full vertex-to-vertex bijection `{u: sigma(u)}`.

---

### `SubgroupList`

```python
class mqtools.SubgroupList(iterable=())
```

Subclass of `list[SymmetryGroup]` holding the closed subgroups of $\mathrm{Aut}(Q)$ sorted by order.

#### Properties & Methods

- **`names`** (`list[str]`): Isomorphism class names of all subgroups in order.
- **`by_name`** (`dict[str, SymmetryGroup | SubgroupList]`): Subgroups grouped by isomorphism class name.
- **`by_order`** (`dict[int, SubgroupList]`): Subgroups grouped by integer order $|H|$.
- **`representatives() -> SubgroupList`**: Return a `SubgroupList` containing the first representative of each distinct isomorphism class.
- **`summary() -> str`**: Multi-line ASCII table of subgroup indices, names, orders, and cycle elements.
- **`subgroups[key]`**: Supports integer indexing, slicing, isomorphism names (`"Z2"`, `"Z3"`, `"S3"`, `"D4"`, `"A4"`, `"S4"`), and wreathing aliases (`"1"`, `"S2"`, `"double_transposition"`, `"stem_reflection"`, `"normal_klein"`, `"non_normal_klein"`, `"full"`).

---

### `get_symmetries`

```python
mqtools.get_symmetries(quiver: Quiver) -> SymmetryGroup
```

Compute the full structural automorphism group $\mathrm{Aut}(Q)$ of `quiver` as a `SymmetryGroup` of disjoint cycle tuples.

---

### `find_all_subgroups`

```python
mqtools.find_all_subgroups(
    group: list[list[tuple[int, ...]]] | SymmetryGroup | Quiver,
    nodes: Sequence[int] | Quiver | None = None,
) -> SubgroupList
```

Enumerate all closed subgroups $H \subseteq G$ of a `SymmetryGroup` (or of $\mathrm{Aut}(Q)$ when a `Quiver` is passed) by computing closures of cyclic subgroup combinations.

---

### `generate_subgroup`

```python
mqtools.generate_subgroup(
    generators: Sequence[Any],
    nodes: Sequence[int] | Quiver | None = None,
) -> SymmetryGroup
```

Compute the finite group closure $\langle g_1, \dots, g_k \rangle$ generated by `generators` (where each generator is a list of disjoint cycle tuples, a single cycle tuple, or a `{u: v}` permutation dictionary).

---

## 6. Visualization & LaTeX TikZ Export

### `plot_quiver`

```python
mqtools.plot_quiver(
    quiver: Quiver | str,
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
) -> Figure | None
```

Render a single `Quiver` (or linear quiver string) using NetworkX and Matplotlib.

- **`layout`**: `"auto"`, `"linear"`, `"kamada_kawai"`, `"spring"`, `"spectral"`, `"circular"`, or `{node_id: (x, y)}`.
- **`label`**: `"N"` (defining dimension), `"rank"` (Cartan rank), `"algebra"` (`U(2)`, `SO(8)`), `"index"` (`#0: U(2)`), `"excess"` (two-line label with $e_i$), `"excess_number"`, `"cluster"`, or `"count"`.
- **`node_color`**: Single color, sequence of per-node colors, or dictionary keyed by node index, algebra (`"U"`, `"SU"`, `"U/SU"`, `"SO"`, `"USp"`), or role (`"gauge"`, `"flavor"`). Accepts LaTeX `xcolor` names/mixes, HTML hex strings, 8-bit integer RGB triples `(R, G, B)`, or normalized float RGB triples `(r, g, b)`.

---

### `plot_quivers`

```python
mqtools.plot_quivers(
    quivers: Iterable[Quiver | str] | Mapping[str, Quiver | str],
    titles: Sequence[str | None] | None = None,
    cols: int | None = None,
    layout: str | dict | Sequence[str | dict] = "auto",
    label: str | Sequence[str] = "N",
    show_legend: bool | None = None,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    filename: str | None = None,
    save_to: str | None = None,
    dpi: int = 300,
    show: bool = True,
    return_fig: bool = False,
    layout_seed: int = 42,
    node_size: int | float | Sequence[int | float] | dict[int, int | float] = 380,
    flavor_node_size: int | float | None = None,
    font_size: int = 8,
    gauge_shape: str = "o",
    flavor_shape: str = "s",
    edge_color: Any = "black",
    edge_width: float = 1.5,
    node_color: Any = None,
    node_alpha: float | None = None,
) -> Figure | None
```

Render a multi-panel subplot grid of `Quiver` instances (or linear quiver strings), automatically attaching a single shared figure-level legend when multiple gauge algebra families appear across the panels.

---

### `to_tikz` & `tikz_preamble`

<a id="mqtools.to_tikz"></a><a id="mqtools.tikz_preamble"></a>

```python
mqtools.to_tikz(
    quiver: Quiver | BaseDiagram | str,
    include_preamble: bool = False,
    baseline: str = "0",
    font: str = r"\footnotesize",
    style: str = "hanany-witten",
    scale: float = 1.5,
    show_excess: bool = False,
    filename: str | None = None,
    node_color: Any = None,
) -> str

mqtools.tikz_preamble() -> str
```

Export `quiver` (or a `HasseDiagram` / `DeformerDiagram` instance) as a LaTeX `\begin{tikzpicture}...\end{tikzpicture}` block (`style` in `{"hanany-witten", "minimal", "colored"}`). Calling `tikz_preamble()` (or passing `include_preamble=True` to `to_tikz`) emits the required `\usepackage{tikz}` and `\tikzset` definitions.

---

## 7. Symbolic Variables & Warning Controls

### `symbols` & `var`

```python
mqtools.symbols(
    names: str | Sequence[str],
    positive: bool = True,
    **assumptions: Any,
) -> sp.Symbol | tuple[sp.Symbol, ...] | list[sp.Symbol]

mqtools.var(
    names: str | Sequence[str],
    positive: bool = True,
    **assumptions: Any,
) -> sp.Symbol | tuple[sp.Symbol, ...] | list[sp.Symbol]
```

Instantiate SymPy symbolic variables with `positive=True` by default for grading variables and fugacities (`var` is a functional alias for `symbols` that does not mutate `globals()`).

---

### `MqtoolsWarning`, `mute_warnings` & `set_warnings`

<a id="mqtools.MqtoolsWarning"></a><a id="mqtools.mute_warnings"></a><a id="mqtools.set_warnings"></a>

```python
class mqtools.MqtoolsWarning(UserWarning)

mqtools.mute_warnings(*, permanent: bool = False) -> _MuteWarningsContext

mqtools.set_warnings(enabled: bool = True) -> bool
```

- **`MqtoolsWarning`**: Subclass of `UserWarning` emitted by `mqtools` when a physical diagnostic condition is encountered (e.g., undefined Higgs branch on a non-Lagrangian quiver or one with $n_H - n_V < 0$, or `'Ugly'`/`'Bad'` Coulomb branch balance).
- **`mute_warnings(*, permanent=False)`**: Context manager (`with mq.mute_warnings():`) that suppresses `MqtoolsWarning` emissions within a `with` block and restores the prior state on exit. If `permanent=True`, also disables warnings session-wide.
- **`set_warnings(enabled=True)`**: Toggle session-wide `MqtoolsWarning` emission (`False` to silence, `True` to restore) and return the updated boolean state.

---

## 8. Universal `.mqdb` Serialization & `QuiverDatabase` I/O

For complete examples of universal `.mqdb` object serialization, multi-branch `QuiverRecord` hydration, and `QuiverDatabase` workflows, see [Guide 19: Universal `.mqdb` Serialization & `QuiverDatabase` Workflows](../guides/19_database_io_and_serialization.md).

### `QuiverRecord`

<a id="QuiverRecord"></a><a id="mqtools.QuiverRecord"></a>

```python
class mqtools.QuiverRecord(
    id: str | None = None,
    quiver: Quiver | Mapping[str, Any] | None = None,
    hilbert_series: SeriesResult | Mapping[str, Any] | Sequence[int] | str | None = None,
    *,
    case_id: str | None = None,
    label: str = "",
    order: int | float | None = None,
    hs_kwargs: Mapping[str, Any] | None = None,
    coulomb_hs: Any = None,
    higgs_hs: Any = None,
    wreathed_hs: Any = None,
    hs_refined: Any = None,
    pl: Any = None,
    pl_refined: Any = None,
    hwg: Any = None,
    pl_hwg: Any = None,
    hasse_diagram: Any = None,
    algebra: str | None = None,
    manifest_algebra: str | None = None,
    paper: Mapping[str, Any] | None = None,
    arxiv: str | None = None,
    parameters: Mapping[str, Any] | None = None,
    category: str = "",
    database_category: str = "",
    status: str = "OK",
    elapsed_seconds: float | None = None,
    notes: Sequence[str] | None = None,
    metadata: Mapping[str, Any] | None = None,
)
```

Single theory entry in a `QuiverDatabase` pairing a `Quiver` (with universal Hilbert series options bound in `quiver.hs_kwargs`) with its evaluated `SeriesResult` instances across any combination of branches (`hilbert_series` / `hs`, `coulomb_hs`, `higgs_hs`, `wreathed_hs`, `hs_refined`, `pl`, `pl_refined`, `hwg`, `pl_hwg`), Hasse or deformation diagrams (`hasse_diagram`), global symmetry descriptors (`algebra`, `manifest_algebra`), literature metadata (`paper`, `arxiv`, `parameters`, `category`, `order`, `status`, `elapsed_seconds`), and arbitrary `mqtools` objects in `extra_fields` / `metadata`. Calling `rec.compute_hs(order=..., branch="coulomb" | "higgs" | "wreathed_coulomb" | "wreathed_higgs" | "both", **kwargs)` evaluates and updates the corresponding branch series on the record using `rec.quiver.hs_kwargs` as defaults.

---

### `QuiverDatabase`

<a id="QuiverDatabase"></a><a id="mqtools.QuiverDatabase"></a>

```python
class mqtools.QuiverDatabase(
    records: Iterable[QuiverRecord | Mapping[str, Any] | Quiver] | None = None,
    metadata: Mapping[str, Any] | None = None,
    *,
    keep_benchmark_info: bool = False,
)
```

Indexed collection of `QuiverRecord` entries supporting integer, slice, and string `id` lookup (`db[0]`, `db[:10]`, `db["2013-01__n_1"]`), interactive filtering (`db.filter(arxiv=..., algebra=..., category=...)`), topology deduplication (`db.unique(by="quiver")`), and one-line export (`db.save(...)`, `db.to_mqdb(...)`, `db.to_json(...)`, `db.to_csv(...)`, `db.to_pickle(...)`, `db.to_dataframe()`). Ingests both native `mqtools` schemas and external catalog formats (such as the `scripts/generate_*_db.py` star, wreathed, and $E_6/E_7/E_8$ JSON schemas).

---

### `save` & `load`

<a id="save--load"></a><a id="mqtools.save"></a><a id="mqtools.load"></a>

```python
mqtools.save(
    obj: Any,
    path: str | Path,
    format: str | None = None,
    *,
    compact: bool = True,
    indent: int | None = 2,
    compress: bool = False,
) -> Path

mqtools.load(
    path: str | Path,
    format: str | None = None,
    *,
    keep_benchmark_info: bool = False,
) -> Any
```

Serialize and hydrate **any** `mqtools` object (`QuiverDatabase`, `QuiverRecord`, `Quiver`, `QuiverNode`, `EdgeList`, `SeriesResult`, `PolySeries`, `ResPoly`, `SymmetryGroup`, `SubgroupList`, `RootSpace`, `HighestWeight`, `Representation`, `RepSum`, `BranchingEngine`, `AlgebraMatch`, `KacAutomorphism`, `AffineDiagramHomomorphism`, `LieGroupCenter`, `GlobalLieGroup`, `LiftingObstruction`, `NilpotentOrbit`, `NilpotentOrbitList`, `SubQuiver`, `SubtractionMatch`, `SubtractionMatchList`, `QuiverSubtraction`, `QuiverDeformer`, `UnitaryQuotientSubtraction`, `ClassicalQuotientSubtraction`, `OrthosymplecticQuotientSubtraction`, `BaseDiagram`, `HasseDiagram`, `DeformerDiagram`, `DatabaseGraph`), SymPy expressions, NumPy arrays, or arbitrary nested Python containers (`dict`, `list`, `tuple`, `set`) across `.mqdb` (compressed native binary container with `b"MQDB\x01\n"` magic header), `.json`, `.csv`, and `.pkl` formats.

---

### `read_mqdb`, `read_json`, `read_csv`, `read_pickle`, `to_pickle` & `convert_database`

```python
mqtools.read_mqdb(
    path: str | Path,
    *,
    keep_benchmark_info: bool = False,
) -> Any

mqtools.read_json(
    path: str | Path,
    *,
    keep_benchmark_info: bool = False,
) -> Any

mqtools.read_csv(path: str | Path) -> QuiverDatabase

mqtools.read_pickle(path: str | Path) -> Any

mqtools.to_pickle(
    obj: Any,
    path: str | Path,
    *,
    compress: bool = False,
) -> Path

mqtools.convert_database(
    source_path: str | Path,
    target_path: str | Path,
    format: str | None = None,
    *,
    compact: bool = True,
    keep_benchmark_info: bool = False,
    **kwargs: Any,
) -> Path
```

Format-specific readers, writers, and one-line database converter between `.mqdb`, `.json`, `.csv`, and `.pkl`.
