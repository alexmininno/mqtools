# API Reference: Core Quivers, Topology & Export

This reference page documents the foundational quiver graph containers (`QuiverNode`, `EdgeList`, `CoreQuiver`), functional quiver builders (`add_matter`, `dynkin_quiver`, `affine_dynkin_quiver`, `star_quiver`), physical balance and moduli-space dimension routines (`compute_excess`, `classify_quiver`, `validate_excess`, `dim_cb`, `dim_hb`), topological and automorphism analyzers (`SymmetryGroup`, `SubgroupList`), Matplotlib and LaTeX TikZ exporters, symbolic variable constructors (`symbols`, `var`), diagnostic warning controls (`MqtoolsWarning`, `mute_warnings`, `set_warnings`), and `.mqdb` / `QuiverDatabase` serialization utilities.

For the primary object-oriented `Quiver` interface and all `Quiver.*` constructors, methods, and properties, see [Quiver Facade](quiver.md). For step-by-step workflows, see [1. Quiver Construction & Manipulation](../guides/01_quiver_construction.md), [2. Topology, Balance & Automorphisms](../guides/02_topology_and_symmetries.md), and [19. Universal .mqdb Serialization & Databases](../guides/19_database_io_and_serialization.md).

---

## 1. Core Quiver Data Structures

<a id="mqtools.QuiverNode"></a>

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

Metadata container for a single dynamical gauge vertex (`is_flavor=False`) or background flavor vertex (`is_flavor=True`) in a $3\text{d}\ \mathcal{N}=4$ quiver $Q$. Stores the Cartan rank $r_v$, Lie algebra family `algebra` (`"U"`, `"SU"`, `"SO"`, `"USp"`, `"G2"`, `"F4"`, `"E6"`, `"E7"`, or `"E8"`), zero-weight parity `epsilon`, optional `global_form` (`"Spin"`, `"O"`, `"O+"`, `"O-"`, `"Pin+"`, `"Pin-"`, or `"Ad"`), and optional `discrete_theta` (`"+"` or `"-"`). The minimal defining representation dimension $N_v$ satisfies

$$
N_v = \begin{cases}
r_v & \text{for } \mathrm{U}(r_v) \, , \\
r_v + 1 & \text{for } \mathrm{SU}(r_v + 1) \quad (r_v \ge 1) \, , \\
2r_v + \varepsilon_v & \text{for } \mathrm{SO}(2r_v + \varepsilon_v) \quad (\varepsilon_v \in \{0, 1\}) \, , \\
2r_v & \text{for } \mathrm{USp}(2r_v) \, , \\
7, 26, 27, 56, 248 & \text{for } G_2, F_4, E_6, E_7, E_8 \, .
\end{cases}
$$

Key properties and methods include `node.N` (writable), `node.is_gauge` (`not node.is_flavor`), `node.label` (`"U(3)"`, `"[SO(8)]"`, `"Spin(7)"`), `node.latex` (`r"\mathrm{U}(3)"`, `r"[\mathrm{SO}(8)]"`), `QuiverNode.from_str(spec)`, and `node.to_dict()`.

#### Parameters

- **`rank`** (`int | str | None`, default `None`): Cartan rank $r_v$, or a string node specification such as `"U(2)"`, `"[SU(3)]"`, `"SO(5)"`, `"Spin(7)"`, `"O+(4)"`, `"Pin+(4)"`, `"USp(4)"`, or `"G2"`.
- **`is_flavor`** (`bool`, default `False`): `True` for a background flavor node, `False` for a gauge node.
- **`is_rebalancing`** (`bool`, default `False`): Marks $\mathrm{U}(m)$ nodes inserted to restore gauge balance during quiver subtractions or FI flows.
- **`excess_number`** (`int | float | None`, default `None`): Cached Gaiotto--Witten node excess $e_v$.
- **`cluster`** (`str | None`, default `None`): Connected-component identifier assigned by `compute_connection`.
- **`algebra`** (`str`, default `"U"`): Gauge or flavor Lie algebra identifier.
- **`epsilon`** (`int | None`, default `None`): Fundamental zero-weight count (`0` or `1` for `SO(N)`, `1` for `G2`, `2` for `F4`, `8` for `E8`).
- **`N`** (`int | None`, default `None`): Explicit fundamental dimension $N_v$ (derives `rank` and `epsilon` when `rank` is `None`).
- **`global_form`** (`str | None`, default `None`): Global Lie group form (`"Spin"`, `"O"`, `"O+"`, `"O-"`, `"Pin+"`, `"Pin-"`, `"Ad"`, or `None`).
- **`discrete_theta`** (`str | int | bool | None`, default `None`): Discrete theta angle (`"+"`/`0` or `"-"`/`1`) for disconnected orthogonal or Pin groups.
- **`label`** (`str | None`, default `None`): Ignored display label accepted when unpacking `QuiverNode(**d)` from JSON dictionaries.

#### Raises

- **`ValueError`**: If neither `rank` nor `N` is provided, if `algebra` or `global_form` is unsupported, or if `(rank, N, epsilon)` are mutually inconsistent.

```python
import mqtools as mq

node = mq.QuiverNode.from_str("[Spin(7)]")
print(
    node.label,
    node.algebra,
    node.global_form,
    node.rank,
    node.N,
    node.is_flavor,
    node.latex,
)
```

```text
[Spin(7)] SO Spin 3 7 True [\mathrm{Spin}(7)]
```

---

<a id="mqtools.EdgeList"></a>

### `EdgeList`

```python
class mqtools.EdgeList(iterable=())
```

Callable `list` subclass returned by `CoreQuiver.edges` and `Quiver.edges`. Iterating over an `EdgeList` produces canonical undirected 2-node triples `(u, v, weight)` (with $u \le v$) followed by any multi-node hyperedge 5-tuples `((u_1, ..., u_p), multiplicity, charges, matter, reps)`. Calling `edges(data=False)` or `edges(data=True)` emulates `networkx.Graph.edges` over the 2-node edges, returning `(u, v)` pairs or `(u, v, {"weight": w})` triples.

```python
import mqtools as mq

el = mq.Quiver("(1)=2=(2)-[3]").edges
print("list:", list(el), "| nx pairs:", el(data=False))
```

```text
list: [(0, 1, 2), (1, 2, 1)] | nx pairs: [(0, 1), (1, 2)]
```

---

<a id="CoreQuiver"></a><a id="mqtools.CoreQuiver"></a><a id="mqtools.QuiverCollection"></a>

### `CoreQuiver`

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

Base graph-theoretic quiver container backed by `self.graph` (`networkx.Graph`). Manages vertex storage and mutation (`graph.nodes[i]["data"]`, `add_node`, `remove_node`), multi-channel edge and self-loop merging, multi-node hyperedge normalization (`add_edge`, `add_hyperedge`, `add_matter`), adjacency matrices (`adjacency_matrix`, `get_adj_matrix`), dictionary round-tripping (`to_dict`, `from_dict`), deep copying (`copy`), and zero-dimension vertex pruning (`drop_zeros`). Inherited by [`Quiver`](quiver.md#mqtools.Quiver).

```python
import mqtools as mq

cq = mq.CoreQuiver([1, 2, "[3]"], [(0, 1), (1, 2)])
print("n:", cq.n, "ranks:", cq.ranks, "edges:", cq.edges)
```

```text
n: 3 ranks: {0: 1, 1: 2, 2: 3} edges: [(0, 1, 1), (1, 2, 1)]
```

<a id="quiver"></a><a id="mqtools.Quiver"></a><a id="mqtools.Quiver.add_matter"></a><a id="mqtools.Quiver.add_hyperedge"></a>

!!! note "High-Level `Quiver` Facade"
    The primary user-facing [`mqtools.Quiver`](quiver.md#mqtools.Quiver) class (including [`Quiver.add_matter`](quiver.md#mqtools.Quiver.add_matter), [`Quiver.add_hyperedge`](quiver.md#mqtools.Quiver.add_hyperedge), factory classmethods, Hilbert-series evaluators, and deformation wrappers) is documented on its dedicated [Quiver Facade](quiver.md) reference page.

---

## 2. Construction & Matter Functions

<a id="mqtools.add_matter"></a>

### `add_matter`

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

Functional wrapper around [`Quiver.add_matter`](quiver.md#mqtools.Quiver.add_matter). Attaches `count` hypermultiplets in representation `rep` (`"adjoint"`, `"antisymmetric"`, `"symmetric"`, `"determinant"`, `"fundamental"`, or `"antifundamental"`) with abelian charge `charge` to gauge vertex `node`, refreshes node excesses and connected components, and returns `quiver`.

```python
import mqtools as mq

q = mq.Quiver(["SU(4)"])
mq.add_matter(q, 0, rep="antisymmetric", count=2)
mq.add_matter(q, 0, rep="fundamental", count=4)
print(
    "nodes:",
    [nd.label for nd in q.nodes],
    "excess:",
    q.excess,
    "status:",
    q.status,
)
```

```text
nodes: ['SU(4)', '[U(4)]'] excess: {0: 1} status: Good
```

---

<a id="mqtools.dynkin_quiver"></a>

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

Construct a finite (`affine=False`, default) or untwisted affine (`affine=True`) Dynkin quiver from a Cartan string (`"A3"`, `"B3"`, `"C3"`, `"D4"`, `"E6"`, `"E7"`, `"E8"`, `"F4"`, `"G2"`), `(series, rank)` tuple, or physics group label (`"SU(4)"`, `"SO(8)"`, `"USp(6)"`), scaled by integer factor $k \ge 1$.

```python
import mqtools as mq

q_f4 = mq.dynkin_quiver("F4", affine=False)
print("n:", q_f4.n, "ranks:", q_f4.ranks, "edges:", q_f4.edges)
```

```text
n: 4 ranks: {0: 2, 1: 3, 2: 2, 3: 1} edges: [(0, 1, 1), (1, 2, (1, 2, 1)), (2, 3, 1)]
```

---

<a id="mqtools.affine_dynkin_quiver"></a>

### `affine_dynkin_quiver`

```python
mqtools.affine_dynkin_quiver(
    algebra: str | tuple[str, int],
    n: int | None = None,
    *,
    k: int = 1,
) -> Quiver
```

Construct the untwisted affine Dynkin quiver $k \cdot \mathfrak{g}^{(1)}$ with node ranks $N_i = k a_i^\vee$, where $a_i^\vee$ are the dual Kac comarks of $\mathfrak{g}^{(1)}$. At $k = 1$, its Coulomb branch is the minimal nilpotent orbit closure $\overline{\mathcal{O}}_{\min}(\mathfrak{g})$ of quaternionic dimension $h^\vee(\mathfrak{g}) - 1$.

```python
import mqtools as mq

q = mq.affine_dynkin_quiver("E8")
print("n:", q.n, "dim_cb:", mq.dim_cb(q), "status:", mq.classify_quiver(q))
```

```text
n: 9 dim_cb: 29 status: Good
```

---

<a id="mqtools.star_quiver"></a>

### `star_quiver`

```python
mqtools.star_quiver(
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

Build a star-shaped magnetic quiver by gauging the common flavor symmetry over a sequence of $T_{\rho^{(a)}}[G]$ partitions or tail `Quiver` instances. Supports `"U"` (`"SU"`, `"A"`), `"SO_even"` (`"D"`), `"USp"` (`"C"`), `"SO_odd"` (`"B"`), `"USp_prime"`, and explicit global-form tokens (`"Spin"`, `"O+"`, `"O-"`). Raises `ValueError` if partition sums among tails disagree.

```python
import mqtools as mq

q = mq.star_quiver([[2, 2], [2, 1, 1], [1, 1, 1, 1]], central_node_type="U")
print("n:", q.n, "center:", q[0].label, "dims:", (mq.dim_cb(q), mq.dim_hb(q)))
```

```text
n: 7 center: U(4) dims: (14, 0)
```

---

## 3. Physical Diagnostics & Moduli Space Dimensions

<a id="mqtools.compute_excess"></a>

### `compute_excess`

```python
mqtools.compute_excess(quiver: Quiver) -> dict[int, int | float]
```

Evaluate and store `node.excess_number = e_v` on all gauge vertices of `quiver` (setting `None` on flavor vertices) and return `{gauge_node_id: e_v}`. Handles unitary, special-unitary, orthosymplectic, and exceptional gauge algebras together with non-simply-laced bonds, self-loop channels, and hyperedges.

```python
import mqtools as mq

q = mq.Quiver("[SO(8)]-(USp(4))-(SO(4))-(USp(2))")
print(mq.compute_excess(q))
```

```text
{1: 1, 2: 0, 3: -1}
```

---

<a id="mqtools.classify_quiver"></a>

### `classify_quiver`

```python
mqtools.classify_quiver(quiver: Quiver) -> str
```

Return the Gaiotto--Witten balance classification (`'Good'`, `'Ugly'`, or `'Bad'`) of `quiver` from its gauge excesses $e_v$ and minimal block-monopole conformal dimensions $2\Delta(\mathbf{m})$: `'Good'` when $e_v \ge 0$ everywhere (or $e_v \ge -1/2$ on $\mathrm{Spin}(2)$ / $\mathrm{Pin}^{\pm}(2)$) and no center-of-mass monopole hits $2\Delta = 1$, `'Ugly'` when minimal monopoles hit the free-hypermultiplet bound $2\Delta = 1$ without a local bad node, and `'Bad'` when a gauge node violates its unitarity threshold ($e_v < -1$ for $\mathrm{U}(N)$, $e_v \le -1$ for $\mathrm{SU}(N), \mathrm{SO}(N), \mathrm{USp}(2r)$, or $e_v < 0$ for exceptional algebras). On unframed scaled affine quivers $k \cdot \mathfrak{g}^{(1)}$ ($k \ge 2$), node-level balance keeps `classify_quiver` at `'Good'` (`is_scaled_affine` returns `True`), while `coulomb_hs` emits an `MqtoolsWarning` noting the gauge-nontrivial $\Delta = 0$ block monopoles.

```python
import mqtools as mq

print("Good:", mq.classify_quiver(mq.Quiver("(2)-[4]")))
print("Ugly:", mq.classify_quiver(mq.Quiver("(2)-[3]")))
print("Bad :", mq.classify_quiver(mq.Quiver("(2)-[2]")))
```

```text
Good: Good
Ugly: Ugly
Bad : Bad
```

---

<a id="mqtools.validate_excess"></a>

### `validate_excess`

```python
mqtools.validate_excess(
    quiver: Quiver,
    strict: bool = False,
) -> bool
```

Return `True` if every gauge vertex in `quiver` has $e_v \ge 0$, and `False` otherwise. Passing `strict=True` raises a `ValueError` enumerating all underbalanced gauge nodes.

```python
import mqtools as mq

q_ok = mq.Quiver("(1)-(2)-[3]")
q_under = mq.Quiver("(2)-[3]")
print(mq.validate_excess(q_ok), mq.validate_excess(q_under))
```

```text
True False
```

---

<a id="mqtools.dim_cb"></a>

### `dim_cb`

```python
mqtools.dim_cb(quiver: Quiver) -> int
```

Compute the quaternionic Coulomb-branch dimension $\dim_{\mathbb{H}}\mathcal{M}_C(Q) = \sum_{v \in V_{\text{gauge}}} \mathrm{rk}(\mathfrak{g}_v) - n_{\text{decouple}}$, subtracting $1$ for each connected gauge component that is unframed, has $\mathrm{U}(N)$ algebra on all nodes, and carries a cycle-consistent decoupled $\mathrm{U}(1)$ factor.

```python
import mqtools as mq

print("T[SU(4)]:", mq.dim_cb(mq.Quiver("(1)-(2)-(3)-[4]")))
print("E7^(1)  :", mq.dim_cb(mq.affine_dynkin_quiver("E7")))
```

```text
T[SU(4)]: 6
E7^(1)  : 17
```

---

<a id="mqtools.dim_hb"></a>

### `dim_hb`

```python
mqtools.dim_hb(
    quiver: Quiver,
    *,
    warn: bool = True,
) -> int | None
```

Compute the quaternionic Higgs-branch dimension under full Higgsing, $\dim_{\mathbb{H}}\mathcal{M}_H(Q) = n_H - n_V + n_{\text{decouple}} + h_{\text{free}}$. Returns `None` (and emits an `MqtoolsWarning` when `warn=True`) if `quiver` contains a non-Lagrangian non-simply-laced bond on a non-abelian node or satisfies $n_H - n_V + n_{\text{decouple}} < 0$. Raises `ValueError` if an orthosymplectic node violates Witten's global parity condition (odd half-hypermultiplet count).

```python
import mqtools as mq

print("SQCD U(2)-[4]:", mq.dim_hb(mq.Quiver("(2)-[4]")))
print("G2^(1) silent:", mq.dim_hb(mq.affine_dynkin_quiver("G2"), warn=False))
```

```text
SQCD U(2)-[4]: 4
G2^(1) silent: None
```

---

## 4. Topological Analysis & Partition Inversion

<a id="mqtools.compute_connection"></a>

### `compute_connection`

```python
mqtools.compute_connection(quiver: Quiver) -> int
```

Assign string cluster identifiers (`"0"`, `"1"`, $\dots$) to `node.cluster` for each connected component of `quiver` (merging components bridged by multi-node hyperedges) and return the component count.

```python
import mqtools as mq

q = mq.Quiver([1, 1, 1], hyperedges=[[0, 1]])
print(
    "ncc:",
    mq.compute_connection(q),
    "clusters:",
    [nd.cluster for nd in q.nodes],
)
```

```text
ncc: 2 clusters: ['0', '0', '1']
```

---

<a id="mqtools.is_star_shaped"></a>

### `is_star_shaped`

```python
mqtools.is_star_shaped(quiver: Quiver) -> bool
```

Return `True` if `quiver` is a connected, acyclic, simply-laced tree without multi-node hyperedges or decoupled `free_hypers` and has at most one branching vertex of degree $\ge 3$.

```python
import mqtools as mq

print(
    mq.is_star_shaped(mq.affine_dynkin_quiver("E6")),
    mq.is_star_shaped(mq.affine_dynkin_quiver("A3")),
)
```

```text
True False
```

---

<a id="mqtools.find_center_node"></a>

### `find_center_node`

```python
mqtools.find_center_node(quiver: Quiver) -> int | None
```

Identify the central branching vertex of degree $\ge 3$ in a star-shaped quiver (or the maximal-$N_v$ vertex on a linear chain), returning `None` when multiple vertices have degree $\ge 3$ or `quiver` is empty.

```python
import mqtools as mq

q = mq.affine_dynkin_quiver("D4")
print(
    "center:", mq.find_center_node(q), "rank:", q[mq.find_center_node(q)].rank
)
```

```text
center: 2 rank: 2
```

---

<a id="mqtools.get_legs_lengths"></a>

### `get_legs_lengths`

```python
mqtools.get_legs_lengths(quiver: Quiver) -> list[int]
```

Remove `find_center_node(quiver)` and return the ascending list of vertex counts across the remaining connected leg subtrees (`[]` if `find_center_node(quiver)` is `None`).

```python
import mqtools as mq

print("E8^(1):", mq.get_legs_lengths(mq.affine_dynkin_quiver("E8")))
print("E8    :", mq.get_legs_lengths(mq.dynkin_quiver("E8", affine=False)))
```

```text
E8^(1): [1, 2, 5]
E8    : [1, 2, 4]
```

---

<a id="mqtools.is_e_shaped"></a>

### `is_e_shaped`

```python
mqtools.is_e_shaped(
    quiver: Quiver,
    algebra: str,
) -> bool
```

Return `True` if `get_legs_lengths(quiver)` equals `[1, 2, 2]` (`algebra="E6"`), `[1, 2, 3]` (`algebra="E7"`), or `[1, 2, 4]` (`algebra="E8"`).

```python
import mqtools as mq

q = mq.dynkin_quiver("E7", affine=False)
print(mq.is_e_shaped(q, "E7"), mq.is_e_shaped(q, "E6"))
```

```text
True False
```

---

<a id="mqtools.is_scaled_affine"></a>

### `is_scaled_affine`

```python
mqtools.is_scaled_affine(quiver: Quiver) -> bool
```

Check whether $\gcd_{v \in V}(N_v) > 1$ and normalizing all node ranks by that common divisor gives an untwisted affine Dynkin quiver $\mathfrak{g}^{(1)}$.

```python
import mqtools as mq

print(
    mq.is_scaled_affine(mq.affine_dynkin_quiver("E6", k=2)),
    mq.is_scaled_affine(mq.affine_dynkin_quiver("E6", k=1)),
)
```

```text
True False
```

---

<a id="mqtools.get_generating_partitions"></a>

### `get_generating_partitions`

```python
mqtools.get_generating_partitions(quiver: Quiver) -> list[list[int]]
```

Recover the integer partitions $\rho^{(a)}$ generating each leg of a unitary or orthosymplectic star-shaped quiver outward from `find_center_node(quiver)`.

```python
import mqtools as mq

q = mq.affine_dynkin_quiver("E7")
print(mq.get_generating_partitions(q))
```

```text
[[1, 1, 1, 1], [1, 1, 1, 1], [2, 2]]
```

---

## 5. Isomorphism Hashing & Automorphism Groups

<a id="mqtools.get_wl_hash"></a>

### `get_wl_hash`

```python
mqtools.get_wl_hash(
    quiver: Quiver,
    include_rebalancing: bool = True,
    include_free_hypers: bool = True,
) -> str
```

Compute a relabeling-invariant 32-character hexadecimal Weisfeiler--Lehman graph hash over `quiver`, incorporating node algebras, global forms, dimensions, ranks, flavor flags, rebalancing markers (when `include_rebalancing=True`), `free_hypers` (when `include_free_hypers=True`), edge charges, and hyperedges.

```python
import mqtools as mq

h1 = mq.get_wl_hash(mq.Quiver("(1)-(2)-[3]"))
h2 = mq.get_wl_hash(mq.Quiver(["[3]", 2, 1], [(0, 1), (1, 2)]))
print(h1 == h2, len(h1))
```

```text
True 32
```

---

<a id="mqtools.get_quiver_id"></a>

### `get_quiver_id`

```python
mqtools.get_quiver_id(
    quiver: Quiver,
    *,
    include_rebalancing: bool = False,
    include_free_hypers: bool = True,
) -> str
```

Compute the canonical Weisfeiler--Lehman identifier used to index quivers in `DatabaseGraph` and catalog deduplication (`include_rebalancing=False` by default so transient rebalancing flags do not split isomorphic quivers, and `include_free_hypers=True` by default to distinguish theories differing in decoupled singlet count).

```python
import mqtools as mq

q_def = mq.Quiver("(1)-(2)-(3)-[4]").deform(fi_nodes={0: 3, 2: -1})
q_clean = q_def.reset_rebalancing()
print("same id:", mq.get_quiver_id(q_def) == mq.get_quiver_id(q_clean))
```

```text
same id: True
```

---

<a id="mqtools.are_isomorphic"></a>

### `are_isomorphic`

```python
mqtools.are_isomorphic(
    quiver1: Quiver,
    quiver2: Quiver,
    include_rebalancing: bool = True,
    include_free_hypers: bool = True,
) -> bool
```

Test whether `quiver1` and `quiver2` are graph-isomorphic via VF2 matching on charge-oriented directed multigraphs (encoding multi-node hyperedges as typed hub vertices).

```python
import mqtools as mq

q1 = mq.Quiver.from_dynkin("B2", affine=False)
q2 = mq.Quiver([1, 1], [(0, 1, (1, 2, 1))])
print(mq.are_isomorphic(q1, q2))
```

```text
True
```

---

<a id="mqtools.SymmetryGroup"></a>

### `SymmetryGroup`

```python
class mqtools.SymmetryGroup(
    elements: list[list[tuple[int, ...]]] | None = None,
    nodes: list[int] | None = None,
)
```

`list` subclass representing a finite permutation group of quiver automorphisms stored as lists of disjoint cycle tuples (`[]` for the identity element). Exposes properties `order` ($\lvert G\rvert$), `name` / `group_name` (`"1"`, `"Z2"`, `"Z3"`, `"Z2 x Z2"`, `"S3"`, `"D4"`, `"A4"`, `"S4"`, etc.), `is_trivial`, `fixed_nodes`, and `legs`, together with methods `cycle_strings()`, `to_dicts(nodes=None)`, `subgroups(nodes=None)`, `is_normal_in(ambient)`, `summary()`, and `save(path, format=None, **kwargs)`.

```python
import mqtools as mq

g = mq.SymmetryGroup(
    [[], [(0, 1)], [(0, 2)], [(1, 2)], [(0, 1, 2)], [(0, 2, 1)]],
    nodes=[0, 1, 2, 3],
)
print(
    "name:", g.name, "order:", g.order, "fixed:", g.fixed_nodes, "legs:", g.legs
)
```

```text
name: S3 order: 6 fixed: [3] legs: [(0, 1, 2)]
```

---

<a id="mqtools.SubgroupList"></a>

### `SubgroupList`

```python
class mqtools.SubgroupList(iterable=())
```

`list` subclass storing `SymmetryGroup` subgroups sorted by ascending group order $\lvert H\rvert$. Supports integer indexing, slicing, isomorphism-class lookup (`subgroups["Z2"]`, `subgroups["S3"]`, `subgroups["D4"]`), and wreathing aliases (`"1"`, `"S2"`, `"double_transposition"`, `"stem_reflection"`, `"normal_klein"`, `"non_normal_klein"`, `"full"`), alongside `names`, `by_name`, `by_order`, `representatives()`, `summary()`, and `save(path, format=None, **kwargs)`.

```python
import mqtools as mq

subs = mq.affine_dynkin_quiver("D4").subgroups
print("total:", len(subs), "order 4:", [h.name for h in subs.by_order[4]])
```

```text
total: 30 order 4: ['Z4', 'Z4', 'Z2 x Z2', 'Z2 x Z2', 'Z4', 'Z2 x Z2', 'Z2 x Z2']
```

---

<a id="mqtools.get_symmetries"></a>

### `get_symmetries`

```python
mqtools.get_symmetries(
    quiver: Quiver,
    include_rebalancing: bool = True,
) -> SymmetryGroup
```

Compute the full vertex automorphism group $\mathrm{Aut}(Q)$ of `quiver` preserving node algebras, global forms, dimensions, ranks, flavor flags, edge charge channels, and hyperedges.

```python
import mqtools as mq

sym = mq.get_symmetries(mq.affine_dynkin_quiver("D4"))
print("Aut(D4^(1)):", sym.name, "order:", sym.order)
```

```text
Aut(D4^(1)): S4 order: 24
```

---

<a id="mqtools.find_all_subgroups"></a>

### `find_all_subgroups`

```python
mqtools.find_all_subgroups(
    group: list[list[tuple[int, ...]]] | SymmetryGroup | Quiver,
    nodes: Sequence[int] | Quiver | None = None,
) -> SubgroupList
```

Enumerate all closed subgroups $H \subseteq G$ of a `SymmetryGroup`, raw cycle list, or `Quiver` by closing combinations of cyclic subgroups.

```python
import mqtools as mq

subs = mq.find_all_subgroups(mq.affine_dynkin_quiver("A2"))
print("count:", len(subs), "names:", subs.names)
```

```text
count: 6 names: ['1', 'Z2', 'Z2', 'Z2', 'Z3', 'S3']
```

---

<a id="mqtools.generate_subgroup"></a>

### `generate_subgroup`

```python
mqtools.generate_subgroup(
    generators: Sequence[Any],
    nodes: Sequence[int] | Quiver | None = None,
) -> SymmetryGroup
```

Generate the finite group closure $\langle g_1, \dots, g_k \rangle$ from permutation `generators` given as disjoint-cycle lists, single cycle tuples `(u, v, ...)`, or full vertex bijections `{u: sigma(u)}`.

```python
import mqtools as mq

klein = mq.generate_subgroup(
    [[(0, 1), (3, 4)], [(0, 3), (1, 4)]], nodes=[0, 1, 2, 3, 4]
)
print(klein.name, klein.order, klein.cycle_strings())
```

```text
Z2 x Z2 4 ['id', '(0 1)(3 4)', '(0 3)(1 4)', '(0 4)(1 3)']
```

---

## 6. Visualization & LaTeX TikZ Export

<a id="mqtools.plot_quiver"></a>

### `plot_quiver`

```python
mqtools.plot_quiver(
    quiver: Quiver | str | Mapping[str, Any],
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

Plot a single `Quiver` (or linear quiver string or serialized quiver dictionary) with NetworkX and Matplotlib. Supports `"auto"`, `"linear"`, `"kamada_kawai"`, `"spring"`, `"spectral"`, `"circular"`, or coordinate-dict layouts; `"N"`, `"rank"`, `"algebra"`, `"index"`, `"excess"`, `"excess_number"`, `"cluster"`, or `"count"` node labels; and `xcolor` names/mixes, `dvipsnames`, HTML hex, or 8-bit/float RGB `node_color` specifications given as a uniform color, a per-node sequence, or a dictionary keyed by scalar node ID, non-empty tuple or `frozenset` of node IDs `(0, 2)`, `"rebalancing"` (`is_rebalancing=True` nodes), algebra or global form (`"U"`, `"SU"`, `"U/SU"`, `"SO"`, `"O"`, `"Spin"`, `"Pin"`, `"USp"`, `"G2"`..`"E8"`), or role (`"gauge"`, `"flavor"`, `"default"` / `"all"`). Multi-node `hyperedges` are drawn with a central black hub dot connected to each incident vertex by solid spokes (`-`) for `matter="full"` and dashed spokes (`--`) for `matter="half"` (annotating `multiplicity` beside the hub when `multiplicity > 1`). Standard root-length double and triple non-simply-laced bonds (`(1, 2)` / `(2, 1)` and `(1, 3)` / `(3, 1)`) are drawn as parallel strokes with a long-to-short chevron, whereas general 2-node charge tuples display `(q_u, q_v)` ordered by ascending vertex index $u < v$.

```python
import matplotlib.pyplot as plt
import mqtools as mq

fig = mq.plot_quiver(
    "[SO(6)]-(USp(4))-(SO(4))-(USp(2))",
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

<a id="mqtools.plot_quivers"></a>

### `plot_quivers`

```python
mqtools.plot_quivers(
    quivers: Iterable[Quiver | str | Mapping[str, Any]] | Mapping[str, Quiver | str | Mapping[str, Any]],
    titles: Sequence[str | None] | None = None,
    cols: int | None = None,
    layout: str | dict[int, tuple[float, float]] | Sequence[str | dict[int, tuple[float, float]]] = "auto",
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

Plot a multi-panel Matplotlib subplot grid from a sequence or `{panel_title: quiver}` mapping (supporting all eight `label` modes `"N"`, `"rank"`, `"algebra"`, `"index"`, `"excess"`, `"excess_number"`, `"cluster"`, and `"count"`, or a per-panel sequence). Custom `node_color` fills accept a single color or dictionary (keyed by scalar node ID, tuple/`frozenset` index group `(0, 2)`, `"rebalancing"`, algebra, or role) broadcast over all panels, a broadcast per-node color sequence, or a per-panel sequence `[c_0, c_1, ...]` of length `len(quivers)`, attaching a shared figure-level legend when multiple Lie algebra families appear in the panels.

```python
import matplotlib.pyplot as plt
import mqtools as mq

fig = mq.plot_quivers(
    {
        "E6^(1)": mq.affine_dynkin_quiver("E6"),
        "E6^(1)///SU(2)": mq.affine_dynkin_quiver("E6").quotient("SU(2)"),
    },
    cols=2,
    node_color=[{0: "Goldenrod"}, {"rebalancing": "orange!65"}],
    show=False,
    return_fig=True,
)
print(type(fig).__name__, len(fig.axes))
plt.close(fig)
```

```text
Figure 2
```

---

<a id="mqtools.to_tikz"></a>

### `to_tikz`

```python
mqtools.to_tikz(
    quiver: Any,
    include_preamble: bool = False,
    baseline: str = "0",
    font: str = r"\footnotesize",
    style: str = "hanany-witten",
    scale: float = 1.5,
    show_excess: bool = False,
    filename: str | None = None,
    node_color: Any = None,
    *,
    layout: str = "hierarchical",
    show_dim: bool = True,
) -> str
```

Export a `Quiver`, linear quiver string, `HasseDiagram`, or `DeformerDiagram` to a LaTeX `\begin{tikzpicture}...\end{tikzpicture}` code block (`style` in `{"hanany-witten", "minimal", "colored"}`; default node fills use `"red"` for `SO`, `"blue"` for `USp`, and `"green!35"` for exceptional `G2`..`E8` nodes), saving to `filename` if given. On quivers, `node_color` accepts a uniform color, a per-node sequence, or a dictionary keyed by scalar node ID, non-empty tuple or `frozenset` of node IDs `(0, 2)`, `"rebalancing"`, algebra or global form, or role (`"gauge"`, `"flavor"`, `"default"` / `"all"`), emitting `fill=<name>` on base `xcolor` names/mixes and scoped `\definecolor` declarations for `dvipsnames`, HTML hex, and RGB tuples (or setting the theory-box fill color on diagram exports).

```python
import mqtools as mq

code = mq.to_tikz(
    "(1)-(2)-[3]",
    style="hanany-witten",
    node_color={(0, 2): "red!65", 1: "RoyalBlue"},
)
print(code.splitlines()[0], "| nodes:", code.count(r"\node"))
```

```text
\begin{tikzpicture}[baseline=0,font=\footnotesize] | nodes: 3
```

---

<a id="mqtools.tikz_preamble"></a>

### `tikz_preamble`

```python
mqtools.tikz_preamble() -> str
```

Return the LaTeX `\usepackage{tikz,tikz-cd}` and `\tikzset{gauge/.style=..., flavor/.style=...}` declarations required to compile `to_tikz(..., include_preamble=False)` snippets.

```python
import mqtools as mq

pre = mq.tikz_preamble()
print(r"\usepackage{tikz,tikz-cd}" in pre, "| lines:", len(pre.splitlines()))
```

```text
True | lines: 41
```

---

## 7. Symbolic Variables & Warning Controls

<a id="mqtools.symbols"></a>

### `symbols`

```python
mqtools.symbols(
    names: str | Sequence[str],
    positive: bool = True,
    **assumptions: Any,
) -> Any
```

Instantiate SymPy `Symbol` instances with `positive=True` by default, matching the real positivity domain $t, z_i, x_i \in \mathbb{R}_{>0}$ assumed in plethystic and Weyl character evaluations.

```python
import mqtools as mq

t, z1, z2 = mq.symbols("t z1 z2")
print(t, (t.is_positive, z1.is_positive, z2.is_positive))
```

```text
t (True, True, True)
```

---

<a id="mqtools.var"></a>

### `var`

```python
mqtools.var(
    names: str | Sequence[str],
    positive: bool = True,
    **assumptions: Any,
) -> Any
```

Functional alias for [`symbols`](#mqtools.symbols) returning positive SymPy symbols without mutating the caller's global namespace.

```python
import mqtools as mq

x = mq.var("x0:3")
print(x, all(s.is_positive for s in x))
```

```text
(x0, x1, x2) True
```

---

<a id="mqtools.MqtoolsWarning"></a>

### `MqtoolsWarning`

```python
class mqtools.MqtoolsWarning(UserWarning)
```

Diagnostic `UserWarning` subclass emitted when `mqtools` encounters a non-fatal physical condition, such as evaluating `dim_hb` or `higgs_hs` on a non-Lagrangian non-simply-laced quiver or an under-Higgsed gauge theory.

```python
import warnings
import mqtools as mq

with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    res = mq.dim_hb(mq.affine_dynkin_quiver("G2"))
print(res, w[0].category.__name__)
```

```text
None MqtoolsWarning
```

---

<a id="mqtools.mute_warnings"></a>

### `mute_warnings`

```python
mqtools.mute_warnings(*, permanent: bool = False) -> _MuteWarningsContext
```

Context manager (`with mq.mute_warnings():`) that suppresses `MqtoolsWarning` emissions inside a `with` block and restores the prior warning state upon exit (or disables warnings for the rest of the Python session when `permanent=True`).

```python
import warnings
import mqtools as mq

with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    with mq.mute_warnings():
        val = mq.dim_hb(mq.affine_dynkin_quiver("G2"))
print("val:", val, "warnings emitted:", len(w))
```

```text
val: None warnings emitted: 0
```

---

<a id="mqtools.set_warnings"></a>

### `set_warnings`

```python
mqtools.set_warnings(enabled: bool = True) -> bool
```

Enable (`enabled=True`) or silence (`enabled=False`) session-wide `MqtoolsWarning` emissions and return the updated boolean state.

```python
import mqtools as mq

prev = mq.set_warnings(False)
restored = mq.set_warnings(True)
print("muted state:", prev, "| restored state:", restored)
```

```text
muted state: False | restored state: True
```

---

## 8. Universal `.mqdb` Serialization & `QuiverDatabase` I/O

<a id="mqtools.MQDB_MAGIC"></a>

### `MQDB_MAGIC`

```python
mqtools.MQDB_MAGIC: bytes = b"MQDB\x01\n"
```

6-byte binary magic header (`b"MQDB\x01\n"`) prepended to gzip-compressed `.mqdb` container payloads so [`load`](#mqtools.load) and [`read_mqdb`](#mqtools.read_mqdb) distinguish native `.mqdb` archives from plain gzip or JSON streams.

```python
import mqtools as mq

print(mq.MQDB_MAGIC, len(mq.MQDB_MAGIC))
```

```text
b'MQDB\x01\n' 6
```

---

<a id="mqtools.MQDB_FORMAT_VERSION"></a>

### `MQDB_FORMAT_VERSION`

```python
mqtools.MQDB_FORMAT_VERSION: str = "2.0"
```

Envelope format version string (`"2.0"`) written into the top-level `"format_version"` header of `.mqdb` containers and serialized [`QuiverDatabase`](#mqtools.QuiverDatabase) JSON payloads.

```python
import mqtools as mq

print(mq.MQDB_FORMAT_VERSION)
```

```text
2.0
```

---

<a id="mqtools.MQDB_SCHEMA"></a>

### `MQDB_SCHEMA`

```python
mqtools.MQDB_SCHEMA: str = "mqtools_database"
```

Top-level schema identifier (`"mqtools_database"`) stored in the `"schema"` field of serialized [`QuiverDatabase`](#mqtools.QuiverDatabase) envelopes.

```python
import mqtools as mq

print(mq.MQDB_SCHEMA)
```

```text
mqtools_database
```

---

<a id="QuiverRecord"></a><a id="mqtools.QuiverRecord"></a>

### `QuiverRecord`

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

Single theory entry inside a [`QuiverDatabase`](#mqtools.QuiverDatabase) pairing a `Quiver` (with evaluation options bound in `quiver.hs_kwargs`) with hydrated [`SeriesResult`](series_result.md#mqtools.SeriesResult) fields (`hilbert_series` / `hs`, `coulomb_hs`, `higgs_hs`, `wreathed_hs`, `hs_refined`, `pl`, `pl_refined`, `hwg`, `pl_hwg`), optional `hasse_diagram`, symmetry labels (`algebra`, `manifest_algebra`), and literature provenance (`paper`, `arxiv`, `parameters`, `category`). Key methods include `compute_hs(order=None, branch=None, *, update=False, **kwargs)`, `plot(**kwargs)`, `to_dict(compact=True, include_metadata=True)`, `QuiverRecord.from_dict(data)`, and `save(path, format=None, **kwargs)`.

```python
import mqtools as mq

rec = mq.QuiverRecord(
    id="sqed_2", quiver=mq.Quiver("(1)-[2]"), algebra="A1", arxiv="1309.2657"
)
hs = rec.compute_hs(order=3, update=True)
print(rec.id, rec.arxiv, rec.algebra, hs)
```

```text
sqed_2 1309.2657 A1 1 + 3*t + 5*t**2 + 7*t**3
```

---

<a id="QuiverDatabase"></a><a id="mqtools.QuiverDatabase"></a>

### `QuiverDatabase`

```python
class mqtools.QuiverDatabase(
    records: Iterable[QuiverRecord | Mapping[str, Any] | Quiver] | None = None,
    metadata: Mapping[str, Any] | None = None,
    *,
    keep_benchmark_info: bool = False,
)
```

Indexed collection of [`QuiverRecord`](#mqtools.QuiverRecord) entries supporting integer, slice, and string `id` lookup (`db[0]`, `db[:5]`, `db["sqed_2"]`), `add(...)`, predicate and metadata filtering (`db.filter(predicate=..., arxiv=..., category=..., algebra=..., has_flavor=...)`), deduplication (`db.unique(by="quiver" | "coefficients" | "hs")`, which collapses duplicate entries to the highest-order representative and records `"occurrence_count"`, `"occurrence_ids"`, and `"occurrences"` with source `"id"`, `"arxiv"`, and `"paper"` dicts in `record.metadata`), `summary(max_rows=25)`, and multi-format export (`save`, `load`, `to_mqdb`, `to_json`, `to_csv`, `to_pickle`, `to_dataframe`). When `keep_benchmark_info=False` (default), internal benchmark comparison fields (`elapsed_ms`, `matches_database_v1`, `mismatch_detail`, `literature_coefficients`, `supported_quivers`, etc.) are stripped on hydration; pass `keep_benchmark_info=True` to retain them.

```python
import mqtools as mq

db = mq.QuiverDatabase()
db.add(
    mq.Quiver("(1)-[2]"),
    id="A1",
    hilbert_series=[1, 0, 3, 0, 5],
    category="minimal",
)
db.add(
    mq.Quiver("(1)-(2)-[3]"),
    id="T_SU3",
    hilbert_series=[1, 0, 8, 0, 36],
    category="full_flag",
)
print(
    "ids:",
    db.ids(),
    "| A1 HS:",
    db["A1"].hs,
    "| minimal:",
    len(db.filter(category="minimal")),
)
```

```text
ids: ['A1', 'T_SU3'] | A1 HS: 1 + 3*t + 5*t**2 | minimal: 1
```

<a id="mqtools.QuiverDatabase.to_dataframe"></a>

#### Tabular Export via `QuiverDatabase.to_dataframe`

```python
QuiverDatabase.to_dataframe() -> Any
```

Convert the database into a `pandas.DataFrame` with one row per [`QuiverRecord`](#mqtools.QuiverRecord) and columns `id`, `label`, `arxiv`, `title`, `year`, `category`, `order`, `status`, `elapsed_seconds`, `coefficients`, `hs_kwargs`, `parameters`, `quiver`, and `hilbert_series` (keeping live `Quiver` and `SeriesResult` objects in the last two columns). Requires the optional `pandas` dependency (`pip install mqtools[dataframe]` or `pip install pandas`), raising `ImportError` when `pandas` is not installed.

```python
import importlib.util
import mqtools as mq

db = mq.QuiverDatabase([mq.QuiverRecord(id="sqed", quiver=mq.Quiver("(1)-[2]"))])
rows = (
    len(db.to_dataframe())
    if importlib.util.find_spec("pandas") is not None
    else len(db.to_records())
)
print("Tabular row count:", rows)
```

```text
Tabular row count: 1
```

---

<a id="save--load"></a><a id="mqtools.save"></a>

### `save`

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
```

Serialize any `mqtools` object (`QuiverDatabase`, `QuiverRecord`, `Quiver`, `SeriesResult`, `SymmetryGroup`, `SubgroupList`, `RootSpace`, `Representation`, `RepSum`, `AlgebraMatch`, `KacAutomorphism`, `GlobalLieGroup`, `LiftingObstruction`, `NilpotentOrbit`, `HasseDiagram`, `DeformerDiagram`, `DatabaseGraph`, catalog descriptors, or nested Python containers) to `.mqdb` (compressed binary container starting with [`MQDB_MAGIC`](#mqtools.MQDB_MAGIC)), `.json` / `.json.gz` (transparently gzip-compressed when `path` ends with `.json.gz`), `.csv`, or `.pkl` / `.pkl.gz`, returning the saved `Path`.

```python
import mqtools as mq

p = mq.save(
    {
        "quiver": mq.Quiver("(1)-[2]"),
        "hs": mq.Quiver("(1)-[2]").coulomb_hs(order=2),
    },
    "bundle.mqdb",
)
print(p.name, p.exists())
```

```text
bundle.mqdb True
```

---

<a id="mqtools.load"></a>

### `load`

```python
mqtools.load(
    path: str | Path,
    format: str | None = None,
    *,
    keep_benchmark_info: bool = False,
) -> Any
```

Load a `.mqdb`, `.json` / `.json.gz`, `.csv`, or `.pkl` / `.pkl.gz` file from `path` (auto-detecting [`MQDB_MAGIC`](#mqtools.MQDB_MAGIC), gzip headers, or file extension when `format` is `None`) and hydrate all embedded `__mqtools_type__` descriptors back into live `mqtools` objects without executing untrusted code on `.mqdb` / `.json` inputs. Pass `keep_benchmark_info=True` to retain legacy benchmark fields (`elapsed_ms`, `matches_database_v1`, etc.) on hydrated `QuiverDatabase` records.

```python
import mqtools as mq

mq.save(mq.affine_dynkin_quiver("E6"), "e6.mqdb")
q_loaded = mq.load("e6.mqdb")
print(type(q_loaded).__name__, int(q_loaded.dim_cb), q_loaded.symmetries.name)
```

```text
Quiver 11 S3
```

---

<a id="mqtools.read_mqdb"></a>

### `read_mqdb`

```python
mqtools.read_mqdb(
    path: str | Path,
    *,
    keep_benchmark_info: bool = False,
) -> Any
```

Read a native `.mqdb` container file (verifying its [`MQDB_MAGIC`](#mqtools.MQDB_MAGIC) header and decompressing its gzipped JSON payload) and hydrate the stored `QuiverDatabase` or `mqtools` object (`keep_benchmark_info=True` preserves legacy benchmark verification metadata).

```python
import mqtools as mq

db = mq.QuiverDatabase([
    mq.QuiverRecord(id="d4", quiver=mq.affine_dynkin_quiver("D4"))
])
db.to_mqdb("d4_cat.mqdb")
db_back = mq.read_mqdb("d4_cat.mqdb")
print(len(db_back), db_back["d4"].quiver.symmetries.name)
```

```text
1 S4
```

---

<a id="mqtools.read_json"></a>

### `read_json`

```python
mqtools.read_json(
    path: str | Path,
    *,
    keep_benchmark_info: bool = False,
) -> Any
```

Read a plain `.json` or gzip-compressed `.json.gz` UTF-8 JSON file from `path` and hydrate a `QuiverDatabase`, `QuiverRecord`, `Quiver`, `SeriesResult`, or nested container carrying `__mqtools_type__` tags (`keep_benchmark_info=True` retains legacy benchmark verification fields).

```python
import mqtools as mq

mq.save(mq.Quiver("(1)-(2)-[3]"), "tsu3.json")
q = mq.read_json("tsu3.json")
print(type(q).__name__, int(q.dim_cb), int(q.dim_hb))
```

```text
Quiver 3 3
```

---

<a id="mqtools.read_csv"></a>

### `read_csv`

```python
mqtools.read_csv(path: str | Path) -> QuiverDatabase
```

Reconstruct a `QuiverDatabase` from a CSV table written by `QuiverDatabase.to_csv` (hydrating full `QuiverRecord` payloads and database metadata from `record_json` and `db_metadata_json`, or falling back to flat tabular columns on external CSV files).

```python
import mqtools as mq

db = mq.QuiverDatabase([
    mq.QuiverRecord(
        id="a1", quiver=mq.Quiver("(1)-[2]"), hilbert_series=[1, 0, 3, 0, 5]
    )
])
db.to_csv("a1_table.csv")
db_csv = mq.read_csv("a1_table.csv")
print(db_csv.ids(), db_csv["a1"].hs)
```

```text
['a1'] 1 + 3*t + 5*t**2
```

---

<a id="mqtools.read_pickle"></a>

### `read_pickle`

```python
mqtools.read_pickle(path: str | Path) -> Any
```

Deserialize a plain `.pkl` or gzip-compressed `.pkl.gz` Python pickle file from `path`.

```python
import mqtools as mq

mq.to_pickle(mq.affine_dynkin_quiver("A2"), "a2.pkl")
q = mq.read_pickle("a2.pkl")
print(type(q).__name__, q.ranks)
```

```text
Quiver {0: 1, 1: 1, 2: 1}
```

---

<a id="mqtools.to_pickle"></a>

### `to_pickle`

```python
mqtools.to_pickle(
    obj: Any,
    path: str | Path,
    *,
    compress: bool = False,
) -> Path
```

Serialize `obj` to a Python pickle file at `path` (using `gzip` stream compression when `compress=True` or `path` ends with `.gz`) and return the output `Path`.

```python
import mqtools as mq

out = mq.to_pickle(mq.Quiver("(1)-[2]"), "sqed.pkl.gz", compress=True)
print(out.name, int(mq.read_pickle(out).dim_hb))
```

```text
sqed.pkl.gz 1
```

---

<a id="mqtools.convert_database"></a>

### `convert_database`

```python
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

Convert an `mqtools` database or serialized object from `source_path` to `target_path` between `.mqdb`, `.json` / `.json.gz`, `.csv`, and `.pkl` / `.pkl.gz` formats in a single call (`keep_benchmark_info=True` retains legacy benchmark verification fields), returning `Path(target_path)`.

```python
import mqtools as mq

db = mq.QuiverDatabase([
    mq.QuiverRecord(id="e6", quiver=mq.affine_dynkin_quiver("E6"), algebra="E6")
])
db.to_json("source_db.json")
out = mq.convert_database("source_db.json", "converted_db.mqdb")
print(out.name, mq.read_mqdb(out)["e6"].algebra)
```

```text
converted_db.mqdb E6
```
