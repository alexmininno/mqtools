# API Reference: Core Quivers, Topology & Export

In this reference page, we document the core quiver graph classes (`QuiverNode`, `EdgeList`, `CoreQuiver`), functional quiver builders, balance and moduli-space dimension routines, topological and automorphism analyzers (`SymmetryGroup`, `SubgroupList`), Matplotlib and LaTeX TikZ exporters, SymPy symbol helpers, warning controls, and `.mqdb` / `QuiverDatabase` serialization functions.

The main object-oriented [`Quiver`](quiver.md#mqtools.Quiver) class and all `Quiver.*` methods and properties are documented in [Quiver Class](quiver.md). For step-by-step examples, see [1. Quiver Construction & Manipulation](../guides/01_quiver_construction.md), [2. Topology, Balance & Automorphisms](../guides/02_topology_and_symmetries.md), and [19. Universal .mqdb Serialization & Databases](../guides/19_database_io_and_serialization.md).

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

`QuiverNode` stores the group-theoretic data of a single dynamical gauge vertex (`is_flavor=False`) or background flavor vertex (`is_flavor=True`) in a $3\text{d}\ \mathcal{N}=4$ quiver $Q$. In particular, each node records the Cartan rank $r_v$, the Lie algebra family `algebra` ($A, B, C, D$, unitary, or exceptional), the zero-weight count `epsilon`, and, when present, a global Lie group form `global_form` and discrete theta angle. The dimension $N_v$ of the minimal defining representation is given by

$$
N_v = \begin{cases}
r_v & \text{for } \mathrm{U}(r_v) \, , \\
r_v + 1 & \text{for } \mathrm{SU}(r_v + 1) \quad (r_v \ge 1) \, , \\
2r_v + \varepsilon_v & \text{for } \mathrm{SO}(2r_v + \varepsilon_v) \quad (\varepsilon_v \in \{0, 1\}) \, , \\
2r_v & \text{for } \mathrm{USp}(2r_v) \, , \\
7, 26, 27, 56, 248 & \text{for } G_2, F_4, E_6, E_7, E_8 \, .
\end{cases}
$$

From any `QuiverNode` instance, one can read or update the defining dimension `node.N`, inspect `node.is_gauge` together with the text and LaTeX labels (`node.label` and `node.latex`), or convert between string and dictionary representations using `QuiverNode.from_str(spec)` and `node.to_dict()`.

#### Parameters

- **`rank`** (`int | str | None`, default `None`): Cartan rank $r_v$, or a node string such as `"U(2)"`, `"[SU(3)]"`, `"Spin(7)"`, `"O+(4)"`, `"USp(4)"`, or `"G2"`.
- **`is_flavor`** (`bool`, default `False`): `True` for a background flavor node, `False` for a gauge node.
- **`is_rebalancing`** (`bool`, default `False`): Marks $\mathrm{U}(m)$ nodes inserted to restore gauge balance during quiver subtractions or FI flows.
- **`excess_number`** (`int | float | None`, default `None`): Cached Gaiotto--Witten node excess $e_v$.
- **`cluster`** (`str | None`, default `None`): Connected-component label assigned by `compute_connection`.
- **`algebra`** (`str`, default `"U"`): Gauge or flavor Lie algebra family (`"U"`, `"SU"`, `"SO"`, `"USp"`, `"G2"`, `"F4"`, `"E6"`, `"E7"`, or `"E8"`).
- **`epsilon`** (`int | None`, default `None`): Fundamental zero-weight count (`0` or `1` for `SO(N)`, `1` for `G2`, `2` for `F4`, `8` for `E8`).
- **`N`** (`int | None`, default `None`): Minimal defining dimension $N_v$ (determines `rank` and `epsilon` when `rank` is `None`).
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

`EdgeList` is a callable `list` subclass returned by `CoreQuiver.edges` and `Quiver.edges`. Iterating over an instance produces undirected two-node triples `(u, v, weight)` ordered with $u \le v$, followed by any multi-node hyperedge 5-tuples. One can also invoke `edges(data=False)` or `edges(data=True)` to match the `networkx.Graph.edges` interface over two-node edges, returning `(u, v)` pairs or weighted attribute triples, respectively.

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

`CoreQuiver` is the base graph class inherited by [`Quiver`](quiver.md#mqtools.Quiver), storing vertices and edges in an underlying `networkx.Graph` (`self.graph`). It handles vertex insertion and removal, multi-channel edge and self-loop merging, multi-node hyperedge normalization (`add_hyperedge`), adjacency-matrix extraction, dictionary conversion (`to_dict`, `from_dict`), deep copying, and pruning of zero-dimension vertices (`drop_zeros`).

```python
import mqtools as mq

cq = mq.CoreQuiver([1, 2, "[3]"], [(0, 1), (1, 2)])
print("n:", cq.n, "ranks:", cq.ranks, "edges:", cq.edges)
```

```text
n: 3 ranks: {0: 1, 1: 2, 2: 3} edges: [(0, 1, 1), (1, 2, 1)]
```

<a id="quiver"></a><a id="mqtools.Quiver"></a><a id="mqtools.Quiver.add_matter"></a><a id="mqtools.Quiver.add_hyperedge"></a>

!!! note "High-Level `Quiver` Class"
    The main [`mqtools.Quiver`](quiver.md#mqtools.Quiver) class (including [`Quiver.add_matter`](quiver.md#mqtools.Quiver.add_matter), [`Quiver.add_hyperedge`](quiver.md#mqtools.Quiver.add_hyperedge), quiver builders, Hilbert-series routines, and subtraction or deformation methods) is documented in [Quiver Class](quiver.md).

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

Functional counterpart of [`Quiver.add_matter`](quiver.md#mqtools.Quiver.add_matter). Given a gauge vertex `node`, `add_matter` attaches `count` hypermultiplets in the representation `rep` (adjoint, antisymmetric, symmetric, determinant, fundamental, or antifundamental) with abelian charge `charge`, updates the node excesses and connected components, and returns `quiver`.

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

Constructs a finite (`affine=False`) or untwisted affine (`affine=True`) Dynkin quiver from a Cartan--Killing string (such as `"A3"`, `"D4"`, `"E6"`, `"F4"`, or `"G2"`), a `(series, rank)` pair, or a Lie group label, scaling all node ranks by the integer factor $k \ge 1$.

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

Constructs the untwisted affine Dynkin quiver $k \cdot \mathfrak{g}^{(1)}$ with node ranks $N_i = k a_i^\vee$, where $a_i^\vee$ denote the dual Kac comarks of $\mathfrak{g}^{(1)}$. For $k = 1$, its Coulomb branch is the closure of the minimal nilpotent orbit $\overline{\mathcal{O}}_{\min}(\mathfrak{g})$, which has quaternionic dimension $h^\vee(\mathfrak{g}) - 1$.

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

Builds a star-shaped magnetic quiver by gauging the common flavor symmetry of a sequence of $T_{\rho^{(a)}}[G]$ partitions or tail `Quiver` objects. Both unitary (`"U"`) and orthosymplectic (`"SO_even"`, `"SO_odd"`, `"USp"`, `"USp_prime"`, including global forms such as `"Spin"` or `"O+"`) central nodes are supported; a `ValueError` is raised if the partition sums of the tails disagree.

```python
import mqtools as mq

q = mq.star_quiver([[2, 2], [2, 1, 1], [1, 1, 1, 1]], central_node_type="U")
print("n:", q.n, "center:", q[0].label, "dims:", (mq.dim_cb(q), mq.dim_hb(q)))
```

```text
n: 7 center: U(4) dims: (14, 0)
```

---

## 3. Balance Classification & Moduli Space Dimensions

<a id="mqtools.compute_excess"></a>

### `compute_excess`

```python
mqtools.compute_excess(quiver: Quiver) -> dict[int, int | float]
```

Computes and stores the Gaiotto--Witten excess `node.excess_number = e_v` on every gauge vertex of `quiver` (setting `None` on flavor vertices), returning `{gauge_node_id: e_v}`. It handles unitary, special-unitary, orthosymplectic, and exceptional gauge algebras together with non-simply-laced bonds, self-loop channels, and multi-node hyperedges.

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

Determines the Gaiotto--Witten balance class (`'Good'`, `'Ugly'`, or `'Bad'`) of `quiver` from its gauge excesses $e_v$ and minimal block-monopole conformal dimensions $2\Delta(\mathbf{m})$. A quiver is classified as `'Good'` when $e_v \ge 0$ on all gauge nodes (or $e_v \ge -1/2$ on $\mathrm{Spin}(2)$ and $\mathrm{Pin}^{\pm}(2)$) and no center-of-mass monopole reaches $2\Delta = 1$, as `'Ugly'` when minimal monopoles saturate the free-hypermultiplet bound $2\Delta = 1$ without a locally bad node, and as `'Bad'` when a gauge node violates unitarity ($e_v < -1$ for $\mathrm{U}(N)$, $e_v \le -1$ for $\mathrm{SU}(N), \mathrm{SO}(N), \mathrm{USp}(2r)$, or $e_v < 0$ for exceptional algebras).

On unframed scaled affine quivers $k \cdot \mathfrak{g}^{(1)}$ with $k \ge 2$, node-level balance keeps the classification at `'Good'` while `is_scaled_affine` returns `True`, and `coulomb_hs` issues an `MqtoolsWarning` indicating the presence of gauge-nontrivial $\Delta = 0$ block monopoles.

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

Returns `True` if every gauge vertex in `quiver` satisfies $e_v \ge 0$, and `False` otherwise. Passing `strict=True` raises a `ValueError` listing all underbalanced gauge nodes.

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

Computes the quaternionic Coulomb-branch dimension $\dim_{\mathbb{H}}\mathcal{M}_C(Q) = \sum_{v \in V_{\text{gauge}}} \mathrm{rk}(\mathfrak{g}_v) - n_{\text{decouple}}$, subtracting $1$ for each connected gauge component that is unframed, has $\mathrm{U}(N)$ gauge groups on all nodes, and admits a cycle-consistent decoupled $\mathrm{U}(1)$ factor.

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

Computes the quaternionic Higgs-branch dimension under complete Higgsing, $\dim_{\mathbb{H}}\mathcal{M}_H(Q) = n_H - n_V + n_{\text{decouple}} + h_{\text{free}}$. If `quiver` contains a non-Lagrangian non-simply-laced bond on a non-abelian node or has $n_H - n_V + n_{\text{decouple}} < 0$, `dim_hb` returns `None` and issues an `MqtoolsWarning` when `warn=True`. A `ValueError` is raised if an orthosymplectic node violates Witten's global parity condition (odd half-hypermultiplet count).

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

Assigns string cluster labels (`"0"`, `"1"`, $\dots$) to `node.cluster` on each connected component of `quiver` (merging components bridged by multi-node hyperedges) and returns the number of connected components.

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

Returns `True` if `quiver` is a connected, acyclic, simply-laced tree without multi-node hyperedges or decoupled `free_hypers` and has at most one branching vertex of degree $\ge 3$.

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

Identifies the central branching vertex of degree $\ge 3$ in a star-shaped quiver (or the vertex of largest $N_v$ on a linear chain), returning `None` when multiple vertices have degree $\ge 3$ or when `quiver` is empty.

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

Removes `find_center_node(quiver)` and returns the ascending list of vertex counts of the remaining connected leg subtrees (`[]` if `find_center_node(quiver)` is `None`).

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

Returns `True` if `get_legs_lengths(quiver)` matches the finite exceptional Dynkin leg lengths `[1, 2, 2]` (`algebra="E6"`), `[1, 2, 3]` (`algebra="E7"`), or `[1, 2, 4]` (`algebra="E8"`).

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

Checks whether $\gcd_{v \in V}(N_v) > 1$ and whether dividing all node ranks by that common divisor produces an untwisted affine Dynkin quiver $\mathfrak{g}^{(1)}$.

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

Recovers the integer partitions $\rho^{(a)}$ generating each leg of a unitary or orthosymplectic star-shaped quiver outward from `find_center_node(quiver)`.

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

Computes a relabeling-invariant 32-character hexadecimal Weisfeiler--Lehman graph hash for `quiver`, incorporating node algebras, global forms, dimensions, ranks, flavor flags, rebalancing markers (when `include_rebalancing=True`), `free_hypers` (when `include_free_hypers=True`), edge charges, and hyperedges.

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

Computes the standard Weisfeiler--Lehman hash used to index quivers in `DatabaseGraph` and deduplicate catalogs. By default, `include_rebalancing=False` so that temporary rebalancing markers do not split isomorphic quivers, whereas `include_free_hypers=True` distinguishes theories differing in their decoupled singlet count.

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

Checks whether `quiver1` and `quiver2` are isomorphic as graphs using VF2 matching on charge-oriented directed multigraphs, with multi-node hyperedges encoded as typed hub vertices.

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

`SymmetryGroup` subclasses `list` to represent a finite permutation group of quiver automorphisms, storing each group element as a list of disjoint cycle tuples (`[]` for the identity). It provides the group cardinality `.order` ($\lvert G\rvert$), isomorphism class `.name` (e.g., $Z_2$, $S_3$, $D_4$, or $S_4$), fixed vertices, and permuted legs, while `.subgroups()` and `.is_normal_in(ambient)` allow one to inspect its subgroup lattice.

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

`SubgroupList` subclasses `list` to store `SymmetryGroup` instances sorted in ascending group order $\lvert H\rvert$. Together with integer indexing and slicing, it supports lookup by isomorphism class (`subgroups["Z2"]`, `subgroups["S3"]`) or wreathing shorthand (such as `"double_transposition"` or `"full"`), and provides `.by_order` and `.representatives()` for grouping subgroups by order or conjugacy class.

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

Computes the full vertex automorphism group $\mathrm{Aut}(Q)$ of `quiver` preserving node algebras, global forms, dimensions, ranks, flavor flags, edge charge channels, and hyperedges.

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

Enumerates all closed subgroups $H \subseteq G$ of a `SymmetryGroup`, raw cycle list, or `Quiver` by closing combinations of cyclic subgroups.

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

Generates the finite subgroup closure $\langle g_1, \dots, g_k \rangle$ from permutation `generators` given as disjoint-cycle lists, single cycle tuples `(u, v, ...)`, or vertex bijections `{u: sigma(u)}`.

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

Plots a single `Quiver` (or a linear quiver string or dictionary) with NetworkX and Matplotlib. One can choose standard graph layouts (`"auto"`, `"linear"`, `"kamada_kawai"`, `"spring"`, `"circular"`, or explicit coordinate mappings) and label vertices by defining dimension (`"N"`), Cartan `"rank"`, `"algebra"`, `"index"`, `"excess"`, or `"cluster"`; `node_color` accepts `xcolor` / `dvipsnames` strings, hex codes, RGB tuples, per-node sequences, or dictionaries keyed by node indices, `"rebalancing"`, algebra, or vertex role.

Multi-node `hyperedges` are drawn with a central black hub dot joined to each incident vertex by solid spokes for full hypermultiplets and dashed spokes for half-hypermultiplets, displaying the multiplicity beside the hub when greater than one. Double and triple non-simply-laced root-length bonds are drawn as parallel strokes with a long-to-short arrow, whereas general two-node charge pairs show `(q_u, q_v)` ordered with $u < v$.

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

Plots a multi-panel Matplotlib grid from a sequence of quivers or a `{panel_title: quiver}` mapping, accepting any of the vertex `label` modes of `plot_quiver` (either shared or per panel). Custom `node_color` fills may be passed as a single color or dictionary broadcast over all subplots, a shared per-node sequence, or a per-panel list of length `len(quivers)`, and a figure-level legend is added whenever multiple Lie algebra families appear.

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

Exports a `Quiver`, linear quiver string, `HasseDiagram`, or `DeformerDiagram` as a LaTeX `tikzpicture` block (`style` in `"hanany-witten"`, `"minimal"`, or `"colored"`), writing the result to `filename` when given. By default, orthogonal, symplectic, and exceptional nodes are shaded red, blue, and light green, respectively; `node_color` overrides accept uniform colors, per-node sequences, or dictionaries keyed by vertex indices, rebalancing flags, algebras, or roles, writing `fill=<name>` on base `xcolor` mixes and scoped `\definecolor` lines for `dvipsnames`, hex codes, or RGB tuples.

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

Returns the LaTeX `\usepackage{tikz,tikz-cd}` imports and `gauge` / `flavor` node style definitions needed to compile `to_tikz(..., include_preamble=False)` figures.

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

Creates SymPy `Symbol` objects with `positive=True` by default, matching the real domain $t, z_i, x_i \in \mathbb{R}_{>0}$ used in plethystic operations and Weyl character computations.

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

Shorthand for [`symbols`](#mqtools.symbols) that returns positive SymPy symbols without modifying the caller's global namespace.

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

`UserWarning` subclass issued whenever `mqtools` encounters a non-fatal physical obstruction, such as computing `dim_hb` or `higgs_hs` on a non-Lagrangian non-simply-laced quiver or an under-Higgsed gauge theory.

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

Context manager (`with mq.mute_warnings():`) that silences `MqtoolsWarning` messages inside a `with` block and restores the previous warning state on exit, or turns off warnings for the remainder of the Python session when `permanent=True`.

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

Enables (`enabled=True`) or silences (`enabled=False`) session-wide `MqtoolsWarning` messages and returns the updated boolean state.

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

Six-byte binary magic header (`b"MQDB\x01\n"`) prepended to gzip-compressed `.mqdb` archives so that [`load`](#mqtools.load) and [`read_mqdb`](#mqtools.read_mqdb) can distinguish `.mqdb` files from uncompressed JSON or standard gzip streams.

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

Format version string (`"2.0"`) written into the top-level `"format_version"` field of `.mqdb` archives and saved [`QuiverDatabase`](#mqtools.QuiverDatabase) JSON files.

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

Top-level schema string (`"mqtools_database"`) stored in the `"schema"` field of saved [`QuiverDatabase`](#mqtools.QuiverDatabase) files.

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

Single theory record in a [`QuiverDatabase`](#mqtools.QuiverDatabase) pairing a `Quiver` (and its stored `hs_kwargs` options) with [`SeriesResult`](series_result.md#mqtools.SeriesResult) attributes (`hilbert_series` / `hs`, `coulomb_hs`, `higgs_hs`, `pl`, `hwg`), an optional `hasse_diagram`, symmetry algebra labels, and literature metadata (`paper`, `arxiv`, `category`). One can recompute and store series on the record with `compute_hs(order=None, branch=None, *, update=False, **kwargs)`, draw the quiver with `plot(**kwargs)`, or convert and save entries through `to_dict(...)`, `QuiverRecord.from_dict(data)`, and `save(path, ...)`.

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

Indexed collection of [`QuiverRecord`](#mqtools.QuiverRecord) entries supporting integer, slice, and string `id` lookup (`db[0]`, `db[:5]`, `db["sqed_2"]`), `add(...)`, and metadata or predicate queries through `db.filter(...)`. Duplicate theories or series can be merged with `db.unique(by="quiver" | "coefficients" | "hs")`, which keeps the highest-order representative and records occurrence counts, source IDs, and arXiv references in `record.metadata`.

Databases can be inspected with `summary(max_rows=25)` and written to or read from `.mqdb`, JSON, CSV, pickle, or `pandas` tables (`save`, `load`, `to_mqdb`, `to_json`, `to_csv`, `to_dataframe`). When `keep_benchmark_info=False`, internal benchmark comparison fields are stripped upon loading; pass `keep_benchmark_info=True` to preserve them.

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

#### Tabular Export with `QuiverDatabase.to_dataframe`

```python
QuiverDatabase.to_dataframe() -> Any
```

Converts the database into a `pandas.DataFrame` with one row per [`QuiverRecord`](#mqtools.QuiverRecord), keeping live `Quiver` and `SeriesResult` objects in the `quiver` and `hilbert_series` columns together with `id`, `arxiv`, `category`, `order`, `status`, and `coefficients`. Requires `pandas` (`pip install mqtools[dataframe]`); an `ImportError` is raised if `pandas` is not installed.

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

Saves any `mqtools` object (such as a `QuiverDatabase`, `QuiverRecord`, `Quiver`, `SeriesResult`, Lie algebra or nilpotent-orbit object, diagram, or nested Python collection) to `.mqdb` (a compressed binary archive starting with [`MQDB_MAGIC`](#mqtools.MQDB_MAGIC)), `.json` / `.json.gz`, `.csv`, or `.pkl` / `.pkl.gz`, returning the written `Path`.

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

Loads a `.mqdb`, `.json` / `.json.gz`, `.csv`, or `.pkl` / `.pkl.gz` file from `path` (detecting [`MQDB_MAGIC`](#mqtools.MQDB_MAGIC), gzip headers, or the file extension when `format` is `None`). All embedded `__mqtools_type__` dictionaries are restored into live `mqtools` objects without executing arbitrary code on `.mqdb` or `.json` files; pass `keep_benchmark_info=True` to preserve original benchmark fields on `QuiverDatabase` records.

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

Reads a `.mqdb` archive (checking its [`MQDB_MAGIC`](#mqtools.MQDB_MAGIC) header and decompressing the gzipped JSON stream) and returns the stored `QuiverDatabase` or `mqtools` object. Passing `keep_benchmark_info=True` preserves the original benchmark comparison fields.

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

Reads an uncompressed `.json` or gzip-compressed `.json.gz` UTF-8 file from `path` and returns a `QuiverDatabase`, `QuiverRecord`, `Quiver`, `SeriesResult`, or nested collection carrying `__mqtools_type__` tags. Pass `keep_benchmark_info=True` to preserve original benchmark comparison fields.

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

Reconstructs a `QuiverDatabase` from a CSV table written by `QuiverDatabase.to_csv`, restoring full `QuiverRecord` entries and database metadata from `record_json` and `db_metadata_json` (or falling back to flat tabular columns on external CSV files).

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

Loads an object from an uncompressed `.pkl` or gzip-compressed `.pkl.gz` Python pickle file at `path`.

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

Writes `obj` to a Python pickle file at `path` (using `gzip` stream compression when `compress=True` or when `path` ends with `.gz`) and returns the output `Path`.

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

Converts an `mqtools` database or saved object from `source_path` to `target_path` between `.mqdb`, `.json` / `.json.gz`, `.csv`, and `.pkl` / `.pkl.gz` formats (`keep_benchmark_info=True` preserves original benchmark comparison fields), returning `Path(target_path)`.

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
