# Reference: Core Quivers, Topology & Export

In this reference, we document the foundational graph classes and balance consistency checks together with the automorphism solvers and graphics or database utilities of the package. Here, `QuiverNode` and `EdgeList` represent individual vertices and hypermultiplet channels inside the base graph class `CoreQuiver`. From these building blocks, functional constructors assemble finite or affine Dynkin diagrams and Sicilian star-shaped quivers, while Gaiotto--Witten excess routines determine node balance and quaternionic Coulomb- or Higgs-branch dimensions. We also provide topological partition inversion along star legs together with Weisfeiler--Lehman isomorphism hashing and finite automorphism subgroup lattices. For manuscript figures, NetworkX layouts and LaTeX TikZ exporters draw both simply-laced chains and multi-node hyperedges. Symbolic fugacity helpers and custom warning controls are included as well. Finally, compressed binary archives and indexed `QuiverDatabase` catalogs record large magnetic-quiver scans with literature provenance. The object-oriented [`Quiver`](quiver.md#mqtools.Quiver) interface is detailed separately in [Quiver Class](quiver.md), whereas worked calculations appear in [Quiver Construction & Manipulation](../guides/01_quiver_construction.md) together with [Topology, Balance & Automorphisms](../guides/02_topology_and_symmetries.md) and [Universal Serialization & Databases](../guides/19_database_io_and_serialization.md).

---

## 1. Core Quiver Data Structures

<a id="mqtools.QuiverNode"></a>

### 1.1 `QuiverNode`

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

`QuiverNode` stores the group-theoretic data of a single dynamical gauge vertex (`is_flavor=False`) or background flavor vertex (`is_flavor=True`) inside a $3\text{d}\ \mathcal{N}=4$ quiver $Q$. Each vertex records its Cartan rank $r_v$ and Lie algebra family (unitary, classical, or exceptional), together with the fundamental zero-weight count $\varepsilon_v$ and any global Lie group form or discrete theta angle. In terms of $r_v$ and $\varepsilon_v$, the dimension $N_v$ of the minimal defining representation is given by

$$
N_v = \begin{cases}
r_v & \text{for } \mathrm{U}(r_v) \, , \\
r_v + 1 & \text{for } \mathrm{SU}(r_v + 1) \quad (r_v \ge 1) \, , \\
2r_v + \varepsilon_v & \text{for } \mathrm{SO}(2r_v + \varepsilon_v) \quad (\varepsilon_v \in \{0, 1\}) \, , \\
2r_v & \text{for } \mathrm{USp}(2r_v) \, , \\
7, 26, 27, 56, 248 & \text{for } G_2, F_4, E_6, E_7, E_8 \, .
\end{cases}
$$

From any node instance, one can inspect or update `node.N` and convert between string specifications and dictionaries through `QuiverNode.from_str` and `node.to_dict`. Plain-text and LaTeX vertex labels are read from `.label` and `.latex`.

##### Parameters

- **`rank`** (`int | str | None`, default `None`): Cartan rank $r_v$, or a node string such as `"U(2)"`, `"[SU(3)]"`, `"Spin(7)"`, `"O+(4)"`, `"USp(4)"`, or `"G2"`.
- **`is_flavor`** (`bool`, default `False`): `True` for a background flavor node, `False` for a gauge node.
- **`is_rebalancing`** (`bool`, default `False`): Marks $\mathrm{U}(m)$ nodes inserted to restore gauge balance during quiver subtractions or FI flows.
- **`excess_number`** (`int | float | None`, default `None`): Cached Gaiotto--Witten node excess $e_v$.
- **`cluster`** (`str | None`, default `None`): Connected-component label assigned by `compute_connection`.
- **`algebra`** (`str`, default `"U"`): Lie algebra family $\mathfrak{g}_v$ (`"U"`, `"SU"`, `"SO"`, `"USp"`, or an exceptional label $G_2, F_4, E_6, E_7, E_8$).
- **`epsilon`** (`int | None`, default `None`): Zero-weight multiplicity $\varepsilon_v$ in the minimal representation, taking $\varepsilon_v \in \{0, 1\}$ for $\mathrm{SO}(2r_v + \varepsilon_v)$ and $\varepsilon_v \in \{1, 2, 8\}$ on $(G_2, F_4, E_8)$.
- **`N`** (`int | None`, default `None`): Minimal representation dimension $N_v$. When `rank` is omitted, $N_v$ fixes both $r_v$ and $\varepsilon_v$.
- **`global_form`** (`str | None`, default `None`): Global Lie group form (`"Spin"`, `"O"`, `"O+"`, `"O-"`, `"Pin+"`, `"Pin-"`, `"Ad"`, or `None`).
- **`discrete_theta`** (`str | int | bool | None`, default `None`): Discrete theta angle (`"+"`/`0` or `"-"`/`1`) for disconnected orthogonal or Pin groups.
- **`label`** (`str | None`, default `None`): Ignored display label accepted when unpacking `QuiverNode(**d)` from JSON dictionaries.

##### Raises

- **`ValueError`**: Raised when both `rank` and `N` are omitted, or when the chosen Lie algebra, global form, and `(rank, N, epsilon)` triple are mutually inconsistent.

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

### 1.2 `EdgeList`

```python
class mqtools.EdgeList(iterable=())
```

`EdgeList` subclasses Python lists to store the matter connections returned by `CoreQuiver.edges` and `Quiver.edges`, producing ordered two-node triples $(u, v, w)$ with $u \le v$ followed by any multi-node hyperedge tuples. With `edges(data=False)` or `edges(data=True)`, one recovers the two-node NetworkX edge view.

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

### 1.3 `CoreQuiver`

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

`CoreQuiver` provides the base multigraph representation inherited by [`Quiver`](quiver.md#mqtools.Quiver). Internally, vertices and two-node channels reside in a `networkx.Graph` attribute, while higher-point matter couplings are normalized through `add_hyperedge`. We use this class to manage vertex insertion or removal and self-loop channel merging, together with dense adjacency-matrix extraction, without running full physical balance checks. Dictionary serialization and pruning of zero-dimension vertices (`drop_zeros`) are handled at this level as well.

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
    The main [`mqtools.Quiver`](quiver.md#mqtools.Quiver) class (covering [`Quiver.add_matter`](quiver.md#mqtools.Quiver.add_matter) and [`Quiver.add_hyperedge`](quiver.md#mqtools.Quiver.add_hyperedge), Hilbert-series solvers, and subtraction or deformation routines) is documented in [Quiver Class](quiver.md).

---

## 2. Construction & Matter Functions

<a id="mqtools.add_matter"></a>

### 2.1 `add_matter`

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

We provide `add_matter` as the functional counterpart of [`Quiver.add_matter`](quiver.md#mqtools.Quiver.add_matter). Given a dynamical vertex `node`, it attaches `count` hypermultiplets in representation `rep` (such as adjoint, rank-2 tensor, or fundamental matter) with the specified abelian charge and refreshes node excesses on the quiver.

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

### 2.2 `dynkin_quiver`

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

Given a Cartan--Killing label or `(series, rank)` pair, `dynkin_quiver` builds the corresponding finite (`affine=False`) or untwisted affine (`affine=True`) Dynkin quiver with all node ranks multiplied by $k \ge 1$.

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

### 2.3 `affine_dynkin_quiver`

```python
mqtools.affine_dynkin_quiver(
    algebra: str | tuple[str, int],
    n: int | None = None,
    *,
    k: int = 1,
) -> Quiver
```

`affine_dynkin_quiver` constructs the untwisted affine Dynkin quiver $k \cdot \mathfrak{g}^{(1)}$ with node ranks $N_i = k a_i^\vee$, where $a_i^\vee$ denote the dual Kac comarks of $\mathfrak{g}^{(1)}$. At $k = 1$, its Coulomb branch realizes $\overline{\mathcal{O}}_{\min}(\mathfrak{g})$ of quaternionic dimension $h^\vee(\mathfrak{g}) - 1$.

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

### 2.4 `star_quiver`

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

Given a sequence of $T_{\rho^{(a)}}[G]$ partitions or prebuilt tail quivers, `star_quiver` gauges their common flavor symmetry to assemble a Sicilian star-shaped magnetic quiver with a unitary or orthosymplectic central node (`central_node_type`, supporting global forms such as $\mathrm{Spin}$ or $\mathrm{O}^+$). Mismatched tail partition sums raise a `ValueError`.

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

### 3.1 `compute_excess`

```python
mqtools.compute_excess(quiver: Quiver) -> dict[int, int | float]
```

`compute_excess` determines the Gaiotto--Witten excess $e_v$ on every dynamical vertex of `quiver` (assigning `None` to flavor vertices) for classical or exceptional gauge algebras as well as unitary factors with non-simply-laced bonds or hyperedges. It returns the dictionary `{gauge_node_id: e_v}`.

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

### 3.2 `classify_quiver`

```python
mqtools.classify_quiver(quiver: Quiver) -> str
```

We classify a $3\text{d}\ \mathcal{N}=4$ magnetic quiver into the Gaiotto--Witten balance classes ("Good", "Ugly", or "Bad") with `classify_quiver`, combining local gauge excesses $e_v$ with collective block-monopole conformal dimensions $2\Delta(\mathbf{m})$. Here, $2\Delta(\mathbf{m}) > 1$ is required for every gauge-nontrivial monopole in a "Good" theory. On local vertices, "Good" balance holds whenever $e_v \ge 0$ on all gauge nodes (relaxed to $e_v \ge -1/2$ for abelian $\mathrm{Spin}(2)$ and $\mathrm{Pin}^{\pm}(2)$ factors) and no collective unitary, mixed-chain, or hyperedge monopole drops to $2\Delta \le 1$. Whenever minimal monopoles saturate the free-hypermultiplet unitarity bound $2\Delta = 1$ without a locally bad vertex, the quiver is labeled "Ugly" instead. Local unitarity violations, on the other hand, occur at $e_v < -1$ for $\mathrm{U}(N)$ nodes (or $e_v \le -1$ for $\mathrm{SU}(N)$ and orthosymplectic nodes) and at $e_v < 0$ for exceptional algebras. Any such violation assigns the "Bad" class. Notice that unframed scaled affine quivers $k \cdot \mathfrak{g}^{(1)}$ with $k \ge 2$ satisfy $e_v = 0$ on every vertex and remain "Good" at node level, even though `is_scaled_affine` returns `True`. In that regime, `coulomb_hs` issues an `MqtoolsWarning` because gauge-nontrivial $\Delta = 0$ block monopoles prevent convergence of the monopole sum.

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

### 3.3 `validate_excess`

```python
mqtools.validate_excess(
    quiver: Quiver,
    strict: bool = False,
) -> bool
```

`validate_excess` checks whether $e_v \ge 0$ holds on every gauge vertex of `quiver`, returning a boolean flag. When `strict=True`, underbalanced gauge nodes raise a `ValueError`.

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

### 3.4 `dim_cb`

```python
mqtools.dim_cb(quiver: Quiver) -> int
```

For any magnetic quiver $Q$, `dim_cb` computes $\dim_{\mathbb{H}}\mathcal{M}_C(Q) = \sum_{v \in V_{\text{gauge}}} \mathrm{rk}(\mathfrak{g}_v) - n_{\text{decouple}}$, where $n_{\text{decouple}} = \dim K$ counts the independent generators of the continuous central $\mathrm{U}(1)^k$ matter kernel on unitary gauge vertices.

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

### 3.5 `dim_hb`

```python
mqtools.dim_hb(
    quiver: Quiver,
    *,
    warn: bool = True,
) -> int | None
```

Under the assumption of complete Higgsing, `dim_hb` computes $\dim_{\mathbb{H}}\mathcal{M}_H(Q) = n_H - n_V + n_{\text{decouple}} + h_{\text{free}}$, returning `None` (with an `MqtoolsWarning` if `warn=True`) whenever non-Lagrangian bonds or negative $n_H - n_V + n_{\text{decouple}}$ obstruct the formula. Odd half-hypermultiplet counts on orthosymplectic nodes raise a `ValueError` by Witten's parity condition.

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

### 4.1 `compute_connection`

```python
mqtools.compute_connection(quiver: Quiver) -> int
```

`compute_connection` labels each connected component on `node.cluster` (`"0"`, `"1"`, $\dots$) after joining vertices coupled by multi-node hyperedges, returning the component count.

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

### 4.2 `is_star_shaped`

```python
mqtools.is_star_shaped(quiver: Quiver) -> bool
```

To test for Sicilian star topology, `is_star_shaped` checks that `quiver` forms a connected simply-laced tree without multi-node hyperedges or decoupled singlets and carries at most one vertex of degree $\ge 3$.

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

### 4.3 `find_center_node`

```python
mqtools.find_center_node(quiver: Quiver) -> int | None
```

We locate the central branching vertex of degree $\ge 3$ with `find_center_node` (falling back to the vertex of maximal $N_v$ along a linear chain, or `None` if multiple branching vertices exist).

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

### 4.4 `get_legs_lengths`

```python
mqtools.get_legs_lengths(quiver: Quiver) -> list[int]
```

After removing the central vertex, `get_legs_lengths` returns the sorted leg vertex counts (or `[]` when no unique center exists).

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

### 4.5 `is_e_shaped`

```python
mqtools.is_e_shaped(
    quiver: Quiver,
    algebra: str,
) -> bool
```

For $E_6$, $E_7$, or $E_8$, `is_e_shaped` checks whether the sorted leg lengths of `quiver` reproduce the finite exceptional Dynkin triple $(1, 2, 2)$, $(1, 2, 3)$, or $(1, 2, 4)$, respectively.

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

### 4.6 `is_scaled_affine`

```python
mqtools.is_scaled_affine(quiver: Quiver) -> bool
```

`is_scaled_affine` tests whether $\gcd_{v \in V}(N_v) > 1$ reduces `quiver` to an untwisted affine Dynkin diagram $\mathfrak{g}^{(1)}$.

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

### 4.7 `get_generating_partitions`

```python
mqtools.get_generating_partitions(quiver: Quiver) -> list[list[int]]
```

Outward from the central vertex of a unitary or orthosymplectic star-shaped quiver, `get_generating_partitions` inverts the rank profile along each leg to recover the defining integer partitions $\rho^{(a)}$ of the $T_{\rho^{(a)}}[G]$ tails.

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

### 5.1 `get_wl_hash`

```python
mqtools.get_wl_hash(
    quiver: Quiver,
    include_rebalancing: bool = True,
    include_free_hypers: bool = True,
) -> str
```

`get_wl_hash` computes a relabeling-invariant 32-character hexadecimal Weisfeiler--Lehman digest of `quiver` from its Lie algebras, global forms, ranks, flavor or rebalancing markers, decoupled singlet count, and directed edge or conjugate-normalized hyperedge charges.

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

### 5.2 `get_quiver_id`

```python
mqtools.get_quiver_id(
    quiver: Quiver,
    *,
    include_rebalancing: bool = False,
    include_free_hypers: bool = True,
) -> str
```

We index catalog entries by `get_quiver_id`. Because `include_rebalancing` defaults to `False` while `include_free_hypers` stays `True`, temporary FI rebalancing flags never split isomorphic quivers whereas distinct decoupled-singlet counts remain separated.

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

### 5.3 `are_isomorphic`

```python
mqtools.are_isomorphic(
    quiver1: Quiver,
    quiver2: Quiver,
    include_rebalancing: bool = True,
    include_free_hypers: bool = True,
) -> bool
```

Using VF2 matching on charge-oriented directed multigraphs (with multi-node hyperedges represented by typed hub vertices), `are_isomorphic` tests whether `quiver1` and `quiver2` coincide up to vertex relabeling.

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

### 5.4 `SymmetryGroup`

```python
class mqtools.SymmetryGroup(
    elements: list[list[tuple[int, ...]]] | None = None,
    nodes: list[int] | None = None,
)
```

`SymmetryGroup` subclasses Python lists to represent a finite vertex permutation group $\Gamma \subseteq \mathrm{Aut}(Q)$, encoding each element as a tuple sequence of disjoint cycles (empty for the identity). From any instance, `.order` and `.name` report the cardinality $\lvert\Gamma\rvert$ and finite-group label (such as $\mathbb{Z}_2$, $S_3$, or $D_4$), together with fixed vertices and permuted star legs. Subgroup enumeration and normality checks are available through `.subgroups()` and `.is_normal_in`.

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

### 5.5 `SubgroupList`

```python
class mqtools.SubgroupList(iterable=())
```

`SubgroupList` stores closed `SymmetryGroup` instances ordered by ascending cardinality $\lvert H\rvert$. Beyond integer indexing, one can look up subgroups by isomorphism label (e.g., `"Z2"` or `"S3"`) or wreathing shorthand and group them into conjugacy representatives with `.representatives()`.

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

### 5.6 `get_symmetries`

```python
mqtools.get_symmetries(
    quiver: Quiver,
    include_rebalancing: bool = True,
) -> SymmetryGroup
```

`get_symmetries` returns the full vertex automorphism group $\mathrm{Aut}(Q)$ preserving Lie algebras, global forms, ranks, flavor roles, and all edge or hyperedge charge channels.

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

### 5.7 `find_all_subgroups`

```python
mqtools.find_all_subgroups(
    group: list[list[tuple[int, ...]]] | SymmetryGroup | Quiver,
    nodes: Sequence[int] | Quiver | None = None,
) -> SubgroupList
```

Starting from a `SymmetryGroup`, cycle list, or `Quiver`, `find_all_subgroups` closes products of cyclic subgroups to enumerate every subgroup $H \subseteq G$.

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

### 5.8 `generate_subgroup`

```python
mqtools.generate_subgroup(
    generators: Sequence[Any],
    nodes: Sequence[int] | Quiver | None = None,
) -> SymmetryGroup
```

`generate_subgroup` forms the finite permutation closure $\langle g_1, \dots, g_k \rangle$ from `generators` given as disjoint-cycle lists or vertex bijections.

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

### 6.1 `plot_quiver`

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

We draw an individual magnetic quiver (passed as a `Quiver`, ASCII chain string, or dictionary) with `plot_quiver` using NetworkX coordinates and Matplotlib patches. Here, gauge vertices appear as circles and flavors as squares. Depending on the chosen `layout` and `label` mode, nodes are arranged by linear or force-directed coordinates and annotated by defining dimension $N_v$ or Cartan rank $r_v$ (or by algebra and excess $e_v$). Custom `node_color` fills accept standard LaTeX color mixes or RGB values. Whenever multi-node hyperedges are present, a central black hub dot connects to each incident vertex through solid spokes for full hypermultiplets and dashed spokes for pseudoreal half-hypermultiplets. Higher multiplicities are printed beside the hub. Double and triple non-simply-laced bonds, on the other hand, appear as parallel lines carrying a long-to-short root arrow, whereas general two-node abelian charge pairs display $(q_u, q_v)$ for $u < v$.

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

### 6.2 `plot_quivers`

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

Given an iterable of quivers or a `{title: quiver}` mapping, `plot_quivers` arranges a multi-panel Matplotlib figure supporting shared or per-panel vertex labels and color overrides (`node_color`). Multiple Lie algebra families trigger an automatic figure legend.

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

### 6.3 `to_tikz`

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

`to_tikz` formats a `Quiver`, ASCII chain string, or stratification diagram as a standalone LaTeX TikZ environment under Hanany--Witten or colored styling, writing the result to `filename` whenever a path is provided. Orthogonal and symplectic vertices default to shaded fills. When custom colors are passed through `node_color` (as a uniform shade or index-keyed dictionary), standard LaTeX color mixes become inline fill options while hex or RGB values generate scoped color definitions. Note that `include_preamble=True` prepends the required package header.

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

### 6.4 `tikz_preamble`

```python
mqtools.tikz_preamble() -> str
```

`tikz_preamble` returns the 41-line LaTeX `\usepackage{tikz,tikz-cd}` header and gauge or flavor node styles required to compile standalone figures.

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

### 7.1 `symbols`

```python
mqtools.symbols(
    names: str | Sequence[str],
    positive: bool = True,
    **assumptions: Any,
) -> Any
```

For symbolic series manipulations, `symbols` creates SymPy variables constrained to the positive real half-line $t, z_i, x_i \in \mathbb{R}_{>0}$ so that plethystic logarithms and Weyl character substitutions avoid branch-cut ambiguities.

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

### 7.2 `var`

```python
mqtools.var(
    names: str | Sequence[str],
    positive: bool = True,
    **assumptions: Any,
) -> Any
```

`var` provides a concise alias for [`symbols`](#mqtools.symbols) without injecting names into the caller's global namespace.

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

### 7.3 `MqtoolsWarning`

```python
class mqtools.MqtoolsWarning(UserWarning)
```

`MqtoolsWarning` subclasses `UserWarning` to flag non-Lagrangian bonds or incomplete Higgsing without halting a scan.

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

### 7.4 `mute_warnings`

```python
mqtools.mute_warnings(*, permanent: bool = False) -> _MuteWarningsContext
```

Inside a `with mq.mute_warnings():` context, all `MqtoolsWarning` messages are suppressed temporarily and restored upon exit, whereas setting `permanent=True` silences warnings for the remainder of the Python session.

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

### 7.5 `set_warnings`

```python
mqtools.set_warnings(enabled: bool = True) -> bool
```

We toggle session-wide warning output with `set_warnings(enabled)`.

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

### 8.1 `MQDB_MAGIC`

```python
mqtools.MQDB_MAGIC: bytes = b"MQDB\x01\n"
```

At the start of every compressed `.mqdb` archive, the six-byte header `MQDB_MAGIC` (`b"MQDB\x01\n"`) allows [`load`](#mqtools.load) and [`read_mqdb`](#mqtools.read_mqdb) to distinguish binary catalogs from plain JSON text or raw gzip streams.

```python
import mqtools as mq

print(mq.MQDB_MAGIC, len(mq.MQDB_MAGIC))
```

```text
b'MQDB\x01\n' 6
```

---

<a id="mqtools.MQDB_FORMAT_VERSION"></a>

### 8.2 `MQDB_FORMAT_VERSION`

```python
mqtools.MQDB_FORMAT_VERSION: str = "2.0"
```

Here, `MQDB_FORMAT_VERSION` records the archive format release (`"2.0"`).

```python
import mqtools as mq

print(mq.MQDB_FORMAT_VERSION)
```

```text
2.0
```

---

<a id="mqtools.MQDB_SCHEMA"></a>

### 8.3 `MQDB_SCHEMA`

```python
mqtools.MQDB_SCHEMA: str = "mqtools_database"
```

Saved [`QuiverDatabase`](#mqtools.QuiverDatabase) catalogs store `MQDB_SCHEMA` (`"mqtools_database"`) inside their top-level `"schema"` field to identify multi-record theory tables during loading.

```python
import mqtools as mq

print(mq.MQDB_SCHEMA)
```

```text
mqtools_database
```

---

<a id="QuiverRecord"></a><a id="mqtools.QuiverRecord"></a>

### 8.4 `QuiverRecord`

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

`QuiverRecord` pairs a single `Quiver` in a [`QuiverDatabase`](#mqtools.QuiverDatabase) with precomputed [`SeriesResult`](series_result.md#mqtools.SeriesResult) expansions (Coulomb or Higgs Hilbert series together with plethystic logarithms) as well as symmetry algebra labels and arXiv bibliography tags. One can recompute and attach series in place using `compute_hs`. Dictionary conversion and disk saving are provided on each record.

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

### 8.5 `QuiverDatabase`

```python
class mqtools.QuiverDatabase(
    records: Iterable[QuiverRecord | Mapping[str, Any] | Quiver] | None = None,
    metadata: Mapping[str, Any] | None = None,
    *,
    keep_benchmark_info: bool = False,
)
```

`QuiverDatabase` organizes an indexed catalog of [`QuiverRecord`](#mqtools.QuiverRecord) entries for systematic magnetic-quiver scans and benchmark suites. Individual records can be retrieved by integer position or string identifier. Through `db.filter`, we can isolate theories matching specific global symmetry algebras or user-defined predicate functions (such as dimension bounds and arXiv tags). With `db.unique`, duplicate quivers or identical series expansions collapse into one entry. In particular, deduplication keeps the highest-order Hilbert-series representative for each equivalence class while recording occurrence counts and source arXiv references inside the surviving record metadata dictionary. We summarize catalog contents with `summary` and write binary archives or tabular files to disk. Unless benchmark retention is enabled at load time, internal timing comparison fields are omitted.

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

#### 8.5.1 Tabular Export with `QuiverDatabase.to_dataframe`

```python
QuiverDatabase.to_dataframe() -> Any
```

When `pandas` is installed, `to_dataframe` converts the catalog into a tabular `DataFrame` containing one row per [`QuiverRecord`](#mqtools.QuiverRecord) with live quiver and series objects together with identifier and arXiv columns. Missing dataframe support raises an `ImportError`.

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

### 8.6 `save`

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

For persistent storage of magnetic-quiver scans, `save` writes any `mqtools` object (such as a catalog, quiver, Hilbert-series result, or nested Python collection) into a compressed `.mqdb` archive prefixed by [`MQDB_MAGIC`](#mqtools.MQDB_MAGIC) or a JSON or tabular file. It returns the output `Path`.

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

### 8.7 `load`

```python
mqtools.load(
    path: str | Path,
    format: str | None = None,
    *,
    keep_benchmark_info: bool = False,
) -> Any
```

We restore saved catalogs and objects from `path` with `load`. By inspecting the [`MQDB_MAGIC`](#mqtools.MQDB_MAGIC) header (or the gzip bytes and file suffix when `format` is omitted), the loader reconstructs embedded type tags into live quivers and series objects without executing arbitrary code. Internal benchmark fields are kept only when `keep_benchmark_info=True`.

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

### 8.8 `read_mqdb`

```python
mqtools.read_mqdb(
    path: str | Path,
    *,
    keep_benchmark_info: bool = False,
) -> Any
```

After verifying the six-byte [`MQDB_MAGIC`](#mqtools.MQDB_MAGIC) prefix on `path`, `read_mqdb` decompresses the UTF-8 JSON stream to reconstruct the stored catalog or quiver object. Benchmark comparison fields are preserved if `keep_benchmark_info=True`.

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

### 8.9 `read_json`

```python
mqtools.read_json(
    path: str | Path,
    *,
    keep_benchmark_info: bool = False,
) -> Any
```

`read_json` parses plain or gzip-compressed UTF-8 JSON files from disk. Every dictionary carrying an internal type tag is converted back into a live `QuiverDatabase` or `Quiver` object (together with any attached Hilbert-series expansions), keeping benchmark fields whenever `keep_benchmark_info=True`.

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

### 8.10 `read_csv`

```python
mqtools.read_csv(path: str | Path) -> QuiverDatabase
```

From a tabular file written by `QuiverDatabase.to_csv`, `read_csv` rebuilds the full [`QuiverDatabase`](#mqtools.QuiverDatabase) using the embedded JSON columns (or falls back to flat scalar columns on external spreadsheets).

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

### 8.11 `read_pickle`

```python
mqtools.read_pickle(path: str | Path) -> Any
```

`read_pickle` deserializes a Python object from a plain or gzipped pickle file.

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

### 8.12 `to_pickle`

```python
mqtools.to_pickle(
    obj: Any,
    path: str | Path,
    *,
    compress: bool = False,
) -> Path
```

When binary Python serialization is needed for local caching, `to_pickle` writes `obj` to `path` and applies gzip compression whenever `compress=True` or the filename ends in `.gz`. It returns the resolved output path.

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

### 8.13 `convert_database`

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

We translate saved catalogs between archive formats with `convert_database`. Reading `source_path` and writing `target_path` converts between binary `.mqdb` archives and JSON or tabular CSV files (as well as pickle streams, preserving benchmark fields if `keep_benchmark_info=True`) before returning the destination path.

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
