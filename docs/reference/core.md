# Reference: Core Quivers, Topology & Export

In this reference, we document the graph classes and balance formulas of `mqtools` together with its automorphism routines, plotting functions, and `.mqdb` files. Here, `QuiverNode` and `EdgeList` store vertices and hypermultiplet couplings inside `CoreQuiver`. Starting from builders for finite or affine Dynkin diagrams and star-shaped quivers, one computes node excesses $e_v$ and collective monopole weights to check Gaiotto--Witten balance, while obtaining the quaternionic dimensions $\dim_{\mathbb{H}}\mathcal{M}_C$ and $\dim_{\mathbb{H}}\mathcal{M}_H$ of the moduli spaces. Along the legs of a star quiver, we can invert rank profiles into generating partitions, or else compute Weisfeiler--Lehman hashes and every subgroup of $\mathrm{Aut}(Q)$. Finally, quiver diagrams can be drawn in Matplotlib or exported to LaTeX TikZ environments, and theory catalogs are saved to disk.

The [`Quiver`](quiver.md#mqtools.Quiver) class is covered in [Quiver Class](quiver.md), whereas worked examples appear in [Quiver Construction & Manipulation](../guides/01_quiver_construction.md) and [Topology, Balance & Automorphisms](../guides/02_topology_and_symmetries.md), as well as [`.mqdb` Archives & Databases](../guides/19_database_io_and_serialization.md).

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
    algebra: str | None = None,
    epsilon: int | None = None,
    *,
    N: int | None = None,
    global_form: str | None = None,
    discrete_theta: str | int | bool | None = None,
    decoration: str | int | None = None,
    label: str | None = None,
)
```

`QuiverNode` stores the Lie algebra $\mathfrak{g}_v$ and group data of a gauge vertex (`is_flavor=False`) or flavor vertex (`is_flavor=True`) in a $3\text{d}\ \mathcal{N}=4$ quiver $Q$. Here, $r_v = \mathrm{rk}(\mathfrak{g}_v)$ denotes the Cartan rank. Together with $r_v$ and $\mathfrak{g}_v$, each vertex records the zero-weight multiplicity $\varepsilon_v$ of its defining representation and any global form or discrete $\theta$-angle, so that the defining dimension $N_v$ is given by

$$
N_v = \begin{cases}
r_v & \text{for } \mathrm{U}(r_v) \, , \\
r_v + 1 & \text{for } \mathrm{SU}(r_v + 1) \quad (r_v \ge 1) \, , \\
2r_v + \varepsilon_v & \text{for } \mathrm{SO}(2r_v + \varepsilon_v) \quad (\varepsilon_v \in \{0, 1\}) \, , \\
2r_v & \text{for } \mathrm{USp}(2r_v) \equiv \mathrm{Sp}(r_v) \, , \\
7, 26, 27, 56, 248 & \text{for } G_2, F_4, E_6, E_7, E_8 \, .
\end{cases}
$$

One can read or update `node.N` and convert between node strings and dictionaries through `QuiverNode.from_str` and `node.to_dict`, while `.label`, `.decorated_label`, and `.latex` format the vertex in plain text (appending `{dec=...}` when `decoration` is set) or LaTeX.

##### Parameters

- **`rank`** (`int | str | None`, default `None`): Cartan rank $r_v$, or a node string such as `"U(2)"`, `"[SU(3)]"`, `"Spin(7)"`, `"O+(4)"`, `"USp(4)"`, or `"G2"`.
- **`is_flavor`** (`bool`, default `False`): `True` for a flavor node, `False` for a gauge node.
- **`is_rebalancing`** (`bool`, default `False`): Marks $\mathrm{U}(m)$ nodes inserted to restore balance during quiver subtractions or FI deformations.
- **`excess_number`** (`int | float | None`, default `None`): Cached node excess $e_v$.
- **`cluster`** (`str | None`, default `None`): Connected-component label assigned by `compute_connection`.
- **`algebra`** (`str | None`, default `None`): Lie algebra $\mathfrak{g}_v$ (`"U"`, `"SU"`, `"SO"`, `"USp"`, or one of $G_2, F_4, E_6, E_7, E_8$; defaults to `"U"` when omitted).
- **`epsilon`** (`int | None`, default `None`): Zero-weight multiplicity $\varepsilon_v$ in the defining representation, taking $\varepsilon_v \in \{0, 1\}$ for $\mathrm{SO}(2r_v + \varepsilon_v)$ and $\varepsilon_v \in \{1, 2, 8\}$ on $(G_2, F_4, E_8)$.
- **`N`** (`int | None`, default `None`): Defining representation dimension $N_v$. When `rank` is omitted, $N_v$ fixes both $r_v$ and $\varepsilon_v$.
- **`global_form`** (`str | None`, default `None`): Global form of the Lie group (`"Spin"`, `"O"`, `"O+"`, `"O-"`, `"Pin+"`, `"Pin-"`, `"Ad"`, `"PSU"`, `"SU/Z{d}"` with $d \mid N_v$, `"U/Z{k}"` with $k \ge 2$, or `None`).
- **`discrete_theta`** (`str | int | bool | None`, default `None`): Discrete $\theta$-angle (`"+"`/`0` or `"-"`/`1`) for disconnected orthogonal or Pin groups.
- **`decoration`** (`str | int | None`, default `None`): Decoration identifier linking vertices folded under decorated quiver subtraction (displayed via `.decorated_label`).
- **`label`** (`str | None`, default `None`): Ignored display label accepted when unpacking `QuiverNode(**d)` from JSON dictionaries.

##### Raises

- **`ValueError`**: Raised when both `rank` and `N` are omitted, or when the Lie algebra, global form, and `(rank, N, epsilon)` triple are inconsistent.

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

<a id="mqtools.QuiverNode.cyclic_quotient_order"></a>

#### 1.1.1 `QuiverNode.cyclic_quotient_order`

```python
QuiverNode.cyclic_quotient_order: int
```

For unitary and $\mathrm{SU}(N_v)$ vertices, setting `global_form` to `"PSU"`, `"SU/Z{d}"` (with $d \mid N_v$ and $2 \le d < N_v$, since $d = N_v$ normalizes to `"PSU"` and $d = 1$ to `None`), or `"U/Z{k}"` (with $k \ge 2$) specifies a quotient by a cyclic subgroup of the center, so that `cyclic_quotient_order` gives $N_v$, $d$, or $k$, respectively. In all other cases, it gives $1$.

```python
import mqtools as mq

for spec in ("SU(4)", "SU(4)/Z2", "PSU(3)", "U(3)/Z3"):
    nd = mq.QuiverNode.from_str(spec)
    print(
        f"{spec:8s} -> global_form={nd.global_form!r}, "
        f"order={nd.cyclic_quotient_order}"
    )
```

```text
SU(4)    -> global_form=None, order=1
SU(4)/Z2 -> global_form='SU/Z2', order=2
PSU(3)   -> global_form='PSU', order=3
U(3)/Z3  -> global_form='U/Z3', order=3
```

---

<a id="mqtools.EdgeList"></a>

### 1.2 `EdgeList`

```python
class mqtools.EdgeList(iterable=())
```

`EdgeList` holds the matter couplings returned by `CoreQuiver.edges` and `Quiver.edges` as ordered triples $(u, v, w)$ on two nodes with $u \le v$, followed by any hyperedge tuples. With `edges(data=False)` or `edges(data=True)`, one recovers the edge view in NetworkX on two-node couplings.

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
    free_twisted_hypers: int = 0,
    free_hypers_quotient: Any = None,
    free_twisted_hypers_quotient: Any = None,
)
```

Inherited by [`Quiver`](quiver.md#mqtools.Quiver), `CoreQuiver` stores vertices and two-node couplings in a `networkx.Graph`, while attaching multilinear hypermultiplets through `add_hyperedge` and tracking any abelian quotients on its free sectors. Here, `free_hypers` and `free_twisted_hypers` count decoupled hypermultiplets and twisted hypermultiplets. Without running balance checks, we can insert or remove vertices, read out the adjacency matrix, convert quivers to dictionaries, and drop nodes of zero dimension with `drop_zeros`.

```python
import mqtools as mq

cq = mq.CoreQuiver(
    [1, 2, "[3]"],
    [(0, 1), (1, 2)],
    free_hypers=2,
    free_twisted_hypers=1,
    free_hypers_quotient=2,
)
print("n:", cq.n, "ranks:", cq.ranks, "edges:", cq.edges)
print(
    "free:",
    cq.free_hypers,
    cq.free_hypers_quotient,
    "twisted:",
    cq.free_twisted_hypers,
)
```

```text
n: 3 ranks: {0: 1, 1: 2, 2: 3} edges: [(0, 1, 1), (1, 2, 1)]
free: 2 2 twisted: 1
```

#### 1.3.1 Node & Subgraph Decorations

```python
CoreQuiver.set_decoration(
    nodes: int | Sequence[int],
    label: str | int | None = "1",
    *,
    color: str | None = None,
) -> CoreQuiver

CoreQuiver.clear_decorations() -> CoreQuiver
```

Whenever multiple subtractions on a non-simply-laced quiver leave correlated nodes of equal rank, we use `set_decoration` to tag `nodes` with a common `label` (and optional highlight `color`), which updates `.decorations` (`{node_idx: label}`) and `.decoration_groups`. On the other hand, `clear_decorations` removes all markers.

```python
import mqtools as mq

cq = mq.CoreQuiver([1, 2, 1], [(0, 1), (1, 2)])
cq.set_decoration([0, 2], label="a", color="RoyalBlue")
print("dec:", cq.decorations, "groups:", len(cq.decoration_groups))
cq.clear_decorations()
print("cleared:", cq.decorations)
```

```text
dec: {0: 'a', 2: 'a'} groups: 1
cleared: {}
```

---

<a id="mqtools.QuiverUnion"></a>

### 1.4 `QuiverUnion`

```python
class mqtools.QuiverUnion(
    cones: Sequence[Quiver | str | Mapping[str, Any]],
    *,
    intersections: Mapping[frozenset[int] | tuple[int, ...] | str, Quiver | str | Mapping[str, Any]] | Sequence[Quiver | str | Mapping[str, Any]] | None = None,
    branch: str = "coulomb",
    label: str | None = None,
)
```

In hyperkähler quotients with multiple branches, spinor magnetic quivers at infinite coupling, or NS5/D3 brane locking, the moduli space decomposes into a union of cones $\mathcal{M} = \bigcup_{a=1}^{m} \mathcal{C}_a$ represented by `QuiverUnion`. Here, each cone is specified by a quiver $Q_a$. Given $\{Q_a\}_{a=1}^m$ and their intersections $\{Q_I\}_{\lvert I\rvert \ge 2}$ for $\mathcal{C}_I = \bigcap_{a \in I} \mathcal{C}_a$, the methods `.coulomb_hs()` and `.higgs_hs()` compute the Hilbert series by inclusion-exclusion, which reads

$$
\mathrm{HS}\!\left(\bigcup_{a=1}^{m} \mathcal{C}_a;\, t\right) = \sum_{\varnothing \neq I \subseteq \{1,\dots,m\}} (-1)^{\lvert I\rvert - 1}\, \mathrm{HS}(\mathcal{C}_I;\, t) \, .
$$

Here, `.n_cones` gives $m$, while `.dim_cb` and `.dim_hb` return $\max_a \dim_{\mathbb{H}}\mathcal{M}_{C,H}(Q_a)$. Pairwise and higher-order intersections are returned by `.intersections()`, whereas packing all cones into a disconnected [`Quiver`](quiver.md#mqtools.Quiver) is done through `.to_packed_quiver()`. When explicit `intersections` are not supplied at construction, `.intersections(compute=True)` resolves missing cone meets by a heuristic search for common lower-bound leaves of maximal dimension in the undecorated Coulomb-branch [`HasseDiagram`](diagrams.md#mqtools.HasseDiagram).

```python
import mqtools as mq

qu = mq.quotient_subtract(mq.affine_dynkin_quiver("D4"), "SU(2)")
print(type(qu).__name__, "cones:", qu.n_cones, "dim_CB:", qu.dim_cb)
print("CB HS:", qu.coulomb_hs(order=2))
```

```text
QuiverUnion cones: 3 dim_CB: 2
CB HS: 1 + 9*t + 42*t**2
```

<a id="quiver"></a><a id="mqtools.Quiver"></a><a id="mqtools.Quiver.add_matter"></a><a id="mqtools.Quiver.add_hyperedge"></a>

!!! note "The `Quiver` Class"
    The [`mqtools.Quiver`](quiver.md#mqtools.Quiver) class (including [`Quiver.add_matter`](quiver.md#mqtools.Quiver.add_matter) and [`Quiver.add_hyperedge`](quiver.md#mqtools.Quiver.add_hyperedge), Hilbert-series computations, and quiver subtractions or deformations) is documented in [Quiver Class](quiver.md).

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

We use `add_matter` as the functional counterpart of [`Quiver.add_matter`](quiver.md#mqtools.Quiver.add_matter). Given a gauge vertex, it attaches `count` hypermultiplets in the representation `rep` (such as adjoint, symmetric or antisymmetric tensor, or fundamental matter) with the specified abelian charge and updates the node excesses of the quiver.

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
    twist: int = 1,
) -> Quiver
```

`dynkin_quiver` constructs the finite, untwisted affine ($\ell = 1$), or twisted affine ($\ell \in \{2, 3\}$) Dynkin quiver $\mathfrak{g}^{(\ell)}$ from a Cartan--Killing label, group name, or series-and-rank pair with comark ranks $N_i = k a_i^\vee$ ($k \ge 1$, where $\ell = \texttt{twist}$). In the finite case, setting `unit_ranks=True` assigns uniform rank $k$ to every vertex instead (combining it with `affine=True` raises a `ValueError`).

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
    k: int = 1,
    *,
    twist: int = 1,
) -> Quiver
```

`affine_dynkin_quiver` builds the untwisted ($\ell = 1$) or twisted ($\ell \in \{2, 3\}$) affine quiver $k \cdot \mathfrak{g}^{(\ell)}$ of unitary gauge nodes with ranks $N_i = k a_i^\vee$, where $a_i^\vee$ are the dual Kac comarks of $\mathfrak{g}^{(\ell)}$ and $\ell = \texttt{twist}$. At $k = 1$ and $\ell = 1$, every node is balanced and $\mathcal{M}_C(\mathfrak{g}^{(1)}) = \overline{\mathcal{O}}_{\min}(\mathfrak{g})$ has quaternionic dimension $h^\vee(\mathfrak{g}) - 1$.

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

Given a sequence of partitions $\rho^{(a)}$ or tail quivers $T_{\rho^{(a)}}[G]$, `star_quiver` gauges their common flavor symmetry to build a star-shaped magnetic quiver with central gauge algebra `central_node_type` (unitary or orthosymplectic, including global forms such as $\mathrm{Spin}$ or $\mathrm{O}^\pm$). If the partition sums disagree between legs, a `ValueError` is raised.

```python
import mqtools as mq

q = mq.star_quiver([[2, 2], [2, 1, 1], [1, 1, 1, 1]], central_node_type="U")
print("n:", q.n, "center:", q[0].label, "dims:", (mq.dim_cb(q), mq.dim_hb(q)))
```

```text
n: 7 center: U(4) dims: (14, 0)
```

---

<a id="mqtools.fold_quiver"></a>

### 2.5 `fold_quiver`

```python
mqtools.fold_quiver(
    quiver: Any,
    orbits: Sequence[Sequence[int]],
    *,
    copy_quiver: bool = True,
    clear_folded_decoration: bool = False,
) -> Quiver
```

Given disjoint vertex orbits $O_1, \dots, O_s \subset V(Q)$ of equal-rank nodes without intra-orbit edges, `fold_quiver` performs diagrammatic folding onto a non-simply-laced quiver by identifying each orbit $O_a$ of size $\lvert O_a\rvert = \ell_a$ into a single short-root vertex and multiplying its incident charge weight by $\ell_a$. Folding the three outer $\mathrm{U}(1)$ legs of $D_4^{(1)}$ into one orbit of length $3$ produces the triple bond of $G_2^{(1)}$.

```python
import mqtools as mq

qf = mq.fold_quiver(mq.affine_dynkin_quiver("D4"), [[0, 1, 3]])
print("ranks:", qf.ranks, "edges:", qf.edges)
```

```text
ranks: {0: 1, 1: 2, 2: 1} edges: [(0, 1, (1, 1, 3)), (1, 2, 1)]
```

---

## 3. Balance Classification & Moduli Space Dimensions

<a id="mqtools.compute_excess"></a>

### 3.1 `compute_excess`

```python
mqtools.compute_excess(quiver: Quiver) -> dict[int, int | float]
```

For each gauge vertex $v \in V_{\text{gauge}}(Q)$ with Lie algebra $\mathfrak{g}_v$ coupled to $N_{f,v}$ fundamental hypermultiplets (or $2N_{f,v}$ half-hypermultiplets), `compute_excess` returns `{v: e_v}`, where the node excess is given by

$$
e_v = \begin{cases}
N_{f,v} - 2N_v & \text{for } \mathfrak{g}_v = \mathfrak{u}(N_v) \, , \\
N_{f,v} - 2N_v + 1 & \text{for } \mathfrak{g}_v = \mathfrak{su}(N_v) \, , \\
N_{f,v} - N_v + 1 & \text{for } \mathfrak{g}_v = \mathfrak{so}(N_v) \, , \\
N_{f,v} - 2r_v - 1 & \text{for } \mathfrak{g}_v = \mathfrak{usp}(2r_v) \, , \\
N_{f,v} - s(\mathfrak{g}_v) & \text{for } \mathfrak{g}_v \in \{\mathfrak{g}_2, \mathfrak{f}_4, \mathfrak{e}_6, \mathfrak{e}_7, \mathfrak{e}_8\} \, ,
\end{cases}
$$

with $(s(\mathfrak{g}_2), s(\mathfrak{f}_4), s(\mathfrak{e}_6), s(\mathfrak{e}_7), s(\mathfrak{e}_8)) = (4, 3, 4, 3, 2)$. Flavor vertices are omitted from the dictionary.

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

`classify_quiver` classifies a $3\text{d}\ \mathcal{N}=4$ quiver into "Good", "Ugly", or "Bad" by combining the node excesses $e_v$ with the conformal dimensions $\Delta(\mathbf{m})$ of monopole fluxes supported on connected subquivers. Here, $\Delta(\mathbf{m}) > 1/2$ is required for every nonzero gauge flux in a good theory. Each gauge vertex must then satisfy $e_v \ge 0$, shifted down to $e_v \ge -1/2$ on $\mathrm{Spin}(2)$ and $\mathrm{Pin}^{\pm}(2)$ factors. Whenever the minimal monopoles saturate $\Delta(\mathbf{m}) = 1/2$ so that free twisted hypermultiplets decouple without any $\Delta \le 0$ flux, the quiver is classified as ugly instead. A theory becomes bad whenever any monopole reaches $\Delta(\mathbf{m}) \le 0$ on a connected subquiver. At a single node, this bad regime includes $e_v < -1$ on $\mathfrak{u}(N_v)$ or $e_v \le -1$ on $\mathfrak{su}(N_v)$ and orthosymplectic algebras. Exceptional gauge vertices require non-negative excess $e_v \ge 0$ for unitarity. An unframed affine quiver $k \cdot \mathfrak{g}^{(1)}$ at $k \ge 2$ satisfies $e_v = 0$ on every vertex and remains good at node level even though `is_scaled_affine` holds. Collective fluxes on the affine subquiver still carry $\Delta = 0$ unless framing is attached. In `coulomb_hs`, those zero-dimension monopoles give $c_0 > 1$ and trigger an `MqtoolsWarning`.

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

`validate_excess` tests whether $e_v \ge 0$ holds on every gauge vertex, returning `True` or `False`. When `strict=True`, any underbalanced gauge node raises a `ValueError`.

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

`dim_cb` computes the quaternionic dimension of the Coulomb branch, $\dim_{\mathbb{H}}\mathcal{M}_C(Q) = \sum_{v \in V_{\text{gauge}}} r_v - n_{\text{decouple}} + h_{\text{tw}}$, where $r_v = \mathrm{rk}(\mathfrak{g}_v)$, $n_{\text{decouple}}$ counts decoupled $\mathrm{U}(1)$ factors acting as the identity on all matter fields, and $h_{\text{tw}}$ is the count `free_twisted_hypers` of decoupled twisted hypermultiplets on the Coulomb branch.

```python
import mqtools as mq

print("T[SU(4)]       :", mq.dim_cb(mq.Quiver("(1)-(2)-(3)-[4]")))
print("E7^(1)         :", mq.dim_cb(mq.affine_dynkin_quiver("E7")))
print("U(1)-[2] + 3 tw:", mq.dim_cb(mq.Quiver("(1)-[2]", free_twisted_hypers=3)))
```

```text
T[SU(4)]       : 6
E7^(1)         : 17
U(1)-[2] + 3 tw: 4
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

Assuming complete Higgsing, `dim_hb` computes $\dim_{\mathbb{H}}\mathcal{M}_H(Q) = \tfrac{1}{2}\dim_{\mathbb{C}}\mathcal{R}_{\text{half}} - \dim(G) + n_{\text{decouple}} + h_{\text{free}}$. For non-simply-laced arrows with $|q_v| > 1$ on non-abelian nodes (which have no $3\text{d}$ Lagrangian Higgs branch) or whenever this combination turns negative, the routine returns `None` and issues an `MqtoolsWarning` unless `warn=False`. An odd number of fundamental half-hypermultiplets on an orthosymplectic node raises a `ValueError`.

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

After joining vertices coupled by multi-node hyperedges, `compute_connection` writes a component label (`"0"`, `"1"`, $\dots$) into `node.cluster` on every vertex. It then returns the component count.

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

We check with `is_star_shaped` whether `quiver` is a connected, simply-laced tree without hyperedges or free hypermultiplets that has at most one vertex of degree $\ge 3$.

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

On a star-shaped quiver, `find_center_node` returns the branching vertex of degree $\ge 3$. Along a linear chain, however, it selects the vertex of maximal $N_v$, whereas graphs with multiple branching vertices give `None`.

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

`get_legs_lengths` removes the central vertex and returns the vertex counts along each leg in ascending order, or `[]` when no unique center exists.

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

For $E_6$, $E_7$, or $E_8$, `is_e_shaped` checks whether `quiver` is an unframed star-shaped quiver whose sorted leg lengths match $(1, 2, 2)$, $(1, 2, 3)$, or $(1, 2, 4)$, respectively.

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

`is_scaled_affine` checks whether `quiver` is an unframed multiple $k \cdot \mathfrak{g}^{(1)}$ with $k = \gcd_{v \in V}(N_v) > 1$ of an affine Dynkin quiver $\mathfrak{g}^{(1)}$.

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

Starting from the central node of an unframed star-shaped quiver, `get_generating_partitions` inverts each leg of length $L$ in $O(L)$ steps to recover the partitions $\rho^{(a)}$ of its $T_{\rho^{(a)}}[G]$ tails, while returning `[]` on framed or non-star quivers. On unitary legs attached to a $\mathrm{U}(N)$ or an $\mathrm{SU}(N)$ center, consecutive rank drops $N - N_1, N_1 - N_2, \dots, N_L$ determine $\rho^{(a)}$ once convexity holds. For orthosymplectic centers (`SO_even`, `SO_odd`, and `USp`, including `USp_prime` legs), backward rank-difference dynamic programming inverts the alternating $(\mathfrak{g}_k, N_k)$ chain against the forward Gaiotto--Witten rank equations and selects the maximal admissible $B$-, $C$-, or $D$-partition in dominance order whenever Lusztig collapse sends several partitions to the same gauge tail.

```python
import mqtools as mq

q_e7 = mq.affine_dynkin_quiver("E7")
q_osp = mq.Quiver.star_quiver(
    [[2, 2, 1, 1], [1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]],
    algebra="SO",
)
print("E7^(1) :", mq.get_generating_partitions(q_e7))
print("SO(6)  :", mq.get_generating_partitions(q_osp))
```

```text
E7^(1) : [[1, 1, 1, 1], [1, 1, 1, 1], [2, 2]]
SO(6)  : [[2, 2, 1, 1], [1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]]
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
    include_decoration: bool = True,
) -> str
```

`get_wl_hash` computes a 32-character hexadecimal Weisfeiler--Lehman hash of `quiver` that is invariant under vertex relabeling, accounting for Lie algebras, global forms, ranks, flavor or rebalancing markers, node decorations (when `include_decoration=True`), free hypermultiplets, and directed bond or hyperedge charges.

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

We index catalog entries with `get_quiver_id`. Since `include_rebalancing` defaults to `False` while `include_free_hypers` remains `True`, transient rebalancing markers from FI deformations do not split isomorphic quivers, whereas distinct free-hypermultiplet counts remain separated.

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
    include_decoration: bool = True,
) -> bool
```

`are_isomorphic` checks whether `quiver1` and `quiver2` are isomorphic up to vertex relabeling (and decoration-group permutation when `include_decoration=True`) using VF2 matching on directed multigraphs oriented by charge, representing multi-node couplings through hub vertices.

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

`SymmetryGroup` represents a finite permutation subgroup $\Gamma \subseteq \mathrm{Aut}(Q)$ on the vertices of $Q$, storing each element as a list of disjoint cycles (empty for the identity). Its `.order` and `.name` attributes give $\lvert\Gamma\rvert$ and standard finite-group labels (such as $\mathbb{Z}_2$, $S_3$, or $D_4$) together with fixed vertices and permuted star legs, while `.subgroups()` and `.is_normal_in` enumerate subgroups and test normality.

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
class mqtools.SubgroupList(
    iterable: Iterable[SymmetryGroup] = (),
    *,
    ambient: SymmetryGroup | None = None,
)
```

`SubgroupList` holds closed `SymmetryGroup` subgroups ordered by ascending cardinality $\lvert H\rvert$. Beyond integer indexing, one can look up subgroups by group label (e.g., `"Z2"` or `"S3"`) or wreathing shorthand and collect conjugacy-class representatives with `.representatives()`.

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
    include_decoration: bool = True,
) -> SymmetryGroup
```

`get_symmetries` returns the vertex automorphism group $\mathrm{Aut}(Q)$ preserving Lie algebras, global forms, ranks, gauge or flavor roles, decoration groups (when `include_decoration=True`), and all edge or hyperedge charges.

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

By taking products of cyclic subgroups until closure, `find_all_subgroups` collects every subgroup $H \subseteq G$ of a `SymmetryGroup`, cycle list, or `Quiver` inside a `SubgroupList`.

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

From `generators` given as disjoint-cycle lists or vertex bijections, `generate_subgroup` forms the subgroup $\langle g_1, \dots, g_k \rangle$ closed under composition.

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

With `plot_quiver`, we draw a quiver (passed as a `Quiver`, quiver string, or dictionary) in Matplotlib, where gauge vertices appear as circles and flavor vertices as squares. Here, `node_color` accepts LaTeX color mixes or RGB values. Depending on `layout` and `label`, nodes sit on linear or spring coordinates and display their defining dimension $N_v$ or Cartan rank $r_v$, or else their Lie algebra and excess $e_v$. Whenever multilinear couplings are present, a central dot connects to each incident vertex by solid lines for full hypermultiplets and dashed lines for half-hypermultiplets. Multiplicities above one sit beside that dot. Along non-simply-laced edges, double and triple arrows appear as parallel lines oriented from the long root to the short root. By contrast, two-node edges with custom abelian charges display $(q_u, q_v)$ for $u < v$.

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

Given a sequence of quivers or a `{title: quiver}` mapping, `plot_quivers` draws a multi-panel Matplotlib figure with shared or per-panel vertex labels and `node_color` settings, adding a legend whenever multiple Lie algebras appear.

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

`to_tikz` exports a `Quiver`, quiver string, or Hasse diagram to a LaTeX TikZ environment under Hanany--Witten or colored styling, writing the output to `filename` when a path is given. Orthogonal and symplectic vertices use shaded fills by default. When custom colors are passed to `node_color` (as a single shade or node-indexed dictionary), LaTeX color mixes become node fill options while hex or RGB values add color definitions inside the scope, and `include_preamble=True` prepends the standalone LaTeX header.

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

In order to compile standalone figures from `to_tikz`, `tikz_preamble` returns the 41-line LaTeX `\usepackage{tikz,tikz-cd}` header together with the gauge and flavor node styles. Also note that every standalone document needs this preamble.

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

Here, `symbols` defines SymPy variables restricted to $t, z_i, x_i \in \mathbb{R}_{>0}$ (`positive=True`), which avoids branch-cut ambiguities when taking plethystic logarithms or substituting Weyl characters.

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

As a shorthand for [`symbols`](#mqtools.symbols), `var` creates positive SymPy variables without modifying the caller's global namespace.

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

`MqtoolsWarning` subclasses `UserWarning` to report physical consistency checks (such as $3\text{d}$ $\mathbb{Z}_2$ parity anomalies, non-Lagrangian bonds, or $\Delta = 0$ monopoles) without halting a calculation.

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

Inside a `with mq.mute_warnings():` block, `MqtoolsWarning` messages are silenced and restored upon exit, whereas `permanent=True` disables them for the rest of the Python session.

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

We enable or disable `MqtoolsWarning` output for the active Python session with `set_warnings(enabled)`.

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

## 8. `.mqdb` Archives & `QuiverDatabase` I/O

<a id="mqtools.MQDB_MAGIC"></a>

### 8.1 `MQDB_MAGIC`

```python
mqtools.MQDB_MAGIC: bytes = b"MQDB\x01\n"
```

Every `.mqdb` archive begins with the six-byte header `MQDB_MAGIC` (`b"MQDB\x01\n"`), allowing [`load`](#mqtools.load) and [`read_mqdb`](#mqtools.read_mqdb) to distinguish `.mqdb` files from plain JSON or gzip files.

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

Here, `MQDB_FORMAT_VERSION` records the format version (`"2.0"`) written into `.mqdb` archives.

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

Saved [`QuiverDatabase`](#mqtools.QuiverDatabase) files store `MQDB_SCHEMA` (`"mqtools_database"`) in their top-level `"schema"` field to identify multi-record catalogs during loading.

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

`QuiverRecord` pairs a quiver $Q$ inside a [`QuiverDatabase`](#mqtools.QuiverDatabase) with its [`SeriesResult`](series_result.md#mqtools.SeriesResult) Hilbert series or Hasse diagram, while also recording plethystic logarithms and HWG expansions together with symmetry labels and arXiv references. One can recompute the series from the stored options with `compute_hs` (updating the entry in place if requested) or write the record to disk with `save`.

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

For magnetic-quiver scans and literature tables, `QuiverDatabase` stores an indexed catalog of [`QuiverRecord`](#mqtools.QuiverRecord) entries, where records are accessed by integer position or string ID. We also obtain sub-catalogs through standard slice notation. With `db.filter`, one selects theories by vertex algebra (matching any gauge or flavor node on the quiver) or arXiv identifier, as well as by category, truncation order, or a user-supplied filter function. Here, `db.unique` removes isomorphic duplicates from the catalog. It accounts for stored Hilbert-series options and can merge entries with matching series coefficients. Within each equivalence class, this keeps the representative of highest truncation order while recording occurrence counts and arXiv references in `metadata`. The catalog can be exported to JSON or CSV tables on disk. Preview tables are formatted in text, whereas solver timing fields are omitted upon loading unless benchmark retention is enabled.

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

`to_dataframe` converts the catalog into a Pandas `DataFrame` with one row per [`QuiverRecord`](#mqtools.QuiverRecord), preserving quiver and series objects together with record identifiers and arXiv references. If Pandas is not installed, an `ImportError` is raised.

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

`save` writes a catalog, quiver, Hilbert series, or nested Python collection to disk as a compressed `.mqdb` file (prefixed by [`MQDB_MAGIC`](#mqtools.MQDB_MAGIC)) or as a JSON, CSV, or pickle file, returning the output `Path`.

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

We read a saved catalog, quiver, or series from `path` with `load`. Detecting the format from [`MQDB_MAGIC`](#mqtools.MQDB_MAGIC), gzip bytes, or the file suffix when `format` is omitted, the loader reconstructs quivers and finite groups together with Hasse diagrams and series from their algebraic data without running code. Benchmark timing fields are kept only when `keep_benchmark_info=True`.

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

After checking the six-byte [`MQDB_MAGIC`](#mqtools.MQDB_MAGIC) prefix on `path`, `read_mqdb` decompresses the UTF-8 JSON archive to reconstruct the stored catalog, quiver, or series. Benchmark fields are kept when `keep_benchmark_info=True`.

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

`read_json` reads a JSON file (plain or compressed with gzip) from `path` and reconstructs any saved `QuiverDatabase`, `Quiver`, or Hilbert series, keeping benchmark fields only when `keep_benchmark_info=True`.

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

`read_csv` reconstructs a [`QuiverDatabase`](#mqtools.QuiverDatabase) from a CSV table written by `QuiverDatabase.to_csv` using its JSON columns (or falls back to scalar columns on external spreadsheets).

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

`read_pickle` loads a Python object from a plain or gzip-compressed pickle file at `path`.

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

For local Python caching, `to_pickle` writes `obj` to `path` (applying gzip compression whenever `compress=True` or the filename ends in `.gz`) and returns the resolved output path.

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

We convert saved catalogs between disk formats with `convert_database`. Reading `source_path` and writing `target_path` translates between `.mqdb` archives and JSON, CSV, or pickle files (preserving benchmark fields when `keep_benchmark_info=True`) before returning the destination path.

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
