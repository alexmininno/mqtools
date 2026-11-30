# 1. Quiver Construction & Manipulation

A $3\text{d}\ \mathcal{N}=4$ quiver gauge theory is specified by a finite multigraph $Q = (V_{\text{gauge}} \sqcup V_{\text{flavor}}, E, H)$ in which gauge vertices $v \in V_{\text{gauge}}$ represent vector multiplets for compact Lie groups $G_v$, flavor vertices $f \in V_{\text{flavor}}$ represent background flavor symmetries $F_f$, edges $e \in E$ encode bifundamental or rank-2 tensor hypermultiplets, and hyperedges $h \in H$ encode multi-node $\bigotimes_{a=1}^k R_a$ matter representations.

This guide covers each pathway for instantiating, mutating, visualizing, and exporting [`QuiverNode`](../reference/core.md) and [`Quiver`](../reference/quiver.md#mqtools.Quiver) objects in `mqtools`.

![Quiver Construction Benchmarks](../assets/images/quiver_construction_benchmarks.png)

---

## 1. Node Metadata (`QuiverNode`)

Individual vertices are represented by [`QuiverNode`](../reference/core.md) instances. Each node stores its canonical Lie algebra family (`algebra`), Cartan rank (`rank`, denoted $r_v$), defining representation dimension (`N`, denoted $N_v$), flavor framing flag (`is_flavor`), global group form (`global_form`), and defining zero-weight count (`epsilon`, denoted $\epsilon_v \in \{0, 1\}$ on orthogonal $\mathfrak{so}(N_v)$ nodes and $\epsilon_v \in \{1, 2, 0, 0, 8\}$ on $\mathfrak{g}_2, \mathfrak{f}_4, \mathfrak{e}_6, \mathfrak{e}_7, \mathfrak{e}_8$), where $N_v$ is related to $r_v$ by

$$
N_v = \begin{cases}
r_v & \text{if } \mathfrak{g}_v = \mathfrak{u}(N_v), \\
r_v + 1 & \text{if } \mathfrak{g}_v = \mathfrak{su}(N_v) \quad (r_v \ge 1), \\
2r_v + \epsilon_v & \text{if } \mathfrak{g}_v = \mathfrak{so}(N_v), \\
2r_v & \text{if } \mathfrak{g}_v = \mathfrak{usp}(2r_v), \\
7, 26, 27, 56, 248 & \text{for } \mathfrak{g}_2, \mathfrak{f}_4, \mathfrak{e}_6, \mathfrak{e}_7, \mathfrak{e}_8 \, .
\end{cases} \tag{1}
$$

(with $N_v = 0$ when $r_v = 0$ on depleted $\mathfrak{su}$ vertices).

### 1.1 Gauge and Flavor Nodes from String Tokens

`QuiverNode.from_str` parses compact string tokens into typed node metadata: unbracketed tokens (`"3"`, `"U(3)"`, `"SU(3)"`, `"SO(8)"`, `"USp(4)"`, `"G2"`) create dynamical gauge nodes (`is_flavor=False`), whereas square-bracketed tokens (`"[4]"`, `"[SU(3)]"`, `"[SO(6)]"`, `"[USp(4)]"`) create background flavor nodes (`is_flavor=True`).

```python
import mqtools as mq

for spec in ["3", "[4]", "SU(3)", "SO(8)", "USp(4)", "[SO(6)]", "G2"]:
    nd = mq.QuiverNode.from_str(spec)
    print(
        f"{spec:<8} -> label={nd.label:<8} algebra={nd.algebra:<4} "
        f"rank={nd.rank:<2} N={nd.N:<2} is_flavor={nd.is_flavor}"
    )
```

```text
3        -> label=U(3)     algebra=U    rank=3  N=3  is_flavor=False
[4]      -> label=[U(4)]   algebra=U    rank=4  N=4  is_flavor=True
SU(3)    -> label=SU(3)    algebra=SU   rank=2  N=3  is_flavor=False
SO(8)    -> label=SO(8)    algebra=SO   rank=4  N=8  is_flavor=False
USp(4)   -> label=USp(4)   algebra=USp  rank=2  N=4  is_flavor=False
[SO(6)]  -> label=[SO(6)]  algebra=SO   rank=3  N=6  is_flavor=True
G2       -> label=G2       algebra=G2   rank=2  N=7  is_flavor=False
```

### 1.2 Global Group Forms and Keyword Construction

Orthogonal and spinor global forms (`"O(4)"`, `"O+(4)"`, `"O-(4)"`, `"Spin(7)"`, `"Pin+(4)"`, `"Pin-(4)"`) retain their global group label in `node.global_form` and discrete theta sign in `node.discrete_theta` while setting `node.algebra = "SO"`. Nodes can also be instantiated from keyword arguments (`rank`, `algebra`, `is_flavor`, `N`, `global_form`).

```python
import mqtools as mq

nd_pin = mq.QuiverNode.from_str("O-(4)")
nd_spin = mq.QuiverNode.from_str("Spin(7)")
nd_kw = mq.QuiverNode(rank=2, algebra="USp", is_flavor=True)
print("O-(4)   :", (nd_pin.algebra, nd_pin.global_form, nd_pin.discrete_theta))
print(
    "Spin(7) :",
    (nd_spin.algebra, nd_spin.global_form, nd_spin.epsilon, nd_spin.N),
)
print("Keyword :", nd_kw.label, "| latex =", nd_kw.latex)
```

```text
O-(4)   : ('SO', 'O-', '-')
Spin(7) : ('SO', 'Spin', 1, 7)
Keyword : [USp(4)] | latex = [\mathrm{USp}(4)]
```

---

## 2. Linear Quiver String DSL

For chain topologies (including inline flavor framing, non-simply-laced bonds, and rank-2 self-loops), [`Quiver`](../reference/quiver.md#mqtools.Quiver) accepts a single string specification:

| Syntax Element | Examples | Physical Meaning |
| :--- | :--- | :--- |
| Gauge node | `(2)`, `(U(2))`, `(SU(3))`, `(SO(8))`, `(USp(4))` | Gauge group factor $G_v$ |
| Flavor node | `[4]`, `[SU(3)]`, `[SO(8)]`, `[USp(2)]` | Background flavor node $F_f$ |
| Inline flavor | `(2)([3])` | Gauge node $\mathfrak{u}(2)$ attached to an inline flavor node $[\mathfrak{u}(3)]$ |
| Single / multi-edge | `-`, `=`, `===`, `=4=` | $1, 2, 3,$ or $4$ bifundamental hypermultiplets (half-hypers on $\mathfrak{so}$--$\mathfrak{usp}$) |
| Non-simply-laced bond | `~2~`, `~3~` | Directed charge tuple $(2, 1)$ or $(3, 1)$ from long root to short root |
| Self-loop `@` | `(2)@`, `(2)@2`, `(2)@asym`, `(2)@sym`, `(2)@det` | Adjoint, rank-2 antisymmetric $\Lambda^2$, symmetric $\mathrm{Sym}^2$, or $\det$ matter on node $v$ |

![String DSL Gallery](../assets/images/string_dsl_gallery.png)

### 2.1 Framed Linear Chains and Adjacency Matrices

Passing `"(1)-(2)-(3)-[4]"` constructs the self-mirror $T[\mathrm{SU}(4)]$ chain, populates `edges` with `(u, v, weight)` triples, and exposes the $n \times n$ NumPy adjacency matrix via `q.adjacency_matrix()` (symmetric on simply-laced quivers and charge-directed with `A[u, v] = m * |q_u|` on non-simply-laced bonds).

```python
import mqtools as mq

q_tsu4 = mq.Quiver("(1)-(2)-(3)-[4]")
print(q_tsu4)
print("Edges:", repr(q_tsu4.edges))
print("Adjacency matrix:\n", q_tsu4.adjacency_matrix().astype(int))
```

```text
(1) - (2) - (3) - [U(4)]
dim_CB = 6 | dim_HB = 6 | balance = Good (excess: {0:0, 1:0, 2:0})
Edges: [(0, 1, 1), (1, 2, 1), (2, 3, 1)]
Adjacency matrix:
 [[0 1 0 0]
 [1 0 1 0]
 [0 1 0 1]
 [0 0 1 0]]
```

### 2.2 Non-Simply-Laced Bonds, Inline Flavors, and Self-Loops

Non-simply-laced bonds `~2~` and `~3~` record directed charge tuples `(q_u, q_v)` on `q.edges`, whereas inline flavors `([M])` and `@` modifiers attach framing and rank-2 tensor hypermultiplets to individual chain nodes.

```python
import mqtools as mq

q_nsl = mq.Quiver("(1)~2~(2)-[3]")
q_loop = mq.Quiver("(2)([3])@asym-(1)")
print("Non-simply-laced edges:", repr(q_nsl.edges))
print("Inline + @asym edges  :", repr(q_loop.edges), "| excess:", q_loop.excess)
```

```text
Non-simply-laced edges: [(0, 1, (2, 1)), (1, 2, 1)]
Inline + @asym edges  : [(0, 0, (1, 1, 'antisymmetric')), (0, 1, 1), (0, 2, 1)] | excess: {0: 1, 1: 0}
```

---

## 3. Explicit Node/Edge Lists & Adjacency Matrices

Non-linear topologies (stars, cycles, and multi-loop graphs) are constructed either from `nodes` and `edges` collections via `Quiver(nodes, edges)` or from a 2D adjacency matrix via `Quiver.from_adjacency(adj_matrix, nodes)`.

### 3.1 Non-Linear Graphs from Node and Edge Lists

Each entry in `nodes` may be a `QuiverNode`, an integer rank $N$ (interpreted as a gauge $\mathfrak{u}(N)$ node), or a string token (`"SO(4)"`, `"[3]"`). Each tuple in `edges` has the form `(u, v)` (unit weight) or `(u, v, weight)`, where `weight` is an integer multiplicity $w \ge 1$ or a directed charge tuple `(mult, q_u, q_v)`.

```python
import mqtools as mq

nodes = [1, 1, 2, 1, 1]
edges = [(0, 2, 1), (1, 2, 1), (2, 3, 1), (2, 4, 1)]
q_d4_aff = mq.Quiver(nodes, edges)
print(repr(q_d4_aff))
```

```text
Quiver(nodes=[0:U(1), 1:U(1), 2:U(2), 3:U(1), 4:U(1)], edges=[0-2, 1-2, 2-3, 2-4], dim_cb=5, dim_hb=1, balance='Good')
```

### 3.2 Reconstructing Quivers from Adjacency Matrices

`Quiver.from_adjacency(adj_matrix, nodes)` builds the same multigraph from a symmetric edge-multiplicity array and preserves graph isomorphism with the list-based constructor.

```python
import mqtools as mq

nodes = [1, 1, 2, 1, 1]
q_d4 = mq.Quiver(nodes, [(0, 2, 1), (1, 2, 1), (2, 3, 1), (2, 4, 1)])
adj = q_d4.adjacency_matrix()
q_from_adj = mq.Quiver.from_adjacency(adj, nodes)
print(
    "Matrix shape:", adj.shape, "| Isomorphic:", q_d4.is_isomorphic(q_from_adj)
)
```

```text
Matrix shape: (5, 5) | Isomorphic: True
```

---

## 4. Parametric Quiver Factories ($T_\rho^\sigma[G]$, Dynkin & Star Mergers)

Standard families of $3\text{d}\ \mathcal{N}=4$ theories are instantiated through top-level factory functions (also exposed as classmethods on [`Quiver`](../reference/quiver.md#mqtools.Quiver)):

1. **Gaiotto--Witten $T_\rho^\sigma[G]$ Theories**: `t_rho_sigma(rho, sigma, algebra="SU", framed=True)`, together with `t_su`, `t_so_even`, `t_usp`, `t_so_odd`, and `t_usp_prime` (see [Guide 11](11_nilpotent_orbits.md)).
2. **Finite & Affine Dynkin Quivers**: `dynkin_quiver(algebra, n=None, *, affine=False, k=1)` and `affine_dynkin_quiver(algebra, n=None, *, k=1)`.
3. **Star-Shaped Mergers**: `star_quiver(partitions, central_node_type="U")` gauges the common flavor node across a collection of $T_\rho[G]$ tails.

![Parametric Factories Gallery](../assets/images/parametric_factories_gallery.png)

### 4.1 Gaiotto--Witten $T_\rho^\sigma[G]$ Theories

Passing partitions $(\rho, \sigma)$ to `t_su` (or `t_rho_sigma`) constructs the magnetic quiver whose Coulomb and Higgs branches realize Slodowy slices inside nilpotent orbit closures of $G$ and its Langlands dual $G^\vee$.

```python
import mqtools as mq

q_tsu4 = mq.t_su(4)
q_subreg = mq.t_su([2, 1, 1], [1, 1, 1, 1])
print("T[SU(4)]          :", repr(q_tsu4))
print("T_{[2,1^2]}[SU(4)]:", repr(q_subreg))
```

```text
T[SU(4)]          : Quiver(nodes=[0:U(1), 1:U(2), 2:U(3), 3:[U(4)]], edges=[0-1, 1-2, 2-3], dim_cb=6, dim_hb=6, balance='Good')
T_{[2,1^2]}[SU(4)]: Quiver(nodes=[0:U(1), 1:U(2), 2:[U(4)]], edges=[0-1, 1-2], dim_cb=3, dim_hb=5, balance='Good')
```

### 4.2 Finite and Affine Dynkin Quivers

`dynkin_quiver` and `affine_dynkin_quiver` build unframed Dynkin quivers with node ranks equal to the dual Kac comarks $k \cdot a_i^\vee$ (or unit ranks when `unit_ranks=True` on finite diagrams).

```python
import mqtools as mq

q_e6_fin = mq.dynkin_quiver("E6")
q_e7_aff = mq.affine_dynkin_quiver("E7")
print("Finite E_6    :", repr(q_e6_fin))
print("Affine E_7^(1):", repr(q_e7_aff))
```

```text
Finite E_6    : Quiver(nodes=[0:U(2), 1:U(3), 2:U(2), 3:U(1), 4:U(2), 5:U(1)], edges=[0-1, 1-2, 1-4, 2-3, 4-5], dim_cb=10, dim_hb=0, balance='Ugly')
Affine E_7^(1): Quiver(nodes=[0:U(1), 1:U(2), 2:U(3), 3:U(4), 4:U(3), 5:U(2), 6:U(1), 7:U(2)], edges=[0-1, 1-2, 2-3, 3-4, 3-7, 4-5, 5-6], dim_cb=17, dim_hb=1, balance='Good')
```

### 4.3 Star-Shaped Quiver Mergers

`star_quiver` constructs $T_{\rho_1}[G], \dots, T_{\rho_m}[G]$ legs and gauges their shared $[\mathrm{U}(N)]$ (or orthosymplectic) flavor symmetry at vertex `0`.

```python
import mqtools as mq

q_star = mq.star_quiver(
    [[2, 1, 1], [2, 1, 1], [1, 1, 1, 1]], central_node_type="U"
)
print("Star U(4) merger:", repr(q_star))
```

```text
Star U(4) merger: Quiver(nodes=[0:U(4), 1:U(1), 2:U(2), 3:U(1), 4:U(2), 5:U(1), 6:U(2), 7:U(3)], edges=[0-2, 0-4, 0-7, 1-2, 3-4, 5-6, 6-7], dim_cb=15, dim_hb=1, balance='Ugly')
```

---

## 5. Attaching Tensor Matter & Multi-Node Hyperedges

### 5.1 Rank-2 Tensor and Fundamental Matter (`add_matter`)

Beyond bifundamental edges, `Quiver.add_matter` (and `mq.add_matter`) attaches hypermultiplets in higher representations (`"adjoint"`, `"antisymmetric"`, `"symmetric"`, `"determinant"`, `"fundamental"`, or `"antifundamental"`) to any gauge node, updating node excess numbers in place.

```python
import mqtools as mq

q_mat = mq.Quiver("(2)")
q_mat.add_matter(0, rep="adjoint", count=1)
q_mat.add_matter(0, rep="fundamental", count=2)
print(q_mat)
```

```text
(2)@adj - [U(2)]
dim_CB = 2 | dim_HB = 4 | balance = Good (excess: {0:2})
```

### 5.2 Multi-Node Trifundamental Hyperedges (`add_hyperedge`)

For matter transforming in a tensor product $\bigotimes_{a=1}^k R_a(G_{v_a})$ over three or more nodes (such as trifundamental half-hypermultiplets in $4\text{d}\ \mathcal{N}=2$ Class $\mathcal{S}$ Sicilian fixtures), `Quiver.add_hyperedge` registers the multi-node representation on `q.hyperedges`.

```python
import mqtools as mq

q_tri = mq.Quiver(["SU(2)", "SU(2)", "SU(2)"], [])
q_tri.add_hyperedge((0, 1, 2), matter="half")
print("Trifundamental hyperedges:", q_tri.hyperedges)
```

```text
Trifundamental hyperedges: [{'nodes': (0, 1, 2), 'multiplicity': 1, 'charges': (1, 1, 1), 'matter': 'half', 'reps': ('fundamental', 'fundamental', 'fundamental')}]
```

---

## 6. Framing, Unframing & Zero-Rank Pruning

By Crawley--Boevey's theorem (*Compositio Math.* **126**, 2001), the hyperkähler quotient of a framed unitary quiver $Q$ with gauge group $\prod_i \mathrm{U}(k_i)$ and flavor framing $\prod_i \mathrm{U}(f_i)$ is isomorphic to that of an unframed unitary quiver $Q_{\text{unframed}}$ in which all flavor nodes are replaced by a single gauge node $\mathrm{U}(1)_{\text{CB}}$ connected to each gauge node $\mathrm{U}(k_i)$ by $w_i f_i$ edges, since the overall diagonal subgroup $\mathrm{U}(1)_{\text{diag}} \subset \mathrm{U}(1)_{\text{CB}} \times \prod_i \mathrm{U}(k_i)$ acts with zero charge on all bifundamental hypermultiplets. In $3\text{d}\ \mathcal{N}=4$ SCFTs, this equivalence holds on the Higgs branch $\mathcal{M}_H(Q) = \mathcal{M}_H(Q_{\text{unframed}})$ and—once the decoupled $\mathrm{U}(1)_{\text{diag}}$ vector multiplet is ungauged at $\mathrm{U}(1)_{\text{CB}}$—extends to the Coulomb branch $\mathcal{M}_C(Q) = \mathcal{M}_C(Q_{\text{unframed}} / \mathrm{U}(1)_{\text{diag}})$, placing framed and unframed unitary quivers on equal footing for both the monopole formula and Kraft--Procesi quiver subtraction.

![Framing, Unframing, and Pruning](../assets/images/framing_unframing_pruning.png)

### 6.1 Unframing and Reframing Unitary Quivers

`q.unframe(decouple_node=None)` replaces all unitary flavor nodes with a single gauge $\mathfrak{u}(1)$ node carrying rescaled edge multiplicities $w_i f_i$, whereas `q.frame(node_ids, inplace=False)` converts specified gauge vertices into flavor nodes (`is_flavor=True`).

```python
import mqtools as mq

q_framed = mq.Quiver("(1)-(2)-[3]")
q_unframed = q_framed.unframe()
q_reframed = q_unframed.frame(2)
print("Framed  :", repr(q_framed))
print("Unframed:", repr(q_unframed))
print("Reframed:", repr(q_reframed))
```

```text
Framed  : Quiver(nodes=[0:U(1), 1:U(2), 2:[U(3)]], edges=[0-1, 1-2], dim_cb=3, dim_hb=3, balance='Good')
Unframed: Quiver(nodes=[0:U(1), 1:U(2), 2:U(1)], edges=[0-1, 1-2(3)], dim_cb=3, dim_hb=3, balance='Good')
Reframed: Quiver(nodes=[0:U(1), 1:U(2), 2:[U(1)]], edges=[0-1, 1-2(3)], dim_cb=3, dim_hb=3, balance='Good')
```

### 6.2 Pruning Zero-Rank Nodes (`drop_zeros`)

When rank subtractions or template reductions leave nodes with $N_v = 0$, `q.drop_zeros(inplace=True)` removes all zero-rank vertices and re-indexes the surviving graph from `0` to `n - 1`.

```python
import mqtools as mq

q_zeros = mq.Quiver([0, 1, 0, 2, "[3]"], [(1, 3, 1), (3, 4, 1)])
q_pruned = q_zeros.copy().drop_zeros(inplace=True)
print("Before pruning:", q_zeros.n, "nodes | After drop_zeros:", repr(q_pruned))
```

```text
Before pruning: 5 nodes | After drop_zeros: Quiver(nodes=[0:U(1), 1:U(2), 2:[U(3)]], edges=[0-1, 1-2], dim_cb=3, dim_hb=3, balance='Good')
```

---

## 7. Visualization & LaTeX TikZ / Mathematica Export

### 7.1 Matplotlib Rendering (`plot_quiver` and `plot_quivers`)

`mq.plot_quiver` draws a single quiver and `mq.plot_quivers` arranges a multi-panel grid. Key visual controls include:

- **`label`**: `"N"` (defining dimension, default), `"rank"` (Cartan rank), `"algebra"` (full label such as `U(2)` or `SO(8)`), `"index"` (`#0: U(2)`), `"excess"` (two-line label with $e_i$), `"excess_number"`, `"cluster"`, or `"count"`.
- **`layout`**: `"auto"` (linear horizontal backbone for chains, radial star layout for single-hub stars, and Kamada--Kawai for general graphs), `"linear"`, `"kamada_kawai"`, `"spring"`, `"spectral"`, `"circular"`, or a `{node_id: (x, y)}` coordinate dictionary.
- **`node_color` and `node_alpha`**: Custom fills using LaTeX `xcolor` mixes (`"red!65"`, `"orange!65"`, `"teal!35"`), `dvipsnames` (`"RoyalBlue"`, `"Goldenrod"`), HTML hex codes (`"#a5dff3"`), 8-bit integer RGB triples `(R, G, B)`, or normalized float RGB triples `(r, g, b)`, keyed by scalar node ID `0`, non-empty tuple or `frozenset` index groups `(0, 2)`, `"rebalancing"` (for `is_rebalancing=True` vertices), algebra or global form (`"U"`, `"SU"`, `"U/SU"`, `"SO"`, `"O"`, `"Spin"`, `"Pin"`, `"USp"`, `"G2"`..`"E8"`), or role (`"gauge"`, `"flavor"`, `"default"` / `"all"`). In `plot_quivers`, `node_color` also accepts a per-panel sequence `[c_0, c_1, ...]` aligned with `quivers`.

```python
import matplotlib.pyplot as plt
import mqtools as mq

q_os = mq.Quiver("SO(8) - USp(6) - [SO(6)]")
q_reb = mq.Quiver(
    [mq.QuiverNode("U(1)", is_rebalancing=True), "U(2)", "[U(3)]"],
    [(0, 1), (1, 2)],
)
fig = mq.plot_quiver(
    q_os,
    label="rank",
    node_color={(0, 2): "red!65", "USp": "RoyalBlue"},
    show=False,
    return_fig=True,
)
fig_grid = mq.plot_quivers(
    [q_os, q_reb],
    titles=["OS Ranks", "Rebalancing"],
    label=["rank", "algebra"],
    node_color=[{(0, 2): "Goldenrod"}, {"rebalancing": "orange!65"}],
    show=False,
    return_fig=True,
)
print(
    "Single plot axes:",
    len(fig.axes),
    "| Grid subplot axes:",
    len(fig_grid.axes),
)
plt.close("all")
```

```text
Single plot axes: 1 | Grid subplot axes: 2
```

### 7.2 Standalone LaTeX TikZ Diagrams (`to_tikz` and `tikz_preamble`)

`q.to_tikz` (or `mq.to_tikz(q)`) generates a standalone `\begin{tikzpicture}...\end{tikzpicture}` block for LaTeX manuscripts, and `mq.tikz_preamble()` returns the companion `\usepackage` and `\tikzset` definitions (`node`, `sqnode`, `sonode`, `spnode`, `snake it`). Passing `node_color` accepts the same scalar, tuple `(0, 2)`, `"rebalancing"`, algebra, and role dictionary keys as `plot_quiver`, emitting direct `fill=<name>` attributes for base `xcolor` names/mixes and scoped `\definecolor` lines inside the `tikzpicture` environment for `dvipsnames`, HTML hex, and RGB tuples.

```python
import mqtools as mq

q_reb = mq.Quiver(
    [mq.QuiverNode("U(1)", is_rebalancing=True), "[U(2)]"], [(0, 1)]
)
print(
    q_reb.to_tikz(
        show_excess=True,
        node_color={"rebalancing": "orange!65", 1: "RoyalBlue"},
    )
)
```

```text
\begin{tikzpicture}[baseline=0,font=\footnotesize]
    \definecolor{mqcol1}{HTML}{0080FF}
    \node[node, label=below:{$1\,(e=0)$},fill=orange!65] (n0) at (0.0, 0.0) {};
    \node[sqnode, label=right:{$2$},fill=mqcol1] (n1) at (0.0, 1.5) {};
    \draw (n0) -- (n1);
\end{tikzpicture}
```

### 7.3 Wolfram Mathematica Export (`to_mathematica`)

For symbolic interoperability with Wolfram Mathematica, `q.to_mathematica()` exports the node labels, adjacency matrix (symmetric on simply-laced quivers and charge-directed with `A[u, v] = m * |q_u|` on non-simply-laced quivers), unpacked edge channels, multi-node hyperedges, and `free_hypers` count as an `Association` expression:

```python
import mqtools as mq

q_small = mq.Quiver("(1)-[2]")
print("Mathematica:", q_small.to_mathematica())
```

```text
Mathematica: <|"Nodes" -> {"U(1)", "[U(2)]"}, "Adjacency" -> {{0, 1}, {1, 0}}, "Edges" -> {{0, 1, 1}}, "Hyperedges" -> {}, "FreeHypers" -> 0|>
```
