# 1. Quiver Construction & Manipulation

In $3\text{d}\ \mathcal{N}=4$ quiver gauge theories, a theory is specified by a finite multigraph $Q = (V_{\text{gauge}} \sqcup V_{\text{flavor}}, E, H)$. Gauge vertices $v \in V_{\text{gauge}}$ carry vector multiplets for compact Lie groups $G_v$, while flavor vertices $f \in V_{\text{flavor}}$ denote background flavor symmetries $F_f$. Edges $e \in E$ represent bifundamental or rank-2 tensor hypermultiplets, and hyperedges $h \in H$ represent multi-node matter fields in $\bigotimes_{a=1}^k R_a$.

In this guide, we show how to construct, modify, plot, and export [`QuiverNode`](../reference/core.md) and [`Quiver`](../reference/quiver.md#mqtools.Quiver) objects in `mqtools`.

![Quiver Construction Benchmarks](../assets/images/quiver_construction_benchmarks.png)

---

## 1. Node Metadata (`QuiverNode`)

Let us start with [`QuiverNode`](../reference/core.md), which represents an individual vertex $v$ of the quiver. Each instance stores the Lie algebra family (`algebra`), Cartan rank $r_v$ (`rank`), defining dimension $N_v$ (`N`), flavor flag (`is_flavor`), and global group form (`global_form`). It also records the number $\epsilon_v$ of zero weights in the defining representation, with $\epsilon_v \in \{0, 1\}$ for $\mathfrak{so}(N_v)$ and $\epsilon_v \in \{1, 2, 0, 0, 8\}$ for $\mathfrak{g}_2, \mathfrak{f}_4, \mathfrak{e}_6, \mathfrak{e}_7, \mathfrak{e}_8$, so that $N_v$ is given by

$$
N_v = \begin{cases}
r_v & \text{if } \mathfrak{g}_v = \mathfrak{u}(N_v), \\
r_v + 1 & \text{if } \mathfrak{g}_v = \mathfrak{su}(N_v) \quad (r_v \ge 1), \\
2r_v + \epsilon_v & \text{if } \mathfrak{g}_v = \mathfrak{so}(N_v), \\
2r_v & \text{if } \mathfrak{g}_v = \mathfrak{usp}(2r_v), \\
7, 26, 27, 56, 248 & \text{for } \mathfrak{g}_2, \mathfrak{f}_4, \mathfrak{e}_6, \mathfrak{e}_7, \mathfrak{e}_8 \, .
\end{cases} \tag{1}
$$

Note that $N_v = 0$ when $r_v = 0$ on depleted $\mathfrak{su}$ vertices.

### 1.1 Gauge and Flavor Nodes from String Tokens

`QuiverNode.from_str` parses compact string labels into typed node objects. Unbracketed strings such as `"U(3)"` or `"G2"` define dynamical gauge nodes with `is_flavor=False`, whereas square-bracketed strings such as `"[SO(6)]"` define background flavor nodes with `is_flavor=True`.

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

Orthogonal and spinor labels such as `"O-(4)"` and `"Spin(7)"` keep their global group form in `node.global_form` and their discrete theta sign in `node.discrete_theta`, while setting `node.algebra` to `"SO"`. Alternatively, one can construct a `QuiverNode` from keyword arguments by specifying its rank, algebra, and flavor status.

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

For linear chain quivers with attached flavor framing, non-simply-laced edges, or rank-2 self-loops, [`Quiver`](../reference/quiver.md#mqtools.Quiver) parses a single string specification summarized in the table below.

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

Let us consider the self-mirror $T[\mathrm{SU}(4)]$ chain built from `"(1)-(2)-(3)-[4]"`. Here, `q.edges` stores `(u, v, weight)` triples, while `q.adjacency_matrix()` returns the $n \times n$ NumPy adjacency matrix, which is symmetric on simply-laced quivers and has entries $m\,\lvert q_u\rvert$ on non-simply-laced edges.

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

Non-simply-laced tokens such as `~2~` and `~3~` store directed charge pairs `(q_u, q_v)` in `q.edges`. Similarly, parenthesized flavor suffixes `([M])` and `@` modifiers attach framing and rank-2 tensor hypermultiplets to individual nodes along the chain.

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

We now turn to non-linear graphs, such as star-shaped, cyclic, and multi-loop quivers. One can construct these graphs either from node and edge lists using `Quiver(nodes, edges)` or from a two-dimensional array using `Quiver.from_adjacency(adj_matrix, nodes)`.

### 3.1 Non-Linear Graphs from Node and Edge Lists

Each element of `nodes` can be a `QuiverNode`, an integer rank $N$ representing a $\mathfrak{u}(N)$ gauge node, or a string label such as `"[3]"`. Each entry of `edges` is a tuple `(u, v)` of unit multiplicity or `(u, v, weight)`, where `weight` is an integer multiplicity $w \ge 1$ or a charge tuple `(mult, q_u, q_v)`.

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

`Quiver.from_adjacency(adj_matrix, nodes)` builds the same multigraph from a symmetric array of edge multiplicities. Using `is_isomorphic`, we can check that the resulting quiver is isomorphic to the graph constructed from explicit node and edge lists.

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

Standard families of $3\text{d}\ \mathcal{N}=4$ theories can be built through top-level factory functions, which are also available as classmethods on [`Quiver`](../reference/quiver.md#mqtools.Quiver):

1. **Gaiotto--Witten $T_\rho^\sigma[G]$ Theories**: `t_rho_sigma(rho, sigma, algebra="SU", framed=True)`, together with `t_su`, `t_so_even`, `t_usp`, `t_so_odd`, and `t_usp_prime` (see [Guide 11](11_nilpotent_orbits.md)).
2. **Finite & Affine Dynkin Quivers**: `dynkin_quiver(algebra, n=None, *, affine=False, k=1)` and `affine_dynkin_quiver(algebra, n=None, *, k=1)`.
3. **Star-Shaped Mergers**: `star_quiver(partitions, central_node_type="U")` gauges the common flavor node shared by a collection of $T_\rho[G]$ legs.

![Parametric Factories Gallery](../assets/images/parametric_factories_gallery.png)

### 4.1 Gaiotto--Witten $T_\rho^\sigma[G]$ Theories

Given two partitions $(\rho, \sigma)$, `t_su` and `t_rho_sigma` construct the magnetic quiver of $T_\rho^\sigma[G]$. Its Coulomb and Higgs branches realize Slodowy slices inside nilpotent orbit closures of $G$ and its Langlands dual $G^\vee$, respectively.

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

`dynkin_quiver` and `affine_dynkin_quiver` build unframed Dynkin quivers whose gauge ranks equal the dual Kac comarks $k\, a_i^\vee$. For finite diagrams, setting `unit_ranks=True` assigns rank $1$ to every node instead.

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

`star_quiver` constructs the linear legs $T_{\rho_1}[G], \dots, T_{\rho_m}[G]$ and gauges their shared $[\mathrm{U}(N)]$ or orthosymplectic flavor symmetry at vertex `0`.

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

In addition to bifundamental edges, `Quiver.add_matter` and `mq.add_matter` attach hypermultiplets in rank-2 tensor, determinant, or fundamental representations to any gauge node. Adding matter updates the excess numbers of the quiver in place.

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

Matter fields can also transform in a tensor product $\bigotimes_{a=1}^k R_a(G_{v_a})$ over three or more gauge groups, as in trifundamental half-hypermultiplets of $4\text{d}\ \mathcal{N}=2$ Class $\mathcal{S}$ theories. In this case, `Quiver.add_hyperedge` appends the multi-node representation entry to `q.hyperedges`.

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

By the Crawley--Boevey construction (*Compositio Math.* **126**, 2001), the hyperkähler quotient of a framed unitary quiver $Q$ with gauge group $\prod_i \mathrm{U}(k_i)$ and flavor group $\prod_i \mathrm{U}(f_i)$ is isomorphic to that of a quiver $Q_{\text{unframed}}$ without flavor nodes. More precisely, $Q_{\text{unframed}}$ replaces all flavor vertices by a single gauge node $\mathrm{U}(1)_{\text{CB}}$ linked to each $\mathrm{U}(k_i)$ by $w_i f_i$ edges, since the diagonal subgroup $\mathrm{U}(1)_{\text{diag}} \subset \mathrm{U}(1)_{\text{CB}} \times \prod_i \mathrm{U}(k_i)$ acts trivially on all bifundamental hypermultiplets. In $3\text{d}\ \mathcal{N}=4$ SCFTs, this equivalence gives $\mathcal{M}_H(Q) = \mathcal{M}_H(Q_{\text{unframed}})$ and, once $\mathrm{U}(1)_{\text{diag}}$ is ungauged at $\mathrm{U}(1)_{\text{CB}}$, $\mathcal{M}_C(Q) = \mathcal{M}_C(Q_{\text{unframed}} / \mathrm{U}(1)_{\text{diag}})$, allowing us to treat framed and flavorless unitary quivers on equal footing in both the monopole formula and Kraft--Procesi quiver subtraction.

![Framing, Unframing, and Pruning](../assets/images/framing_unframing_pruning.png)

### 6.1 Unframing and Reframing Unitary Quivers

`q.unframe(decouple_node=None)` replaces all unitary flavor vertices with a single $\mathfrak{u}(1)$ gauge node carrying edge multiplicities $w_i f_i$. Conversely, `q.frame(node_ids, inplace=False)` converts the selected gauge vertices into flavor nodes (`is_flavor=True`).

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

Rank subtractions or quiver reductions can leave vertices with $N_v = 0$. In such cases, `q.drop_zeros(inplace=True)` removes all zero-rank vertices and re-indexes the remaining nodes from `0` to `n - 1`.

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

`mq.plot_quiver` draws a single quiver, while `mq.plot_quivers` arranges several quivers in a multi-panel figure. Their main plotting options are:

- **`label`**: selects node annotations such as `"N"` (defining dimension, default), `"rank"` (Cartan rank), `"algebra"`, `"index"`, or `"excess"` (two-line label showing $e_i$).
- **`layout`**: chooses the vertex placement, supporting `"auto"` (horizontal chains, radial single-hub stars, and Kamada--Kawai layouts for general graphs), `"linear"`, `"spring"`, `"circular"`, or a `{node_id: (x, y)}` dictionary.
- **`node_color` and `node_alpha`**: set custom node fills from LaTeX `xcolor` mixes (e.g., `"red!65"`), `dvipsnames` (e.g., `"RoyalBlue"`), HTML hex codes, or RGB triples. Dictionary keys can target a node index `0`, an index group `(0, 2)`, `"rebalancing"`, an algebra or global form, or a role (`"gauge"`, `"flavor"`, `"all"`), and `plot_quivers` also takes a list of color mappings aligned with the panels.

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

`q.to_tikz` (or `mq.to_tikz(q)`) generates a standalone `tikzpicture` environment for LaTeX manuscripts, while `mq.tikz_preamble()` returns the companion package imports and node styles. Its `node_color` dictionary takes the same index, `"rebalancing"`, algebra, and role keys as `plot_quiver`, writing `fill=<name>` for base `xcolor` mixes and local `\definecolor` lines for `dvipsnames`, HTML hex strings, and RGB triples.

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

In order to exchange quiver data with Wolfram Mathematica, `q.to_mathematica()` formats the quiver as an `Association` string. The exported expression records the node labels, the adjacency matrix, unpacked edge channels, multi-node hyperedges, and the count of free hypermultiplets.

```python
import mqtools as mq

q_small = mq.Quiver("(1)-[2]")
print("Mathematica:", q_small.to_mathematica())
```

```text
Mathematica: <|"Nodes" -> {"U(1)", "[U(2)]"}, "Adjacency" -> {{0, 1}, {1, 0}}, "Edges" -> {{0, 1, 1}}, "Hyperedges" -> {}, "FreeHypers" -> 0|>
```
