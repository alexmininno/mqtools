# 1. Quiver Construction & Manipulation

In $3\text{d}\ \mathcal{N}=4$ gauge theories, the matter spectrum and gauge couplings are specified by a finite quiver graph $Q = (V_{\text{gauge}} \sqcup V_{\text{flavor}}, E, H)$, whose combinatorics determine the geometry of both branches of the vacuum moduli space. Dynamical vertices $v \in V_{\text{gauge}}$ carry vector multiplets for compact Lie groups $G_v$, whereas background vertices $f \in V_{\text{flavor}}$ keep track of ungauged flavor groups $F_f$ acting on the hypermultiplets. Here, each edge $e \in E$ is a bifundamental hypermultiplet. Self-loops on a single vertex, by contrast, describe rank-2 tensor representations (such as adjoint or antisymmetric matter), while multi-node hyperedges $h \in H$ couple three or more groups in a tensor product $\bigotimes_{a=1}^k R_a(G_{v_a})$ as in $4\text{d}\ \mathcal{N}=2$ Class $\mathcal{S}$ fixtures. Because adding framing or subtracting subquivers shifts both local balance numbers and overall $\mathrm{U}(1)$ decoupling counts, our data structures keep the Lie algebra and global group topology attached to every vertex together with directed edge charges and multi-node representation labels. We can build these quivers from compact string chains. Alternatively, for branched or cyclic topologies, we pass explicit vertex and bond lists to the constructor. Let us inspect each representation in detail.

In this guide, we use [`QuiverNode`](../reference/core.md) and [`Quiver`](../reference/quiver.md#mqtools.Quiver) in `mqtools`. Both classes support plotting and export.

![Quiver Construction Benchmarks](../assets/images/quiver_construction_benchmarks.png)

---

## 1. Node Metadata (`QuiverNode`)

Let us start with [`QuiverNode`](../reference/core.md), which describes a single vertex $v$ of the quiver. Each node records its Lie algebra family (`algebra`) and Cartan rank $r_v$ (`rank`), together with its flavor flag and global group topology. It also stores the count $\epsilon_v$ of zero weights in the defining representation, where $\epsilon_v \in \{0, 1\}$ for $\mathfrak{so}(N_v)$ and $\epsilon_v \in \{1, 2, 0, 0, 8\}$ for the five exceptional Lie algebras, so that the defining dimension $N_v$ (`N`) is given by

$$
N_v = \begin{cases}
r_v & \text{if } \mathfrak{g}_v = \mathfrak{u}(N_v), \\
r_v + 1 & \text{if } \mathfrak{g}_v = \mathfrak{su}(N_v) \quad (r_v \ge 1), \\
2r_v + \epsilon_v & \text{if } \mathfrak{g}_v = \mathfrak{so}(N_v), \\
2r_v & \text{if } \mathfrak{g}_v = \mathfrak{usp}(2r_v), \\
7, 26, 27, 56, 248 & \text{for } \mathfrak{g}_2, \mathfrak{f}_4, \mathfrak{e}_6, \mathfrak{e}_7, \mathfrak{e}_8 \, .
\end{cases} \tag{1}
$$

Note that $N_v$ vanishes whenever the Cartan rank satisfies $r_v = 0$ on a depleted $\mathfrak{su}$ vertex produced during quiver subtraction.

### 1.1 Gauge and Flavor Nodes from String Tokens

We parse string tokens into typed node instances with `QuiverNode.from_str`. Bare integers denote unitary algebras $\mathfrak{u}(N)$. Unbracketed names such as `"U(3)"` define dynamical gauge vertices where `is_flavor` is false, whereas square-bracketed tokens such as `"[SO(6)]"` denote background flavor vertices whose symmetry remains ungauged on both branches. Let us print the parsed attributes below.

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

Orthogonal and spinor tokens such as `"O-(4)"` or `"Spin(7)"` share the Lie algebra $\mathfrak{so}(N_v)$, yet they differ in their global group topology and discrete theta angle. `QuiverNode` keeps those discrete labels in `global_form` and `discrete_theta` so that downstream monopole sums pick the right Weyl chamber and magnetic weight coset. One can also instantiate a node from keyword arguments by passing its rank and algebra name.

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

When a quiver forms a single linear chain with optional framing or self-loops, [`Quiver`](../reference/quiver.md#mqtools.Quiver) parses the entire diagram from one compact string as summarized below.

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

Let us consider the self-mirror $T[\mathrm{SU}(4)]$ chain specified by `"(1)-(2)-(3)-[4]"`. Every gauge vertex along this tail has zero excess. In the resulting object, `q.edges` stores `(u, v, weight)` tuples, whereas `q.adjacency_matrix()` returns the $n \times n$ NumPy matrix whose off-diagonal entries are symmetric on simply-laced bonds and equal $m\,\lvert q_u\rvert$ whenever a directed non-simply-laced charge is present. We print both representations below.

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

Directed bonds and rank-2 matter loops can appear along the same linear string specification without switching to explicit edge tuples.

In particular, non-simply-laced tokens such as `~2~` store directed charge pairs `(q_u, q_v)` pointing from the long root toward the short root in `q.edges`, while parenthesized flavor suffixes attach framing to an interior gauge vertex without interrupting the main chain. Appending `@asym` to that vertex adds a rank-2 antisymmetric hypermultiplet and shifts its local balance excess.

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

We now turn to non-linear graphs (such as star-shaped or cyclic diagrams) that branch beyond a single chain and therefore require explicit vertex and bond lists.

### 3.1 Non-Linear Graphs from Node and Edge Lists

To construct an arbitrary graph, we pass a vertex list and a bond list to `Quiver(nodes, edges)`. Integer entries $N$ in the vertex list become $\mathfrak{u}(N)$ gauge nodes, whereas bracketed strings such as `"[3]"` define background flavor nodes and existing `QuiverNode` objects are kept as given. Each bond is written either as a pair `(u, v)` of unit multiplicity or as a triple of indices and weight $w \ge 1$. When an edge links roots of unequal length, the weight entry instead carries a three-component charge tuple specifying the multiplicity together with both directed charges. Let us build the flavorless affine $D_4^{(1)}$ star quiver in this way. Here, four unit-rank legs meet at a central $\mathfrak{u}(2)$ node. Every vertex is balanced, and decoupling the overall $\mathrm{U}(1)$ leaves a five-dimensional Coulomb branch. We inspect the resulting object below.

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

When the bond multiplicities sit in a matrix, `Quiver.from_adjacency` rebuilds the graph. We confirm graph equivalence (up to vertex relabeling) with `is_isomorphic`.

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

Recurring families of $3\text{d}\ \mathcal{N}=4$ magnetic quivers do not need to be wired node by node. Instead, this package provides parametric constructors at the top level and as classmethods on [`Quiver`](../reference/quiver.md#mqtools.Quiver). For linear duality walls, `t_rho_sigma` (along with classical-algebra wrappers such as `t_su`, see [Guide 11](11_nilpotent_orbits.md)) constructs Gaiotto--Witten $T_\rho^\sigma[G]$ quivers from partition pairs $(\rho, \sigma)$ that label nilpotent boundary conditions on half-BPS interfaces. A second family, namely Cartan diagrams, covers both finite and extended root systems. Both `dynkin_quiver` and its affine counterpart build diagrams without flavor nodes for any classical or exceptional Lie algebra $\mathfrak{g}$, setting each gauge rank equal to the dual Kac comark $k\, a_i^\vee$ at integer scale $k \ge 1$. We can also glue several linear tails onto a common hub. Using `star_quiver`, one forms all partition legs $T_{\rho_a}[G]$ and gauges their shared central flavor symmetry to obtain $3\text{d}$ mirrors of punctured Class $\mathcal{S}$ spheres. Let us compare these three families on concrete examples.

![Parametric Factories Gallery](../assets/images/parametric_factories_gallery.png)

### 4.1 Gaiotto--Witten $T_\rho^\sigma[G]$ Theories

For partitions $(\rho, \sigma)$, `t_su` builds the magnetic quiver of $T_\rho^\sigma[\mathrm{SU}(N)]$. Passing a single integer $N$, i.e., $[1^N]$, selects $T[\mathrm{SU}(N)]$.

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

For any Lie algebra label, `dynkin_quiver` and `affine_dynkin_quiver` weight each unframed vertex by its dual Kac comark $k\, a_i^\vee$ (unless `unit_ranks=True` is requested on a finite diagram).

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

On a tuple of partitions, `star_quiver` builds the corresponding $T_{\rho_a}[G]$ legs and gauges their shared unitary or orthosymplectic flavor group at vertex `0`.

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

Beyond bifundamental edges, `Quiver.add_matter` attaches hypermultiplets in rank-2 tensor, determinant, or fundamental representations to an existing gauge vertex. It modifies the quiver in place. At the same time, it updates the effective flavor count and local balance excess of that vertex, as shown below for $\mathrm{U}(2)$ coupled to one adjoint and two fundamental hypermultiplets.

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

In $4\text{d}\ \mathcal{N}=2$ Class $\mathcal{S}$ fixtures, matter fields can transform jointly in $\bigotimes_{a=1}^k R_a(G_{v_a})$ over three or more gauge groups, such as a trifundamental half-hypermultiplet of $\mathrm{SU}(2)^3$. We record such multi-node couplings with `Quiver.add_hyperedge`, which appends the representation dictionary to `q.hyperedges`.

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

By the Crawley--Boevey construction (*Compositio Math.* **126**, 2001), the hyperkähler quotient of a framed unitary quiver $Q$ with gauge group $\prod_i \mathrm{U}(k_i)$ and flavor group $\prod_i \mathrm{U}(f_i)$ coincides with that of a quiver $Q_{\text{unframed}}$ without flavor nodes. To form $Q_{\text{unframed}}$, one replaces all unitary flavor boxes by a single gauge vertex $\mathrm{U}(1)_{\text{CB}}$ linked to each $\mathrm{U}(k_i)$ through $w_i f_i$ bifundamental edges. Both quivers share the same matter invariants. Indeed, the diagonal subgroup $\mathrm{U}(1)_{\text{diag}} \subset \mathrm{U}(1)_{\text{CB}} \times \prod_i \mathrm{U}(k_i)$ acts trivially on every bifundamental hypermultiplet, so $\mathcal{M}_H(Q) = \mathcal{M}_H(Q_{\text{unframed}})$ holds without extra constraints. On the Coulomb branch, however, ungauging $\mathrm{U}(1)_{\text{diag}}$ at the auxiliary $\mathrm{U}(1)_{\text{CB}}$ node gives $\mathcal{M}_C(Q) = \mathcal{M}_C(Q_{\text{unframed}} / \mathrm{U}(1)_{\text{diag}})$, which allows us to treat framed and unframed unitary quivers on equal footing in both monopole sums and Kraft--Procesi quiver subtraction. Let us check this map in code.

![Framing, Unframing, and Pruning](../assets/images/framing_unframing_pruning.png)

### 6.1 Unframing and Reframing Unitary Quivers

With `q.unframe()`, unitary flavor boxes collapse into one $\mathfrak{u}(1)$ gauge node. Conversely, `q.frame` turns chosen gauge vertices back into flavor nodes.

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

After quiver subtraction reduces one or more gauge ranks to $N_v = 0$, `q.drop_zeros(inplace=True)` deletes those empty vertices and re-indexes the surviving graph from `0` to $n - 1$.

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

We draw single quiver diagrams with `mq.plot_quiver` and arrange side-by-side comparisons in a multi-panel figure with `mq.plot_quivers`.

Both plotting functions configure vertex text through the `label` argument, switching from the default defining dimension $N_v$ to Cartan ranks, Lie algebra symbols, or two-line local excess tags $e_v$. Vertex positions are governed by `layout`. By default, linear chains lie along a horizontal axis while single-hub stars spread out around the center and general graphs relax under a Kamada--Kawai layout, although custom planar coordinates can also be passed by node index. Custom fills are assigned through `node_color` from LaTeX color mixes (such as `"orange!65"`), named palette entries, or HTML hex codes. Dictionary keys can match specific vertex indices, Lie algebras, or rebalancing nodes. In multi-panel grids, passing one color dictionary per subplot styles each panel on its own. Let us test both single-panel and two-panel layouts below.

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

For figures in LaTeX manuscripts, `q.to_tikz` writes a standalone TikZ picture whose required package imports and node styles are returned by `mq.tikz_preamble()`. Its `node_color` dictionary accepts the same index, Lie algebra, and rebalancing keys used in Matplotlib plots, turning percentage color mixes into `fill=` options while generating local `\definecolor` lines for named palette colors or hex codes.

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

In order to transfer quiver graphs into Wolfram Mathematica notebooks, `q.to_mathematica()` formats the node labels, adjacency matrix, unpacked edge channels, hyperedges, and free-hypermultiplet count as one `Association` string.

```python
import mqtools as mq

q_small = mq.Quiver("(1)-[2]")
print("Mathematica:", q_small.to_mathematica())
```

```text
Mathematica: <|"Nodes" -> {"U(1)", "[U(2)]"}, "Adjacency" -> {{0, 1}, {1, 0}}, "Edges" -> {{0, 1, 1}}, "Hyperedges" -> {}, "FreeHypers" -> 0|>
```
