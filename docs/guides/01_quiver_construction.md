# 1. Quiver Construction and Manipulation

In 3d $\mathcal{N}=4$ gauge theories, the gauge group and matter content are specified by a quiver $Q = (V_{\text{gauge}} \sqcup V_{\text{flavor}}, E, H)$ represented as a [`Quiver`](../reference/quiver.md#mqtools.Quiver) graph. Dynamical vertices $v \in V_{\text{gauge}}$ carry vector multiplets for compact Lie groups $G_v$, whereas vertices $f \in V_{\text{flavor}}$ represent background flavor groups $F_f$. Each edge $e \in E$ is a bifundamental hypermultiplet. Self-loops instead attach rank-$2$ tensor or determinant matter to a single node, while multi-node hyperedges $h \in H$ couple three or more groups in $\bigotimes_{a=1}^k R_a(G_{v_a})$ as in 4d $\mathcal{N}=2$ Class $\mathcal{S}$ fixtures. We can construct [`Quiver`](../reference/quiver.md#mqtools.Quiver) and [`QuiverNode`](../reference/core.md) objects either from quiver strings or from node and edge lists (or adjacency matrices).

![Quiver Construction Benchmarks](../assets/images/quiver_construction_benchmarks.png)

---

## 1. Vertices and Lie Algebras (`QuiverNode`)

Let us start with [`QuiverNode`](../reference/core.md), which records the Lie algebra (`algebra`) and global group form of a single vertex $v$ together with whether it is a flavor node. Here, $r_v = \mathrm{rk}(\mathfrak{g}_v)$ denotes the Cartan rank (`rank`). Together with the count $\epsilon_v$ of zero weights in the defining representation, where $\epsilon_v \in \{0, 1\}$ for $\mathfrak{so}(N_v)$, $\epsilon_v \in \{1, 2, 8\}$ on $(\mathfrak{g}_2, \mathfrak{f}_4, \mathfrak{e}_8)$, and $\epsilon_v = 0$ on $(\mathfrak{e}_6, \mathfrak{e}_7)$, the defining dimension $N_v$ (`N`) is given by

$$
N_v = \begin{cases}
r_v & \text{if } \mathfrak{g}_v = \mathfrak{u}(N_v), \\
r_v + 1 & \text{if } \mathfrak{g}_v = \mathfrak{su}(N_v) \quad (r_v \ge 1), \\
2r_v + \epsilon_v & \text{if } \mathfrak{g}_v = \mathfrak{so}(N_v), \\
2r_v & \text{if } \mathfrak{g}_v = \mathfrak{usp}(2r_v), \\
7, 26, 27, 56, 248 & \text{for } \mathfrak{g}_2, \mathfrak{f}_4, \mathfrak{e}_6, \mathfrak{e}_7, \mathfrak{e}_8 \, .
\end{cases} \tag{1}
$$

Note that $N_v$ vanishes whenever $r_v = 0$ on a depleted $\mathfrak{su}$ vertex produced during quiver subtraction.

### 1.1 Gauge and Flavor Nodes from Group Labels

With `QuiverNode.from_str`, we parse a group label into a `QuiverNode`. Unitary algebras $\mathfrak{u}(N)$ accept integer strings such as `"3"`, whereas square brackets `"[...]"` mark background flavor nodes (`is_flavor=True`) whose symmetry remains ungauged on both branches.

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

### 1.2 Global Group Forms

Orthogonal and spin groups such as $\mathrm{O}^-(4)$ and $\mathrm{Spin}(7)$ share the Lie algebra $\mathfrak{so}(N_v)$. They differ, however, in their global group topology and discrete $\theta$ angle. `QuiverNode` records these labels in `global_form` and `discrete_theta` so that the monopole formula selects the matching magnetic sublattice and Casimir parity projection, while nodes can also be defined from `rank` and `algebra`.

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

### 1.3 Cyclic Center-Quotient Global Forms

Unitary and special-unitary vertices also take cyclic quotients of their center (`"PSU(N)"`, `"SU(N)/Zd"` for $d \mid N$, and `"U(N)/Zk"` for $k \ge 1$, with `"SU(N)/ZN"` normalizing to `"PSU(N)"`), recording the divisor $k$ in `nd.cyclic_quotient_order` ([arXiv:2203.16550](https://arxiv.org/abs/2203.16550)).

```python
import mqtools as mq

for spec in ["PSU(3)", "SU(4)/Z2", "SU(4)/Z4", "U(3)/Z3"]:
    nd = mq.QuiverNode.from_str(spec)
    print(
        f"{spec:<8} -> label={nd.label:<7} algebra={nd.algebra:<2} "
        f"global_form={nd.global_form:<5} k={nd.cyclic_quotient_order}"
    )
```

```text
PSU(3)   -> label=PSU(3)  algebra=SU global_form=PSU   k=3
SU(4)/Z2 -> label=SU(4)/Z2 algebra=SU global_form=SU/Z2 k=2
SU(4)/Z4 -> label=PSU(4)  algebra=SU global_form=PSU   k=4
U(3)/Z3  -> label=U(3)/Z3 algebra=U  global_form=U/Z3  k=3
```

---

## 2. Quiver String Notation

For a linear chain with optional framing or self-loops, [`Quiver`](../reference/quiver.md#mqtools.Quiver) parses the diagram from a single quiver string.

| Notation | Examples | Physical Meaning |
| :--- | :--- | :--- |
| Gauge node | `(2)`, `(U(2))`, `(SU(3))`, `(SO(8))`, `(USp(4))` | Gauge group factor $G_v$ |
| Flavor node | `[4]`, `[SU(3)]`, `[SO(8)]`, `[USp(2)]` | Background flavor node $F_f$ |
| Inline flavor | `(2)([3])` | Gauge node $\mathrm{U}(2)$ attached to a flavor node $[\mathrm{U}(3)]$ |
| Single / multi-edge | `-`, `=`, `===`, `=4=` | $1, 2, 3,$ or $4$ bifundamental hypermultiplets (half-hypermultiplets on $\mathfrak{so}$--$\mathfrak{usp}$) |
| Non-simply-laced bond | `~2~`, `~3~` | Directed charges $(2, 1)$ or $(3, 1)$ from long root to short root |
| Self-loop `@` | `(2)@`, `(2)@2`, `(2)@asym`, `(2)@sym`, `(2)@det` | Adjoint, antisymmetric $\Lambda^2$, symmetric $\mathrm{Sym}^2$, or $\det$ matter on node $v$ |
| Cyclic center quotient | `(PSU(3))`, `(SU(4)/Z2)`, `(U(3)/Z3)` | Gauge group $G_v / \mathbb{Z}_k$ modulo a cyclic subgroup of the center |
| Decoupled free sectors | `+ 4 free / Z2`, `+ 3 twisted_free` | Free hypermultiplets on $\mathcal{M}_H$ and twisted hypermultiplets on $\mathcal{M}_C$ |

![Quiver String Notation Gallery](../assets/images/string_dsl_gallery.png)

### 2.1 Framed Linear Chains and Adjacency Matrices

Let us consider the self-mirror $T[\mathrm{SU}(4)]$ chain `"(1)-(2)-(3)-[4]"`. Every gauge vertex along this tail is balanced. Here, `q.edges` lists `(u, v, weight)` triples, whereas `q.adjacency_matrix()` returns the $n \times n$ NumPy matrix whose off-diagonal entries are symmetric on simply-laced edges and equal $m\,\lvert q_u\rvert$ whenever a non-simply-laced charge is present.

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

### 2.2 Non-Simply-Laced Arrows, Inline Flavors, and Self-Loops

Non-simply-laced arrows and self-loops can appear in the same quiver string. Writing `~2~` records the directed charge pair `(2, 1)` pointing from long root to short root in `q.edges`, while `([3])` attaches a flavor node $[\mathrm{U}(3)]$ to an interior gauge vertex and `@asym` adds an antisymmetric hypermultiplet.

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

## 3. Node Lists, Edge Lists, and Adjacency Matrices

Branched or cyclic diagrams that extend beyond a single chain are defined from node and edge lists.

### 3.1 Branched and Cyclic Quivers from Node and Edge Lists

We construct general graphs by passing a vertex list and an edge list to `Quiver(nodes, edges)`. Integer entries $N$ specify $\mathrm{U}(N)$ gauge nodes and bracketed labels such as `"[3]"` specify flavor nodes, while `QuiverNode` objects are kept as given. Each edge is written as `(u, v)` at unit multiplicity or `(u, v, w)` for $w \ge 1$ bifundamentals (or with a directed charge pair on non-simply-laced arrows). For the unframed affine star quiver $D_4^{(1)}$ below, four $\mathrm{U}(1)$ legs meet at a central $\mathrm{U}(2)$ node. Every vertex is balanced, and decoupling the overall $\mathrm{U}(1)$ leaves $\dim_{\mathbb{H}}\mathcal{M}_C = 5$.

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

### 3.2 Constructing Quivers from Adjacency Matrices

Conversely, `Quiver.from_adjacency` reconstructs a quiver from its adjacency matrix and node list, and `is_isomorphic` checks equivalence up to vertex relabeling.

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

## 4. Standard Quiver Families ($T_\rho^\sigma[G]$, Dynkin, and Star Quivers)

We can build standard families of 3d $\mathcal{N}=4$ magnetic quivers either from top-level functions or from `Quiver` classmethods. Let us review the three main constructors. For Gaiotto--Witten duality walls, `t_rho_sigma` (together with classical-group constructors such as `t_su`; see [Guide 11](11_nilpotent_orbits.md)) builds $T_\rho^\sigma[G]$ quivers from partition pairs $(\rho, \sigma)$ labeling half-BPS nilpotent boundary conditions. Finite and affine Cartan diagrams without framing come instead from `dynkin_quiver` and `affine_dynkin_quiver` for any classical or exceptional Lie algebra $\mathfrak{g}$. On an affine quiver $\mathfrak{g}^{(1)}$ of unitary nodes, setting the gauge ranks to the dual comarks $k\, a_i^\vee$ ($k \ge 1$) ensures that every vertex is balanced at $k = 1$. In that case, decoupling the overall $\mathrm{U}(1)$ gives $\dim_{\mathbb{H}}\mathcal{M}_C(\mathfrak{g}^{(1)}) = h^\vee - 1$. Finally, we can glue several linear tails onto a common hub with `star_quiver`. That constructor forms each $T_{\rho_a}[G]$ leg and gauges their shared flavor symmetry at a central vertex to realize 3d mirrors of punctured Class $\mathcal{S}$ spheres.

![Standard Quiver Families Gallery](../assets/images/parametric_factories_gallery.png)

### 4.1 Gaiotto--Witten $T_\rho^\sigma[G]$ Quivers

Given partitions $(\rho, \sigma)$ of $N$, `t_su` builds the magnetic quiver of $T_\rho^\sigma[\mathrm{SU}(N)]$; passing a single integer $N$ selects $T[\mathrm{SU}(N)] = T_{[1^N]}^{[1^N]}[\mathrm{SU}(N)]$.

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

For any simple Lie algebra $\mathfrak{g}$, `dynkin_quiver` and `affine_dynkin_quiver` assign gauge ranks $N_i = k\, a_i^\vee$ from the dual comarks (unless `unit_ranks=True` is passed on a finite diagram).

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

### 4.3 Star-Shaped Quivers

Given a list of partitions, `star_quiver` forms each $T_{\rho_a}[G]$ leg and gauges their shared unitary or orthosymplectic symmetry at vertex `0`.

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

## 5. Tensor Matter and Multi-Node Hyperedges

### 5.1 Rank-2 Tensor and Fundamental Matter (`add_matter`)

On an existing gauge vertex, `Quiver.add_matter` attaches hypermultiplets in adjoint, symmetric, antisymmetric, determinant, or fundamental representations in place. This updates both its effective flavor count and its node excess, as shown below for $\mathrm{U}(2)$ coupled to one adjoint and two fundamental hypermultiplets.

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

### 5.2 Trifundamental and Multi-Node Hyperedges (`add_hyperedge`)

Matter fields can also couple three or more gauge groups in $\bigotimes_{a=1}^k R_a(G_{v_a})$, such as a trifundamental half-hypermultiplet of $\mathrm{SU}(2)^3$ realizing the $T_2$ fixture of 4d $\mathcal{N}=2$ Class $\mathcal{S}$. `Quiver.add_hyperedge` attaches full or half multilinear hypermultiplets and records their representation data in `q.hyperedges`.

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

## 6. Decoupled Free Hypermultiplet and Twisted-Hypermultiplet Sectors

A 3d $\mathcal{N}=4$ quiver can carry non-interacting multiplets that decouple from the gauge group on either branch. Writing $H_{\text{free}}$ (`free_hypers`) and $H_{\text{twisted}}$ (`free_twisted_hypers`) for the decoupled hypermultiplet and twisted-hypermultiplet counts on $\mathbb{C}^{2 H_{\text{free}}} / \Gamma$ and $\mathbb{C}^{2 H_{\text{twisted}}} / \Gamma'$, the quaternionic branch dimensions satisfy

$$
\dim_{\mathbb{H}}\mathcal{M}_H(Q) = \dim_{\mathbb{H}}\mathcal{M}_H(Q_{\text{int}}) + H_{\text{free}} \, , \qquad \dim_{\mathbb{H}}\mathcal{M}_C(Q) = \dim_{\mathbb{H}}\mathcal{M}_C(Q_{\text{int}}) + H_{\text{twisted}} \, , \tag{2}
$$

where $Q_{\text{int}}$ is returned by `q.interacting_quiver()` after stripping both free sectors, while `free_hypers_quotient` and `free_twisted_hypers_quotient` record $\Gamma$ and $\Gamma'$ on [`Quiver`](../reference/quiver.md#mqtools.Quiver).

Both counts can also be written as trailing `+ k free / Z_m` and `+ l twisted_free` clauses in the quiver string, which round-trip through `Quiver(str(q))`.

```python
import mqtools as mq

q_free = mq.Quiver("(1)-[2] + 4 free / Z2 + 3 twisted_free")
q_rt = mq.Quiver(str(q_free))
q_kw = mq.Quiver(
    "(1)-[2]",
    free_hypers=2,
    free_hypers_quotient=2,
    free_twisted_hypers=3,
    free_twisted_hypers_quotient=3,
)
print(q_free)
print("Round-trip match  :", q_rt.equals(q_free, up_to_isomorphism=False))
print("Interacting quiver:", repr(q_free.interacting_quiver()))
print("Keyword header    :", str(q_kw).splitlines()[0])
```

```text
(1) - [U(2)] + 4 free hypers / Z2 + 3 free twisted hypers
dim_CB = 4 | dim_HB = 5 | balance = Good (excess: {0:0})
Round-trip match  : True
Interacting quiver: Quiver(nodes=[0:U(1), 1:[U(2)]], edges=[0-1], dim_cb=1, dim_hb=1, balance='Good')
Keyword header    : (1) - [U(2)] + 2 free hypers / Z2 + 3 free twisted hypers / Z3
```

---

## 7. Framing and Unframing Quivers of Unitary Nodes

![Framing, Unframing, and Pruning](../assets/images/framing_unframing_pruning.png)

When a framed quiver $Q$ of unitary nodes is simply laced and carries no self-loops charged under the overall $\mathrm{U}(1)$, Crawley--Boevey's theorem (*Compositio Math.* **126**, 2001) identifies its hyperkähler quotient with that of an unframed quiver $Q_{\text{unframed}}$ obtained by merging all flavor boxes $[\mathrm{U}(f_i)]$ into a single $\mathrm{U}(1)$ gauge node connected to $\mathrm{U}(k_i)$ by $w_i f_i$ bifundamental edges. Since the diagonal subgroup $\mathrm{U}(1)_{\text{diag}} \subset \mathrm{U}(1) \times \prod_i \mathrm{U}(k_i)$ acts as the identity on all bifundamental fields, $\mathcal{M}_H(Q) = \mathcal{M}_H(Q_{\text{unframed}})$ holds without extra constraints. On the Coulomb branch, decoupling $\mathrm{U}(1)_{\text{diag}}$ likewise preserves $\mathcal{M}_C(Q) = \mathcal{M}_C(Q_{\text{unframed}} / \mathrm{U}(1)_{\text{diag}})$ regardless of which $\mathrm{U}(1)$ gauge node is ungauged ([arXiv:2002.05716](https://arxiv.org/abs/2002.05716), Claim 2 and Appendix B). In code, `q.unframe()` merges all unitary flavor boxes into a single $\mathrm{U}(1)$ gauge node, whereas `q.frame` turns selected gauge vertices back into flavor nodes (and `q.drop_zeros()` removes any $N_v = 0$ vertices left after quiver subtraction).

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

---

## 8. Plotting and Export to TikZ or Mathematica

### 8.1 Matplotlib Figures (`plot_quiver` and `plot_quivers`)

For visual inspection, we draw single diagrams with `mq.plot_quiver` and multi-panel figures with `mq.plot_quivers`, where `node_color` takes TikZ percentage mixes or named and hex colors keyed by vertex index, Lie algebra, or rebalancing status. Here, planar coordinates can also be passed by index. Through `label`, vertex text switches from the defining dimension $N_v$ to Cartan ranks or Lie algebra symbols (including node excesses $e_v$), whereas `layout` places linear chains along a horizontal line and star quivers around their hub, using a Kamada--Kawai layout on general multigraphs.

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

### 8.2 LaTeX TikZ Diagrams (`to_tikz` and `tikz_preamble`)

For LaTeX manuscripts, `q.to_tikz` writes a TikZ figure using the styles returned by `mq.tikz_preamble()`. Its `node_color` dictionary accepts the same vertex or Lie algebra keys (as well as rebalancing markers) used in Matplotlib, converting percentage mixes into TikZ fills and generating `\definecolor` lines for named or hex colors.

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

### 8.3 Mathematica Associations (`to_mathematica`)

To transfer a quiver into Wolfram Mathematica, `q.to_mathematica()` formats its nodes and edges (together with its adjacency matrix, hyperedges, and free-hypermultiplet count) as an `Association` string.

```python
import mqtools as mq

q_small = mq.Quiver("(1)-[2]")
print("Mathematica:", q_small.to_mathematica())
```

```text
Mathematica: <|"Nodes" -> {"U(1)", "[U(2)]"}, "Adjacency" -> {{0, 1}, {1, 0}}, "Edges" -> {{0, 1, 1}}, "Hyperedges" -> {}, "FreeHypers" -> 0|>
```
