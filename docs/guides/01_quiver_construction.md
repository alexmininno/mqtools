# 1. Quiver Construction & Manipulation

A $3\text{d}\ \mathcal{N}=4$ quiver gauge theory is specified by a finite multigraph $Q = (V_{\text{gauge}} \sqcup V_{\text{flavor}}, E, H)$ in which gauge vertices $v \in V_{\text{gauge}}$ represent vector multiplets for compact Lie groups $G_v$, flavor vertices $f \in V_{\text{flavor}}$ represent background flavor symmetries $F_f$, edges $e \in E$ encode bifundamental or rank-2 tensor hypermultiplets, and hyperedges $h \in H$ encode multi-node $\bigotimes_{a=1}^k R_a$ matter representations.

This guide covers every pathway for instantiating, mutating, visualizing, and exporting `QuiverNode` and `Quiver` objects in `mqtools`.

![Quiver Construction Benchmarks](../assets/images/quiver_construction_benchmarks.png)

---

## 1. Node Metadata (`QuiverNode`)

Individual vertices are represented by `QuiverNode` instances. Each node stores its canonical Lie algebra family (`algebra`), Cartan rank (`rank`, denoted $r_v$), defining representation dimension (`N`, denoted $N_v$, so that $N_v = r_v$ for $\mathrm{U}(N_v)$, $N_v = r_v + 1$ for $\mathrm{SU}(N_v)$, $N_v = 2r_v + \epsilon_v$ for $\mathrm{SO}(N_v)$ with $\epsilon_v \in \{0, 1\}$, and $N_v = 2r_v$ for $\mathrm{USp}(N_v) = \mathrm{USp}(2r_v)$), flavor framing flag (`is_flavor`), global group form (`global_form`), and odd-orthogonal parity (`epsilon`).

You can construct a `QuiverNode` either directly via keyword arguments or from a compact string token via `QuiverNode.from_str`:

- Unbracketed tokens (`"3"`, `"U(3)"`, `"SU(3)"`, `"SO(8)"`, `"USp(4)"`, `"G2"`) create **gauge nodes** (`is_flavor=False`).
- Square-bracketed tokens (`"[4]"`, `"[SU(3)]"`, `"[SO(6)]"`, `"[USp(4)]"`) create **flavor nodes** (`is_flavor=True`).
- Orthogonal and spinor global forms (`"O(4)"`, `"O+(4)"`, `"O-(4)"`, `"Spin(7)"`, `"Pin+(4)"`, `"Pin-(4)"`) preserve their global group label in `node.global_form` while setting `node.algebra = "SO"`.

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

---

## 2. Linear Quiver String DSL

For chain topologies (including inline flavor framing and self-loops), `Quiver` accepts a single string specification:

| Syntax Element | Examples | Physical Meaning |
| :--- | :--- | :--- |
| Gauge node | `(2)`, `(U(2))`, `(SU(3))`, `(SO(8))`, `(USp(4))` | Gauge group factor $G_v$ |
| Flavor node | `[4]`, `[SU(3)]`, `[SO(8)]`, `[USp(2)]` | Background flavor node $F_f$ |
| Inline flavor | `(2)([3])` | Gauge node $\mathrm{U}(2)$ attached to an inline flavor node $[\mathrm{U}(3)]$ |
| Single / multi-edge | `-`, `=`, `===`, `=4=` | $1, 2, 3,$ or $4$ bifundamental hypermultiplets (half-hypers on $\mathrm{SO}$--$\mathrm{USp}$) |
| Non-simply-laced bond | `~2~`, `~3~` | Directed charge tuple $(2, 1)$ or $(3, 1)$ from long root to short root |
| Self-loop `@` | `(2)@`, `(2)@2`, `(2)@asym`, `(2)@sym`, `(2)@det` | Adjoint, rank-2 antisymmetric $\Lambda^2$, symmetric $\mathrm{Sym}^2$, or $\det$ matter on node $v$ |

![String DSL Gallery](../assets/images/string_dsl_gallery.png)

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

---

## 3. Explicit Node/Edge Lists & Adjacency Matrices

Non-linear topologies (stars, cycles, and multi-loop graphs) are constructed by passing explicit `nodes` and `edges` collections to `Quiver(nodes, edges)`, or by passing a symmetric adjacency matrix to `Quiver.from_adjacency(adj_matrix, nodes)`.

Each entry in `nodes` may be a `QuiverNode`, an integer rank $N$ (interpreted as a gauge $\mathrm{U}(N)$ node), or a string token (`"SO(4)"`, `"[3]"`). Each tuple in `edges` has the form `(u, v)` (unit weight) or `(u, v, weight)`, where `weight` is an integer multiplicity $w \ge 1$ or a directed charge tuple `(mult, q_u, q_v)`.

```python
import mqtools as mq

# Construct affine D_4^(1) from node ranks and explicit edges
nodes = [1, 1, 2, 1, 1]
edges = [(0, 2, 1), (1, 2, 1), (2, 3, 1), (2, 4, 1)]
q_d4_aff = mq.Quiver(nodes, edges)
print(repr(q_d4_aff))

# Equivalent construction from an adjacency matrix
adj = q_d4_aff.adjacency_matrix()
q_from_adj = mq.Quiver.from_adjacency(adj, nodes)
print("Isomorphic:", q_d4_aff.is_isomorphic(q_from_adj))
```

```text
Quiver(nodes=[0:U(1), 1:U(1), 2:U(2), 3:U(1), 4:U(1)], edges=[0-2, 1-2, 2-3, 2-4], dim_cb=5, dim_hb=1, balance='Good')
Isomorphic: True
```

---

## 4. Parametric Quiver Factories ($T_\rho^\sigma[G]$, Dynkin & Star Mergers)

Standard families of $3\text{d}\ \mathcal{N}=4$ theories can be instantiated directly via top-level factory functions (also available as classmethods on `Quiver`):

1. **Gaiotto--Witten $T_\rho^\sigma[G]$ Theories**:
   - `t_rho_sigma(rho, sigma, algebra="SU", framed=True)`
   - `t_su(rho, sigma=None)` for $G = \mathrm{SU}(N)$
   - `t_so_even(rho, sigma=None)` for $G = \mathrm{SO}(2n)$
   - `t_usp(rho, sigma=None)` for $G = \mathrm{USp}(2n)$
   - `t_so_odd(rho, sigma=None)` for $G = \mathrm{SO}(2n+1)$
   - `t_usp_prime(rho, sigma=None)` for $G = \mathrm{USp}'(2n)$
2. **Finite & Affine Dynkin Quivers**:
   - `dynkin_quiver(algebra, n=None, *, affine=False, k=1)`
   - `affine_dynkin_quiver(algebra, n=None, *, k=1)`
3. **Star-Shaped Mergers**:
   - `star_quiver(partitions, central_node_type="U")` gauges the common flavor node across a list of $T_\rho[G]$ tails.

![Parametric Factories Gallery](../assets/images/parametric_factories_gallery.png)

```python
import mqtools as mq

q_subreg = mq.t_su([2, 1, 1], [1, 1, 1, 1])
q_e7 = mq.affine_dynkin_quiver("E7")
q_star = mq.star_quiver([[2, 1, 1], [2, 1, 1], [1, 1, 1, 1]], central_node_type="U")

print("T_{[2,1^2]}[SU(4)]:", repr(q_subreg))
print("Affine E_7^(1):    ", repr(q_e7))
print("Star U(4) merger:  ", repr(q_star))
```

```text
T_{[2,1^2]}[SU(4)]: Quiver(nodes=[0:U(1), 1:U(2), 2:[U(4)]], edges=[0-1, 1-2], dim_cb=3, dim_hb=5, balance='Good')
Affine E_7^(1):     Quiver(nodes=[0:U(1), 1:U(2), 2:U(3), 3:U(4), 4:U(3), 5:U(2), 6:U(1), 7:U(2)], edges=[0-1, 1-2, 2-3, 3-4, 3-7, 4-5, 5-6], dim_cb=17, dim_hb=1, balance='Good')
Star U(4) merger:   Quiver(nodes=[0:U(4), 1:U(1), 2:U(2), 3:U(1), 4:U(2), 5:U(1), 6:U(2), 7:U(3)], edges=[0-2, 0-4, 0-7, 1-2, 3-4, 5-6, 6-7], dim_cb=15, dim_hb=1, balance='Ugly')
```

---

## 5. Attaching Tensor Matter & Multi-Node Hyperedges

Beyond standard bifundamental edges, `Quiver.add_matter` (and the functional wrapper `mq.add_matter`) attaches hypermultiplets in higher representations (`"adjoint"`, `"antisymmetric"`, `"symmetric"`, `"determinant"`, `"fundamental"`, or `"antifundamental"`) to any gauge node, automatically updating node excess numbers.

For matter transforming simultaneously under three or more nodes $\bigotimes_{a=1}^k R_a(G_{v_a})$ (such as trifundamental half-hypermultiplets in $4\text{d}\ \mathcal{N}=2$ Sicilian / Tinkertoys fixtures), use `Quiver.add_hyperedge`:

```python
import mqtools as mq

# Attach 1 adjoint and 2 fundamental hypermultiplets to U(2)
q_mat = mq.Quiver("(2)")
q_mat.add_matter(0, rep="adjoint", count=1)
q_mat.add_matter(0, rep="fundamental", count=2)
print("U(2) with adjoint + 2 fundamentals:")
print(q_mat)

# Attach a trifundamental half-hypermultiplet across three U(2) nodes
q_tri = mq.Quiver([2, 2, 2], [])
q_tri.add_hyperedge((0, 1, 2), matter="half")
print("\nTrifundamental hyperedges:", q_tri.hyperedges)
```

```text
U(2) with adjoint + 2 fundamentals:
(2)@adj - [U(2)]
dim_CB = 2 | dim_HB = 4 | balance = Good (excess: {0:2})

Trifundamental hyperedges: [{'nodes': (0, 1, 2), 'multiplicity': 1, 'charges': (1, 1, 1), 'matter': 'half', 'reps': ('fundamental', 'fundamental', 'fundamental')}]
```

---

## 6. Framing, Unframing & Zero-Rank Pruning

By Crawley-Boevey's theorem (*Compositio Math.* **126**, 2001), the hyperkähler quotient of a framed unitary quiver $Q$ with gauge group $\prod_i \mathrm{U}(k_i)$ and flavor framing $\prod_i \mathrm{U}(f_i)$ is isomorphic to that of an **unframed** unitary quiver $Q_{\text{unframed}}$ in which all flavor nodes are replaced by a single gauge node $\mathrm{U}(1)_{\text{CB}}$ connected to each gauge node $\mathrm{U}(k_i)$ by $w_i f_i$ edges, because the overall diagonal subgroup $\mathrm{U}(1)_{\text{diag}} \subset \mathrm{U}(1)_{\text{CB}} \times \prod_i \mathrm{U}(k_i)$ acts trivially on all bifundamental hypermultiplets. In $3\text{d}\ \mathcal{N}=4$ SCFTs, this identity applies directly to the Higgs branch $\mathcal{M}_H(Q) = \mathcal{M}_H(Q_{\text{unframed}})$ and—once the decoupled $\mathrm{U}(1)_{\text{diag}}$ vector multiplet is ungauged at $\mathrm{U}(1)_{\text{CB}}$—extends to the Coulomb branch $\mathcal{M}_C(Q) = \mathcal{M}_C(Q_{\text{unframed}} / \mathrm{U}(1)_{\text{diag}})$, allowing both the monopole formula and Kraft--Procesi quiver subtraction to treat framed and unframed unitary quivers uniformly.

`Quiver` provides three structural transformation methods:

- `q.unframe(decouple_node=None)`: Replaces all unitary flavor nodes with a single gauge $\mathrm{U}(1)$ node carrying rescaled edge multiplicities $w f_i$ (or converts a specific flavor node `decouple_node` into a gauge node).
- `q.frame(node_ids, inplace=False)`: Marks one or more gauge nodes as flavor nodes (`is_flavor=True`).
- `q.drop_zeros(inplace=True)`: Removes nodes with rank $0$ and re-indexes the remaining vertices contiguously from $0$ to $n-1$.

![Framing, Unframing, and Pruning](../assets/images/framing_unframing_pruning.png)

```python
import mqtools as mq

q_framed = mq.Quiver("(1)-(2)-[3]")
q_unframed = q_framed.unframe()

print("Framed:  ", repr(q_framed))
print("Unframed:", repr(q_unframed))
```

```text
Framed:   Quiver(nodes=[0:U(1), 1:U(2), 2:[U(3)]], edges=[0-1, 1-2], dim_cb=3, dim_hb=3, balance='Good')
Unframed: Quiver(nodes=[0:U(1), 1:U(2), 2:U(1)], edges=[0-1, 1-2(3)], dim_cb=3, dim_hb=3, balance='Good')
```

---

## 7. Visualization & LaTeX TikZ / Mathematica Export

### Matplotlib Rendering (`plot_quiver` and `plot_quivers`)
`mq.plot_quiver` renders a single quiver and `mq.plot_quivers` renders a multi-panel grid. Key visual controls include:

- `label`: `"N"` (defining dimension, default), `"rank"` (Cartan rank), `"algebra"` (full label such as `U(2)` or `SO(8)`), `"index"` (`#0: U(2)`), `"excess"` (two-line label with $e_i$), `"excess_number"`, or `"cluster"`.
- `layout`: `"auto"` (linear horizontal backbone for chains, Kamada--Kawai for branched/cyclic graphs), `"linear"`, `"kamada_kawai"`, `"spring"`, `"spectral"`, `"circular"`, or an explicit `{node_id: (x, y)}` coordinate dictionary.
- `node_color` and `node_alpha`: Custom fills using LaTeX `xcolor` names/mixes (`"teal!35"`, `"BrickRed"`), HTML hex codes (`"#a5dff3"`), 8-bit integer RGB triples `(R, G, B)`, or normalized float RGB triples `(r, g, b)`, keyed by node ID, algebra (`"U"`, `"SU"`, `"SO"`, `"USp"`), or role (`"gauge"`, `"flavor"`).

### LaTeX TikZ & Mathematica Export (`to_tikz`, `tikz_preamble`, `to_mathematica`)
`q.to_tikz` (or `mq.to_tikz(q)`) generates a standalone `\begin{tikzpicture}...\end{tikzpicture}` block ready for inclusion in LaTeX manuscripts, and `mq.tikz_preamble()` outputs the companion `\usepackage` and `\tikzset` definitions (`node`, `sqnode`, `sonode`, `spnode`, `snake it`). For symbolic interoperability with Wolfram Mathematica, `q.to_mathematica()` exports an Association `<|"Nodes" -> {...}, "Adjacency" -> {...}|>`:

```python
import mqtools as mq

q_small = mq.Quiver("(1)-[2]")
print(q_small.to_tikz(style="colored", show_excess=True))
print("\nMathematica:", q_small.to_mathematica())
```

```latex
\begin{tikzpicture}[baseline=0,font=\footnotesize]
    \node[node, label=below:{$1\,(e=0)$},fill=cyan!15] (n0) at (0.0, 0.0) {};
    \node[sqnode, label=right:{$2$}] (n1) at (0.0, 1.5) {};
    \draw (n0) -- (n1);
\end{tikzpicture}

Mathematica: <|"Nodes" -> {"U(1)", "[U(2)]"}, "Adjacency" -> {{0, 1}, {1, 0}}|>
```
