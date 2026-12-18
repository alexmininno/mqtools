# 17. Quiver Catalogs, Star Mergers & FI-Deformation Scans

We construct non-isomorphic 3d $\mathcal{N}=4$ magnetic [`Quiver`](../reference/quiver.md#mqtools.Quiver) catalogs and trace their FI-deformation networks using `mqtools.generation` (see [Reference: Generation & Catalogs](../reference/generation.md)). Let us start with the Dynkin and quotient families subtracted along Hasse diagrams.

---

## 1. Dynkin and Quotient Quiver Families

Each built-in family accepts indexing by Cartan label together with bounds on the rank or on the quaternionic dimension of the Coulomb branch, which for a quiver $Q$ of unitary nodes reads

$$
\dim_{\mathbb{H}} \mathcal{M}_C(Q) = \sum_{v \in V_{\text{gauge}}} r_v - \delta_{\text{unframed}} \, , \tag{1}
$$

where $r_v$ denotes the rank of gauge node $v$, with $\delta_{\text{unframed}} = 1$ in the absence of flavor framing and $\delta_{\text{unframed}} = 0$ otherwise.

### 1.1 Finite Dynkin Quivers & Unit-Rank Subquivers (`DynkinDiagram` & `dynkin_quivers`)

[`DynkinDiagram`](../reference/generation.md#mqtools.DynkinDiagram) and [`dynkin_quivers`](../reference/generation.md#mqtools.dynkin_quivers) collect the finite Dynkin quivers from $A_n$ to $G_2$ whose gauge ranks equal the Kac comarks $a_i^\vee$ left after deleting the affine root $\alpha_0$ of $\mathfrak{g}^{(1)}$. Low-rank coincidences (such as $A_3 \cong D_3$) appear only once up to isomorphism. For a single subtraction step, [`dynkin_quiver`](../reference/core.md#mqtools.dynkin_quiver) builds either the comark-weighted diagram or, when `unit_ranks=True` as in FI moves, its unit-rank counterpart.

```python
import mqtools as mq

fin_a = mq.dynkin_quivers(algebra="A", rank_limit=4, min_cb=2, max_cb=6)
fin_unit = mq.dynkin_quiver("D4", unit_ranks=True)
print(
    "Comark-weighted A-type (2<=CB<=6):",
    fin_a.names,
    "-> dim_CB =",
    [q.dim_cb for q in fin_a],
)
print(
    "Unit-rank D4 template            :",
    fin_unit.ranks,
    "| dim_CB =",
    fin_unit.dim_cb,
)
```

```text
Comark-weighted A-type (2<=CB<=6): ['A3', 'A4'] -> dim_CB = [2, 3]
Unit-rank D4 template            : {0: 1, 1: 1, 2: 1, 3: 1} | dim_CB = 3
```

### 1.2 Affine Dynkin & Quotient Quiver Families (`affine_dynkin_quivers` & `quotient_quivers`)

[`affine_dynkin_quivers`](../reference/generation.md#mqtools.affine_dynkin_quivers) generates untwisted affine Dynkin quivers $\mathfrak{g}^{(1)}$ from $A_n^{(1)}$ to $G_2^{(1)}$ at minimal ($k = 1$) or integer-scaled ($k \ge 2$) ranks, while [`quotient_quivers`](../reference/generation.md#mqtools.quotient_quivers) collects the quotient chains (unitary or orthosymplectic). Non-simply-laced diagrams such as $F_4^{(1)}$ and $G_2^{(1)}$, however, have no Lagrangian Higgs branch. Their `dim_hb` property therefore returns `None`.

For a single leg, [`quotient_quiver`](../reference/generation.md#mqtools.quotient_quiver) builds one chain on demand, while [`mute_warnings`](../reference/core.md#mqtools.mute_warnings) suppresses non-Lagrangian warnings.

```python
import mqtools as mq

aff_ef = mq.affine_dynkin_quivers(rank_limit=6, algebra=["E", "F"])
q_c3 = mq.quotient_quiver("C3", k=1)
os_quots = mq.quotient_quivers(orthosymplectic=True, rank_limit=4)
with mq.mute_warnings():
    ef_dims = [(nm, int(q.dim_cb), q.dim_hb) for nm, q in aff_ef.items()]
print("Affine E/F (r<=6) :", ef_dims)
print(f"Quotient C3 (k=1) : nodes={q_c3.n}, dim_CB={q_c3.dim_cb}")
print("OS quotients      :", os_quots.names)
```

```text
Affine E/F (r<=6) : [('E6^(1)', 11, 1), ('F4^(1)', 8, None)]
Quotient C3 (k=1) : nodes=6, dim_CB=20
OS quotients      : ['SU(2)', 'SU(3)', 'G2', 'SO(7)']
```

---

## 2. Class $\mathcal{S}$ Star Mergers, Framed Stars & Multigraph Catalogs

For a Class $\mathcal{S}$ fixture of type $A_{N-1}$ at genus zero with $k$ punctures $\{\rho^{(1)}, \dots, \rho^{(k)}\}$ ($\rho^{(a)} \vdash N$), gluing $k$ linear tails $T_{\rho^{(a)}}[\mathrm{SU}(N)]$ onto a central $\mathrm{U}(N)$ node gives a star-shaped quiver with balance excess

$$
e_{\text{center}} = \sum_{a=1}^{k} \bigl(N - \rho_1^{(a)}\bigr) - 2N \, . \tag{2}
$$

![Unitary Class-S, Orthosymplectic Class-S, and Non-Class-S Framed Star Quivers](../assets/images/star_catalogs_and_bfs_pipeline.png)

### 2.1 Gluing $T_\rho[G]$ Tails with `star_quiver` & `TRhoSigmaMerger`

We glue unitary or orthosymplectic tails $T_\rho[G]$ along their common flavor node with [`star_quiver`](../reference/core.md#mqtools.star_quiver) or [`TRhoSigmaMerger`](../reference/generation.md#mqtools.TRhoSigmaMerger), both of which store the puncture partitions on the quiver. When $N = 3$ with three maximal punctures $[1^3]$, or $N = 4$ with $([1^4], [1^4], [2^2])$, the excess in (2) vanishes and reproduces $E_6^{(1)}$ and $E_7^{(1)}$. Orthosymplectic hubs also admit global forms and discrete theta angles.

```python
import mqtools as mq

q_e6_star = mq.star_quiver([[1, 1, 1], [1, 1, 1], [1, 1, 1]])
q_e7_star = mq.TRhoSigmaMerger.merge([[1, 1, 1, 1], [1, 1, 1, 1], [2, 2]])
q_os_star = mq.star_quiver(
    [[1] * 6, [1] * 6, [3, 1, 1, 1]],
    central_node_type="SO_even",
    ortho_global_form="O+",
    central_global_form="O",
    central_discrete_theta="+",
)
print(
    f"SU(3) star: nodes={q_e6_star.n}, dim_CB={q_e6_star.dim_cb}, dim_HB={q_e6_star.dim_hb}, legs={q_e6_star.generating_partitions}"
)
print(
    f"SU(4) star: nodes={q_e7_star.n}, dim_CB={q_e7_star.dim_cb}, status={q_e7_star.classification}"
)
print(
    f"O+(6) star: nodes={q_os_star.n}, dim_CB={q_os_star.dim_cb}, hub={q_os_star.nodes[0].label}, theta={q_os_star.nodes[0].discrete_theta}"
)
```

```text
SU(3) star: nodes=7, dim_CB=11, dim_HB=1, legs=[[1, 1, 1], [1, 1, 1], [1, 1, 1]]
SU(4) star: nodes=8, dim_CB=17, status=Good
O+(6) star: nodes=11, dim_CB=17, hub=O+(6), theta=+
```

### 2.2 Class $\mathcal{S}$ Stars Without Framing Versus Framed Stars (`Quiver.star`)

[`is_star_shaped`](../reference/core.md#mqtools.is_star_shaped) tests whether a quiver is a simply-laced tree with at most one vertex of degree $\ge 3$, while [`get_legs_lengths`](../reference/core.md#mqtools.get_legs_lengths) counts the nodes on each arm. Along a good unitary leg $\mathrm{U}(N_0) - \mathrm{U}(N_1) - \cdots - \mathrm{U}(N_m)$ without flavor nodes, non-negative excess $e_j \ge 0$ ($2 N_j \le N_{j-1} + N_{j+1}$) imposes rank convexity, i.e., $N_0 - N_1 \ge N_1 - N_2 \ge \cdots \ge N_m \ge 1$. Every good star of unitary nodes without framing therefore belongs to Class $\mathcal{S}$ at genus zero. From the rank drops between neighboring nodes, [`get_generating_partitions`](../reference/core.md#mqtools.get_generating_partitions) recovers its partitions $\rho^{(a)} \vdash N_0$ even when the star was constructed from raw integer lists. Flavor framing, on the other hand, relaxes rank monotonicity along the arms. Using [`Quiver.star`](../reference/quiver.md#mqtools.Quiver.star), we also construct framed stars outside Class $\mathcal{S}$, arising either from $T_\rho^\sigma$ tails with non-trivial $\sigma$ or from non-monotonic ranks (unitary or orthosymplectic) stabilized by fundamental hypermultiplets.

```python
import mqtools as mq

q_cls = mq.star_quiver([[1, 1, 1, 1], [1, 1, 1, 1], [2, 1, 1]], "U")
q_raw_cls = mq.Quiver.star(4, [[3, 2, 1], [3, 2, 1], [2, 1]])
q_gen_u = mq.Quiver.star(3, [[4, "[5]"], [2, 1], [2, "[2]"], [1]])
q_gen_os = mq.Quiver.star(
    "SO(6)",
    [["USp(6)", "[SO(10)]"], ["USp(2)", "SO(2)"], ["USp(2)", "SO(2)"]],
    graph_type="OS",
)
print(
    f"Unframed rho (isomorphic={q_cls.is_isomorphic(q_raw_cls)}): "
    f"{q_raw_cls.get_generating_partitions()}"
)
for lbl, q in [
    ("Class-S SU(4)", q_cls),
    ("Framed U(3)", q_gen_u),
    ("Framed SO(6)", q_gen_os),
]:
    print(
        f"{lbl:<14}: {q.classify_quiver()} | star={q.is_star_shaped()} | "
        f"legs={q.get_legs_lengths()} | dims=({q.dim_cb}, {q.dim_hb})"
    )
```

```text
Unframed rho (isomorphic=True): [[1, 1, 1, 1], [1, 1, 1, 1], [2, 1, 1]]
Class-S SU(4) : Good | star=True | legs=[2, 3, 3] | dims=(18, 2)
Framed U(3)   : Good | star=True | legs=[1, 2, 2, 2] | dims=(13, 18)
Framed SO(6)  : Good | star=True | legs=[2, 2, 2] | dims=(10, 20)
```

### 2.3 Star and Orbi-Instanton Catalogs (`star_quiver_database`, `e7_quiver_database`, `e8_quiver_database`)

[`star_quiver_database`](../reference/generation.md#mqtools.star_quiver_database) (and [`StarQuiverDatabase`](../reference/generation.md#mqtools.StarQuiverDatabase)) enumerates good Class $\mathcal{S}$ stars at central rank $N$ with $k$ tails under bounds on $\dim_{\mathbb{H}}\mathcal{M}_C$ and $\dim_{\mathbb{H}}\mathcal{M}_H$, excluding scaled-affine multiples $m\,\mathfrak{g}^{(1)}$ ($m \ge 2$). Its specializations [`e7_quiver_database`](../reference/generation.md#mqtools.e7_quiver_database) and [`e8_quiver_database`](../reference/generation.md#mqtools.e8_quiver_database) with three tails select leg lengths $(1, \ge 3, \ge 3)$ and $(1, 2, \ge 5)$, which describe 3d mirrors for compactifications of 6d orbi-instantons and their mass deformations to 4d. Passing `as_quivers=False` returns the tuples of partitions rather than merged quivers.

```python
import mqtools as mq

star_db = mq.star_quiver_database(N=3, k=3, min_hb=1, max_hb=4)
so8_parts = mq.StarQuiverDatabase(
    N=8, k=3, min_hb=1, max_hb=2, central_node_type="SO_even", as_quivers=False
)
e7_db = mq.e7_quiver_database(N=4, max_cb=20)
e8_os = mq.e8_quiver_database(N=8, central_node_type="SO_even")
print(f"StarQuiverDatabase(N=3, k=3, 1<=HB<=4): {len(star_db)} quivers")
print(
    f"SO(8) partition tuples (1<=HB<=2)     : {len(so8_parts)} tuples, first={so8_parts[0]}"
)
print(
    f"E7(U(4), CB<=20)={len(e7_db)} (CB={e7_db[0].dim_cb}) | E8(SO(8))={len(e8_os)}"
)
```

```text
StarQuiverDatabase(N=3, k=3, 1<=HB<=4): 1 quivers
SO(8) partition tuples (1<=HB<=2)     : 3 tuples, first=[[1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1, 1], [5, 1, 1, 1]]
E7(U(4), CB<=20)=1 (CB=17) | E8(SO(8))=1
```

### 2.4 Connected Multigraphs & Unitary Quiver Catalogs (`connected_quiver_database`)

[`generate_connected_multigraphs`](../reference/generation.md#mqtools.generate_connected_multigraphs) enumerates all connected multigraphs without self-loops on $n \ge 1$ vertices up to isomorphism by McKay augmentation, subject to bounds on the bond multiplicity $w_{\max}$ and cycle rank $b_1$. On each graph, [`connected_quiver_database`](../reference/generation.md#mqtools.connected_quiver_database) tightens upper bounds on the ranks from non-negative node excess ($e_v \ge 0$) and assigns unitary gauge ranks up to $r_{\max}$ modulo automorphisms. Setting `canonical_flavors=True` keeps one flavor framing per automorphism orbit.

```python
import mqtools as mq

trees_n8 = mq.generate_connected_multigraphs(8, max_edges=1, max_loops=0)
conn_n8 = mq.connected_quiver_database(8, max_rank=3, max_edges=1, max_loops=0)
conn_framed = mq.connected_quiver_database(
    4, max_rank=2, max_edges=2, with_flavors=True, canonical_flavors=True
)
print(
    f"n=8 unlabeled trees: {len(trees_n8)} topologies -> {len(conn_n8)} good unitary quivers"
)
print(
    f"n=4 canonical framed (r<=2, w<=2): {len(conn_framed)} good unitary quivers"
)
```

```text
n=8 unlabeled trees: 23 topologies -> 16 good unitary quivers
n=4 canonical framed (r<=2, w<=2): 406 good unitary quivers
```

---

## 3. Exhaustive FI-Deformation Scans & Non-Star Tunneling

Mass deformations of 6d orbi-instantons and 4d Class $\mathcal{S}$ theories act on their magnetic quivers through FI subtractions with $\mathrm{U}(m)$ rebalancing. Star topology, however, need not hold at intermediate steps. Whenever a subtraction crosses the central hub of a star quiver $Q_0 \in \mathcal{S}$, the rebalancing node can bridge two or more legs and produce a multi-hub or cyclic quiver before a later step lands back in $\mathcal{S}$ along

$$
Q_0 \xrightarrow{\; m_1 T_1 \;} Q_1 \xrightarrow{\; m_2 T_2 \;} \cdots \xrightarrow{\; m_k T_k \;} Q_k \, , \qquad Q_0, Q_k \in \mathcal{S} \, , \quad Q_1, \dots, Q_{k-1} \notin \mathcal{S} \, . \tag{3}
$$

Here, $1 \le k \le d_{\max} + 1$, $\mathcal{S}$ denotes the set of star-shaped quivers, and each $Q_j$ remains connected and `Good` at fixed $\dim_{\mathbb{H}}\mathcal{M}_H(Q_j) = h$. Since different subtraction sequences can reach the same quiver up to vertex relabeling or rebalancing markers, [`get_quiver_id`](../reference/core.md#mqtools.get_quiver_id) identifies isomorphic theories from their Weisfeiler--Lehman invariants while intermediate generations are saved on disk through [`DiskQueue`](../reference/generation.md#mqtools.DiskQueue), keeping only visited identifiers in memory.

### 3.1 Non-Star Tunneling in `run_bfs_pipeline` (`max_tunnel_depth`)

In [`run_bfs_pipeline`](../reference/generation.md#mqtools.run_bfs_pipeline), setting `max_tunnel_depth=0` ($d_{\max} = 0$) keeps only single steps ($k = 1$) inside $\mathcal{S}$. Any flow through a multi-hub intermediate is therefore missed. Choosing $d_{\max} \ge 1$, by contrast, traverses up to $d_{\max}$ non-star intermediates without adding them as vertices of the [`DatabaseGraph`](../reference/generation.md#mqtools.DatabaseGraph), and records composite labels such as `"A3->A2"` whenever a deeper subtraction returns to $\mathcal{S}$. Unresolved non-star branches stop at depth $d_{\max}$. We compare $d_{\max} = 0$ and $d_{\max} = 1$ on $2 E_6^{(1)}$ below, where traversing the two-hub $-A_3$ intermediate uncovers a third star endpoint.

```python
import tempfile
import mqtools as mq

seeds = [mq.affine_dynkin_quiver("E6", k=2)]
with tempfile.TemporaryDirectory() as tmpdir:
    db_0 = mq.run_bfs_pipeline(
        seeds, directory=tmpdir, rank_limit=4, max_tunnel_depth=0
    )
    db_1 = mq.run_bfs_pipeline(
        seeds, directory=tmpdir, rank_limit=4, max_tunnel_depth=1
    )
q_mid = mq.deform_quiver(db_1.quiver_list()[1], "A3")
print(f"max_tunnel_depth=0 -> stars={len(db_0.nodes)}, edges={len(db_0.edges)}")
print(f"max_tunnel_depth=1 -> stars={len(db_1.nodes)}, edges={len(db_1.edges)}")
print(
    f"Intermediate (-A3): star={q_mid.is_star_shaped()} | "
    f"Recorded edges: {[(d, m) for _, _, d, m in db_1.transitions()]}"
)
```

```text
max_tunnel_depth=0 -> stars=2, edges=1
max_tunnel_depth=1 -> stars=3, edges=2
Intermediate (-A3): star=False | Recorded edges: [('D4', 3), ('A3->A2', 1), ('A3->A3', 1)]
```

![Non-Star Two-Hub Deformation Tunnel Between Star-Shaped Quivers](../assets/images/non_star_bfs_tunnel.png)

### 3.2 Fixed-$h$ Scans with `process_hb_seeds` & Saving `DatabaseGraph` Networks

At fixed Higgs-branch dimension $h = \dim_{\mathbb{H}}\mathcal{M}_H$, [`process_hb_seeds`](../reference/generation.md#mqtools.process_hb_seeds) runs the breadth-first scan from a seed list and writes all star endpoints and transitions to `dataquiver_hb<h>.json`. We restore the network with [`load_database_graph`](../reference/generation.md#mqtools.load_database_graph), whereas [`load_visited_ids`](../reference/generation.md#mqtools.load_visited_ids) reads only the Weisfeiler--Lehman hashes so higher-rank scans can skip visited stars without reconstructing the quivers.

Passing the restored quivers into [`QuiverDatabase`](../reference/core.md#mqtools.QuiverDatabase) indexes them by hash.

```python
from pathlib import Path
import tempfile
import mqtools as mq

seeds = [mq.affine_dynkin_quiver("E6", k=2)]
with tempfile.TemporaryDirectory() as tmpdir:
    mq.process_hb_seeds(
        hb=1,
        seeds=seeds,
        current_max_depth=1,
        rank_limit=4,
        output_dir=tmpdir,
    )
    bfs_json = str(Path(tmpdir) / "dataquiver_hb1.json")
    reloaded = mq.load_database_graph(bfs_json)
    visited = mq.load_visited_ids(bfs_json)
qdb = mq.QuiverDatabase([
    mq.QuiverRecord(id=qid, quiver=q, category="E6_tunnel")
    for qid, q in reloaded.quivers().items()
])
print(reloaded.summary())
print(f"Visited star IDs: {len(visited)} | QuiverDatabase records: {len(qdb)}")
```

```text
DatabaseGraph(quivers=3, transitions=3)
ID           Nodes dim_CB dim_HB  Out  Gauge Nodes
----------------------------------------------------------------------
107f544e89       7     23      1    1  [U(2), U(4), U(6), U(4), U(2), U(4), U(2)]
8e92ad898d       7     11      1    1  [U(2), U(1), U(1), U(2), U(1), U(2), U(3)]
3fffeb9fd6       5      5      1    0  [U(1), U(1), U(1), U(1), U(2)]
----------------------------------------------------------------------
  107f544e89 -> 8e92ad898d : D4 (x3)
  8e92ad898d -> 3fffeb9fd6 : A3->A2
  8e92ad898d -> 3fffeb9fd6 : A3->A3
Visited star IDs: 3 | QuiverDatabase records: 3
```
