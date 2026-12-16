# 17. Catalogs, Star Mergers & Parallel Deformation Searches

In this guide, we introduce the catalog generators and breadth-first searches over quiver subtractions in `mqtools.generation` for classifying large families of $3\text{d}\ \mathcal{N}=4$ magnetic [`Quiver`](../reference/quiver.md#mqtools.Quiver) theories, as documented in [Reference: Generation & Catalogs](../reference/generation.md). We treat template catalogs first and star or multigraph searches afterward.

---

## 1. Finite, Affine & Quotient Quiver Template Catalogs

Let us start with the template catalogs for elementary quiver subtractions. Each catalog supports lazy indexing by Lie algebra and rank, where the quaternionic dimension of the Coulomb branch for a unitary quiver $Q$ (with or without framing) is given by

$$
\dim_{\mathbb{H}} \mathcal{C}(Q) = \sum_{v \in V_{\text{gauge}}} r_v - \delta_{\text{unframed}} \, . \tag{1}
$$

Here, $r_v$ denotes the rank of gauge node $v$ in $Q$. Quivers without flavor framing have $\delta_{\text{unframed}} = 1$, whereas framed quivers have $\delta_{\text{unframed}} = 0$.

### 1.1 Comark-Weighted Finite Dynkin Catalogs & Unit-Rank Templates (`DynkinDiagram` & `dynkin_quivers`)

[`DynkinDiagram`](../reference/generation.md#mqtools.DynkinDiagram) and [`dynkin_quivers`](../reference/generation.md#mqtools.dynkin_quivers) construct finite Dynkin quivers from $A_n$ to $G_2$ whose gauge ranks coincide with the Kac comarks $a_i^\vee$ left after deleting the affine root $\alpha_0$ of $\mathfrak{g}^{(1)}$. We can filter this lazy sequence by rank or dimension. Low-rank coincidences between different Lie families (such as $A_3$ and $D_3$) are deduplicated by Weisfeiler--Lehman graph hashing. When one template is needed for a subtraction step, [`dynkin_quiver`](../reference/core.md#mqtools.dynkin_quiver) builds either the comark-weighted diagram or, with `unit_ranks=True` (as required in FI moves), its unit-rank counterpart.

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

### 1.2 Affine Dynkin, Quotient & Muted-Warning Catalogs (`affine_dynkin_quivers` & `quotient_quivers`)

[`affine_dynkin_quivers`](../reference/generation.md#mqtools.affine_dynkin_quivers) generates affine Dynkin diagrams $\mathfrak{g}^{(1)}$ from $A_n^{(1)}$ up to $G_2^{(1)}$ at both minimal ($k = 1$) and integer-scaled ($k \ge 2$) ranks. Similarly, [`quotient_quivers`](../reference/generation.md#mqtools.quotient_quivers) builds palindromic chains for unitary and orthosymplectic quotients. Since non-simply-laced diagrams such as $F_4^{(1)}$ and $G_2^{(1)}$ describe non-Lagrangian theories without a Lagrangian Higgs branch, reading `dim_hb` returns `None`, while [`quotient_quiver`](../reference/generation.md#mqtools.quotient_quiver) constructs a single chain on demand.

[`mute_warnings`](../reference/core.md#mqtools.mute_warnings) suppresses those non-Lagrangian notices during mixed-catalog scans. Both branch dimensions can then be printed side by side.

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

## 2. Class-$\mathcal{S}$ Star Mergers, General Star Quivers & Multigraph Databases

Let us turn next to Class-$\mathcal{S}$ puncture mergers. The $3\text{d}$ mirror of a genus-$0$ fixture of type $A_{N-1}$ with $k$ punctures $\{\rho^{(1)}, \dots, \rho^{(k)}\}$ ($\rho^{(a)} \vdash N$) is a star-shaped [`Quiver`](../reference/quiver.md#mqtools.Quiver) obtained by gluing $k$ linear tails $T_{\rho^{(a)}}[\mathrm{SU}(N)]$ at a central $\mathrm{U}(N)$ gauge node of Gaiotto--Witten excess

$$
e_{\text{center}} = \sum_{a=1}^{k} \bigl(N - \rho_1^{(a)}\bigr) - 2N \, . \tag{2}
$$

![Unitary Class-S, Orthosymplectic Class-S, and Non-Class-S Framed Star Quivers](../assets/images/star_catalogs_and_bfs_pipeline.png)

### 2.1 Gluing $T_\rho[G]$ Legs with `star_quiver` & `TRhoSigmaMerger`

[`star_quiver`](../reference/core.md#mqtools.star_quiver) and [`TRhoSigmaMerger`](../reference/generation.md#mqtools.TRhoSigmaMerger) glue unitary or orthosymplectic Class-$\mathcal{S}$ tails $T_\rho[G]$ along their shared flavor node, storing the input puncture partitions on the merged quiver for later inspection. For $N = 3$ with three maximal punctures $[1^3]$, or $N = 4$ with $([1^4], [1^4], [2^2])$, `(2)` gives $e_{\text{center}} = 0$ and recovers the balanced affine $E_6^{(1)}$ and $E_7^{(1)}$ quivers. Orthosymplectic hubs also accept `ortho_global_form` together with a theta angle $\theta \in \{0, \pi\}$ on the central node.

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

### 2.2 Unframed Class-$\mathcal{S}$ Versus Framed Star Quivers (`Quiver.star`)

[`is_star_shaped`](../reference/core.md#mqtools.is_star_shaped) checks whether the skeleton of a quiver is a simply-laced tree (connected, with at most one branching vertex), whereas [`get_legs_lengths`](../reference/core.md#mqtools.get_legs_lengths) counts the nodes on each arm. Let us examine unitary tails without framing in more detail. Along a good chain $\mathrm{U}(N_0) - \mathrm{U}(N_1) - \cdots - \mathrm{U}(N_m)$ without flavor nodes, the balance inequality $2 N_j \le N_{j-1} + N_{j+1}$ at each node enforces rank convexity, namely $N_0 - N_1 \ge N_1 - N_2 \ge \cdots \ge N_m \ge 1$. Therefore, the rank drops between adjacent nodes define a partition of $N_0$. [`get_generating_partitions`](../reference/core.md#mqtools.get_generating_partitions) inverts these differences to recover a unique puncture partition $\rho^{(a)} \vdash N_0$ on each leg, whether the star was built from partitions or lists of integer ranks. On the other hand, flavor framing relaxes rank monotonicity. We construct such framed graphs with [`Quiver.star`](../reference/quiver.md#mqtools.Quiver.star), whose leg specifications mix gauge and flavor labels to cover both $T_\rho^\sigma$ tails (with nontrivial $\sigma$) and framed stars of unitary or orthosymplectic nodes. The listing below compares unitary stars without framing and framed orthosymplectic examples.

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

### 2.3 Exhaustive Star & Orbi-Instanton Catalogs (`star_quiver_database`, `e7_quiver_database`, `e8_quiver_database`)

[`star_quiver_database`](../reference/generation.md#mqtools.star_quiver_database) together with the specialized [`e7_quiver_database`](../reference/generation.md#mqtools.e7_quiver_database) and [`e8_quiver_database`](../reference/generation.md#mqtools.e8_quiver_database) catalogs classifies all good star quivers (excluding $k\,\mathfrak{g}^{(1)}$ with $k \ge 2$) at central rank $N$ within bounds on the Coulomb and Higgs branch dimensions. Each catalog prunes Lusztig--Spaltenstein collapses and produces merged quivers or partition tuples.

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

### 2.4 General-$n$ Connected Multigraphs & Framed Unitary Databases (`connected_quiver_database`)

Beyond star-shaped trees, [`generate_connected_multigraphs`](../reference/generation.md#mqtools.generate_connected_multigraphs) and [`connected_quiver_database`](../reference/generation.md#mqtools.connected_quiver_database) construct pairwise non-isomorphic connected multigraphs and good unitary quivers in the Gaiotto--Witten sense for any node count $n \ge 1$. This removes the $n \le 7$ cutoff of precomputed graph-atlas tables. Candidate skeletons grow instead through McKay augmentation of vertices with $\mathrm{Aut}(G)$-orbit pruning, so that setting `canonical_flavors=True` attaches one representative flavor framing to each gauge orbit without post-hoc deduplication scans. Furthermore, `sort=False` streams these quivers without materializing the full list in RAM.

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

## 3. Out-of-Core Disk Queues, Non-Star Tunneling & Parallel BFS Searches

We now consider breadth-first searches of quiver subtractions from a star-shaped seed. Applying elementary Kraft--Procesi or Fayet--Iliopoulos subtractions to $Q_{\text{star}}$ often visits non-star intermediates $Q_1, \dots, Q_{k-1}$ (carrying two or more branching hubs) before returning to the star class along

$$
Q_{\text{star}} \xrightarrow{m_1 T_1} Q_1 \xrightarrow{m_2 T_2} \cdots \xrightarrow{m_k T_k} Q'_{\text{star}} \qquad (1 \le k \le d_{\max} + 1) \, . \tag{3}
$$

### 3.1 Weisfeiler--Lehman Hashing & Out-of-Core `DiskQueue`

[`get_quiver_id`](../reference/core.md#mqtools.get_quiver_id) assigns every quiver an isomorphism-invariant Weisfeiler--Lehman hash that ignores rebalancing flags. Visited graphs are therefore recognized regardless of node numbering.

During wide expansions, [`DiskQueue`](../reference/generation.md#mqtools.DiskQueue) and [`disk_queue`](../reference/generation.md#mqtools.disk_queue) spill the active and next frontiers to disk so that parallel workers append daughter records and read fixed-size batches within bounded memory. Advancing to the next search depth only requires `swap_layers`.

```python
import tempfile
import mqtools as mq

seed = mq.affine_dynkin_quiver("E6", k=1)
rebal_seed = seed.copy()
rebal_seed[0].is_rebalancing = True
with (
    tempfile.TemporaryDirectory() as tmpdir,
    mq.disk_queue(tmpdir, N=3, hb=1) as dq,
):
    dq.enqueue((seed, 0, mq.get_quiver_id(seed), ""))
    swapped = dq.swap_layers()
    batch = dq.fetch_batch(batch_size=8)
print(
    f"WL rebal-invariant={mq.get_quiver_id(seed) == mq.get_quiver_id(rebal_seed)} | "
    f"Swapped={swapped} | fetched={len(batch)} | seed dim_CB={batch[0][0].dim_cb}"
)
```

```text
WL rebal-invariant=True | Swapped=True | fetched=1 | seed dim_CB=11
```

### 3.2 Non-Star Tunneling in `run_bfs_pipeline` (`max_tunnel_depth`)

In [`run_bfs_pipeline`](../reference/generation.md#mqtools.run_bfs_pipeline), setting `max_tunnel_depth=0` discards every non-star daughter at once and keeps only direct, single-step transitions between star-shaped quivers. However, many star-to-star transitions factor through multi-hub intermediates. When one chooses $d_{\max} \ge 1$ instead, the search continues deforming non-star descendants for up to $d_{\max}$ auxiliary steps without inserting those transient graphs as vertices of the [`DatabaseGraph`](../reference/generation.md#mqtools.DatabaseGraph). Any non-star branch still unresolved at depth $d_{\max}$ terminates. Whenever a deeper subtraction returns to a single-hub tree within the bound, the search records a directed edge with a composite label (such as `"A3->A2"`) connecting the two star endpoints. This captures multi-step Higgsings that temporarily break the star topology without adding non-star vertices to the saved network. We compare $d_{\max} = 0$ and $d_{\max} = 1$ on $2 E_6^{(1)}$ below.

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

### 3.3 Checkpointing with `process_hb_seeds` & Persisting `DatabaseGraph` Networks

Let us see how fixed-$h$ slices are saved on disk. For a fixed dimension $\dim_{\mathbb{H}}\mathcal{M}_H = h$ of the Higgs branch, [`process_hb_seeds`](../reference/generation.md#mqtools.process_hb_seeds) runs the subtraction search from a seed list and writes all star vertices together with their labeled transitions to `dataquiver_hb<h>.json`. We read the saved graph back with [`load_database_graph`](../reference/generation.md#mqtools.load_database_graph). Whenever a later scan at higher rank only needs to skip previously visited stars, [`load_visited_ids`](../reference/generation.md#mqtools.load_visited_ids) extracts their Weisfeiler--Lehman hashes without instantiating the quiver objects.

Passing the reloaded [`DatabaseGraph`](../reference/generation.md#mqtools.DatabaseGraph) entries into [`QuiverDatabase`](../reference/core.md#mqtools.QuiverDatabase) indexes the discovered stars by hash. One can then compute Coulomb or Higgs series on each record.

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
