# 17. Catalogs, Star Mergers & Parallel Pipelines

Large-scale classification of $3\text{d}\ \mathcal{N}=4$ magnetic [`Quiver`](../reference/quiver.md#mqtools.Quiver) families—covering comark-weighted and unit-rank finite Dynkin templates, balanced affine Dynkin and hyperkähler quotient catalogs, Class-$\mathcal{S}$ star mergers together with general star-shaped quivers, McKay connected multigraph databases, and disk-backed breadth-first deformation networks—is provided by `mqtools.generation` and `mqtools.generation_worker` (see [API Reference: Catalogs, Star Mergers & Parallel Pipelines](../reference/generation.md)).

---

## 1. Finite, Affine & Quotient Quiver Template Catalogs

`mqtools` provides lazy, sliceable catalog containers for the three template families governing Kraft--Procesi subtractions, Fayet--Iliopoulos deformations, and hyperkähler leg quotients, where the Coulomb-branch quaternionic dimension of an unframed vs. framed unitary quiver satisfies

$$
\dim_{\mathbb{H}} \mathcal{C}(Q) = \sum_{v \in V_{\text{gauge}}} r_v - \delta_{\text{unframed}} \, . \tag{1}
$$

### 1.1 Comark-Weighted Finite Dynkin Catalogs & Unit-Rank Templates (`DynkinDiagram` & `dynkin_quivers`)

[`DynkinDiagram`](../reference/generation.md#mqtools.DynkinDiagram) and [`dynkin_quivers`](../reference/generation.md#mqtools.dynkin_quivers) enumerate finite Dynkin quivers ($A_n \dots G_2$) carrying the dual Kac comarks $a_i^\vee$ obtained by deleting the affine root $\alpha_0$ from balanced $\mathfrak{g}^{(1)}$, filtered by `algebra`, `rank_limit`, `min_cb`, `max_cb`, `min_hb`, and `max_hb` modulo Weisfeiler--Lehman isomorphism, while [`dynkin_quiver`](../reference/core.md#mqtools.dynkin_quiver) constructs individual comark-weighted or `unit_ranks=True` templates.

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

[`AffineDynkinQuivers`](../reference/generation.md#mqtools.AffineDynkinQuivers) ([`affine_dynkin_quivers`](../reference/generation.md#mqtools.affine_dynkin_quivers)) generates minimal and scaled untwisted affine Dynkin quivers ($A_n^{(1)} \dots G_2^{(1)}$), whereas [`QuotientQuivers`](../reference/generation.md#mqtools.QuotientQuivers) ([`quotient_quivers`](../reference/generation.md#mqtools.quotient_quivers) and [`quotient_quiver`](../reference/generation.md#mqtools.quotient_quiver)) supplies palindromic unitary $\mathrm{SU}(n)$, classical $\mathrm{USp}(2n)$ / $\mathrm{SO}(m)$, and `orthosymplectic=True` quotient chains. Because non-Lagrangian non-simply-laced affine templates such as $F_4^{(1)}$ and $G_2^{(1)}$ have no quiver-computable Higgs branch (`dim_hb` is `None`), [`mute_warnings`](../reference/core.md#mqtools.mute_warnings) records mixed catalog tables without diagnostic noise.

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

The $3\text{d}$ mirror of a genus-$0$, $k$-punctured Class-$\mathcal{S}$ fixture of type $A_{N-1}$ labeled by partitions $\{\rho^{(1)}, \dots, \rho^{(k)}\}$ ($\rho^{(a)} \vdash N$) is a star-shaped [`Quiver`](../reference/quiver.md#mqtools.Quiver) obtained by gluing $k$ linear tails $T_{\rho^{(a)}}[\mathrm{SU}(N)]$ at a central $\mathrm{U}(N)$ gauge node with Gaiotto--Witten excess

$$
e_{\text{center}} = \sum_{a=1}^{k} \bigl(N - \rho_1^{(a)}\bigr) - 2N \, . \tag{2}
$$

![Unitary Class-S, Orthosymplectic Class-S, and Non-Class-S Framed Star Quivers](../assets/images/star_catalogs_and_bfs_pipeline.png)

### 2.1 Gluing $T_\rho[G]$ Legs via `star_quiver` & `TRhoSigmaMerger`

[`star_quiver`](../reference/core.md#mqtools.star_quiver) and [`TRhoSigmaMerger`](../reference/generation.md#mqtools.TRhoSigmaMerger) glue unitary or Chacaltana--Distler orthosymplectic $T_\rho[G]$ legs (or pre-built framed [`Quiver`](../reference/quiver.md#mqtools.Quiver) tails) at their shared flavor symmetry while recording `generating_partitions` on the merged star quiver. For $N = 3$ with three maximal punctures $[1^3]$ and $N = 4$ with punctures $([1^4], [1^4], [2^2])$, `(2)` gives $e_{\text{center}} = 0$, reproducing the balanced affine $E_6^{(1)}$ and $E_7^{(1)}$ quivers; on orthosymplectic hubs (`"SO_even"`, `"USp"`, `"SO_odd"`, `"USp_prime"`), `ortho_global_form`, `central_global_form`, and `central_discrete_theta` select the global gauge group and discrete theta angle on the legs and central node.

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

Graph-theoretically, [`is_star_shaped`](../reference/core.md#mqtools.is_star_shaped) tests whether a quiver is a connected simply-laced tree with a single central branching vertex, and [`get_legs_lengths`](../reference/core.md#mqtools.get_legs_lengths) counts the vertices along each branch regardless of whether they are gauge or flavor. In an unframed `"Good"` unitary leg $\mathrm{U}(N_0) - \mathrm{U}(N_1) - \cdots - \mathrm{U}(N_m)$, the balance condition $2 N_j \le N_{j-1} + N_{j+1}$ enforces outward rank convexity $N_0 - N_1 \ge N_1 - N_2 \ge \cdots \ge N_m \ge 1$, so [`get_generating_partitions`](../reference/core.md#mqtools.get_generating_partitions) inverts every unframed Class-$\mathcal{S}$ branch into an integer partition $\rho^{(a)} \vdash N_0$ whether built from partitions via [`star_quiver`](../reference/core.md#mqtools.star_quiver) or from explicit node ranks via [`Quiver.star`](../reference/quiver.md#mqtools.Quiver.star). Outside unframed Class $\mathcal{S}$, [`Quiver.star`](../reference/quiver.md#mqtools.Quiver.star) also constructs framed star quivers `(center, legs)` whose branches combine gauge and flavor nodes (arising either from $T_\rho^\sigma$ legs with non-trivial $\sigma$ or from arbitrary flavor framing not associated with any partition).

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

[`StarQuiverDatabase`](../reference/generation.md#mqtools.StarQuiverDatabase) ([`star_quiver_database`](../reference/generation.md#mqtools.star_quiver_database)), [`E7QuiverDatabase`](../reference/generation.md#mqtools.E7QuiverDatabase) ([`e7_quiver_database`](../reference/generation.md#mqtools.e7_quiver_database)), and [`E8QuiverDatabase`](../reference/generation.md#mqtools.E8QuiverDatabase) ([`e8_quiver_database`](../reference/generation.md#mqtools.e8_quiver_database)) enumerate all good, non-scaled-affine star quivers at fixed central dimension $N$ within prescribed Coulomb- and Higgs-branch bounds, pruning Lusztig--Spaltenstein collapses and iterating over merged `Quiver` instances (`as_quivers=True`) or raw partition tuples (`as_quivers=False`).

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

Beyond star topologies, [`generate_connected_multigraphs`](../reference/generation.md#mqtools.generate_connected_multigraphs) and [`ConnectedQuiverDatabase`](../reference/generation.md#mqtools.ConnectedQuiverDatabase) ([`connected_quiver_database`](../reference/generation.md#mqtools.connected_quiver_database)) enumerate pairwise non-isomorphic connected edge-weighted multigraphs and Gaiotto--Witten good $3\text{d}\ \mathcal{N}=4$ unitary quivers for any vertex count $n \ge 1$ via McKay canonical vertex augmentation and $\mathrm{Aut}(G)$-orbit pruning, removing the $n \le 7$ NetworkX graph-atlas ceiling.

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

## 3. Out-of-Core Disk Queues, Non-Star Tunneling & Parallel BFS Pipelines

Deforming a star-shaped quiver $Q_{\text{star}}$ by a Kraft--Procesi or Fayet--Iliopoulos subtraction often passes through non-star intermediates $Q_1, \dots, Q_{k-1}$ (carrying two or more branching hubs or rebalancing bridges) before re-entering the star-shaped class at step $k \le d_{\max} + 1$ along a composite chain

$$
Q_{\text{star}} \xrightarrow{m_1 T_1} Q_1 \xrightarrow{m_2 T_2} \cdots \xrightarrow{m_k T_k} Q'_{\text{star}} \qquad (1 \le k \le d_{\max} + 1) \, . \tag{3}
$$

### 3.1 Canonical Weisfeiler--Lehman Hashing & Out-of-Core `DiskQueue`

[`get_quiver_id`](../reference/core.md#mqtools.get_quiver_id) computes a canonical Weisfeiler--Lehman hash that ignores transient `is_rebalancing` markers by default, while [`DiskQueue`](../reference/generation.md#mqtools.DiskQueue) ([`disk_queue`](../reference/generation.md#mqtools.disk_queue)) maintains two on-disk queue layers (`current` and `next`) so breadth-first quiver explorations append frontier records via `enqueue`, rotate layers via `swap_layers`, and stream fixed-size worker chunks via `fetch_batch` with bounded RAM usage.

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

In [`run_bfs_pipeline`](../reference/generation.md#mqtools.run_bfs_pipeline), setting `max_tunnel_depth=0` discards non-star daughters and keeps only $1$-step star-to-star transitions, whereas `max_tunnel_depth=d_max` ($d_{\max} \ge 1$) continues deforming non-star intermediates (`is_star_shaped(Q_1) == False`) up to $d_{\max}$ steps without inserting them into the output [`DatabaseGraph`](../reference/generation.md#mqtools.DatabaseGraph), recording composite star-to-star edges such as `"A3->A2"` or `"D5->D4"` whenever a descendant returns to the star-shaped class.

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

At fixed Higgs-branch dimension $\dim_{\mathbb{H}}\mathcal{M}_H = h$, [`process_hb_seeds`](../reference/generation.md#mqtools.process_hb_seeds) expands seed lists and writes an atomic node-link JSON checkpoint `dataquiver_hb{h}.json`. [`DatabaseGraph`](../reference/generation.md#mqtools.DatabaseGraph) round-trips via [`save_database_graph`](../reference/generation.md#mqtools.save_database_graph), [`load_database_graph`](../reference/generation.md#mqtools.load_database_graph), and [`load_visited_ids`](../reference/generation.md#mqtools.load_visited_ids), and wrapping `.quivers()` in [`QuiverRecord`](../reference/core.md#mqtools.QuiverRecord) entries converts any transition network into an indexed [`QuiverDatabase`](../reference/core.md#mqtools.QuiverDatabase).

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
