# 17. Catalogs, Star Mergers & Parallel Pipelines

Large-scale classification of $3\text{d}\ \mathcal{N}=4$ magnetic [`Quiver`](../reference/quiver.md#mqtools.Quiver) families, including comark-weighted finite Dynkin and balanced affine Dynkin templates, star-shaped Class $\mathcal{S}$ fixtures obtained by gluing $T_\rho[G]$ puncture legs, arbitrary-$n$ connected unitary multigraphs, and multi-worker breadth-first deformation networks, is provided by `mqtools.generation` and `mqtools.generation_worker` (see [API Reference: Catalogs, Star Mergers & Parallel Pipelines](../reference/generation.md)).

---

## 1. Finite, Affine & Quotient Quiver Template Catalogs

`mqtools` provides lazy, sliceable catalog containers for the three template families governing Kraft--Procesi subtractions, Fayet--Iliopoulos deformations, and hyperkähler quotients, where the Coulomb-branch quaternionic dimension of an unframed vs. framed unitary quiver satisfies

$$
\dim_{\mathbb{H}} \mathcal{C}(Q) = \sum_{v \in V_{\text{gauge}}} r_v - \delta_{\text{unframed}} \, . \tag{1}
$$

### 1.1 Comark-Weighted Finite Dynkin Catalogs (`DynkinDiagram` & `dynkin_quivers`)

[`DynkinDiagram`](../reference/generation.md#mqtools.DynkinDiagram) and [`dynkin_quivers`](../reference/generation.md#mqtools.dynkin_quivers) enumerate finite Dynkin quivers ($A_n \dots G_2$) carrying the dual Kac comarks $a_i^\vee$ obtained by deleting the affine root $\alpha_0$ from balanced $\mathfrak{g}^{(1)}$, filtered by `algebra`, `rank_limit`, `min_cb`, `max_cb`, `min_hb`, and `max_hb`, while [`dynkin_quiver`](../reference/core.md#mqtools.dynkin_quiver) constructs individual comark-weighted or `unit_ranks=True` templates.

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

### 1.2 Affine Dynkin & Hyperkähler Quotient Catalogs (`affine_dynkin_quivers` & `quotient_quivers`)

[`AffineDynkinQuivers`](../reference/generation.md#mqtools.AffineDynkinQuivers) ([`affine_dynkin_quivers`](../reference/generation.md#mqtools.affine_dynkin_quivers)) generates minimal and scaled affine Dynkin quivers ($A_n^{(1)} \dots G_2^{(1)}$), whereas [`QuotientQuivers`](../reference/generation.md#mqtools.QuotientQuivers) ([`quotient_quivers`](../reference/generation.md#mqtools.quotient_quivers) and [`quotient_quiver`](../reference/generation.md#mqtools.quotient_quiver)) supplies unitary, classical, and `orthosymplectic=True` hyperkähler quotient leg templates.

```python
import mqtools as mq

aff_e6 = mq.affine_dynkin_quivers(algebra="E6", rank_limit=6)
q_c3 = mq.quotient_quiver("C3", k=1)
os_quots = mq.quotient_quivers(orthosymplectic=True, rank_limit=4)
print(
    f"Affine E6^(1): count={len(aff_e6)}, dim_CB={aff_e6[0].dim_cb}, dim_HB={aff_e6[0].dim_hb}"
)
print(
    f"Unitary C3 quotient (k=1): nodes={len(q_c3.nodes)}, dim_CB={q_c3.dim_cb}"
)
print(f"Orthosymplectic quotients (r<=4): {os_quots.names}")
```

```text
Affine E6^(1): count=1, dim_CB=11, dim_HB=1
Unitary C3 quotient (k=1): nodes=6, dim_CB=20
Orthosymplectic quotients (r<=4): ['SU(2)', 'SU(3)', 'G2', 'SO(7)']
```

---

## 2. Star-Shaped Quiver Mergers & Connected Multigraph Databases

The $3\text{d}$ mirror of a genus-$0$, $k$-punctured Class $\mathcal{S}$ fixture of type $A_{N-1}$ labeled by partitions $\{\rho^{(1)}, \dots, \rho^{(k)}\}$ ($\rho^{(a)} \vdash N$) is a star-shaped [`Quiver`](../reference/quiver.md#mqtools.Quiver) obtained by gluing $k$ linear tails $T_{\rho^{(a)}}[\mathrm{SU}(N)]$ along a gauged central $\mathrm{U}(N)$ node with Gaiotto--Witten excess

$$
e_{\text{center}} = \sum_{a=1}^{k} \bigl(N - \rho_1^{(a)}\bigr) - 2N \, . \tag{2}
$$

![Balanced Star Quiver Mergers E6^(1) and E7^(1)](../assets/images/star_catalogs_and_bfs_pipeline.png)

### 2.1 Gluing $T_\rho[G]$ Legs via `star_quiver` & `TRhoSigmaMerger`

[`star_quiver`](../reference/core.md#mqtools.star_quiver) and [`TRhoSigmaMerger`](../reference/generation.md#mqtools.TRhoSigmaMerger) glue arbitrary unitary or orthosymplectic $T_\rho[G]$ legs (or pre-built framed [`Quiver`](../reference/quiver.md#mqtools.Quiver) tails) along their shared flavor node while recording `generating_partitions` on the resulting star quiver. For $N = 3$ with three maximal punctures $[1^3]$ and $N = 4$ with punctures $([1^4], [1^4], [2^2])$, `(2)` gives $e_{\text{center}} = 0$, reproducing the balanced affine $E_6^{(1)}$ and $E_7^{(1)}$ quivers; on orthosymplectic hubs (`"SO_even"`, `"USp"`, `"SO_odd"`, `"USp_prime"`), `ortho_global_form`, `central_global_form`, and `central_discrete_theta` select the global gauge group and discrete theta angle on the legs and central hub.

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

### 2.2 Enumerating Star & Exceptional Families (`star_quiver_database`, `e7_quiver_database`, `e8_quiver_database`)

[`StarQuiverDatabase`](../reference/generation.md#mqtools.StarQuiverDatabase) ([`star_quiver_database`](../reference/generation.md#mqtools.star_quiver_database)), [`E7QuiverDatabase`](../reference/generation.md#mqtools.E7QuiverDatabase) ([`e7_quiver_database`](../reference/generation.md#mqtools.e7_quiver_database)), and [`E8QuiverDatabase`](../reference/generation.md#mqtools.E8QuiverDatabase) ([`e8_quiver_database`](../reference/generation.md#mqtools.e8_quiver_database)) enumerate all good, non-isomorphic star quivers at fixed central rank $N$ within prescribed Coulomb- and Higgs-branch dimension windows.

```python
import mqtools as mq

star_db = mq.star_quiver_database(N=3, k=3, min_hb=1, max_hb=4)
e7_db = mq.e7_quiver_database(N=4, max_cb=20)
e8_db = mq.e8_quiver_database(N=6, max_cb=30)
print(
    f"StarQuiverDatabase(N=3, k=3, 1<=HB<=4): {len(star_db)} good unique quivers"
)
print(
    f"E7QuiverDatabase(N=4, max_cb=20)      : {len(e7_db)} quivers (dim_CB={e7_db[0].dim_cb})"
)
print(
    f"E8QuiverDatabase(N=6, max_cb=30)      : {len(e8_db)} quivers (dim_CB={e8_db[0].dim_cb})"
)
```

```text
StarQuiverDatabase(N=3, k=3, 1<=HB<=4): 1 good unique quivers
E7QuiverDatabase(N=4, max_cb=20)      : 1 quivers (dim_CB=17)
E8QuiverDatabase(N=6, max_cb=30)      : 1 quivers (dim_CB=29)
```

### 2.3 Arbitrary-$n$ Connected Multigraphs & Framed Unitary Databases (`connected_quiver_database`)

Beyond star topologies, [`generate_connected_multigraphs`](../reference/generation.md#mqtools.generate_connected_multigraphs) and [`ConnectedQuiverDatabase`](../reference/generation.md#mqtools.ConnectedQuiverDatabase) ([`connected_quiver_database`](../reference/generation.md#mqtools.connected_quiver_database)) enumerate non-isomorphic connected edge-weighted multigraphs and Gaiotto--Witten admissible $3\text{d}\ \mathcal{N}=4$ unitary quivers for any vertex count $n \ge 1$ via McKay canonical vertex augmentation and $\mathrm{Aut}(G)$-orbit pruning, removing the $n \le 7$ NetworkX graph-atlas ceiling.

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

Deforming a star-shaped quiver $Q_{\text{star}}$ by a mass or Fayet--Iliopoulos transition often passes through non-star intermediates $Q_1, \dots, Q_{k-1}$ (carrying multiple branching hubs or rebalancing cycles) before re-entering the star-shaped class at step $k \le d_{\max} + 1$ along a composite chain

$$
Q_{\text{star}} \xrightarrow{m_1 T_1} Q_1 \xrightarrow{m_2 T_2} \cdots \xrightarrow{m_k T_k} Q'_{\text{star}} \qquad (1 \le k \le d_{\max} + 1) \, . \tag{3}
$$

### 3.1 Out-of-Core Frontier Spillover with `DiskQueue`

[`DiskQueue`](../reference/generation.md#mqtools.DiskQueue) ([`disk_queue`](../reference/generation.md#mqtools.disk_queue)) maintains two on-disk queue layers (`current` and `next`) so breadth-first quiver explorations can append frontier records via `enqueue`, rotate layers via `swap_layers`, and stream fixed-size worker chunks via `fetch_batch` with bounded RAM usage.

```python
import tempfile
import mqtools as mq

with tempfile.TemporaryDirectory() as tmpdir:
    dq = mq.disk_queue(tmpdir, N=3, hb=1)
    seed = mq.affine_dynkin_quiver("E6", k=1)
    dq.enqueue((seed, 0, None, ""))
    swapped = dq.swap_layers()
    batch = dq.fetch_batch(batch_size=8)
    dq.cleanup()
print(
    f"Swapped={swapped} | fetched={len(batch)} | seed dim_CB={batch[0][0].dim_cb}"
)
```

```text
Swapped=True | fetched=1 | seed dim_CB=11
```

### 3.2 Non-Star Tunneling in `run_bfs_pipeline` (`max_tunnel_depth`)

In [`run_bfs_pipeline`](../reference/generation.md#mqtools.run_bfs_pipeline), setting `max_tunnel_depth=0` discards non-star daughters and keeps only $1$-step star-to-star transitions, whereas `max_tunnel_depth=d_max` ($d_{\max} \ge 1$) continues deforming non-star intermediates up to $d_{\max}$ steps without inserting them into the output [`DatabaseGraph`](../reference/generation.md#mqtools.DatabaseGraph), recording composite star-to-star edges such as `"A3->A2"` whenever a descendant satisfies `is_star_shaped(Q') == True`.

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
print(f"max_tunnel_depth=0 -> stars={len(db_0.nodes)}, edges={len(db_0.edges)}")
print(f"max_tunnel_depth=1 -> stars={len(db_1.nodes)}, edges={len(db_1.edges)}")
print("Recorded edges:", [(d, m) for _, _, d, m in db_1.transitions()])
```

```text
max_tunnel_depth=0 -> stars=2, edges=1
max_tunnel_depth=1 -> stars=3, edges=2
Recorded edges: [('D4', 3), ('A3->A2', 1), ('A3->A3', 1)]
```

### 3.3 Inspecting & Persisting `DatabaseGraph` Transition Networks

The [`DatabaseGraph`](../reference/generation.md#mqtools.DatabaseGraph) returned by [`run_bfs_pipeline`](../reference/generation.md#mqtools.run_bfs_pipeline) formats Weisfeiler--Lehman quiver IDs, moduli-space dimensions, and transition multiplicities via `.summary()`, and round-trips to node-link JSON via [`save_database_graph`](../reference/generation.md#mqtools.save_database_graph), [`load_database_graph`](../reference/generation.md#mqtools.load_database_graph), and [`load_visited_ids`](../reference/generation.md#mqtools.load_visited_ids).

```python
from pathlib import Path
import tempfile
import mqtools as mq

seeds = [mq.affine_dynkin_quiver("E6", k=2)]
with tempfile.TemporaryDirectory() as tmpdir:
    bfs_json = Path(tmpdir) / "e6_bfs.json"
    db_1 = mq.run_bfs_pipeline(
        seeds, workers=1, directory=tmpdir, rank_limit=4, max_tunnel_depth=1
    )
    mq.save_database_graph(db_1, str(bfs_json))
    reloaded = mq.load_database_graph(bfs_json)
    visited = mq.load_visited_ids(str(bfs_json))
print(reloaded.summary())
print("Visited star IDs:", len(visited))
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
Visited star IDs: 3
```
