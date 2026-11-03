# 17. Catalogs, Star Mergers & Parallel Pipelines

Large-scale classification of $3\text{d}\ \mathcal{N}=4$ magnetic quivers—such as enumerating balanced Dynkin and affine Dynkin families, gluing $T_\rho[\mathrm{SU}(N)]$ puncture legs onto a central node to form star-shaped Class $\mathcal{S}$ quivers, or expanding multi-thousand-node deformation networks—is handled by `mqtools.generation` and `mqtools.generation_worker`.

---

## 1. Finite, Affine & Quotient Quiver Template Catalogs

`mqtools` provides lazy, filterable catalog classes for the three canonical subtraction/deformation template families:

- [`DynkinDiagram`](../reference/generation.md#mqtools.DynkinDiagram) / [`mqtools.dynkin_quivers`](../reference/generation.md#mqtools.dynkin_quivers): Balanced finite Dynkin quivers ($A_n \dots G_2$) filtered by `rank_limit`, `min_cb`/`max_cb`, `min_hb`/`max_hb`, and `algebra`.
- [`AffineDynkinQuivers`](../reference/generation.md#mqtools.AffineDynkinQuivers) / [`mqtools.affine_dynkin_quivers`](../reference/generation.md#mqtools.affine_dynkin_quivers): Minimal and higher-multiplicity affine Dynkin quivers ($A_n^{(1)} \dots G_2^{(1)}$).
- [`QuotientQuivers`](../reference/generation.md#mqtools.QuotientQuivers) / [`mqtools.quotient_quivers`](../reference/generation.md#mqtools.quotient_quivers) and [`mqtools.quotient_quiver`](../reference/generation.md#mqtools.quotient_quiver): Unitary, classical, and orthosymplectic hyper-Kähler quotient leg templates.

```python
import tempfile
import mqtools

fin_a = mqtools.dynkin_quivers(algebra="A", rank_limit=3, min_cb=2, max_cb=4)
print(f"Finite A-type balanced quivers: {len(fin_a)}")
aff_e6 = mqtools.affine_dynkin_quivers(algebra="E6", rank_limit=6)
print(f"Affine E6^(1) quivers (rank_limit=6): {len(aff_e6)}, first dim_CB={aff_e6[0].dim_cb}")
q_c3 = mqtools.quotient_quiver("C3", k=1)
print(f"Unitary C3 quotient quiver (k=1): nodes={len(q_c3.nodes)}, dim_CB={q_c3.dim_cb}")
```

```text
Finite A-type balanced quivers: 1
Affine E6^(1) quivers (rank_limit=6): 1, first dim_CB=11
Unitary C3 quotient quiver (k=1): nodes=6, dim_CB=20
```

---

## 2. Star-Shaped Quiver Mergers & Class $\mathcal{S}$ Databases

The $3\text{d}$ mirror of a genus-$0$, $k$-punctured Class $\mathcal{S}$ fixture of type $A_{N-1}$ with puncture partitions $\{\rho^{(1)}, \dots, \rho^{(k)}\}$ ($\rho^{(a)} \vdash N$) is a star-shaped quiver obtained by gluing $k$ linear legs $T_{\rho^{(a)}}[\mathrm{SU}(N)]$ along their common $[\mathrm{U}(N)]$ flavor node and gauging the central $\mathrm{U}(N)$ node. [`TRhoSigmaMerger`](../reference/generation.md#mqtools.TRhoSigmaMerger) and [`mqtools.star_quiver`](../reference/core.md#mqtools.star_quiver) perform this gluing for arbitrary unitary or orthosymplectic legs, while [`StarQuiverDatabase`](../reference/generation.md#mqtools.StarQuiverDatabase) ([`mqtools.star_quiver_database`](../reference/generation.md#mqtools.star_quiver_database)), [`E7QuiverDatabase`](../reference/generation.md#mqtools.E7QuiverDatabase) ([`mqtools.e7_quiver_database`](../reference/generation.md#mqtools.e7_quiver_database)), and [`E8QuiverDatabase`](../reference/generation.md#mqtools.E8QuiverDatabase) ([`mqtools.e8_quiver_database`](../reference/generation.md#mqtools.e8_quiver_database)) enumerate all good, non-isomorphic star quivers within target moduli-space dimension bounds:

```python
q_star = mqtools.star_quiver([[1, 1, 1], [1, 1, 1], [1, 1, 1]])
print(f"Merged SU(3) 3-legged star quiver: nodes={len(q_star.nodes)}, dim_CB={q_star.dim_cb}, dim_HB={q_star.dim_hb}")
star_db = mqtools.star_quiver_database(N=3, k=3, min_hb=1, max_hb=4)
print(f"StarQuiverDatabase(N=3, k=3, 1<=HB<=4): {len(star_db)} good unique quivers")
e7_db = mqtools.e7_quiver_database(N=4, max_cb=20)
print(f"E7QuiverDatabase(N=4, max_cb=20): {len(e7_db)} quivers")
```

```text
Merged SU(3) 3-legged star quiver: nodes=7, dim_CB=11, dim_HB=1
StarQuiverDatabase(N=3, k=3, 1<=HB<=4): 1 good unique quivers
E7QuiverDatabase(N=4, max_cb=20): 1 quivers
```

![StarQuiverDatabase and Minimal E6^(1) Quivers](../assets/images/star_catalogs_and_bfs_pipeline.png)

---

## 3. Out-of-Core Disk Queues & Parallel BFS Deformation Pipelines

When exploring large deformation landscapes across many seed quivers, [`DiskQueue`](../reference/generation.md#mqtools.DiskQueue) ([`mqtools.disk_queue`](../reference/generation.md#mqtools.disk_queue)) spills frontier batches to disk while [`mqtools.run_bfs_pipeline`](../reference/generation.md#mqtools.run_bfs_pipeline) orchestrates parallel breadth-first deformation expansion across worker processes, returning a persistent [`DatabaseGraph`](../reference/generation.md#mqtools.DatabaseGraph) that can be saved and reloaded via [`mqtools.save_database_graph`](../reference/generation.md#mqtools.save_database_graph) and [`mqtools.load_database_graph`](../reference/generation.md#mqtools.load_database_graph):

```python
with tempfile.TemporaryDirectory() as tmpdir:
    seeds = [mqtools.affine_dynkin_quiver("E6", k=2)]
    db_graph = mqtools.run_bfs_pipeline(
        seeds,
        workers=1,
        directory=tmpdir,
        rank_limit=4,
    )
    print(f"DatabaseGraph nodes: {len(db_graph.nodes)}, edges: {len(db_graph.edges)}")
```

```text
DatabaseGraph nodes: 6, edges: 6
```
