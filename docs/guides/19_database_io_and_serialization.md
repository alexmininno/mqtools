# 19. `.mqdb` Archives & `QuiverDatabase` Catalogs

In this guide, we show how `mqtools.io` writes and reads [`Quiver`](../reference/quiver.md#mqtools.Quiver) theories together with their [`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult) expansions and Lie-algebraic data in `.mqdb` archives (see [Tutorial 19](https://github.com/alexmininno/mqtools/blob/main/tutorials/19_database_io_and_serialization.py)). We then build [`QuiverDatabase`](../reference/core.md#mqtools.QuiverDatabase) catalogs pairing magnetic quivers with moduli-space invariants and arXiv references.

---

## 1. Stored `hs_kwargs` Options & the `.mqdb` Archive Format

Let us first describe how quivers are stored on disk. In `mqtools.io`, each `.mqdb` file stores gzip-compressed JSON that reconstructs every quiver $Q$ (including edge multiplicities, gauge or flavor groups, and `hs_kwargs`) from its algebraic data without running Python code. Rational coefficients stay symbolic without numerical rounding, while half-integer powers of $t$ remain independent of the Python version. Every [`Quiver`](../reference/quiver.md#mqtools.Quiver) (and [`CoreQuiver`](../reference/core.md#mqtools.CoreQuiver)) also carries an `hs_kwargs` dictionary of default options for Hilbert series, where one can fix refinement settings, `half_integer` fluxes, or wreathing subgroups once. Any keyword passed when computing a series overrides the stored entry of the same name without modifying $Q$.

### 1.1 Default `hs_kwargs` Options & Keyword Overrides

On $\mathrm{SQED}(2) = \mathrm{U}(1) - [\mathrm{U}(2)]$, setting `hs_kwargs={"refined": True}` activates topological and flavor fugacities in [`hilbert_series`](../reference/hilbert_series.md#mqtools.hilbert_series) on both the Coulomb and Higgs branches. Passing `refined=False` overrides that stored option for a single call.

```python
import mqtools as mq

q_sqed = mq.Quiver(["U(1)", "[U(2)]"], [(0, 1, 1)], hs_kwargs={"refined": True})
cb_ref, hb_ref = q_sqed.hilbert_series(branch="both", order=2)
cb_unref = q_sqed.coulomb_hs(order=2, refined=False)
print("Refined Coulomb HS:", cb_ref)
print("Refined Higgs HS  :", hb_ref)
print("Unrefined override:", cb_unref)
```

```text
Refined Coulomb HS: 1 + (z0 + 1 + 1/z0)*t + (z0**2 + z0 + 1 + 1/z0 + z0**(-2))*t**2
Refined Higgs HS  : 1 + (yf1_1**2 + 1 + yf1_1**(-2))*t + (yf1_1**4 + yf1_1**2 + 1 + yf1_1**(-2) + yf1_1**(-4))*t**2
Unrefined override: 1 + 3*t + 5*t**2
```

### 1.2 Saving & Reloading Wreathed `hs_kwargs` in `.mqdb` Archives

Writing a quiver to disk with `q.save(...)` and reading it back with [`load`](../reference/core.md#mqtools.load) preserves `hs_kwargs` inside the `.mqdb` file. Wreathed computations on the reloaded quiver therefore inherit the subgroup `"S2"` without repeating it.

```python
import mqtools as mq

q_wr = mq.Quiver(
    ["U(1)", "[U(1)]", "[U(1)]"],
    [(0, 1, 1), (0, 2, 1)],
    hs_kwargs={"group": "S2"},
)
q_wr.save("q_wreathed.mqdb")
q_loaded = mq.load("q_wreathed.mqdb")
print("Restored hs_kwargs:", q_loaded.hs_kwargs)
print("Wreathed Higgs HS :", q_loaded.wreathed_hs(branch="higgs", order=3))
```

```text
Restored hs_kwargs: {'group': 'S2'}
Wreathed Higgs HS : 1 + t + 3*t**2 + 3*t**3
```

---

## 2. Saving and Loading `mqtools` Objects

[`save`](../reference/core.md#mqtools.save) and [`load`](../reference/core.md#mqtools.load) (together with [`read_mqdb`](../reference/core.md#mqtools.read_mqdb)) write and restore all $44$ data and catalog classes in `mqtools` (listed in the table below), including multi-cone `QuiverUnion` moduli spaces, Bala--Carter nilpotent-orbit tables and `OrbitHasseDiagram` stratifications, Kac automorphisms with Stiefel--Whitney lifting obstructions, and Hasse or RG-flow diagrams, as well as SymPy matrices and NumPy arrays.

| Module Family | Supported `mqtools` Classes |
| :--- | :--- |
| Quivers & Series | `Quiver`, `CoreQuiver`, `QuiverUnion`, `SubQuiver`, `QuiverNode`, `EdgeList`, `SeriesResult`, `PolySeries`, `ResPoly` |
| Diagrams & Subtractions | `BaseDiagram`, `HasseDiagram`, `DeformerDiagram`, `OrbitHasseDiagram`, `DatabaseGraph`, `SubtractionMatch`, `SubtractionMatchList`, `DecayTransition`, `PolymerizationLeg`, `SymmetryGroup`, `SubgroupList` |
| Lie Algebras & Groups | `RootSpace`, `HighestWeight`, `Representation`, `RepresentationList`, `RepSum`, `AlgebraMatch`, `NilpotentOrbit`, `NilpotentOrbitList`, `LieGroupCenter`, `GlobalLieGroup`, `KacAutomorphism`, `AffineDiagramHomomorphism`, `LiftingObstruction` |
| Catalogs & Databases | `DynkinDiagram`, `AffineDynkinQuivers`, `ElementarySliceQuivers`, `OrthosymplecticSliceQuivers`, `QuotientQuivers`, `ConnectedQuiverDatabase`, `StarQuiverDatabase`, `E7QuiverDatabase`, `E8QuiverDatabase`, `QuiverRecord`, `QuiverDatabase` |

In a single `.mqdb` file, a Python dictionary can group a [`Quiver`](../reference/quiver.md#mqtools.Quiver) and its character-decomposed [`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult) together with the [`identify_algebra`](../reference/lie_algebras.md#mqtools.identify_algebra) result and the [`HasseDiagram`](../reference/diagrams.md#mqtools.HasseDiagram) of the Coulomb branch. Cached decompositions into highest-weight representations survive on reload.

```python
import mqtools as mq

q_tsu3 = mq.t_su(3)
hs_ref = q_tsu3.coulomb_hs(order=2, refined=True)
bundle = {
    "quiver": q_tsu3,
    "hs_decomposed": hs_ref.decompose("A2", max_order=2),
    "algebra_match": mq.identify_algebra(hs_ref),
    "hasse_diagram": mq.hasse_diagram(q_tsu3),
}
mq.save(bundle, "tsu3_bundle.mqdb")
loaded = mq.load("tsu3_bundle.mqdb")
print(
    "Quiver & algebra :",
    str(loaded["quiver"]).splitlines()[0],
    "|",
    loaded["algebra_match"].algebra,
)
print("Hasse leaves     :", len(loaded["hasse_diagram"].nodes))
print("A2 decomposition :", loaded["hs_decomposed"].decompositions)
```

```text
Quiver & algebra : (1) - (2) - [U(3)] | A2
Hasse leaves     : 3
A2 decomposition : {0: 1*(0, 0), 1: 1*(1, 1), 2: 1*(2, 2) + 1*(1, 1)}
```

Let us check `.mqdb` persistence for the classes added in Section 2. Saving a quiver with `{dec=...}` vertex tags, a [`QuiverUnion`](../reference/core.md#mqtools.QuiverUnion), or an [`OrbitHasseDiagram`](../reference/nilpotent_orbits.md#mqtools.OrbitHasseDiagram) writes cone intersections and transverse slice labels into the archive, so `mq.load` restores them without recomputing any diagram.

```python
from pathlib import Path
import tempfile
import mqtools as mq

with tempfile.TemporaryDirectory() as tmpdir:
    archive = Path(tmpdir) / "decorated_union_orbits.mqdb"
    payload = {
        "dec_quiver": mq.Quiver("(1){dec=a} - (2) - (1){dec=a}"),
        "union": mq.quotient_subtract(mq.affine_dynkin_quiver("D4"), "SU(2)"),
        "orbits": mq.nilpotent_orbit_hasse_diagram("G2"),
    }
    mq.save(payload, archive)
    restored = mq.load(archive)
print("Restored decorations :", restored["dec_quiver"].decorations)
print(
    f"Restored QuiverUnion : {restored['union'].n_cones} cones, "
    f"dim_CB={restored['union'].dim_cb}"
)
print("Restored G2 orbit DAG:", restored["orbits"].edges)
```

```text
Restored decorations : {0: 'a', 2: 'a'}
Restored QuiverUnion : 3 cones, dim_CB=2
Restored G2 orbit DAG: [('G2', 'G2(a1)', 'G2'), ('G2(a1)', '~A1', 'A1'), ('~A1', 'A1', 'm'), ('A1', '0', 'g2')]
```

---

## 3. `QuiverRecord` & `QuiverDatabase` Catalogs

Inside a [`QuiverDatabase`](../reference/core.md#mqtools.QuiverDatabase), each [`QuiverRecord`](../reference/core.md#mqtools.QuiverRecord) pairs a [`Quiver`](../reference/quiver.md#mqtools.Quiver) with its Hilbert series or Hasse diagram, while also storing plethystic logarithms and HWG expansions together with symmetry labels and arXiv references.

### 3.1 Building a `QuiverDatabase` & `.summary()`

We populate a catalog with `QuiverDatabase.add`, combining $T[\mathrm{SU}(3)]$ with $D_4^{(1)}$ wreathed by $S_3$ and $\mathrm{SO}(4) - [\mathrm{USp}(4)]$ carrying `half_integer=True` magnetic fluxes. Printing `db.summary()` displays an indexed table of record identifiers and truncation orders.

```python
import mqtools as mq

db = mq.QuiverDatabase(metadata={"title": "3d N=4 Multi-Branch Catalog"})
q_tsu3 = mq.t_su(3)
db.add(
    q_tsu3,
    id="tsu3",
    label="T[SU(3)]",
    coulomb_hs=q_tsu3.coulomb_hs(3),
    order=3,
)
q_d4 = mq.affine_dynkin_quiver("D4")
q_d4.hs_kwargs = {"group": "S3"}
w_d4 = q_d4.wreathed_hs(3)
db.add(q_d4, id="d4_s3", label="D4^(1) / S3", wreathed_hs=w_d4, order=3)
q_os = mq.Quiver("SO(4)-[USp(4)]", hs_kwargs={"half_integer": True})
hs_os = q_os.coulomb_hs(2, warn=False)
db.add(q_os, id="so4_usp4", label="SO(4)-[USp(4)]", coulomb_hs=hs_os, order=2)
print(db.summary())
```

```text
QuiverDatabase (3 records)
--------------------------------------------------------------------------------
   #  ID                                Label                       Order  Status
--------------------------------------------------------------------------------
   0  tsu3                              T[SU(3)]                        3  OK    
   1  d4_s3                             D4^(1) / S3                     3  OK    
   2  so4_usp4                          SO(4)-[USp(4)]                  2  OK
```

### 3.2 Indexing, Vertex-Algebra Filtering & Removing Isomorphic Duplicates

Two distinct brane or Class $\mathcal{S}$ constructions often lead to isomorphic magnetic quivers. Since `db.unique(by="quiver")` compares both the Weisfeiler--Lehman graph class and the options stored in `hs_kwargs`, integer and half-integer flux prescriptions on $\mathrm{SO}(4) - [\mathrm{USp}(4)]$ remain separate records, whereas entries sharing both an isomorphic graph and identical series options merge into one representative whose `metadata["occurrences"]` list collects all original identifiers and arXiv references. Records can be retrieved either by integer position or by string identifier, after which `compute_hs` recomputes missing or higher-order branch series on demand. In addition, `db.filter(algebra=...)` selects entries by the gauge or flavor algebra on their vertices.

Passing `keep_benchmark_info=True` to [`load`](../reference/core.md#mqtools.load) preserves internal timing records that are otherwise omitted when reading a catalog from disk.

```python
import mqtools as mq

db = mq.QuiverDatabase()
q1 = mq.Quiver("SO(4)-[USp(4)]", hs_kwargs={"half_integer": False})
q2 = mq.Quiver("SO(4)-[USp(4)]", hs_kwargs={"half_integer": True})
db.add(mq.t_su(3), id="tsu3", arxiv="1106.4030", algebra="A2", category="nilpotent_orbit")
db.add(q1, id="so4_int", algebra="SO")
db.add(q2, id="so4_spin", algebra="SO")
db.add(mq.t_su(3), id="tsu3_dup", arxiv="1309.2657", algebra="A2", category="nilpotent_orbit")
dedup = db.unique(by="quiver")
print("Recomputed T[SU(3)] HB:", db["tsu3"].compute_hs(order=2, branch="higgs"))
print("Unique by quiver+kw   :", dedup.ids())
print("Collapsed occurrences :", dedup["tsu3"].metadata["occurrences"])
```

```text
Recomputed T[SU(3)] HB: 1 + 8*t + 35*t**2
Unique by quiver+kw   : ['tsu3', 'so4_int', 'so4_spin']
Collapsed occurrences : [{'id': 'tsu3', 'arxiv': '1106.4030', 'paper': {'arxiv': '1106.4030'}}, {'id': 'tsu3_dup', 'arxiv': '1309.2657', 'paper': {'arxiv': '1309.2657'}}]
```

### 3.3 Format Conversion, `.json.gz` Archives & `to_dataframe()`

For inspection outside Python, [`convert_database`](../reference/core.md#mqtools.convert_database) converts catalogs between compressed JSON and CSV tables while preserving cached Hilbert series. [`read_json`](../reference/core.md#mqtools.read_json) and [`read_csv`](../reference/core.md#mqtools.read_csv) restore the `QuiverRecord` entries on reload. When Pandas is installed, [`db.to_dataframe()`](../reference/core.md#mqtools.QuiverDatabase.to_dataframe) formats the catalog as a DataFrame.

```python
import importlib.util
import mqtools as mq

db = mq.QuiverDatabase()
q_tsu3 = mq.t_su(3)
db.add(q_tsu3, id="tsu3", coulomb_hs=q_tsu3.coulomb_hs(3), order=3)
mq.save(db, "catalog.json.gz")
mq.convert_database("catalog.json.gz", "catalog.csv")
db_csv = mq.read_csv("catalog.csv")
row_cnt = (
    len(db.to_dataframe())
    if importlib.util.find_spec("pandas")
    else len(db.to_records())
)
print("CSV IDs & rows     :", db_csv.ids(), "| rows:", row_cnt)
print("Restored Coulomb HS:", db_csv["tsu3"].coulomb_hs)
```

```text
CSV IDs & rows     : ['tsu3'] | rows: 1
Restored Coulomb HS: 1 + 8*t + 35*t**2 + 111*t**3
```

---

## 4. Building Custom Catalogs & Importing External JSON

Catalogs from [`connected_quiver_database`](../reference/generation.md#mqtools.connected_quiver_database) or [`star_quiver_database`](../reference/generation.md#mqtools.star_quiver_database), as well as external JSON dictionaries, can be assembled into `.mqdb` archives in a few lines.

### 4.1 Connected Multigraph & Framed Unitary Catalogs

Let us first build a catalog of `Good` four-node quivers of unitary nodes from [`connected_quiver_database`](../reference/generation.md#mqtools.connected_quiver_database) with flavor framing under $\dim_{\mathbb{H}}\mathcal{M}_C \le 2$ and $\dim_{\mathbb{H}}\mathcal{M}_H \le 2$. For each quiver, we compute the series on the Higgs branch together with the refined series on the Coulomb branch up to $t^2$, extract the global symmetry algebra from the $\Delta = 1$ character with [`identify_algebra`](../reference/lie_algebras.md#mqtools.identify_algebra), and form the highest-weight generating function through `.to_hwg(...)`. Reloading `connected.mqdb` restores every stored series and HWG.

```python
import mqtools as mq

conn_src = mq.connected_quiver_database(
    n_nodes=4,
    max_rank=2,
    max_edges=1,
    with_flavors=True,
    canonical_flavors=True,
    max_cb=2,
    max_hb=2,
)
conn_db = mq.QuiverDatabase(metadata={"title": "Connected 4-Vertex Catalog"})
for idx, q in enumerate(conn_src):
    cb_r = q.coulomb_hs(order=2, refined=True)
    cb_u = cb_r.unrefine()
    alg = mq.identify_algebra(cb_r).algebra
    conn_db.add(
        q,
        id=f"conn4_{idx}",
        coulomb_hs=cb_u,
        higgs_hs=q.higgs_hs(order=2),
        hs_refined=cb_r,
        pl=mq.pl(cb_u, order=2),
        hwg=cb_r.to_hwg(alg) if alg else None,
        algebra=alg,
        order=2,
    )
conn_db.save("connected.mqdb")
reloaded = mq.load("connected.mqdb")
for r in reloaded:
    print(f"{r.id}: alg={r.algebra} | CB={r.coulomb_hs} | HWG={r.hwg}")
```

```text
conn4_0: alg=A2 | CB=1 + 8*t + 27*t**2 | HWG=1 + m1_1*m1_2*t + m1_1**2*m1_2**2*t**2
conn4_1: alg=A1 + U1 | CB=1 + 4*t + 4*t**(3/2) + 9*t**2 | HWG=1 + (m1_1**2 + 1)*t + (m1_1*q1 + m1_1/q1)*t**(3/2) + (m1_1**4 + m1_1**2 + 1)*t**2
```

### 4.2 Class $\mathcal{S}$, Framed & Wreathed Star Catalogs

We next combine Class $\mathcal{S}$ stars without framing from [`star_quiver_database`](../reference/generation.md#mqtools.star_quiver_database) and a framed star built with [`Quiver.star`](../reference/quiver.md#mqtools.Quiver.star) in one catalog. Iterating over non-trivial diagram automorphisms $\Gamma \subseteq \mathrm{Aut}(Q)$ from [`q.get_subgroups()`](../reference/quiver.md#mqtools.Quiver.get_subgroups) computes each wreathed series and stores `{"group": sg.name}` in `hs_kwargs` on a copy of the quiver. Every wreathed entry then reloads with its subgroup attached.

```python
import mqtools as mq

star_db = mq.QuiverDatabase(metadata={"title": "Star & Wreathed Catalog"})
seen_sg: set[str] = {"1"}
for idx, q_s in enumerate(mq.star_quiver_database(N=3, k=3, min_hb=1, max_hb=3)):
    cb_s, hb_s = q_s.hilbert_series(branch="both", order=2)
    star_db.add(q_s, id=f"class_s_{idx}", coulomb_hs=cb_s, higgs_hs=hb_s, order=2)
    for sg in q_s.get_subgroups():
        if sg.name not in seen_sg:
            seen_sg.add(sg.name)
            q_w = q_s.copy()
            q_w.hs_kwargs = {"group": sg.name}
            hs_w = q_s.wreathed_hs(group=sg, order=2)
            star_db.add(q_w, id=f"e6_wr_{sg.name}", wreathed_hs=hs_w, order=2)
q_gen = mq.Quiver.star("U(2)", [["U(2)", "[U(2)]"], ["U(1)"], ["U(1)"]], strict=True)
cb_g, hb_g = q_gen.hilbert_series(branch="both", order=2)
star_db.add(q_gen, id="star_framed", coulomb_hs=cb_g, higgs_hs=hb_g, order=2)
star_db.save("star_catalog.mqdb")
reloaded_star = mq.load("star_catalog.mqdb")
for r in reloaded_star:
    print(f"{r.id:<12s}: hs={r.hilbert_series} | hs_kwargs={r.quiver.hs_kwargs}")
```

```text
class_s_0   : hs=1 + 78*t + 2430*t**2 | hs_kwargs={}
e6_wr_Z2    : hs=1 + 52*t + 1377*t**2 | hs_kwargs={'group': 'Z2'}
e6_wr_Z3    : hs=1 + 30*t + 828*t**2 | hs_kwargs={'group': 'Z3'}
e6_wr_S3    : hs=1 + 28*t + 576*t**2 | hs_kwargs={'group': 'S3'}
star_framed : hs=1 + 28*t + 335*t**2 | hs_kwargs={}
```

### 4.3 Importing External Adjacency & Partition JSON Dictionaries

`QuiverDatabase.from_dict` also parses JSON dictionaries from external tools into [`QuiverRecord`](../reference/core.md#mqtools.QuiverRecord) entries. Dictionaries providing a rank list and an adjacency matrix reconstruct the graph from its incidence matrix and convert stored coefficient lists or HWG strings into [`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult) objects. Puncture-partition dictionaries, however, follow a second format. Whenever an entry specifies leg partitions together with permutation generators for a wreathing subgroup, the loader glues the Class $\mathcal{S}$ star quiver and records both the subgroup and the doubled-charge convention inside `hs_kwargs`, whereas node-link dictionaries rebuild a [`DatabaseGraph`](../reference/generation.md#mqtools.DatabaseGraph) of subtraction flows.

```python
import mqtools as mq

adj_entry = {
    "ranks": [[1, False], [3, True]],
    "adjacency_matrix": [[0, 1], [1, 0]],
    "HS_coulomb": [1, 0, 1, 2, 1],
    "HS_higgs": [1, 0, 8, 0, 27],
    "algebra": "U1",
    "hwg": "1 + t**2 + (q1 + 1/q1)*t**3 + t**4",
    "algebra_higgs": "A2",
    "hwg_higgs": "1 + m1_1*m1_2*t**2",
}
part_entry = {
    "partitions": [[1, 1], [1, 1], [1, 1]],
    "wreathing_group": [[[1, 2]]],
    "hs": "1 + 4*t**2 + 15*t**4",
    "pl": "4*t**2 + 5*t**4",
    "algebra": "A1 + A1",
}
rec_adj, rec_part = mq.QuiverDatabase.from_dict([adj_entry, part_entry])
print("Adjacency CB:", rec_adj.coulomb_hs, "|", rec_adj.algebra, "|", rec_adj.hwg)
print("Adjacency HB:", rec_adj.higgs_hs, "|", rec_adj.metadata["algebra_higgs"])
print("Partition WR:", rec_part.hilbert_series, "|", rec_part.quiver.hs_kwargs)
```

```text
Adjacency CB: 1 + t + 2*t**(3/2) + t**2 | U1 | 1 + t**2 + (q1 + 1/q1)*t**3 + t**4
Adjacency HB: 1 + 8*t + 27*t**2 | A2
Partition WR: 1 + 4*t**2 + 15*t**4 | {'branch': 'wreathed_coulomb', 'wreathed': True, 'group': [[[1, 2]]], 'double_charge': True}
```
