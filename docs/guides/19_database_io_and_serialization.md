# 19. Universal `.mqdb` Serialization & `QuiverDatabase` Workflows

`mqtools` serializes and reconstructs arbitrary [`Quiver`](../reference/quiver.md#mqtools.Quiver), [`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult), diagram, Lie-algebraic, and catalog objects in `.mqdb`, `.json` / `.json.gz`, `.csv`, and `.pkl` / `.pkl.gz` files, while [`QuiverRecord`](../reference/core.md#mqtools.QuiverRecord) and [`QuiverDatabase`](../reference/core.md#mqtools.QuiverDatabase) manage multi-branch moduli-space catalogs and literature provenance (see [`tutorials/19_database_io_and_serialization.py`](https://github.com/alexmininno/mqtools/blob/main/tutorials/19_database_io_and_serialization.py)).

---

## 1. Universal `hs_kwargs` & the `.mqdb` Container Format

The native binary `.mqdb` container begins with the $6$-byte magic header [`mq.MQDB_MAGIC`](../reference/core.md#mqtools.MQDB_MAGIC) (`b"MQDB\x01\n"`) followed by a level-6 gzip-compressed UTF-8 JSON envelope tagged with [`mq.MQDB_FORMAT_VERSION`](../reference/core.md#mqtools.MQDB_FORMAT_VERSION) (`"2.0"`), [`mq.MQDB_SCHEMA`](../reference/core.md#mqtools.MQDB_SCHEMA) (`"mqtools_database"` on `QuiverDatabase` archives), and `"mqtools_version"`, achieving $5\times\text{--}12\times$ smaller file sizes than pretty-printed JSON without arbitrary `pickle` code execution. Every [`Quiver`](../reference/quiver.md#mqtools.Quiver) (and [`CoreQuiver`](../reference/core.md#mqtools.CoreQuiver)) also stores a persistent `hs_kwargs` dictionary (`refined`, `unrefine_nodes`, `fugacities`, `group`, `subgroup`, `generators`, `wreathed`, `max_flux`, `decoupling_node`, `double_charge`, `half_integer`, `ungauge_mode`, `lattice_constraints`, `discrete_gauging`, `slansky`), merged with call-site arguments according to

$$
\text{effective\_kwargs} = \texttt{quiver.hs\_kwargs} \cup \texttt{call\_kwargs} \, , \tag{1}
$$

where keys supplied in `call_kwargs` take precedence over defaults stored in `quiver.hs_kwargs`.

### 1.1 Multi-Branch `hs_kwargs` Inheritance & Call-Time Overrides

Binding `hs_kwargs={"refined": True}` on a [`Quiver`](../reference/quiver.md#mqtools.Quiver) propagates topological and flavor refinement to [`hilbert_series`](../reference/hilbert_series.md#mqtools.hilbert_series), `coulomb_hs`, `higgs_hs`, and `wreathed_hs`, whereas passing `refined=False` at call time overrides the stored option via `(1)`.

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

### 1.2 Persisting Wreathed `hs_kwargs` with `.mqdb` Save & Load

Saving a [`Quiver`](../reference/quiver.md#mqtools.Quiver) with `q.save(...)` writes the [`mq.MQDB_MAGIC`](../reference/core.md#mqtools.MQDB_MAGIC) (`b"MQDB\x01\n"`) binary container and preserves `hs_kwargs` upon hydration with [`load`](../reference/core.md#mqtools.load), so subsequent calls to `wreathed_hs` inherit the wreathing subgroup without repeating `group="S2"`.

```python
import tempfile
from pathlib import Path
import mqtools as mq

q_wr = mq.Quiver(
    ["U(1)", "[U(1)]", "[U(1)]"],
    [(0, 1, 1), (0, 2, 1)],
    hs_kwargs={"group": "S2"},
)
with tempfile.TemporaryDirectory() as tmpdir:
    out_p = Path(tmpdir) / "q_wreathed.mqdb"
    q_wr.save(out_p)
    magic = out_p.read_bytes()[: len(mq.MQDB_MAGIC)]
    q_loaded = mq.load(out_p)
print("Magic matches   :", magic == mq.MQDB_MAGIC, "| hs_kwargs:", q_loaded.hs_kwargs)
print("Wreathed Higgs  :", q_loaded.wreathed_hs(branch="higgs", order=3))
```

```text
Magic matches   : True | hs_kwargs: {'group': 'S2'}
Wreathed Higgs  : 1 + t + 3*t**2 + 3*t**3
```

---

## 2. Exporting and Importing Arbitrary `mqtools` Objects

[`save`](../reference/core.md#mqtools.save), [`load`](../reference/core.md#mqtools.load), and [`read_mqdb`](../reference/core.md#mqtools.read_mqdb) tag and hydrate all `37` serializable `mqtools` classes (`Quiver`, `CoreQuiver`, `SubQuiver`, `QuiverNode`, `EdgeList`, `SeriesResult`, `PolySeries`, `ResPoly`, `HasseDiagram`, `DeformerDiagram`, `DatabaseGraph`, `SubtractionMatch`, `SubtractionMatchList`, `SymmetryGroup`, `SubgroupList`, `RootSpace`, `HighestWeight`, `Representation`, `RepresentationList`, `RepSum`, `AlgebraMatch`, `NilpotentOrbit`, `NilpotentOrbitList`, `LieGroupCenter`, `GlobalLieGroup`, `KacAutomorphism`, `AffineDiagramHomomorphism`, `LiftingObstruction`, `DynkinDiagram`, `AffineDynkinQuivers`, `QuotientQuivers`, `ConnectedQuiverDatabase`, `StarQuiverDatabase`, `E7QuiverDatabase`, `E8QuiverDatabase`, `QuiverRecord`, and `QuiverDatabase`), together with `sympy.Matrix`, `sympy.Expr`, `numpy.ndarray`, `tuple`, `set`, `frozenset`, and non-string-keyed dictionaries.

### 2.1 Serializing Quivers, Decomposed `SeriesResult` & `HasseDiagram` Bundles

Composite Python dictionaries mixing [`Quiver`](../reference/quiver.md#mqtools.Quiver), character-decomposed [`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult), `AlgebraMatch`, and `HasseDiagram` instances round-trip to `.mqdb` or `.json` with cached `.decompositions` intact.

```python
import tempfile
from pathlib import Path
import mqtools as mq

q_tsu3 = mq.t_su(3)
hs_ref = q_tsu3.coulomb_hs(order=2, refined=True)
bundle = {
    "quiver": q_tsu3,
    "hs_decomposed": hs_ref.decompose("A2", max_order=2),
    "algebra_match": mq.identify_algebra(hs_ref),
    "hasse_diagram": mq.hasse_diagram(q_tsu3),
}
with tempfile.TemporaryDirectory() as tmpdir:
    p_bundle = Path(tmpdir) / "tsu3_bundle.mqdb"
    mq.save(bundle, p_bundle)
    loaded = mq.load(p_bundle)
print({k: type(v).__name__ for k, v in loaded.items()})
print(
    "Decompositions preserved:",
    loaded["hs_decomposed"].decompositions is not None,
)
```

```text
{'quiver': 'Quiver', 'hs_decomposed': 'SeriesResult', 'algebra_match': 'AlgebraMatch', 'hasse_diagram': 'HasseDiagram'}
Decompositions preserved: True
```

### 2.2 Hydrating Lie Algebras, Global Groups, Obstructions & Matrices

The same `__mqtools_type__` envelope reconstructs representation sums (`RepSum`), Bala--Carter nilpotent orbit tables (`NilpotentOrbitList`), Stiefel--Whitney `LiftingObstruction` diagnostics, lazy `ConnectedQuiverDatabase` descriptors, SymPy matrices, and NumPy arrays.

```python
import tempfile
from pathlib import Path
import numpy as np
import sympy as sp
import mqtools as mq

rep_f = mq.Representation("A2", [1, 0])
kac = mq.kac_automorphism("A2", [1, 1, 1])
obst = mq.lifting_obstruction(kac, mq.lie_group("PSU(3)"))
conn_db = mq.connected_quiver_database(4, 2, 1, with_flavors=True)
cartan = sp.Matrix(mq.RootSpace("A2").cartan_matrix.tolist())
alg_bundle = {
    "rep": rep_f * rep_f.conjugate,
    "orbits": mq.nilpotent_orbits("A2"),
    "obst": obst,
    "db": conn_db,
    "cartan": cartan,
    "w": np.array([[1, 0]]),
}
with tempfile.TemporaryDirectory() as tmpdir:
    p_alg = Path(tmpdir) / "algebra_bundle.mqdb"
    mq.save(alg_bundle, p_alg)
    restored = mq.read_mqdb(p_alg)
print({k: type(v).__name__ for k, v in restored.items()})
```

```text
{'rep': 'RepSum', 'orbits': 'NilpotentOrbitList', 'obst': 'LiftingObstruction', 'db': 'ConnectedQuiverDatabase', 'cartan': 'MutableDenseMatrix', 'w': 'ndarray'}
```

---

## 3. Multi-Branch `QuiverRecord` & `QuiverDatabase` Workflows

[`QuiverRecord`](../reference/core.md#mqtools.QuiverRecord) and [`QuiverDatabase`](../reference/core.md#mqtools.QuiverDatabase) pair each [`Quiver`](../reference/quiver.md#mqtools.Quiver) with multi-branch invariants (`coulomb_hs`, `higgs_hs`, `wreathed_hs`, `hs_refined`, `pl`, `pl_refined`, `hwg`, `pl_hwg`, `hasse_diagram`, `algebra`, `manifest_algebra`) and bibliographic metadata (`paper`, `arxiv`, `parameters`, `category`, `notes`).

### 3.1 Assembling a Multi-Branch `QuiverDatabase` & `.summary()`

`QuiverDatabase.add` appends unitary, wreathed affine, and half-integer orthosymplectic records with distinct truncation orders and arXiv identifiers, which `db.summary()` formats into an indexed table.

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

### 3.2 Filtering, Deduplicating (`occurrences`) & Benchmark Metadata Controls

Records support string `id` lookup (`db["tsu3"]`), on-demand branch evaluation via `rec.compute_hs(...)`, metadata queries via `db.filter(...)`, and isomorphism-aware deduplication via `db.unique(by="quiver")`. Whenever duplicate entries collapse, `db.unique()` records `"occurrence_count"`, `"occurrence_ids"`, and `"occurrences"` (`[{"id": ..., "arxiv": ..., "paper": ...}, ...]`) in `record.metadata`. During ingestion, `keep_benchmark_info=False` (default on `load`, `read_mqdb`, `read_json`, and `QuiverDatabase`) strips internal benchmark clutter keys (`elapsed_ms`, `matches_database_v1`, `literature_coefficients`), whereas `keep_benchmark_info=True` retains them.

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

### 3.3 Lossless Format Conversion, `.json.gz` / `.pkl.gz` & `to_dataframe()`

[`convert_database`](../reference/core.md#mqtools.convert_database), [`save`](../reference/core.md#mqtools.save), [`load`](../reference/core.md#mqtools.load), [`read_json`](../reference/core.md#mqtools.read_json), and [`read_csv`](../reference/core.md#mqtools.read_csv) convert a [`QuiverDatabase`](../reference/core.md#mqtools.QuiverDatabase) between `.mqdb`, `.json` (including transparent gzip `.json.gz`), `.csv`, and `.pkl` / `.pkl.gz` formats, while [`db.to_dataframe()`](../reference/core.md#mqtools.QuiverDatabase.to_dataframe) materializes a `pandas.DataFrame` when the optional `mqtools[dataframe]` (`pandas`) extra is installed.

```python
import importlib.util
import tempfile
from pathlib import Path
import mqtools as mq

db = mq.QuiverDatabase()
q_tsu3 = mq.t_su(3)
db.add(q_tsu3, id="tsu3", coulomb_hs=q_tsu3.coulomb_hs(3), order=3)
with tempfile.TemporaryDirectory() as tmpdir:
    p_mqdb = Path(tmpdir) / "catalog.mqdb"
    p_jgz = Path(tmpdir) / "catalog.json.gz"
    p_csv = Path(tmpdir) / "catalog.csv"
    db.save(p_mqdb)
    mq.save(db, p_jgz)
    mq.convert_database(p_jgz, p_csv)
    db_csv = mq.read_csv(p_csv)
    gz_ok = p_jgz.read_bytes()[:2] == b"\x1f\x8b"
row_cnt = len(db.to_dataframe()) if importlib.util.find_spec("pandas") else len(db.to_records())
print("Gzip JSON + CSV round-trip:", gz_ok, "| IDs:", db_csv.ids(), "| rows:", row_cnt)
print("Hydrated Coulomb HS       :", db_csv["tsu3"].coulomb_hs)
```

```text
Gzip JSON + CSV round-trip: True | IDs: ['tsu3'] | rows: 1
Hydrated Coulomb HS       : 1 + 8*t + 35*t**2 + 111*t**3
```

---

## 4. Custom Database Generation Recipes & External JSON Hydration

Custom multi-branch `.mqdb` catalogs can be assembled from public `mqtools` topology generators by combining [`QuiverDatabase`](../reference/core.md#mqtools.QuiverDatabase) with [`connected_quiver_database`](../reference/generation.md#mqtools.connected_quiver_database), [`star_quiver_database`](../reference/generation.md#mqtools.star_quiver_database), [`Quiver.star`](../reference/quiver.md#mqtools.Quiver.star), and [`Quiver.get_subgroups`](../reference/quiver.md#mqtools.Quiver.get_subgroups). In addition, `QuiverDatabase.from_dict`, `QuiverDatabase.load`, and [`load`](../reference/core.md#mqtools.load) hydrate external adjacency-matrix, leg-partition, and [`DatabaseGraph`](../reference/generation.md#mqtools.DatabaseGraph) node-link JSON files into typed [`QuiverRecord`](../reference/core.md#mqtools.QuiverRecord) catalogs.

### 4.1 Connected Multigraph & Framed Quiver Databases

[`connected_quiver_database`](../reference/generation.md#mqtools.connected_quiver_database) enumerates non-isomorphic good unitary multigraphs, attaching canonical flavor framing when `with_flavors=True, canonical_flavors=True` and filtering by branch dimensions (`max_cb`, `max_hb`). Iterating over the generated quivers evaluates refined Coulomb and Higgs Hilbert series, plethystic logarithms, [`identify_algebra`](../reference/lie_algebras.md#mqtools.identify_algebra) matches, and `.to_hwg(...)` generating functions before persisting the catalog to `.mqdb`.

```python
import tempfile
from pathlib import Path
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
with tempfile.TemporaryDirectory() as tmpdir:
    p_conn = Path(tmpdir) / "connected.mqdb"
    conn_db.save(p_conn)
    reloaded = mq.load(p_conn)
for r in reloaded:
    print(f"{r.id}: alg={r.algebra} | CB={r.coulomb_hs} | HWG={r.hwg}")
```

```text
conn4_0: alg=A2 | CB=1 + 8*t + 27*t**2 | HWG=1 + m1_1*m1_2*t + m1_1**2*m1_2**2*t**2
conn4_1: alg=A1 + U1 | CB=1 + 4*t + 4*t**(3/2) + 9*t**2 | HWG=1 + (m1_1**2 + 1)*t + (m1_1*q1 + m1_1/q1)*t**(3/2) + (m1_1**4 + m1_1**2 + 1)*t**2
```

### 4.2 Class-S, General Star & Wreathed Star Databases

Star-shaped catalogs combine Gaiotto--Witten class-$\mathcal{S}$ puncture mergers from [`star_quiver_database`](../reference/generation.md#mqtools.star_quiver_database), framed or non-partition star topologies constructed via [`Quiver.star`](../reference/quiver.md#mqtools.Quiver.star), and discrete leg-wreathing quotients obtained by iterating over closed subgroups $\Gamma \subseteq \operatorname{Aut}(Q)$ from [`q.get_subgroups()`](../reference/quiver.md#mqtools.Quiver.get_subgroups) and evaluating `q.wreathed_hs(group=sg, order=2)`.

```python
import tempfile
from pathlib import Path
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
with tempfile.TemporaryDirectory() as tmpdir:
    p_star = Path(tmpdir) / "star_catalog.mqdb"
    star_db.save(p_star)
    reloaded_star = mq.load(p_star)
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

### 4.3 Hydrating External Adjacency & Partition JSON Schemas

`QuiverDatabase.from_dict` ingests external JSON dictionaries without manual quiver reconstruction: entries carrying `"ranks"` and `"adjacency_matrix"` rebuild a [`Quiver`](../reference/quiver.md#mqtools.Quiver) via `Quiver.from_adjacency`, promote `"HS_coulomb"`, `"HS_higgs"`, `"hs_refined"`, and `"hwg"` to [`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult) attributes, and store Higgs-branch symmetry labels (`"algebra_higgs"`, `"hwg_higgs"`) in `record.metadata`; entries carrying `"partitions"` and `"wreathing_group"` reconstruct the star `Quiver` and bind `"group"` together with `"double_charge": True` into `quiver.hs_kwargs`; and node-link dictionaries with `"nodes"` and `"links"` hydrate [`DatabaseGraph`](../reference/generation.md#mqtools.DatabaseGraph) transition networks.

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
