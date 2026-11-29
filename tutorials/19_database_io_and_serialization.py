"""Tutorial 19: Universal .mqdb serialization and QuiverDatabase workflows."""

# %% [markdown]
# # Tutorial 19: Universal `.mqdb` Serialization and `QuiverDatabase` Workflows
#
# Persisting magnetic quivers, refined Hilbert series, Hasse diagrams, and
# Lie-theoretic invariants between sessions requires a lossless container
# format. `mqtools` provides a compressed binary `.mqdb` format and
# JSON/CSV/Pickle serializers that tag and reconstruct live Python objects,
# preserve per-quiver `hs_kwargs` evaluation defaults, and index multi-branch
# `QuiverDatabase` catalogs.
#
# ## 1. Universal `hs_kwargs` Inheritance on Moduli Space Branches
#
# Any `Quiver` instance can bind default Hilbert-series evaluation options in
# `quiver.hs_kwargs` (`refined`, `group`, `subgroup`, `half_integer`,
# `decoupling_node`, `ungauge_mode`, `lattice_constraints`, `discrete_gauging`).
# For $\mathrm{SQED}(2)$ (`U(1)-[U(2)]`), both branches realize the Kleinian
# surface $\mathbb{C}^2 / \mathbb{Z}_2 \cong \overline{\mathcal{O}}_{\min}(A_1)$
# with refined Hilbert series
# $$
# \mathrm{HS}\!\left(\mathbb{C}^2 / \mathbb{Z}_2;\, t, z\right)
# = \sum_{k=0}^{\infty} \chi_{[2k]}^{\mathfrak{su}(2)}(z) \, t^k \, , \tag{1}
# $$
# while explicit keyword arguments passed at call time override `hs_kwargs`.

# %%
import gzip
import importlib.util
import json
import tempfile
from pathlib import Path

import numpy as np
import sympy as sp

import mqtools as mq


q_sqed = mq.Quiver(
    ["U(1)", "[U(2)]"],
    [(0, 1, 1)],
    hs_kwargs={"refined": True},
)
cb_ref, hb_ref = q_sqed.hilbert_series(branch="both", order=2)
cb_unref = q_sqed.coulomb_hs(order=2, refined=False)

print("Stored hs_kwargs  :", q_sqed.hs_kwargs)
print("Refined Coulomb HS:", cb_ref)
print("Refined Higgs HS  :", hb_ref)
print("Unrefined override:", cb_unref)
cb_ref  # noqa: B018

# %% [markdown]
# ## 2. Binary `.mqdb` Envelope Structure and Wreathed `Quiver` Round-Trips
#
# Every `.mqdb` file begins with the 6-byte magic header `mq.MQDB_MAGIC`
# (`b"MQDB\x01\n"`) followed by a gzip-compressed UTF-8 JSON payload tagged
# with `mq.MQDB_FORMAT_VERSION` (`"2.0"`, plus `mq.MQDB_SCHEMA` on
# `QuiverDatabase` archives),
# $$
# \texttt{.mqdb} \;=\;
# \underbrace{\texttt{MQDB\textbackslash x01\textbackslash n}}_{\text{header}}
# \;\Vert\; \operatorname{gzip}\!\Bigl(\text{JSON}_{\text{v2.0}}\bigl(
# \texttt{\_\_mqtools\_type\_\_}\bigr)\Bigr) \, . \tag{2}
# $$
# Saving a `Quiver` with `hs_kwargs={"group": "S2"}` via `q.save(...)` and
# reloading it via `mq.load(...)` preserves its wreathing configuration in
# subsequent `wreathed_hs` calls.

# %%
q_wr = mq.Quiver(
    ["U(1)", "[U(1)]", "[U(1)]"],
    [(0, 1, 1), (0, 2, 1)],
    hs_kwargs={"group": "S2"},
)
with tempfile.TemporaryDirectory() as tmp_s:
    q_wr_path = Path(tmp_s) / "q_wreathed.mqdb"
    q_wr.save(q_wr_path)
    raw_bytes = q_wr_path.read_bytes()
    hdr_len = len(mq.MQDB_MAGIC)
    magic_hdr = raw_bytes[:hdr_len]
    envelope = json.loads(gzip.decompress(raw_bytes[hdr_len:]).decode("utf-8"))
    q_wr_loaded = mq.load(q_wr_path)

db_schema = mq.QuiverDatabase([q_wr]).to_dict()["schema"]
hs_wr_hb = q_wr_loaded.wreathed_hs(branch="higgs", order=3)
print(
    f"Magic ok={magic_hdr == mq.MQDB_MAGIC} | "
    f"db_schema={db_schema == mq.MQDB_SCHEMA} | "
    f"version={envelope['format_version'] == mq.MQDB_FORMAT_VERSION} | "
    f"loaded hs_kwargs={q_wr_loaded.hs_kwargs}"
)
print("Wreathed Higgs HS :", hs_wr_hb)
q_wr_loaded  # noqa: B018

# %% [markdown]
# ## 3. Lie-Algebraic, Global-Group, and Cohomological Object Preparation
#
# Beyond quivers and series, the `__mqtools_type__` serializer covers
# character-decomposed `SeriesResult` objects, `AlgebraMatch`, `RepSum` tensor
# products, `NilpotentOrbitList` tables, `GlobalLieGroup` quotients,
# `KacAutomorphism` descriptors, and Stiefel--Whitney `LiftingObstruction`
# classes in
# $$
# H^2\!\left(B\mathbb{Z}_3,\, Z(\mathrm{SU}(3))\right)
# \cong \mathbb{Z}_3 \, . \tag{3}
# $$
# Here we construct this algebraic suite on $\mathfrak{a}_2$ and
# $\mathrm{PSU}(3) = \mathrm{SU}(3) / \mathbb{Z}_3$ before archiving it.

# %%
q_tsu3 = mq.t_su(3)
hs_tsu3_ref = q_tsu3.coulomb_hs(order=2, refined=True)
alg_match = mq.identify_algebra(hs_tsu3_ref)
hs_tsu3_dec = hs_tsu3_ref.decompose("A2", max_order=2)

rep_fund = mq.Representation("A2", [1, 0])
rep_prod = rep_fund * rep_fund.conjugate
orbits_a2 = mq.nilpotent_orbits("A2")
glg_psu3 = mq.lie_group("PSU(3)")
kac_a2 = mq.kac_automorphism("A2", [1, 1, 1])
obst_psu3 = mq.lifting_obstruction(kac_a2, glg_psu3)

print(
    f"Identified algebra={alg_match.algebra} | "
    f"3 x 3bar dim={rep_prod.total_dimension} | "
    f"A2 orbits={len(orbits_a2)} | H^2={obst_psu3.cohomology_group_name}"
)
obst_psu3  # noqa: B018

# %% [markdown]
# ## 4. Round-Tripping Composite Research Bundles (`.mqdb` and `.json`)
#
# Arbitrary Python dictionaries combining `HasseDiagram`,
# `ConnectedQuiverDatabase`, `SeriesResult`, Lie-group containers,
# `sympy.Matrix`, and `numpy.ndarray` instances serialize in a single
# `mq.save(bundle, path)` call and hydrate back to their original runtime types
# under `mq.load(path)`.

# %%
hd_tsu3 = mq.hasse_diagram(q_tsu3)
conn_db = mq.connected_quiver_database(
    4, 2, 1, with_flavors=True, canonical_flavors=True
)
research_bundle = {
    "quiver": q_tsu3,
    "hs_decomposed": hs_tsu3_dec,
    "algebra_match": alg_match,
    "hasse_diagram": hd_tsu3,
    "tensor_product": rep_prod,
    "nilpotent_orbits": orbits_a2,
    "global_group": glg_psu3,
    "kac_automorphism": kac_a2,
    "lifting_obstruction": obst_psu3,
    "connected_db": conn_db,
    "cartan_matrix": sp.Matrix(mq.RootSpace("A2").cartan_matrix.tolist()),
    "weights_array": np.array([[1, 0], [-1, 1], [0, -1]]),
}
with tempfile.TemporaryDirectory() as tmp_b:
    bundle_mqdb = Path(tmp_b) / "tsu3_bundle.mqdb"
    mq.save(research_bundle, bundle_mqdb)
    mq.save(research_bundle, Path(tmp_b) / "tsu3_bundle.json")
    loaded_bundle = mq.load(bundle_mqdb)

for key, val in loaded_bundle.items():
    print(f"{key:<20s} -> {type(val).__name__}")
loaded_bundle["hasse_diagram"]  # noqa: B018

# %% [markdown]
# ## 5. Building a Multi-Branch `QuiverDatabase` with Literature Provenance
#
# `QuiverRecord` and `QuiverDatabase` pair each `Quiver` with multi-branch
# series (`coulomb_hs`, `higgs_hs`, `wreathed_hs`, `pl`, `hwg`), geometric
# `hasse_diagram` posets, symmetry labels (`algebra`, `manifest_algebra`), and
# bibliographic metadata (`arxiv`, `category`). Below we populate a three-theory
# reference catalog covering $T[\mathrm{SU}(3)]$, the folded $D_4^{(1)} / S_3$
# quiver realizing $\overline{\mathcal{O}}_{\min}(\mathfrak{g}_2)$, and
# orthosymplectic $\mathrm{SO}(4)-[\mathrm{USp}(4)]$:
# $$
# \mathcal{M}_C\!\left(D_4^{(1)} / S_3\right)
# = \overline{\mathcal{O}}_{\min}(\mathfrak{g}_2) \, , \qquad
# \left[t^1\right] \mathrm{HS}_{\mathcal{C}}^{S_3}(t) = 14 \, . \tag{4}
# $$

# %%
db = mq.QuiverDatabase(
    metadata={
        "title": "3d N=4 Moduli Space Reference Catalog",
        "description": "Multi-branch Coulomb, Higgs, and wreathed examples",
    }
)
db.add(
    q_tsu3,
    id="tsu3",
    label="T[SU(3)]",
    coulomb_hs=q_tsu3.coulomb_hs(order=3),
    higgs_hs=q_tsu3.higgs_hs(order=3),
    pl=mq.pl(q_tsu3.coulomb_hs(order=3), order=3),
    hasse_diagram=hd_tsu3,
    algebra="A2",
    manifest_algebra="A2",
    order=3,
    arxiv="1106.4030",
    category="nilpotent_orbit",
)
q_d4 = mq.affine_dynkin_quiver("D4")
q_d4.hs_kwargs = {"group": "S3"}
w_d4 = q_d4.wreathed_hs(order=3)
db.add(
    q_d4,
    id="d4_aff_s3",
    label="D4^(1) / S3",
    hilbert_series=w_d4,
    wreathed_hs=w_d4,
    algebra="G2",
    order=3,
    arxiv="2005.05273",
    category="wreathed_affine",
)
q_os = mq.Quiver(
    ["SO(4)", "[USp(4)]"], [(0, 1, 1)], hs_kwargs={"half_integer": True}
)
db.add(
    q_os,
    id="so4_usp4",
    label="SO(4)-[USp(4)]",
    coulomb_hs=q_os.coulomb_hs(order=2, warn=False),
    order=2,
    arxiv="1309.2657",
    category="orthosymplectic",
)
print(db.summary())
db  # noqa: B018

# %% [markdown]
# ## 6. Indexing, Filtering, Deduplicating, and Re-Evaluating `QuiverRecord`s
#
# A `QuiverDatabase` supports integer, slice, and string-ID indexing
# (`db["tsu3"]`), multi-criteria queries via `db.filter(algebra=...,
# category=..., predicate=...)`, topological plus `hs_kwargs` deduplication via
# `db.unique(by="quiver")` (recording `"occurrence_count"`, `"occurrence_ids"`,
# and `"occurrences"` in `record.metadata`), and on-demand Hilbert-series
# recomputation from any `QuiverRecord` via `rec.compute_hs(...)`.

# %%
rec_tsu3 = db["tsu3"]
hs_tsu3_hb2 = rec_tsu3.compute_hs(order=2, branch="higgs")
orth_sub = db.filter(algebra="SO")
wr_sub = db.filter(category="wreathed_affine")

rec_tsu3_dup = mq.QuiverRecord(
    id="tsu3_dup",
    quiver=rec_tsu3.quiver,
    arxiv="1309.2657",
)
db_with_dup = mq.QuiverDatabase([*db, rec_tsu3_dup])
db_dedup = db_with_dup.unique(by="quiver")

print("Recomputed T[SU(3)] Higgs HS (ord=2):", hs_tsu3_hb2)
print(
    f"Filter algebra='SO': {len(orth_sub)} | "
    f"category='wreathed_affine': {len(wr_sub)} | "
    f"deduplicated {len(db_with_dup)} -> {len(db_dedup)} | "
    f"occurrences={len(db_dedup['tsu3'].metadata['occurrences'])}"
)
hs_tsu3_hb2  # noqa: B018

# %% [markdown]
# ## 7. Cross-Format Conversion, `.json.gz` / `.pkl.gz`, and `to_dataframe()`
#
# `mq.convert_database(source, target)` transcodes databases between compressed
# `.mqdb`, human-readable `.json` (and transparent gzip `.json.gz`), flat `.csv`
# summaries, and Python `.pkl` / `.pkl.gz` archives, while `keep_benchmark_info`
# controls whether internal verification keys (`elapsed_ms`,
# `matches_database_v1`) are retained and `db.to_dataframe()` builds a
# `pandas.DataFrame` when `mqtools[dataframe]` is installed.

# %%
with tempfile.TemporaryDirectory() as tmp_c:
    db_mqdb = Path(tmp_c) / "catalog.mqdb"
    db_json = Path(tmp_c) / "catalog.json"
    db_jgz = Path(tmp_c) / "catalog.json.gz"
    db_csv = Path(tmp_c) / "catalog.csv"
    db_pkl = Path(tmp_c) / "catalog.pkl.gz"

    db.save(db_mqdb)
    mq.convert_database(db_mqdb, db_json)
    mq.save(db, db_jgz)
    mq.convert_database(db_jgz, db_csv)
    db.to_pickle(db_pkl, compress=True)

    sizes = (
        db_mqdb.stat().st_size,
        db_json.stat().st_size,
        db_jgz.stat().st_size,
    )
    db_reloaded = mq.load(db_mqdb)
    db_from_jgz = mq.read_json(db_jgz, keep_benchmark_info=False)
    db_from_csv = mq.read_csv(db_csv)

table_rows = (
    len(db_reloaded.to_dataframe())
    if importlib.util.find_spec("pandas") is not None
    else len(db_reloaded.to_records())
)
print(
    f"Reloaded={len(db_reloaded)} (json.gz={len(db_from_jgz)}, "
    f"CSV={len(db_from_csv)}, rows={table_rows}) | "
    f".json.gz < .json: {sizes[2] < sizes[1]}"
)
print(
    "Hydrated T[SU(3)] fields:",
    type(db_reloaded["tsu3"].hasse_diagram).__name__,
    "and",
    type(db_reloaded["tsu3"].higgs_hs).__name__,
    "| D4 hs_kwargs:",
    db_reloaded["d4_aff_s3"].quiver.hs_kwargs,
)
db_reloaded  # noqa: B018

# %% [markdown]
# ## 8. Hydrating Connected-Quiver Batch Pipeline Schemas
#
# `QuiverDatabase.from_dict` detects and hydrates JSON records emitted by
# `scripts/generate_quiver_db.py`, reconstructing each `Quiver` from `"ranks"`
# and `"adjacency_matrix"` together with `"HS_coulomb"`, `"HS_higgs"`, refined
# series, Highest Weight Generating functions (`"hwg"`, `"hwg_higgs"`), and
# identified global symmetry algebras.

# %%
raw_quiver_db_list = [
    {
        "ranks": [[1, False], [3, True]],
        "adjacency_matrix": [[0, 1], [1, 0]],
        "classification": "Good",
        "dimCB": 1,
        "dimHB": 2,
        "HS_coulomb": [1, 0, 1, 2, 1],
        "HS_higgs": [1, 0, 8, 0, 27],
        "PL_coulomb": [0, 0, 1, 2, 0],
        "PL_higgs": [0, 0, 8, 0, -9],
        "algebra": "U1",
        "manifest_algebra": "U1",
        "hs_refined": "1 + t**2 + (z0 + 1/z0)*t**3 + t**4",
        "pl_refined": "t**2 + (z0 + 1/z0)*t**3",
        "hwg": "1 + t**2 + (q1 + 1/q1)*t**3 + t**4",
        "pl_hwg": "t**2 + (q1 + 1/q1)*t**3",
        "algebra_higgs": "A2",
        "manifest_algebra_higgs": "A2",
        "hwg_higgs": "1 + m1_1*m1_2*t**2 + m1_1**2*m1_2**2*t**4",
    }
]
db_gen1 = mq.QuiverDatabase.from_dict(raw_quiver_db_list)
rec_qdb = db_gen1[0]
print(
    f"Quiver={rec_qdb.quiver} | CB alg={rec_qdb.algebra} | "
    f"HB alg={rec_qdb.metadata['algebra_higgs']}"
)
print("CB HWG:", rec_qdb.hwg, "| HB HWG:", rec_qdb.metadata["hwg_higgs"])
db_gen1  # noqa: B018

# %% [markdown]
# ## 9. Hydrating Star-Wreathed Batch Pipeline Schemas
#
# Records produced by `scripts/generate_{A,B,C,D}_star_wreathed_db.py` store
# leg `"partitions"` and `"wreathing_group"` cycle generators;
# `QuiverDatabase.from_dict` rebuilds the star-shaped `Quiver` and binds the
# permutation generators into `quiver.hs_kwargs["group"]`.

# %%
raw_star_wreathed_list = [
    {
        "partitions": [[1, 1], [1, 1], [1, 1]],
        "wreathing_group_order": 2,
        "wreathing_group": [[[1, 2]]],
        "dim_CB": 2,
        "dim_HB": 1,
        "hs": "1 + 4*t**2 + 15*t**4",
        "pl": "4*t**2 + 5*t**4",
        "algebra": "A1 + A1",
    }
]
db_gen2 = mq.QuiverDatabase.from_dict(raw_star_wreathed_list)
rec_star_w = db_gen2[0]
print("Reconstructed star quiver:", rec_star_w.quiver)
print(
    "Bound hs_kwargs:",
    rec_star_w.quiver.hs_kwargs,
    "| HS:",
    rec_star_w.hilbert_series,
)
db_gen2  # noqa: B018

# %% [markdown]
# ## 10. Exploring the Literature Benchmark Archive (`mqtools_database_v1.mqdb`)
#
# The bundled benchmark database `mqtools_database_v1.mqdb` compiles `1,639`
# magnetic quiver evaluations from the $3\text{d}\;\mathcal{N}=4$ literature
# (`arXiv:2610.37766`). Resolving the archive relative to the installed package
# directory allows `mq.load` to hydrate all `1,639` records regardless of the
# current working directory.

# %%
prod_db_path = (
    Path(mq.__file__).resolve().parent.parent
    / "tutorials"
    / "mqtools_database_v1.mqdb"
)
if not prod_db_path.exists():
    prod_db_path = Path("mqtools_database_v1.mqdb")

prod_db = mq.load(prod_db_path)
sample_rec = prod_db[0]
print(prod_db.summary())
print(
    f"First record: id={sample_rec.id} | arxiv={sample_rec.arxiv} | "
    f"HS={sample_rec.hilbert_series}"
)
prod_db  # noqa: B018
