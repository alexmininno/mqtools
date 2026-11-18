"""Tutorial 19: Universal .mqdb Serialization and QuiverDatabase Workflows."""

# %% [markdown]
# # Tutorial 19: Universal `.mqdb` Serialization & `QuiverDatabase` Workflows
#
# > **Execution Setup (`uv` Virtual Environment)**: To run this notebook in
# > JupyterLab, classic Jupyter Notebook, or an IDE (VS Code, Cursor,
# > Antigravity, PyCharm), select the **"Python 3 (mqtools)"** kernel or point
# > the notebook interpreter to `./.venv/bin/python` (register the kernel once
# > via `uv run python -m ipykernel install --user --name mqtools`, or launch
# > `uv run --with jupyterlab jupyter lab`; see `00_configure_mqtools.ipynb`).
# > To execute the companion script from the terminal, run:
# > ```bash
# > uv run python \
# >   tutorials/19_database_io_and_serialization.py
# > ```
#
# ## 1. The `.mqdb` Container Format and Universal `hs_kwargs`
#
# `mqtools` provides a native binary container format (`.mqdb`) and a
# human-readable JSON envelope (`.json`) capable of serializing and hydrating
# every data structure in the library without custom parsing scripts:
#
# - **Binary `.mqdb` Container**: Prefixed by the 6-byte magic header
#   `b"MQDB\x01\n"` followed by a gzip-compressed (level 6) UTF-8 JSON envelope
#   encoding `"format_version": "2.0"` and `"mqtools_version"`.
# - **Universal Object Graph Tagging (`__mqtools_type__`)**: Every `mqtools`
#   class (`Quiver`, `CoreQuiver`, `SubQuiver`, `QuiverNode`, `EdgeList`,
#   `SeriesResult`, `PolySeries`, `ResPoly`, `HasseDiagram`, `DeformerDiagram`,
#   `DatabaseGraph`, `SubtractionMatch`, `SubtractionMatchList`,
#   `SymmetryGroup`, `SubgroupList`, `RootSpace`, `HighestWeight`,
#   `Representation`, `RepresentationList`, `RepSum`, `AlgebraMatch`,
#   `NilpotentOrbit`, `NilpotentOrbitList`, `LieGroupCenter`, `GlobalLieGroup`,
#   `KacAutomorphism`, `AffineDiagramHomomorphism`, `LiftingObstruction`,
#   `DynkinDiagram`, `AffineDynkinQuivers`, `QuotientQuivers`,
#   `ConnectedQuiverDatabase`, `StarQuiverDatabase`, `E7QuiverDatabase`,
#   `E8QuiverDatabase`, `QuiverRecord`, and `QuiverDatabase`), together with
#   SymPy expressions,
#   matrices, NumPy arrays, tuples, sets, and non-string-keyed dictionaries,
#   is tagged on export (`mqtools.save`) and reconstructed into live Python
#   instances on import (`mqtools.load`).
# - **Universal `hs_kwargs` Inheritance**: A `Quiver` instance can bind default
#   Hilbert series evaluation options in `quiver.hs_kwargs` across **all**
#   moduli space branches (`branch="coulomb"`, `"higgs"`, `"wreathed_coulomb"`,
#   `"wreathed_higgs"`, or `"both"`), including `refined`, `unrefine_nodes`,
#   `fugacities`, `group`, `subgroup`, `generators`, `wreathed`, `max_flux`,
#   `decoupling_node`, `double_charge`, `half_integer`, `ungauge_mode`,
#   `lattice_constraints`, `discrete_gauging`, and `slansky`. Explicit keyword
#   arguments passed at call time override `quiver.hs_kwargs`.

# %%
import tempfile
from pathlib import Path

import numpy as np
import sympy as sp

import mqtools as mq


work_dir = tempfile.TemporaryDirectory()
tmp_dir = Path(work_dir.name)

# 1. Quiver with universal hs_kwargs for refined Coulomb and Higgs evaluation
q_sqed = mq.Quiver(
    ["U(1)", "[U(2)]"],
    [(0, 1, 1)],
    hs_kwargs={"refined": True},
)
cb_ref, hb_ref = q_sqed.hilbert_series(branch="both", order=2)
cb_unref = q_sqed.coulomb_hs(order=2, refined=False)

print("Refined Coulomb HS:", cb_ref)
print("Refined Higgs HS:  ", hb_ref)
print("Unrefined override:", cb_unref)

# 2. Quiver with wreathed hs_kwargs={"group": "S2"} on Coulomb & Higgs branches
q_wr = mq.Quiver(
    ["U(1)", "[U(1)]", "[U(1)]"],
    [(0, 1, 1), (0, 2, 1)],
    hs_kwargs={"group": "S2"},
)
q_wr_path = tmp_dir / "q_wreathed.mqdb"
q_wr.save(q_wr_path)
q_wr_loaded = mq.load(q_wr_path)

print("Loaded hs_kwargs:  ", q_wr_loaded.hs_kwargs)
print("Wreathed Higgs HS: ", q_wr_loaded.wreathed_hs(branch="higgs", order=3))

# %% [markdown]
# ---
# ## 2. Exporting and Importing Arbitrary `mqtools` Objects
#
# Both `mqtools.save(obj, path)` and the `.save(path)` method on primary result
# classes (`Quiver`, `SeriesResult`, `HasseDiagram`, `DeformerDiagram`,
# `DatabaseGraph`, `SymmetryGroup`, `SubgroupList`, `RepSum`, `AlgebraMatch`,
# `NilpotentOrbit`, `NilpotentOrbitList`, `GlobalLieGroup`,
# `LiftingObstruction`, `ConnectedQuiverDatabase`, `QuiverRecord`, and
# `QuiverDatabase`) serialize single
# objects or nested composite dictionaries to `.mqdb`, `.json`, or `.pkl`.

# %%
q_tsu3 = mq.t_su(3)
hs_tsu3_ref = q_tsu3.coulomb_hs(order=2, refined=True)
alg_match = mq.identify_algebra(hs_tsu3_ref)
hs_tsu3_dec = hs_tsu3_ref.decompose("A2", max_order=2)
hd_tsu3 = mq.hasse_diagram(q_tsu3)

rep_fund = mq.Representation("A2", [1, 0])
rep_prod = rep_fund * rep_fund.conjugate
orbits_a2 = mq.nilpotent_orbits("A2")
glg_psu3 = mq.lie_group("PSU(3)")
kac_a2 = mq.kac_automorphism("A2", [1, 1, 1])
obst_psu3 = mq.lifting_obstruction(kac_a2, glg_psu3)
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

bundle_mqdb = tmp_dir / "tsu3_bundle.mqdb"
bundle_json = tmp_dir / "tsu3_bundle.json"
mq.save(research_bundle, bundle_mqdb)
mq.save(research_bundle, bundle_json)

loaded_bundle = mq.load(bundle_mqdb)
for key, val in loaded_bundle.items():
    print(f"{key:<20s} -> {type(val).__name__}")

assert loaded_bundle["hs_decomposed"].decompositions is not None
assert isinstance(loaded_bundle["hasse_diagram"], mq.HasseDiagram)
assert isinstance(loaded_bundle["lifting_obstruction"], mq.LiftingObstruction)
assert isinstance(loaded_bundle["connected_db"], mq.ConnectedQuiverDatabase)

# %% [markdown]
# ---
# ## 3. Building, Querying, and Converting a Multi-Branch `QuiverDatabase`
#
# `QuiverRecord` and `QuiverDatabase` organize collections of quiver theories
# alongside their multi-branch algebraic invariants (`coulomb_hs`, `higgs_hs`,
# `wreathed_hs`, `hs_refined`, `pl`, `pl_refined`, `hwg`, `pl_hwg`,
# `hasse_diagram`, `algebra`, `manifest_algebra`) and literature provenance
# (`paper`, `arxiv`, `parameters`, `category`, `notes`).
#
# A `QuiverDatabase` supports:
# - Integer, slice, and string `id` indexing (`db[0]`, `db[:2]`, `db["tsu3"]`).
# - Multi-criteria filtering
#   (`db.filter(algebra=..., category=..., predicate=...)`).
# - Topological + `hs_kwargs` deduplication (`db.unique(by="quiver")`).
# - Conversion between `.mqdb`, `.json`, `.csv`, `.pkl`, and `pandas.DataFrame`
#   via `db.save(...)` or `mqtools.convert_database(src, dst)`.

# %%
db = mq.QuiverDatabase(
    metadata={
        "title": "3d N=4 Moduli Space Reference Catalog",
        "description": "Multi-branch Coulomb, Higgs, and wreathed examples",
    }
)

# Entry 1: T[SU(3)] with Coulomb HS, Higgs HS, PL, and Hasse diagram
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

# Entry 2: Affine D4^(1) wreathed by S3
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
    arxiv="2007.0001",
    category="wreathed_affine",
)

# Entry 3: Orthosymplectic SO(4) - [USp(4)] with half-integer monopole sector
q_os = mq.Quiver(
    ["SO(4)", "[USp(4)]"],
    [(0, 1, 1)],
    hs_kwargs={"half_integer": True},
)
db.add(
    q_os,
    id="so4_usp4",
    label="SO(4)-[USp(4)]",
    coulomb_hs=q_os.coulomb_hs(order=2),
    order=2,
    arxiv="1309.2657",
    category="orthosymplectic",
)

print(db.summary())

# Re-evaluate any branch from a QuiverRecord
rec_tsu3 = db["tsu3"]
print(
    "Recomputed T[SU(3)] Higgs HS:",
    rec_tsu3.compute_hs(order=2, branch="higgs"),
)
print("Orthosymplectic filter count:", len(db.filter(algebra="SO")))

# Export and convert across .mqdb, .json, .csv, and .pkl
db_mqdb = tmp_dir / "catalog.mqdb"
db_json = tmp_dir / "catalog.json"
db_csv = tmp_dir / "catalog.csv"
db_pkl = tmp_dir / "catalog.pkl"

db.save(db_mqdb)
mq.convert_database(db_mqdb, db_json)
mq.convert_database(db_json, db_csv)
db.to_pickle(db_pkl)

db_reloaded = mq.load(db_mqdb)
assert len(db_reloaded) == 3
assert isinstance(db_reloaded["tsu3"].hasse_diagram, mq.HasseDiagram)
assert isinstance(db_reloaded["tsu3"].higgs_hs, mq.SeriesResult)
assert db_reloaded["d4_aff_s3"].quiver.hs_kwargs["group"] == "S3"

# %% [markdown]
# ---
# ## 4. Ingesting Batch Pipeline Outputs (`scripts/generate_*_db.py`)
#
# `QuiverDatabase.from_dict` and `mqtools.load` detect and hydrate the JSON
# schemas produced by the batch generation scripts in `scripts/`:
#
# 1. `scripts/generate_quiver_db.py`: Connected unitary quivers enumerated via
#    `mq.connected_quiver_database` for general vertex count $n \ge 1$
#    (`--nodes`, `--max_rank`, `--max_edges`, `--flavors`, `--unrefined_order`,
#    `--refined_order`), storing `"ranks"`, `"adjacency_matrix"`,
#    `"HS_coulomb"`, `"HS_higgs"`, `"PL_coulomb"`, `"PL_higgs"`, and (under
#    `--refine` or `--refined_order`) `"algebra"`, `"manifest_algebra"`,
#    `"hs_refined"`, `"pl_refined"`, `"hwg"`, `"pl_hwg"`, plus Higgs symmetry
#    fields (`"algebra_higgs"`, `"hs_higgs_refined"`, `"hwg_higgs"`) when
#    `--higgs` is active.
# 2. `scripts/generate_{A,B,C,D}_star_wreathed_db.py`: Records with
#    `"partitions"`, `"wreathing_group"`, `"hs"`, `"hs_refined"`, `"pl"`,
#    `"hwg"`, and `"pl_hwg"` (reconstructing the star-shaped `Quiver` and
#    binding `"group"` in `quiver.hs_kwargs`).
# 3. `scripts/generate_star_db.py`: `DatabaseGraph` node-link JSON files.

# %%
# 1. Schema from scripts/generate_quiver_db.py (--refine --higgs)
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
print("Ingested generate_quiver_db entry:", rec_qdb.quiver)
print(
    "  Coulomb HS:",
    rec_qdb.coulomb_hs,
    "| CB algebra:",
    rec_qdb.algebra,
    "| CB HWG:",
    rec_qdb.hwg,
)
print(
    "  Higgs HS:  ",
    rec_qdb.higgs_hs,
    "| HB algebra:",
    rec_qdb.metadata["algebra_higgs"],
    "| HB HWG:",
    rec_qdb.metadata["hwg_higgs"],
)

# 2. Schema from scripts/generate_A_star_wreathed_db.py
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
print("Ingested star wreathed entry:", db_gen2[0].quiver)
print("  Bound hs_kwargs:", db_gen2[0].quiver.hs_kwargs)

# %% [markdown]
# ---
# ## 5. Exploring the Literature Benchmark Database (`mqtools_database_v1.mqdb`)
#
# When `mqtools_database_v1.mqdb` (built by `scratch/generate_mqtools_db.py`)
# is present in the workspace root, it can be loaded in a single call via
# `mq.load("mqtools_database_v1.mqdb")`.

# %%
prod_db_path = Path("mqtools_database_v1.mqdb")
if not prod_db_path.exists():
    prod_db_path = Path("..") / "mqtools_database_v1.mqdb"
if prod_db_path.exists():
    prod_db = mq.load(prod_db_path)
    print(prod_db.summary())
    sample_rec = prod_db[0]
    print("First record ID:   ", sample_rec.id)
    print("First record arXiv:", sample_rec.arxiv)
    print("First record HS:   ", sample_rec.hilbert_series)

work_dir.cleanup()
