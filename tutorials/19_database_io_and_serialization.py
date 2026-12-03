"""Tutorial 19: Universal .mqdb serialization and QuiverDatabase catalogs."""

# %% [markdown]
# # Tutorial 19: Universal `.mqdb` Serialization and `QuiverDatabase` Catalogs
#
# In this tutorial, we show how `mqtools` saves and reloads magnetic quivers,
# refined Hilbert series, Hasse diagrams, and Lie-theoretic invariants between
# sessions without loss of structure. The package provides a compressed binary
# `.mqdb` archive together with JSON, CSV, and Pickle serializers that tag and
# reconstruct live Python objects. In addition, `QuiverDatabase` stores
# per-quiver `hs_kwargs` defaults and indexes multi-branch quiver catalogs.
#
# ## 1. Default `hs_kwargs` Inheritance on Moduli Space Branches
#
# Let us start with per-quiver Hilbert-series defaults. Any `Quiver` object can
# store default options in `quiver.hs_kwargs`, such as fugacity refinement,
# wreathing groups, half-integer flux sectors, or lattice constraints. For
# $\mathrm{SQED}(2)$ (`U(1)-[U(2)]`), both branches realize the Kleinian
# singularity $\mathbb{C}^2 / \mathbb{Z}_2 \cong
# \overline{\mathcal{O}}_{\min}(A_1)$ with refined Hilbert series
# $$
# \mathrm{HS}\!\left(\mathbb{C}^2 / \mathbb{Z}_2;\, t, z\right)
# = \sum_{k=0}^{\infty} \chi_{[2k]}^{\mathfrak{su}(2)}(z) \, t^k \, , \tag{1}
# $$
# while keyword arguments passed to `coulomb_hs` or `higgs_hs` override the
# stored `hs_kwargs` entries.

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
# ## 2. Binary `.mqdb` Archive Structure and Wreathed `Quiver` Round-Trips
#
# Every `.mqdb` file starts with the 6-byte header `mq.MQDB_MAGIC`
# (`b"MQDB\x01\n"`) followed by a gzip-compressed UTF-8 JSON dictionary
# carrying `mq.MQDB_FORMAT_VERSION` (`"2.0"`), so that the binary file layout
# reads
# $$
# \texttt{.mqdb} \;=\;
# \underbrace{\texttt{MQDB\textbackslash x01\textbackslash n}}_{\text{header}}
# \;\Vert\; \operatorname{gzip}\!\Bigl(\text{JSON}_{\text{v2.0}}\bigl(
# \texttt{\_\_mqtools\_type\_\_}\bigr)\Bigr) \, . \tag{2}
# $$
# Saving a quiver with `hs_kwargs={"group": "S2"}` using `q.save(...)` and
# reloading it with `mq.load(...)` preserves its wreathing group in later
# `wreathed_hs` computations.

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
# ## 3. Lie-Algebraic, Global-Group, and Cohomological Objects
#
# Beyond quivers and series, the `__mqtools_type__` tag also records
# character-decomposed `SeriesResult` objects, `RepSum` tensor products,
# nilpotent orbit tables, `GlobalLieGroup` quotients, Kac automorphisms, and
# Stiefel--Whitney `LiftingObstruction` classes. For an affine $3$-cycle on
# $\mathrm{PSU}(3) = \mathrm{SU}(3) / \mathbb{Z}_3$, the lifting obstruction
# takes values in
# $$
# H^2\!\left(B\mathbb{Z}_3,\, Z(\mathrm{SU}(3))\right)
# \cong \mathbb{Z}_3 \, . \tag{3}
# $$
# Let us construct these algebraic and cohomological objects for
# $\mathfrak{a}_2$ and $\mathrm{PSU}(3)$ before saving them to disk.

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
# ## 4. Round-Tripping Composite Dictionaries (`.mqdb` and `.json`)
#
# We can also group heterogeneous objects into a standard Python dictionary.
# Combining `HasseDiagram`, `ConnectedQuiverDatabase`, `SeriesResult`,
# Lie-group objects, SymPy matrices, and NumPy arrays in a single dictionary
# allows `mq.save` to write all of them at once, while `mq.load` reconstructs
# each entry with its original Python class.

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
# ## 5. Building a Multi-Branch `QuiverDatabase` with Literature Metadata
#
# `QuiverRecord` and `QuiverDatabase` pair each quiver with Coulomb, Higgs, and
# wreathed Hilbert series, plethystic logarithms, highest-weight generating
# functions, `hasse_diagram` posets, global symmetry labels, and arXiv
# identifiers. Let us assemble a three-entry reference catalog containing
# $T[\mathrm{SU}(3)]$, orthosymplectic $\mathrm{SO}(4)-[\mathrm{USp}(4)]$, and
# the folded $D_4^{(1)} / S_3$ quiver, whose Coulomb branch realizes
# $\overline{\mathcal{O}}_{\min}(\mathfrak{g}_2)$ as follows:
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
# ## 6. Indexing, Filtering, Deduplicating, and Recomputing Records
#
# A quiver database supports integer, slice, and string-ID lookup such as
# `db["tsu3"]`, as well as multi-field queries through `db.filter(...)`. Using
# `db.unique(by="quiver")` removes duplicate quivers with identical graph
# structure and `hs_kwargs` while recording their occurrence counts and IDs in
# the record metadata. In addition, `rec.compute_hs(...)` recomputes the
# Hilbert series of any stored record on demand.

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
# ## 7. Format Conversion, Compressed JSON/Pickle, and `to_dataframe()`
#
# We now turn to format conversion between `.mqdb` archives, readable JSON
# (including `.json.gz`), flat CSV tables, and Python Pickle files using
# `mq.convert_database(source, target)`. When reading JSON catalogs,
# `keep_benchmark_info` controls whether internal timing and comparison fields
# are kept in metadata, while `db.to_dataframe()` constructs a tabular summary
# whenever pandas is installed.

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
# ## 8. Recipe 1: Generating Custom Connected-Quiver Databases
#
# One can build custom multi-branch catalogs from scratch with
# `mq.connected_quiver_database`, which enumerates non-isomorphic good
# connected unitary quivers satisfying the balance condition
# $$
# e_i = \sum_{j \neq i} A_{ij} N_j + F_i - 2 N_i \ge 0 \, , \qquad
# \mathrm{HWG}\!\left(\overline{\mathcal{O}}_{\min}(A_2);\, t, m_1, m_2\right)
# = \frac{1}{1 - m_1 m_2 t} \, , \tag{5}
# $$
# where $A_{ij}$ is the multigraph adjacency matrix and $F_i$ is the flavor
# rank at gauge node $i$. Below we loop over four-vertex framed quivers with
# $\dim_{\mathbb{H}}\mathcal{M}_{C,H} \le 2$, compute their Coulomb and Higgs
# Hilbert series, plethystic logarithms, symmetry labels, and `.to_hwg`
# rational forms, and save the catalog to `.mqdb`. We also load an external
# JSON list of ranks and adjacency matrices through `QuiverDatabase.from_dict`.

# %%
conn_src = mq.connected_quiver_database(
    4, 2, 1, with_flavors=True, canonical_flavors=True, max_cb=2, max_hb=2
)
conn_db_custom = mq.QuiverDatabase(
    metadata={"title": "Custom 4-Vertex Connected Catalog"}
)
for idx, q_c in enumerate(conn_src):
    cb_r = q_c.coulomb_hs(order=2, refined=True)
    cb_u = cb_r.unrefine()
    alg_c = mq.identify_algebra(cb_r).algebra
    conn_db_custom.add(
        q_c,
        id=f"conn4_{idx}",
        coulomb_hs=cb_u,
        higgs_hs=q_c.higgs_hs(order=2),
        hs_refined=cb_r,
        pl=mq.pl(cb_u, order=2),
        hwg=cb_r.to_hwg(alg_c) if alg_c else None,
        algebra=alg_c,
        order=2,
        category="connected_unitary",
    )
with tempfile.TemporaryDirectory() as tmp_g1:
    conn_db_custom.save(Path(tmp_g1) / "connected_custom.mqdb")
    conn_reloaded = mq.load(Path(tmp_g1) / "connected_custom.mqdb")
raw_quiver_db_list = [
    {
        "ranks": [[1, False], [3, True]],
        "adjacency_matrix": [[0, 1], [1, 0]],
        "HS_coulomb": [1, 0, 1, 2, 1],
        "HS_higgs": [1, 0, 8, 0, 27],
        "algebra": "U1",
        "hwg": "1 + t**2 + (q1 + 1/q1)*t**3 + t**4",
        "algebra_higgs": "A2",
        "hwg_higgs": "1 + m1_1*m1_2*t**2 + m1_1**2*m1_2**2*t**4",
    }
]
db_gen1 = mq.QuiverDatabase.from_dict(raw_quiver_db_list)
print(
    f"Custom connected DB={len(conn_reloaded)} ("
    f"alg0={conn_reloaded[0].algebra}, HWG0={conn_reloaded[0].hwg}) | "
    f"hydrated alg={db_gen1[0].algebra}"
)
conn_reloaded  # noqa: B018

# %% [markdown]
# ## 9. Recipe 2: Class-$\mathcal{S}$, General Star, and Wreathed Databases
#
# Star-shaped catalogs combine Gaiotto--Witten Class-$\mathcal{S}$ puncture
# mergers from `mq.star_quiver_database`, framed star quivers built with
# `mq.Quiver.star`, and discrete leg-permutation quotients over subgroups
# $\Gamma \subseteq \operatorname{Aut}(Q)$ returned by `q.get_subgroups()`.
# Averaging over $\Gamma$ gives
# $$
# \mathrm{HS}_{\mathcal{C}}^{\Gamma}(Q;\, t)
# = \frac{1}{|\Gamma|} \sum_{\gamma \in \Gamma}
# \mathrm{HS}_{\mathcal{C}}^{(\gamma)}(Q;\, t) \, , \qquad
# \left[t^1\right] \mathrm{HS}_{\mathcal{C}}^{\mathbb{Z}_2}\!\left(
# E_6^{(1)}\right) = 52 = \dim(\mathfrak{f}_4) \, . \tag{6}
# $$
# When external JSON records specify star leg partitions together with
# wreathing cycle generators, `QuiverDatabase.from_dict` reconstructs the star
# quiver and stores the generators in `quiver.hs_kwargs["group"]`.

# %%
star_db = mq.QuiverDatabase(metadata={"title": "Custom Star Catalog"})
seen_sg: set[str] = {"1"}
for i, q_s in enumerate(mq.star_quiver_database(N=3, k=3, min_hb=1, max_hb=3)):
    cb_s, hb_s = q_s.hilbert_series(branch="both", order=2)
    star_db.add(
        q_s,
        id=f"class_s_{i}",
        coulomb_hs=cb_s,
        higgs_hs=hb_s,
        pl=mq.pl(cb_s, order=2),
        order=2,
        category="class_s_star",
    )
    for sg in q_s.get_subgroups():
        if sg.name not in seen_sg:
            seen_sg.add(sg.name)
            q_w = q_s.copy()
            q_w.hs_kwargs = {"group": sg.name}
            hs_w = q_s.wreathed_hs(group=sg, order=2)
            star_db.add(q_w, id=f"e6_wr_{sg.name}", wreathed_hs=hs_w, order=2)
q_gen = mq.Quiver.star(
    "U(2)", [["U(2)", "[U(2)]"], ["U(1)"], ["U(1)"]], strict=True
)
cb_g, hb_g = q_gen.hilbert_series(branch="both", order=2)
star_db.add(q_gen, id="star_framed", coulomb_hs=cb_g, higgs_hs=hb_g, order=2)
with tempfile.TemporaryDirectory() as tmp_s2:
    star_db.save(Path(tmp_s2) / "star_custom.mqdb")
    star_reloaded = mq.load(Path(tmp_s2) / "star_custom.mqdb")
raw_star_wreathed_list = [
    {
        "partitions": [[1, 1], [1, 1], [1, 1]],
        "wreathing_group": [[[1, 2]]],
        "hs": "1 + 4*t**2 + 15*t**4",
        "pl": "4*t**2 + 5*t**4",
        "algebra": "A1 + A1",
    }
]
db_gen2 = mq.QuiverDatabase.from_dict(raw_star_wreathed_list)
print(
    f"Star DB={len(star_reloaded)} (Z2 t^1="
    f"{star_reloaded['e6_wr_Z2'].wreathed_hs.coeff(1)}, S3 t^1="
    f"{star_reloaded['e6_wr_S3'].wreathed_hs.coeff(1)}) | "
    f"hydrated group={db_gen2[0].quiver.hs_kwargs['group']}"
)
star_reloaded  # noqa: B018

# %% [markdown]
# ## 10. Exploring the Included Literature Archive (`mqtools_database_v1.mqdb`)
#
# Finally, the included reference archive `mqtools_database_v1.mqdb` collects
# $1{,}639$ magnetic quiver entries from the $3\text{d}\;\mathcal{N}=4$
# literature (`arXiv:2610.37766`). Resolving the file path relative to the
# installed package directory allows `mq.load` to load all $1{,}639$ records
# independent of the working directory, and `mq.plot_quivers` displays
# representative quivers from our custom catalogs together with the archive.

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
arch_rec = prod_db["1402-05__finite"]
print(prod_db.summary())
print(
    f"First record: id={sample_rec.id} | arxiv={sample_rec.arxiv} | "
    f"HS={sample_rec.hilbert_series}"
)
mq.plot_quivers(
    [
        conn_reloaded[0].quiver,
        star_reloaded["star_framed"].quiver,
        star_reloaded["e6_wr_S3"].quiver,
        arch_rec.quiver,
    ],
    titles=[
        "Connected [U(1)]-U(1)^2-[U(1)]",
        "Framed Star U(2) Hub",
        "Wreathed Star E6^(1) / S3",
        f"Archive {arch_rec.id} ({arch_rec.arxiv})",
    ],
    cols=4,
    node_size=240,
    font_size=7,
    figsize=(13.4, 3.6),
    title="Representative Quivers from Custom Recipes and Literature Archive",
)
prod_db  # noqa: B018
