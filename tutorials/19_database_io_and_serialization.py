"""Tutorial 19: Universal .mqdb serialization and QuiverDatabase catalogs."""

# %% [markdown]
# # Tutorial 19: Universal `.mqdb` Serialization and `QuiverDatabase` Catalogs
#
# In multi-stage studies of $3\mathrm{d}\ \mathcal{N}=4$ moduli spaces,
# recomputing refined Hilbert series or Hasse diagrams from rank vectors
# (especially on high-rank or wreathed quivers) wastes hours of symbolic and
# lattice work. We avoid this recomputation by persisting typed objects in
# `mqtools`. The binary `.mqdb` format pairs gzip compression with type tags so
# that `mq.load` reconstructs live quivers and rational `SeriesResult` series
# together with Lie-algebraic invariants. Plain JSON and CSV tables remain
# available too. Because each quiver can carry default options on the graph
# itself, saved catalogs preserve fugacity refinement and wreathing groups
# between sessions.
#
# Let us trace these persistence rules from single quivers up to multi-branch
# `QuiverDatabase` collections.
#
# ## 1. Default `hs_kwargs` Inheritance on Moduli Space Branches
#
# Let us start with default options on a quiver. Any `Quiver` instance can keep
# keyword options in `quiver.hs_kwargs`, such as fugacity refinement or
# wreathing groups (as well as flags for half-integer fluxes), so repeated
# branch queries inherit the same parameters without manual repetition. For
# $\mathrm{SQED}(2)$ (`U(1)-[U(2)]`), both branches realize the Kleinian
# orbifold
# $\mathbb{C}^2 / \mathbb{Z}_2 \cong \overline{\mathcal{O}}_{\min}(A_1)$ with
# refined Hilbert series
# $$
# \mathrm{HS}\!\left(\mathbb{C}^2 / \mathbb{Z}_2;\, t, z\right)
# = \sum_{k=0}^{\infty} \chi_{[2k]}^{\mathfrak{su}(2)}(z) \, t^k \, , \tag{1}
# $$
# where $\chi_{[2k]}^{\mathfrak{su}(2)}(z)$ denotes the spin-$k$ character of
# $\mathfrak{su}(2)$. Keyword arguments passed to `coulomb_hs` or `higgs_hs`
# override the saved dictionary whenever an unrefined check is needed.

# %%
import gzip
import importlib.util
import json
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
# At the byte level, every `.mqdb` file begins with the six-byte signature
# `mq.MQDB_MAGIC` followed by a UTF-8 payload of JSON compressed with gzip
# under format version `"2.0"`, so that its layout reads
# $$
# \texttt{.mqdb} \;=\;
# \underbrace{\texttt{MQDB\textbackslash x01\textbackslash n}}_{\text{header}}
# \;\Vert\; \operatorname{gzip}\!\Bigl(\text{JSON}_{\text{v2.0}}\bigl(
# \texttt{\_\_mqtools\_type\_\_}\bigr)\Bigr) \, . \tag{2}
# $$
# Type tags inside the JSON payload identify each stored class.
#
# When a quiver carrying an $S_2$ permutation group is written with
# `q.save(...)`, `mq.load(...)` restores that group for later wreathed
# computations.

# %%
q_wr = mq.Quiver(
    ["U(1)", "[U(1)]", "[U(1)]"],
    [(0, 1, 1), (0, 2, 1)],
    hs_kwargs={"group": "S2"},
)
q_wr_path = q_wr.save("q_wreathed.mqdb")
raw_bytes = q_wr_path.read_bytes()
hdr_len = len(mq.MQDB_MAGIC)
magic_hdr = raw_bytes[:hdr_len]
envelope = json.loads(gzip.decompress(raw_bytes[hdr_len:]).decode("utf-8"))
q_wr_loaded = mq.load("q_wreathed.mqdb")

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
# Beyond quivers and power series, the `__mqtools_type__` tag records character
# decompositions and `RepSum` tensor products, together with nilpotent orbit
# tables and `GlobalLieGroup` quotients. For a Kac $3$-cycle acting on the
# centerless quotient $\mathrm{PSU}(3) = \mathrm{SU}(3) / \mathbb{Z}_3$, the
# Stiefel--Whitney `LiftingObstruction` class takes values in the second group
# cohomology
# $$
# H^2\!\left(B\mathbb{Z}_3,\, Z(\mathrm{SU}(3))\right)
# \cong \mathbb{Z}_3 \, . \tag{3}
# $$
# Let us construct these $\mathfrak{a}_2$ and $\mathrm{PSU}(3)$ invariants
# before saving them to disk.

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
# We can also pack `HasseDiagram` graphs and Lie-group objects into an ordinary
# Python dictionary (along with SymPy matrices or NumPy arrays) and round-trip
# all entries at once through `mq.save` and `mq.load`.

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
mq.save(research_bundle, "tsu3_bundle.mqdb")
mq.save(research_bundle, "tsu3_bundle.json")
loaded_bundle = mq.load("tsu3_bundle.mqdb")

for key, val in loaded_bundle.items():
    print(f"{key:<20s} -> {type(val).__name__}")
loaded_bundle["hasse_diagram"]  # noqa: B018

# %% [markdown]
# ## 5. Building a Multi-Branch `QuiverDatabase` with Literature Metadata
#
# Let us assemble a three-quiver catalog in `QuiverDatabase`. Each
# `QuiverRecord` pairs a `Quiver` with its Hilbert series and plethystic
# logarithm, while recording optional `HasseDiagram` objects and arXiv
# identifiers. Together with the self-mirror $T[\mathrm{SU}(3)]$ tail and the
# orthosymplectic theory $\mathrm{SO}(4)-[\mathrm{USp}(4)]$ with half-integer
# fluxes, we include the $S_3$-wreathed quiver $D_4^{(1)}$, whose Coulomb
# branch realizes the closure of the minimal nilpotent orbit of $\mathfrak{g}_2$
# $$
# \mathcal{M}_C\!\left(D_4^{(1)} / S_3\right)
# = \overline{\mathcal{O}}_{\min}(\mathfrak{g}_2) \, , \qquad
# \left[t^1\right] \mathrm{HS}_{\mathcal{C}}^{S_3}(t) = 14 \, . \tag{4}
# $$
# Here, the $t^1$ coefficient $14 = \dim(\mathfrak{g}_2)$ confirms the triality
# folding $\mathfrak{so}(8) \to \mathfrak{g}_2$ on the Coulomb branch.
# Per-quiver options remain attached to both the orthosymplectic and wreathed
# entries inside the catalog.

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
# A database instance supports integer slices as well as string-ID lookup such
# as `db["tsu3"]`, while `db.filter(...)` selects matching sub-catalogs.
# Whenever duplicate quivers share the same graph and stored options,
# `db.unique(by="quiver")` collapses them into one entry and records, in
# particular, all source IDs inside the metadata dictionary. The method
# `rec.compute_hs(...)` recomputes any branch series on demand.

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
# Let us next compare text and tabular exports. Because CSV rows record only
# scalar columns and quiver strings, converting a binary catalog to JSON or
# `.json.gz` with `mq.convert_database` preserves nested diagrams and rational
# series that a CSV table omits. Here, `keep_benchmark_info=False` drops timing
# metadata during `mq.read_json` loads. We can also write Pickle snapshots
# compressed with gzip when exchanging pre-built objects inside the same Python
# environment. Whenever pandas is installed, `db.to_dataframe()` collects the
# gauge ranks and moduli-space dimensions (together with the identified Lie
# algebras) into a summary table, falling back to record dictionaries when
# pandas is absent. Gzipped JSON is much smaller on disk than uncompressed
# JSON. Reloading the binary catalog below confirms that both the
# $T[\mathrm{SU}(3)]$ Hasse diagram and the $S_3$ wreathing option on
# $D_4^{(1)}$ survive the round-trip intact.

# %%
db_mqdb = db.save("catalog.mqdb")
db_json = mq.convert_database("catalog.mqdb", "catalog.json")
db_jgz = mq.save(db, "catalog.json.gz")
mq.convert_database("catalog.json.gz", "catalog.csv")
db.to_pickle("catalog.pkl.gz", compress=True)

sizes = (
    db_mqdb.stat().st_size,
    db_json.stat().st_size,
    db_jgz.stat().st_size,
)
db_reloaded = mq.load("catalog.mqdb")
db_from_jgz = mq.read_json("catalog.json.gz", keep_benchmark_info=False)
db_from_csv = mq.read_csv("catalog.csv")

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
# We now build a connected-quiver catalog from scratch. With
# `mq.connected_quiver_database`, we enumerate good quivers on connected graphs
# of unitary nodes up to isomorphism, satisfying the node-balance relation
# $$
# e_i = \sum_{j \neq i} A_{ij} N_j + F_i - 2 N_i \ge 0 \, , \qquad
# \mathrm{HWG}\!\left(\overline{\mathcal{O}}_{\min}(A_2);\, t, m_1, m_2\right)
# = \frac{1}{1 - m_1 m_2 t} \, , \tag{5}
# $$
# where $A_{ij}$ is the adjacency matrix of the multigraph and $F_i$ is the
# flavor rank attached to gauge node $i$. Equation (5) also displays the
# highest-weight generating function of $\overline{\mathcal{O}}_{\min}(A_2)$.
# For each framed quiver on four vertices with
# $\dim_{\mathbb{H}}\mathcal{M}_{C,H} \le 2$, we compute the Coulomb and Higgs
# Hilbert series and the plethystic logarithm before extracting rational
# `.to_hwg` characters. Saving this `QuiverDatabase` to disk preserves both the
# refined series and the Lie algebras identified from their characters.
#
# Lists of rank pairs and adjacency matrices in JSON format can likewise be
# loaded through `QuiverDatabase.from_dict`.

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
conn_db_custom.save("connected_custom.mqdb")
conn_reloaded = mq.load("connected_custom.mqdb")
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
# Star-shaped catalogs combine Class-$\mathcal{S}$ puncture mergers from
# `mq.star_quiver_database` (or framed stars from `mq.Quiver.star`) with
# leg-permutation quotients over subgroups
# $\Gamma \subseteq \operatorname{Aut}(Q)$ returned by `q.get_subgroups()`,
# whose Pólya average reads
# $$
# \mathrm{HS}_{\mathcal{C}}^{\Gamma}(Q;\, t)
# = \frac{1}{|\Gamma|} \sum_{\gamma \in \Gamma}
# \mathrm{HS}_{\mathcal{C}}^{(\gamma)}(Q;\, t) \, , \qquad
# \left[t^1\right] \mathrm{HS}_{\mathcal{C}}^{\mathbb{Z}_2}\!\left(
# E_6^{(1)}\right) = 52 = \dim(\mathfrak{f}_4) \, . \tag{6}
# $$
# Note that the $\mathbb{Z}_2$ folding of $E_6^{(1)}$ reproduces
# $\dim(\mathfrak{f}_4) = 52$.
#
# External JSON tables work the same way. Given dictionaries of leg partitions
# and permutation cycles, `QuiverDatabase.from_dict` reconstructs each star
# quiver and attaches its wreathing subgroup to `hs_kwargs["group"]` while
# parsing any stored Hilbert series or plethystic logarithm.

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
star_db.save("star_custom.mqdb")
star_reloaded = mq.load("star_custom.mqdb")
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
# Finally, the archive `mqtools_database_v1.mqdb` included with the package
# collects $1{,}639$ magnetic quivers from the $3\text{d}\;\mathcal{N}=4$
# literature (`arXiv:2610.37766`), storing each graph together with its branch
# series and Lie-algebraic metadata. Resolving the file path from `mq.__file__`
# keeps `mq.load` directory-independent.
#
# We plot four examples below with `mq.plot_quivers`, comparing the connected
# and star quivers built in Sections 8 and 9 (including the $S_3$ wreathing of
# $E_6^{(1)}$) against an entry drawn from the archive.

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
