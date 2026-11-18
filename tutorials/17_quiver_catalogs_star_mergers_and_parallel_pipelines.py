"""Tutorial 17: Quiver catalogs, star mergers, and parallel BFS pipelines."""

# %% [markdown]
# # Tutorial 17: Quiver Catalogs, Star Mergers, and Parallel Pipelines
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
# >   tutorials/17_quiver_catalogs_star_mergers_and_parallel_pipelines.py
# > ```
#
# ## 1. Finite, Affine & Quotient Quiver Catalogs
#
# Quiver subtraction relies on three unframed $3\text{d}\ \mathcal{N}=4$
# template families. Given a simple Lie algebra $\mathfrak{g}$ of rank $r$ with
# extended Cartan matrix $A_{ij}^{\text{aff}}$, the untwisted affine Dynkin
# quiver $Q(\mathfrak{g}^{(1)})$ weights the simple roots and lowest root
# $\alpha_0 = -\theta$ by the dual Coxeter marks $a_i^\vee$ (while the finite
# subtraction template $Q(\mathfrak{g})$ deletes $\alpha_0$, leaving
# $\dim_{\mathbb{H}}\mathcal{M}_C = h^\vee(\mathfrak{g}) - 2$), so that
#
# $$
# \sum_{j=0}^{r} A_{ij}^{\text{aff}}\, a_j^\vee = 0, \qquad a_0^\vee = 1,
# \qquad \dim_{\mathbb{H}} \mathcal{M}_C\!\left(Q(\mathfrak{g}^{(1)})\right)
# = \sum_{i=0}^{r} a_i^\vee - 1 = h^\vee(\mathfrak{g}) - 1. \tag{1}
# $$
#
# Across all seven Cartan--Killing families (simply-laced $A_r, D_r, E_{6,7,8}$
# and non-simply-laced $B_r, C_r, F_4, G_2$), `AffineDynkinQuivers` assigns the
# dual Kac comarks $a_i^\vee$ as $\mathfrak{u}(a_i^\vee)$ node ranks (in
# particular $[1, 1, \dots, 1]$ on $C_r^{(1)}$) and encodes directed
# non-simply-laced bonds via 3-tuples `(1, q_u, q_v)` with
# $q_{\text{long}} \in \{2, 3\}$ and $q_{\text{short}} = 1$. Every gauge node
# is balanced ($e_i = 0$), and the Coulomb branch reproduces the minimal
# nilpotent orbit closure $\mathcal{M}_C\!\left(Q(\mathfrak{g}^{(1)})\right) =
# \overline{\mathcal{O}}_{\min}(\mathfrak{g})$ with $t^1$ coefficient
# $\dim(\mathfrak{g})$.
# Along external quiver legs, Kraft--Procesi degenerations also require
# hyperkähler quotient templates $Q_{\text{quot}}(G)$ describing
# $G / \mathrm{U}(1)$ slices, whose unitary $\mathrm{SU}(n)$ chain takes the
# palindromic form
#
# $$
# Q_{\text{quot}}\!\left(\mathrm{SU}(n)\right)
# = \mathrm{U}(1) - \mathrm{U}(2) - \cdots - \mathrm{U}(n)
# - \cdots - \mathrm{U}(2) - \mathrm{U}(1),
# \qquad \dim_{\mathbb{H}} \mathcal{M}_C = n^2 - 1. \tag{2}
# $$

# %%
import mqtools as mq


# 1A. Individual finite, affine, and quotient templates across all input forms:
#     Cartan strings, physics group names, (series, rank) arguments, and tuples
fin_e6 = mq.dynkin_quiver("E6")
fin_so9 = mq.dynkin_quiver("SO(9)")
fin_f4 = mq.dynkin_quiver(("F", 4))
assert fin_so9.is_isomorphic(mq.dynkin_quiver("B", 4))
assert fin_f4.is_isomorphic(mq.dynkin_quiver("F4"))

aff_e8 = mq.affine_dynkin_quiver("E8")
aff_f4 = mq.affine_dynkin_quiver("F4^(1)")
aff_g2 = mq.affine_dynkin_quiver("G", 2)
aff_so8_k2 = mq.affine_dynkin_quiver(("D", 4), k=2)
assert aff_so8_k2.is_scaled_affine()

# Verify Eq. (1) and minimal-orbit Coulomb Hilbert series across both
# simply-laced (D4, E6) and non-simply-laced (B3, C3, F4, G2) affine quivers
for alg_label in ("D4", "E6", "B3", "C3", "F4", "G2"):
    q_aff = mq.affine_dynkin_quiver(alg_label)
    h_dual = mq.dual_coxeter_number(alg_label)
    dim_g = mq.dim_of(alg_label)
    ord_eval = 2 if alg_label in ("F4", "G2") else 1
    hs_cb = q_aff.coulomb_hs(order=ord_eval, refined=False)
    assert all(e == 0 for e in q_aff.excess.values())
    assert q_aff.dim_cb() == h_dual - 1
    assert hs_cb.coeff(1) == dim_g
    print(
        f"{alg_label}^(1): nodes={q_aff.n}, dim_CB={q_aff.dim_cb()} "
        f"(h^v - 1 = {h_dual - 1}), HS_C(t) = {hs_cb}"
    )

assert aff_e8.dim_cb() == mq.dual_coxeter_number("E8") - 1 == 29
assert aff_f4.dim_cb() == mq.dual_coxeter_number("F4") - 1 == 8
assert aff_g2.dim_cb() == mq.dual_coxeter_number("G2") - 1 == 3

# Unitary and orthosymplectic quotient templates G / U(1)
q_quot_su4 = mq.quotient_quiver("SU(4)")
q_quot_usp6 = mq.quotient_quiver(("C", 3))
q_quot_so7 = mq.quotient_quiver("SO(7)")
q_quot_so7_os = mq.quotient_quiver("SO(7)", orthosymplectic=True)
q_quot_g2_os = mq.quotient_quiver("G2")
assert q_quot_su4.dim_cb() == 4**2 - 1 == 15
assert q_quot_usp6.is_isomorphic(mq.quotient_quiver("USp(6)"))
assert q_quot_so7_os.graph_type == "OS" and q_quot_g2_os.graph_type == "OS"

mq.plot_quivers(
    [fin_f4, aff_f4, q_quot_su4, q_quot_so7, q_quot_so7_os, q_quot_g2_os],
    titles=[
        "Finite F4",
        "Affine F4^(1) (dim_CB=8)",
        "Quotient SU(4) (dim_CB=15)",
        "Unitary Quotient SO(7)",
        "Orthosymplectic Quotient SO(7)_OS",
        "Orthosymplectic Quotient G2_OS",
    ],
    cols=3,
    node_size=260,
    font_size=7,
    figsize=(13, 6.2),
)

print(q_quot_so7_os.summary())

# %% [markdown]
# ### Filtering, Slicing & Name-Indexing Template Catalogs
#
# Both the top-level factories (`mq.dynkin_quivers`, `mq.affine_dynkin_quivers`,
# `mq.quotient_quivers`) and their underlying catalog classes
# (`mq.DynkinDiagram`, `mq.AffineDynkinQuivers`, `mq.QuotientQuivers`) expose a
# uniform sequence and filter interface over `rank_limit`, `algebra`,
# `min_cb` / `max_cb`, `min_hb` / `max_hb`, and Weisfeiler--Lehman isomorphism
# deduplication (`unique=True`). Catalogs support iteration, Python slicing
# `cat[a:b]`, dictionary-style lookup by Cartan or physics group string
# (`cat["E7"]`, `cat["SO(8)"]`, `cat["USp(4)"]`), and `.items()`.
#
# > **Warning-Free Catalog & Database Pipelines**: Built-in catalog and BFS
# > engines (`DynkinDiagram`, `AffineDynkinQuivers`, `StarQuiverDatabase`,
# > `DatabaseGraph`, and `run_bfs_pipeline`) pass `warn=False` when probing
# > `dim_hb`, recording Python `None` (JSON `null`) rather than warning strings
# > whenever a non-Lagrangian NSL or partially Higgsed quiver has no
# > quiver-computable Higgs branch. When iterating over catalog entries in your
# > own database-export loops (`dim_hb`, `coulomb_hs`, `higgs_hs`), pass
# > `warn=False`, wrap the loop in `with mq.mute_warnings():`, or call
# > `mq.set_warnings(False)` across the worker script so zero `MqtoolsWarning`
# > lines print to `stderr`.

# %%
# Finite Dynkin catalog filtered to orthogonal and exceptional series
fin_cat = mq.dynkin_quivers(
    rank_limit=7, algebra=["SO", "E", "F4"], min_cb=4, max_cb=10
)
assert fin_cat.names == ["D4", "D5", "D6", "D7", "E6", "B4", "B5", "B6", "F4"]
assert len(fin_cat[1:4]) == 3
assert fin_cat["SO(10)"].is_isomorphic(mq.dynkin_quiver("D5"))
assert mq.DynkinDiagram(rank_limit=4, algebra="A").count() == 4
print(fin_cat.summary())

# Affine Dynkin catalog filtered by Coulomb and Higgs branch dimensions
# (non-Lagrangian NSL quivers such as B_n^(1), F_4^(1), G_2^(1) have
# dim_hb = None and are automatically excluded when min_hb/max_hb is active)
aff_cat = mq.affine_dynkin_quivers(
    rank_limit=8,
    algebra=["SO", "E", "F", "G"],
    min_cb=8,
    max_cb=18,
    min_hb=1,
    max_hb=2,
)
assert mq.AffineDynkinQuivers(rank_limit=8, algebra="E").names == [
    "E6^(1)",
    "E7^(1)",
    "E8^(1)",
]
assert aff_cat["E7"].dim_cb() == 17
assert aff_cat["D6^(1)"].dim_hb() == 1
assert "F4^(1)" not in aff_cat.names and "B6^(1)" not in aff_cat.names

# Custom database-row export over mixed simply-laced & NSL affine quivers:
# mute_warnings() silences NSL Higgs warnings while recording clean None values
full_ef_cat = mq.affine_dynkin_quivers(rank_limit=6, algebra=["E", "F"])
with mq.mute_warnings():
    ef_db_rows = [
        {
            "name": name,
            "dim_cb": int(q.dim_cb),
            "dim_hb": q.higgs_dim,
            "hb_hs_t1": (
                hs.to_list()
                if (hs := q.higgs_hs(order=1)) is not None
                else None
            ),
        }
        for name, q in full_ef_cat.items()
    ]
assert ef_db_rows == [
    {"name": "E6^(1)", "dim_cb": 11, "dim_hb": 1, "hb_hs_t1": [1, 0]},
    {"name": "F4^(1)", "dim_cb": 8, "dim_hb": None, "hb_hs_t1": None},
]

# Classical vs orthosymplectic QuotientQuivers catalogs
quot_classical = mq.quotient_quivers(
    rank_limit=3, algebra=["SU", "USp", "SO"], min_cb=3, max_cb=15
)
quot_os_cat = mq.QuotientQuivers(orthosymplectic=True)
assert quot_os_cat.names == ["SU(2)", "SU(3)", "G2", "SO(7)"]
assert quot_classical["A3"].is_isomorphic(mq.quotient_quiver("SU(4)"))
print("Classical quotient names (3 <= dim_CB <= 15):", quot_classical.names)

# Ending the cell with a catalog call renders its HTML diagnostic table
mq.affine_dynkin_quivers(
    rank_limit=8, algebra=["SO", "E", "F", "G"], min_cb=8, max_cb=18
)

# %% [markdown]
# ## 2. Star-Shaped Quiver Mergers & Search Databases
#
# Compactifying a $6\text{d}\ \mathcal{N}=(2,0)$ theory on a $k$-punctured
# sphere $\mathbb{P}^1 \setminus \{p_1, \dots, p_k\}$ yields a $4\text{d}\
# \mathcal{N}=2$ class-$\mathcal{S}$ SCFT whose $3\text{d}$ mirror magnetic
# quiver glues $k$ Gaiotto--Witten legs $T_{\rho_a}[G^\vee]$ across a common
# central gauge group $G_{\text{hub}}$,
#
# $$
# Q_{\text{star}}\!\left(\rho_1, \dots, \rho_k;\, G_{\text{hub}}\right)
# = \left(\bigotimes_{a=1}^{k} T_{\rho_a}[G^\vee]\right)
# \!\Big/\!\Big/\! G_{\text{hub}}, \quad
# G_{\text{hub}} \in \left\{\mathrm{U}(N),\, \mathrm{SO}(2n),\,
# \mathrm{USp}(2n),\, \mathrm{SO}(2n+1),\, \mathrm{USp}'(2n)\right\}. \tag{3}
# $$
#
# Interior leg balance is not automatic for orthosymplectic B/C/D partitions.
# Every leg vertex and the central hub must satisfy $e_v \ge 0$ (`"Good"`),
# where coupling $n_{\text{half}}^{(a)}$ fundamental half-hypermultiplets from
# leg $a$ imposes the central balance condition
#
# $$
# e_{\text{hub}} = \begin{cases}
# \displaystyle \sum_{a=1}^{k} n_{\text{half}}^{(a)} - 2N \ge 0,
# & G_{\text{hub}} = \mathrm{U}(N), \\[8pt]
# \displaystyle \frac{1}{2}\sum_{a=1}^{k} n_{\text{half}}^{(a)} - N \pm 1 \ge 0,
# & G_{\text{hub}} = \mathrm{SO}(N)\ (+1)\ \text{or}\ \mathrm{USp}(N)\ (-1).
# \end{cases} \tag{4}
# $$
#
# Chacaltana--Distler $D_n$ punctures realize the exceptional minimal-orbit
# closures $\overline{\mathcal{O}}_{\min}(E_{6,7,8})$ as pure orthosymplectic
# star quivers centered on $\mathrm{USp}(4)$, $\mathrm{SO}(6)$, and
# $\mathrm{SO}(8)$, matching the unitary $E_{6,7,8}^{(1)}$ Coulomb dimensions
# ($11, 17, 29$) and $t^1$ adjoint characters ($78, 133, 248$).

# %%
# 2A. Gluing T_rho[G] tails across all 5 central gauge node types via both
#     mq.star_quiver(...) and mq.TRhoSigmaMerger.merge(...)
star_u_e6 = mq.star_quiver([[1, 1, 1], [1, 1, 1], [1, 1, 1]], "U")
star_usp_e6 = mq.TRhoSigmaMerger.merge(
    [[1, 1, 1, 1, 1], [1, 1, 1, 1, 1], [3, 1, 1]], central_node_type="USp"
)
star_so_even_e7 = mq.star_quiver(
    [[1] * 6, [1] * 6, [3, 1, 1, 1]], central_node_type="SO_even"
)
star_so_even_e8 = mq.star_quiver(
    [[1] * 8, [1] * 8, [5, 3]], central_node_type="SO_even"
)
star_so_odd = mq.TRhoSigmaMerger.merge(
    [[2, 2], [2, 2], [2, 2], [2, 2]], central_node_type="SO_odd"
)
star_usp_prime = mq.star_quiver(
    [[2, 2, 2], [2, 2, 2], [2, 2, 2]], central_node_type="USp_prime"
)

five_hub_benchmarks = [
    ("U (E6^(1))", star_u_e6, 11, 1, [[1, 1, 1]] * 3),
    ("USp (E6_OS)", star_usp_e6, 11, 1, [[1] * 5, [1] * 5, [3, 1, 1]]),
    (
        "SO_even (E7_OS)",
        star_so_even_e7,
        17,
        1,
        [[1] * 6, [1] * 6, [3, 1, 1, 1]],
    ),
    ("SO_odd (SO(5))", star_so_odd, 6, 2, [[2, 2]] * 4),
    ("USp_prime (USp'(6))", star_usp_prime, 12, 3, [[2, 2, 2]] * 3),
]

for label, q_star, exp_cb, exp_hb, exp_parts in five_hub_benchmarks:
    assert q_star.is_good and q_star.is_star_shaped()
    assert q_star.dim_cb() == exp_cb and q_star.dim_hb() == exp_hb
    recovered = mq.get_generating_partitions(q_star)
    assert sorted(recovered) == sorted(exp_parts)
    print(
        f"{label:<20} -> nodes={q_star.n:>2}, dim_CB={q_star.dim_cb():>2}, "
        f"dim_HB={q_star.dim_hb()}, legs={mq.get_legs_lengths(q_star)}"
    )

# Cross-check unitary vs orthosymplectic E6, E7, E8 Coulomb branch t^1 irreps
assert star_u_e6.coulomb_hs(order=1, refined=False).coeff(1) == 78
assert star_usp_e6.coulomb_hs(order=1, refined=False).coeff(1) == 78
assert star_so_even_e7.coulomb_hs(order=1, refined=False).coeff(1) == 133
assert star_so_even_e8.coulomb_hs(order=1, refined=False).coeff(1) == 248

mq.plot_quivers(
    [q for _, q, _, _, _ in five_hub_benchmarks],
    titles=[lbl for lbl, _, _, _, _ in five_hub_benchmarks],
    cols=3,
    node_size=240,
    font_size=7,
    figsize=(13.5, 6.5),
)

# %% [markdown]
# ### Exhaustive Search: `StarQuiverDatabase` & `E7`/`E8` Databases
#
# Enumerating all `"Good"`, non-scaled-affine star quivers at fixed central
# dimension $N$ and puncture count $k$ is handled by `mq.star_quiver_database`
# (`mq.StarQuiverDatabase`), alongside the three-puncture class-$\mathcal{S}$
# generators `mq.e7_quiver_database` (`mq.E7QuiverDatabase`) and
# `mq.e8_quiver_database` (`mq.E8QuiverDatabase`). Each database pre-evaluates
# single-tail metrics $(n_{\text{half}}, \Delta\dim\mathcal{M}_H,
# \Delta\dim\mathcal{M}_C)$, filters interior leg balance and
# Lusztig/Spaltenstein partition collapses at initialization, and exposes
# `as_quivers=True/False`, `.iter_quivers()`, `.iter_partitions()`,
# `.to_quivers()`, `.to_partitions()`, and `.count()`.

# %%
# 1. Orthosymplectic StarQuiverDatabase on SO(8) with dimension bounds
so8_db = mq.star_quiver_database(
    N=8,
    k=3,
    min_hb=1,
    max_hb=6,
    min_cb=28,
    max_cb=35,
    central_node_type="SO_even",
)
so8_quivers = so8_db.to_quivers()
so8_parts = so8_db.to_partitions()
assert so8_db.count() == len(so8_quivers) == len(so8_parts) == 5
assert all(q.is_good and not q.is_scaled_affine() for q in so8_quivers)

# Verify as_quivers=False iteration mode on StarQuiverDatabase
so8_part_db = mq.StarQuiverDatabase(
    N=8, k=3, min_hb=1, max_hb=2, central_node_type="SO_even", as_quivers=False
)
raw_configs = list(so8_part_db)
assert raw_configs == list(so8_part_db.iter_partitions())
assert len(list(so8_part_db.iter_quivers())) == len(raw_configs) == 3
print(so8_db.summary())

# 2. Unitary and orthosymplectic E7 and E8 specialized databases
e7_u6 = mq.e7_quiver_database(N=6, min_hb=3, max_hb=5)
e8_u8 = mq.E8QuiverDatabase(N=8, max_hb=5)
e7_os6 = mq.E7QuiverDatabase(N=6, central_node_type="SO_even")
e8_os8 = mq.e8_quiver_database(N=8, central_node_type="SO_even")

assert e7_u6.count() == 3 and e8_u8.count() == 1
assert e7_os6.count() == 1 and e7_os6[0].is_isomorphic(star_so_even_e7)
assert e8_os8.count() == 1 and e8_os8[0].is_isomorphic(star_so_even_e8)
print(
    f"E7(U(6), 3<=HB<=5): {e7_u6.count()} quivers | "
    f"E8(U(8), HB<=5): {e8_u8.count()} quiver | "
    f"E7(SO(6)): {e7_os6.count()} | E8(SO(8)): {e8_os8.count()}"
)

mq.e7_quiver_database(N=6, min_hb=1, max_hb=6)

# %% [markdown]
# ### General-$n$ Connected Quivers: `ConnectedQuiverDatabase` & Multigraphs
#
# Beyond star-shaped topologies, `mq.generate_connected_multigraphs` and
# `mq.connected_quiver_database` (`mq.ConnectedQuiverDatabase`) enumerate
# non-isomorphic connected multigraphs and Gaiotto--Witten admissible
# $3\text{d}\ \mathcal{N}=4$ unitary quivers for arbitrary vertex count
# $n \ge 1$ via McKay canonical vertex augmentation and $\mathrm{Aut}(G)$
# orbit pruning, without NetworkX graph-atlas ceilings ($n \le 7$). Optional
# parameters restrict cycle rank (`max_loops=0` for trees), edge multiplicity
# (`max_edges`, `max_total_edges`), flavor framing (`with_flavors`,
# `canonical_flavors`), and quaternionic moduli-space dimensions.

# %%
trees_n8 = list(mq.generate_connected_multigraphs(8, max_edges=1, max_loops=0))
conn_n8 = mq.connected_quiver_database(
    8, max_rank=3, max_edges=1, max_loops=0
)
conn_framed = mq.connected_quiver_database(
    4, max_rank=2, max_edges=2, with_flavors=True, canonical_flavors=True
)
assert len(trees_n8) == 23 and len(conn_n8) == 16 and len(conn_framed) == 406
print(
    f"n=8 unlabeled trees: {len(trees_n8)} topologies -> "
    f"{len(conn_n8)} good unitary quivers"
)
print(
    f"n=4 canonical framed (r<=2, w<=2): "
    f"{len(conn_framed)} good unitary quivers"
)

# %% [markdown]
# ## 3. Out-of-Core `DiskQueue` & Parallel BFS Worker Pipelines
#
# Star-shaped magnetic quivers are not closed under Fayet--Iliopoulos or affine
# slice subtraction. Subtracting a subquiver from a star theory $Q_0 \in
# \mathcal{S}_h$ at fixed $\dim_{\mathbb{H}}\mathcal{M}_H = h$ can split the
# central vertex into a two-junction tree or cyclic intermediate quiver
# $Q_1 \notin \mathcal{S}_h$, which then deforms back into a star-shaped theory
# $Q_d \in \mathcal{S}_h$ along a multi-step chain
#
# $$
# Q_0 \in \mathcal{S}_h \;\xrightarrow{\;\delta_1\;}\; Q_1 \notin \mathcal{S}_h
# \;\xrightarrow{\;\delta_2\;}\; \cdots \;\xrightarrow{\;\delta_d\;}\;
# Q_d \in \mathcal{S}_h, \qquad 1 \le d \le d_{\max} + 1,
# \qquad \dim_{\mathbb{H}}\mathcal{M}_H(Q_m) = h. \tag{5}
# $$
#
# Setting $d_{\max} = 0$ severs every such composite transition. Across
# distributed BFS layers, deduplicating quiver states modulo transient
# rebalancing markers relies on the canonical Weisfeiler--Lehman hash
#
# $$
# \mathrm{id}(Q)
# = \mathcal{H}_{\text{WL}}\!\left(Q\big|_{\text{rebal}=0}\right),
# \qquad Q \cong Q' \implies \mathrm{id}(Q) = \mathrm{id}(Q'). \tag{6}
# $$
#
# `mq.disk_queue` (`mq.DiskQueue`) streams frontier states between two
# disk-backed layer files (`enqueue`, `swap_layers`, `fetch_batch`, `cleanup`)
# inside a self-managed temporary directory, while `mq.get_quiver_id`,
# `mq.process_hb_seeds`, `mq.expand_batch`, `mq.run_bfs_pipeline`,
# `mq.save_database_graph`, `mq.load_database_graph`, and `mq.load_visited_ids`
# persist and query atomic JSON `DatabaseGraph` transition webs.

# %%
# 3A. Self-contained DiskQueue layer lifecycle & canonical WL hashing
dq_demo = mq.disk_queue(N=5, hb=2)
e7_n5_seeds = mq.e7_quiver_database(N=5, min_hb=2, max_hb=2).to_quivers()
assert len(e7_n5_seeds) == 1
seed_e7_n5 = e7_n5_seeds[0]

# Verify get_quiver_id invariance under node permutation and rebalancing flags
rebalanced_copy = seed_e7_n5.copy()
rebalanced_copy[0].is_rebalancing = True
assert mq.get_quiver_id(seed_e7_n5) == mq.get_quiver_id(rebalanced_copy)
assert mq.get_quiver_id(seed_e7_n5) != mq.get_quiver_id(
    rebalanced_copy, include_rebalancing=True
)

# Enqueue items into 'next', rotate into 'current', stream batches, and clean up
for item_idx, q_item in enumerate(mq.e7_quiver_database(N=6).to_quivers()):
    dq_demo.enqueue((q_item, 0, mq.get_quiver_id(q_item), f"seed_{item_idx}"))

assert len(dq_demo) == 4
assert dq_demo.swap_layers() is True

batch_a = dq_demo.fetch_batch(batch_size=3)
batch_b = dq_demo.fetch_batch(batch_size=3)
batch_empty = dq_demo.fetch_batch(batch_size=3)
assert len(batch_a) == 3 and len(batch_b) == 1 and batch_empty == []
assert dq_demo.swap_layers() is False
dq_demo.cleanup()
print(
    f"DiskQueue lifecycle verified: fetched {len(batch_a)} + {len(batch_b)} "
    f"records; seed WL ID = {mq.get_quiver_id(seed_e7_n5)}"
)

# %%
# 3B. Fixed-HB seed expansion (process_hb_seeds) & atomic JSON persistence
with mq.DiskQueue(N=5, hb=2) as workspace_dq:
    status_msg = mq.process_hb_seeds(
        hb=2,
        seeds=[seed_e7_n5],
        current_max_depth=1,
        output_dir=workspace_dq,
    )
    print(status_msg.strip())

    hb2_json = workspace_dq.path_for("dataquiver_hb2.json")
    visited_set = mq.load_visited_ids(hb2_json)
    loaded_db = mq.load_database_graph(hb2_json)

    assert len(visited_set) == loaded_db.number_of_nodes() == 4
    assert loaded_db.number_of_edges() == 4

    # Atomic round-trip save/load into a secondary snapshot file
    snapshot_json = workspace_dq.path_for("snapshot_hb2.json")
    mq.save_database_graph(loaded_db, snapshot_json)
    reloaded_db = mq.database_graph(snapshot_json)
    assert set(reloaded_db.nodes()) == visited_set
    assert len(reloaded_db.transitions()) == 4

print(reloaded_db.summary())
reloaded_db.copy()

# %%
# 3C. Explicit DiskQueue + expand_batch loop vs parallel run_bfs_pipeline
#     Comparing d_max = 0 (direct star-to-star) vs d_max = 1 (non-star tunnels)
manual_db = mq.database_graph()
seed_id = manual_db.add_quiver(seed_e7_n5, dim_hb=2)
seen_stars = {seed_id}
seen_tunnels: set[tuple[str, str | None]] = set()

with mq.disk_queue(N=5, hb=2) as bfs_dq:
    bfs_dq.enqueue((seed_e7_n5, 0, seed_id, ""))
    layer_idx = 0
    while bfs_dq.swap_layers():
        layer_idx += 1
        while True:
            frontier_chunk = bfs_dq.fetch_batch(batch_size=4)
            if not frontier_chunk:
                break
            records = mq.expand_batch((frontier_chunk, 5, 2, 1))
            for rec in records:
                rid = mq.get_quiver_id(rec["res_q"])
                if rec["type"] == "star":
                    if rid not in seen_stars:
                        manual_db.add_quiver(rec["res_q"], dim_hb=2)
                        seen_stars.add(rid)
                        bfs_dq.enqueue((rec["res_q"], 0, rid, ""))
                    p_id = rec["parent_id"]
                    e_name, e_mult = rec["edge_info"]
                    if p_id:
                        manual_db.add_transition(p_id, rid, e_name, e_mult)
                else:
                    t_pair = (rid, rec["ancestor_id"])
                    if t_pair not in seen_tunnels:
                        seen_tunnels.add(t_pair)
                        bfs_dq.enqueue(
                            (
                                rec["res_q"],
                                rec["new_depth"],
                                rec["ancestor_id"],
                                rec["new_path_str"],
                            )
                        )

# Compare against d_max = 0 and parallel workers=2 run_bfs_pipeline
direct_only_db = mq.run_bfs_pipeline([seed_e7_n5], max_tunnel_depth=0)
parallel_tunnel_db = mq.run_bfs_pipeline(
    [seed_e7_n5], max_tunnel_depth=1, batch_size=4, workers=2
)

assert direct_only_db.number_of_nodes() == 2
assert direct_only_db.number_of_edges() == 1
assert manual_db.number_of_nodes() == parallel_tunnel_db.number_of_nodes() == 4
assert manual_db.number_of_edges() == parallel_tunnel_db.number_of_edges() == 4

tunnel_moves = [
    deform
    for _, _, deform, _ in parallel_tunnel_db.transitions()
    if "->" in deform
]
print(
    f"Direct star-to-star (d_max=0): {direct_only_db.number_of_nodes()} stars, "
    f"{direct_only_db.number_of_edges()} edges"
)
print(
    f"With depth-1 tunnels (d_max=1): {parallel_tunnel_db.number_of_nodes()} "
    f"stars, {parallel_tunnel_db.number_of_edges()} edges "
    f"({len(tunnel_moves)} tunnel transitions: {tunnel_moves})"
)

discovered_quivers = parallel_tunnel_db.quiver_list()
mq.plot_quivers(
    discovered_quivers[:6],
    titles=[
        f"Q{idx} (dim_CB={q.dim_cb()}, dim_HB={q.dim_hb()})"
        for idx, q in enumerate(discovered_quivers[:6])
    ],
    cols=3,
    node_size=230,
    font_size=7,
    figsize=(13.5, 6.2),
)

mq.run_bfs_pipeline([seed_e7_n5], max_tunnel_depth=1, batch_size=4, workers=2)
