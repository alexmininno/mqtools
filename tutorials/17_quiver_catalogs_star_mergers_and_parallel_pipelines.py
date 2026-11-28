"""Tutorial 17: Quiver catalogs, star mergers, and parallel BFS pipelines."""

# %% [markdown]
# # Tutorial 17: Quiver Catalogs, Star Mergers, and Parallel Pipelines
#
# Exploring moduli-space Hasse diagrams and class-$\mathcal{S}$ magnetic quivers
# requires structured template libraries, multi-leg star mergers, and
# out-of-core breadth-first deformation pipelines. `mqtools` provides sliceable
# catalogs of finite, affine, and quotient quivers, Gaiotto--Witten $T_\rho[G]$
# star mergers, McKay multigraph enumerators, and disk-backed parallel BFS
# workers.
#
# ## 1. Finite and Untwisted Affine Dynkin Quiver Templates
#
# Given a simple Lie algebra $\mathfrak{g}$ of rank $r$ with extended Cartan
# matrix $A_{ij}^{\text{aff}}$, the untwisted affine Dynkin quiver
# $Q(\mathfrak{g}^{(1)})$ assigns dual Kac comarks $a_i^\vee$ as
# $\mathrm{U}(a_i^\vee)$ node ranks (while the finite template $Q(\mathfrak{g})$
# omits the affine root $\alpha_0$), satisfying
# $$
# \sum_{j=0}^{r} A_{ij}^{\text{aff}} \, a_j^\vee = 0 \, , \qquad a_0^\vee = 1
# \, , \qquad \dim_{\mathbb{H}} \mathcal{M}_C(Q(\mathfrak{g}^{(1)}))
# = \sum_{i=0}^{r} a_i^\vee - 1 = h^\vee(\mathfrak{g}) - 1 \, . \tag{1}
# $$
# Over all seven Cartan--Killing families, every gauge node in
# $Q(\mathfrak{g}^{(1)})$ has zero excess ($e_i = 0$) and its Coulomb branch
# realizes the minimal nilpotent orbit closure
# $\overline{\mathcal{O}}_{\min}(\mathfrak{g})$ with $t^1$ coefficient
# $\dim(\mathfrak{g})$.

# %%
import tempfile
from pathlib import Path

import mqtools as mq


fin_e6 = mq.dynkin_quiver("E6")
fin_so9 = mq.dynkin_quiver("SO(9)")
fin_f4 = mq.dynkin_quiver(("F", 4))

aff_e8 = mq.affine_dynkin_quiver("E8")
aff_f4 = mq.affine_dynkin_quiver("F4^(1)")
aff_g2 = mq.affine_dynkin_quiver("G", 2)
aff_so8_k2 = mq.affine_dynkin_quiver(("D", 4), k=2)

for alg_label in ("D4", "E6", "B3", "C3", "F4", "G2"):
    q_aff = mq.affine_dynkin_quiver(alg_label)
    h_dual = mq.dual_coxeter_number(alg_label)
    dim_g = mq.dim_of(alg_label)
    ord_eval = 2 if alg_label in ("F4", "G2") else 1
    hs_cb = q_aff.coulomb_hs(order=ord_eval, refined=False)
    print(
        f"{alg_label}^(1): nodes={q_aff.n}, dim_CB={q_aff.dim_cb} "
        f"(h^v-1={h_dual - 1}), t^1={hs_cb.coeff(1)} (dim={dim_g})"
    )

print(
    f"Scaled D4^(1) k=2: {aff_so8_k2.is_scaled_affine()} | "
    f"dim_CB(E8, F4, G2)=({aff_e8.dim_cb}, {aff_f4.dim_cb}, "
    f"{aff_g2.dim_cb})"
)
aff_f4  # noqa: B018

# %% [markdown]
# ## 2. Unitary and Orthosymplectic Quotient Quiver Templates
#
# Along external quiver legs, Kraft--Procesi degenerations require hyperkähler
# quotient templates $Q_{\text{quot}}(G)$ describing $G / \mathrm{U}(1)$
# slices. For $G = \mathrm{SU}(n)$, the unitary quotient template takes the
# palindromic linear form
# $$
# Q_{\text{quot}}\!\left(\mathrm{SU}(n)\right)
# = \mathrm{U}(1) - \mathrm{U}(2) - \cdots - \mathrm{U}(n)
# - \cdots - \mathrm{U}(2) - \mathrm{U}(1) \, , \qquad
# \dim_{\mathbb{H}} \mathcal{M}_C = n^2 - 1 \, , \tag{2}
# $$
# while `mq.quotient_quiver(..., orthosymplectic=True)` (and `"G2"` by default)
# returns alternating $\mathrm{SO}/\mathrm{USp}$ orthosymplectic quotient
# chains.

# %%
q_quot_su4 = mq.quotient_quiver("SU(4)")
q_quot_usp6 = mq.quotient_quiver(("C", 3))
q_quot_so7 = mq.quotient_quiver("SO(7)")
q_quot_so7_os = mq.quotient_quiver("SO(7)", orthosymplectic=True)
q_quot_g2_os = mq.quotient_quiver("G2")

print(
    f"Quotient SU(4) dim_CB={q_quot_su4.dim_cb} | "
    f"C3 ~= USp(6): {q_quot_usp6.is_isomorphic(mq.quotient_quiver('USp(6)'))}"
)
print(q_quot_so7_os.summary())

mq.plot_quivers(
    [fin_f4, aff_f4, q_quot_su4, q_quot_so7, q_quot_so7_os, q_quot_g2_os],
    titles=[
        "Finite F4",
        "Affine F4^(1) (dim_CB=8)",
        "Quotient SU(4) (dim_CB=15)",
        "Unitary Quotient SO(7)",
        "Orthosymplectic SO(7)_OS",
        "Orthosymplectic G2_OS",
    ],
    cols=3,
    node_size=260,
    font_size=7,
    figsize=(13, 6.2),
)
q_quot_su4  # noqa: B018

# %% [markdown]
# ## 3. Filtering, Slicing, and Indexing `DynkinDiagram` and `QuotientQuivers`
#
# Both the factory functions (`mq.dynkin_quivers`, `mq.quotient_quivers`) and
# their catalog classes (`mq.DynkinDiagram`, `mq.QuotientQuivers`) filter
# templates by `rank_limit`, `algebra`, `min_cb` / `max_cb`, and `min_hb` /
# `max_hb` modulo Weisfeiler--Lehman isomorphism (`unique=True`). Catalogs
# support integer slicing `cat[a:b]` and lookup by Cartan or group string such
# as `cat["SO(10)"]` or `cat["A3"]`.

# %%
fin_cat = mq.dynkin_quivers(
    rank_limit=7, algebra=["SO", "E", "F4"], min_cb=4, max_cb=10
)
quot_classical = mq.quotient_quivers(
    rank_limit=3, algebra=["SU", "USp", "SO"], min_cb=3, max_cb=15
)
quot_os_cat = mq.QuotientQuivers(orthosymplectic=True)

print("Filtered finite Dynkin names :", fin_cat.names)
print(
    f"Slice [1:4] len={len(fin_cat[1:4])} | "
    f"SO(10) ~= D5: {fin_cat['SO(10)'].is_isomorphic(mq.dynkin_quiver('D5'))}"
)
print("Classical quotient names     :", quot_classical.names)
print("Orthosymplectic quotients    :", quot_os_cat.names)
fin_cat  # noqa: B018

# %% [markdown]
# ## 4. Branch-Dimension Filtering and Muted-Warning `AffineDynkinQuivers`
#
# Non-Lagrangian non-simply-laced affine quivers such as $B_r^{(1)}$,
# $F_4^{(1)}$, and $G_2^{(1)}$ have no quiver-computable Higgs branch, so
# `dim_hb` returns `None` and `min_hb` / `max_hb` bounds exclude them from
# filtered `AffineDynkinQuivers` views. When exporting mixed catalogs that
# combine simply-laced and non-simply-laced entries, `with mq.mute_warnings():`
# records `None` fields without emitting diagnostic warnings.

# %%
aff_cat = mq.affine_dynkin_quivers(
    rank_limit=8,
    algebra=["SO", "E", "F", "G"],
    min_cb=8,
    max_cb=18,
    min_hb=1,
    max_hb=2,
)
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

print("Filtered affine catalog :", aff_cat.names)
for row in ef_db_rows:
    print("Exported row            :", row)
aff_cat  # noqa: B018

# %% [markdown]
# ## 5. Class-$\mathcal{S}$ Star-Shaped Quiver Mergers for Classical Hubs
#
# Compactifying a $6\text{d}\;\mathcal{N}=(2,0)$ theory on a $k$-punctured
# sphere produces a $4\text{d}\;\mathcal{N}=2$ class-$\mathcal{S}$ theory whose
# $3\text{d}$ mirror glues $k$ Gaiotto--Witten legs $T_{\rho_a}[G^\vee]$ at
# a central gauge group $G_{\text{hub}}$,
# $$
# Q_{\text{star}}\!\left(\rho_1, \dots, \rho_k;\, G_{\text{hub}}\right)
# = \left(\bigotimes_{a=1}^{k} T_{\rho_a}[G^\vee]\right)
# \!\Big/\!\Big/\! G_{\text{hub}} \, , \tag{3}
# $$
# where coupling $n_{\text{half}}^{(a)}$ fundamental half-hypermultiplets from
# leg $a$ requires the central balance condition
# $$
# e_{\text{hub}} = \begin{cases}
# \displaystyle \sum_{a=1}^{k} n_{\text{half}}^{(a)} - 2N \ge 0 \, ,
# & G_{\text{hub}} = \mathrm{U}(N) \, , \\[8pt]
# \displaystyle \frac{1}{2}\sum_{a=1}^{k} n_{\text{half}}^{(a)} - N \pm 1 \ge 0
# \, , & G_{\text{hub}} = \mathrm{SO}(N)\ (+1)\ \text{or}\ \mathrm{USp}(N)\ (-1)
# \, .
# \end{cases} \tag{4}
# $$
# Chacaltana--Distler $D_n$ punctures realize $\overline{\mathcal{O}}_{\min}(
# E_{6,7,8})$ as orthosymplectic stars centered on $\mathrm{USp}(4)$,
# $\mathrm{SO}(6)$, and $\mathrm{SO}(8)$, matching the unitary Coulomb
# dimensions $(11, 17, 29)$ and $t^1$ adjoint dimensions $(78, 133, 248)$,
# while `central_global_form` and `central_discrete_theta` select disconnected
# orthogonal or Pin hub variants.

# %%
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
star_o6_theta = mq.star_quiver(
    [[1] * 6, [1] * 6, [3, 1, 1, 1]],
    central_node_type="SO_even",
    ortho_global_form="O+",
    central_global_form="O",
    central_discrete_theta="+",
)
print(
    f"O+(6) hub: label={star_o6_theta.nodes[0].label}, "
    f"theta={star_o6_theta.nodes[0].discrete_theta}, "
    f"dim_CB={star_o6_theta.dim_cb}"
)

hub_cases = [
    ("U (E6^(1))", star_u_e6),
    ("USp (E6_OS)", star_usp_e6),
    ("SO_even (E7_OS)", star_so_even_e7),
    ("SO_even (E8_OS)", star_so_even_e8),
    ("SO_odd (SO(5))", star_so_odd),
    ("USp_prime (USp'(6))", star_usp_prime),
]
for label, q_s in hub_cases:
    t1 = q_s.coulomb_hs(order=1, refined=False).coeff(1)
    print(
        f"{label:<20}: nodes={q_s.n:>2}, CB={q_s.dim_cb:>2}, "
        f"HB={q_s.dim_hb}, t^1={t1:>3}, legs={mq.get_legs_lengths(q_s)}"
    )

mq.plot_quivers(
    [q for _, q in hub_cases],
    titles=[lbl for lbl, _ in hub_cases],
    cols=3,
    node_size=230,
    font_size=7,
    figsize=(13.5, 6.4),
)
star_so_even_e7  # noqa: B018

# %% [markdown]
# ## 6. Exhaustive Star Enumeration (`StarQuiverDatabase`, `E7`/`E8` Families)
#
# Enumerating all good, non-scaled-affine star quivers at fixed central
# dimension $N$ and leg count $k$ is performed by `mq.star_quiver_database`
# (`mq.StarQuiverDatabase`), together with the three-puncture
# class-$\mathcal{S}$ catalogs `mq.e7_quiver_database` (`mq.E7QuiverDatabase`)
# and `mq.e8_quiver_database` (`mq.E8QuiverDatabase`). Each database precomputes
# single-leg invariants $(n_{\text{half}}, \Delta\dim\mathcal{M}_H,
# \Delta\dim\mathcal{M}_C)$, prunes Lusztig--Spaltenstein partition collapses,
# and iterates either over `Quiver` objects (`as_quivers=True`) or partition
# tuples (`as_quivers=False`).

# %%
so8_db = mq.star_quiver_database(
    N=8,
    k=3,
    min_hb=1,
    max_hb=6,
    min_cb=28,
    max_cb=35,
    central_node_type="SO_even",
)
so8_part_db = mq.StarQuiverDatabase(
    N=8, k=3, min_hb=1, max_hb=2, central_node_type="SO_even", as_quivers=False
)
e7_u6 = mq.e7_quiver_database(N=6, min_hb=3, max_hb=5)
e8_u8 = mq.E8QuiverDatabase(N=8, max_hb=5)
e7_os6 = mq.E7QuiverDatabase(N=6, central_node_type="SO_even")
e8_os8 = mq.e8_quiver_database(N=8, central_node_type="SO_even")

print(so8_db.summary())
print("SO(8) partition-mode tuples (HB<=2):", len(list(so8_part_db)))
print(
    f"E7(U(6), 3<=HB<=5)={e7_u6.count()} | E8(U(8), HB<=5)={e8_u8.count()} | "
    f"E7(SO(6))={e7_os6.count()} | E8(SO(8))={e8_os8.count()}"
)
e7_u6  # noqa: B018

# %% [markdown]
# ## 7. General-$n$ Multigraphs and `ConnectedQuiverDatabase`
#
# Beyond star topologies, `mq.generate_connected_multigraphs` and
# `mq.connected_quiver_database` (`mq.ConnectedQuiverDatabase`) enumerate
# non-isomorphic connected multigraphs and Gaiotto--Witten good unitary quivers
# for any vertex count $n \ge 1$ via McKay canonical vertex augmentation and
# $\mathrm{Aut}(G)$ orbit pruning, with optional bounds on cycle rank
# (`max_loops=0` for trees), bond multiplicity (`max_edges`), and canonical
# flavor framing (`with_flavors=True, canonical_flavors=True`).

# %%
trees_n8 = list(mq.generate_connected_multigraphs(8, max_edges=1, max_loops=0))
conn_n8 = mq.connected_quiver_database(8, max_rank=3, max_edges=1, max_loops=0)
conn_framed = mq.connected_quiver_database(
    4, max_rank=2, max_edges=2, with_flavors=True, canonical_flavors=True
)

print(
    f"n=8 unlabeled trees: {len(trees_n8)} topologies -> "
    f"{len(conn_n8)} good unframed unitary quivers"
)
print(
    f"n=4 canonical framed (r<=2, w<=2): "
    f"{len(conn_framed)} good unitary quivers"
)
conn_n8  # noqa: B018

# %% [markdown]
# ## 8. Canonical Weisfeiler--Lehman Hashing and Out-of-Core `DiskQueue`
#
# Deduplicating quiver states over breadth-first deformation layers modulo
# transient rebalancing markers relies on the canonical Weisfeiler--Lehman
# identifier
# $$
# \mathrm{id}(Q)
# = \mathcal{H}_{\text{WL}}\!\left(Q\big|_{\text{rebal}=0}\right) \, , \qquad
# Q \cong Q' \implies \mathrm{id}(Q) = \mathrm{id}(Q') \, . \tag{5}
# $$
# `mq.disk_queue` (`mq.DiskQueue`) streams frontier tuples between two
# disk-backed layer files (`enqueue`, `swap_layers`, `fetch_batch`) inside an
# isolated temporary workspace.

# %%
seed_e7_n5 = mq.e7_quiver_database(N=5, min_hb=2, max_hb=2).to_quivers()[0]
rebalanced_copy = seed_e7_n5.copy()
rebalanced_copy[0].is_rebalancing = True

id_base = mq.get_quiver_id(seed_e7_n5)
id_rebal_ignored = mq.get_quiver_id(rebalanced_copy)
id_rebal_kept = mq.get_quiver_id(rebalanced_copy, include_rebalancing=True)

with (
    tempfile.TemporaryDirectory() as tmp_dq_dir,
    mq.DiskQueue(directory=tmp_dq_dir, N=5, hb=2) as dq_demo,
):
    for idx, q_item in enumerate(mq.e7_quiver_database(N=6).to_quivers()):
        dq_demo.enqueue((q_item, 0, mq.get_quiver_id(q_item), f"seed_{idx}"))
    queued_total = len(dq_demo)
    swapped = dq_demo.swap_layers()
    batch_a = dq_demo.fetch_batch(batch_size=3)
    batch_b = dq_demo.fetch_batch(batch_size=3)

print(
    f"WL hash rebal-invariant: {id_base == id_rebal_ignored} | "
    f"rebal-sensitive distinct: {id_base != id_rebal_kept}"
)
print(
    f"DiskQueue queued={queued_total}, swapped={swapped}, "
    f"batches=({len(batch_a)}, {len(batch_b)}), seed_id={id_base}"
)
seed_e7_n5  # noqa: B018

# %% [markdown]
# ## 9. Fixed-Higgs Seed Expansion and Atomic `DatabaseGraph` Persistence
#
# At fixed Higgs-branch dimension $\dim_{\mathbb{H}}\mathcal{M}_H = h$,
# `mq.process_hb_seeds` expands seed quivers and writes a node-link JSON
# `DatabaseGraph` file. `mq.load_visited_ids`, `mq.load_database_graph`, and
# `mq.save_database_graph` query visited WL hashes and persist transition graphs
# between restarts.

# %%
with tempfile.TemporaryDirectory() as tmp_hb_dir:
    mq.process_hb_seeds(
        hb=2,
        seeds=[seed_e7_n5],
        current_max_depth=1,
        output_dir=tmp_hb_dir,
    )
    hb2_json = str(Path(tmp_hb_dir) / "dataquiver_hb2.json")
    visited_set = mq.load_visited_ids(hb2_json)
    loaded_db = mq.load_database_graph(hb2_json)

    snapshot_json = str(Path(tmp_hb_dir) / "snapshot_hb2.json")
    mq.save_database_graph(loaded_db, snapshot_json)
    reloaded_db = mq.database_graph(snapshot_json)

print(
    f"Visited IDs={len(visited_set)} | nodes={reloaded_db.number_of_nodes()} | "
    f"transitions={len(reloaded_db.transitions())}"
)
print(reloaded_db.summary())
reloaded_db  # noqa: B018

# %% [markdown]
# ## 10. Non-Star Deformation Tunnels and Manual `expand_batch` Streaming
#
# Star-shaped magnetic quivers $\mathcal{S}_h$ are not closed under
# Fayet--Iliopoulos or affine slice deformations: subtracting a subquiver from
# $Q_0 \in \mathcal{S}_h$ can split the central hub into a multi-junction or
# cyclic intermediate quiver $Q_1 \notin \mathcal{S}_h$ before a second
# deformation restores star topology along the chain
# $$
# Q_0 \in \mathcal{S}_h \;\xrightarrow{\;\delta_1\;}\; Q_1 \notin \mathcal{S}_h
# \;\xrightarrow{\;\delta_2\;}\; \cdots \;\xrightarrow{\;\delta_d\;}\;
# Q_d \in \mathcal{S}_h \, , \qquad 1 \le d \le d_{\max} + 1 \, . \tag{6}
# $$
# Driving `mq.expand_batch` with `DiskQueue` tracks both discovered star nodes
# and depth-bounded non-star tunnel intermediates.

# %%
manual_db = mq.database_graph()
seed_id = manual_db.add_quiver(seed_e7_n5, dim_hb=2)
seen_stars = {seed_id}
seen_tunnels: set[tuple[str, str | None]] = set()

with (
    tempfile.TemporaryDirectory() as tmp_bfs_dir,
    mq.disk_queue(directory=tmp_bfs_dir, N=5, hb=2) as bfs_dq,
):
    bfs_dq.enqueue((seed_e7_n5, 0, seed_id, ""))
    while bfs_dq.swap_layers():
        while frontier_chunk := bfs_dq.fetch_batch(batch_size=4):
            for rec in mq.expand_batch((frontier_chunk, 5, 2, 1)):
                rid = mq.get_quiver_id(rec["res_q"])
                if rec["type"] == "star":
                    if rid not in seen_stars:
                        manual_db.add_quiver(rec["res_q"], dim_hb=2)
                        seen_stars.add(rid)
                        bfs_dq.enqueue((rec["res_q"], 0, rid, ""))
                    if p_id := rec["parent_id"]:
                        e_name, e_mult = rec["edge_info"]
                        manual_db.add_transition(p_id, rid, e_name, e_mult)
                elif (t_pair := (rid, rec["ancestor_id"])) not in seen_tunnels:
                    seen_tunnels.add(t_pair)
                    bfs_dq.enqueue((
                        rec["res_q"],
                        rec["new_depth"],
                        rec["ancestor_id"],
                        rec["new_path_str"],
                    ))

print(
    f"Manual expand_batch (d_max=1): {manual_db.number_of_nodes()} stars, "
    f"{manual_db.number_of_edges()} edges, {len(seen_tunnels)} tunnel states"
)
manual_db  # noqa: B018

# %% [markdown]
# ## 11. Parallel `run_bfs_pipeline` (`d_max = 0` vs. `d_max = 1`)
#
# `mq.run_bfs_pipeline` automates the out-of-core layer-wise search over
# `workers` parallel executors. Contrasting `max_tunnel_depth=0` against
# `max_tunnel_depth=1` on `seed_e7_n5` shows that forbidding non-star
# intermediates severs three composite transitions and misses half of the
# connected star web.

# %%
with tempfile.TemporaryDirectory() as tmp_pipe_dir:
    direct_only_db = mq.run_bfs_pipeline(
        [seed_e7_n5], max_tunnel_depth=0, directory=tmp_pipe_dir
    )
    parallel_tunnel_db = mq.run_bfs_pipeline(
        [seed_e7_n5],
        max_tunnel_depth=1,
        batch_size=4,
        workers=2,
        directory=tmp_pipe_dir,
    )

tunnel_moves = [
    deform
    for _, _, deform, _ in parallel_tunnel_db.transitions()
    if "->" in deform
]
edges_match = (
    manual_db.number_of_edges() == parallel_tunnel_db.number_of_edges()
)
print(
    f"d_max=0: {direct_only_db.number_of_nodes()} stars, "
    f"{direct_only_db.number_of_edges()} edge | "
    f"d_max=1 (workers=2): {parallel_tunnel_db.number_of_nodes()} stars, "
    f"{parallel_tunnel_db.number_of_edges()} edges | "
    f"manual parity={edges_match}"
)
print("Composite tunnel moves:", tunnel_moves)

discovered_quivers = parallel_tunnel_db.quiver_list()
mq.plot_quivers(
    discovered_quivers,
    titles=[
        f"Q{idx} (CB={q.dim_cb}, HB={q.dim_hb})"
        for idx, q in enumerate(discovered_quivers)
    ],
    cols=4,
    node_size=220,
    font_size=7,
    figsize=(13.5, 3.6),
)
parallel_tunnel_db  # noqa: B018
