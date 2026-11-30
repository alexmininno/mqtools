"""Tutorial 17: Quiver catalogs, star mergers, and parallel BFS pipelines."""

# %% [markdown]
# # Tutorial 17: Quiver Catalogs, Star Mergers, and Parallel Pipelines
#
# Exploring moduli-space Hasse diagrams and magnetic quivers at scale requires
# structured template libraries, multi-leg star constructors, connected
# multigraph enumerators, and out-of-core breadth-first deformation workers.
# `mqtools` organizes these capabilities into three layers: sliceable finite,
# affine, and hyperkähler quotient template catalogs; Gaiotto--Witten
# Class-$\mathcal{S}$ star mergers paired with general star and McKay
# multigraph databases; and disk-backed parallel deformation pipelines that
# tunnel through non-star intermediates.
#
# ## 1. Finite and Untwisted Affine Dynkin Quiver Templates
#
# Given a simple Lie algebra $\mathfrak{g}$ of rank $r$ with extended Cartan
# matrix $A_{ij}^{\text{aff}}$, the untwisted affine Dynkin quiver
# $Q(\mathfrak{g}^{(1)})$ assigns the dual Kac comarks $a_i^\vee$ as
# $\mathrm{U}(a_i^\vee)$ node ranks, whereas the finite template
# $Q(\mathfrak{g})$ deletes the affine root $\alpha_0$ (using either inherited
# dual comarks or uniform $\mathrm{U}(1)$ ranks via `unit_ranks=True`), so that
# $$
# \sum_{j=0}^{r} A_{ij}^{\text{aff}} \, a_j^\vee = 0 \, , \qquad a_0^\vee = 1
# \, , \qquad \dim_{\mathbb{H}} \mathcal{M}_C(Q(\mathfrak{g}^{(1)}))
# = \sum_{i=0}^{r} a_i^\vee - 1 = h^\vee(\mathfrak{g}) - 1 \, . \tag{1}
# $$
# For all seven Cartan--Killing families, every gauge node in
# $Q(\mathfrak{g}^{(1)})$ is balanced ($e_i = 0$) and its Coulomb branch
# reproduces the minimal nilpotent orbit closure
# $\overline{\mathcal{O}}_{\min}(\mathfrak{g})$ with $t^1$ coefficient
# $\dim(\mathfrak{g})$.

# %%
import tempfile
from pathlib import Path

import mqtools as mq


fin_e6 = mq.dynkin_quiver("E6")
fin_e6_unit = mq.dynkin_quiver("E6", unit_ranks=True)
fin_so9 = mq.dynkin_quiver("SO(9)")
fin_f4 = mq.dynkin_quiver(("F", 4))

aff_e8 = mq.affine_dynkin_quiver("E8")
aff_f4 = mq.affine_dynkin_quiver("F4^(1)")
aff_g2 = mq.affine_dynkin_quiver("G", 2)
aff_so8_k2 = mq.affine_dynkin_quiver(("D", 4), k=2)

print(
    f"Finite E6 comarks={list(fin_e6.ranks.values())} (CB={fin_e6.dim_cb}) "
    f"vs unit_ranks={list(fin_e6_unit.ranks.values())} "
    f"(CB={fin_e6_unit.dim_cb})"
)
for alg_label in ("D4", "E6", "B3", "C3", "F4", "G2"):
    q_aff = mq.affine_dynkin_quiver(alg_label)
    h_dual = mq.dual_coxeter_number(alg_label)
    dim_g = mq.dim_of(alg_label)
    hs_cb = q_aff.coulomb_hs(order=1, refined=False)
    print(
        f"{alg_label}^(1): nodes={q_aff.n}, dim_CB={q_aff.dim_cb} "
        f"(h^v-1={h_dual - 1}), t^1={hs_cb.coeff(1)} (dim={dim_g})"
    )
print(
    f"Scaled D4^(1) k=2: {aff_so8_k2.is_scaled_affine()} | "
    f"dim_CB(E8, F4, G2)=({aff_e8.dim_cb}, {aff_f4.dim_cb}, {aff_g2.dim_cb})"
)
aff_f4  # noqa: B018

# %% [markdown]
# ## 2. Unitary, Classical, and Orthosymplectic Quotient Templates
#
# Along external quiver legs, Kraft--Procesi degenerations subtract
# hyperkähler quotient templates $Q_{\text{quot}}(G)$ describing
# $G / \mathrm{U}(1)$ slices. For $G = \mathrm{SU}(n)$, the unitary quotient
# template takes the palindromic linear form
# $$
# Q_{\text{quot}}\!\left(\mathrm{SU}(n)\right)
# = \mathrm{U}(1) - \mathrm{U}(2) - \cdots - \mathrm{U}(n)
# - \cdots - \mathrm{U}(2) - \mathrm{U}(1) \, , \qquad
# \dim_{\mathbb{H}} \mathcal{M}_C = n^2 - 1 \, , \tag{2}
# $$
# whereas classical $\mathrm{USp}(2n)$ and $\mathrm{SO}(m)$ quotients form
# monotonic unitary ramps $\mathrm{U}(1) - \cdots - \mathrm{U}(k)$ and
# `mq.quotient_quiver(..., orthosymplectic=True)` (plus `"G2"` by default)
# constructs alternating $\mathrm{SO}/\mathrm{USp}$ chains. Plotting `fin_f4`
# and `aff_f4` together with these quotient templates displays the oriented
# double Dynkin bonds on $F_4$ and $F_4^{(1)}$.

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
        "Classical Quotient SO(7)",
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
# ## 3. Filtering, Slicing, and Muted-Warning Catalog Queries
#
# Both the factory functions (`mq.dynkin_quivers`, `mq.affine_dynkin_quivers`,
# `mq.quotient_quivers`) and their catalog classes (`mq.DynkinDiagram`,
# `mq.AffineDynkinQuivers`, `mq.QuotientQuivers`) filter templates by
# `rank_limit`, `algebra`, `min_cb` / `max_cb`, and `min_hb` / `max_hb` modulo
# Weisfeiler--Lehman isomorphism (`unique=True`), while supporting integer
# slices `cat[a:b]` and group or Cartan string lookup `cat["SO(10)"]`. Because
# non-Lagrangian non-simply-laced affine quivers such as $B_r^{(1)}$,
# $F_4^{(1)}$, and $G_2^{(1)}$ have no quiver-computable Higgs branch,
# `dim_hb` returns `None` (excluding them from `min_hb` / `max_hb` windows),
# and `with mq.mute_warnings():` exports mixed simply-laced and
# non-simply-laced tables without emitting diagnostic warnings.

# %%
fin_cat = mq.dynkin_quivers(
    rank_limit=7, algebra=["SO", "E", "F4"], min_cb=4, max_cb=10
)
quot_classical = mq.quotient_quivers(
    rank_limit=3, algebra=["SU", "USp", "SO"], min_cb=3, max_cb=15
)
quot_os_cat = mq.QuotientQuivers(orthosymplectic=True)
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
            "hb_t1": (
                hs.to_list() if (hs := q.higgs_hs(order=1)) else None
            ),
        }
        for name, q in full_ef_cat.items()
    ]

print("Filtered finite Dynkin :", fin_cat.names)
print(
    f"Slice [1:4] len={len(fin_cat[1:4])} | "
    f"SO(10) ~= D5: {fin_cat['SO(10)'].is_isomorphic(mq.dynkin_quiver('D5'))}"
)
print("Classical quotients    :", quot_classical.names)
print("OS quotients           :", quot_os_cat.names)
print("Filtered affine (HB>=1):", aff_cat.names)
for row in ef_db_rows:
    print("Muted export row       :", row)
fin_cat  # noqa: B018

# %% [markdown]
# ## 4. Class-$\mathcal{S}$ Star Mergers Across Unitary and Orthosymplectic Hubs
#
# Compactifying a $6\text{d}\;\mathcal{N}=(2,0)$ theory on a genus-$0$,
# $k$-punctured sphere produces a $4\text{d}\;\mathcal{N}=2$ Class-$\mathcal{S}$
# fixture whose $3\text{d}$ mirror glues $k$ Gaiotto--Witten legs
# $T_{\rho_a}[G^\vee]$ at a central gauge group $G_{\text{hub}}$,
# $$
# Q_{\text{star}}\!\left(\rho_1, \dots, \rho_k;\, G_{\text{hub}}\right)
# = \left(\bigotimes_{a=1}^{k} T_{\rho_a}[G^\vee]\right)
# \!\Big/\!\Big/\! G_{\text{hub}} \, , \tag{3}
# $$
# where coupling $n_{\text{half}}^{(a)}$ fundamental half-hypermultiplets from
# leg $a$ imposes the central balance bound
# $$
# e_{\text{hub}} = \begin{cases}
# \displaystyle \sum_{a=1}^{k} n_{\text{half}}^{(a)} - 2N \ge 0 \, ,
# & G_{\text{hub}} = \mathrm{U}(N) \, , \\[8pt]
# \displaystyle \frac{1}{2}\sum_{a=1}^{k} n_{\text{half}}^{(a)} - N \pm 1 \ge 0
# \, , & G_{\text{hub}} = \mathrm{SO}(N)\ (+1)\ \text{or}\ \mathrm{USp}(N)\ (-1)
# \, .
# \end{cases} \tag{4}
# $$
# Chacaltana--Distler punctures realize $\overline{\mathcal{O}}_{\min}(
# E_{6,7,8})$ as orthosymplectic stars centered on $\mathrm{USp}(4)$,
# $\mathrm{SO}(6)$, and $\mathrm{SO}(8)$, matching the unitary Coulomb
# dimensions $(11, 17, 29)$ and $t^1$ adjoint dimensions $(78, 133, 248)$,
# while `ortho_global_form`, `central_global_form`, and
# `central_discrete_theta` select disconnected orthogonal or Pin hub variants.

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
# ## 5. Unframed Class-$\mathcal{S}$ Versus Framed Star Quivers (`Quiver.star`)
#
# Graph-theoretically, `is_star_shaped()` tests whether a quiver is a connected
# simply-laced tree with a single central branching vertex, and
# `get_legs_lengths()` counts the vertices along each branch regardless of
# whether they are gauge or flavor. In an unframed `"Good"` unitary leg
# $\mathrm{U}(N_0) - \mathrm{U}(N_1) - \cdots - \mathrm{U}(N_m)$, the balance
# inequalities $2 N_j \le N_{j-1} + N_{j+1}$ force strict rank convexity
# $N_0 - N_1 \ge N_1 - N_2 \ge \cdots \ge N_m \ge 1$, so every unframed `"Good"`
# unitary star realizes a Class-$\mathcal{S}$ puncture star whose partitions
# $\rho_a \vdash N_0$ are inverted by `get_generating_partitions()` whether the
# quiver is assembled from partitions via `star_quiver` or from explicit ranks
# via `mq.Quiver.star(center, legs)`. Outside unframed Class $\mathcal{S}$,
# `mq.Quiver.star` also builds framed star quivers whose branches combine gauge
# and flavor nodes (realizing either $T_\rho^\sigma$ legs with non-trivial
# $\sigma$ or arbitrary flavor framing without any partition assignment).

# %%
cls_u_star = mq.star_quiver([[1, 1, 1, 1], [1, 1, 1, 1], [2, 1, 1]], "U")
raw_u_cls = mq.Quiver.star(4, [[3, 2, 1], [3, 2, 1], [2, 1]])
gen_u_star = mq.Quiver.star(3, [[4, "[5]"], [2, 1], [2, "[2]"], [1]])
gen_os_star = mq.Quiver.star(
    "SO(6)",
    [["USp(6)", "[SO(10)]"], ["USp(2)", "SO(2)"], ["USp(2)", "SO(2)"]],
    graph_type="OS",
)

print(
    f"Unframed Quiver.star (isomorphic={cls_u_star.is_isomorphic(raw_u_cls)}): "
    f"rho={raw_u_cls.get_generating_partitions()}"
)
print(
    f"Class-S E7_OS Fixture rho : {star_so_even_e7.get_generating_partitions()}"
)
star_comparisons = [
    ("Class-S SU(4) Fixture", cls_u_star),
    ("Framed U(3) Star", gen_u_star),
    ("Class-S E7_OS Fixture", star_so_even_e7),
    ("Framed SO(6) Star", gen_os_star),
]
for label, q_cmp in star_comparisons:
    print(
        f"{label:<24}: {q_cmp.classify_quiver():<4} | "
        f"star={q_cmp.is_star_shaped()} | legs={q_cmp.get_legs_lengths()} | "
        f"CB={q_cmp.dim_cb:>2}, HB={q_cmp.dim_hb:>2}"
    )

mq.plot_quivers(
    [q for _, q in star_comparisons],
    titles=[
        f"{lbl} (CB={q.dim_cb}, HB={q.dim_hb})" for lbl, q in star_comparisons
    ],
    cols=2,
    node_size=240,
    font_size=7,
    figsize=(12.5, 6.2),
)
gen_u_star  # noqa: B018

# %% [markdown]
# ## 6. Exhaustive Star and Orbi-Instanton Catalogs
#
# Enumerating all good, non-scaled-affine Class-$\mathcal{S}$ star quivers at
# fixed central dimension $N$ and leg count $k$ is handled by
# `mq.star_quiver_database` (`mq.StarQuiverDatabase`), together with the
# three-puncture orbi-instanton and Class-$\mathcal{S}$ families
# `mq.e7_quiver_database` (`mq.E7QuiverDatabase`) and `mq.e8_quiver_database`
# (`mq.E8QuiverDatabase`). Each database precomputes single-leg invariants
# $(n_{\text{half}}, \Delta\dim_{\mathbb{H}}\mathcal{M}_H,
# \Delta\dim_{\mathbb{H}}\mathcal{M}_C)$, prunes Lusztig--Spaltenstein
# partition collapses, and iterates either over merged `Quiver` objects
# (`as_quivers=True`) or raw partition tuples (`as_quivers=False`).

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
part_tuples = list(so8_part_db)
print(
    f"SO(8) partition-mode tuples (HB<=2): count={len(part_tuples)}, "
    f"first={part_tuples[0]}"
)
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
# pairwise non-isomorphic connected multigraphs and Gaiotto--Witten good
# unitary quivers for any vertex count $n \ge 1$ via McKay canonical vertex
# augmentation and $\mathrm{Aut}(G)$-orbit pruning, with optional bounds on
# cycle rank (`max_loops=0` for trees), bond multiplicity (`max_edges`), and
# canonical flavor leaves (`with_flavors=True, canonical_flavors=True`).

# %%
trees_n8 = mq.generate_connected_multigraphs(8, max_edges=1, max_loops=0)
conn_n8 = mq.connected_quiver_database(8, max_rank=3, max_edges=1, max_loops=0)
multi_n4 = mq.connected_quiver_database(
    4, max_rank=3, max_edges=2, max_loops=1
)
conn_framed = mq.connected_quiver_database(
    4, max_rank=2, max_edges=2, with_flavors=True, canonical_flavors=True
)

print(
    f"n=8 unlabeled trees: {len(trees_n8)} topologies -> "
    f"{len(conn_n8)} good unframed unitary quivers"
)
print(
    f"n=4 unicyclic multigraphs (r<=3, w<=2): {len(multi_n4)} good | "
    f"n=4 canonical framed (r<=2, w<=2): {len(conn_framed)} good"
)
sample_conn = [conn_n8[-1], multi_n4[1], conn_framed[45]]
mq.plot_quivers(
    sample_conn,
    titles=[
        f"n=8 Two-Hub Tree (CB={conn_n8[-1].dim_cb}, HB={conn_n8[-1].dim_hb})",
        f"n=4 Multigraph Loop (CB={multi_n4[1].dim_cb}, "
        f"HB={multi_n4[1].dim_hb})",
        f"n=4 Framed Multigraph (CB={conn_framed[45].dim_cb}, "
        f"HB={conn_framed[45].dim_hb})",
    ],
    cols=3,
    node_size=250,
    font_size=7,
    figsize=(13, 3.6),
)
conn_n8  # noqa: B018

# %% [markdown]
# ## 8. Canonical Weisfeiler--Lehman Hashing and Out-of-Core `DiskQueue`
#
# Deduplicating quiver states over breadth-first deformation layers modulo
# transient rebalancing flags relies on the canonical Weisfeiler--Lehman
# identifier
# $$
# \mathrm{id}(Q)
# = \mathcal{H}_{\text{WL}}\!\left(Q\big|_{\text{rebal}=0}\right) \, , \qquad
# Q \cong Q' \implies \mathrm{id}(Q) = \mathrm{id}(Q') \, . \tag{5}
# $$
# `mq.disk_queue` (`mq.DiskQueue`) streams frontier tuples between two on-disk
# layer files (`enqueue`, `swap_layers`, `fetch_batch`) inside an isolated
# workspace so memory stays bounded during wide graph expansions.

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
# ## 9. Parallel `run_bfs_pipeline` and Visualizing Non-Star Deformation Tunnels
#
# Star-shaped magnetic quivers $\mathcal{S}_h$ at fixed Higgs dimension
# $\dim_{\mathbb{H}}\mathcal{M}_H = h$ are not closed under Fayet--Iliopoulos
# or Kraft--Procesi subtractions: deforming $Q_0 \in \mathcal{S}_h$ can split
# the central hub into a multi-hub intermediate $Q_1 \notin \mathcal{S}_h$
# before a subsequent subtraction restores star topology along
# $$
# Q_0 \in \mathcal{S}_h \;\xrightarrow{\;\delta_1\;}\; Q_1 \notin \mathcal{S}_h
# \;\xrightarrow{\;\delta_2\;}\; \cdots \;\xrightarrow{\;\delta_d\;}\;
# Q_d \in \mathcal{S}_h \, , \qquad 1 \le d \le d_{\max} + 1 \, . \tag{6}
# $$
# On `seed_e7_n5` ($\dim_{\mathbb{H}}\mathcal{M}_C = 26$,
# $\dim_{\mathbb{H}}\mathcal{M}_H = 2$), subtracting $D_5$ produces a non-star
# intermediate ($\dim_{\mathbb{H}}\mathcal{M}_C = 14$, `is_star_shaped=False`)
# with two degree-$3$ hubs bridged by a rebalancing $\mathrm{U}(2)$ node, and a
# second $D_4$ subtraction collapses that second hub into a $4$-punctured IR
# star ($\dim_{\mathbb{H}}\mathcal{M}_C = 10$). Setting `max_tunnel_depth=1` in
# `mq.run_bfs_pipeline` traverses these non-star tunnels to recover all four
# star endpoints instead of stopping at the two stars visible at
# `max_tunnel_depth=0`.

# %%
with tempfile.TemporaryDirectory() as tmp_pipe_dir:
    direct_only_db = mq.run_bfs_pipeline(
        [seed_e7_n5], max_tunnel_depth=0, directory=tmp_pipe_dir
    )
    parallel_tunnel_db = mq.run_bfs_pipeline(
        [seed_e7_n5], max_tunnel_depth=1, batch_size=4,
        workers=2, directory=tmp_pipe_dir,
    )
d5_match = seed_e7_n5.available_deformations()["D5"]
q_tunnel_d5 = d5_match.apply()
q_star_ir = mq.deform_quiver(q_tunnel_d5, "D4")
tunnel_moves = [
    d for _, _, d, _ in parallel_tunnel_db.transitions() if "->" in d
]
print(
    f"d_max=0: {direct_only_db.number_of_nodes()} stars, "
    f"{direct_only_db.number_of_edges()} edge | "
    f"d_max=1 (workers=2): {parallel_tunnel_db.number_of_nodes()} stars, "
    f"{parallel_tunnel_db.number_of_edges()} edges"
)
print(
    f"D5->D4 tunnel: UV(CB={seed_e7_n5.dim_cb}, "
    f"star={seed_e7_n5.is_star_shaped()}) -> "
    f"Mid(CB={q_tunnel_d5.dim_cb}, star={q_tunnel_d5.is_star_shaped()}) -> "
    f"IR(CB={q_star_ir.dim_cb}, legs={q_star_ir.get_legs_lengths()})"
)
print("Composite tunnel moves:", tunnel_moves)
mq.plot_quivers(
    {
        f"UV E7 Star (CB={seed_e7_n5.dim_cb})": seed_e7_n5,
        f"-D5 Non-Star Two-Hub Tunnel (CB={q_tunnel_d5.dim_cb})": q_tunnel_d5,
        f"-D4 IR 4-Punctured Star (CB={q_star_ir.dim_cb})": q_star_ir,
    },
    cols=3,
    node_color=[
        d5_match.color_maps()[0],
        {(1, 2, 3): "red!65", 8: "orange!65", 6: "green!50"},
        {"rebalancing": "orange!65"},
    ],
    node_size=225,
    font_size=7,
    figsize=(13.5, 3.8),
)
mq.plot_quivers(
    {
        f"Endpoint Q{i} (CB={q.dim_cb}, HB={q.dim_hb})": q
        for i, q in enumerate(parallel_tunnel_db.quiver_list())
    },
    cols=4,
    node_size=215,
    font_size=7,
    figsize=(13.5, 3.5),
)
parallel_tunnel_db  # noqa: B018

# %% [markdown]
# ## 10. `process_hb_seeds` Checkpoints and `DatabaseGraph` Persistence
#
# For fixed-Higgs scans at $\dim_{\mathbb{H}}\mathcal{M}_H = h$,
# `mq.process_hb_seeds` expands seed lists and writes an atomic node-link JSON
# checkpoint `dataquiver_hb{h}.json`. `mq.load_visited_ids` inspects committed
# Weisfeiler--Lehman hashes without reconstructing the full graph,
# `mq.save_database_graph` and `mq.load_database_graph` (`mq.database_graph`)
# round-trip transition networks to disk, and wrapping the stored quivers in
# `mq.QuiverRecord` entries converts any `DatabaseGraph` into an indexed
# `mq.QuiverDatabase`.

# %%
seed_e6_k2 = mq.affine_dynkin_quiver("E6", k=2)
with tempfile.TemporaryDirectory() as tmp_hb_dir:
    mq.process_hb_seeds(
        hb=1,
        seeds=[seed_e6_k2],
        current_max_depth=1,
        rank_limit=4,
        output_dir=tmp_hb_dir,
    )
    hb1_json = str(Path(tmp_hb_dir) / "dataquiver_hb1.json")
    visited_set = mq.load_visited_ids(hb1_json)
    loaded_hb1_db = mq.load_database_graph(hb1_json)

    snapshot_json = str(Path(tmp_hb_dir) / "e7_n5_network.json")
    mq.save_database_graph(parallel_tunnel_db, snapshot_json)
    reloaded_db = mq.database_graph(snapshot_json)

exported_qdb = mq.QuiverDatabase([
    mq.QuiverRecord(
        id=qid,
        quiver=q_obj,
        category="E7_star_tunnel",
        metadata={"out_transitions": reloaded_db.out_degree(qid)},
    )
    for qid, q_obj in reloaded_db.quivers().items()
])

print(
    f"HB=1 checkpoint: visited={len(visited_set)}, "
    f"transitions={len(loaded_hb1_db.transitions())}"
)
print(loaded_hb1_db.summary())
print(
    f"Reloaded HB=2 DatabaseGraph -> QuiverDatabase: "
    f"records={len(exported_qdb)}, ids={[r.id[:8] for r in exported_qdb]}"
)
exported_qdb  # noqa: B018
