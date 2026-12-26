"""Tutorial 17: Quiver catalogs, star mergers, and parallel BFS searches."""

# %% [markdown]
# # Tutorial 17: Quiver Catalogs, Star Mergers, and Parallel BFS Searches
#
# Large scans and machine-learning studies on $3\mathrm{d}\ \mathcal{N}=4$
# moduli spaces require catalogs of non-isomorphic quivers together with their
# subtraction and deformation networks. We construct Dynkin quivers and
# quotient legs in `mqtools` before gluing Gaiotto--Witten $T_\rho[G^\vee]$
# tails into Class $\mathcal{S}$ stars and enumerating connected multigraphs.
# Because intermediate Fayet--Iliopoulos or Kraft--Procesi subtractions can
# split a star hub into two hubs before later steps restore star topology, we
# also run breadth-first searches through non-star intermediates using
# Weisfeiler--Lehman invariants.
#
# ## 1. Finite and Untwisted Affine Dynkin Quivers
#
# Given the extended Cartan matrix $A_{ij}^{(1)}$ of a simple Lie algebra
# $\mathfrak{g}$ of rank $r$, `affine_dynkin_quiver` builds the untwisted
# quiver $Q(\mathfrak{g}^{(1)})$ by assigning the dual comarks $a_i^\vee$ as
# $\mathrm{U}(a_i^\vee)$ gauge ranks, while `dynkin_quiver` drops node $0$
# (with optional `unit_ranks=True`). Normalizing $a_0^\vee = 1$, the right null
# vector of $A^{(1)}$ fixes the Coulomb-branch dimension via
# $$
# \sum_{j=0}^{r} A_{ij}^{(1)} \, a_j^\vee = 0 \, , \qquad a_0^\vee = 1
# \, , \qquad \dim_{\mathbb{H}} \mathcal{M}_C(Q(\mathfrak{g}^{(1)}))
# = \sum_{i=0}^{r} a_i^\vee - 1 = h^\vee(\mathfrak{g}) - 1 \, . \tag{1}
# $$
# Every gauge node of $Q(\mathfrak{g}^{(1)})$ is balanced ($e_i = 0$). Its
# Coulomb branch reproduces the closure
# $\overline{\mathcal{O}}_{\min}(\mathfrak{g})$ of the minimal nilpotent orbit
# with $t^1$ coefficient $\dim(\mathfrak{g})$, whereas integer multiples
# $k \cdot a_i^\vee$ ($k > 1$) are detected by `.is_scaled_affine()`.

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
# ## 2. Unitary, Classical, and Orthosymplectic Quotient Legs
#
# Hyperkähler quotients along external legs subtract the legs
# $Q_{\text{quot}}(G)$ built by `quotient_quiver`. For $G = \mathrm{SU}(n)$,
# $Q_{\text{quot}}(G)$ is the palindromic chain
# $$
# Q_{\text{quot}}\!\left(\mathrm{SU}(n)\right)
# = \mathrm{U}(1) - \mathrm{U}(2) - \cdots - \mathrm{U}(n)
# - \cdots - \mathrm{U}(2) - \mathrm{U}(1) \, , \qquad
# \dim_{\mathbb{H}} \mathcal{M}_C = n^2 - 1 \, , \tag{2}
# $$
# whereas $\mathrm{USp}(2r)$ and $\mathrm{SO}(m)$ quotients give monotonic
# unitary chains $\mathrm{U}(1) - \cdots - \mathrm{U}(k)$ (or alternating
# $\mathrm{SO}/\mathrm{USp}$ chains when `orthosymplectic=True`).
#
# We plot these quotient legs below together with the oriented $(2, 1)$ bonds
# of $F_4$ and $F_4^{(1)}$.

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
# ## 3. Filtering, Slicing, and `mute_warnings` on Quiver Catalogs
#
# The catalog routines `dynkin_quivers` and `affine_dynkin_quivers` (together
# with `quotient_quivers`) filter families by Cartan label or rank bound as
# well as windows on $\dim_{\mathbb{H}}\mathcal{M}_C$ and
# $\dim_{\mathbb{H}}\mathcal{M}_H$ up to isomorphism, supporting integer slices
# and Cartan keys. Because non-simply-laced affine quivers such as $F_4^{(1)}$
# and $G_2^{(1)}$ lack a Lagrangian Higgs branch, their Higgs dimension is
# `None`, omitting them whenever a Higgs-dimension bound is imposed. Wrapping
# mixed-catalog queries in `mute_warnings()` suppresses non-Lagrangian warnings
# during table export.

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
# ## 4. Class $\mathcal{S}$ Star Mergers with Unitary and Orthosymplectic Hubs
#
# Compactifying a $6\text{d}\;\mathcal{N}=(2,0)$ theory on a $k$-punctured
# sphere produces a $4\text{d}\;\mathcal{N}=2$ Class $\mathcal{S}$ fixture
# whose $3\text{d}$ mirror (`star_quiver` or `TRhoSigmaMerger.merge`) glues $k$
# puncture tails $T_{\rho_a}[G^\vee]$ onto a central hub $G_{\text{hub}}$
# according to
# $$
# Q_{\text{star}}\!\left(\rho_1, \dots, \rho_k;\, G_{\text{hub}}\right)
# = \left(\bigotimes_{a=1}^{k} T_{\rho_a}[G^\vee]\right)
# \!\Big/\!\Big/\! G_{\text{hub}} \, , \tag{3}
# $$
# where coupling $n_{\text{half}}^{(a)}$ half-hypermultiplets from leg $a$
# imposes the hub balance condition
# $$
# e_{\text{hub}} = \begin{cases}
# \displaystyle \sum_{a=1}^{k} n_{\text{half}}^{(a)} - 2N \ge 0 \, ,
# & G_{\text{hub}} = \mathrm{U}(N) \, , \\[8pt]
# \displaystyle \frac{1}{2}\sum_{a=1}^{k} n_{\text{half}}^{(a)} - N \pm 1 \ge 0
# \, , & G_{\text{hub}} = \mathrm{SO}(N)\ (+1)\ \text{or}\ \mathrm{USp}(N)\ (-1)
# \, .
# \end{cases} \tag{4}
# $$
# With even $N = 2r$ for $\mathrm{USp}$, three-leg orthosymplectic stars with
# hub $\mathrm{USp}(4)$ for $E_6$ and $\mathrm{SO}(6)$ or $\mathrm{SO}(8)$ for
# $E_{7,8}$ (including disconnected forms set by `ortho_global_form` and
# `central_global_form`) realize the minimal nilpotent orbit closures of
# $E_{6,7,8}$ with Coulomb dimensions $(11, 17, 29)$ and $t^1$ coefficients
# $(78, 133, 248)$.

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
# ## 5. Unframed Class $\mathcal{S}$ Stars Versus Framed `Quiver.star`
#
# On any quiver, `is_star_shaped()` tests whether the graph is a connected
# simply-laced tree with at most one vertex of degree $\ge 3$, while
# `get_legs_lengths()` lists the leg lengths. Along a balanced leg
# $\mathrm{U}(N_0) - \mathrm{U}(N_1) - \cdots - \mathrm{U}(N_m)$ of unitary
# nodes without framing, the inequalities $2 N_j \le N_{j-1} + N_{j+1}$ impose
# rank convexity $N_0 - N_1 \ge N_1 - N_2 \ge \cdots \ge N_m \ge 1$. Every
# balanced star of unitary nodes without framing therefore describes a
# genus-$0$ Class $\mathcal{S}$ fixture. Its puncture partitions
# $\rho_a \vdash N_0$ are recovered by `get_generating_partitions()` regardless
# of how the quiver was built. Flavor framing relaxes rank convexity along the
# tails. We construct both unitary and orthosymplectic stars with
# `Quiver.star`, whose legs combine non-monotonic ranks with fundamental flavor
# nodes.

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
# ## 6. Star and Orbi-Instanton Catalogs
#
# The catalog `star_quiver_database` enumerates good Class $\mathcal{S}$
# stars at central rank $N$ and leg count $k$ (excluding scaled-affine
# quivers), while `e7_quiver_database` and `e8_quiver_database` generate the
# three-leg extensions of $E_7^{(1)}$ and $E_8^{(1)}$ for 6d orbi-instantons.
# Precomputing single-leg dimension shifts prunes Lusztig--Spaltenstein
# collapses before merging `Quiver` entries (or returning partition tuples when
# `as_quivers=False`).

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
# ## 7. Connected Multigraphs and `ConnectedQuiverDatabase`
#
# Beyond star topologies, `generate_connected_multigraphs` enumerates connected
# multigraphs without self-loops on $n \ge 1$ vertices up to isomorphism by
# McKay augmentation, and `connected_quiver_database` assigns balanced
# $\mathrm{U}(N_v)$ ranks modulo graph automorphisms.
#
# Bounds on cycle rank (`max_loops=0` for trees) and bond multiplicity
# (`max_edges`) combine with minimal framing to balance each gauge node when
# `canonical_flavors=True`.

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
# ## 8. Weisfeiler--Lehman Invariants and Isomorphism Modulo Rebalancing
#
# Different deformation sequences can reach the same quiver up to vertex
# relabeling or rebalancing markers. Note that `get_quiver_id` and
# `.is_isomorphic(..., include_rebalancing=False)` identify isomorphic theories
# (ignoring `is_rebalancing` unless `include_rebalancing=True`) through the
# Weisfeiler--Lehman invariant
# $$
# \mathrm{id}(Q)
# = \mathcal{H}_{\text{WL}}\!\left(Q\big|_{\text{rebal}=0}\right) \, , \qquad
# Q \cong Q' \implies \mathrm{id}(Q) = \mathrm{id}(Q') \, . \tag{5}
# $$
#
# Below we inspect the $N = 5$, $\dim_{\mathbb{H}}\mathcal{M}_H = 2$ seed from
# `e7_quiver_database` together with its puncture partitions and rebalancing
# invariance.

# %%
seed_e7_n5 = mq.e7_quiver_database(N=5, min_hb=2, max_hb=2).to_quivers()[0]
rebalanced_copy = seed_e7_n5.copy()
rebalanced_copy[0].is_rebalancing = True

id_base = mq.get_quiver_id(seed_e7_n5)
id_rebal_ignored = mq.get_quiver_id(rebalanced_copy)
id_rebal_kept = mq.get_quiver_id(rebalanced_copy, include_rebalancing=True)
iso_ignored = seed_e7_n5.is_isomorphic(
    rebalanced_copy, include_rebalancing=False
)
iso_kept = seed_e7_n5.is_isomorphic(rebalanced_copy, include_rebalancing=True)

print(
    f"E7 seed (N=5): star={seed_e7_n5.is_star_shaped()}, "
    f"legs={seed_e7_n5.get_legs_lengths()}, "
    f"dims=({seed_e7_n5.dim_cb}, {seed_e7_n5.dim_hb})"
)
print(f"Puncture partitions rho: {seed_e7_n5.get_generating_partitions()}")
print(
    f"Mod rebalancing: WL match={id_base == id_rebal_ignored}, "
    f"is_isomorphic={iso_ignored} | "
    f"with markers: WL match={id_base == id_rebal_kept}, "
    f"is_isomorphic={iso_kept}"
)
seed_e7_n5  # noqa: B018

# %% [markdown]
# ## 9. Parallel `run_bfs_pipeline` and Non-Star Deformation Tunnels
#
# Star topology need not hold at every step of an FI-deformation or
# Kraft--Procesi sequence at fixed $h = \dim_{\mathbb{H}}\mathcal{M}_H$.
# Whenever a subtraction crosses the central hub of $Q_0 \in \mathcal{S}_h$,
# the rebalancing node can bridge two or more legs and produce non-star
# intermediates $Q_1, \dots, Q_{d-1} \notin \mathcal{S}_h$ before a later
# subtraction lands back on $\mathcal{S}_h$ along
# $$
# Q_0 \in \mathcal{S}_h \;\xrightarrow{\;\delta_1\;}\; Q_1 \notin \mathcal{S}_h
# \;\xrightarrow{\;\delta_2\;}\; \cdots \;\xrightarrow{\;\delta_d\;}\;
# Q_d \in \mathcal{S}_h \, , \qquad 1 \le d \le d_{\max} + 1 \, . \tag{6}
# $$
# A scan restricted to $\mathcal{S}_h$ at each step misses these endpoints. On
# the $N = 5$ $E_7$ seed ($\dim_{\mathbb{H}}\mathcal{M}_C = 26$,
# $\dim_{\mathbb{H}}\mathcal{M}_H = 2$), subtracting $2 \cdot D_5$ through the
# $\mathrm{U}(5)$ hub creates a two-hub intermediate at
# $\dim_{\mathbb{H}}\mathcal{M}_C = 14$ bridged by a $\mathrm{U}(2)$
# rebalancing node. Subtracting $D_4$ next collapses the upper hub and restores
# a four-punctured star at $\dim_{\mathbb{H}}\mathcal{M}_C = 10$. Setting
# `max_tunnel_depth=0` in `run_bfs_pipeline` stops at the $2$ stars reached in
# one move, whereas `max_tunnel_depth=1` traverses the two-hub intermediates in
# parallel to recover all $4$ star endpoints. Intermediate generations are
# saved on disk through `DiskQueue`, while composite transitions (such as
# $D_5 \to D_4$) are recorded on the edges of the returned `DatabaseGraph`.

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
# ## 10. `process_hb_seeds` Checkpoints and `DatabaseGraph`
#
# For resumable scans at fixed $\dim_{\mathbb{H}}\mathcal{M}_H = h$,
# `process_hb_seeds` writes the transition network to a JSON checkpoint. We can
# inspect visited hashes with `load_visited_ids` without reading the full
# graph, or save and reload transition graphs through `save_database_graph` and
# `load_database_graph`.
#
# Each quiver in the reloaded graph then populates an indexed `QuiverRecord`
# inside `QuiverDatabase`.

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

# %% [markdown]
# ## 11. Twisted Affine Dynkin Quivers ($E_6^{(2)}$ and $D_4^{(3)}$)
#
# Folding an ADE affine Dynkin diagram by an outer automorphism of order
# $\ell \in \{2, 3\}$ produces a twisted Kac--Moody quiver
# $Q(\mathfrak{g}^{(\ell)})$, whose unitary gauge ranks equal the dual comarks
# $a_i^\vee(\mathfrak{g}^{(\ell)})$ solving
# $$
# \sum_{j=0}^{r_\sigma} A_{ij}^{(\ell)}\, a_j^\vee = 0 \, , \qquad
# \dim_{\mathbb{H}}\mathcal{M}_C\!\left(Q(\mathfrak{g}^{(\ell)})\right)
# = \sum_{i=0}^{r_\sigma} a_i^\vee - 1 \, , \tag{7}
# $$
# where $r_\sigma$ denotes the folded Cartan rank (the number of non-affine
# node orbits under the outer automorphism) and $A_{ij}^{(\ell)}$ is the
# twisted generalized Cartan matrix.
#
# Passing `include_twisted=True` to `AffineDynkinQuivers` adds the order-$2$
# and order-$3$ twisted series together with the untwisted catalog. We build
# $E_6^{(2)}$ ($\dim_{\mathbb{H}}\mathcal{M}_C = 11$) and $D_4^{(3)}$
# ($\dim_{\mathbb{H}}\mathcal{M}_C = 5$) below using `affine_dynkin_quiver`.

# %%
tw_cat = mq.AffineDynkinQuivers(rank_limit=6, include_twisted=True)
tw_names = [n for n in tw_cat.names if "^(2)" in n or "^(3)" in n]
q_e6_tw2 = mq.affine_dynkin_quiver("E6", twist=2)
q_d4_tw3 = mq.affine_dynkin_quiver("D4", twist=3)

print("Twisted affine catalog :", tw_names)
print(
    f"E6^(2): ranks={list(q_e6_tw2.ranks.values())}, CB={q_e6_tw2.dim_cb}, "
    f"t^1={q_e6_tw2.coulomb_hs(order=1).coeff(1)}"
)
print(
    f"D4^(3): ranks={list(q_d4_tw3.ranks.values())}, CB={q_d4_tw3.dim_cb}, "
    f"t^1={q_d4_tw3.coulomb_hs(order=1).coeff(1)}"
)

mq.plot_quivers(
    {
        "Twisted E6^(2) (dim_CB=11)": q_e6_tw2,
        "Twisted D4^(3) (dim_CB=5)": q_d4_tw3,
    },
    cols=2,
    node_size=360,
    font_size=8,
    figsize=(10.4, 3.6),
)

# %% [markdown]
# ## 12. Unitary, Non-Simply-Laced, and Orthosymplectic Elementary Slices
#
# Transverse degenerations in symplectic singularities extend beyond minimal
# orbit closures $\overline{\mathcal{O}}_{\min}(\mathfrak{g})$ to include the
# isolated-singularity families $gb_n$ and $gc_n$ (together with $gd_n$), as
# well as $\mathcal{Y}(d)$ and $\mathcal{J}_{k_1,k_2}$ (arXiv:2504.05373,
# arXiv:2608.06451). Here, `ElementarySliceQuivers` lists unitary and
# non-simply-laced slices while `identify_elementary_slice` recognizes any
# quiver isomorphic to a catalog slice, and `OrthosymplecticSliceQuivers`
# (together with `os_slice_quiver`) constructs alternating
# $\mathrm{SO}/\mathrm{USp}$ slice templates such as orthosymplectic $d_4$.

# %%
es_cat = mq.ElementarySliceQuivers(rank_limit=4)
os_slice_cat = mq.OrthosymplecticSliceQuivers(rank_limit=3)
slice_samples = {
    lbl: mq.elementary_slice_quiver(lbl)
    for lbl in ("gb_2", "gc_1", "Y(4)", "J_{2,3}")
}
q_os_d4 = mq.os_slice_quiver("d4")

print(
    f"ElementarySliceQuivers={es_cat.count()} | "
    f"OrthosymplecticSliceQuivers={os_slice_cat.count()} | "
    f"OS d4: type={q_os_d4.graph_type!r}, CB={q_os_d4.dim_cb}"
)
for lbl, q_sl in slice_samples.items():
    print(
        f"  {lbl:8s}: CB={q_sl.dim_cb}, "
        f"identified={mq.identify_elementary_slice(q_sl)!r}, "
        f"isolated={q_sl.is_isolated_singularity()}"
    )

plot_slices = {
    f"{lbl} (CB={q_sl.dim_cb})": q_sl for lbl, q_sl in slice_samples.items()
}
plot_slices[f"OS d4 (CB={q_os_d4.dim_cb})"] = q_os_d4
mq.plot_quivers(
    plot_slices,
    cols=5,
    node_size=280,
    font_size=7,
    figsize=(14.0, 3.6),
)

# %% [markdown]
# ## 13. Pure-Spinor $\mathrm{Spin}(N)$ SQCD and Hyperkähler Implosion Quivers
#
# Pure-spinor $\mathrm{Spin}(N)$ gauge theories ($n_v = 0$) with $n_s$ spinor
# hypermultiplets for $N \in \{0, 2, 3, 4, 5, 6, 7\}$ admit magnetic quivers or
# multi-cone `QuiverUnion` spaces built by `spin_magnetic_quiver`
# (arXiv:2608.11482), including $5\text{d}$ infinite-coupling realizations
# (`infinite_coupling=True`) for $N \in \{5, 7\}$.
#
# A complementary construction is universal implosion
# $(T^*G_{\mathbb{C}})_{\mathrm{impl}}$ of the hyperkähler cotangent bundle for
# $G \in \{\mathrm{SU}(n), \mathrm{SO}(2n)\}$ (arXiv:2004.09620,
# arXiv:2103.05458), whose quaternionic dimension reads
# $$
# \dim_{\mathbb{H}}(T^*G_{\mathbb{C}})_{\mathrm{impl}}
# = \frac{1}{2}\!\left(\dim G + \operatorname{rank} G\right) \, . \tag{8}
# $$
# For $G = \mathrm{SU}(n)$, `implosion_quiver` replaces the $[n]$ framing on
# $T[\mathrm{SU}(n)]$ by $n$ abelian $\mathrm{U}(1)$ gauge nodes (and attaches
# $n$ $\mathrm{U}(1)$ gauge nodes to the orthosymplectic tail for
# $G = \mathrm{SO}(2n)$). When passed an input quiver carrying an external
# $(1)-\dots-(n)$ unitary leg, such as $E_6^{(1)}$, it implodes that leg into
# $n$ separate $\mathrm{U}(1)$ vertices and reduces
# $\dim_{\mathbb{H}}\mathcal{M}_C$ by $n(n-1)/2$ (arXiv:2112.10825).

# %%
q_spin7_fin = mq.spin_magnetic_quiver(7, n_s=3)
q_spin7_inf = mq.spin_magnetic_quiver(7, n_s=3, infinite_coupling=True)
u_spin7_4 = mq.spin_magnetic_quiver(7, n_s=4, infinite_coupling=True)
q_imp_su3 = mq.implosion_quiver("SU(3)")
q_imp_so6 = mq.implosion_quiver("SO(6)")
q_imp_e6 = mq.implosion_quiver(mq.affine_dynkin_quiver("E6"))

print(
    f"Spin(7) n_s=3: finite CB={q_spin7_fin.dim_cb}, "
    f"infinite CB={q_spin7_inf.dim_cb} | "
    f"n_s=4 infinite: {u_spin7_4.n_cones} cones (CB={u_spin7_4.dim_cb})"
)
print(
    f"Implosion SU(3) CB={q_imp_su3.dim_cb} | SO(6) CB={q_imp_so6.dim_cb} | "
    f"E6^(1) leg implosion CB={q_imp_e6.dim_cb} (11 - 3 = 8)"
)

mq.plot_quivers(
    {
        "Spin(7) n_s=3 Fin (CB=6)": q_spin7_fin,
        "Spin(7) n_s=3 Inf (CB=7)": q_spin7_inf,
        "SU(3) Implosion (CB=5)": q_imp_su3,
        "SO(6) Implosion (CB=9)": q_imp_so6,
        "Imploded E6^(1) (CB=8)": q_imp_e6,
    },
    cols=5,
    node_size=240,
    font_size=7,
    figsize=(14.0, 3.8),
)

# %% [markdown]
# ## 14. Partition Inversion and Hall--Littlewood Star-Quiver Series
#
# For an unframed star quiver with $L$ legs, `get_generating_partitions` reads
# off the partitions $\{\rho_a\}_{a=1}^L$ in $O(L)$ steps, since each unitary
# or orthosymplectic $T_\rho[G]$ leg is fixed by its outward rank differences.
# Here, $L$ counts the legs attached to the center. On the unitary star
# $E_7^{(1)}$ over $\mathrm{U}(4)$ and the $11$-node star $E_7^{\mathrm{OS}}$
# over $\mathrm{SO}(6)$, feeding $\{\rho_a\}_{a=1}^L$ into
# `hilbert_series_star_quiver` sums over the central gauge node alone and gives
# $$
# \mathrm{HS}_{\mathcal{C}}\!\left(E_7^{(1)}; t\right)
# = \mathrm{HS}_{\mathcal{C}}\!\left(E_7^{\mathrm{OS}}; t\right)
# = 1 + 133 t + 7371 t^2 + O(t^3) \, , \tag{9}
# $$
# where the unitary legs invert to $[1^4]$, $[1^4]$, and $[2^2]$, whereas the
# three orthosymplectic legs invert to $[1^6]$, $[1^6]$, and $[3, 1^3]$.
#
# Let us check both star quivers below. In Tutorial 21, we extend
# `hilbert_series_star_quiver` to outer-automorphism twists, genus-$g$ adjoint
# loops, and center quotients.

# %%
q_star_u_e7 = mq.Quiver.star(
    "U(4)", [["U(3)", "U(2)", "U(1)"], ["U(3)", "U(2)", "U(1)"], ["U(2)"]]
)
q_star_os_e7 = mq.Quiver.star(
    "SO(6)",
    [
        ["USp(4)", "SO(4)", "USp(2)", "SO(2)"],
        ["USp(4)", "SO(4)", "USp(2)", "SO(2)"],
        ["USp(2)", "SO(2)"],
    ],
)
parts_star_u = mq.get_generating_partitions(q_star_u_e7)
parts_star_os = mq.get_generating_partitions(q_star_os_e7)
hs_star_u_e7 = mq.hilbert_series_star_quiver(
    "U(4)", parts_star_u, order=2, refined=False
)
hs_star_os_e7 = mq.hilbert_series_star_quiver(
    "SO(6)", parts_star_os, order=2, refined=False
)

print(f"Unitary E7^(1) partitions : {parts_star_u} -> {hs_star_u_e7}")
print(
    f"OS E7 star partitions     : {parts_star_os} -> {hs_star_os_e7} "
    f"(match = {hs_star_u_e7 == hs_star_os_e7 == q_star_u_e7.coulomb_hs(2)})"
)
hs_star_os_e7  # noqa: B018
