"""Tutorial 12: Quiver subtraction, deformations, FI flows, and quotients."""

# %% [markdown]
# # Tutorial 12: Quiver Subtraction, Deformations, FI Flows, and Quotients
#
# Graph-theoretic rank subtractions on a $3\text{d}\ \mathcal{N}=4$ magnetic
# quiver $Q$ encode two distinct physical mechanisms. At fixed Lagrangian
# couplings, Kraft--Procesi affine subtractions (`QuiverSubtraction`,
# `subtract_quiver`, `available_subtractions`) and hyperkähler quotient leg
# subtractions (`quotient_subtract`, `available_quotients`) stratify the
# symplectic leaves $\mathcal{L} \subset \mathcal{M}_C(Q)$ or evaluate quotients
# $\mathcal{M}_C(Q) \mathbin{///} G_F$ of a single theory without conserving
# $\dim_{\mathbb{H}}\mathcal{M}_H(Q)$. By contrast, relevant magnetic
# Fayet--Iliopoulos (FI) and mass deformations (`QuiverDeformer`,
# `deform_quiver`, `available_deformations`) trigger renormalization-group flows
# $Q \to Q_{\text{IR}}$ between distinct superconformal field theories while
# conserving $\Delta\dim_{\mathbb{H}}\mathcal{M}_H(Q) = 0$.
#
# ## 1. Induced Subquivers as First-Class `Quiver` Objects
#
# Every magnetic quiver $Q = (V, E)$ possesses a lattice of induced subgraphs
# $Q_{\text{sub}} \subseteq Q$ obtained by restricting onto a non-empty vertex
# subset $V_{\text{sub}} \subseteq V$ together with all internal edges. Both
# `q.subquivers(...)` and `mq.subquivers(q, ...)` return `SubQuiver` objects
# inheriting from `Quiver`, whose Coulomb-branch dimension and local node
# excesses read
# $$
# \dim_{\mathbb{H}}\mathcal{M}_C(Q_{\text{sub}})
# = \sum_{v \in V_{\text{sub}}^{\text{gauge}}} r_v - n_{\text{decouple}} \, ,
# \qquad
# e_v(Q_{\text{sub}}) = N_{f,v}(Q_{\text{sub}}) - 2 N_v \, , \tag{1}
# $$
# where $n_{\text{decouple}} \in \mathbb{Z}_{\ge 0}$ counts the decoupled
# overall $\mathfrak{u}(1)$ factors across unframed unitary gauge components.
# Because unframed proper subquivers often satisfy $n_H - n_V < 0$, querying
# `.higgs_dim` emits an `MqtoolsWarning` that can be suppressed via
# `warn=False` or `with mq.mute_warnings():`.

# %%
import mqtools as mq


e6_aff = mq.affine_dynkin_quiver("E6")
conn_all = mq.subquivers(e6_aff)
conn_k3 = e6_aff.subquivers(k=3, connected=True)
bounded_2_4 = e6_aff.subquivers(min_nodes=2, max_nodes=4)
disc_all = e6_aff.subquivers(connected=False)

sample_sq = conn_k3[0]
detached_unit = sample_sq.get_quiver(ranks=1)
with mq.mute_warnings():
    defined_hb_subquivers = [sq for sq in conn_k3 if sq.higgs_dim is not None]

print(
    f"E6^(1) (|V|={e6_aff.n}): connected={len(conn_all)}, "
    f"k=3 connected={len(conn_k3)}, 2<=k<=4={len(bounded_2_4)}, "
    f"all non-empty subsets={len(disc_all)}"
)
print(
    f"Sample k=3 SubQuiver: indices={sample_sq.node_indices}, "
    f"dim_cb={int(sample_sq.dim_cb)}, status={sample_sq.status!r}, "
    f"defined k=3 HB count={len(defined_hb_subquivers)}, "
    f"detached unit-rank dim_cb={int(detached_unit.dim_cb)}"
)

mq.plot_quivers(
    {
        "Parent E6^(1)": e6_aff,
        f"k=3 SubQuiver {sample_sq.node_indices}": sample_sq,
        "Unit-Rank Detached Quiver": detached_unit,
    },
    label=["index", "N", "N"],
    node_size=360,
    font_size=7,
    title="Induced SubQuiver Embedding and Detached Unit-Rank Quiver",
)
sample_sq  # noqa: B018

# %% [markdown]
# ## 2. Kraft--Procesi Affine Subtractions and $\mathfrak{u}(1)$ Rebalancing
#
# Elementary transverse slices between adjacent symplectic leaves of
# $\mathcal{M}_C(Q)$ are realized by Kraft--Procesi quiver subtraction
# (Cabrera--Hanany, `arXiv:1803.11205`). Whenever an extended affine Dynkin
# diagram $\mathfrak{g}^{(1)} \subseteq Q$ satisfies $N_i \ge a_i^\vee$ on the
# matched gauge vertices, subtracting the dual Coxeter comarks $a_i^\vee$ and
# attaching a rebalancing node $\mathfrak{u}(1)_{\text{reb}}$ preserves all
# surviving gauge excesses according to
# $$
# N_i' = N_i - a_i^\vee \, , \qquad
# w_{i,\text{reb}} = e_i(Q) - e_i(Q \setminus \mathfrak{g}^{(1)}) \ge 0 \, ,
# \qquad
# \Delta\dim_{\mathbb{H}}\mathcal{M}_C = h^\vee(\mathfrak{g}) - 1 \, . \tag{2}
# $$
# On the $E_6$-shaped $\mathrm{SU}(8) \times \mathrm{SU}(2)$ star quiver
# ($\dim_{\mathbb{H}}\mathcal{M}_C = 18$), `available_subtractions()` detects
# both $E_6^{(1)}$ and $E_7^{(1)}$ minimal degenerations; subtracting
# $E_7^{(1)}$ ($\Delta\dim_{\mathbb{H}}\mathcal{M}_C = 17$) leaves an
# $A_1^{(1)}$ leaf that collapses to the trivial top leaf `Quiver([])` after one
# further $A_1^{(1)}$ step.

# %%
e8_aff = mq.affine_dynkin_quiver("E8")
e7_aff = mq.affine_dynkin_quiver("E7")
a1_aff = mq.affine_dynkin_quiver("A1")

e8_kp = mq.available_subtractions(e8_aff)
q_su8_su2 = mq.star_quiver([[1, 1, 1, 1], [1, 1, 1, 1], [2, 1, 1]])
kp_matches = q_su8_su2.available_subtractions()

leaf_a1 = q_su8_su2.subtract(e7_aff)
leaf_top = mq.subtract_quiver(leaf_a1, "A1^(1)")

a1_iso = leaf_a1.reset_rebalancing().is_isomorphic(a1_aff)
print(f"E8^(1) minimal KP slice      : {e8_kp.transitions}")
print(f"SU(8)xSU(2) star KP slices   : {kp_matches.transitions}")
print(
    f"KP cascade dim_CB            : {int(q_su8_su2.dim_cb)} --(E7^(1))--> "
    f"{int(leaf_a1.dim_cb)} --(A1^(1))--> {int(leaf_top.dim_cb)} "
    f"(top nodes={leaf_top.n}, A1^(1) iso={a1_iso})"
)

mq.plot_quivers(
    {
        "Parent SU(8)xSU(2) (CB=18)": q_su8_su2,
        "After -E7^(1): A1^(1) (CB=1)": leaf_a1,
        "After -A1^(1): Top Leaf (CB=0)": leaf_top,
    },
    node_size=310,
    title="Two-Step Kraft--Procesi Subtraction Cascade",
)
kp_matches  # noqa: B018

# %% [markdown]
# ## 3. Unframing Rules and Non-Simply-Laced Kraft--Procesi Slices
#
# Every subtracted slice in `QuiverSubtraction` is a `"Good"` magnetic quiver
# realizing an elementary conical symplectic slice: either an untwisted affine
# Dynkin quiver $\mathfrak{g}^{(1)}$ ($e_i = 0$) or a two-node multi-edge
# Kleinian quiver $\mathfrak{u}(1) \stackrel{k}{=} \mathfrak{u}(1)$ ($k \ge 3$,
# $e = k - 2 \ge 1 > 0$, labeled $A_{k-1}$ after $\mathbb{C}^2 / \mathbb{Z}_k$
# rather than the finite $A_{k-1}$ Dynkin quiver). Framed unitary quivers are
# converted to unframed form via Crawley--Boevey's $\mathrm{U}(1)$
# flavor-absorption rule before subgraph matching, whereas non-simply-laced
# quivers subtract dual comarks $a_i^\vee$ along directed bonds
# (`arXiv:1908.04245`). Note that `QuiverSubtraction` implements undecorated
# single-node rebalancing (`allow_bad_quivers=False` by default, with two-node
# multi-edge Kleinian slices controlled by `include_kleinian=False`), rather
# than decorated quiver subtraction (`arXiv:2202.01218`) or the decay and
# fission algorithm (`arXiv:2312.05304`).

# %%
framed_a2 = mq.Quiver("(1)-(2)([1])-(2)([1])-(1)")
f4_aff = mq.affine_dynkin_quiver("F4")
g2_aff = mq.affine_dynkin_quiver("G2")

kp_framed_a2 = framed_a2.available_subtractions()
kp_f4 = f4_aff.available_subtractions()
kp_g2 = g2_aff.available_subtractions()

print(
    f"Framed (1)-(2)([1])-(2)([1])-(1) (status={framed_a2.status}, "
    f"CB={int(framed_a2.dim_cb)}) -> {kp_framed_a2.transitions}"
)
print(
    f"F4^(1) (CB={int(f4_aff.dim_cb)}) -> {kp_f4.transitions} | "
    f"G2^(1) (CB={int(g2_aff.dim_cb)}) -> {kp_g2.transitions}"
)

mq.plot_quivers(
    {
        "Framed (1)-(2)([1])-(2)([1])-(1)": framed_a2,
        "Non-Simply-Laced F4^(1)": f4_aff,
        "Non-Simply-Laced G2^(1)": g2_aff,
    },
    node_size=350,
    title="Framed Unitary and Non-Simply-Laced Kraft--Procesi Targets",
)
kp_framed_a2  # noqa: B018

# %% [markdown]
# ## 4. Scaled Dynkin Deformations Conserving the Higgs Branch
#
# Turning on mass or FI parameters in an electric theory deforms its magnetic
# quiver by subtracting a finite or affine template $T$ scaled by an integer
# multiplicity $m \ge 1$ and rebalancing with a $\mathfrak{u}(m)$ gauge node so
# that the Higgs-branch dimension remains invariant,
# $$
# N_i' = N_i - m\, t_i \, , \qquad
# w_{i,\mathfrak{u}(m)} = \frac{e_i(Q) - e_i(Q \setminus m T)}{m}
# \in \mathbb{Z}_{\ge 0} \, , \qquad
# \Delta\dim_{\mathbb{H}}\mathcal{M}_H = 0 \, . \tag{3}
# $$
# `available_deformations` searches single-step scaled templates $m \cdot T$,
# emits an `MqtoolsWarning` if $\Delta e_i$ is not divisible by $m$ before
# applying the complete-Higgsing filter `check_hb=True`, and returns a
# `SubtractionMatchList` indexed by slice name.

# %%
e6_k2 = mq.affine_dynkin_quiver("E6", k=2)
defs_2e6 = mq.available_deformations(e6_k2)

q_min_e7_star = mq.star_quiver([[1, 1, 1, 1], [1, 1, 1, 1], [2, 2]])
d6_flow = mq.deform_quiver(q_min_e7_star, "D6")

print(
    f"2*E6^(1) (CB={int(e6_k2.dim_cb)}, HB={int(e6_k2.dim_hb)}) "
    f"admissible deformations: {defs_2e6.transitions}"
)
print(f"  D5 match : {defs_2e6['D5'].summary()}")
print(
    f"  E6 leg matches={len(defs_2e6.filter('E6').quivers)} | "
    f"E7-star - D6 -> CB={int(d6_flow.dim_cb)}, HB={int(d6_flow.dim_hb)}"
)

mq.plot_quivers(
    {
        "Scaled 2*E6^(1) (CB=23)": e6_k2,
        "2*E6^(1) - 2*D5 (CB=11)": defs_2e6["D5"].apply(),
        "E7-Star Parent (CB=17)": q_min_e7_star,
        "After -D6 Flow (CB=9)": d6_flow,
    },
    node_size=300,
    title="Higgs-Branch-Preserving Scaled Dynkin Deformations",
)
defs_2e6  # noqa: B018

# %% [markdown]
# ## 5. Two-Node Fayet--Iliopoulos Flows and Free Hypermultiplets
#
# Activating complex and real FI parameters $\xi_i$ on a subset of unitary gauge
# vertices $\mathcal{A} \subset V^{\text{gauge}}$ subject to
# $$
# \sum_{i \in \mathcal{A}} N_i\, \xi_i = 0 \, , \tag{4}
# $$
# triggers Higgsing along a non-good subquiver $Q_{\text{sub}}$ whose endpoint
# vertices carry negative excess $e_i = -1$ (Giacomelli--Gledhill--Sabag,
# `arXiv:2411.03425`). For $|\mathcal{A}| = 2$, `deform_fi` handles equal-rank
# $(m, m)$ $A_\ell$ chains, rank-$(m, 2m)$ $D_\ell$ trees, general $(N_u, N_v)$
# branch-and-bound trees, neutral meson loops or decoupled `free_hypers`
# singlets on multi-edges, and unit-rank finite templates (`unit_ranks=True`).

# %%
d6_aff = mq.affine_dynkin_quiver("D6")
fig1_res = e7_aff.deform("D6")
q_so16_su2 = mq.star_quiver([[1] * 6, [3, 3], [2, 2, 1, 1]])
fig2_res = mq.deform_quiver(q_so16_su2, "D5")

tsu4_fi = mq.t_su(4).deform("A2")
klein_fi = mq.Quiver("(1)===(1)").deform(fi_nodes=[0, 1])
d4_unit_fi = mq.affine_dynkin_quiver("D4").deform("D4", unit_ranks=True)

iso_d6_flow = fig1_res.is_isomorphic(d6_aff, include_rebalancing=False)
iso_su8_flow = fig2_res.is_isomorphic(q_su8_su2, include_rebalancing=False)
iso_a2_unit = d4_unit_fi.is_isomorphic(
    mq.affine_dynkin_quiver("A2"), include_rebalancing=False
)
print(f"E7^(1) - D6 -> D6^(1) iso={iso_d6_flow} (CB={int(fig1_res.dim_cb)})")
print(
    f"SO(16)xSU(2) - 2*D5 -> SU(8)xSU(2) iso={iso_su8_flow} "
    f"(CB {int(q_so16_su2.dim_cb)} -> {int(fig2_res.dim_cb)}, "
    f"HB={int(fig2_res.dim_hb)})"
)
print(
    f"T[SU(4)] - A2: free_hypers={tsu4_fi.free_hypers}, "
    f"HB={int(tsu4_fi.dim_hb)} | (1)===(1) FI: n={klein_fi.n}, "
    f"free_hypers={klein_fi.free_hypers} | D4^(1) unit-D4 iso={iso_a2_unit}"
)
tsu4_fi  # noqa: B018

# %% [markdown]
# ## 6. Multi-Node Frozen-Rebalancing Fayet--Iliopoulos Cascades
#
# When $|\mathcal{A}| \ge 3$ unitary gauge nodes participate in (4), the flow
# factors into sequential non-good subtractions in which intermediate
# rebalancing nodes are frozen (`freeze_rebalancing=True`) so later steps do not
# attach spurious edges to earlier $\mathfrak{u}(m_k)$ vertices:
# $$
# \begin{aligned}
# (k,\, n,\, n+k)\ &: \quad -n\, A_{\ell_1}
# \;\xrightarrow{\text{freeze }\mathfrak{u}(n)}\; -k\, A_{\ell_2} \, , \\
# (N_u,\, N_b,\, N_w),\; 2 N_b = N_u + N_w\ &: \quad -N_u\, A_3
# \;\xrightarrow{\text{freeze }\mathfrak{u}(N_u)}\; -(N_b - N_u)\, D_\ell \, ,
# \\
# (A,\, B,\, C,\, D),\; 2 B = A + C + D\ &: \quad -(A{+}C{-}B)\, A_3
# \;\longrightarrow\; -(B{-}A)\, A_3 \;\longrightarrow\; -(B{-}C)\, A_3 \, .
# \end{aligned}
# \tag{5}
# $$
# Both automated `fi_nodes=[...]` (or explicit `{node: xi}` dictionaries) and
# manual `check_hb=False, freeze_rebalancing=True` cascades reproduce these
# flows (`arXiv:2411.03425`, Section 3.2 and Section 3.4).

# %%
e7_from_3node = e8_aff.deform(fi_nodes=[0, 7, 2])
a6_nongood = mq.Quiver("(1)-(1)-(1)-(1)-(1)-(1)")
a3_nongood = mq.Quiver("(1)-(1)-(1)")
mid_32 = e8_aff.deform(
    a6_nongood,
    multiplicity=2,
    mapping={2: 0, 3: 1, 4: 2, 5: 3, 6: 4, 7: 5},
    check_hb=False,
)
e7_manual = mid_32.deform(
    a3_nongood,
    multiplicity=1,
    mapping={0: 0, 1: 1, 2: 2},
    check_hb=False,
    freeze_rebalancing=True,
).reset_rebalancing()

fig3_res = e8_aff.deform(fi_nodes=[2, 3, 4])
q_fig4_parent = mq.star_quiver([[1] * 8, [4, 4], [3, 3, 2]])
fig4_res = q_fig4_parent.deform(fi_nodes=[0, 7, 8, 10])

print(
    f"(1,2,3) FI on E8^(1): auto==E7^(1) is "
    f"{e7_from_3node.is_isomorphic(e7_aff)}, manual CB {int(e8_aff.dim_cb)} -> "
    f"{int(mid_32.dim_cb)} (mid HB={int(mid_32.dim_hb)}) -> "
    f"{int(e7_manual.dim_cb)} (HB={int(e7_manual.dim_hb)})"
)
print(
    f"(3,4,5) tail -> E7^(1) is {fig3_res.is_isomorphic(e7_aff)} | "
    f"4-node (7,8,5,4) junction: CB {int(q_fig4_parent.dim_cb)} -> "
    f"{int(fig4_res.dim_cb)}, iso={fig4_res.is_isomorphic(q_so16_su2)}"
)

mq.plot_quivers(
    {
        "E8^(1) Parent (CB=29)": e8_aff,
        "Mid (-2*A6, CB=17)": mid_32,
        "E7^(1) (-A3, CB=17)": e7_manual,
        "E7^(1) - D6 -> D6^(1)": fig1_res,
        "4-Node Parent (CB=43)": q_fig4_parent,
        "4-Node IR: SO(16)xSU(2)": fig4_res,
    },
    node_size=260,
    font_size=7,
    title="Multi-Node Frozen-Rebalancing Fayet--Iliopoulos Deformations",
)
fig4_res  # noqa: B018

# %% [markdown]
# ## 7. Orbi-Instanton Cascade to Class-$\mathcal{S}$ Star Quivers
#
# At $N = 3$ ($\dim_{\mathbb{H}}\mathcal{M}_H = 3$), sequential 3-node and
# 2-node FI deformations drive the $6\text{d}$ $E_8$ orbi-instanton magnetic
# quiver ($\dim_{\mathbb{H}}\mathcal{M}_C = 57$) through the $E_7$ theory
# ($\dim_{\mathbb{H}}\mathcal{M}_C = 33$) and the Sicilian $T_4$ star quiver
# ($\dim_{\mathbb{H}}\mathcal{M}_C = 21$), traversing two non-star pair-of-pants
# intermediates before re-emerging as a 5-punctured class-$\mathcal{S}$ star
# quiver (`arXiv:2411.03425`, Section 4.3).

# %%
q_e8_orbi = mq.star_quiver([[1] * 9, [3, 3, 3], [5, 4]])
q_e7_flow = mq.deform_quiver(q_e8_orbi, fi_nodes=[1, 10, 7])
q_t4_flow = q_e7_flow.deform(fi_nodes=[1, 7, 4])
q_pants_1 = q_t4_flow.deform(fi_nodes=[1, 7])
q_pants_2 = q_pants_1.deform(fi_nodes=[1, 3])
q_class_s_5p = q_pants_2.deform(fi_nodes=[0, 4])

q_4p_mid = q_su8_su2.deform("A6", multiplicity=1)
q_4p_end = q_4p_mid.deform("A2", multiplicity=3)

cascade = (q_e8_orbi, q_e7_flow, q_t4_flow, q_pants_1, q_pants_2, q_class_s_5p)
print(
    "Orbi-instanton -> Class-S CB dims :",
    [int(q.dim_cb) for q in cascade],
    "| conserved HB dims:",
    [int(q.dim_hb) for q in cascade],
)
print(
    f"Star-shaped flags: {[q.is_star_shaped() for q in cascade]} | "
    f"5-punctured partitions: {q_class_s_5p.get_generating_partitions()}"
)
print(
    f"SU(8)xSU(2) -> 4-punctured star CB: {int(q_su8_su2.dim_cb)} -> "
    f"{int(q_4p_mid.dim_cb)} -> {int(q_4p_end.dim_cb)}"
)

mq.plot_quivers(
    {
        "1. Q_E8 Orbi (CB=57)": q_e8_orbi,
        "2. Q_E7 Flow (CB=33)": q_e7_flow,
        "3. MQ(T_4) Star (CB=21)": q_t4_flow,
        "4. Non-Star Pants 1 (CB=14)": q_pants_1,
        "5. Non-Star Pants 2 (CB=10)": q_pants_2,
        "6. 5-Punctured Star (CB=9)": q_class_s_5p,
    },
    node_size=230,
    font_size=7,
    title="Orbi-Instanton Flow Through Non-Star Pants to a 5-Punctured Star",
)
q_class_s_5p  # noqa: B018

# %% [markdown]
# ## 8. Unitary Hyperkähler Quotients and the Junction Union Rule
#
# Gauging a flavor subgroup $G \subseteq G_F$ on $\mathcal{M}_C(Q)$ produces a
# hyperkähler quotient $\mathcal{M}_C(Q) \mathbin{///} G$ of quaternionic
# dimension $\dim_{\mathbb{H}}\mathcal{M}_C(Q) - \dim G$
# (Hanany--Kalveks--Kumaran, `arXiv:2308.05853`). For $G = \mathrm{SU}(n)$, the
# $(2n - 1)$-node chain $(1 - 2 - \dots - n - \dots - 2 - 1)$ is subtracted from
# an external leg subject to the following selection rules:
# $$
# \begin{aligned}
# &\text{1. External Leg:} &&\text{template leaf maps to a parent gauge leaf }
# (\deg_{\text{gauge}} = 1) \, , \\
# &\text{2. Junction:} &&\deg_{\text{gauge}}(v) > 2 \implies t(v) \le 2 \, , \\
# &\text{3. Union:} &&\mathcal{M}_C(Q) \mathbin{///} \mathrm{SU}(n)
# = \bigcup_{\alpha} \mathcal{M}_C(Q_\alpha) \, .
# \end{aligned}
# \tag{6}
# $$
# When the chain crosses a multivalent hub, `.apply()` returns the disjoint
# union $\bigsqcup_\alpha Q_\alpha$ (`ncc > 1`), whereas `return_all=True` lists
# the individual cones and `keep_connected=True` retains single-branch matches.

# %%
d4_aff = mq.affine_dynkin_quiver("D4")
d4_quots = mq.available_quotients(d4_aff, rank_limit=3)
d4_su2_union = mq.quotient_subtract(d4_aff, "SU(2)")
d4_su2_cones = d4_aff.quotient("SU(2)", return_all=True)

e8_quots = e8_aff.available_quotients(rank_limit=5)
e8_su4_union = e8_quots["SU(4)"].apply()
e8_conn_only = e8_aff.available_quotients(rank_limit=5, keep_connected=True)

print(
    f"D4^(1) /// SU(2): aligned branches={len(d4_quots[0].subquivers)}, "
    f"union ncc={d4_su2_union.ncc}, return_all={len(d4_su2_cones)}"
)
print(
    "E8^(1) unitary quotients:",
    [(m.transition, len(m.subquivers)) for m in e8_quots],
    f"| keep_connected={e8_conn_only.transitions}",
)

mq.plot_quivers(
    {
        "D4^(1) Parent": d4_aff,
        "D4^(1) /// SU(2) (ncc=3)": d4_su2_union,
        "E8^(1) /// SU(4) (ncc=2)": e8_su4_union,
    },
    node_size=280,
    title="Unitary Hyperkähler Quotients and Junction Union Rule",
)
e8_quots  # noqa: B018

# %% [markdown]
# ## 9. Classical $\mathrm{USp}(2n)$ and $\mathrm{SO}(m)$ Quotient Subtractions
#
# Hyperkähler quotients of a unitary quiver by symplectic or orthogonal flavor
# subgroups replace $\mathfrak{u}(1)$ rebalancing with topological surgery at
# the surviving junction vertex $v_J$ of rank $j$:
# $$
# Q \mathbin{///} \mathrm{USp}(2n) : \;
# \mathfrak{u}(j) \longmapsto
# \mathfrak{u}(\lceil j/2 \rceil) \oplus \mathfrak{u}(\lfloor j/2 \rfloor) \, ,
# \qquad
# Q \mathbin{///} \mathrm{SO}(m) : \;
# \text{folds } v_J \text{ onto a short-root directed bond} \, . \tag{7}
# $$
# On $E_8^{(1)}$, quotienting by $\mathrm{USp}(4)$ ($\dim \mathrm{USp}(4) = 10$)
# drops $\dim_{\mathbb{H}}\mathcal{M}_C$ from $29$ to $19$ while splitting
# $\mathfrak{u}(5)$ into $\mathfrak{u}(3) \oplus \mathfrak{u}(2)$
# (`graph_type == "D"`), whereas $E_6^{(1)} \mathbin{///} \mathrm{SO}(3)$ folds
# the junction onto a $C$-type directed bond (`graph_type == "C"`).

# %%
e8_usp4 = e8_aff.quotient("USp(4)")
e6_so3 = mq.quotient_subtract(e6_aff, "SO(3)")
mixed_catalog = mq.available_quotients(
    e8_aff, algebra=["SU", "USp", "SO"], rank_limit=2
)

print(
    f"E8^(1) /// USp(4): graph_type={e8_usp4.graph_type!r}, "
    f"CB {int(e8_aff.dim_cb)} -> {int(e8_usp4.dim_cb)} "
    f"(Delta={int(e8_aff.dim_cb - e8_usp4.dim_cb)}), "
    f"ranks={[n.rank for n in e8_usp4.nodes]}"
)
print(
    f"E6^(1) /// SO(3) : graph_type={e6_so3.graph_type!r}, "
    f"status={e6_so3.status!r}, edges={e6_so3.edges}"
)
print(f"Mixed [SU, USp, SO] rank<=2 on E8^(1): {mixed_catalog.transitions}")

mq.plot_quivers(
    {
        "E8^(1) /// USp(4) (Split U(3)xU(2))": e8_usp4,
        "E6^(1) /// SO(3) (Folded Bond)": e6_so3,
    },
    node_size=330,
    title="Classical USp(4) Node Splitting and SO(3) Folding Quotients",
)
mixed_catalog  # noqa: B018

# %% [markdown]
# ## 10. Orthosymplectic Quotients and $\mathfrak{usp}(2)$ Rebalancing
#
# On alternating $\mathfrak{so}(N)$--$\mathfrak{usp}(2r)$ orthosymplectic
# quivers (`graph_type == "OS"`), `[SO(...)]` and `[USp(...)]` framing boxes
# remain unabsorbed, and both Kraft--Procesi and hyperkähler quotient
# subtractions rebalance surviving gauge excesses via a $C_1 \cong
# \mathfrak{usp}(2)$ node according to
# $$
# e_{\mathfrak{so}(N)} = N_f - N + 1 \, , \qquad
# e_{\mathfrak{usp}(2r)} = N_f - 2r - 1 \, , \qquad
# \mathfrak{g}_{\text{reb}}^{\text{OS}} = \mathfrak{usp}(2) \, . \tag{8}
# $$
# Orthosymplectic quotient templates (`"SU(2)"`, `"SU(3)"`, `"G2"`, `"SO(7)"`)
# enforce node-by-node algebra parity and drop $\dim_{\mathbb{H}}\mathcal{M}_C$
# by $\dim G$ on each connected component.

# %%
e8_os = mq.star_quiver([[1] * 8, [1] * 8, [5, 3]], "SO_even")
os_quots = e8_os.available_quotients()
e8_os_su2 = e8_os.quotient("SU(2)")
e8_os_su3 = e8_os.quotient("SU(3)")
e8_os_g2 = e8_os.quotient("G2")

t_so8 = mq.t_so_even(8)
t_so8_su2 = mq.quotient_subtract(t_so8, "SU(2)")

os_d4 = mq.Quiver(
    [mq.QuiverNode(rank=1, algebra="USp")]
    + [mq.QuiverNode(rank=1, algebra="SO") for _ in range(4)],
    [(0, i, 1) for i in range(1, 5)],
    graph_type="OS",
)
q_usp4_star = mq.Quiver(
    [mq.QuiverNode(rank=2, algebra="USp")]
    + [mq.QuiverNode(rank=1, algebra="SO") for _ in range(8)],
    [(0, i, 1) for i in range(1, 9)],
    graph_type="OS",
)
os_after_kp = mq.subtract_quiver(q_usp4_star, os_d4)

print(
    f"OS E8 star (CB={int(e8_os.dim_cb)}): quotients={os_quots.transitions}, "
    f"///SU(2) CB={int(e8_os_su2.dim_cb)}, "
    f"///SU(3) CB={int(e8_os_su3.dim_cb)}, ///G2 ncc={e8_os_g2.ncc}"
)
print(
    f"Framed T[SO(8)] /// SU(2): CB {int(t_so8.dim_cb)} -> "
    f"{int(t_so8_su2.dim_cb)} | OS d4 slice CB={int(os_d4.dim_cb)}, "
    f"KP reb={os_after_kp.nodes[-1]} (status={os_after_kp.status!r})"
)

mq.plot_quivers(
    {
        "OS E8 Star (CB=29)": e8_os,
        "OS E8 /// SU(2) (CB=26)": e8_os_su2,
        "OS E8 /// G2 (ncc=2)": e8_os_g2,
        "Framed T[SO(8)] /// SU(2)": t_so8_su2,
        "OS USp(4)-SO(2)^8 Star": q_usp4_star,
        "After -d4_OS (+USp(2)_reb)": os_after_kp,
    },
    node_size=230,
    font_size=7,
    title="Orthosymplectic Quotients and USp(2)-Rebalanced Subtraction",
)
os_quots  # noqa: B018

# %% [markdown]
# ## 11. Chiral-Ring Verification of Subtracted Leaves via Hilbert Series
#
# As an independent algebraic cross-check on (2), the rebalanced
# Kraft--Procesi remnant `leaf_a1` produced by subtracting $E_7^{(1)}$ from the
# $\mathrm{SU}(8) \times \mathrm{SU}(2)$ star quiver shares the Coulomb-branch
# Hilbert series of the Kleinian surface $\mathbb{C}^2 / \mathbb{Z}_2
# = \overline{\mathcal{O}}_{\min}(\mathfrak{sl}_2)$, namely
# $$
# \mathrm{HS}_{\mathcal{C}}\bigl(\texttt{leaf\_a1};\, t\bigr)
# = \mathrm{HS}_{\mathcal{C}}\bigl(A_1^{(1)};\, t\bigr)
# = \frac{1 + t}{(1 - t)^2}
# = 1 + 3 t + 5 t^2 + 7 t^3 + 9 t^4 + \mathcal{O}(t^5) \, . \tag{9}
# $$

# %%
hs_leaf_a1 = leaf_a1.coulomb_hs(order=4)
hs_a1_aff = a1_aff.coulomb_hs(order=4)
rat_leaf_a1 = hs_leaf_a1.resum()

print(f"Rebalanced leaf_a1 HS : {hs_leaf_a1.to_list(order=4)}")
print(f"Canonical A1^(1) HS   : {hs_a1_aff.to_list(order=4)}")
print(
    f"Series match          : {hs_leaf_a1 == hs_a1_aff} | "
    f"rational form = {rat_leaf_a1}"
)
rat_leaf_a1  # noqa: B018
