"""Tutorial 12: Quiver subtraction, hyperkahler quotients, and FI flows."""

# %% [markdown]
# # Tutorial 12: Quiver Subtraction, Quotients, and FI Deformations
#
# Graph-theoretic rank subtractions on a $3\text{d}\ \mathcal{N}=4$ magnetic
# quiver $Q$ encode two distinct physical classes of operations. In Part I
# (Section 1), we introduce the induced subgraph lattice underlying every
# template matcher. In Part II (Sections 2--6), we study fixed-theory
# operations on the Coulomb branch $\mathcal{M}_C(Q)$ at fixed Lagrangian
# couplings: Kraft--Procesi affine and Kleinian subtractions stratify the
# symplectic leaves $\mathcal{L} \subset \mathcal{M}_C(Q)$, while leg quotient
# subtractions construct hyperkähler quotients $\mathcal{M}_C(Q) \mathbin{///}
# G_F$ without conserving $\dim_{\mathbb{H}}\mathcal{M}_H(Q)$. In Part III
# (Sections 7--10), we turn on relevant magnetic Fayet--Iliopoulos (FI) and
# mass parameters (`QuiverDeformer`, `deform_quiver`, `available_deformations`)
# to trigger renormalization-group flows $Q \to Q_{\text{IR}}$ between distinct
# superconformal field theories at conserved $\Delta\dim_{\mathbb{H}}
# \mathcal{M}_H(Q) = 0$.
#
# ## 1. Induced Subquivers and Lazy Subgraph Iteration
#
# Every magnetic quiver $Q = (V, E)$ has a lattice of induced subgraphs
# $Q_{\text{sub}} \subseteq Q$ obtained by restricting onto a non-empty vertex
# subset $V_{\text{sub}} \subseteq V$ together with all internal edges and
# multi-node hyperedges. Calling `q.subquivers(...)` or `mq.subquivers(q, ...)`
# materializes `SubQuiver` instances (which subclass `Quiver`), whereas
# `SubQuiverIterator` streams connected subgraphs in breadth-first size order.
# On any induced subgraph, the Coulomb-branch dimension and local node excesses
# read
# $$
# \dim_{\mathbb{H}}\mathcal{M}_C(Q_{\text{sub}})
# = \sum_{v \in V_{\text{sub}}^{\text{gauge}}} r_v - n_{\text{decouple}} \, ,
# \qquad
# e_v(Q_{\text{sub}}) = N_{f,v}(Q_{\text{sub}}) - 2 N_v \, , \tag{1}
# $$
# where $n_{\text{decouple}} \in \mathbb{Z}_{\ge 0}$ counts overall decoupled
# $\mathfrak{u}(1)$ gauge factors. Because unframed proper subquivers often
# satisfy $n_H - n_V < 0$, querying `.higgs_dim` emits an `MqtoolsWarning`
# unless wrapped in `with mq.mute_warnings():`. Tuple keys in `node_color`
# highlight embedded vertex subsets inside the parent quiver.

# %%
import mqtools as mq


e6_aff = mq.affine_dynkin_quiver("E6")
conn_all = mq.subquivers(e6_aff)
conn_k3 = e6_aff.subquivers(k=3, connected=True)
disc_all = e6_aff.subquivers(connected=False)

sub_iter = mq.SubQuiverIterator(e6_aff, min_nodes=2, max_nodes=4)
sq_size4 = sub_iter.get_subquivers_of_size(4)
sample_sq = conn_k3[0]
detached_unit = sample_sq.get_quiver(ranks=1)
with mq.mute_warnings():
    defined_hb = [sq for sq in conn_k3 if sq.higgs_dim is not None]

print(
    f"E6^(1) (|V|={e6_aff.n}): connected={len(conn_all)}, "
    f"k=3 connected={len(conn_k3)}, 2<=k<=4 lazy={sub_iter.count()} "
    f"(k=4 count={len(sq_size4)}), all subsets={len(disc_all)}"
)
print(
    f"Sample SubQuiver {sample_sq.node_indices}: "
    f"dim_cb={int(sample_sq.dim_cb)}, status={sample_sq.status!r}, "
    f"k=3 defined HB={len(defined_hb)}, "
    f"detached dim_cb={int(detached_unit.dim_cb)}"
)

mq.plot_quivers(
    {
        "Parent E6^(1) (Matched Subset)": e6_aff,
        f"k=3 SubQuiver {sample_sq.node_indices}": sample_sq,
        "Unit-Rank Detached Quiver": detached_unit,
    },
    label=["count", "N", "N"],
    node_color=[{tuple(sample_sq.node_indices): "red!65"}, "red!65", None],
    node_size=360,
    font_size=7,
    title="Induced SubQuiver Embedding and Detached Unit-Rank Template",
)
sample_sq  # noqa: B018

# %% [markdown]
# ## 2. Kraft--Procesi Affine Subtractions and Chiral-Ring Verification
#
# In Part II we hold the theory fixed and stratify $\mathcal{M}_C(Q)$ via
# Kraft--Procesi quiver subtraction (Cabrera--Hanany, `arXiv:1803.11205`). When
# an extended affine Dynkin quiver $\mathfrak{g}^{(1)} \subseteq Q$ satisfies
# $N_i \ge a_i^\vee$ on the matched gauge vertices, subtracting the dual Kac
# comarks $a_i^\vee$ and attaching a rebalancing node $\mathfrak{u}(1)$
# restores every surviving gauge excess according to
# $$
# N_i' = N_i - a_i^\vee \, , \qquad
# w_{i,\text{reb}} = e_i(Q) - e_i(Q \setminus \mathfrak{g}^{(1)}) \ge 0 \, ,
# \qquad
# \Delta\dim_{\mathbb{H}}\mathcal{M}_C = h^\vee(\mathfrak{g}) - 1 \, . \tag{2}
# $$
# On the $\mathrm{SU}(8) \times \mathrm{SU}(2)$ star quiver
# ($\dim_{\mathbb{H}}\mathcal{M}_C = 18$), subtracting $E_7^{(1)}$ leaves an
# $A_1^{(1)}$ remnant `leaf_a1` ($\dim_{\mathbb{H}}\mathcal{M}_C = 1$) before a
# final $A_1^{(1)}$ step reaches the empty top leaf `Quiver([])` (drawn as
# $\varnothing$). Calling `match.color_maps()` marks the subtracted slice in
# red, surviving junction neighbors in green, and `"rebalancing"` nodes in
# orange, while the Coulomb-branch Hilbert series confirms the Kleinian surface
# isomorphism $\mathcal{M}_C(\texttt{leaf\_a1}) \cong \mathbb{C}^2 /
# \mathbb{Z}_2$, namely
# $$
# \mathrm{HS}_{\mathcal{C}}\bigl(\texttt{leaf\_a1};\, t\bigr)
# = \mathrm{HS}_{\mathcal{C}}\bigl(A_1^{(1)};\, t\bigr)
# = \frac{1 + t}{(1 - t)^2}
# = 1 + 3 t + 5 t^2 + 7 t^3 + 9 t^4 + \mathcal{O}(t^5) \, . \tag{3}
# $$

# %%
e8_aff = mq.affine_dynkin_quiver("E8")
e7_aff = mq.affine_dynkin_quiver("E7")
a1_aff = mq.affine_dynkin_quiver("A1")

e8_kp = mq.available_subtractions(e8_aff)
q_su8_su2 = mq.star_quiver([[1, 1, 1, 1], [1, 1, 1, 1], [2, 1, 1]])
kp_matches = q_su8_su2.available_subtractions()
p_kp_col, r_kp_col = kp_matches["E7^(1)"].color_maps()

leaf_a1 = q_su8_su2.subtract(e7_aff)
leaf_top = mq.subtract_quiver(leaf_a1, "A1^(1)")
hs_leaf_a1 = leaf_a1.coulomb_hs(order=4)
hs_a1_aff = a1_aff.coulomb_hs(order=4)
rat_leaf_a1 = hs_leaf_a1.resum()

print(
    f"E8^(1) KP: {e8_kp.transitions} | "
    f"SU(8)xSU(2) KP: {kp_matches.transitions} | "
    f"CB {int(q_su8_su2.dim_cb)} -> {int(leaf_a1.dim_cb)} -> "
    f"{int(leaf_top.dim_cb)} (iso A1^(1)="
    f"{leaf_a1.reset_rebalancing().is_isomorphic(a1_aff)})"
)
print(
    f"Chiral-ring check: leaf_a1 HS={hs_leaf_a1.to_list(order=4)}, "
    f"match={hs_leaf_a1 == hs_a1_aff}, rational={rat_leaf_a1}"
)

mq.plot_quivers(
    {
        "Parent SU(8)xSU(2) (CB=18)": q_su8_su2,
        "After -E7^(1): A1^(1) (CB=1)": leaf_a1,
        "After -A1^(1): Top Leaf (CB=0)": leaf_top,
    },
    node_color=[p_kp_col, r_kp_col, None],
    node_size=300,
    title="Kraft-Procesi Cascade with Active, Junction, and Rebalancing Roles",
)
rat_leaf_a1  # noqa: B018

# %% [markdown]
# ## 3. Crawley--Boevey Unframing, Kleinian $A_{k-1}$, and NSL Subtractions
#
# Every subtracted slice in `QuiverSubtraction` is a `"Good"` magnetic quiver
# whose Coulomb branch is an elementary conical symplectic slice: either an
# untwisted affine Dynkin quiver $\mathfrak{g}^{(1)}$ ($e_i = 0$) or a two-node
# multi-edge Kleinian surface quiver $\mathfrak{u}(1) \stackrel{k}{=}
# \mathfrak{u}(1)$ ($k \ge 3$, $e = k - 2 \ge 1 > 0$, labeled $A_{k-1}$ after
# $\mathbb{C}^2 / \mathbb{Z}_k$ rather than the finite $A_{k-1}$ Dynkin diagram
# and enabled on demand via `include_kleinian=True`). Framed unitary quivers
# are converted to unframed form via Crawley--Boevey's $\mathrm{U}(1)$ flavor
# absorption rule prior to matching, and `SubtractionMatch.plot()` plots the
# unframed parent and rebalanced daughter side by side. Non-simply-laced
# affine slices ($B_n^{(1)}, C_n^{(1)}, F_4^{(1)}, G_2^{(1)}$) subtract dual
# comarks $a_i^\vee$ along oriented double and triple Dynkin bonds
# (`arXiv:1908.04245`), within undecorated single-node rebalancing scope
# (`allow_bad_quivers=False`, distinct from decorated quiver subtraction in
# `arXiv:2202.01218` and decay and fission in `arXiv:2312.05304`).

# %%
framed_a2 = mq.Quiver("(1)-(2)([1])-(2)([1])-(1)")
kp_framed_a2 = framed_a2.available_subtractions()
tsu3 = mq.t_su(3)
kp_tsu3_def = mq.available_subtractions(tsu3, include_kleinian=False)
kp_tsu3_kl = mq.available_subtractions(tsu3, include_kleinian=True)
f4_aff = mq.affine_dynkin_quiver("F4")
g2_aff = mq.affine_dynkin_quiver("G2")

print(
    f"Framed parent (CB={int(framed_a2.dim_cb)}) -> {kp_framed_a2.transitions}"
    f" | T[SU(3)] Kleinian False={kp_tsu3_def.transitions}, "
    f"True={kp_tsu3_kl.transitions}"
)
print(
    f"Non-simply-laced KP: F4^(1) -> "
    f"{f4_aff.available_subtractions().transitions}, G2^(1) -> "
    f"{g2_aff.available_subtractions().transitions}"
)

kp_framed_a2[0].plot(
    node_size=340,
    title="Crawley-Boevey Unframed A2^(1) Subtraction via match.plot()",
)
kl_p_col, kl_r_col = kp_tsu3_kl[0].color_maps()
mq.plot_quivers(
    {
        "Unframed T[SU(3)] (Kleinian Match)": kp_tsu3_kl[0].deformer.quiver,
        "After -A2 Kleinian (CB=2)": kp_tsu3_kl[0].apply(),
        "Non-Simply-Laced F4^(1)": f4_aff,
        "Non-Simply-Laced G2^(1)": g2_aff,
    },
    node_color=[kl_p_col, kl_r_col, None, None],
    node_size=330,
    title="Kleinian Multi-Edge Slice and Non-Simply-Laced Dynkin Bonds",
)
kp_framed_a2  # noqa: B018

# %% [markdown]
# ## 4. Unitary Hyperkähler Quotients and the Multi-Cone Union Rule
#
# Gauging a flavor subgroup $G \subseteq G_F$ on $\mathcal{M}_C(Q)$ constructs
# the hyperkähler quotient $\mathcal{M}_C(Q) \mathbin{///} G$ of quaternionic
# dimension $\dim_{\mathbb{H}}\mathcal{M}_C(Q) - \dim G$
# (Hanany--Kalveks--Kumaran, `arXiv:2308.05853`). For $G = \mathrm{SU}(n)$, the
# $(2n - 1)$-node chain $(1 - 2 - \dots - n - \dots - 2 - 1)$ is subtracted
# from an external leg subject to the following selection rules:
# $$
# \begin{aligned}
# &\text{1. External Leg:} &&\text{template leaf maps to a parent gauge leaf }
# (\deg_{\text{gauge}} = 1) \, , \\
# &\text{2. Junction:} &&\deg_{\text{gauge}}(v) > 2 \implies t(v) \le 2 \, , \\
# &\text{3. Union:} &&\mathcal{M}_C(Q) \mathbin{///} \mathrm{SU}(n)
# = \bigcup_{\alpha} \mathcal{M}_C(Q_\alpha) \, .
# \end{aligned}
# \tag{4}
# $$
# When the template crosses a multivalent junction, `.apply()` packs the
# resulting branches into a disjoint-union `Quiver` (`ncc > 1`) drawn as
# separated cones, whereas `return_all=True` unpacks `list[Quiver]` and
# `keep_connected=True` retains single-cone quotients.

# %%
d4_aff = mq.affine_dynkin_quiver("D4")
d4_quots = mq.available_quotients(d4_aff, rank_limit=3)
d4_su2_union = mq.quotient_subtract(d4_aff, "SU(2)")
d4_su2_cones = d4_aff.quotient("SU(2)", return_all=True)

e8_quots = e8_aff.available_quotients(rank_limit=5)
e8_su4_match = e8_quots["SU(4)"]
e8_su4_union = e8_su4_match.apply()
e8_conn_only = e8_aff.available_quotients(rank_limit=5, keep_connected=True)
d4_p_col, d4_r_col = d4_quots[0].color_maps()
e8_p_col, e8_r_col = e8_su4_match.color_maps()

print(
    f"D4^(1) /// SU(2): branches={len(d4_quots[0].subquivers)}, "
    f"union ncc={d4_su2_union.ncc}, return_all={len(d4_su2_cones)}"
)
print(
    "E8^(1) unitary quotients:",
    [(m.transition, len(m.subquivers)) for m in e8_quots],
    f"| keep_connected={e8_conn_only.transitions}",
)

mq.plot_quivers(
    {
        "D4^(1) Parent (CB=5)": d4_aff,
        "D4^(1) /// SU(2) (ncc=3)": d4_su2_union,
        "E8^(1) Parent (SU(4) Union)": e8_aff,
        "E8^(1) /// SU(4) (ncc=2)": e8_su4_union,
    },
    node_color=[d4_p_col, d4_r_col, e8_p_col, e8_r_col],
    node_size=280,
    title="Unitary Hyperkahler Quotients and Separated Multi-Cone Unions",
)
e8_quots  # noqa: B018

# %% [markdown]
# ## 5. Classical $\mathrm{USp}(2n)$ Splitting and $\mathrm{SO}(m)$ Folding
#
# Hyperkähler quotients of a unitary quiver by symplectic or orthogonal flavor
# groups (`arXiv:2312.05304`, `arXiv:2603.08774`) replace $\mathfrak{u}(1)$
# rebalancing with local topological surgery at the surviving junction vertex
# $v_J$ of rank $j$:
# $$
# Q \mathbin{///} \mathrm{USp}(2n) : \;
# \mathfrak{u}(j) \longmapsto
# \mathfrak{u}(\lceil j/2 \rceil) \oplus \mathfrak{u}(\lfloor j/2 \rfloor) \, ,
# \qquad
# Q \mathbin{///} \mathrm{SO}(m) : \;
# \text{doubles incident root-length lace factors at } v_J \, . \tag{5}
# $$
# On $E_8^{(1)}$, quotienting by $\mathrm{USp}(4)$ ($\dim \mathrm{USp}(4) =
# 10$) drops $\dim_{\mathbb{H}}\mathcal{M}_C$ from $29$ to $19$ by splitting
# $\mathfrak{u}(5) \to \mathfrak{u}(3) \oplus \mathfrak{u}(2)$ (`graph_type ==
# "D"`), whereas $E_8^{(1)} \mathbin{///} \mathrm{SO}(6)$
# ($\Delta\dim_{\mathbb{H}}\mathcal{M}_C = 15$) and $E_6^{(1)} \mathbin{///}
# \mathrm{SO}(3)$ ($\Delta\dim_{\mathbb{H}}\mathcal{M}_C = 3$) fold the
# surviving hub onto oriented double bonds (`<=` and `=>`, `graph_type ==
# "C"`, contrasted below with the single double bond of $F_4^{(1)}$ at
# $\dim_{\mathbb{H}}\mathcal{M}_C = 8$).

# %%
usp4_m = mq.available_quotients(e8_aff, algebra="USp", rank_limit=2)[-1]
e8_usp4 = usp4_m.apply()
so6_m = mq.available_quotients(e8_aff, algebra="SO", rank_limit=3)[-1]
e8_so6 = so6_m.apply()
so3_m = mq.available_quotients(e6_aff, algebra="SO", rank_limit=2)[3]
e6_so3 = so3_m.apply()
mixed_cat = mq.available_quotients(
    e8_aff, algebra=["SU", "USp", "SO"], rank_limit=2
)

print(
    f"E8^(1) /// USp(4): type={e8_usp4.graph_type!r}, CB {int(e8_aff.dim_cb)} "
    f"-> {int(e8_usp4.dim_cb)} | E8^(1) /// SO(6): CB -> {int(e8_so6.dim_cb)}"
)
print(
    f"E6^(1) /// SO(3) : type={e6_so3.graph_type!r}, CB {int(e6_aff.dim_cb)} "
    f"-> {int(e6_so3.dim_cb)}, edges={e6_so3.edges}"
)
print(f"Mixed [SU, USp, SO] rank<=2 on E8^(1): {mixed_cat.transitions}")

mq.plot_quivers(
    {
        "E8^(1) Parent (USp(4) Leg)": e8_aff,
        "E8^(1) /// USp(4) (U(3)+U(2))": e8_usp4,
        "E8^(1) /// SO(6) (CB=14)": e8_so6,
        "E6^(1) Parent (SO(3) Leg)": e6_aff,
        "E6^(1) /// SO(3) (CB=8)": e6_so3,
        "Compare F4^(1) (CB=8)": f4_aff,
    },
    node_color=[
        usp4_m.color_maps()[0],
        {(0, 5): "green!50"},
        {0: "green!50"},
        so3_m.color_maps()[0],
        {0: "green!50"},
        {2: "cyan!55"},
    ],
    node_size=290,
    font_size=7,
    title="Classical USp(2n) Junction Splitting and SO(m) Bond Folding",
)
mixed_cat  # noqa: B018

# %% [markdown]
# ## 6. Orthosymplectic Subtractions and $\mathfrak{usp}(2)$ Quotients
#
# On alternating $\mathfrak{so}(N)$--$\mathfrak{usp}(2r)$ orthosymplectic
# quivers (`graph_type == "OS"`), `[SO(...)]` and `[USp(...)]` flavor boxes
# remain unabsorbed, and both Kraft--Procesi and hyperkähler quotient
# subtractions (`arXiv:2409.15419`, `arXiv:2503.19954`) restore surviving gauge
# excesses via a $C_1 \cong \mathfrak{usp}(2)$ rebalancing node according to
# $$
# e_{\mathfrak{so}(N)} = N_f - N + 1 \, , \qquad
# e_{\mathfrak{usp}(2r)} = N_f - 2r - 1 \, , \qquad
# \mathfrak{g}_{\text{reb}}^{\text{OS}} = \mathfrak{usp}(2) \, . \tag{6}
# $$
# Orthosymplectic quotient templates (`"SU(2)"`, `"SU(3)"`, `"G2"`, `"SO(7)"`)
# enforce node-by-node algebra parity, preserve framing on $T[\mathrm{SO}(8)]
# \mathbin{///} \mathrm{SU}(2)$, and pack multi-cone junction alignments such
# as $G_2$ (`ncc = 2`) into separated components.

# %%
e8_os = mq.star_quiver([[1] * 8, [1] * 8, [5, 3]], "SO_even")
os_quots = e8_os.available_quotients()
e8_os_su2 = e8_os.quotient("SU(2)")
e8_os_su3 = e8_os.quotient("SU(3)")
g2_os_m = os_quots["G2"]
e8_os_g2 = g2_os_m.apply()
t_so8 = mq.t_so_even(8)
t_so8_su2 = mq.quotient_subtract(t_so8, "SU(2)")

os_d4 = mq.Quiver(
    ["USp(2)", *["SO(2)"] * 4], [(0, i, 1) for i in range(1, 5)], "OS"
)
q_usp4_star = mq.Quiver(
    ["USp(4)", *["SO(2)"] * 8], [(0, i, 1) for i in range(1, 9)], "OS"
)
os_kp_m = q_usp4_star.available_subtractions(templates=[("d4_OS", os_d4)])[0]
os_after_kp = os_kp_m.apply()

print(
    f"OS E8 star (CB={int(e8_os.dim_cb)}): {os_quots.transitions} | "
    f"///SU(2)={int(e8_os_su2.dim_cb)}, ///SU(3)={int(e8_os_su3.dim_cb)}, "
    f"///G2 ncc={e8_os_g2.ncc} | T[SO(8)]///SU(2) CB={int(t_so8_su2.dim_cb)}"
    f" | KP reb={os_after_kp.nodes[-1]}"
)

reb_c = {"rebalancing": "orange!65"}
os_colors = [
    g2_os_m.color_maps()[0],
    reb_c,
    reb_c,
    reb_c,
    os_kp_m.color_maps()[0],
    reb_c,
]
mq.plot_quivers(
    {
        "OS E8 Star (G2 Match)": e8_os,
        "OS E8 /// SU(2) (CB=26)": e8_os_su2,
        "OS E8 /// G2 (ncc=2)": e8_os_g2,
        "Framed T[SO(8)] /// SU(2)": t_so8_su2,
        "OS USp(4)-SO(2)^8 (-d4_OS)": q_usp4_star,
        "After -d4_OS (+USp(2)_reb)": os_after_kp,
    },
    node_color=os_colors,
    node_size=220,
    font_size=7,
    title="Orthosymplectic Quotients and USp(2)-Rebalanced Subtraction",
)
os_quots  # noqa: B018

# %% [markdown]
# ## 7. Two-Node FI Flows, Kac--Tits Loops, and Free Hypermultiplets
#
# In Part III we turn on FI parameters $\xi_i$ on an active subset $\mathcal{A}
# \subset V^{\text{gauge}}$ of unitary gauge nodes (`arXiv:2110.02872`,
# `arXiv:2302.03698`, `arXiv:2411.03425`), driving RG flows $Q \to
# Q_{\text{IR}}$ between distinct theories at conserved Higgs-branch dimension:
# $$
# \sum_{i \in \mathcal{A}} N_i\, \xi_i = 0 \, , \qquad
# \ell_c(\mathbf{s}) = 1 - \mathcal{S}(\mathbf{s}) \, , \qquad
# \Delta\dim_{\mathbb{H}}\mathcal{M}_H(Q) = 0 \, , \tag{7}
# $$
# where $\mathcal{S}(\mathbf{s})$ is the Kac--Tits quadratic form of the
# subtracted vector $\mathbf{s}$. For non-abelian multiplicity $m \ge 2$,
# $\ell_c$ attaches as adjoint loops on $\mathfrak{u}(m)$ (`(2)=3=(2) ->
# (2)@2`), whereas for abelian $m = 1$ gauge-neutral singlets decouple into
# `free_hypers` (`(1)=3=(1) -> 2 free hypers` and `T[SU(4)] - A2` with `3` free
# hypermultiplets). Below we also run the $(1, 2)$ $D_6$ flow $E_7^{(1)} \to
# D_6^{(1)}$ (`fi_nodes=[7, 3]`) and the coprime $(2, 3)$ extremal flow
# $E_8^{(1)} \to A_7^{(1)}$ (`fi_nodes=[7, 8]`), demonstrating custom
# `dvipsnames` fills (`"RoyalBlue"`, `"Goldenrod"`) in both `plot_quivers` and
# `to_tikz`.

# %%
klein_ab = mq.Quiver("(1)=3=(1)").deform(fi_nodes=[0, 1])
klein_nab = mq.Quiver("(2)=3=(2)").deform("A2", multiplicity=2)
tsu4_fi = mq.t_su(4).deform("A2")

d6_aff = mq.affine_dynkin_quiver("D6")
a7_aff = mq.affine_dynkin_quiver("A7")
e7_to_d6 = mq.QuiverDeformer(e7_aff).deform_fi([7, 3], reset_flags=False)
e8_to_a7 = mq.QuiverDeformer(e8_aff).deform_fi([7, 8], reset_flags=False)
a7_tikz = e8_to_a7.to_tikz(
    node_color={"U": "RoyalBlue!25", "rebalancing": "Goldenrod"}
)

print(
    f"(1)=3=(1) -> n={klein_ab.n}, free_hypers={klein_ab.free_hypers} | "
    f"(2)=3=(2) -> {str(klein_nab).splitlines()[0]} | "
    f"T[SU(4)]-A2 free_hypers={tsu4_fi.free_hypers} (HB={int(tsu4_fi.dim_hb)})"
)
print(
    f"E7^(1) [7,3] -> D6^(1) iso="
    f"{e7_to_d6.is_isomorphic(d6_aff, include_rebalancing=False)} | "
    f"E8^(1) [7,8] -> A7^(1) iso="
    f"{e8_to_a7.is_isomorphic(a7_aff, include_rebalancing=False)} | "
    f"TikZ definecolor={'definecolor' in a7_tikz}"
)

mq.plot_quivers(
    {
        "Abelian (1)=3=(1) FI": klein_ab,
        "Non-Abelian (2)=3=(2) -> U(2)@2": klein_nab,
        "T[SU(4)] - A2 (+3H)": tsu4_fi,
        "E8^(1) Coprime FI [7, 8]": e8_aff,
        "E8^(1) -> A7^(1) (Custom Palette)": e8_to_a7,
        "E7^(1) [7, 3] -> D6^(1)": e7_to_d6,
    },
    node_color=[
        None,
        {"rebalancing": "Goldenrod"},
        {"rebalancing": "orange!65"},
        {(7, 8): "red!65", 6: "RoyalBlue!45"},
        {"U": "RoyalBlue!25", "rebalancing": "Goldenrod"},
        {"rebalancing": "orange!65"},
    ],
    node_size=280,
    font_size=7,
    title="Two-Node FI Flows, Kac-Tits Loops, and Decoupled Free Hypers",
)
tsu4_fi  # noqa: B018

# %% [markdown]
# ## 8. Multi-Node FI Cascades with Frozen Rebalancing
#
# When $|\mathcal{A}| \ge 3$ unitary gauge nodes participate in (7), the RG
# flow factors into sequential non-good subtractions in which intermediate
# rebalancing nodes are frozen (`freeze_rebalancing=True`) so subsequent steps
# do not attach spurious edges to earlier $\mathfrak{u}(m_k)$ vertices
# (`arXiv:2411.03425`, Sections 3.2 and 3.4):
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
# \tag{8}
# $$
# Subtracting $-2 A_6$ and $-A_3$ with `freeze_rebalancing=True` maps
# $E_8^{(1)} \to E_7^{(1)}$, and a second 3-node deformation (`fi_nodes=[0, 1,
# 7]`) completes the affine chain $E_8^{(1)} \to E_7^{(1)} \to E_6^{(1)}$ at
# $\dim_{\mathbb{H}}\mathcal{M}_H = 1$, alongside the 4-node trivalent junction
# flow to $\mathrm{SO}(16) \times \mathrm{SU}(2)$.

# %%
a6_ug, a3_ug = mq.Quiver("(1)-(1)-(1)-(1)-(1)-(1)"), mq.Quiver("(1)-(1)-(1)")
mid_32 = e8_aff.deform(
    a6_ug, 2, mapping={i + 2: i for i in range(6)}, check_hb=False
)
e7_raw = mid_32.deform(
    a3_ug,
    1,
    mapping={0: 0, 1: 1, 2: 2},
    check_hb=False,
    freeze_rebalancing=True,
)
e7_clean = e7_raw.reset_rebalancing()
e6_chain = mq.QuiverDeformer(e7_clean).deform_fi([0, 1, 7], reset_flags=False)
q_so16_su2 = mq.star_quiver([[1] * 6, [3, 3], [2, 2, 1, 1]])
q_fig4_parent = mq.star_quiver([[1] * 8, [4, 4], [3, 3, 2]])
fig4_res = mq.QuiverDeformer(q_fig4_parent).deform_fi(
    [0, 7, 8, 10], reset_flags=False
)
iso_e6 = e6_chain.is_isomorphic(e6_aff, include_rebalancing=False)
iso_fig4 = fig4_res.reset_rebalancing().is_isomorphic(q_so16_su2)
print(
    f"E8^(1)->E7^(1)->E6^(1) CB: {int(e8_aff.dim_cb)}->{int(e7_clean.dim_cb)}"
    f"->{int(e6_chain.dim_cb)} (iso={iso_e6}, HB={int(e6_chain.dim_hb)}) | "
    f"4-node CB: {int(q_fig4_parent.dim_cb)}->{int(fig4_res.dim_cb)} "
    f"(iso={iso_fig4})"
)

mq.plot_quivers(
    {
        "1. E8^(1) FI [0, 7, 2] (CB=29)": e8_aff,
        "2. Mid (-2*A6, U(2)_reb)": mid_32,
        "3. E7^(1) (Frozen U(2) + U(1))": e7_raw,
        "4. E7^(1) -> E6^(1) (CB=11)": e6_chain,
        "5. 4-Node Parent [0, 7, 8, 10]": q_fig4_parent,
        "6. 4-Node IR: SO(16)xSU(2)": fig4_res,
    },
    node_color=[
        {(0, 7, 2): "red!65", (1, 3, 8): "green!50"},
        {(0, 1, 2): "red!65", 3: "green!50", "rebalancing": "orange!65"},
        {6: "cyan!55", "rebalancing": "orange!65"},
        {5: "cyan!55", "rebalancing": "orange!65"},
        {(0, 7, 8, 10): "red!65", (6, 9): "green!50"},
        {(7, 8): "cyan!55", "rebalancing": "orange!65"},
    ],
    node_size=260,
    font_size=7,
    title="Frozen-Rebalancing 3-Node Affine Chain and 4-Node Junction Flow",
)
fig4_res  # noqa: B018

# %% [markdown]
# ## 9. Orbi-Instanton RG Cascades to Class-$\mathcal{S}$ Star Quivers
#
# Iterated FI deformations organize $6\text{d}$ $E_8$ orbi-instanton magnetic
# quivers into RG webs (`arXiv:2411.03425`, Table 1 and Section 4.3). At $N =
# 4$ ($\dim_{\mathbb{H}}\mathcal{M}_H = 4$), two-node flows connect the parent
# star quivers $Q_{E_8} \xrightarrow{[0, 12]} Q_{E_7} \xrightarrow{[3, 8]}
# Q_{E_6}$ with $\dim_{\mathbb{H}}\mathcal{M}_C : 68 \to 48 \to 28$. At $N = 3$
# ($\dim_{\mathbb{H}}\mathcal{M}_H = 3$), sequential 3-node and 2-node flows
# drive $Q_{E_8}$ ($\dim_{\mathbb{H}}\mathcal{M}_C = 57$) through $Q_{E_7}$ and
# the Sicilian $\mathrm{MQ}(T_4)$ star quiver ($\dim_{\mathbb{H}}\mathcal{M}_C
# = 21$), traversing two non-star pair-of-pants intermediates before
# re-emerging as a 5-punctured class-$\mathcal{S}$ star quiver
# ($\dim_{\mathbb{H}}\mathcal{M}_C = 9$).

# %%
q_e8_n4 = mq.star_quiver([[1] * 10, [4, 3, 3], [5, 5]])
q_e7_n4 = mq.QuiverDeformer(q_e8_n4).deform_fi([0, 12], reset_flags=False)
q_e6_n4 = mq.QuiverDeformer(q_e7_n4.reset_rebalancing()).deform_fi(
    [3, 8], reset_flags=False
)

q_e8_orbi = mq.star_quiver([[1] * 9, [3, 3, 3], [5, 4]])
n3_steps = ((1, 10, 7), (1, 7, 4), (1, 7), (1, 3), (0, 4))
cascade = [q_e8_orbi]
for fi_set in n3_steps:
    q_p = cascade[-1].reset_rebalancing()
    cascade.append(mq.QuiverDeformer(q_p).deform_fi(fi_set, reset_flags=False))
_, q_e7_flow, q_t4_flow, q_pants_1, q_pants_2, q_class_s_5p = cascade

n4_chain = (q_e8_n4, q_e7_n4, q_e6_n4)
print(
    f"N=4 E8->E7->E6 CB: {[int(q.dim_cb) for q in n4_chain]} "
    f"(HB={[int(q.dim_hb) for q in n4_chain]})"
)
print(
    f"N=3 cascade CB: {[int(q.dim_cb) for q in cascade]} | "
    f"star={[q.is_star_shaped() for q in cascade]} | "
    f"5p={q_class_s_5p.get_generating_partitions()}"
)

orbi_colors = [
    {(0, 12): "red!65"},
    {(3, 8): "red!65", "rebalancing": "orange!65"},
    {"rebalancing": "orange!65"},
    {n3_steps[0]: "red!65"},
    *[{s: "red!65", "rebalancing": "orange!65"} for s in n3_steps[1:]],
    {"rebalancing": "orange!65"},
]
mq.plot_quivers(
    {
        "N=4 Q_E8 [0, 12] (CB=68)": q_e8_n4,
        "N=4 Q_E7 [3, 8] (CB=48)": q_e7_n4,
        "N=4 Q_E6 (CB=28, HB=4)": q_e6_n4,
        "N=3 Q_E8 [1, 10, 7] (CB=57)": q_e8_orbi,
        "N=3 Q_E7 [1, 7, 4] (CB=33)": q_e7_flow,
        "N=3 MQ(T_4) [1, 7] (CB=21)": q_t4_flow,
        "N=3 Pants 1 [1, 3] (CB=15)": q_pants_1,
        "N=3 Pants 2 [0, 4] (CB=11)": q_pants_2,
        "N=3 5-Punctured Star (CB=9)": q_class_s_5p,
    },
    node_color=orbi_colors,
    node_size=195,
    font_size=7,
    title="Orbi-Instanton RG Flows (N=4 Chain and N=3 5-Punctured Cascade)",
)
q_class_s_5p  # noqa: B018

# %% [markdown]
# ## 10. Combinatorial Scaled-Template Search (`available_deformations`)
#
# When active FI vertices are not prescribed in advance,
# `available_deformations` scans connected induced subquivers for single-step
# finite or untwisted affine templates $T$ scaled by an integer multiplicity
# $m \ge 1$ and rebalanced with $\mathfrak{u}(m)$ so that
# $$
# N_i' = N_i - m\, t_i \, , \qquad
# w_{i,\mathfrak{u}(m)} = \frac{e_i(Q) - e_i(Q \setminus m T)}{m}
# \in \mathbb{Z}_{\ge 0} \, , \qquad
# \Delta\dim_{\mathbb{H}}\mathcal{M}_H(Q) = 0 \, . \tag{9}
# $$
# Each returned `SubtractionMatch` supports `.summary()`, `.plot()`, and
# `.to_tikz()`. Setting `unit_ranks=True` enables unit-rank finite $D_\ell /
# E_\ell$ templates (such as $D_4^{(1)} \to A_2^{(1)}$), while passing
# `return_all=True` to `deform` on cyclic quivers such as $2 A_4^{(1)}$
# enumerates all non-isomorphic extremal IR vacua.

# %%
e6_k2 = mq.affine_dynkin_quiver("E6", k=2)
defs_2e6 = mq.available_deformations(e6_k2)
d5_def_match = defs_2e6["D5"]

d4_unit_fi = d4_aff.deform("D4", unit_ranks=True)
iso_a2_unit = d4_unit_fi.is_isomorphic(
    mq.affine_dynkin_quiver("A2"), include_rebalancing=False
)
a4_k2 = mq.affine_dynkin_quiver("A4", k=2)
a4_vacua = a4_k2.deform(fi_nodes=[0, 2], return_all=True)

print(
    f"2*E6^(1) (CB={int(e6_k2.dim_cb)}, HB={int(e6_k2.dim_hb)}) templates: "
    f"{sorted(set(defs_2e6.transitions))} (total={len(defs_2e6)})"
)
print(
    f"  {d5_def_match.summary()} | D4^(1) unit-D4 -> A2^(1) iso={iso_a2_unit}"
)
print(
    f"2*A4^(1) [0, 2] vacua={len(a4_vacua)}: "
    f"{[(int(v.dim_cb), int(v.dim_hb)) for v in a4_vacua]}"
)

d5_def_match.plot(
    layout=["auto", "spectral"],
    node_size=310,
    title="Scaled 2*E6^(1) - 2*D5 Deformation via SubtractionMatch.plot()",
)
mq.plot_quivers(
    {
        "2*A4^(1) Parent FI [0, 2]": a4_k2,
        "Cyclic Vacuum 1 (CB=5, HB=1)": a4_vacua[0],
        "Cyclic Vacuum 2 (CB=3, HB=1)": a4_vacua[1],
    },
    node_color=[{(0, 2): "red!65"}, None, None],
    node_size=310,
    title="Non-Isomorphic Extremal FI Vacua on 2*A4^(1) (return_all=True)",
)
defs_2e6  # noqa: B018
