"""Tutorial 12: Quiver subtraction, hyperkahler quotients, and FI flows."""

# %% [markdown]
# # Tutorial 12: Quiver Subtraction, Quotients, and FI Deformations
#
# In this tutorial, we study rank subtractions on a $3\text{d}\ \mathcal{N}=4$
# magnetic quiver $Q$. These subtractions, despite sharing similar rank
# arithmetic, fall into two classes of different physical meaning. In Sections
# 2--6, we keep the theory fixed and decompose its Coulomb branch
# $\mathcal{M}_C(Q)$ through Kraft--Procesi subtractions together with
# quotients $\mathcal{M}_C(Q) \mathbin{///} G_F$ along external legs. In
# Sections 7--10, by contrast, we turn on magnetic Fayet--Iliopoulos (FI)
# deformations $Q \to Q_{\text{IR}}$ with `QuiverDeformer`, which trigger
# renormalization-group flows between theories while preserving the dimension
# of the Higgs branch.
#
# ## 1. Induced Subquivers and Lazy Subgraph Iteration
#
# Let us start with the induced subgraphs $Q_{\text{sub}} \subseteq Q$ formed
# by restricting $Q = (V, E)$ to a non-empty subset
# $V_{\text{sub}} \subseteq V$ of vertices together with all internal edges and
# hyperedges. Here, `q.subquivers(...)` returns connected or disconnected
# subgraphs as `SubQuiver` objects, whereas `SubQuiverIterator` generates
# connected subgraphs lazily by increasing vertex count so that large quivers
# never materialize all subsets in memory at once. Every induced subgraph
# carries its own Coulomb-branch dimension and node excesses
# $$
# \dim_{\mathbb{H}}\mathcal{M}_C(Q_{\text{sub}})
# = \sum_{v \in V_{\text{sub}}^{\text{gauge}}} r_v - n_{\text{decouple}} \, ,
# \qquad
# e_v(Q_{\text{sub}}) = N_{f,v}(Q_{\text{sub}}) - 2 N_v \, , \tag{1}
# $$
# where $n_{\text{decouple}} \in \mathbb{Z}_{\ge 0}$ counts decoupled
# $\mathfrak{u}(1)$ gauge factors. Proper subquivers without flavor framing
# (such as internal junctions) often satisfy $n_H < n_V$. Since the naive
# dimension $n_H - n_V + n_{\text{decouple}}$ becomes negative whenever
# unbroken gauge generators remain, querying `.higgs_dim` on an underbalanced
# subgraph without framing issues an `MqtoolsWarning` unless warnings are muted
# inside a context block.
#
# In the cell below, passing vertex-tuple keys to `node_color` highlights the
# matched subset inside $E_6^{(1)}$.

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
# ## 2. Kraft--Procesi Affine Subtractions and Chiral-Ring Checks
#
# We now keep the theory fixed and stratify $\mathcal{M}_C(Q)$
# (`arXiv:1803.11205`, `arXiv:1908.04245`). Whenever an affine Dynkin
# subquiver $\mathfrak{g}^{(1)} \subseteq Q$ satisfies $N_i \ge a_i^\vee$,
# subtracting the dual comarks $a_i^\vee$ and attaching a $\mathfrak{u}(1)$
# rebalancing node preserves the remaining gauge excesses according to
# $$
# N_i' = N_i - a_i^\vee \, , \qquad
# w_{i,\text{reb}} = e_i(Q) - e_i(Q \setminus \mathfrak{g}^{(1)}) \ge 0 \, ,
# \qquad
# \Delta\dim_{\mathbb{H}}\mathcal{M}_C = h^\vee(\mathfrak{g}) - 1 \, . \tag{2}
# $$
#
# On the $\mathrm{SU}(8) \times \mathrm{SU}(2)$ star quiver
# ($\dim_{\mathbb{H}}\mathcal{M}_C = 18$), subtracting $E_7^{(1)}$ leaves an
# $A_1^{(1)}$ remnant of Coulomb dimension $1$, while a second $A_1^{(1)}$ step
# reaches the empty leaf $\varnothing$ at the top. Here, `match.color_maps()`
# assigns colors by vertex role. The subtracted slice, in particular, appears
# in red and its junction neighbors appear in green, whereas newly attached
# rebalancing nodes appear in orange along the plotted cascade. From the
# monopole formula, the resummed Hilbert series of the Coulomb branch computed
# by `.coulomb_hs(order=4)` confirms that `leaf_a1` reproduces the Kleinian
# surface $\mathbb{C}^2 / \mathbb{Z}_2$ at leading orders, since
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
# Each slice subtracted by `QuiverSubtraction` is a good magnetic quiver. Its
# Coulomb branch, by construction, forms a conical symplectic slice. By
# default, the template list contains affine
# Dynkin quivers $\mathfrak{g}^{(1)}$ of untwisted type with vanishing node
# excesses, while setting `include_kleinian=True` adds two-node Kleinian slices
# $\mathfrak{u}(1) \stackrel{k}{=} \mathfrak{u}(1)$ ($k \ge 3$) with $k$ edges,
# associated with the surface singularities $\mathbb{C}^2 / \mathbb{Z}_k$.
#
# Framed quivers of unitary nodes require one preliminary step. Before matching
# any subquiver, all flavor nodes are absorbed into a single $\mathrm{U}(1)$
# vertex by the Crawley--Boevey trick (*Compositio Math.* **126**, 2001), and
# `SubtractionMatch.plot()` then draws the parent beside its rebalanced
# daughter. Let us check non-simply-laced templates as well. Slices such as
# $F_4^{(1)}$ and $G_2^{(1)}$ (`arXiv:1408.6835`, `arXiv:2002.05716`) subtract
# dual comarks $a_i^\vee$ along oriented bonds of multiplicity two or three.
#
# Here, rebalancing uses a single undecorated node (`arXiv:1803.11205`,
# `arXiv:1908.04245`, `arXiv:2010.05889`), in contrast to the decorated rules
# of `arXiv:2010.05889` and `arXiv:2202.01218`.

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
# A flavor subgroup $G \subseteq G_F$ acting on $\mathcal{M}_C(Q)$ defines the
# hyperkähler quotient $\mathcal{M}_C(Q) \mathbin{///} G$ of quaternionic
# dimension $\dim_{\mathbb{H}}\mathcal{M}_C(Q) - \dim G$ (`arXiv:2308.05853`),
# provided that $G$ acts freely on the generic locus of the Coulomb branch.
# Let us take $G = \mathrm{SU}(n)$ first. We subtract the $(2n - 1)$-node chain
# $(1 - 2 - \dots - n - \dots - 2 - 1)$ from an external leg subject to the
# following rules:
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
#
# Multivalent junctions split the quotient into several cones. Here, `.apply()`
# collects all branches into a disconnected `Quiver`, whereas `return_all=True`
# returns one quiver per cone (and `keep_connected=True` omits split matches).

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
# Let us next consider quotients by symplectic and orthogonal flavor groups
# (`arXiv:2603.08774`). Unlike the unitary case, these leg quotients attach no
# $\mathfrak{u}(1)$ rebalancing node, and instead modify the junction vertex
# $v_J$ of rank $j$ according to
# $$
# Q \mathbin{///} \mathrm{USp}(2n) : \;
# \mathfrak{u}(j) \longmapsto
# \mathfrak{u}(\lceil j/2 \rceil) \oplus \mathfrak{u}(\lfloor j/2 \rfloor) \, ,
# \qquad
# Q \mathbin{///} \mathrm{SO}(m) : \;
# \text{doubles incident root-length lace factors at } v_J \, . \tag{5}
# $$
# On $E_8^{(1)}$, the $\mathrm{USp}(4)$ quotient ($\dim \mathrm{USp}(4) = 10$)
# reduces $\dim_{\mathbb{H}}\mathcal{M}_C$ from $29$ to $19$ by splitting the
# $\mathfrak{u}(5)$ hub into $\mathfrak{u}(3) \oplus \mathfrak{u}(2)$
# (`graph_type == "D"`). Orthogonal quotients, by contrast, fold the hub onto
# oriented bonds of multiplicity two. In particular,
# $E_8^{(1)} \mathbin{///} \mathrm{SO}(6)$ and
# $E_6^{(1)} \mathbin{///} \mathrm{SO}(3)$ produce `"C"`-type quivers of
# Coulomb dimensions $14$ and $8$, which we compare below with $F_4^{(1)}$.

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
# Orthosymplectic quivers (`graph_type == "OS"`) alternate $\mathfrak{so}(N)$
# and $\mathfrak{usp}(2r)$ gauge nodes while keeping orthogonal and symplectic
# flavor framing separate. Both Kraft--Procesi subtractions and leg quotients
# (`arXiv:2409.15419`) restore the gauge excesses with a $\mathfrak{usp}(2)$
# rebalancing node according to
# $$
# e_{\mathfrak{so}(N)} = N_f - N + 1 \, , \qquad
# e_{\mathfrak{usp}(2r)} = N_f - 2r - 1 \, , \qquad
# \mathfrak{g}_{\text{reb}}^{\text{OS}} = \mathfrak{usp}(2) \, . \tag{6}
# $$
# On orthosymplectic quivers with flavor framing, `arXiv:2503.19954` instead
# rebalances the remaining nodes with flavor nodes rather than a
# $\mathfrak{usp}(2)$ gauge node. Templates such as $\mathrm{SU}(2)$ and $G_2$
# in `available_quotients`, in turn, preserve the alternation of
# $\mathfrak{so}$ and $\mathfrak{usp}$ algebras along the external leg being
# subtracted (keeping the flavor framing on
# $T[\mathrm{SO}(8)] \mathbin{///} \mathrm{SU}(2)$ intact), while multivalent
# $G_2$ quotients separate into two disconnected components.
#
# Below, we also test a custom $d_4$ Kraft--Procesi subtraction on an eight-leg
# $\mathfrak{usp}(4)$ star quiver.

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
# We now switch on magnetic FI parameters $\xi_i$ (`arXiv:2110.02872`). For a
# subset $\mathcal{A} \subset V^{\text{gauge}}$ of unitary gauge nodes
# (`arXiv:2302.03698`, `arXiv:2411.03425`), the deformation triggers an RG flow
# $Q \to Q_{\text{IR}}$ preserving the dimension of the Higgs branch and
# satisfying
# $$
# \sum_{i \in \mathcal{A}} N_i\, \xi_i = 0 \, , \qquad
# \ell_c(\mathbf{s}) = 1 - \mathcal{S}(\mathbf{s}) \, , \qquad
# \Delta\dim_{\mathbb{H}}\mathcal{M}_H(Q) = 0 \, , \tag{7}
# $$
# where $\mathcal{S}(\mathbf{s})$ denotes the Kac--Tits quadratic form
# (Kac, *Invent. Math.* **56**, 1980) of the vector $\mathbf{s}$ of subtracted
# ranks. The loop count $\ell_c(\mathbf{s})$, in turn, depends on the
# multiplicity $m$. When $m \ge 2$, $\ell_c(\mathbf{s})$ attaches adjoint
# hypermultiplet loops to $\mathfrak{u}(m)$, whereas at $m = 1$ neutral
# singlets decouple into `.free_hypers` (`arXiv:2507.13434`). Coprime rank
# pairs follow the same rule. We verify both the $(1, 2)$ flow
# $E_7^{(1)} \to D_6^{(1)}$ and the coprime $(2, 3)$ flow
# $E_8^{(1)} \to A_7^{(1)}$ below, exporting custom xcolor palettes to TikZ.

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
# When $|\mathcal{A}| \ge 3$ unitary gauge nodes participate in `(7)`, the RG
# flow factors into a chain of intermediate subtractions that pass through bad
# or ugly quivers (`arXiv:2411.03425`, Section 3.2). Rebalancing nodes created
# at intermediate steps, however, must stay frozen. Otherwise, later steps
# attach spurious edges to earlier $\mathfrak{u}(m_k)$ vertices; setting
# `freeze_rebalancing=True` prevents those couplings so that the 3-node and
# 4-node cascades take the form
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
# Two frozen 3-node steps send $E_8^{(1)} \to E_7^{(1)} \to E_6^{(1)}$ at
# $\dim_{\mathbb{H}}\mathcal{M}_H = 1$, while a 4-node flow at a trivalent
# junction (Section 3.4) reaches the $\mathrm{SO}(16) \times \mathrm{SU}(2)$
# star quiver.
#
# In the next cell, `QuiverDeformer` verifies both endpoints up to graph
# isomorphism.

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
# quivers into multi-step webs of RG flows (`arXiv:2411.03425`, Section 4). At
# $N = 4$ ($\dim_{\mathbb{H}}\mathcal{M}_H = 4$), two-node flows connect
# $Q_{E_8} \to Q_{E_7} \to Q_{E_6}$ while lowering
# $\dim_{\mathbb{H}}\mathcal{M}_C$ from $68$ to $48$ and then $28$. At $N = 3$
# ($\dim_{\mathbb{H}}\mathcal{M}_H = 3$), sequential 3-node and 2-node
# deformations carry the parent quiver $Q_{E_8}$
# ($\dim_{\mathbb{H}}\mathcal{M}_C = 57$) through $Q_{E_7}$ down to the
# Sicilian star quiver $\mathrm{MQ}(T_4)$ of Coulomb dimension $21$ without
# altering its three-dimensional Higgs branch. Two pair-of-pants steps (passing
# through non-star quivers) then complete the flow to a 5-punctured star
# quiver.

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
# Finally, `available_deformations` scans connected subquivers for single-step
# templates $T$ of finite or untwisted affine type whenever the FI nodes are
# not fixed in advance. A template $T$ scaled by an integer multiplicity
# $m \ge 1$ and rebalanced with $\mathfrak{u}(m)$ changes the remaining ranks
# and edge weights according to
# $$
# N_i' = N_i - m\, t_i \, , \qquad
# w_{i,\mathfrak{u}(m)} = \frac{e_i(Q) - e_i(Q \setminus m T)}{m}
# \in \mathbb{Z}_{\ge 0} \, , \qquad
# \Delta\dim_{\mathbb{H}}\mathcal{M}_H(Q) = 0 \, . \tag{9}
# $$
# The option `unit_ranks=True` adds unit-rank finite $D_\ell$ and $E_\ell$
# templates. On cyclic quivers such as $2 A_4^{(1)}$ (where inequivalent paths
# around the cycle close the FI sum), setting `return_all=True` recovers every
# non-isomorphic vacuum at the endpoint of the flow.
#
# We inspect `.summary()` and `.plot()` on $2 E_6^{(1)}$ together with the
# $2 A_4^{(1)}$ vacua below.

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
