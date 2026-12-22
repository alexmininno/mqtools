"""Tutorial 13: Hasse diagrams, deformation diagrams, and visualization."""

# %% [markdown]
# # Tutorial 13: Hasse Diagrams, Deformation Diagrams, and Visualization
#
# Rank-decreasing operations on a $3\text{d}\ \mathcal{N}=4$ quiver $Q_0$
# produce two distinct diagrams depending on whether the couplings remain fixed
# or vary. Suppose first that all mass and Fayet--Iliopoulos (FI) couplings
# vanish. In this regime, `HasseDiagram` decomposes the Coulomb branch
# $\mathcal{M}_C(Q_0)$ of a fixed SCFT into its partial order of
# Beauville--Kaledin symplectic leaves along solid Kraft--Procesi arrows (with
# optional dashed arrows for quotients $\mathcal{M}_C(Q_u) \mathbin{///} G_F$),
# and it likewise stratifies the Higgs branch $\mathcal{M}_H(Q_0)$ and mixed
# full-moduli phases $\mathcal{C}_{\alpha,\beta} \times \mathcal{H}_\alpha$
# (Section 12). In general, $\dim_{\mathbb{H}}\mathcal{M}_H$ is not conserved
# along Coulomb transitions. On the other hand, `DeformerDiagram` maps
# renormalization-group (RG) flows driven by FI deformations $Q_u \to Q_v$ over
# connected `Good` quivers. Along every step of that diagram,
# $\dim_{\mathbb{H}}\mathcal{M}_H(Q_v)$ equals
# $\dim_{\mathbb{H}}\mathcal{M}_H(Q_0)$.
#
# ## 1. Linear Symplectic Leaf Stratification with Inset Quivers
#
# Let us start with $T[\mathrm{SU}(4)]$, whose Coulomb branch has quaternionic
# dimension $6$ and coincides with the nilpotent cone
# $\mathcal{N}_{\mathfrak{sl}_4} = \overline{\mathcal{O}}_{[4]}$. The function
# `mq.hasse_diagram` iterates Kraft--Procesi subtraction and decomposes
# $\mathcal{N}_{\mathfrak{sl}_4}$ into five ordered leaves $Q_0, \dots, Q_4$.
# Every pair of leaves here is comparable. At $Q_0$ ($d = 6$), Crawley--Boevey
# unframing absorbs the flavor framing into a quadruple bond so that the first
# transition removes the Kleinian slice
# $A_3 = \mathfrak{u}(1) \stackrel{4}{=} \mathfrak{u}(1)$. Two $A_1^{(1)}$
# subtractions then step down through $d = 5 \to 4 \to 3$, and a final
# $A_3^{(1)}$ subtraction reaches $\varnothing$ at $d = 0$. We pass
# `layout="dimension"` and `draw_quivers=True` to `.plot()` so that the
# unframed quiver appears inside each stratum box. Setting `quiver_node_color`
# colors the $\mathfrak{u}(1)$ rebalancing nodes orange.

# %%
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt

import mqtools as mq


hd_tsu4 = mq.hasse_diagram(mq.t_su(4))
print(
    f"T[SU(4)] HasseDiagram: {len(hd_tsu4)} leaves, "
    f"{len(hd_tsu4.edges)} transitions"
)
print(
    "Leaf dim_CB:",
    {f"Q{k}": int(q.dim_cb) for k, q in hd_tsu4.theories.items()},
)
for u, v, edata in hd_tsu4.edges:
    print(f"  Q{u} -> Q{v}: slice={edata['types'][0]} ({edata['style']})")

hd_tsu4.plot(
    layout="dimension",
    draw_quivers=True,
    quiver_size=0.18,
    quiver_node_color={"rebalancing": "orange!65"},
    title="T[SU(4)] Coulomb-Branch Hasse Diagram with Rebalancing Nodes",
    figsize=(8.8, 9.2),
)
hd_tsu4  # noqa: B018

# %% [markdown]
# ## 2. Branching Hasse Diagrams of Nilpotent Orbits
#
# Nilpotent cones at higher rank no longer form a single chain of orbits. On
# $T[\mathrm{SU}(6)]$, iterated Kraft--Procesi subtraction decomposes the
# closure of the principal nilpotent orbit of $\mathfrak{sl}_6$, namely
# $$
# \mathcal{M}_C\bigl(T[\mathrm{SU}(6)]\bigr)
# = \overline{\mathcal{O}}_{[6]} \subset \mathfrak{sl}_6 \, , \qquad
# \dim_{\mathbb{H}}\overline{\mathcal{O}}_{[6]} = 15 \, , \qquad
# \bigl|\mathcal{P}(6)\bigr| = 11 \, , \tag{1}
# $$
# where the eleven partitions in $\mathcal{P}(6)$ form incomparable branches at
# quaternionic dimensions $12$ and $9$.
#
# The option `draw_quivers=False` draws this eleven-leaf Hasse diagram with
# slice labels along each branch.

# %%
t_su6 = mq.t_su(6)
hd_su6 = mq.hasse_diagram(t_su6)
minimal_ids = hd_su6.get_minimal_theories()
spines_su6 = hd_su6.get_spines()
orbits_a5 = hd_su6.identify_nilpotent_orbit("A5")

cb_strata: dict[int, list[str]] = {}
for nid, q_leaf in hd_su6.theories.items():
    cb_strata.setdefault(int(q_leaf.dim_cb), []).append(f"Q{nid}")

print(
    f"T[SU(6)] Hasse diagram: {len(hd_su6)} theories, "
    f"{len(hd_su6.edges)} edges, minimal leaf IDs={minimal_ids}"
)
print("Main KP spine    :", " -> ".join(spines_su6["Main KP Branch"]))
print("Strata by dim_CB :", cb_strata)
print("Identified orbit :", [(o.label, o.dim) for o in orbits_a5])

hd_su6.plot(
    layout="dimension",
    draw_quivers=False,
    node_size=560,
    title="sl(6) Nilpotent Orbit Hasse Diagram (layout='dimension')",
    figsize=(9.2, 8.2),
)
orbits_a5  # noqa: B018

# %% [markdown]
# ## 3. Hasse-Diagram Disambiguation of Equidimensional Nilpotent Orbits
#
# Distinct nilpotent orbits in $\mathfrak{sl}_8$ and in $\mathfrak{sl}_{11}$
# can share the same complex dimension, as occurs for
# $$
# \dim_{\mathbb{C}}\mathcal{O}_{[4,2,1,1]}^{\mathfrak{sl}_8}
# = \dim_{\mathbb{C}}\mathcal{O}_{[3,3,2]}^{\mathfrak{sl}_8} = 42 \, ,
# \qquad
# \dim_{\mathbb{C}}\mathcal{O}_{[5,2,2,1,1]}^{\mathfrak{sl}_{11}}
# = \dim_{\mathbb{C}}\mathcal{O}_{[4,3,3,1]}^{\mathfrak{sl}_{11}} = 94 \, .
# \tag{2}
# $$
# A lookup by dimension with `mq.identify_nilpotent_orbit` therefore returns
# both partitions. We resolve this degeneracy by constructing
# $T_{[1^n]}^{\lambda^T}[\mathrm{SU}(n)]$ for each $\lambda$, since
# `hd.identify_nilpotent_orbit(...)` compares the Hasse diagram graded by
# dimension (together with elementary slice labels) against
# `NilpotentOrbitCatalog`.
# In particular, $\overline{\mathcal{O}}_{[4,2,1,1]}$ has $11$ leaves and
# branches at $d = 21$ into $d = 20$ and $d = 18$ with a Kleinian $A_2$ slice.
# By contrast, $\overline{\mathcal{O}}_{[3,3,2]}$ has $10$ leaves with no
# $d = 18$ stratum, descending through $d = 21 \to 20 \to 19$ before it
# branches. We confirm the same separation at $\dim_{\mathbb{C}} = 94$ in
# $\mathfrak{sl}_{11}$ below.

# %%
raw_su8_42 = mq.identify_nilpotent_orbit("SU(8)", 42)
hd_4211 = mq.hasse_diagram(mq.t_su([1] * 8, mq.dual_partition([4, 2, 1, 1])))
hd_332 = mq.hasse_diagram(mq.t_su([1] * 8, mq.dual_partition([3, 3, 2])))
orbits_4211 = hd_4211.identify_nilpotent_orbit("SU(8)")
orbits_332 = hd_332.identify_nilpotent_orbit("SU(8)")

raw_su11_94 = mq.identify_nilpotent_orbit("SU(11)", 94)
q_52211 = mq.t_su([1] * 11, mq.dual_partition([5, 2, 2, 1, 1]))
q_4331 = mq.t_su([1] * 11, mq.dual_partition([4, 3, 3, 1]))
orbits_52211 = mq.hasse_diagram(q_52211).identify_nilpotent_orbit("SU(11)")
orbits_4331 = mq.hasse_diagram(q_4331).identify_nilpotent_orbit("SU(11)")

print(
    f"SU(8) dim_C=42  : raw={raw_su8_42.labels} -> "
    f"{orbits_4211.labels} vs. {orbits_332.labels}"
)
print(
    f"SU(11) dim_C=94 : raw={raw_su11_94.labels} -> "
    f"{orbits_52211.labels} vs. {orbits_4331.labels}"
)

fig_eq, axes_eq = plt.subplots(1, 2, figsize=(12.4, 9.6))
hd_4211.plot(
    ax=axes_eq[0],
    layout="dimension",
    node_size=340,
    title="sl(8) Orbit [4, 2, 1, 1] (dim_C = 42, 11 leaves)",
)
hd_332.plot(
    ax=axes_eq[1],
    layout="dimension",
    node_size=340,
    title="sl(8) Orbit [3, 3, 2] (dim_C = 42, 10 leaves)",
)
fig_eq.tight_layout()
plt.show()
orbits_4211  # noqa: B018

# %% [markdown]
# ## 4. Reconverging Hasse Diagrams on Star Quivers and Theory Galleries
#
# Let us consider the $3\text{d}$ mirror of the $A_3$ Class $\mathcal{S}$
# trinion $T_4$, obtained by gluing three $T[\mathrm{SU}(4)]$ legs at a central
# $\mathrm{U}(4)$ gauge node ($\dim_{\mathbb{H}}\mathcal{M}_C = 21$). Although
# subtracting $E_6^{(1)}$ ($\Delta\dim_{\mathbb{H}}\mathcal{M}_C = -11$) and
# subtracting $E_7^{(1)}$ ($\Delta\dim_{\mathbb{H}}\mathcal{M}_C = -17$) reach
# distinct intermediate quivers, both branches reconverge onto the same
# $A_3^{(1)}$ leaf according to
# $$
# 21 \xrightarrow{\;E_6^{(1)}\;} 10 \xrightarrow{\;A_7^{(1)}\;} 3
# \xrightarrow{\;A_3^{(1)}\;} 0 \, ,
# \qquad
# 21 \xrightarrow{\;E_7^{(1)}\;} 4 \xrightarrow{\;A_1^{(1)}\;} 3
# \xrightarrow{\;A_3^{(1)}\;} 0 \, , \tag{3}
# $$
# where the integers denote $\dim_{\mathbb{H}}\mathcal{M}_C$ at each leaf.
#
# We display all five quivers of this diamond in one grid using
# `.plot_theory_gallery(...)`.

# %%
t4_star = mq.star_quiver([[1, 1, 1, 1]] * 3)
hd_t4 = t4_star.hasse_diagram(algebra=["A", "D", "E"])

print(hd_t4.summary())
print("Reconverging T_4 spines:", hd_t4.get_spines())

hd_t4.plot(
    layout="dimension",
    draw_quivers=True,
    quiver_size=0.19,
    quiver_node_color={"rebalancing": "orange!65"},
    title="Sicilian T_4 Star Hasse Diagram with Inset Quivers",
    figsize=(10.5, 10.6),
)
hd_t4.plot_theory_gallery(
    cols=3,
    label="N",
    node_size=260,
    font_size=8,
    node_color={"rebalancing": "orange!65"},
    figsize=(11.2, 6.6),
)
hd_t4  # noqa: B018

# %% [markdown]
# ## 5. Non-Simply-Laced and Orthosymplectic Hasse Diagrams
#
# Let us next examine non-simply-laced and orthosymplectic examples. The quiver
# $F_4^{(1)}$ realizes the closure of the minimal nilpotent orbit
# $\overline{\mathcal{O}}_{\min}(\mathfrak{f}_4)$ of quaternionic dimension
# $h^\vee(\mathfrak{f}_4) - 1 = 8$, while $2 \cdot F_4^{(1)}$ ($d = 17$)
# descends to $\varnothing$ through two consecutive $F_4^{(1)}$ subtractions.
# An orthosymplectic $D_6$ star quiver without framing ($d = 16$) likewise
# admits two $\mathrm{SU}(2)$ leg quotients down through $d = 13$ to $d = 10$,
# and `.identify_nilpotent_orbit("SO(6)")` identifies `[5, 1]` on
# $T[\mathrm{SO}(6)]$.

# %%
hd_f4 = mq.hasse_diagram(mq.affine_dynkin_quiver("F4"))
f4_orb = hd_f4.identify_nilpotent_orbit("F4")
hd_f4_k2 = mq.hasse_diagram(mq.affine_dynkin_quiver("F4", k=2))
so6_orb = mq.t_so_even(6).hasse_diagram().identify_nilpotent_orbit("SO(6)")

os_d6 = mq.star_quiver(
    [[1] * 6, [1] * 6, [3, 3]], central_node_type="SO_even"
)
hd_os_d6 = os_d6.hasse_diagram(
    quotients="SU(2)", quotient_depth_limit=2, max_quotient_jumps=2
)

print(
    f"2*F4^(1) slices={[e[2]['types'][0] for e in hd_f4_k2.edges]}, "
    f"F4^(1) orbit={f4_orb.labels} | T[SO(6)] orbit={so6_orb.labels}"
)
print(
    f"OS star dim_CB={[int(hd_os_d6[i].dim_cb) for i in range(len(hd_os_d6))]}"
)

fig_nsl, axes_nsl = plt.subplots(1, 2, figsize=(13.2, 8.8))
hd_f4_k2.plot(
    ax=axes_nsl[0],
    layout="dimension",
    draw_quivers=True,
    quiver_size=0.19,
    quiver_node_color={"rebalancing": "orange!65"},
    title="2*F4^(1) Non-Simply-Laced Hasse Diagram (17 -> 8 -> 0)",
)
hd_os_d6.plot(
    ax=axes_nsl[1],
    layout="dimension",
    draw_quivers=True,
    quiver_size=0.19,
    quiver_node_color={"rebalancing": "orange!65"},
    title="Unframed Orthosymplectic Star Hasse Diagram (16 -> 13 -> 10)",
)
fig_nsl.tight_layout()
plt.show()
so6_orb  # noqa: B018

# %% [markdown]
# ## 6. Quotient-Enriched Hasse Diagrams
#
# The keyword `quotients` in `hasse_diagram` adds dashed arrows for quotients
# $Q_u \mathbin{///} G_F$ ($\Delta\dim_{\mathbb{H}}\mathcal{M}_C = -\dim G_F$)
# together with the solid arrows from Kraft--Procesi subtraction.
#
# For $E_6^{(1)}$ ($d = 11$), the $\mathrm{SU}(2)$ quotient reaches $d = 8$ and
# descends via $A_3^{(1)} \to A_5^{(1)}$, while $\mathrm{USp}(4)$ opens a side
# branch on $E_8^{(1)}$.

# %%
hd_e6_q = mq.affine_dynkin_quiver("E6").hasse_diagram(quotients="SU(2)")
e8_aff = mq.affine_dynkin_quiver("E8")
hd_e8_usp = e8_aff.hasse_diagram(quotients="USp(4)")
e6_min_orb = hd_e6_q.identify_nilpotent_orbit("E6")

for u, v, edata in hd_e6_q.edges:
    print(f"E6^(1)+SU(2) Q{u} -> Q{v}: {edata['types']} ({edata['style']})")
print("E6^(1) minimal orbit :", [(o.label, o.dim) for o in e6_min_orb])

fig_e6q, axes_e6q = plt.subplots(1, 2, figsize=(13.6, 9.2))
hd_e6_q.plot(
    ax=axes_e6q[0],
    layout="dimension",
    draw_quivers=False,
    node_size=560,
    title="E6^(1) + SU(2) Poset (draw_quivers=False)",
)
hd_e6_q.plot(
    ax=axes_e6q[1],
    layout="dimension",
    draw_quivers=True,
    quiver_size=0.19,
    quiver_node_color={"rebalancing": "orange!65"},
    title="E6^(1) + SU(2) Callout Cards (draw_quivers=True)",
)
fig_e6q.tight_layout()
plt.show()
e6_min_orb  # noqa: B018

# %% [markdown]
# ## 7. Orthosymplectic Quotient Branches and Dual Solid-Dashed Edges
#
# The orthosymplectic star quiver of $20$ nodes for $E_8$ starts at $d = 29$,
# where `quotients=["SU(2)", "G2"]` with `max_depth=1` isolates the dashed
# $\mathrm{SU}(2)$ and $G_2$ leg quotients branching from $Q_0$. Both
# operations can also connect the same ordered pair of leaves. Whenever
# $(Q_u, Q_v)$ admits both a Kraft--Procesi slice and a quotient jump, as in
# $\mathrm{U}(1)-[\mathrm{U}(2)]$ (`[2]-(1)`) where $Q_0 \to Q_1$ carries both
# $A_1^{(1)}$ and $\mathrm{SO}(2)$, the edge dictionary records `style="both"`
# and `.plot()` bends the two arcs apart.

# %%
e8_os_dense = mq.star_quiver([[1] * 8, [1] * 8, [5, 3]], "SO_even")
hd_e8_os = e8_os_dense.hasse_diagram(quotients=["SU(2)", "G2"], max_depth=1)
hd_dual = mq.Quiver("[2]-(1)").hasse_diagram(quotients=True)

os_edges = [(u, v, d["types"], d["style"]) for u, v, d in hd_e8_os.edges]
dual_edge = hd_dual.edges[0][2]
print(f"E8_OS depth-1 edges : {os_edges}")
print(
    f"Dual [2]-(1) edge   : style={dual_edge['style']!r}, "
    f"kp={dual_edge['kp_types']}, quot={dual_edge['quotient_types']}"
)

hd_e8_os.plot(
    layout="dimension",
    draw_quivers=False,
    node_size=560,
    title="Orthosymplectic E8 Star Quotient Hasse Diagram (Depth 1)",
    figsize=(8.6, 5.8),
)
fig_dual, axes_dual = plt.subplots(1, 2, figsize=(11.6, 6.2))
hd_dual.plot(
    ax=axes_dual[0],
    layout="dimension",
    draw_quivers=False,
    node_size=560,
    title="Dual KP + Quotient Edge on [2]-(1) (draw_quivers=False)",
)
hd_dual.plot(
    ax=axes_dual[1],
    layout="dimension",
    draw_quivers=True,
    quiver_size=0.22,
    title="Dual KP + Quotient Edge on [2]-(1) (draw_quivers=True)",
)
fig_dual.tight_layout()
plt.show()
hd_dual  # noqa: B018

# %% [markdown]
# ## 8. Maximal Spines and Side-by-Side Spine Plots
#
# The method `hd.get_spines()` extracts all maximal chains from the top leaf to
# minimal leaves. With `hd.plot_spines(..., side_by_side=True)`, we compare the
# Kraft--Procesi trunk against each quotient branch while keeping the vertical
# grading by $\dim_{\mathbb{H}}\mathcal{M}_C$ aligned between columns.
#
# We also use `mq.interactive_spine_plot` below to isolate the four-step chain
# $\mathrm{USp}(4) \to D_4^{(1)} \to D_4^{(1)} \to D_6^{(1)}$ on $E_8^{(1)}$.

# %%
print("E6^(1) + SU(2) spines  :", hd_e6_q.get_spines())
print("E8^(1) + USp(4) spines :", hd_e8_usp.get_spines())

hd_e6_q.plot_spines(
    spine_choice="all",
    side_by_side=True,
    layout="dimension",
    draw_quivers=True,
    quiver_size=0.20,
    quiver_node_color={"rebalancing": "orange!65"},
    title="E6^(1) Spines: Kraft-Procesi Trunk vs. SU(2) Quotient Cascade",
    figsize=(12.2, 9.4),
)
mq.interactive_spine_plot(
    hd_e8_usp,
    spine_choice="longest",
    layout="hierarchical",
    draw_quivers=True,
    quiver_size=0.18,
    quiver_node_color={"rebalancing": "orange!65"},
    title="Longest E8^(1) + USp(4) Spine: USp(4) -> D4^(1) -> D4^(1) -> D6^(1)",
    figsize=(8.0, 10.6),
)
hd_e8_usp  # noqa: B018

# %% [markdown]
# ## 9. RG-Flow Diagrams (`DeformerDiagram`)
#
# We now turn to RG-flow diagrams constructed with `DeformerDiagram`. The
# routine `mq.deformation_diagram` scans rescaled Dynkin subtractions
# $Q_u \to Q_v$ over connected `Good` quivers (excluding rescaled affine
# remnants) subject to
# $$
# \dim_{\mathbb{H}}\mathcal{M}_H(Q_v) = \dim_{\mathbb{H}}\mathcal{M}_H(Q_0) \, ,
# \qquad
# \dim_{\mathbb{H}}\mathcal{M}_C(Q_v) < \dim_{\mathbb{H}}\mathcal{M}_C(Q_u) \, .
# \tag{4}
# $$
# On $2 \cdot E_6^{(1)}$ ($\dim_{\mathbb{H}}\mathcal{M}_C = 23$,
# $\dim_{\mathbb{H}}\mathcal{M}_H = 1$), this diagram contains $9$ theories and
# $20$ transitions converging onto the unique fixed point $A_1^{(1)}$ ($d = 1$).
#
# Passing `check_hb=False` with `layout="dim_hb"` instead grades all depth-$1$
# deformations of $T_4$ by $\dim_{\mathbb{H}}\mathcal{M}_H$.

# %%
e6_k2 = mq.affine_dynkin_quiver("E6", k=2)
dd_e6 = mq.deformation_diagram(e6_k2)
cb_values = sorted(
    {int(q.dim_cb) for q in dd_e6.theories.values()}, reverse=True
)
hb_values = {int(q.dim_hb) for q in dd_e6.theories.values()}

dd_t4_all = t4_star.deformation_diagram(check_hb=False, max_depth=1)
dd_t4_fi = t4_star.deformation_diagram(
    check_hb=False, fi_only=True, max_depth=1
)
dd_t4_e = t4_star.deformation_diagram(
    check_hb=False, algebra=["E"], max_depth=1
)

print(
    f"2*E6^(1) DeformerDiagram: {len(dd_e6)} theories, {len(dd_e6.edges)} "
    f"edges, HB={hb_values}, minimal={dd_e6.get_minimal_theories()}"
)
print(
    f"CB strata={cb_values} | T_4 depth-1 (check_hb=False): "
    f"all={len(dd_t4_all)} vs. fi_only={len(dd_t4_fi)}"
)

dd_e6.plot(
    layout="dimension",
    draw_quivers=True,
    quiver_size=0.16,
    quiver_node_color={"rebalancing": "orange!65"},
    title="2*E6^(1) Deformation Diagram Stratified by dim_CB",
    figsize=(13.6, 12.2),
)
dd_t4_e.plot(
    layout="dim_hb",
    draw_quivers=True,
    quiver_size=0.20,
    quiver_node_color={"rebalancing": "orange!65"},
    title="Sicilian T_4 Exceptional Deformations Stratified by dim_HB",
    figsize=(10.8, 8.6),
)
dd_e6  # noqa: B018

# %% [markdown]
# ## 10. Saving Diagrams to `.mqdb` Archives and TikZ Export
#
# We can save both `HasseDiagram` and `DeformerDiagram` objects on disk:
# `.save(...)` writes either diagram to a compressed `.mqdb` archive, while
# `mq.load(...)` restores all leaf quivers (stored up to isomorphism) together
# with their transition styles and slice labels.
#
# For LaTeX figures, `.to_tikz(...)` and `mq.tikz_preamble()` generate
# standalone TikZ code from the diagram layout, bending solid Kraft--Procesi
# arcs and dashed quotient arcs in opposite directions whenever an edge carries
# `style="both"`.

# %%
with tempfile.TemporaryDirectory() as tmpdir:
    hd_path = Path(tmpdir) / "hd_t4.mqdb"
    dd_path = Path(tmpdir) / "dd_e6.mqdb"
    hd_t4.save(hd_path)
    dd_e6.save(dd_path)
    hd_t4_reloaded = mq.load(hd_path)
    dd_e6_reloaded = mq.load(dd_path)

tikz_hd_t4 = hd_t4.to_tikz(layout="dimension")
tikz_dd_e6 = dd_e6.to_tikz(layout="dim_hb")
preamble_src = mq.tikz_preamble()
tikz_dual = hd_dual.to_tikz(layout="dimension")
tikz_src = mq.to_tikz(
    hd_dual, layout="dimension", node_color={0: "gold"}
)

print(
    f"Reloaded .mqdb diagrams: Hasse={len(hd_t4_reloaded)} leaves, "
    f"Deformer={len(dd_e6_reloaded)} theories, "
    f"{len(dd_e6_reloaded.edges)} edges"
)
print(
    f"Diagram TikZ lines: T_4={len(tikz_hd_t4.splitlines())}, "
    f"2*E6^(1)={len(tikz_dd_e6.splitlines())} | "
    f"preamble={preamble_src.splitlines()[0]}"
)
print("TikZ export for dual KP + quotient HasseDiagram:\n" + tikz_dual)
hd_t4_reloaded  # noqa: B018

# %% [markdown]
# ## 11. Decorated Subtraction, Decay and Fission, and Wreathing Modes
#
# Quivers with adjoint loops or symmetric $\mathrm{U}(1)$ clusters require
# `mode="decorated"` to track overlapping cones ($2A_1$, $2a_2$) and non-normal
# slices ($m$, arXiv:2202.01218). By contrast, `mode="decay_fission"`
# stratifies $\mathcal{M}_C(Q)$ from balance-preserving rank vectors without
# inserting rebalancing vertices (arXiv:2312.05304, arXiv:2401.08757).
#
# Symmetric quivers such as $E_6^{(1)}$ also admit `wreathing="S2"`
# (arXiv:2006.16994, arXiv:2410.12906), which folds two identical legs under
# $\mathbb{Z}_2$ into the two-step Coulomb Hasse diagram
# $$
# 11 \xrightarrow{\;c_3\;} 8 \xrightarrow{\;f_4\;} 0 \, , \tag{5}
# $$
# matching $\overline{\mathcal{O}}_{\tilde{A}_1}(\mathfrak{f}_4)$ on
# $\mathcal{M}_C(E_6^{(1)} / S_2)$.

# %%
q_sym4 = mq.Quiver("(4)@1-([1])")
hd_sym4 = q_sym4.hasse_diagram(mode="decorated")
hd_tsu4_df = mq.t_su(4).hasse_diagram(mode="decay_fission")
hd_e6_s2 = mq.affine_dynkin_quiver("E6").hasse_diagram(wreathing="S2")
orb_e6_s2 = hd_e6_s2.identify_nilpotent_orbit("F4")

print(
    f"Sym^4(C^2) decorated : {len(hd_sym4)} leaves, "
    f"slices={[d['types'][0] for _, _, d in hd_sym4.edges]}"
)
print(
    f"T[SU(4)] decay_fission: {[d['types'][0] for _, _, d in hd_tsu4_df.edges]}"
    f" | E6^(1)/S2 -> F4 orbit {orb_e6_s2.labels}"
)

fig_modes, axes_modes = plt.subplots(1, 3, figsize=(16.2, 7.8))
hd_sym4.plot(
    ax=axes_modes[0],
    layout="dimension",
    draw_quivers=True,
    quiver_size=0.19,
    title="Sym^4(C^2) Decorated (2A1 and m)",
)
hd_tsu4_df.plot(
    ax=axes_modes[1],
    layout="dimension",
    draw_quivers=True,
    quiver_size=0.18,
    title="T[SU(4)] Decay & Fission",
)
hd_e6_s2.plot(
    ax=axes_modes[2],
    layout="dimension",
    draw_quivers=True,
    quiver_size=0.20,
    title="Wreathed E6^(1) / S2 (c3 -> f4)",
)
fig_modes.tight_layout()
plt.show()

# %% [markdown]
# ## 12. Higgs-Branch, Full-Moduli, and 3d Mirror Dual Hasse Diagrams
#
# The vacuum moduli space of a 3d $\mathcal{N}=4$ quiver $Q$ at the
# superconformal point decomposes into mixed branches
# $\mathcal{C}_{\alpha,\beta} \times \mathcal{H}_\alpha$ (arXiv:2004.01675,
# arXiv:2409.16356). Under 3d mirror symmetry $(Q, Q^\vee)$, Coulomb and Higgs
# strata exchange and single-branch partial orders relate according to
# $$
# \mathfrak{H}\!\left(\mathcal{M}_C(Q)\right)^{\mathrm{op}}
# \cong \mathfrak{H}\!\left(\mathcal{M}_C(Q^\vee)\right) \, , \qquad
# \mathfrak{H}\!\left(\mathcal{M}_C(Q)\right)
# \cong \mathfrak{H}\!\left(\mathcal{M}_H(Q^\vee)\right) \, , \tag{6}
# $$
# where $\mathfrak{H}(\mathcal{M})$ denotes the slice-labeled Hasse diagram of
# symplectic leaves of $\mathcal{M}$, while `.dual_diagram()` reverses covering
# arrows and swaps Kleinian $A_k$ with minimal $a_k$ slices. Passing
# `branch="higgs"` decomposes $\mathcal{M}_H(Q)$, whereas `branch="full"` maps
# all mixed phases $\mathcal{C}_{\alpha,\beta} \times \mathcal{H}_\alpha$ graded
# by total quaternionic dimension
# $d = \dim_{\mathbb{H}}\mathcal{C}_{\alpha,\beta} +
# \dim_{\mathbb{H}}\mathcal{H}_\alpha$.

# %%
q_el_su4 = mq.t_su([2, 1, 1], [1, 1, 1, 1])
q_mr_su4 = mq.t_su([1, 1, 1, 1], [2, 1, 1])
hd_el_cb = q_el_su4.hasse_diagram()
hd_mr_cb = q_mr_su4.hasse_diagram()
hd_mr_hb = q_mr_su4.hasse_diagram(branch="higgs")
hd_full_sqcd = mq.Quiver("[2]-(1)-(1)-[2]").hasse_diagram(branch="full")

iso_dual = hd_el_cb.dual_diagram().is_isomorphic(hd_mr_cb)
iso_cb_hb = hd_el_cb.is_isomorphic(hd_mr_hb)
print(
    f"3d mirror diagram checks: CB(Q)^op ~= CB(Q^v) is {iso_dual}, "
    f"CB(Q) ~= HB(Q^v) is {iso_cb_hb} | "
    f"full moduli phases={len(hd_full_sqcd)}"
)

fig_br, axes_br = plt.subplots(1, 2, figsize=(13.2, 8.2))
hd_mr_hb.plot(
    ax=axes_br[0],
    layout="dimension",
    draw_quivers=True,
    quiver_size=0.20,
    title="Higgs-Branch Hasse Diagram of T_[1^4]^[2,1,1][SU(4)]",
)
hd_full_sqcd.plot(
    ax=axes_br[1],
    layout="hierarchical",
    node_size=520,
    title="Full Coulomb-Higgs Phase Diagram of [2]-(1)-(1)-[2]",
)
fig_br.tight_layout()
plt.show()

# %% [markdown]
# ## 13. Slice-Labeled Orbit Disambiguation in Classical and Exceptional Types
#
# Distinct nilpotent orbits can share both the same complex dimension and the
# same unlabeled closure diagram. In exceptional Lie algebras, $(A_4, D_4)$ at
# $\dim_{\mathbb{C}} = 60$ in $E_6$ and $(B_3, C_3)$ at $\dim_{\mathbb{C}} = 42$
# in $F_4$ have isomorphic $13$-node and $12$-node closure diagrams separated
# only by their top covering slices, namely
# $$
# E_6:\; A_4 \xrightarrow{\;3 C_2\;} D_4(a_1) \xleftarrow{\;G_2\;} D_4 \, ,
# \qquad
# F_4:\; B_3 \xrightarrow{\;G_2\;} F_4(a_3) \xleftarrow{\;4 G_2\;} C_3 \, .
# \tag{7}
# $$
# Among unitary magnetic quivers in $\mathfrak{sl}_7$ ($A_6$), $[4, 1^3]$ and
# $[3, 2, 2]$ at $\dim_{\mathbb{C}} = 30$ likewise share an eight-leaf linear
# Hasse diagram and differ only in their top slice ($A_2$ versus $a_1$). Since
# `hd.identify_nilpotent_orbit` normalizes slice labels for all simple types
# $A$--$G$ before falling back to the unlabeled Hasse diagram,
# `match_slices=True` separates $[4, 1^3]$ from $[3, 2, 2]$ in $A_6$ (whereas
# `match_slices=False` returns both) and identifies magnetic quivers in $G_2$,
# $D_3$, $B_3$, and $A_7$.

# %%
hd_g2_a1 = (
    mq.get_nilpotent_orbit("G2", "G2(a1)")
    .magnetic_quiver()
    .hasse_diagram(mode="decorated")
)
hd_d3_reg = mq.t_su(4).hasse_diagram()
hd_b3_s2 = mq.affine_dynkin_quiver("D4").hasse_diagram(wreathing="S2")
hd_a7_4211 = mq.t_su([1] * 8, mq.dual_partition([4, 2, 1, 1])).hasse_diagram()

hd_a6_4111 = mq.t_su([1] * 7, mq.dual_partition([4, 1, 1, 1])).hasse_diagram()
hd_a6_322 = mq.t_su([1] * 7, mq.dual_partition([3, 2, 2])).hasse_diagram()
a6_unlabeled = hd_a6_4111.identify_nilpotent_orbit(
    "A6", match_slices=False, warn=False
).labels

orb_g2 = hd_g2_a1.identify_nilpotent_orbit("G2", strict_poset=True).labels
orb_d3 = hd_d3_reg.identify_nilpotent_orbit("D3", strict_poset=True).labels
orb_b3 = hd_b3_s2.identify_nilpotent_orbit("B3", strict_poset=True).labels
orb_a7 = hd_a7_4211.identify_nilpotent_orbit("A7", strict_poset=True).labels
print(f"G2: {orb_g2} | D3: {orb_d3} | B3: {orb_b3} | A7: {orb_a7}")
print(
    f"A6 dim_C=30: unlabeled={a6_unlabeled} -> slice-aware "
    f"{hd_a6_4111.identify_nilpotent_orbit('A6').labels} vs. "
    f"{hd_a6_322.identify_nilpotent_orbit('A6').labels}"
)

fig_exc, axes_exc = plt.subplots(1, 3, figsize=(15.8, 7.8))
hd_g2_a1.plot(
    ax=axes_exc[0],
    layout="dimension",
    draw_quivers=True,
    quiver_size=0.20,
    title="G2(a1) Magnetic Quiver (A1 -> m -> g2)",
)
mq.nilpotent_orbit_hasse_diagram("F4", root_orbit="B3", min_dim=34).plot(
    ax=axes_exc[1],
    layout="dimension",
    node_size=440,
    title="F4 Closure of B3 (Top Slice G2)",
)
mq.nilpotent_orbit_hasse_diagram("F4", root_orbit="C3", min_dim=34).plot(
    ax=axes_exc[2],
    layout="dimension",
    node_size=440,
    title="F4 Closure of C3 (Top Slice 4G2)",
)
fig_exc.tight_layout()
plt.show()
