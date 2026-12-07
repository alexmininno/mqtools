"""Tutorial 13: Hasse diagrams, deformation diagrams, and visualization."""

# %% [markdown]
# # Tutorial 13: Hasse Diagrams, Deformation Diagrams, and Visualization
#
# In this tutorial, we build directed acyclic graphs starting from a parent
# $3\text{d}\ \mathcal{N}=4$ magnetic quiver $Q_0$. Two distinct directed
# graphs, with complementary physical interpretations, arise from the same
# parent quiver $Q_0$. We use `HasseDiagram` on a fixed theory in order to
# stratify the Coulomb branch $\mathcal{M}_C(Q_0)$ into its partial order of
# Beauville--Kaledin symplectic leaves, whereas `DeformerDiagram` maps mass and
# Fayet--Iliopoulos (FI) renormalization-group flows between distinct infrared
# theories at fixed quaternionic Higgs dimension.
#
# ## 1. Linear Symplectic Leaf Stratification with Inset Quivers
#
# Let us start with the self-mirror linear quiver $T[\mathrm{SU}(4)]$, whose
# six-dimensional Coulomb branch coincides with the regular nilpotent cone
# $\mathcal{N}_{\mathfrak{sl}_4}$. The routine `mq.hasse_diagram` decomposes
# this cone into five totally ordered symplectic leaves. From top to bottom,
# the first transition removes the Kleinian surface slice $A_3$ (realized after
# Crawley--Boevey unframing as the four-edge graph $\mathfrak{u}(1)
# \stackrel{4}{=} \mathfrak{u}(1)$), and the lower steps subtract two
# intermediate $A_1^{(1)}$ slices before terminating on the minimal $A_3^{(1)}$
# nilpotent orbit. Each stratum vertex can display its own rebalanced leaf
# quiver. We set `layout="dimension"` together with `draw_quivers=True` so that
# every leaf appears inside a rounded callout box, coloring rebalancing nodes
# in orange through `quiver_node_color`.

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
# ## 2. Bifurcating Nilpotent Orbit Hasse Diagrams
#
# Higher-rank nilpotent cones, however, no longer form single linear chains of
# orbits. On $T[\mathrm{SU}(6)]$, recursive Kraft--Procesi subtraction
# stratifies the regular nilpotent closure of $\mathfrak{sl}_6$,
# $$
# \mathcal{M}_C\bigl(T[\mathrm{SU}(6)]\bigr)
# = \overline{\mathcal{O}}_{[6]} \subset \mathfrak{sl}_6 \, , \qquad
# \dim_{\mathbb{H}}\overline{\mathcal{O}}_{[6]} = 15 \, , \qquad
# \bigl|\mathcal{P}(6)\bigr| = 11 \, , \tag{1}
# $$
# where the eleven partitions in $\mathcal{P}(6)$ form incomparable diamond
# bifurcations at quaternionic dimensions $12$ and $9$.
#
# The option `draw_quivers=False` draws this eleven-vertex poset with staggered
# slice labels along each branching fan.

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
# ## 3. Poset-Aware Disambiguation of Equidimensional Nilpotent Orbits
#
# In $\mathfrak{sl}_8$ and $\mathfrak{sl}_{11}$, distinct nilpotent orbits can
# share the very same complex dimension, as occurs for the two pairs
# $$
# \dim_{\mathbb{C}}\mathcal{O}_{[4,2,1,1]}^{\mathfrak{sl}_8}
# = \dim_{\mathbb{C}}\mathcal{O}_{[3,3,2]}^{\mathfrak{sl}_8} = 42 \, ,
# \qquad
# \dim_{\mathbb{C}}\mathcal{O}_{[5,2,2,1,1]}^{\mathfrak{sl}_{11}}
# = \dim_{\mathbb{C}}\mathcal{O}_{[4,3,3,1]}^{\mathfrak{sl}_{11}} = 94 \, .
# \tag{2}
# $$
# Dimension lookup alone returns both partitions. Since their closure
# subgraphs differ in both total leaf count and elementary transverse slice
# sequence, `.identify_nilpotent_orbit(...)` (with poset matching active by
# default) compares the full dimension-graded closure graph against
# `NilpotentOrbitCatalog` in order to isolate the unique partition label. We
# plot the two equidimensional $\mathfrak{sl}_8$ posets side by side in the
# figure below to compare their branching strata.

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
# ## 4. Reconverging Star Hasse Diagrams and Theory Galleries
#
# Let us consider the $3\text{d}$ mirror of the $A_3$ class-$\mathcal{S}$
# trinion $T_4$, which we obtain by gluing three $T[\mathrm{SU}(4)]$ legs at a
# central $\mathrm{U}(4)$ gauge node ($\dim_{\mathbb{H}}\mathcal{M}_C = 21$).
# Two maximal exceptional subtractions open out of the root theory. Although
# subtracting $E_6^{(1)}$ ($\Delta\dim_{\mathbb{H}} = 11$) and subtracting
# $E_7^{(1)}$ ($\Delta\dim_{\mathbb{H}} = 17$) land on different intermediate
# quivers, both branches reconverge onto the same $A_3^{(1)}$ leaf along
# $$
# 21 \xrightarrow{\;E_6^{(1)}\;} 10 \xrightarrow{\;A_7^{(1)}\;} 3
# \xrightarrow{\;A_3^{(1)}\;} 0 \, ,
# \qquad
# 21 \xrightarrow{\;E_7^{(1)}\;} 4 \xrightarrow{\;A_1^{(1)}\;} 3
# \xrightarrow{\;A_3^{(1)}\;} 0 \, , \tag{3}
# $$
# where the integers record $\dim_{\mathbb{H}}\mathcal{M}_C$ at each stratum.
# This reconverging diamond leaves five non-isomorphic leaf quivers in the
# stratified poset. We display all five deduplicated leaf quivers in one grid
# below through `.plot_theory_gallery(...)`, highlighting the active
# rebalancing nodes on each intermediate stratum.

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
# ## 5. Non-Simply-Laced and Multi-Step Orthosymplectic Hasse Diagrams
#
# Let us next examine non-simply-laced and orthosymplectic Hasse diagrams. The
# untwisted affine quiver $F_4^{(1)}$ realizes the minimal nilpotent closure
# $\overline{\mathcal{O}}_{\min}(\mathfrak{f}_4)$ of quaternionic dimension
# $h^\vee(\mathfrak{f}_4) - 1 = 8$, whereas its doubled counterpart $2 \cdot
# F_4^{(1)}$ of Coulomb dimension $17$ descends to the origin through two
# consecutive $F_4^{(1)}$ Kraft--Procesi subtractions. Orthosymplectic star
# quivers admit recursive flavor leg quotients in the same manner. On an
# unframed orthosymplectic $D_6$ star of Coulomb dimension $16$, two
# $\mathrm{SU}(2)$ quotient steps descend through dimension $13$ to $10$, while
# `.identify_nilpotent_orbit("SO(6)")` finds `[5, 1]` on $T[\mathrm{SO}(6)]$.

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
# ## 6. Unitary and Classical Quotient-Enriched Hasse Diagrams
#
# The keyword `quotients` enriches a Hasse diagram with dashed hyperkähler
# quotient arrows $Q_u \mathbin{///} H$ of dimension drop
# $\Delta\dim_{\mathbb{H}}\mathcal{M}_C = \dim H$ beside solid Kraft--Procesi
# slices. These dashed jumps open additional side branches out of the parent
# theory.
#
# On $E_6^{(1)}$, an $\mathrm{SU}(2)$ leg quotient drops from dimension $11$ to
# $8$ before descending along $A_3^{(1)} \to A_5^{(1)}$ (and $\mathrm{USp}(4)$
# acts analogously on $E_8^{(1)}$).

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
# ## 7. Orthosymplectic Quotient Branches and Dual Solid-Dashed Transitions
#
# On the twenty-node orthosymplectic $E_8$ star quiver, restricting
# `quotients=["SU(2)", "G2"]` to depth $1$ isolates the dashed $\mathrm{SU}(2)$
# and $G_2$ leg quotients branching out of the root theory. Distinct physical
# mechanisms can still connect the very same pair of endpoints. Whenever a
# Kraft--Procesi subtraction and a hyperkähler leg quotient link the same
# ordered pair of theories, i.e., when both operations leave isomorphic
# daughters, `HasseDiagram` merges them into one dual transition. Its edge
# metadata dictionary then assigns the combined flag `style="both"`. The
# plotter draws a curved solid Kraft--Procesi arc beside a parallel dashed
# quotient arc so that neither physical operation hides the other in the
# stratified figure. Let us verify this coincidence on `[2]-(1)`. There, the
# single step to the empty leaf carries both an $A_1^{(1)}$ slice and an
# $\mathrm{SO}(2)$ flavor quotient.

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
# ## 8. Maximal Spine Extraction and Side-by-Side Spine Plots
#
# The method `hd.get_spines()` decomposes any quotient-enriched diagram into
# its maximal root-to-sink chains. We compare the primary Kraft--Procesi trunk
# against every hyperkähler quotient cascade in a single figure through
# `hd.plot_spines(...)` (with side-by-side subplots enabled), keeping the
# vertical Coulomb-dimension grading aligned between adjacent columns for
# direct comparison. In addition, `mq.interactive_spine_plot` isolates the
# longest four-step $\mathrm{USp}(4) \to D_4^{(1)} \to D_4^{(1)} \to D_6^{(1)}$
# chain on $E_8^{(1)}$.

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
# ## 9. Higgs-Branch-Preserving `DeformerDiagram` Posets
#
# We now turn to Higgs-branch-preserving RG posets built with
# `DeformerDiagram`. The method `q.deformation_diagram(...)` applies
# single-step scaled Dynkin subtractions $Q \to Q'$ over connected good
# daughters (excluding scaled affine remnants) subject to
# $$
# \dim_{\mathbb{H}}\mathcal{M}_H(Q') = \dim_{\mathbb{H}}\mathcal{M}_H(Q_0) \, ,
# \qquad
# \dim_{\mathbb{H}}\mathcal{M}_C(Q') < \dim_{\mathbb{H}}\mathcal{M}_C(Q_0) \, .
# \tag{4}
# $$
# On $2 \cdot E_6^{(1)}$ ($\dim_{\mathbb{H}}\mathcal{M}_C = 23$ and
# $\dim_{\mathbb{H}}\mathcal{M}_H = 1$), this search finds nine infrared
# theories and twenty transitions terminating on $\mathfrak{u}(1) =
# \mathfrak{u}(1)$. Optional keyword flags allow us to relax or tighten this
# Higgs-branch condition.
#
# Below, setting `check_hb=False` with `layout="dim_hb"` stratifies all
# depth-$1$ deformations of $T_4$ by Higgs dimension.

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
# ## 10. Diagram Persistence (`.mqdb`) and Standalone TikZ Export
#
# Finally, completed diagrams can be archived on disk and exported into
# standalone LaTeX figures. Both diagram classes write compressed `.mqdb` files
# through `.save(...)` and reload via `mq.load(...)` (preserving every
# deduplicated leaf quiver together with all transition styles and slice
# labels). Standalone TikZ output requires no manual coordinate placement. When
# we call `.to_tikz(...)` on a diagram containing dual transitions between the
# same pair of vertices, the exporter bends the solid Kraft--Procesi arc and
# the dashed quotient arc in opposite directions so that parallel edges remain
# legible in print.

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
