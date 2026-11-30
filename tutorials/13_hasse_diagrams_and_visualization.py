"""Tutorial 13: Hasse diagrams, deformation diagrams, and visualization."""

# %% [markdown]
# # Tutorial 13: Hasse Diagrams, Deformation Diagrams, and Visualization
#
# From a parent $3\text{d}\ \mathcal{N}=4$ magnetic quiver $Q_0$, `mqtools`
# builds and plots two distinct directed acyclic graphs (DAGs):
# `HasseDiagram` stratifies the Coulomb-branch symplectic leaves $\mathcal{L}
# \subset \mathcal{M}_C(Q_0)$ of a fixed theory under Beauville--Kaledin
# decomposition, whereas `DeformerDiagram` maps Higgs-branch-preserving mass
# and Fayet--Iliopoulos renormalization-group flows between distinct infrared
# theories.
#
# ## 1. Linear Symplectic Leaf Stratification with Inset Quivers
#
# On the self-mirror linear chain $T[\mathrm{SU}(4)]$, `mq.hasse_diagram`
# stratifies the regular nilpotent cone $\mathcal{N}_{\mathfrak{sl}_4}$
# ($\dim_{\mathbb{H}}\mathcal{M}_C = 6$) into five symplectic leaves `Q0`..`Q4`
# connected by the Kleinian slice $A_3$ ($\mathfrak{u}(1) \stackrel{4}{=}
# \mathfrak{u}(1)$ after unframing) followed by $A_1^{(1)}$, $A_1^{(1)}$, and
# $A_3^{(1)}$. Passing `layout="dimension"`, `draw_quivers=True`, and
# `quiver_node_color={"rebalancing": "orange!65"}` draws each leaf quiver
# inside a rounded callout card (with $\varnothing$ on the trivial sink `Q4`)
# and colors every $\mathrm{U}(1)$ rebalancing node in orange.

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
# Recursive Kraft--Procesi subtraction on $T[\mathrm{SU}(6)]$ stratifies the
# regular nilpotent cone of $\mathfrak{sl}_6$,
# $$
# \mathcal{M}_C\bigl(T[\mathrm{SU}(6)]\bigr)
# = \overline{\mathcal{O}}_{[6]} \subset \mathfrak{sl}_6 \, , \qquad
# \dim_{\mathbb{H}}\overline{\mathcal{O}}_{[6]} = 15 \, , \qquad
# \bigl|\mathcal{P}(6)\bigr| = 11 \, , \tag{1}
# $$
# producing incomparable diamond bifurcations at $\dim_{\mathbb{H}} = 12$
# ($[4, 1^2]$ versus $[3, 3]$) and $\dim_{\mathbb{H}} = 9$ ($[3, 1^3]$ versus
# $[2^3]$). Setting `draw_quivers=False` plots the 11-vertex poset with
# staggered horizontal slice pills along each fan of transitions.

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
# Starting at $\mathfrak{sl}_8$ and $\mathfrak{sl}_{11}$, distinct nilpotent
# orbits can share equal complex dimensions,
# $$
# \dim_{\mathbb{C}}\mathcal{O}_{[4,2,1,1]}^{\mathfrak{sl}_8}
# = \dim_{\mathbb{C}}\mathcal{O}_{[3,3,2]}^{\mathfrak{sl}_8} = 42 \, ,
# \qquad
# \dim_{\mathbb{C}}\mathcal{O}_{[5,2,2,1,1]}^{\mathfrak{sl}_{11}}
# = \dim_{\mathbb{C}}\mathcal{O}_{[4,3,3,1]}^{\mathfrak{sl}_{11}} = 94 \, .
# \tag{2}
# $$
# While dimension lookup alone returns both candidates,
# `hd.identify_nilpotent_orbit(algebra, check_poset=True)` matches the
# dimension-graded closure poset and $A_r$ slice labels against
# `NilpotentOrbitCatalog` to isolate each partition.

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
# Gauging the diagonal $\mathrm{SU}(4)$ of three $T[\mathrm{SU}(4)]$ legs forms
# the $3\text{d}$ mirror of the $A_3$ class-$\mathcal{S}$ trinion $T_4$
# ($\dim_{\mathbb{H}}\mathcal{M}_C = 21$). Its UV root `Q0` admits two maximal
# Kraft--Procesi subtractions, $E_6^{(1)}$ ($\Delta\dim_{\mathbb{H}} = 11$) and
# $E_7^{(1)}$ ($\Delta\dim_{\mathbb{H}} = 17$), which reconverge onto the
# $\dim_{\mathbb{H}} = 3$ $A_3^{(1)}$ leaf `Q3` via
# $$
# 21 \xrightarrow{\;E_6^{(1)}\;} 10 \xrightarrow{\;A_7^{(1)}\;} 3
# \xrightarrow{\;A_3^{(1)}\;} 0 \, ,
# \qquad
# 21 \xrightarrow{\;E_7^{(1)}\;} 4 \xrightarrow{\;A_1^{(1)}\;} 3
# \xrightarrow{\;A_3^{(1)}\;} 0 \, , \tag{3}
# $$
# while `plot_theory_gallery` lays out every deduplicated leaf `Q0`..`Q4` in a
# subplot grid.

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
# Non-simply-laced affine Dynkin quivers such as $F_4^{(1)}$ realize minimal
# nilpotent orbit closures of quaternionic dimension $h^\vee(\mathfrak{g}) - 1$
# ($\dim_{\mathbb{H}}\overline{\mathcal{O}}_{\min}(\mathfrak{f}_4) = 8$), while
# $2 \cdot F_4^{(1)}$ ($\dim_{\mathbb{H}}\mathcal{M}_C = 17$) decays through
# two sequential $F_4^{(1)}$ Kraft--Procesi transitions with oriented
# root-length double bonds. On the unframed orthosymplectic star quiver `os_d6`
# ($\dim_{\mathbb{H}}\mathcal{M}_C = 16$), recursive $\mathrm{SU}(2)$ quotient
# subtraction (`quotient_depth_limit=2, max_quotient_jumps=2`) builds the
# three-theory chain `Q0 -> Q1 -> Q2` (`16 -> 13 -> 10`) with $\mathrm{USp}(2)$
# rebalancing nodes in orange, while `identify_nilpotent_orbit("SO(6)")` on
# $T[\mathrm{SO}(6)]$ matches the regular $D_3$ orbit `[5, 1]`.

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
# Passing `quotients=...` supplements solid Kraft--Procesi slices with dashed
# hyperkähler quotient jumps $Q_u \mathbin{///} H$
# ($\Delta\dim_{\mathbb{H}}\mathcal{M}_C = \dim H$). On $E_6^{(1)}$,
# `quotients="SU(2)"` jumps from $\dim_{\mathbb{H}} = 11$ to $8$ and decays via
# $A_3^{(1)} \to A_5^{(1)}$; on $E_8^{(1)}$, `quotients="USp(4)"` jumps from
# $29$ to $19$ and decays via $D_4^{(1)} \to D_4^{(1)} \to D_6^{(1)}$.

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
# On the 20-node orthosymplectic $E_8$ star `e8_os_dense`, passing
# `quotients=["SU(2)", "G2"]` branches into dashed $\mathrm{SU}(2)$ and $G_2$
# leg quotients at depth $1$. When both a Kraft--Procesi slice and a
# hyperkähler quotient link the same parent and daughter theory `(u, v)` ---
# such as `[2]-(1)` under `quotients=True`, where `Q0 -> Q1` carries
# `kp_types=["A1^(1)"]` and `quotient_types=["SO(2)"]` --- `HasseDiagram` sets
# `style="both"` and draws parallel curved solid and dashed arcs.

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
# Calling `hd.get_spines()` decomposes a quotient-enriched `HasseDiagram` into
# maximal root-to-sink chains. Passing `spine_choice="all", side_by_side=True`
# to `hd.plot_spines(...)` compares the solid Kraft--Procesi trunk against each
# quotient cascade in one figure, whereas `mq.interactive_spine_plot(...,
# spine_choice="longest")` isolates the four-step $\mathrm{USp}(4) \to
# D_4^{(1)} \to D_4^{(1)} \to D_6^{(1)}$ chain of $E_8^{(1)}$.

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
# Unlike `HasseDiagram`, `q.deformation_diagram(...)` (`DeformerDiagram`) maps
# single-step scaled Dynkin deformations $Q \to Q'$ governed by `QuiverDeformer`
# over connected `"Good"` non-scaled-affine daughters satisfying
# $$
# \dim_{\mathbb{H}}\mathcal{M}_H(Q') = \dim_{\mathbb{H}}\mathcal{M}_H(Q_0) \, ,
# \qquad
# \dim_{\mathbb{H}}\mathcal{M}_C(Q') < \dim_{\mathbb{H}}\mathcal{M}_C(Q_0) \, .
# \tag{4}
# $$
# On $2 \cdot E_6^{(1)}$ ($\dim_{\mathbb{H}}\mathcal{M}_C = 23$,
# $\dim_{\mathbb{H}}\mathcal{M}_H = 1$), `deformation_diagram` finds $9$
# theories and $20$ transitions converging onto $\mathfrak{u}(1) =
# \mathfrak{u}(1)$. Setting `check_hb=False` with `layout="dim_hb"` separates
# Higgs-branch-increasing, conserving, and decreasing moves, while
# `fi_only=True` drops affine Kraft--Procesi templates.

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
# Both `HasseDiagram` and `DeformerDiagram` serialize to compressed `.mqdb`
# archives via `.save(...)` and reload via `mq.load(...)` with all stored
# quivers and edge metadata intact. For LaTeX manuscripts, `.to_tikz(...)` and
# `mq.to_tikz(diag, layout=..., show_dim=..., node_color=...)` export diagram
# posets (including parallel `bend left=18` and `bend right=18` arcs on
# `style="both"` edges and per-node theory-box fills) together with
# `mq.tikz_preamble()`.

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
