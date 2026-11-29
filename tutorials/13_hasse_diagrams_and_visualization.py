"""Tutorial 13: Hasse diagrams, deformation diagrams, and visualization."""

# %% [markdown]
# # Tutorial 13: Hasse Diagrams, Deformation Diagrams, and Visualization
#
# A $3\text{d}\ \mathcal{N}=4$ magnetic quiver $Q = (V_{\text{gauge}} \sqcup
# V_{\text{flavor}}, E)$ represents gauge algebras as circular vertices, flavor
# symmetries as square framing boxes, and bifundamental or higher-charge matter
# as weighted edges and self-loops. Beyond individual quiver layouts and
# publication TikZ exports, `mqtools` constructs and plots two distinct
# directed acyclic graphs from a parent quiver $Q_0$: `HasseDiagram` stratifies
# the Coulomb-branch symplectic leaves $\mathcal{L} \subset \mathcal{M}_C(Q_0)$
# of a fixed theory, whereas `DeformerDiagram` maps out Higgs-branch-preserving
# mass and Fayet--Iliopoulos renormalization-group flows between distinct
# theories.
#
# ## 1. Star-Aware, Necklace, and Dense Multi-Legged Quiver Layouts
#
# Both `q.plot(...)` and `mq.plot_quiver(...)` color unitary and special-unitary
# vertices in cyan (`U`, `SU`), orthogonal vertices in red (`SO`), and
# symplectic vertices in blue (`USp`). Setting `layout="auto"` detects central
# star hubs and linear chains, `"circular"` arranges affine necklace quivers
# around a circle, and compact `node_size` values (`200..450` $\text{pt}^2$ in
# place of the default `900` $\text{pt}^2$) keep short edges legible on
# 20-vertex star quivers.

# %%
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt

import mqtools as mq


e8_aff = mq.affine_dynkin_quiver("E8")
a5_aff = mq.affine_dynkin_quiver("A5")
e8_os_dense = mq.star_quiver([[1] * 8, [1] * 8, [5, 3]], "SO_even")

print(
    f"E8^(1): |V|={e8_aff.n}, CB={int(e8_aff.dim_cb)} | "
    f"A5^(1): |V|={a5_aff.n}, CB={int(a5_aff.dim_cb)} | "
    f"E8_OS star: |V|={e8_os_dense.n}, CB={int(e8_os_dense.dim_cb)}"
)

mq.plot_quivers(
    {
        "Affine E8^(1): Star-Aware Auto Layout": e8_aff,
        "Affine A5^(1): Circular Necklace Layout": a5_aff,
    },
    layout=["auto", "circular"],
    label=["N", "index"],
    node_size=380,
    figsize=(10.5, 4.4),
    title="Star-Aware Auto Layout Versus Circular Necklace Layout",
)
e8_os_dense.plot(
    layout="auto",
    label="N",
    node_size=210,
    font_size=7,
    edge_width=1.3,
    title="20-Node Orthosymplectic E8 Star Quiver (node_size=210)",
    figsize=(8.8, 4.8),
)
e8_aff  # noqa: B018

# %% [markdown]
# ## 2. Per-Node Marker Scaling, Custom Shapes, and Planar Coordinates
#
# Passing a dictionary `{node_idx: area}` to `node_size` scales individual gauge
# vertices with rank $N_i$, while `flavor_node_size`, `gauge_shape` (such as
# hexagonal `"h"`), and `flavor_shape` (such as diamond `"D"`) customize marker
# geometry. In addition to `"linear"`, `"kamada_kawai"`, `"spring"`, and
# `"spectral"` embeddings, passing explicit planar coordinates `{idx: (x, y)}`
# pins vertices carrying adjoint self-loops and multi-edges.

# %%
t_su4 = mq.t_su(4)
per_node_areas = {i: 240 + 110 * nd.N for i, nd in enumerate(t_su4.nodes)}
mq.plot_quiver(
    t_su4,
    layout="linear",
    label="algebra",
    node_size=per_node_areas,
    flavor_node_size=520,
    gauge_shape="h",
    flavor_shape="D",
    font_size=8,
    show_legend=True,
    title="T[SU(4)] with Rank-Scaled Hexagonal Gauge and Diamond Flavor Nodes",
    figsize=(7.2, 3.3),
)

rendered_modes: list[str] = []
for mode in ("linear", "kamada_kawai", "spring", "spectral"):
    fig_tmp = mq.plot_quiver(t_su4, layout=mode, show=False, return_fig=True)
    rendered_modes.append(mode)
    plt.close(fig_tmp)

q_charged = mq.Quiver("(2)@1 - (3) == [2]")
custom_coords = {0: (0.0, 0.0), 1: (1.6, 0.0), 2: (3.2, 0.5)}
mq.plot_quiver(
    q_charged,
    layout=custom_coords,
    label="excess",
    show_legend=True,
    title="Adjoint Self-Loop and Double Framing Edge at Custom Coordinates",
    figsize=(6.8, 3.5),
)
print(
    f"Verified layout engines: {rendered_modes} | "
    f"q_charged excess={q_charged.excess}"
)
q_charged  # noqa: B018

# %% [markdown]
# ## 3. Defining Dimensions Versus Cartan Ranks and TikZ Export
#
# While defining dimension $N$ and Cartan rank $r$ agree on $\mathfrak{u}(N)$,
# special-unitary and orthosymplectic algebras satisfy
# $$
# r(\mathfrak{su}(N)) = N - 1 \, , \qquad
# r(\mathfrak{so}(2r)) = r \, , \qquad
# r(\mathfrak{so}(2r+1)) = r \, , \qquad
# r(\mathfrak{usp}(2r)) = r \, . \tag{1}
# $$
# Selecting `label="N"` displays defining vector dimensions, `label="rank"`
# displays the Cartan ranks entering $\dim_{\mathbb{H}}\mathcal{M}_C = \sum_i
# r_i$, and `label="cluster"` labels connected components after a
# junction-splitting quotient. For LaTeX manuscripts, `mq.to_tikz(q, ...)` and
# `mq.tikz_preamble()` generate standalone `tikzpicture` code.

# %%
os_chain = mq.Quiver("SO(8) - USp(6) - [SO(6)]")
d4_aff = mq.affine_dynkin_quiver("D4")
d4_split = mq.quotient_subtract(d4_aff, "SU(2)")

mq.plot_quivers(
    {
        "label='N' (Defining 8, 6, 6)": os_chain,
        "label='rank' (Cartan 4, 3, 3)": os_chain,
        "D4^(1)///SU(2): label='cluster'": d4_split,
    },
    layout=["linear", "linear", "spring"],
    label=["N", "rank", "cluster"],
    node_size=360,
    figsize=(11.0, 3.6),
    title="Node Label Modes Across Orthosymplectic and Disconnected Quivers",
)

tikz_src = mq.to_tikz(os_chain, show_excess=True)
preamble_src = mq.tikz_preamble()
print(
    f"os_chain N={[nd.N for nd in os_chain.nodes]}, "
    f"ranks={[nd.rank for nd in os_chain.nodes]}, "
    f"dim_CB={int(os_chain.dim_cb)}, d4_split ncc={d4_split.ncc}"
)
print(f"TikZ preamble header: {preamble_src.splitlines()[0]}")
print("TikZ export for SO(8) - USp(6) - [SO(6)]:\n" + tikz_src)
os_chain  # noqa: B018

# %% [markdown]
# ## 4. Coulomb-Branch Hasse Diagrams on $T[\mathrm{SU}(6)]$
#
# Recursive Kraft--Procesi subtraction stratifies $\mathcal{M}_C(Q_0)$ into a
# partially ordered set of symplectic leaves encoded in `HasseDiagram`. Solid
# edges represent affine Dynkin degenerations $\mathfrak{g}^{(1)}$
# ($\Delta\dim_{\mathbb{H}}\mathcal{M}_C = h^\vee - 1$) and two-node multi-edge
# Kleinian slices $A_{k-1} = \mathbb{C}^2 / \mathbb{Z}_k$
# ($\Delta\dim_{\mathbb{H}}\mathcal{M}_C = 1$, auto-enabled when
# `include_kleinian=None` detects framing or multi-edges). For
# $T[\mathrm{SU}(6)]$, the Coulomb branch is the regular nilpotent cone of
# $\mathfrak{sl}_6$,
# $$
# \mathcal{M}_C\bigl(T[\mathrm{SU}(6)]\bigr)
# = \overline{\mathcal{O}}_{[6]} \subset \mathfrak{sl}_6 \, , \qquad
# \dim_{\mathbb{H}}\overline{\mathcal{O}}_{[6]} = 15 \, , \qquad
# \bigl|\mathcal{P}(6)\bigr| = 11 \, , \tag{2}
# $$
# with incomparable diamond bifurcations at $\dim_{\mathbb{H}} = 12$
# ($[4, 1^2]$ versus $[3, 3]$) and $\dim_{\mathbb{H}} = 9$ ($[3, 1^3]$ versus
# $[2^3]$).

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
print("Main KP spine      :", " -> ".join(spines_su6["Main KP Branch"]))
print("Strata by dim_CB   :", cb_strata)
print("Identified orbit   :", [(o.label, o.dim) for o in orbits_a5])
orbits_a5  # noqa: B018

# %% [markdown]
# ## 5. Poset-Aware Disambiguation of Equidimensional Nilpotent Orbits
#
# Beginning at $\mathfrak{sl}_8$ and $\mathfrak{sl}_{11}$, distinct nilpotent
# orbits can share identical complex dimensions, such as
# $$
# \dim_{\mathbb{C}}\mathcal{O}_{[4,2,1,1]}^{\mathfrak{sl}_8}
# = \dim_{\mathbb{C}}\mathcal{O}_{[3,3,2]}^{\mathfrak{sl}_8} = 42 \, ,
# \qquad
# \dim_{\mathbb{C}}\mathcal{O}_{[5,2,2,1,1]}^{\mathfrak{sl}_{11}}
# = \dim_{\mathbb{C}}\mathcal{O}_{[4,3,3,1]}^{\mathfrak{sl}_{11}} = 94 \, .
# \tag{3}
# $$
# Whereas dimension-only lookup returns both candidates,
# `hd.identify_nilpotent_orbit(algebra, check_poset=True)` compares the
# computed Kraft--Procesi closure poset and elementary $A_r$ slice labels
# against `NilpotentOrbitCatalog` to isolate the exact partition.

# %%
raw_su8_42 = mq.identify_nilpotent_orbit("SU(8)", 42)
q_4211 = mq.t_su([1] * 8, mq.dual_partition([4, 2, 1, 1]))
orbits_4211 = mq.hasse_diagram(q_4211).identify_nilpotent_orbit("SU(8)")

raw_su11_94 = mq.identify_nilpotent_orbit("SU(11)", 94)
q_52211 = mq.t_su([1] * 11, mq.dual_partition([5, 2, 2, 1, 1]))
orbits_52211 = mq.hasse_diagram(q_52211).identify_nilpotent_orbit("SU(11)")

print(
    f"SU(8) dim_C=42  : raw={raw_su8_42.labels} -> poset={orbits_4211.labels}"
)
print(
    f"SU(11) dim_C=94 : raw={raw_su11_94.labels} -> poset={orbits_52211.labels}"
)
orbits_4211  # noqa: B018

# %% [markdown]
# ## 6. Reconverging Sicilian $T_4$ Star Hasse Diagrams
#
# Gauging the diagonal $\mathrm{SU}(4)$ of three $T[\mathrm{SU}(4)]$ legs forms
# the $3\text{d}$ mirror of the $A_3$ class-$\mathcal{S}$ trinion $T_4$
# ($\dim_{\mathbb{H}}\mathcal{M}_C = 21$). Its UV root $Q_0$ admits two distinct
# maximal Kraft--Procesi subtractions, $E_6^{(1)}$ ($\Delta\dim_{\mathbb{H}} =
# 11$) and $E_7^{(1)}$ ($\Delta\dim_{\mathbb{H}} = 17$), which reconverge onto
# the same $\dim_{\mathbb{H}} = 3$ $A_3^{(1)}$ leaf via
# $$
# 21 \xrightarrow{\;E_6^{(1)}\;} 10 \xrightarrow{\;A_7^{(1)}\;} 3
# \xrightarrow{\;A_3^{(1)}\;} 0 \, ,
# \qquad
# 21 \xrightarrow{\;E_7^{(1)}\;} 4 \xrightarrow{\;A_1^{(1)}\;} 3
# \xrightarrow{\;A_3^{(1)}\;} 0 \, . \tag{4}
# $$

# %%
t4_star = mq.star_quiver([[1, 1, 1, 1]] * 3)
hd_t4 = t4_star.hasse_diagram(algebra=["A", "D", "E"])

print(hd_t4.summary())
print("Reconverging T_4 spines:", hd_t4.get_spines())
hd_t4  # noqa: B018

# %% [markdown]
# ## 7. Quotient-Enriched Unitary and Orthosymplectic Hasse Diagrams
#
# Passing `quotients=...` supplements solid Kraft--Procesi degenerations with
# dashed hyperkähler quotient jumps $Q_u \mathbin{///} H$
# ($\Delta\dim_{\mathbb{H}}\mathcal{M}_C = \dim H$). On $E_6^{(1)}$,
# `quotients="SU(2)"` jumps from $\dim_{\mathbb{H}} = 11$ to $8$ and decays via
# $A_3^{(1)} \to A_5^{(1)}$; on $E_8^{(1)}$, `quotients="USp(4)"` jumps from
# $29$ to $19$ and decays via $D_4^{(1)} \to D_4^{(1)} \to D_6^{(1)}$; and on
# orthosymplectic quivers, `[SO(2N)]` framing and $\mathrm{SU}(2)$ or $G_2$
# quotient branches are preserved.

# %%
hd_e6_q = mq.affine_dynkin_quiver("E6").hasse_diagram(quotients="SU(2)")
hd_e8_usp = e8_aff.hasse_diagram(quotients="USp(4)")
e6_min_orb = hd_e6_q.identify_nilpotent_orbit("E6")

t_so6 = mq.t_so_even(6)
hd_tso6 = t_so6.hasse_diagram()
so6_orb = hd_tso6.identify_nilpotent_orbit("SO(6)")

hd_e8_os = e8_os_dense.hasse_diagram(quotients=["SU(2)", "G2"], max_depth=1)

os_edges = [(u, v, d["types"], d["style"]) for u, v, d in hd_e8_os.edges]
print("E6^(1) + SU(2) spines  :", hd_e6_q.get_spines())
print("E8^(1) + USp(4) spines :", hd_e8_usp.get_spines())
print(f"T[SO(6)] orbit={so6_orb.labels} | E8_OS depth-1 edges={os_edges}")
e6_min_orb  # noqa: B018

# %% [markdown]
# ## 8. Higgs-Branch-Preserving Deformation Posets (`DeformerDiagram`)
#
# Unlike `HasseDiagram`, `q.deformation_diagram(...)` (`DeformerDiagram`) maps
# single-step scaled Dynkin deformations $Q \to Q'$ governed by `QuiverDeformer`
# over connected `"Good"` non-scaled-affine daughters satisfying
# $$
# \dim_{\mathbb{H}}\mathcal{M}_H(Q') = \dim_{\mathbb{H}}\mathcal{M}_H(Q_0) \, ,
# \qquad
# \dim_{\mathbb{H}}\mathcal{M}_C(Q') < \dim_{\mathbb{H}}\mathcal{M}_C(Q_0) \, .
# \tag{5}
# $$
# On $2 \cdot E_6^{(1)}$ ($\dim_{\mathbb{H}}\mathcal{M}_C = 23$,
# $\dim_{\mathbb{H}}\mathcal{M}_H = 1$), `deformation_diagram` discovers $9$
# theories and $20$ transitions converging onto the unique infrared leaf
# $\mathfrak{u}(1) = \mathfrak{u}(1)$, while `fi_only=True` restricts
# unconstrained (`check_hb=False`) searches to finite-Dynkin FI moves.

# %%
e6_k2 = mq.affine_dynkin_quiver("E6", k=2)
dd_e6 = mq.deformation_diagram(e6_k2)

min_def = dd_e6.get_minimal_theories()
cb_values = sorted(
    {int(q.dim_cb) for q in dd_e6.theories.values()}, reverse=True
)
hb_values = {int(q.dim_hb) for q in dd_e6.theories.values()}

dd_t4_all = t4_star.deformation_diagram(check_hb=False, max_depth=1)
dd_t4_fi = t4_star.deformation_diagram(
    check_hb=False, fi_only=True, max_depth=1
)

print(
    f"2*E6^(1) DeformerDiagram: {len(dd_e6)} theories, "
    f"{len(dd_e6.edges)} edges, conserved HB={hb_values}, minimal={min_def}"
)
print(
    f"dim_CB strata: {cb_values} | T_4 depth-1 (check_hb=False): "
    f"all={len(dd_t4_all)} vs finite-FI={len(dd_t4_fi)}"
)
dd_e6  # noqa: B018

# %% [markdown]
# ## 9. Hierarchical Versus Dimension-Stratified Diagram Rendering
#
# Both `HasseDiagram.plot(...)` and `DeformerDiagram.plot(...)` offer
# `layout="hierarchical"` (uniform vertical spacing by DAG depth),
# `layout="dimension"` / `"dim_cb"` (vertical height proportional to
# $\dim_{\mathbb{H}}\mathcal{M}_C(Q_k)$, so every arrow drop reflects
# $\Delta\dim_{\mathbb{H}}\mathcal{M}_C$), and `layout="dim_hb"` (stratifying
# vertically by $\dim_{\mathbb{H}}\mathcal{M}_H(Q_k)$ when `check_hb=False` or
# across Kraft--Procesi leaves). Setting `draw_quivers=True` with compact
# `quiver_node_size` and `quiver_font_size` embeds quiver callout cards at each
# poset vertex.

# %%
hd_su6.plot(
    layout="dimension",
    draw_quivers=False,
    node_size=540,
    title="sl(6) Nilpotent Orbit Hasse Diagram (layout='dimension')",
    figsize=(8.6, 7.2),
)
hd_t4.plot(
    layout="dimension",
    draw_quivers=True,
    quiver_size=0.19,
    quiver_node_size=24,
    quiver_font_size=5,
    title="Sicilian T_4 Star Hasse Diagram with Inset Quivers",
    figsize=(9.5, 7.0),
)
dd_e6.plot(
    layout="dimension",
    draw_quivers=False,
    node_size=500,
    title="2*E6^(1) Deformation Diagram Stratified by dim_CB",
    figsize=(10.5, 7.0),
)
dd_t4_all.plot(
    layout="dim_hb",
    draw_quivers=False,
    node_size=500,
    title="Sicilian T_4 Depth-1 Transitions Stratified by dim_HB",
    figsize=(8.6, 6.2),
)
print(
    f"Rendered stratified diagrams: sl(6) ({len(cb_strata)} levels), "
    f"T_4 ({len(hd_t4)} leaves), 2*E6^(1) ({len(cb_values)} levels)"
)

# %% [markdown]
# ## 10. Grid Theory Galleries, Spine Plots, Persistence, and TikZ Export
#
# For multi-legged diagrams, `plot_theory_gallery(cols=..., node_size=...)`
# displays every deduplicated quiver $Q_0, Q_1, \dots$ in a subplot grid, while
# `plot_spines(..., side_by_side=True)` and `mq.interactive_spine_plot(...)`
# isolate maximal root-to-leaf decay chains. Both `HasseDiagram` and
# `DeformerDiagram` persist to `.mqdb` / `.json` archives via `.save(...)` and
# reload via `mq.load(...)`, and `.to_tikz(layout=...)` exports the poset as
# standalone LaTeX `tikzpicture` code.

# %%
hd_t4.plot_theory_gallery(
    cols=3,
    label="N",
    node_size=260,
    font_size=8,
    figsize=(11.0, 6.4),
)
hd_e6_q.plot_spines(
    spine_choice="all",
    side_by_side=True,
    layout="dimension",
    draw_quivers=True,
    quiver_size=0.2,
    title="E6^(1) Spines: Kraft--Procesi Trunk Versus SU(2) Quotient Cascade",
    figsize=(10.8, 6.2),
)
mq.interactive_spine_plot(
    hd_e8_usp,
    spine_choice="longest",
    layout="hierarchical",
    draw_quivers=True,
    quiver_size=0.18,
    title="Longest E8^(1) + USp(4) Spine: USp(4) -> D4^(1) -> D4^(1) -> D6^(1)",
    figsize=(6.8, 7.4),
)

tikz_hd_t4 = hd_t4.to_tikz(layout="dimension")
tikz_dd_e6 = dd_e6.to_tikz(layout="dim_hb")
with tempfile.TemporaryDirectory() as tmpdir:
    hd_path = Path(tmpdir) / "hd_t4.mqdb"
    hd_t4.save(hd_path)
    hd_t4_reloaded = mq.load(hd_path)

print(
    f"Diagram TikZ exports: T_4 ({len(tikz_hd_t4.splitlines())} lines), "
    f"2*E6^(1) ({len(tikz_dd_e6.splitlines())} lines) | "
    f"reloaded theories={len(hd_t4_reloaded)}"
)
hd_e8_usp  # noqa: B018
