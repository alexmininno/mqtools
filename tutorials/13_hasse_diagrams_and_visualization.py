"""Tutorial 13: Hasse diagrams, deformation diagrams, and visualization."""

# %% [markdown]
# # Tutorial 13: Hasse Diagrams, Deformation Diagrams, and Visualization
#
# > **Execution Setup (`uv` Virtual Environment)**: To run this notebook in
# > JupyterLab, classic Jupyter Notebook, or an IDE (VS Code, Cursor,
# > Antigravity, PyCharm), select the **"Python 3 (mqtools)"** kernel or point
# > the notebook interpreter to `./.venv/bin/python` (register the kernel once
# > via `uv run python -m ipykernel install --user --name mqtools`, or launch
# > `uv run --with jupyterlab jupyter lab`; see `00_configure_mqtools.ipynb`).
# > To execute the companion script from the terminal, run:
# > ```bash
# > uv run python tutorials/13_hasse_diagrams_and_visualization.py
# > ```
#
# ## 1. Static Quiver Visualization: Layouts, Node Labels & TikZ Export
#
# A $3\text{d}\ \mathcal{N}=4$ magnetic quiver $Q = (V_{\text{gauge}} \sqcup
# V_{\text{flavor}}, E)$ encodes gauge groups as circular vertices, flavor
# symmetries as square framing boxes, bifundamental hypermultiplets as weighted
# edges, and higher-representation or adjoint matter via charge tuples
# $(q_u, q_v)$ and self-loops. Both `q.plot(...)` and `mqtools.plot_quiver(...)`
# render these structures from a `Quiver` object or linear quiver
# string, coloring unitary/special-unitary nodes in cyan (`U`, `SU`), orthogonal
# nodes in red (`SO`), and symplectic nodes in blue (`USp`).
#
# Six built-in layout engines plus explicit coordinate dictionaries control
# vertex placement:
#
# - `"auto"`: detects star-shaped quivers (placing the central hub at the origin
#   and radiating legs around it), linear chains, and general topologies;
# - `"linear"`, `"circular"`, `"kamada_kawai"`, `"spring"`, and `"spectral"`:
#   standard geometric and force/Laplacian embeddings;
# - `{node_idx: (x, y)}`: exact user-specified planar coordinates.
#
# **Controlling Node Dimensions & Marker Shapes** (`node_size`,
# `flavor_node_size`, `gauge_shape`, `flavor_shape`, `font_size`, `edge_width`):
# On dense or multi-legged quivers, the default marker area (`node_size=900`
# $\text{pt}^2$) can make adjacent vertices overlap and obscure short connecting
# edges. Both `q.plot(...)` and `mqtools.plot_quiver(...)` expose full
# marker-dimension and shape controls:
#
# - `node_size`: uniform marker area in $\text{pt}^2$ (e.g., `200..450` for
#   dense quivers), or a per-node sequence / `{node_idx: area}` dictionary to
#   size individual vertices (for example scaling with rank);
# - `flavor_node_size`: optional independent marker area for framing boxes;
# - `gauge_shape` (default `"o"`) and `flavor_shape` (default `"s"`, e.g., `"D"`
#   diamond or `"h"` hexagon): Matplotlib marker styles for gauge and flavor
#   vertices, alongside `font_size` and `edge_width`.

# %%
import mqtools


# 1. Auto star-aware layout on affine E8^(1) (shrinking node_size so all 8 edges
#    remain unobstructed) vs circular layout on A5^(1)
e8_aff = mqtools.affine_dynkin_quiver("E8")
a5_aff = mqtools.affine_dynkin_quiver("A5")

e8_aff.plot(
    layout="auto",
    label="N",
    node_size=420,
    font_size=9,
    title="Affine E8^(1): Star-Aware Auto Layout (node_size=420)",
    figsize=(8, 4.8),
)

a5_aff.plot(
    layout="circular",
    label="index",
    node_size=650,
    title="Affine A5^(1) Necklace Quiver: Circular Layout",
    figsize=(5.5, 5.5),
)

# 2. Dense 20-node orthosymplectic E8 star & per-node/custom marker geometry
e8_os_dense = mqtools.star_quiver([[1] * 8, [1] * 8, [5, 3]], "SO_even")
e8_os_dense.plot(
    layout="auto",
    label="N",
    node_size=210,
    font_size=7,
    edge_width=1.3,
    title="20-Node E8_OS Star Quiver (node_size=210 Keeps All Edges Visible)",
    figsize=(9, 5),
)

# Per-node dictionary sizing + custom gauge/flavor marker shapes on T[SU(4)]
t_su4 = mqtools.t_su(4)
per_node_areas = {i: 240 + 110 * nd.N for i, nd in enumerate(t_su4.nodes)}
mqtools.plot_quiver(
    t_su4,
    layout="linear",
    label="algebra",
    node_size=per_node_areas,
    flavor_node_size=520,
    gauge_shape="h",
    flavor_shape="D",
    font_size=8,
    show_legend=True,
    title="T[SU(4)] with Rank-Scaled Hexagonal Gauge & Diamond Flavor Nodes",
    figsize=(7.2, 3.4),
)

# 3. Survey the remaining layout modes and custom planar coordinates
for mode in ("linear", "kamada_kawai", "spring", "spectral"):
    fig_check = mqtools.plot_quiver(
        t_su4,
        layout=mode,
        label="algebra",
        show=False,
        return_fig=True,
    )
    assert fig_check is not None

# Custom planar coordinates on a quiver with self-loops, multi-edges & charges
q_charged = mqtools.Quiver("(2)@1 - (3) == [2]")
custom_coords = {0: (0.0, 0.0), 1: (1.6, 0.0), 2: (3.2, 0.5)}
mqtools.plot_quiver(
    q_charged,
    layout=custom_coords,
    label="excess",
    show_legend=True,
    title="Adjoint Self-Loop & Double Framing Edge (Custom Coordinates)",
    figsize=(7, 3.8),
)

# %% [markdown]
# ### Node Label Modes: Vector Dimension $N$ vs. Cartan Rank $r$ & Balance $e_i$
#
# On unitary nodes $\mathfrak{u}(N)$, the defining representation dimension $N$
# coincides with the Lie algebra rank $r = N$. For special-unitary and
# orthosymplectic nodes, the two integers differ according to
#
# $$\begin{equation}
# r(\mathfrak{su}(N)) = N - 1\,, \qquad
# r(\mathfrak{so}(2r)) = r\,, \qquad
# r(\mathfrak{so}(2r+1)) = r\,, \qquad
# r(\mathfrak{usp}(2r)) = r\,.
# \tag{1}
# \end{equation}$$
#
# Selecting `label="N"` prints the defining dimension $N$, whereas
# `label="rank"` prints the Cartan rank $r$ contributing to
# $\dim_{\mathbb{H}}\mathcal{M}_C = \sum_{i \in V_{\text{gauge}}} r_i$. The
# remaining label modes inspect full algebra tags (`"algebra"`), graph indices
# (`"index"`, `"count"`), node balance (`"excess"`, `"excess_number"`), and
# connected-component cluster tags (`"cluster"`, e.g., after a
# junction-splitting quotient). For manuscripts, `mqtools.to_tikz(q, ...)` and
# `mqtools.tikz_preamble()` emit standalone LaTeX `tikzpicture` source.

# %%
os_chain = mqtools.Quiver("SO(8) - USp(6) - [SO(6)]")

print(
    f"Orthosymplectic chain: dim_CB = {int(os_chain.dim_cb)} "
    f"(= r_SO(8) + r_USp(6) = {os_chain.nodes[0].rank} + "
    f"{os_chain.nodes[1].rank}), status = {os_chain.status}"
)
assert [nd.N for nd in os_chain.nodes] == [8, 6, 6]
assert [nd.rank for nd in os_chain.nodes] == [4, 3, 3]

# Contrast defining vector dimension (label="N") against Cartan rank ("rank")
os_chain.plot(
    layout="linear",
    label="N",
    title="Orthosymplectic Quiver with label='N' (Defining Dimensions 8, 6, 6)",
    figsize=(7, 3.2),
)
os_chain.plot(
    layout="linear",
    label="rank",
    title="Orthosymplectic Quiver with label='rank' (Cartan Ranks 4, 3, 3)",
    figsize=(7, 3.2),
)

# Verify all 8 node label modes + connected-component clusters on D4^(1)///SU(2)
d4_aff = mqtools.affine_dynkin_quiver("D4")
d4_split = mqtools.quotient_subtract(d4_aff, "SU(2)")
assert d4_split.ncc == 3 and {nd.cluster for nd in d4_split.nodes} == {
    "0",
    "1",
    "2",
}

for lbl_mode in (
    "N",
    "rank",
    "algebra",
    "index",
    "excess",
    "excess_number",
    "cluster",
    "count",
):
    fig_m = d4_split.plot(label=lbl_mode, show=False, return_fig=True)
    assert fig_m is not None

d4_split.plot(
    layout="spring",
    label="cluster",
    title="D4^(1) /// SU(2): Three Disconnected Components (label='cluster')",
    figsize=(6, 4.5),
)

# Export publication-ready LaTeX TikZ code
tikz_src = mqtools.to_tikz(os_chain, show_excess=True)
preamble_src = mqtools.tikz_preamble()
print("TikZ preamble header:", preamble_src.splitlines()[0])
print("TikZ export for SO(8) - USp(6) - [SO(6)]:\n" + tikz_src)
assert r"\begin{tikzpicture}" in tikz_src and r"\tikzset" in preamble_src

# %% [markdown]
# ## 2. Building & Querying `HasseDiagram` and `DeformerDiagram`
#
# `mqtools` builds two distinct directed acyclic graphs (DAGs) from
# a root magnetic quiver $Q_0$:
#
# - **`HasseDiagram` (Moduli-Space Stratification of a Fixed Theory, Sections
#   2.1--2.2)**: Stratifies the symplectic leaves $\mathcal{L} \subset
#   \mathcal{M}_C(Q_0)$ of a *single* Coulomb branch at fixed Lagrangian
#   couplings via Kraft--Procesi affine quiver subtraction (`QuiverSubtraction`,
#   solid edges) and optional hyperkähler quotient leg subtractions
#   (`quotients=...`, dashed edges), reducing $\dim_{\mathbb{H}}\mathcal{M}_C$
#   without conserving $\dim_{\mathbb{H}}\mathcal{M}_H$.
# - **`DeformerDiagram` (Relevant Mass / FI RG Flow DAG Between Distinct
#   Theories, Section 2.3)**: Maps out renormalization-group flows $Q \to
#   Q_{\text{IR}}$ between *distinct* `"Good"` SCFTs triggered by relevant
#   magnetic FI or electric mass deformations (`QuiverDeformer`), conserving
#   $\Delta\dim_{\mathbb{H}}\mathcal{M}_H(Q) = 0$.
#
# ### 2.1 Coulomb-Branch Hasse Diagrams & Nilpotent Orbit Identification
#
# Recursive Kraft--Procesi quiver subtraction stratifies the Coulomb branch
# $\mathcal{M}_C(Q)$ into a partially ordered set (poset) of symplectic leaves
# represented by a directed acyclic `HasseDiagram`, constructed via
# `q.hasse_diagram(...)` or `mqtools.hasse_diagram(q, ...)`:
#
# - **Solid directed edges** ($Q_u \to Q_v$) represent elementary Kraft--Procesi
#   degenerations: affine Dynkin minimal nilpotent orbit closures
#   $\mathfrak{g}^{(1)}$ ($\Delta\dim_{\mathbb{H}}\mathcal{M}_C = h^\vee - 1$)
#   and, on unframed unitary $T_\rho^\sigma[\mathrm{SU}(N)]$ theories, two-node
#   multi-edge Kleinian surface slices $A_{k-1} = \mathbb{C}^2/\mathbb{Z}_k$
#   (`U(1) =k= U(1)`, $\Delta\dim_{\mathbb{H}}\mathcal{M}_C = 1$).
# - **Dashed directed edges** ($Q_u \dashrightarrow Q_v$) represent hyperkähler
#   quotient jumps $Q_u /// H$ ($\Delta\dim_{\mathbb{H}}\mathcal{M}_C = \dim H$)
#   activated via `quotients=...` (or `style="both"` with parallel curved
#   solid + dashed arrows when both KP and quotient transitions connect the
#   same `(u, v)` pair).
#
# For $T[\mathrm{SU}(6)]$, $\mathcal{M}_C$ is the regular nilpotent orbit
# closure $\overline{\mathcal{O}}_{[6]} \subset \mathfrak{sl}_6$ of quaternionic
# dimension $\dim_{\mathbb{H}} = 15$ ($\dim_{\mathbb{C}} = 30$). Its Hasse
# diagram contains all $p(6) = 11$ partitions of $6$ and both incomparable
# diamond bifurcations ($[4, 1^2]$ vs. $[3, 3]$ at $\dim_{\mathbb{H}} = 12$, and
# $[3, 1^3]$ vs. $[2^3]$ at $\dim_{\mathbb{H}} = 9$).
#
# > **Scope, Heuristics & Warnings (`HasseDiagram`)**:
# >
# > - **Undecorated rebalancing**: `HasseDiagram` uses `QuiverSubtraction`
# >   (`arXiv:1803.11205`, `arXiv:1908.04245`); it does not yet include
# >   decorated quiver subtraction (`arXiv:2202.01218`, `arXiv:2209.15016`) or
# >   the convex-polytope decay and fission algorithm (`arXiv:2312.05304`,
# >   `arXiv:2401.08757`).
# > - **Auto-detection of two-node Kleinian slices (`include_kleinian`)**:
# >   Leaving `include_kleinian=None` in `HasseDiagram.build` auto-enables
# >   two-node multi-edge $A_{k-1}$ slices whenever the input unitary quiver is
# >   framed or already contains integer multi-edges ($w \ge 2$), while
# >   retaining non-simply-laced slices ($B_n^{(1)}, C_n^{(1)}, F_4^{(1)},
# >   G_2^{(1)}$) whenever non-simply-laced bonds are present.
# > - **Poset-aware nilpotent orbit matching (`check_poset=True`)**:
# >   `hd.identify_nilpotent_orbit(algebra, check_poset=True)` matches the
# >   top-leaf complex dimension $2\dim_{\mathbb{H}}\mathcal{M}_C(Q_0)$ against
# >   `NilpotentOrbitCatalog` and disambiguates equidimensional orbits via
# >   dimension-graded KP closure poset (and $A_r$ slice-label) isomorphism,
# >   emitting an `MqtoolsWarning` only when `check_poset=False` or when
# >   multiple equidimensional orbits share isomorphic closure posets.

# %%
t_su6 = mqtools.t_su(6)
hd_su6 = mqtools.hasse_diagram(t_su6)

# Indexing & container queries: len(hd), hd[0], hd["Q0"], hd.theories, minimal
root_q0 = hd_su6["Q0"]
minimal_ids = hd_su6.get_minimal_theories()
spines_su6 = hd_su6.get_spines()
orbits_a5 = hd_su6.identify_nilpotent_orbit("A5")

print(
    f"T[SU(6)] Hasse diagram: {len(hd_su6)} theories, "
    f"{len(hd_su6.edges)} transitions, minimal leaves = {minimal_ids}"
)
print("Main KP spine of sl(6):", " -> ".join(spines_su6["Main KP Branch"]))
print(
    "Identified A5 nilpotent orbit:",
    [
        (o.label, f"dim_C={o.dim}", f"dim_H={o.quaternionic_dim}")
        for o in orbits_a5
    ],
)

assert len(hd_su6) == 11 and len(hd_su6.edges) == 12
assert hd_su6[0] is root_q0 and "Q10" in hd_su6
assert minimal_ids == [10] and int(hd_su6[10].dim_cb) == 0
assert [o.partition for o in orbits_a5] == [[6]]

# Verify the two diamond bifurcations at dim_CB = 12 and dim_CB = 9
cb_strata: dict[int, list[str]] = {}
for nid, q_leaf in hd_su6.theories.items():
    cb_strata.setdefault(int(q_leaf.dim_cb), []).append(f"Q{nid}")
print("sl(6) theories grouped by dim_CB:", cb_strata)
assert len(cb_strata[12]) == 2 and len(cb_strata[9]) == 2

# Disambiguate equidimensional sl(8) orbits [4,2,1,1] vs [3,3,2] (dim_C = 42)
q_4211 = mqtools.t_su([1] * 8, mqtools.dual_partition([4, 2, 1, 1]))
orbits_4211 = mqtools.hasse_diagram(q_4211).identify_nilpotent_orbit("SU(8)")
print("Disambiguated SU(8) dim_C=42 orbit:", [o.label for o in orbits_4211])
assert [o.label for o in orbits_4211] == ["[4, 2, 1, 1]"]

# High-rank analytic sl(11) slice matching: [5,2,2,1,1] vs [4,3,3,1] (dim_C=94)
q_52211 = mqtools.t_su([1] * 11, mqtools.dual_partition([5, 2, 2, 1, 1]))
orbits_52211 = mqtools.hasse_diagram(q_52211).identify_nilpotent_orbit("SU(11)")
print("Disambiguated SU(11) dim_C=94 orbit:", [o.label for o in orbits_52211])
assert [o.label for o in orbits_52211] == ["[5, 2, 2, 1, 1]"]

# %% [markdown]
# ### 2.2 Reconverging Sicilian Star Hasse Diagrams & Quotient Jumps
#
# Gluing three copies of $T[\mathrm{SU}(4)]$ along their $\mathfrak{su}(4)$
# flavor nodes yields the $3\text{d}$ mirror of the $A_3$ class-$\mathcal{S}$
# fixture on a thrice-punctured sphere ($T_4$ theory,
# $\dim_{\mathbb{H}}\mathcal{M}_C = 21$). Its Coulomb branch admits **two
# distinct maximal Kraft--Procesi subtractions** from the UV root $Q_0$---an
# $E_6^{(1)}$ slice ($\Delta\dim_{\mathbb{H}} = 11$) and an $E_7^{(1)}$ slice
# ($\Delta\dim_{\mathbb{H}} = 17$)---which reconverge at $\dim_{\mathbb{H}} = 3$
# via $A_7^{(1)}$ ($\Delta\dim_{\mathbb{H}} = 7$) and $A_1^{(1)}$
# ($\Delta\dim_{\mathbb{H}} = 1$), namely
#
# $$\begin{equation}
# 21 \xrightarrow{\;E_6^{(1)}\;} 10 \xrightarrow{\;A_7^{(1)}\;} 3
# \xrightarrow{\;A_3^{(1)}\;} 0\,,
# \qquad
# 21 \xrightarrow{\;E_7^{(1)}\;} 4 \xrightarrow{\;A_1^{(1)}\;} 3
# \xrightarrow{\;A_3^{(1)}\;} 0\,.
# \tag{2}
# \end{equation}$$
#
# Passing `quotients=...` enriches any unitary or orthosymplectic Hasse diagram
# with dashed hyperkähler quotient branches:
#
# - $E_6^{(1)}$ ($\overline{\mathcal{O}}_{\min}(E_6)$, $\dim_{\mathbb{H}} = 11$)
#   with `quotients="SU(2)"` jumps by $\Delta\dim_{\mathbb{H}} = 3$ to
#   $\dim_{\mathbb{H}} = 8$ and cascades down via $A_3^{(1)} \to A_5^{(1)}$;
# - $E_8^{(1)}$ ($\overline{\mathcal{O}}_{\min}(E_8)$, $\dim_{\mathbb{H}} = 29$)
#   with `quotients="USp(4)"` jumps by $\Delta\dim_{\mathbb{H}} = 10$ to
#   $\dim_{\mathbb{H}} = 19$ and cascades via
#   $D_4^{(1)} \to D_4^{(1)} \to D_6^{(1)}$ ($5 + 5 + 9 = 19$);
# - Orthosymplectic quivers preserve `[SO(2N)]`/`[USp(2N)]` framing and support
#   orthosymplectic quotient jumps such as `quotients=["SU(2)", "G2"]`.

# %%
# 1. Reconverging Sicilian T_4 star quiver (dim_CB = 21)
t4_star = mqtools.star_quiver([[1, 1, 1, 1]] * 3)
hd_t4 = t4_star.hasse_diagram(algebra=["A", "D", "E"])
print(hd_t4.summary())
assert len(hd_t4) == 5 and len(hd_t4.edges) == 5

# 2. Unitary & classical quotient-enriched Hasse diagrams on E6^(1) and E8^(1)
hd_e6_q = mqtools.affine_dynkin_quiver("E6").hasse_diagram(quotients="SU(2)")
hd_e8_usp = e8_aff.hasse_diagram(quotients="USp(4)")

print("E6^(1) + SU(2) spines:", hd_e6_q.get_spines())
print("E8^(1) + USp(4) spines:", hd_e8_usp.get_spines())
print(
    "E6^(1) nilpotent orbit:",
    [(o.label, o.dim) for o in hd_e6_q.identify_nilpotent_orbit("E6")],
)
assert len(hd_e6_q) == 4 and len(hd_e8_usp) == 5
assert [o.label for o in hd_e6_q.identify_nilpotent_orbit("E6")] == ["A1"]

# 3. Orthosymplectic framing preservation & OS quotient jumps on E8_OS star
t_so6 = mqtools.t_so_even(6)
hd_tso6 = t_so6.hasse_diagram()
assert any(nd.is_flavor and nd.algebra == "SO" for nd in hd_tso6[0].nodes)
assert [o.partition for o in hd_tso6.identify_nilpotent_orbit("SO(6)")] == [
    [5, 1]
]

e8_os = mqtools.star_quiver([[1] * 8, [1] * 8, [5, 3]], "SO_even")
hd_e8_os = e8_os.hasse_diagram(quotients=["SU(2)", "G2"], max_depth=1)
print(
    f"20-node E8_OS quotient branches (max_depth=1): {len(hd_e8_os)} theories, "
    f"edges = {[(u, v, d['types'], d['style']) for u, v, d in hd_e8_os.edges]}"
)
assert len(hd_e8_os) == 4

# %% [markdown]
# ### 2.3 Higgs-Branch-Preserving Deformation POSets (`DeformerDiagram`)
#
# Whereas `HasseDiagram` tracks Coulomb-branch symplectic leaves via
# rebalancing quiver subtraction, `q.deformation_diagram(...)` (alias
# `q.deformer_diagram(...)`) and `mqtools.deformation_diagram(q, ...)` build a
# strict DAG (`DeformerDiagram`) of mass/Fayet--Iliopoulos (FI) deformations
# governed by `QuiverDeformer`. Every retained daughter theory $Q'$ is
# connected, `"Good"`, non-scaled-affine, and (by default, `check_hb=True`)
# conserves the Higgs branch dimension while lowering the Coulomb branch
# dimension,
#
# $$\begin{equation}
# \dim_{\mathbb{H}}\mathcal{M}_H(Q') = \dim_{\mathbb{H}}\mathcal{M}_H(Q_0)\,,
# \qquad
# \dim_{\mathbb{H}}\mathcal{M}_C(Q') < \dim_{\mathbb{H}}\mathcal{M}_C(Q_0)\,.
# \tag{3}
# \end{equation}$$
#
# On the rank-$2$ affine $E_6$ quiver $2 \cdot E_6^{(1)}$
# ($\dim_{\mathbb{H}}\mathcal{M}_C = 23$, $\dim_{\mathbb{H}}\mathcal{M}_H = 1$,
# dual to two $\mathbb{C}^2/\widehat{E}_6$ instantons), `deformation_diagram`
# uncovers a $16$-theory DAG with $40$ transitions converging onto the unique
# minimal leaf $\mathfrak{u}(1) = \mathfrak{u}(1)$
# ($\dim_{\mathbb{H}}\mathcal{M}_C = \dim_{\mathbb{H}}\mathcal{M}_H = 1$).
# When `check_hb=False` is passed to inspect all `"Good"` connected
# deformations regardless of $\Delta\dim_{\mathbb{H}}\mathcal{M}_H$,
# `fi_only=True` filters out affine KP transitions and retains only
# finite-Dynkin FI moves.
#
# > **Heuristics & Muting `MqtoolsWarning`s (`DeformerDiagram`)**:
# >
# > - **Single-step template search**: `DeformerDiagram` (and
# >   `mqtools.run_bfs_pipeline`) explores *single-step* scaled finite and
# >   affine Dynkin template subtractions $m \cdot T$ rebalanced with
# >   $\mathfrak{u}(m)$ that conserve the naive Higgs branch dimension `dim_hb`
# >   (`check_hb=True`). It does not execute the 3- and 4-node
# >   multi-step frozen-rebalancing FI cascades of
# >   `deform_fi(..., fi_nodes=[...])`, whose intermediate steps
# >   shift `dim_hb`.
# > - **Diagnostic warnings (`MqtoolsWarning`)**: `HasseDiagram` and
# >   `DeformerDiagram` mute warnings within their search loops
# >   (`with mute_warnings():` / `warn=False`) when probing candidate
# >   subtractions (where non-divisible excesses $\Delta e_i \bmod m \neq 0$
# >   emit `"Rebalancing edge weight discrepancy: ..."` and unframed subquivers
# >   with $n_H - n_V < 0$ emit a `dim_hb` warning). When inspecting `.dim_hb`
# >   / `.higgs_dim` or calling `deform_quiver` / `quotient_subtract` in custom
# >   scripts, pass `mqtools.dim_hb(q, warn=False)` or `warn=False` on
# >   deformation calls, or wrap blocks in `with mqtools.mute_warnings():` to
# >   suppress warnings.

# %%
e6_k2 = mqtools.affine_dynkin_quiver("E6", k=2)
dd_e6 = mqtools.deformation_diagram(e6_k2)

min_def = dd_e6.get_minimal_theories()
cb_values = sorted(
    {int(q.dim_cb) for q in dd_e6.theories.values()}, reverse=True
)
hb_values = {int(q.dim_hb) for q in dd_e6.theories.values()}
with mqtools.mute_warnings():
    assert {q.higgs_dim for q in dd_e6.theories.values()} == {1}

print(
    f"2*E6^(1) DeformerDiagram: {len(dd_e6)} theories, "
    f"{len(dd_e6.edges)} strict DAG transitions"
)
print(f"Conserved dim_HB set: {hb_values} | dim_CB strata: {cb_values}")
print(
    "Unique minimal IR theory:",
    [
        f"Q{i} ({str(dd_e6[i]).splitlines()[0]}, CB={int(dd_e6[i].dim_cb)})"
        for i in min_def
    ],
)

assert len(dd_e6) == 16 and len(dd_e6.edges) == 40
assert hb_values == {1} and len(min_def) == 1
assert int(dd_e6[min_def[0]].dim_cb) == 1

# Contrast check_hb=False with and without fi_only=True on the T_4 star quiver
dd_t4_all = t4_star.deformation_diagram(check_hb=False, max_depth=1)
dd_t4_fi = t4_star.deformation_diagram(
    check_hb=False, fi_only=True, max_depth=1
)
print(
    f"T_4 depth-1 Good deformations (check_hb=False): "
    f"all = {len(dd_t4_all)} theories vs fi_only = {len(dd_t4_fi)} theories"
)
assert len(dd_t4_fi) < len(dd_t4_all)

# %% [markdown]
# ## 3. Diagram Plotting, Theory Galleries & Interactive Spine Inspection
#
# ### 3.1 Hierarchical vs. Dimension-Stratified Diagram Rendering
#
# Both `HasseDiagram.plot(...)` and `DeformerDiagram.plot(...)` support two
# complementary vertical ordering geometries:
#
# 1. `layout="hierarchical"`: spaces layers at equal intervals by topological
#    DAG depth from the UV root $Q_0$;
# 2. `layout="dimension"` (or `"dim_cb"`, plus `"dim_hb"`): places every theory
#    at vertical height $y \propto \dim_{\mathbb{H}}\mathcal{M}_C(Q_k)$, so the
#    vertical drop along each edge is proportional to
#    $\Delta\dim_{\mathbb{H}}\mathcal{M}_C$ (making, e.g., the $\Delta = 17$
#    $E_7^{(1)}$ drop vs. $\Delta = 11$ $E_6^{(1)}$ drop on $T_4$, or the $10$
#    distinct $\dim_{\mathbb{H}}\mathcal{M}_C$ strata of $2\cdot E_6^{(1)}$,
#    clear on inspection).
#
# Passing `draw_quivers=True` embeds miniature quiver thumbnails inside
# each node of the diagram; `node_size` tunes the diagram vertices while
# `quiver_node_size` and `quiver_font_size` (auto-scaled by node count when
# omitted) shrink inset quiver markers so dense star edges stay legible.

# %%
# 1. sl(6) nilpotent orbit Hasse diagram stratified by Coulomb dimension
hd_su6.plot(
    layout="dimension",
    draw_quivers=False,
    node_size=550,
    title="sl(6) Nilpotent Orbit Hasse Diagram (T[SU(6)], layout='dimension')",
    figsize=(9, 8),
)

# 2. Sicilian T_4 star Hasse diagram with compact inset quiver markers
hd_t4.plot(
    layout="dimension",
    draw_quivers=True,
    quiver_size=0.19,
    quiver_node_size=24,
    quiver_font_size=5,
    title="Sicilian T_4 Star Hasse Diagram (layout='dimension', insets)",
    figsize=(10, 7.5),
)

# 3. Quotient-enriched E8^(1) + USp(4) diagram (solid KP vs dashed quotient)
hd_e8_usp.plot(
    layout="hierarchical",
    draw_quivers=True,
    quiver_size=0.17,
    quiver_node_size=26,
    quiver_font_size=5,
    title="E8^(1) Hasse Diagram with Dashed USp(4) Quotient Jump",
    figsize=(10, 7),
)

# 4. DeformerDiagram of 2*E6^(1) stratified vertically by dim_CB
dd_e6.plot(
    layout="dimension",
    draw_quivers=False,
    node_size=520,
    title="2*E6^(1) Deformation Diagram (16 Good Theories at Fixed dim_HB = 1)",
    figsize=(11, 7.5),
)

# %% [markdown]
# ### 3.2 Grid Theory Galleries & Spine-by-Spine Inspection
#
# When a diagram contains high-rank or multi-legged quivers,
# `diagram.plot_theory_gallery(cols=..., label=..., node_size=...)` renders
# every deduplicated theory $Q_0, Q_1, \dots$ side-by-side in a subplot grid
# (defaulting to a compact `node_size=350, font_size=8` and forwarding
# `flavor_node_size`, `gauge_shape`, `flavor_shape`, and `edge_width` to
# `Quiver.plot` so edges remain visible across multi-legged subplots).
#
# Finally, `hd.plot_spines(...)` and `mqtools.interactive_spine_plot(hd, ...)`
# isolate individual maximal root-to-leaf decay chains---either a specific spine
# (`spine_choice="longest"`, `spine_choice=1`, or an exact spine key) or every
# KP and quotient spine side-by-side (`spine_choice="all", side_by_side=True`).

# %%
# Render the 5 distinct magnetic quivers of the Sicilian T_4 Hasse diagram
hd_t4.plot_theory_gallery(
    cols=3,
    label="N",
    node_size=260,
    font_size=8,
    figsize=(11.5, 6.8),
)

# Compare main E6^(1) KP trunk and dashed SU(2) quotient spine side-by-side
hd_e6_q.plot_spines(
    spine_choice="all",
    side_by_side=True,
    layout="dimension",
    draw_quivers=True,
    quiver_size=0.2,
    title="E6^(1) Spines: Main KP Trunk vs. SU(2) Quotient Cascade",
    figsize=(11, 6.5),
)

# Top-level call selecting the longest quotient cascade on E8^(1) + USp(4)
mqtools.interactive_spine_plot(
    hd_e8_usp,
    spine_choice="longest",
    layout="hierarchical",
    draw_quivers=True,
    quiver_size=0.18,
    title="Longest E8^(1) + USp(4) Spine: USp(4) -> D4^(1) -> D4^(1) -> D6^(1)",
    figsize=(7, 8),
)

# Export standalone LaTeX TikZ code for HasseDiagram and DeformerDiagram
tikz_hd_t4 = hd_t4.to_tikz(layout="dimension")
tikz_dd_e6 = dd_e6.to_tikz(layout="dimension")
print("TikZ export for Sicilian T_4 HasseDiagram:\n" + tikz_hd_t4)
assert r"\begin{tikzpicture}" in tikz_hd_t4
assert tikz_dd_e6 == mqtools.to_tikz(dd_e6)
