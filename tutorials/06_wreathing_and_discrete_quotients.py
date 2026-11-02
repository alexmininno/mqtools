"""Tutorial 06: Wreathing and discrete quotients."""

# %% [markdown]
# # Tutorial 06: Wreathing and Discrete Quotients
#
# > **Execution Setup (`uv` Virtual Environment)**: To run this notebook in
# > JupyterLab, classic Jupyter Notebook, or an IDE (VS Code, Cursor,
# > Antigravity, PyCharm), select the **"Python 3 (mqtools)"** kernel or point
# > the notebook interpreter to `./.venv/bin/python` (register the kernel once
# > via `uv run python -m ipykernel install --user --name mqtools`, or launch
# > `uv run --with jupyterlab jupyter lab`; see `00_configure_mqtools.ipynb`).
# > To execute the companion script from the terminal, run:
# > ```bash
# > uv run python tutorials/06_wreathing_and_discrete_quotients.py
# > ```
#
# When a $3\text{d}$ $\mathcal{N}=4$ quiver gauge theory $\mathcal{Q}$ admits a
# non-trivial graph automorphism group $\operatorname{Aut}(\mathcal{Q})$, one
# can gauge a discrete subgroup
# $\Gamma \subseteq \operatorname{Aut}(\mathcal{Q})$
# that permutes identical gauge nodes and hypermultiplet edges. Replacing the
# connected gauge group $G = \prod_{v} G_v$ by the disconnected semidirect
# product
#
# $$G_{\text{wreathed}} = \left(\prod_{v} G_v\right) \rtimes \Gamma$$
#
# defines a **wreathed quiver gauge theory** (Bourget, Grimminger, Hanany,
# Sperling, Zafrir, [arXiv:2006.16994](https://arxiv.org/abs/2006.16994);
# Arias-Tamargo, Bourget, Pini, Rodríguez-Gómez,
# [arXiv:2104.11240](https://arxiv.org/abs/2104.11240)). On both the Coulomb
# branch $\mathcal{C}(\mathcal{Q})$ and the Higgs branch
# $\mathcal{H}(\mathcal{Q})$,
# wreathing by $\Gamma$ projects the chiral ring onto $\Gamma$-invariant
# operators via a discrete Molien average over the elements $\gamma \in \Gamma$:
#
# $$\operatorname{HS}\!\left[\mathcal{M}(\mathcal{Q}) / \Gamma\right](t)
# = \frac{1}{|\Gamma|} \sum_{\gamma \in \Gamma}
# \operatorname{HS}^{(\gamma)}\!\left[\mathcal{M}(\mathcal{Q})\right](t).$$
#
# This tutorial is organized into three blocks:
#
# 1. **Block 1 (Automorphisms, Subgroup Lattices & Entry Points)**: Discovering
#    $\operatorname{Aut}(\mathcal{Q})$ and its closed subgroup lattice on
#    symmetric star and affine Dynkin quivers via `q.symmetries`,
#    `get_symmetries`, `q.get_subgroups()`, `q.subgroups`, `find_all_subgroups`,
#    and `generate_subgroup`, and invoking wreathed Hilbert series through four
#    interchangeable top-level entry points (`q.wreathed_hs`,
#    `q.coulomb_hs` / `q.higgs_hs`, `hilbert_series`, and
#    `hilbert_series_coulomb_branch_wreathed` /
#    `hilbert_series_higgs_branch_wreathed`).
# 2. **Block 2 (Wreathed Coulomb Branch: Monopole Folding vs. Orbifolding)**:
#    Evaluating twisted monopole sector averages on affine $\hat{E}_6$
#    ($\Gamma \subseteq S_3$) and affine $\hat{D}_4$ ($\Gamma \subseteq S_4$),
#    contrasting non-conjugate subgroups of identical order (`"S2"` vs.
#    `"double_transposition"`, `"Z4"` vs. `"normal_klein"` vs.
#    `"non_normal_klein"`), tracking orbit-folded topological fugacities
#    (`refined=True`) with automatic Lie algebra recognition
#    (`D_4 \to B_3 \to G_2`), and wreathing framed unitary and pure
#    orthosymplectic star quivers.
# 3. **Block 3 (Wreathed Higgs Branch: Twisted Molien--Weyl Integration)**:
#    Computing $\Gamma$-orbifolded Higgs branch Hilbert series via
#    cycle-holonomy Molien--Weyl integrals on affine $\hat{E}_6$
#    ($\mathbb{C}^2 / \text{BT} \to \mathbb{C}^2 / \text{BO}$) and affine
#    $\hat{D}_4$ ($\mathbb{C}^2 / \text{BD}_2$ under $\Gamma \subseteq S_4$),
#    and tracking flavor fugacity orbit identification (`refined=True`) on
#    symmetric framed quivers.

# %%
# Copy-paste friendly top-level mqtools preamble (no submodule imports needed)
from mqtools import (
    Quiver,
    affine_dynkin_quiver,
    find_all_subgroups,
    generate_subgroup,
    get_symmetries,
    hilbert_series,
    hilbert_series_coulomb_branch,
    hilbert_series_coulomb_branch_wreathed,
    hilbert_series_higgs_branch,
    hilbert_series_higgs_branch_wreathed,
    mute_warnings,
    plot_quivers,
)


# %% [markdown]
# ## Block 1: Automorphisms, Subgroup Lattices & Entry Points
#
# ### 1.1 Discovering $\operatorname{Aut}(\mathcal{Q})$ and Its Subgroup Lattice
#
# Consider the unframed affine $\hat{E}_6$ quiver:
#
# $$\mathcal{Q}_{\hat{E}_6}: \qquad
# \begin{array}{ccccccccc}
# & & & & 1_5 & & & & \\
# & & & & \vert & & & & \\
# & & & & 2_3 & & & & \\
# & & & & \vert & & & & \\
# 1_0 & - & 2_1 & - & 3_2 & - & 2_4 & - & 1_6
# \end{array}$$
#
# The central $\text{U}(3)$ node (index `2`) is fixed by every graph
# automorphism, while the three identical legs $(1, 0)$, $(3, 5)$, and $(4, 6)$
# are permuted by the symmetric group $S_3$ of order $6$. Calling
# `q_e6.symmetries` (or `get_symmetries(q_e6)`) returns a `SymmetryGroup`
# container that identifies the isomorphism class, order, fixed nodes, and
# symmetric leg tuples; calling `q_e6.get_subgroups()` (or `q_e6.subgroups` /
# `find_all_subgroups`) enumerates all closed subgroups
# $\Gamma \subseteq \operatorname{Aut}(\mathcal{Q})$ sorted by order.

# %%
q_e6 = affine_dynkin_quiver("E6")
sym_e6 = q_e6.symmetries

print("Quiver:", q_e6)
print("Automorphism group:", repr(sym_e6))
print(sym_e6.summary())
print("Fixed nodes:", sym_e6.fixed_nodes)
print("Symmetric legs:", sym_e6.legs)

assert sym_e6 == get_symmetries(q_e6)
assert sym_e6.name == "S3"
assert sym_e6.order == 6
assert sym_e6.fixed_nodes == [2]
assert sym_e6.legs == [(0, 4, 6), (1, 3, 5)]

q_e6.plot(
    label="index",
    title="Affine E6^(1): Fixed Center #2 & S3 Leg Orbits (0,4,6), (1,3,5)",
    figsize=(5.6, 3.6),
    node_size=390,
    font_size=8,
)

# %% [markdown]
# We next inspect the full lattice of closed subgroups of
# $\operatorname{Aut}(\mathcal{Q}_{\hat{E}_6}) \cong S_3$: the trivial subgroup
# $S_1$ (`"1"`, order 1), three conjugate $\mathbb{Z}_2$ leg-transposition
# subgroups (`"Z2"` / `"S2"`, order 2), one normal cyclic subgroup
# $\mathbb{Z}_3$ (`"Z3"`, order 3), and the full symmetric group $S_3$ (`"S3"`,
# order 6). Individual subgroups can also be closed directly from cycle
# generators or node-permutation dictionaries via `generate_subgroup`.

# %%
sgs_e6 = q_e6.get_subgroups()
print(sgs_e6.summary())
print("Subgroups by name:", list(sgs_e6.by_name.keys()))
print("Subgroups by order:", {k: len(v) for k, v in sgs_e6.by_order.items()})
print(
    "Isomorphism class representatives:",
    [(sg.name, sg.order, list(sg)) for sg in sgs_e6.representatives()],
)
print("Direct lookup sgs_e6['Z3']:", repr(sgs_e6["Z3"]))

assert sgs_e6 == q_e6.subgroups
assert sgs_e6 == find_all_subgroups(sym_e6, q_e6)
assert sgs_e6.names == ["1", "Z2", "Z2", "Z2", "Z3", "S3"]
assert sgs_e6["Z3"] == sgs_e6[4]

# Construct the Z3 cyclic subgroup from a single 3-cycle generator or a dict
z3_from_cycles = generate_subgroup([[(0, 4, 6), (1, 3, 5)]], q_e6)
z3_dict = {0: 4, 4: 6, 6: 0, 1: 3, 3: 5, 5: 1, 2: 2}
z3_from_dict = generate_subgroup([z3_dict], q_e6)
print("Generated Z3 from cycles:", repr(z3_from_cycles), list(z3_from_cycles))
print("Generated Z3 from dict:  ", repr(z3_from_dict), list(z3_from_dict))

assert z3_from_cycles.name == "Z3" and z3_from_cycles.order == 3
assert z3_from_cycles == z3_from_dict
assert z3_from_cycles == sgs_e6[4]

# %% [markdown]
# ### 1.2 The Four Interchangeable Wreathed Hilbert Series Entry Points
#
# `mqtools` exposes four equivalent interfaces for evaluating wreathed Hilbert
# series on either the Coulomb or Higgs branch:
#
# 1. `q.wreathed_hs(subgroup, branch="coulomb" | "higgs" | "both", order=...)`
#    (or `q.wreathed_hs(order=..., subgroup=...)`),
# 2. `q.coulomb_hs(order=..., wreathed=True, subgroup=...)` and
#    `q.higgs_hs(order=..., wreathed=True, subgroup=...)`,
# 3. `hilbert_series(q, branch="wreathed_coulomb" | "wreathed_higgs", ...)`
#    (or `hilbert_series(q, branch="coulomb", wreathed=True, subgroup=...)`),
# 4. `hilbert_series_coulomb_branch_wreathed(q, subgroup=..., order=...)` and
#    `hilbert_series_higgs_branch_wreathed(q, subgroup=..., order=...)` (or
#    `hilbert_series_coulomb_branch` / `hilbert_series_higgs_branch` with
#    `wreathed=True`).
#
# All four accept `subgroup` (or `group`) in any of four representations:
# a `SymmetryGroup` object from `q.get_subgroups()`, a symbolic string name
# (`"1"`, `"Z2"`, `"S2"`, `"Z3"`, `"S3"`, `"full"`), a list of disjoint cycle
# generators, or a permutation dictionary.
#
# > **Muting Wreathed Diagnostic `MqtoolsWarning`s**: Wreathed evaluators emit
# > `MqtoolsWarning` (`UserWarning`) when: (1) an explicit `decoupling_node` is
# > moved by $\Gamma$ and falls back to the pivotal fixed cut-vertex, (2) the
# > Coulomb quiver is `'Ugly'` or `'Bad'`, (3) a mixed orthosymplectic-unitary
# > Coulomb evaluation uses `refined=True`, or (4) the Higgs branch is
# > non-Lagrangian or incompletely Higgsed (returning `None`). Pass `warn=False`
# > to any of the four entry points or wrap loops in `with mute_warnings():` so
# > batch subgroup tables and database exports never print or capture warnings.

# %%
# Verify all 4 entry points and all 4 subgroup input formats on framed A3
q_a3 = Quiver("1 - 2([2]) - 1")
sg_z2 = q_a3.get_subgroups()[1]

# 1. Quiver.wreathed_hs (positional subgroup or keyword subgroup/group)
hs_1a = q_a3.wreathed_hs(sg_z2, branch="coulomb", order=4)
hs_1b = q_a3.wreathed_hs(order=4, subgroup="Z2", branch="coulomb")

# 2. Quiver.coulomb_hs / Quiver.higgs_hs with wreathed=True and subgroup=...
hs_2a = q_a3.coulomb_hs(order=4, wreathed=True, subgroup=[[(0, 2)]])
hs_2b = q_a3.coulomb_hs(order=4, subgroup={0: 2, 2: 0, 1: 1, 3: 3})

# 3. Unified hilbert_series dispatcher
hs_3a = hilbert_series(q_a3, branch="wreathed_coulomb", subgroup="Z2", order=4)
hs_3b = hilbert_series(
    q_a3, branch="coulomb", wreathed=True, subgroup=sg_z2, order=4
)

# 4. Branch-specific wreathed functions
hs_4a = hilbert_series_coulomb_branch_wreathed(q_a3, subgroup="Z2", order=4)
hs_4b = hilbert_series_coulomb_branch(
    q_a3, order=4, wreathed=True, subgroup="Z2"
)

print("Framed A3 1-2([2])-1 wreathed by Z2 (CB, order=4):", hs_1a)
assert hs_1a == hs_1b == hs_2a == hs_2b == hs_3a == hs_3b == hs_4a == hs_4b

# Verify the exact same equivalence on the Higgs branch (and branch="both")
hb_1 = q_a3.wreathed_hs(sg_z2, branch="higgs", order=4)
hb_2 = q_a3.higgs_hs(order=4, wreathed=True, subgroup="Z2")
hb_3 = hilbert_series(q_a3, branch="wreathed_higgs", subgroup=sg_z2, order=4)
hb_4 = hilbert_series_higgs_branch_wreathed(q_a3, subgroup="Z2", order=4)
hb_5 = hilbert_series_higgs_branch(q_a3, order=4, wreathed=True, subgroup="Z2")
cb_both, hb_both = q_a3.wreathed_hs(sg_z2, branch="both", order=4)

print("Framed A3 1-2([2])-1 wreathed by Z2 (HB, order=4):", hb_1)
assert hb_1 == hb_2 == hb_3 == hb_4 == hb_5 == hb_both
assert cb_both == hs_1a

# Passing decoupling_node=0 (moved by Z2: 0 <-> 2) falls back to node 1;
# warn=False or mute_warnings() silences the symmetry-breaking MqtoolsWarning:
hs_muted_dec = q_a3.wreathed_hs(
    "Z2", branch="coulomb", decoupling_node=0, order=2, warn=False
)
with mute_warnings():
    assert hs_muted_dec == q_a3.wreathed_hs(
        "Z2", branch="coulomb", decoupling_node=0, order=2
    )

q_a3.plot(
    label="index",
    title="Framed A3: 1_0 - 2_1([2]_3) - 1_2 (Z2 Swaps Leaves 0 <-> 2)",
    figsize=(5.2, 3.2),
    node_size=460,
    font_size=8,
)


# %% [markdown]
# ## Block 2: Wreathed Coulomb Branch (Monopole Folding vs. Orbifolding)
#
# ### 2.1 Twisted Monopole Summation and the $\hat{E}_6$ Subgroup Hierarchy
#
# On the Coulomb branch, each element $\gamma \in \Gamma$ decomposes the gauge
# nodes of $\mathcal{Q}$ into disjoint cycles $c = (v_1, v_2, \dots, v_{L_c})$
# of length $L_c = |c|$. A magnetic flux configuration
# $\mathbf{m} = \{\mathbf{m}_v\}$ contributes to the $\gamma$-twisted monopole
# sector if and only if it is fixed by $\gamma$,
#
# $$\gamma(\mathbf{m}) = \mathbf{m} \quad \Longleftrightarrow \quad
# \mathbf{m}_{v_1} = \mathbf{m}_{v_2} = \dots = \mathbf{m}_{v_{L_c}}
# \equiv \mathbf{m}_c \quad \forall\, c \in \mathcal{O}_V(\gamma).$$
#
# On this invariant sublattice $\Gamma_{\text{GNO}}^\gamma$, a gauge cycle $c$
# of length $L_c$ contributes its residual Casimir prefactor with grading
# variable rescaled as $t \mapsto t^{L_c}$:
#
# $$P_{\text{U}(N_c)}^{(\gamma)}(\mathbf{m}_c; t)
# = \prod_{\ell} \prod_{j=1}^{\lambda_\ell} \frac{1}{1 - t^{L_c\, j}},$$
#
# and the conformal dimension $\Delta(\mathbf{m})$ is evaluated on the full
# quiver $\mathcal{Q}$ at the $\gamma$-invariant flux assignment. Averaging over
# $\gamma \in \Gamma$ yields the wreathed Coulomb branch Hilbert series:
#
# $$\operatorname{HS}\!\left[\mathcal{C}(\mathcal{Q}) / \Gamma\right]
# (t, \mathbf{z})
# = \frac{1}{|\Gamma|} \sum_{\gamma \in \Gamma}
# \sum_{\mathbf{m} \in \Gamma_{\text{GNO}}^\gamma / \mathcal{W}^\gamma}
# t^{2\Delta(\mathbf{m})}
# \prod_{c \in \mathcal{O}_V(\gamma)}
# z_{\min(c)}^{L_c \sum_a m_{c, a}}\,
# P_{G_c}^{(\gamma)}(\mathbf{m}_c; t).$$
#
# For the affine $\hat{E}_6$ quiver, the unwreathed Coulomb branch (`"1"`) is
# the minimal nilpotent orbit closure $\overline{\mathcal{O}_{\min}}(E_6)$ of
# dimension $\dim_{\mathbb{C}} = 22$ with $\dim \mathfrak{e}_6 = 78$ weight-$1$
# moment-map generators. Wreathing by `"S2"` ($\mathbb{Z}_2$ exchanging two
# legs) projects the adjoint representation $\mathbf{78} \to \mathbf{52}$ of
# $\mathfrak{f}_4$, whereas wreathing by `"Z3"` and `"S3"` projects the spin-$1$
# generators to dimensions $30$ and $28 = \dim \mathfrak{so}(8)$ respectively
# (producing higher-spin singlets at $t^2$ that distinguish the $\mathbb{Z}_3$
# and $S_3$ discrete quotients from pure non-simply-laced quiver folding; see
# Table 1 of [arXiv:2006.16994](https://arxiv.org/abs/2006.16994)).

# %%
e6_cb_expected = {
    "1": [1, 78, 2430, 43758, 537966],
    "S2": [1, 52, 1377, 23205, 277134],
    "Z3": [1, 30, 828, 14652, 179514],
    "S3": [1, 28, 576, 8652, 97908],
}

print("Affine E6 wreathed Coulomb branch hierarchy (order=4):")
for grp_name, expected_coeffs in e6_cb_expected.items():
    hs_cb = q_e6.wreathed_hs(grp_name, branch="coulomb", order=4)
    pl_cb = hs_cb.pl()
    print(f"  Gamma = {grp_name:2s} | HS = {hs_cb}")
    print(f"             | PL = {pl_cb}")
    assert hs_cb.to_list() == expected_coeffs

# Verify that all three conjugate Z2 subgroups of S3 give identical series
z2_subgroups = sgs_e6.by_name["Z2"]
assert len(z2_subgroups) == 3
z2_series = [
    q_e6.wreathed_hs(sg, branch="coulomb", order=3).to_list()
    for sg in z2_subgroups
]
assert z2_series[0] == z2_series[1] == z2_series[2] == [1, 52, 1377, 23205]


# %% [markdown]
# ### 2.2 Affine $\hat{D}_4$ ($S_4$) and Non-Conjugate Subgroups of Equal Order
#
# The affine $\hat{D}_4$ quiver has a central $\text{U}(2)$ node (index `2`)
# connected to four outer $\text{U}(1)$ legs (`0`, `1`, `3`, `4`), giving
# $\operatorname{Aut}(\mathcal{Q}_{\hat{D}_4}) \cong S_4$ of order $24$ with
# $30$ closed subgroups partitioned into $11$ conjugacy classes. Crucially,
# $S_4$ contains non-conjugate subgroups of identical abstract order whose
# cycle actions on the four legs differ:
#
# - **Order $2$ ($\mathbb{Z}_2$)**: `"S2"` (a single leg transposition such as
#   $(0, 1)$ fixing two legs) versus `"double_transposition"` (a product of two
#   disjoint transpositions such as $(0, 1)(3, 4)$ permuting all four legs in
#   pairs).
# - **Order $4$ ($\mathbb{Z}_2 \times \mathbb{Z}_2$ and $\mathbb{Z}_4$)**:
#   `"Z4"` (generated by a $4$-cycle $(0, 1, 3, 4)$), `"normal_klein"` (the
#   normal Klein four-group $\{e, (0,1)(3,4), (0,3)(1,4), (0,4)(1,3)\}$
#   consisting purely of double transpositions), and `"non_normal_klein"`
#   (generated by two disjoint single transpositions $\{e, (0,1), (3,4),
#   (0,1)(3,4)\}$).
#
# We evaluate the wreathed Coulomb branch Hilbert series across all $11$ classes
# and verify that non-conjugate subgroups of the same order yield distinct
# chiral rings.

# %%
q_d4 = affine_dynkin_quiver("D4")
sgs_d4 = q_d4.get_subgroups()
print("Affine D4 symmetries:", repr(q_d4.symmetries))
print(sgs_d4.summary())
assert q_d4.symmetries.name == "S4" and q_d4.symmetries.order == 24
assert len(sgs_d4) == 30

d4_cb_benchmarks = {
    "1": ([1, 28, 300, 1925], [0, 28, -106, 833]),
    "S2": ([1, 21, 195, 1155], [0, 21, -36, 140]),
    "double_transposition": ([1, 16, 160, 985], [0, 16, 24, -215]),
    "Z3": ([1, 14, 118, 693], [0, 14, 13, -49]),
    "Z4": ([1, 9, 83, 497], [0, 9, 38, -10]),
    "normal_klein": ([1, 10, 90, 515], [0, 10, 35, -55]),
    "non_normal_klein": ([1, 15, 125, 685], [0, 15, 5, -70]),
    "S3": ([1, 14, 104, 539], [0, 14, -1, -7]),
    "D4": ([1, 9, 69, 356], [0, 9, 24, -25]),
    "A4": ([1, 8, 48, 223], [0, 8, 12, 7]),
    "S4": ([1, 8, 48, 210], [0, 8, 12, -6]),
}

print("\nAffine D4 wreathed Coulomb branch across all 11 classes (order=3):")
for grp_name, (exp_list, exp_pl) in d4_cb_benchmarks.items():
    hs_d4 = q_d4.wreathed_hs(grp_name, branch="coulomb", order=3)
    pl_d4 = hs_d4.pl()
    print(f"  Gamma = {grp_name:20s} | HS = {hs_d4.to_list()} | PL = {pl_d4}")
    assert hs_d4.to_list() == exp_list
    assert pl_d4.to_list() == exp_pl

q_d4.plot(
    label="index",
    title="Affine D4^(1): Center #2 & Four S4-Permuted Leaves {0, 1, 3, 4}",
    figsize=(5.2, 3.6),
    node_size=430,
    font_size=8,
)

# %% [markdown]
# ### 2.3 Refined Wreathed Coulomb Branch & Global Symmetry Folding
#
# When `refined=True`, `_average_twisted_hs` retains the topological fugacities
# $z_v$ during each $\gamma$-twisted sector evaluation and then identifies
# fugacities along the global $\Gamma$-orbits of $\mathcal{Q}$:
#
# $$z_u \longmapsto z_{\min(\mathcal{O}_\Gamma(u))}
# \qquad \forall\, u \in V(\mathcal{Q}),$$
#
# while enforcing the residual overall $\text{U}(1)$ decoupling constraint
# $\prod_{\mathcal{O}} z_{\mathcal{O}}^{R_{\mathcal{O}}} = 1$, where
# $R_{\mathcal{O}} = \sum_{u \in \mathcal{O}} r_u$ is the total rank of orbit
# $\mathcal{O}$. On affine $\hat{D}_4$, the spin-$1$ coefficient of the refined
# wreathed Coulomb branch series is the exact character of the folded global
# symmetry algebra:
#
# - $\Gamma = \text{"1"}$ ($4$ independent outer fugacities):
#   $\mathfrak{so}(8) = D_4$ ($\dim = 28$),
# - $\Gamma = \text{"S2"}$ ($2$ legs identified into $1$ orbit):
#   $\mathfrak{so}(7) = B_3$ ($\dim = 21$),
# - $\Gamma = \text{"Z3"}$ or $\text{"S3"}$ ($3$ legs identified into $1$
#   orbit): $\mathfrak{g}_2 = G_2$ ($\dim = 14$).
#
# Calling `.identify_algebra()` on the refined `SeriesResult` recovers this
# folding chain $D_4 \to B_3 \to G_2$ automatically.

# %%
d4_folding_chain = [
    ("1", "D4", 28),
    ("S2", "B3", 21),
    ("Z3", "G2", 14),
    ("S3", "G2", 14),
]

print("Refined wreathed Coulomb branch folding chain on affine D4 (order=2):")
for grp_name, expected_alg, expected_dim in d4_folding_chain:
    hs_ref = q_d4.wreathed_hs(grp_name, branch="coulomb", order=2, refined=True)
    alg_info = hs_ref.identify_algebra()
    unref_list = hs_ref.unrefine().to_list()
    print(
        f"  Gamma = {grp_name:2s} | active fugacities = "
        f"{[str(s) for s in hs_ref.fugacities]} | "
        f"algebra = {alg_info.algebra} (dim={unref_list[1]})"
    )
    assert alg_info.algebra == expected_alg
    assert unref_list[1] == expected_dim
    assert unref_list == d4_cb_benchmarks[grp_name][0][:3]


# %% [markdown]
# ### 2.4 Wreathing Framed Unitary and Orthosymplectic Quivers
#
# Wreathing applies equally to **framed** unitary quivers (where no overall
# $\text{U}(1)$ gauge factor is decoupled) and to **orthosymplectic**
# ($\text{SO}/\text{USp}$) quivers (where integer and half-integer GNO magnetic
# flux sectors are averaged separately over $\gamma \in \Gamma$):
#
# 1. **Framed $A_3$ quiver** $\mathcal{Q}_{\text{framed}} =
#    \text{U}(1)_0 - \text{U}(2)_1([2]_3) - \text{U}(1)_2$: the unwreathed
#    Coulomb branch has global symmetry $\mathfrak{su}(4) = A_3$ ($\dim = 15$).
#    Wreathing by the $\mathbb{Z}_2$ reflection swapping the two outer
#    $\text{U}(1)$ gauge nodes $(0, 2)$ folds the global symmetry to
#    $\mathfrak{usp}(4) \cong \mathfrak{so}(5) = B_2$ ($\dim = 10$).
# 2. **Orthosymplectic $E_6$ magnetic quiver**: the star quiver with central
#    node $\text{USp}(4)$ and legs
#    $[\text{SO}(4) - \text{USp}(2) - \text{SO}(2)]^2$ plus $[\text{SO}(2)]$
#    has unwreathed Coulomb branch $\overline{\mathcal{O}_{\min}}(E_6)$
#    ($1 + 78 t + 2430 t^2 + \dots$). Wreathing by the $\mathbb{Z}_2$ exchange
#    of the two long orthosymplectic legs projects the weight-$1$ generators
#    from $78 \to 46$ ($1 + 46 t + 1278 t^2 + \dots$).

# %%
# 1. Framed A3 quiver under Z2 reflection
q_framed_a3 = Quiver("1 - 2([2]) - 1")
hs_fa3_id = q_framed_a3.wreathed_hs(
    "1", branch="coulomb", order=3, refined=True
)
hs_fa3_z2 = q_framed_a3.wreathed_hs(
    "Z2", branch="coulomb", order=3, refined=True
)

print(
    "Framed A3 CB [Gamma=1]: ",
    hs_fa3_id.unrefine(),
    "| algebra:",
    hs_fa3_id.identify_algebra().algebra,
)
print(
    "Framed A3 CB [Gamma=Z2]:",
    hs_fa3_z2.unrefine(),
    "| algebra:",
    hs_fa3_z2.identify_algebra().algebra,
)

assert hs_fa3_id.unrefine().to_list() == [1, 15, 104, 475]
assert (
    hs_fa3_id.unrefine().to_list() == q_framed_a3.coulomb_hs(order=3).to_list()
)
assert hs_fa3_id.identify_algebra().algebra in ("A3", "D3")
assert hs_fa3_z2.unrefine().to_list() == [1, 10, 64, 270]
assert hs_fa3_z2.identify_algebra().algebra in ("B2", "C2")

# 2. Pure orthosymplectic E6 star quiver under Z2 leg exchange
q_e6_os = Quiver.star(
    center="USp(4)",
    legs=[
        ["SO(4)", "USp(2)", "SO(2)"],
        ["SO(4)", "USp(2)", "SO(2)"],
        ["SO(2)"],
    ],
)
hs_os_id = q_e6_os.wreathed_hs("1", branch="coulomb", order=2)
hs_os_z2 = q_e6_os.wreathed_hs("Z2", branch="coulomb", order=2)

print("Orthosymplectic E6 CB [Gamma=1]: ", hs_os_id, "| PL:", hs_os_id.pl())
print("Orthosymplectic E6 CB [Gamma=Z2]:", hs_os_z2, "| PL:", hs_os_z2.pl())

assert hs_os_id.to_list() == [1, 78, 2430]
assert hs_os_z2.to_list() == [1, 46, 1278]

plot_quivers(
    {
        "Framed A3 (Z2: A3 -> B2)": q_framed_a3,
        "Orthosymplectic E6 Star (Z2 Leg Exchange)": q_e6_os,
    },
    label=["index", "algebra"],
    node_size=330,
    title="Block 2.4: Framed Unitary & Orthosymplectic Wreathed Quivers",
)


# %% [markdown]
# ## Block 3: Wreathed Higgs Branch (Twisted Molien--Weyl Integration)
#
# ### 3.1 Cycle-Holonomy Molien--Weyl Integration on Affine $\hat{E}_6$
#
# On the Higgs branch, wreathing by $\Gamma$ replaces the connected Molien--Weyl
# integral with an average over the $\gamma$-twisted sectors of the
# hypermultiplet and $\mathcal{N}=2$ adjoint F-term representations:
#
# $$\operatorname{HS}\!\left[\mathcal{H}(\mathcal{Q}) / \Gamma\right]
# (t; \mathbf{f})
# = \frac{1}{|\Gamma|} \sum_{\gamma \in \Gamma}
# \oint_{T_{G^\gamma}} d\mu_{G^\gamma}(\mathbf{x})\,
# \frac{\det_{\mathfrak{g}_{\mathbb{C}}}\!\left(
# 1 - t^2 P(\gamma)\,\rho_{\text{adj}}(\mathbf{x})\right)}
# {\det_{\mathcal{R}_{\text{hyper}}}\!\left(
# 1 - t\, P(\gamma)\,\rho_{\text{hyper}}(\mathbf{x}, \mathbf{f})\right)}.$$
#
# Under a permutation $\gamma \in \Gamma$:
#
# - Every gauge node cycle $c = (u_0, u_1, \dots, u_{L_c - 1})$ of length $L_c$
#   collapses to a single diagonal gauge group $G_{u_0}$ whose F-term numerator
#   is evaluated at the rescaled grading variable $t^{2 L_c}$.
# - Every directed half-hypermultiplet edge orbit $\mathcal{O}$ of length
#   $L_{\mathcal{O}}$ whose cycle composition returns to $u_0$ with net winding
#   $k$ contributes a character factor at $t^{L_{\mathcal{O}}}$.
#
# For the unframed affine $\hat{E}_6$ quiver, the unwreathed Higgs branch is the
# Klein surface singularity $\mathcal{H}(\mathcal{Q}_{\hat{E}_6}) =
# \mathbb{C}^2 / \text{BT}$ (where $\text{BT} = \hat{E}_6 \subset \text{SU}(2)$
# is the binary tetrahedral group of order $24$), generated at degrees
# $3, 4, 6$ with a single syzygy at degree $12$ ($t^6$ in $R$-charge grading):
#
# $$\operatorname{HS}\!\left[\mathbb{C}^2 / \text{BT}\right](t)
# = \frac{1 - t^{12}}{(1 - t^3)(1 - t^4)(1 - t^6)}
# = 1 + t^3 + t^4 + 2 t^6 + \mathcal{O}(t^7).$$
#
# Because the cyclic permutation $\mathbb{Z}_3$ of the three legs lies in the
# inner automorphism image of the binary tetrahedral construction, wreathing
# $\mathcal{H}(\mathcal{Q}_{\hat{E}_6})$ by `"Z3"` acts **trivially** on the
# Higgs branch chiral ring ($\operatorname{HS}_{\mathbb{Z}_3} =
# \operatorname{HS}_{\{1\}}$), whereas any odd permutation (`"Z2"` or `"S3"`)
# quotients $\mathbb{C}^2 / \text{BT}$ by $\mathbb{Z}_2$ to produce the binary
# octahedral singularity $\mathbb{C}^2 / \text{BO} = \mathbb{C}^2 / \hat{E}_7$
# generated at degrees $4, 6, 9$ with a syzygy at degree $18$:
#
# $$\operatorname{HS}\!\left[\mathbb{C}^2 / \text{BO}\right](t)
# = \frac{1 - t^{18}}{(1 - t^4)(1 - t^6)(1 - t^9)}
# = 1 + t^4 + t^6 + \mathcal{O}(t^7).$$

# %%
e6_hb_expected = {
    "1": ([1, 0, 0, 1, 1, 0, 2], [0, 0, 0, 1, 1, 0, 1]),
    "Z3": ([1, 0, 0, 1, 1, 0, 2], [0, 0, 0, 1, 1, 0, 1]),
    "Z2": ([1, 0, 0, 0, 1, 0, 1], [0, 0, 0, 0, 1, 0, 1]),
    "S3": ([1, 0, 0, 0, 1, 0, 1], [0, 0, 0, 0, 1, 0, 1]),
}

print("Affine E6 wreathed Higgs branch Kleinian quotients (order=6):")
for grp_name, (exp_coeffs, exp_pl) in e6_hb_expected.items():
    hs_hb = q_e6.wreathed_hs(grp_name, branch="higgs", order=6)
    pl_hb = hs_hb.pl()
    print(f"  Gamma = {grp_name:2s} | HS = {hs_hb} | PL = {pl_hb}")
    assert hs_hb.to_list() == exp_coeffs
    assert pl_hb.to_list() == exp_pl


# %% [markdown]
# ### 3.2 Affine $\hat{D}_4$ Higgs Branch Under Subgroups of $S_4$
#
# For the unframed affine $\hat{D}_4$ quiver, the unwreathed Higgs branch is the
# $D_4$ Kleinian singularity $\mathcal{H}(\mathcal{Q}_{\hat{D}_4}) =
# \mathbb{C}^2 / \text{BD}_2$ (where $\text{BD}_2 \cong Q_8 \subset
# \text{SU}(2)$ is the quaternion group of order $8$), with two generators at
# $t^2$, one generator at $t^3$, and a single syzygy at $t^6$:
#
# $$\operatorname{HS}\!\left[\mathbb{C}^2 / \text{BD}_2\right](t)
# = \frac{1 - t^6}{(1 - t^2)^2 (1 - t^3)}
# = 1 + 2 t^2 + t^3 + 3 t^4 + \mathcal{O}(t^5), \qquad
# \operatorname{PL} = 2 t^2 + t^3 - t^6.$$
#
# Because the outer automorphism group of $Q_8$ is
# $\operatorname{Out}(Q_8) \cong S_3 \cong S_4 / V_4$, the normal Klein
# four-group $V_4 = \text{"normal\_klein"}$ (and its `"double_transposition"`
# $\mathbb{Z}_2$ subgroups) acts **trivially** on the Higgs branch chiral ring
# $\mathbb{C}^2 / \text{BD}_2$, whereas non-normal transpositions (`"S2"`)
# project onto $\mathbb{C}^2 / \text{BD}_4$ ($\operatorname{PL} = t^2 + t^4 +
# t^5 - t^{10}$), `"Z3"` projects onto $\mathbb{C}^2 / \text{BT}$, and `"S3"`
# and `"S4"` project onto $\mathbb{C}^2 / \text{BO}$.

# %%
d4_hb_benchmarks = {
    "1": ([1, 0, 2, 1, 3], [0, 0, 2, 1, 0]),
    "double_transposition": ([1, 0, 2, 1, 3], [0, 0, 2, 1, 0]),
    "normal_klein": ([1, 0, 2, 1, 3], [0, 0, 2, 1, 0]),
    "S2": ([1, 0, 1, 0, 2], [0, 0, 1, 0, 1]),
    "Z3": ([1, 0, 0, 1, 1], [0, 0, 0, 1, 1]),
    "S3": ([1, 0, 0, 0, 1], [0, 0, 0, 0, 1]),
    "S4": ([1, 0, 0, 0, 1], [0, 0, 0, 0, 1]),
}

print("Affine D4 wreathed Higgs branch across S4 subgroups (order=4):")
for grp_name, (exp_coeffs, exp_pl) in d4_hb_benchmarks.items():
    hs_hb = q_d4.wreathed_hs(grp_name, branch="higgs", order=4)
    pl_hb = hs_hb.pl()
    print(f"  Gamma = {grp_name:20s} | HS = {str(hs_hb):28s} | PL = {pl_hb}")
    assert hs_hb.to_list() == exp_coeffs
    assert pl_hb.to_list() == exp_pl


# %% [markdown]
# ### 3.3 Refined Wreathed Higgs Branch on Symmetric Framed Quivers
#
# When a framed quiver carries flavor nodes that are permuted by $\Gamma$,
# evaluating the wreathed Higgs branch with `refined=True` retains only the
# $\Gamma$-invariant flavor fugacities: flavor nodes belonging to the same
# $\Gamma$-orbit share the representative fugacity tuple of the minimum node
# index in that orbit, while fixed flavor nodes retain their independent
# fugacities.
#
# Consider the symmetric framed linear quiver
#
# $$\mathcal{Q}_{\text{sym}}: \qquad
# [2]_0 - \text{U}(1)_1 - \text{U}(2)_2([2]_5) - \text{U}(1)_3 - [2]_4$$
#
# whose $\mathbb{Z}_2$ reflection swaps the outer gauge nodes $(1, 3)$ and
# simultaneously swaps the outer $\text{U}(2)$ flavor nodes $(0, 4)$ while
# fixing the central gauge node $2$ and central flavor node $5$. Under
# `refined=True`:
#
# - For $\Gamma = \text{"1"}$, all three flavor nodes (`0`, `4`, `5`) carry
#   independent $\text{SU}(2) \times \text{U}(1)$ fugacities
#   `['yf0_1', 'xf0', 'yf4_1', 'xf4', 'yf5_1', 'xf5']`.
# - For $\Gamma = \text{"Z2"}$, the outer flavor nodes $(0, 4)$ collapse onto
#   the single orbit representative (`'yf0_1'`, `'xf0'`) alongside the fixed
#   central flavor fugacities (`'yf5_1'`, `'xf5'`), and unrefining reduces the
#   half-integer graded coefficient list from `[1, 0, 11, 16, 75]` to
#   `[1, 0, 7, 8, 41]`.

# %%
q_sym_framed = Quiver("[2] - 1 - 2([2]) - 1 - [2]")
print("Symmetric framed quiver:", q_sym_framed)
print(
    "Automorphism group:",
    repr(q_sym_framed.symmetries),
    list(q_sym_framed.symmetries),
)

hs_sym_id_ref = q_sym_framed.wreathed_hs(
    "1", branch="higgs", order=2, refined=True
)
hs_sym_z2_ref = q_sym_framed.wreathed_hs(
    "Z2", branch="higgs", order=2, refined=True
)

print(
    "Framed HB [Gamma=1]  active fugacities:",
    [str(s) for s in hs_sym_id_ref.fugacities],
    "| unrefined:",
    hs_sym_id_ref.unrefine(),
)
print(
    "Framed HB [Gamma=Z2] active fugacities:",
    [str(s) for s in hs_sym_z2_ref.fugacities],
    "| unrefined:",
    hs_sym_z2_ref.unrefine(),
)

assert [str(s) for s in hs_sym_id_ref.fugacities] == [
    "yf0_1",
    "xf0",
    "yf4_1",
    "xf4",
    "yf5_1",
    "xf5",
]
assert [str(s) for s in hs_sym_z2_ref.fugacities] == [
    "yf0_1",
    "xf0",
    "yf5_1",
    "xf5",
]
assert hs_sym_id_ref.unrefine().to_list() == [1, 0, 11, 16, 75]
assert hs_sym_z2_ref.unrefine().to_list() == [1, 0, 7, 8, 41]

# Simultaneous Coulomb + Higgs evaluation via branch="both" on framed A3
cb_fa3_z2, hb_fa3_z2 = q_framed_a3.wreathed_hs("Z2", branch="both", order=4)
print("\nFramed A3 simultaneous Z2 wreathed (CB, HB) at order=4:")
print("  CB [Z2]:", cb_fa3_z2)
print("  HB [Z2]:", hb_fa3_z2)
assert cb_fa3_z2.to_list() == [1, 10, 64, 270, 915]
assert hb_fa3_z2.to_list() == [1, 3, 6, 10, 20]

q_sym_framed.plot(
    label="index",
    title="Symmetric Framed Quiver: Z2 Pairs [2]_0 <-> [2]_4 & Fixes [2]_5",
    figsize=(6.2, 2.8),
    node_size=440,
    font_size=8,
)


# %% [markdown]
# ## Block 4: Wreathing Exceptional and Disconnected Orthogonal Quivers
#
# ### 4.1 Wreathing Exceptional Quivers (`G2`, `F4`) on Coulomb & Higgs
#
# Both the Pólya-augmented Coulomb-branch monopole engine and the cycle-index
# Molien--Weyl Higgs-branch engine support **exceptional gauge nodes**
# (`G2`, `F4`, `E6`, `E7`, `E8`) under diagram automorphisms $\Gamma \le
# \operatorname{Aut}(\mathcal{Q})$:
#
# 1. **Coulomb branch (`G2 - [USp(10)] - G2` and `F4 - [U(3)] - F4`)**:
#    When two identical exceptional legs meet at a central flavor node, the
#    $\mathbb{Z}_2$ reflection swaps the two exceptional gauge nodes. On the
#    identity element $e \in \mathbb{Z}_2$, the two legs vary independently as
#    $\operatorname{HS}_C(t)^2$; on the transposition $\tau = (0, 2)$, the two
#    coweight tuples are locked ($m^{(0)} = m^{(2)}$), contributing
#    $\operatorname{HS}_C(t^2)$ so that the wreathed Coulomb branch evaluates to
#    the exact symmetric square
#    $$\operatorname{HS}_{\mathcal{C}}^{\mathbb{Z}_2}(t)
#    = \frac{1}{2}\Big(\operatorname{HS}_{\mathcal{C}}(t)^2
#      + \operatorname{HS}_{\mathcal{C}}(t^2)\Big).$$
# 2. **Higgs branch (`G2 - [U(2)] - G2`)**:
#    On the non-trivial $2$-cycle $\tau = (0, 2)$, the two `G2` gauge nodes
#    fuse into a single `G2` Weyl integral at doubled fugacity power $t^2$,
#    projecting onto $\mathbb{Z}_2$-symmetric gauge-invariant mesons and
#    `G2`-invariant contractions.

# %%
# 1. Z2-wreathed Coulomb branch on symmetric G2 and F4 quivers
q_g2_sym = Quiver("G2 - [USp(10)] - G2")
hs_g2_id = q_g2_sym.wreathed_hs("1", branch="coulomb", order=4)
hs_g2_z2 = q_g2_sym.wreathed_hs("Z2", branch="coulomb", order=4)

q_f4_sym = Quiver("F4 - [U(3)] - F4")
hs_f4_id = q_f4_sym.wreathed_hs("1", branch="coulomb", order=4)
hs_f4_z2 = q_f4_sym.wreathed_hs("Z2", branch="coulomb", order=4)

print("1. Wreathed Exceptional Gauge Quivers on the Coulomb Branch (order=4):")
print("  G2 - [USp(10)] - G2 [Gamma=1]  :", hs_g2_id)
print("  G2 - [USp(10)] - G2 [Gamma=Z2] :", hs_g2_z2)
print("  F4 - [U(3)] - F4    [Gamma=1]  :", hs_f4_id)
print("  F4 - [U(3)] - F4    [Gamma=Z2] :", hs_f4_z2)
assert hs_g2_id.to_list() == [1, 0, 2, 0, 5]
assert hs_g2_z2.to_list() == [1, 0, 1, 0, 3]
assert hs_f4_id.to_list() == [1, 0, 4, 2, 12]
assert hs_f4_z2.to_list() == [1, 0, 2, 1, 7]

# 2. Z2-wreathed Higgs branch on G2 - [U(2)] - G2
q_g2_hb_sym = Quiver("G2 - [U(2)] - G2")
hb_g2_id = q_g2_hb_sym.wreathed_hs("1", branch="higgs", order=2)
hb_g2_z2 = q_g2_hb_sym.wreathed_hs("Z2", branch="higgs", order=2)
print("\n2. Wreathed G2 - [U(2)] - G2 on the Higgs Branch (order=2):")
print("  G2 - [U(2)] - G2 [Gamma=1]  :", hb_g2_id)
print("  G2 - [U(2)] - G2 [Gamma=Z2] :", hb_g2_z2)
assert hb_g2_id.to_list() == [1, 0, 20, 8, 200]
assert hb_g2_z2.to_list() == [1, 0, 10, 4, 105]


# %% [markdown]
# ### 4.2 Wreathing Disconnected Orthogonal Quivers & `Pin+` Quotients
#
# Wreathed Hilbert series also compose cleanly with disconnected orthogonal
# global forms (`O`, `O+`, `O-`, `Pin+`, `Pin-`), and `coulomb_hs(...,
# half_integer=True)` evaluates simultaneous `Pin±(2r)` and diagonal
# $\mathbb{Z}_2$ half-integer quotients (`arXiv:2505.03875` eqs. 5.83--5.85),
# where charge conjugation $\mathbb{Z}_2^C$ exchanges the two half-integer
# $\text{Spin}(2r)$ cosets $S^+ \leftrightarrow S^-$ and divides the
# half-integer sector by $2^{\#\{\text{shifted Pin nodes}\}}$.

# %%
# 1. Z2-wreathed Coulomb branch on (O+(2)) - (USp(2))([SO(2)]) - (O+(2))
q_o2p_sym = Quiver("(O+(2)) - (USp(2))([SO(2)]) - (O+(2))")
cb_o2p_id = q_o2p_sym.wreathed_hs("1", branch="coulomb", order=3)
cb_o2p_z2 = q_o2p_sym.wreathed_hs("Z2", branch="coulomb", order=3)
print("1. Wreathed (O+(2)) - (USp(2))([SO(2)]) - (O+(2)) Coulomb (order=3):")
print("  [Gamma=1]  :", cb_o2p_id)
print("  [Gamma=Z2] :", cb_o2p_z2)
assert cb_o2p_id.to_list() == [1, 3, 24, 72]
assert cb_o2p_z2.to_list() == [1, 2, 15, 41]

# 2. Z2-wreathed Higgs branch on O(2) - [USp(2)] - O(2)
q_o2_sym = Quiver("O(2) - [USp(2)] - O(2)")
hb_o2_id = q_o2_sym.wreathed_hs("1", branch="higgs", order=4)
hb_o2_z2 = q_o2_sym.wreathed_hs("Z2", branch="higgs", order=4)
print("\n2. Wreathed O(2) - [USp(2)] - O(2) Higgs Branch (order=4):")
print("  [Gamma=1]  :", hb_o2_id)
print("  [Gamma=Z2] :", hb_o2_z2)
assert hb_o2_id.to_list() == [1, 6, 19, 44, 85]
assert hb_o2_z2.to_list() == [1, 3, 11, 22, 45]

# 3. Pin+(4) vs O+(4) coupled to [USp(6)] on the Coulomb branch
q_pin4 = Quiver("[USp(6)] - (Pin+(4))")
q_op4 = Quiver("[USp(6)] - (O+(4))")
cb_pin4 = q_pin4.coulomb_hs(order=4)
cb_op4 = q_op4.coulomb_hs(order=4)
print("\n3. Pin+(4) vs O+(4) Coupled to [USp(6)] (Coulomb, order=4):")
print("  [USp(6)] - (Pin+(4)) :", cb_pin4)
print("  [USp(6)] - (O+(4))   :", cb_op4)
assert cb_pin4.to_list() == [1, 0, 2, 1, 6]
assert cb_op4.to_list() == [1, 1, 3, 4, 9]

# %% [markdown]
# ### 4.3 Coulomb-Branch `discrete_gauging` & Wreathed Hyperedges
#
# In addition to diagram-automorphism wreathing (`q.wreathed_hs(subgroup, ...)`)
# and Higgs-branch flavor Molien integration (`hs.integrate(group, ...)` in
# Tutorial 05), `q.coulomb_hs(..., discrete_gauging=...)` implements
# **Coulomb-branch charge-conjugation discrete gauging** (`arXiv:2610.37766`
# Sec. 3.3, `arXiv:2203.16550`, `arXiv:2206.05362`):
#
# - Given `discrete_gauging={"nodes": [...], "flavour_node": f,
#   "half_hyper_count": k}` (or a shorthand node list `discrete_gauging=[...]`),
#   the monopole formula averages $\frac{1}{2}(Z_{\text{id}} + Z_{\text{tw}})$
#   over the identity sector and the simultaneous $\mathbb{Z}_2$ outer
#   automorphism acting by charge conjugation $m_u \mapsto -m_u$ on each
#   unitary gauge node $u \in S$ (restricting to the folded Weyl chamber
#   $m_{u,1} \ge \dots \ge m_{u,\lfloor N_u/2 \rfloor} \ge 0$ with $B/C/BC$
#   Casimir factors) and by reflection on $k$ half-hypermultiplets at flavor
#   node $f$ (weighting twisted fluxes by $(-1)^{\sum_a m_{w,a}}$ on the gauge
#   neighbor $w$ of $f$).
# - Wreathed Coulomb and Higgs branch evaluators also support multi-node
#   `hyperedges` that are preserved as a set under $\Gamma \le
#   \operatorname{Aut}(\mathcal{Q})$.

# %%
# 1. Simultaneous charge-conjugation & mirror discrete_gauging (2505.03875)
q_diag_c = Quiver("(SO(2)) - (USp(2))([SO(2)]) - (SO(2))")
cb_diag_c = q_diag_c.coulomb_hs(order=3, discrete_gauging=[0, 2], warn=False)
cb_diag_c_ref = q_diag_c.coulomb_hs(
    order=2, discrete_gauging=[0, 2], refined=True, warn=False
)
assert cb_diag_c.to_list() == [1, 7, 44, 148]
assert cb_diag_c_ref.unrefine() == q_diag_c.coulomb_hs(
    order=2, discrete_gauging=[0, 2], warn=False
)

q_tso6 = Quiver("SO(2) - USp(2) - SO(4) - USp(4) - [SO(6)]")
cb_tso6_spin = q_tso6.coulomb_hs(
    order=3,
    half_integer=True,
    discrete_gauging={
        "action": "mirror magnetic gauging",
        "flavour_node": 4,
        "half_hyper_count": 2,
    },
)
cb_tso6_oplus = q_tso6.coulomb_hs(
    order=3,
    half_integer=False,
    discrete_gauging={
        "action": "mirror charge-conjugation gauging",
        "flavour_node": 4,
        "half_hyper_count": 2,
    },
)
assert cb_tso6_spin.to_list() == [1, 0, 15, 4, 119, 56, 664]
assert cb_tso6_oplus.to_list() == [1, 15, 119, 664]
print("1. Coulomb-Branch Charge-Conjugation & Mirror discrete_gauging:")
print("  SO(2)-USp(2)([SO(2)])-SO(2) (dg=[0, 2])    :", cb_diag_c)
print("  TSO(6) mirror k=1 Spin (flavour_node=4)    :", cb_tso6_spin)
print("  TSO(6) mirror k=1 O+   (flavour_node=4)    :", cb_tso6_oplus)

# 2. Wreathed Coulomb & Higgs HS on a symmetric trifundamental quiver
q_tri_sym = Quiver(
    ["U(1)", "U(1)", "[U(2)]"],
    [],
    hyperedges=[{"nodes": [0, 1, 2], "multiplicity": 2, "charges": [1, 1, -1]}],
)
cb_tri_w = q_tri_sym.wreathed_hs(
    "Z2", branch="coulomb", order=3, decoupling_node=False, warn=False
)
hb_tri_w = q_tri_sym.wreathed_hs(
    "Z2", branch="higgs", order=3, decoupling_node=False, warn=False
)
print("\n2. Z2-Wreathed Trifundamental Quiver U(1) x U(1) x [U(2)]:")
print("  Wreathed Coulomb (Z2, order=3):", cb_tri_w)
print("  Wreathed Higgs   (Z2, order=3):", hb_tri_w)

