"""Tutorial 07: Wreathing and discrete quotients."""

# %% [markdown]
# # Tutorial 07: Wreathing and Discrete Quotients
#
# In this tutorial, we study discrete quiver wreathing on the Coulomb and Higgs
# branches of 3d $\mathcal{N}=4$ gauge theories. Whenever a quiver
# $\mathcal{Q}$ admits a non-trivial graph automorphism group
# $\operatorname{Aut}(\mathcal{Q})$, gauging a finite subgroup
# $\Gamma \subseteq \operatorname{Aut}(\mathcal{Q})$ replaces the connected
# gauge group $G = \prod_v G_v$ by the semidirect product
# $G_{\text{wreathed}} = (\prod_v G_v) \rtimes \Gamma$
# ([arXiv:2005.05273](https://arxiv.org/abs/2005.05273);
# [arXiv:2105.08755](https://arxiv.org/abs/2105.08755)).
#
# ## 1. Graph Automorphisms of Symmetric Star Quivers
#
# Wreathing projects the Coulomb or Higgs branch chiral ring onto
# $\Gamma$-invariant operators by averaging over the $\gamma$-twisted sectors
# $\gamma \in \Gamma$, namely
# $$
# \mathrm{HS}\!\left[\mathcal{M}(\mathcal{Q}) / \Gamma\right](t) =
# \frac{1}{|\Gamma|} \sum_{\gamma \in \Gamma}
# \mathrm{HS}^{(\gamma)}\!\left[\mathcal{M}(\mathcal{Q})\right](t) \, . \tag{1}
# $$
# Let us first consider the unframed affine $E_6^{(1)}$ quiver
# $$
# \mathcal{Q}_{\hat{E}_6}: \qquad
# \begin{array}{ccccccccc}
# & & & & 1_5 & & & & \\
# & & & & \vert & & & & \\
# & & & & 2_3 & & & & \\
# & & & & \vert & & & & \\
# 1_0 & - & 2_1 & - & 3_2 & - & 2_4 & - & 1_6
# \end{array} \, , \tag{2}
# $$
# where the central $\mathfrak{u}(3)_2$ node is fixed by every automorphism,
# whereas the three legs $(1, 0)$, $(3, 5)$, and $(4, 6)$ are permuted by
# $S_3$ of order $6$. Both `q_e6.symmetries` and `get_symmetries(q_e6)` return
# this automorphism group as a `SymmetryGroup` object.

# %%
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


q_e6 = affine_dynkin_quiver("E6")
sym_e6 = q_e6.symmetries

print(sym_e6.summary())
print(
    f"Fixed nodes={sym_e6.fixed_nodes} | legs={sym_e6.legs} | "
    f"matches get_symmetries={sym_e6 == get_symmetries(q_e6)}"
)
q_e6.plot(
    label="index",
    title="Section 1: Affine E6^(1) Center #2 and S3 Leg Orbits",
    figsize=(5.4, 3.4),
    node_size=390,
    font_size=8,
)
sym_e6  # noqa: B018

# %% [markdown]
# ## 2. Closed Subgroup Lattices and Cycle or Dictionary Generators
#
# Using `q_e6.get_subgroups()` (or `q_e6.subgroups` and `find_all_subgroups`),
# we can enumerate all closed subgroups $\Gamma \subseteq \operatorname{Aut}
# (\mathcal{Q})$ ordered by group cardinality, obtaining
# $$
# \operatorname{Sub}\!\left(S_3\right) =
# \left\{
#   \mathbf{1},\;
#   \mathbb{Z}_2^{(1)},\; \mathbb{Z}_2^{(2)},\; \mathbb{Z}_2^{(3)},\;
#   \mathbb{Z}_3,\;
#   S_3
# \right\} \, , \tag{3}
# $$
# while `generate_subgroup(generators, quiver)` builds individual subgroups
# from disjoint cycle tuples or node-permutation dictionaries.

# %%
sgs_e6 = q_e6.get_subgroups()
z3_from_cycles = generate_subgroup([[(0, 4, 6), (1, 3, 5)]], q_e6)
z3_dict = {0: 4, 4: 6, 6: 0, 1: 3, 3: 5, 5: 1, 2: 2}
z3_from_dict = generate_subgroup([z3_dict], q_e6)

print(sgs_e6.summary())
print(
    "Subgroups by order       :",
    {k: len(v) for k, v in sgs_e6.by_order.items()},
)
print(
    "Subgroup lattice parity  :",
    sgs_e6 == q_e6.subgroups == find_all_subgroups(sym_e6, q_e6),
)
print(
    "Z3 cycle/dict/lookup ok  :",
    z3_from_cycles == z3_from_dict == sgs_e6["Z3"] == sgs_e6[4],
)
sgs_e6  # noqa: B018

# %% [markdown]
# ## 3. Four Wreathed Hilbert-Series Entry Points and Warning Control
#
# We can compute wreathed Coulomb and Higgs branch series through
# `q.wreathed_hs(subgroup, branch=...)`, by setting `wreathed=True` on
# `q.coulomb_hs` or `q.higgs_hs`, or through `hilbert_series(q,
# branch="wreathed_...")` and its branch-specific counterparts.
#
# Each interface accepts the subgroup argument as a `SymmetryGroup` object, a
# group label in `("Z2", "S3", "full")`, a list of disjoint cycles, or a node-
# permutation dictionary. Whenever the requested $\mathrm{U}(1)$ decoupling
# node is moved by $\Gamma$, the routine switches to the central fixed
# cut-vertex and issues an `MqtoolsWarning`, which one can silence with
# `warn=False` or `mute_warnings()`.

# %%
q_a3 = Quiver("1 - 2([2]) - 1")
sg_z2 = q_a3.get_subgroups()[1]

hs_1a = q_a3.wreathed_hs(sg_z2, branch="coulomb", order=4)
hs_1b = q_a3.wreathed_hs(order=4, subgroup="Z2", branch="coulomb")
hs_2a = q_a3.coulomb_hs(order=4, wreathed=True, subgroup=[[(0, 2)]])
hs_2b = q_a3.coulomb_hs(order=4, subgroup={0: 2, 2: 0, 1: 1, 3: 3})
hs_3a = hilbert_series(q_a3, branch="wreathed_coulomb", subgroup="Z2", order=4)
hs_4a = hilbert_series_coulomb_branch_wreathed(q_a3, subgroup="Z2", order=4)
hs_4b = hilbert_series_coulomb_branch(
    q_a3, order=4, wreathed=True, subgroup="Z2"
)

hb_1 = q_a3.wreathed_hs(sg_z2, branch="higgs", order=4)
hb_2 = q_a3.higgs_hs(order=4, wreathed=True, subgroup="Z2")
hb_3 = hilbert_series(q_a3, branch="wreathed_higgs", subgroup=sg_z2, order=4)
hb_4 = hilbert_series_higgs_branch_wreathed(q_a3, subgroup="Z2", order=4)
hb_5 = hilbert_series_higgs_branch(q_a3, order=4, wreathed=True, subgroup="Z2")
cb_both, hb_both = q_a3.wreathed_hs(sg_z2, branch="both", order=4)

hs_muted = q_a3.wreathed_hs(
    "Z2", branch="coulomb", decoupling_node=0, order=2, warn=False
)
with mute_warnings():
    hs_muted_ctx = q_a3.wreathed_hs(
        "Z2", branch="coulomb", decoupling_node=0, order=2
    )

print(
    "CB entry-point parity :",
    hs_1a == hs_1b == hs_2a == hs_2b == hs_3a == hs_4a == hs_4b == cb_both,
)
print(
    "HB entry-point parity :", hb_1 == hb_2 == hb_3 == hb_4 == hb_5 == hb_both
)
print("Muted fallback parity :", hs_muted == hs_muted_ctx)
q_a3.plot(label="index", figsize=(5.0, 3.0), node_size=440, font_size=8)
hs_1a  # noqa: B018

# %% [markdown]
# ## 4. Twisted Monopole Sectors on Affine $E_6^{(1)}$
#
# On the Coulomb branch, each element $\gamma \in \Gamma$ partitions $V_G$ into
# disjoint cycles $c = (v_1, \dots, v_{L_c})$ of length $L_c = |c|$, and a
# magnetic flux $\mathbf{m} = \{\mathbf{m}_v\}$ contributes to the
# $\gamma$-twisted sector whenever $\mathbf{m}_{v_1} = \dots =
# \mathbf{m}_{v_{L_c}} \equiv \mathbf{m}_c$ on every cycle $c$. Each cycle
# rescales its Casimir prefactor by $t \mapsto t^{L_c}$ with chiral-ring
# magnetic trace parity $w_{\text{eff}}(\gamma, c) \in \{0, 1\}$ (reducing to
# $\delta_{L_c, 2}\, w_{\text{cut}}(c) \bmod 2$ on star quivers and
# involutions; see Section 11 for cyclic quivers), so that
# $$
# \mathrm{HS}\!\left[\mathcal{C}(\mathcal{Q}) / \Gamma\right](t, \mathbf{z}) =
# \frac{1}{|\Gamma|} \sum_{\gamma \in \Gamma}
# \sum_{\mathbf{m} \in \Gamma_{\text{GNO}}^\gamma / \mathcal{W}^\gamma}
# t^{\Delta(\mathbf{m})}
# \prod_{c \in \mathcal{O}_V(\gamma)}
# (-1)^{w_{\text{eff}}(\gamma, c)\sum_a m_{c,a}}\,
# z_{\min(c)}^{L_c \sum_a m_{c,a}}\,
# P_{G_c}(\mathbf{m}_c; t^{L_c}) \, . \tag{4}
# $$
# Wreathing $\overline{\mathcal{O}}_{\min}(E_6) = \mathcal{C}(E_6^{(1)})$ by
# the subgroups `"1"`, `"S2"`, `"Z3"`, and `"S3"` reduces the spin-$1$
# moment-map generators from $78 = \dim \mathfrak{e}_6$ to
# $52 = \dim \mathfrak{f}_4$, $30$, and $28 = \dim \mathfrak{so}(8)$. Higher-
# spin singlets distinguish discrete wreathing from non-simply-laced quiver
# folding ([arXiv:2005.05273](https://arxiv.org/abs/2005.05273), Table 1; see
# Tutorial 16 for node-internal `discrete_gauging`).

# %%
hs_e6_s3 = None
for grp_name in ["1", "S2", "Z3", "S3"]:
    hs_cb = q_e6.wreathed_hs(grp_name, branch="coulomb", order=4)
    if grp_name == "S3":
        hs_e6_s3 = hs_cb
    print(f"Gamma = {grp_name:2s} | HS = {hs_cb} | PL = {hs_cb.pl()}")

z2_lists = [
    q_e6.wreathed_hs(sg, branch="coulomb", order=3).to_list()
    for sg in sgs_e6.by_name["Z2"]
]
print(
    f"All 3 conjugate Z2 subgroups agree : "
    f"{z2_lists[0] == z2_lists[1] == z2_lists[2]}"
)
hs_e6_s3  # noqa: B018

# %% [markdown]
# ## 5. Non-Conjugate Subgroups of Equal Order on Affine $D_4^{(1)}$
#
# Let us now consider affine $D_4^{(1)}$, which joins four outer
# $\mathfrak{u}(1)$ leaves ($0, 1, 3, 4$) to a central $\mathfrak{u}(2)_2$ node
# and therefore has automorphism group
# $\operatorname{Aut}(\mathcal{Q}_{\hat{D}_4}) \cong S_4$ of order $24$, with
# $30$ subgroups in $11$ conjugacy classes. Non-conjugate subgroups of the same
# order act with different cycle structures on the four leaves and lead to
# inequivalent Coulomb branch chiral rings, namely
# $$
# \text{Order } 2: \;\;
# \langle (0, 1) \rangle \not\sim \langle (0, 1)(3, 4) \rangle \, ,
# \qquad
# \text{Order } 4: \;\;
# \mathbb{Z}_4 \not\sim V_4^{\text{normal}} \not\sim V_4^{\text{non-normal}}
# \, , \tag{5}
# $$
# which are labeled `("S2", "double_transposition")` at order $2$ and
# `("Z4", "normal_klein", "non_normal_klein")` at order $4$ in `mqtools`.

# %%
q_d4 = affine_dynkin_quiver("D4")
sgs_d4 = q_d4.get_subgroups()
print(
    f"D4^(1) Aut={q_d4.symmetries.name} "
    f"(order={q_d4.symmetries.order}, {len(sgs_d4)} subgroups)"
)

d4_classes = [
    "1",
    "S2",
    "double_transposition",
    "Z3",
    "Z4",
    "normal_klein",
    "non_normal_klein",
    "S3",
    "D4",
    "A4",
    "S4",
]
for grp_name in d4_classes:
    hs_d4 = q_d4.wreathed_hs(grp_name, branch="coulomb", order=3)
    print(
        f"  {grp_name:<20} | HS={hs_d4.to_list()} | PL={hs_d4.pl().to_list()}"
    )

q_d4.plot(label="index", figsize=(5.0, 3.4), node_size=420, font_size=8)
sgs_d4  # noqa: B018

# %% [markdown]
# ## 6. Orbit-Folded Topological Fugacities and Global Symmetry Folding
#
# When `refined=True`, the wreathed Coulomb calculation keeps topological
# fugacities inside each twisted sector and identifies them along global
# $\Gamma$-orbits subject to overall $\mathfrak{u}(1)$ decoupling, so that
# $$
# z_u \longmapsto z_{\min(\mathcal{O}_\Gamma(u))} \, , \qquad
# \prod_{\mathcal{O} \in V_G / \Gamma} z_{\mathcal{O}}^{R_{\mathcal{O}}} = 1
# \, , \qquad
# R_{\mathcal{O}} = \sum_{u \in \mathcal{O}} r_u \, . \tag{6}
# $$
# On affine $D_4^{(1)}$, `.identify_algebra()` on the refined wreathed series
# recovers the triality folding chain $D_4 \to B_3 \to G_2$ over the subgroups
# `("1", "S2", "Z3", "S3")`.

# %%
alg_info = None
for grp_name in ["1", "S2", "Z3", "S3"]:
    hs_ref = q_d4.wreathed_hs(grp_name, branch="coulomb", order=2, refined=True)
    alg_info = hs_ref.identify_algebra()
    unref = hs_ref.unrefine().to_list()
    print(
        f"Gamma = {grp_name:2s} | fugs={[str(s) for s in hs_ref.fugacities]} | "
        f"algebra={alg_info.algebra} (dim={unref[1]}, coeffs={unref})"
    )

alg_info  # noqa: B018

# %% [markdown]
# ## 7. Wreathing Framed Unitary and Orthosymplectic Star Quivers
#
# Discrete wreathing also applies to framed unitary quivers, where no overall
# $\mathfrak{u}(1)$ factor decouples, as well as to orthosymplectic
# $\mathfrak{so}/\mathfrak{usp}$ star quivers that sum over integer and
# half-integer GNO magnetic sectors. In particular, $\mathbb{Z}_2$ leg
# exchange acts on the framed $A_3$ quiver and on the orthosymplectic $E_6$
# star quiver as follows:
# $$
# \mathcal{C}\!\left(1 - 2([2]) - 1\right): \;\;
# \mathfrak{su}(4) \;\xrightarrow{\;\mathbb{Z}_2\;}\; \mathfrak{usp}(4) \, ,
# \qquad
# \mathcal{C}\!\left(\mathcal{Q}_{E_6}^{\text{OS}}\right): \;\;
# 78 t \;\xrightarrow{\;\mathbb{Z}_2\;}\; 46 t \, . \tag{7}
# $$

# %%
q_framed_a3 = Quiver("1 - 2([2]) - 1")
hs_fa3_id = q_framed_a3.wreathed_hs(
    "1", branch="coulomb", order=3, refined=True
)
hs_fa3_z2 = q_framed_a3.wreathed_hs(
    "Z2", branch="coulomb", order=3, refined=True
)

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

fa3_id_alg = hs_fa3_id.identify_algebra().algebra
fa3_z2_alg = hs_fa3_z2.identify_algebra().algebra
print(
    f"Framed A3 [1 -> Z2] : {fa3_id_alg} ({hs_fa3_id.unrefine().to_list()}) "
    f"-> {fa3_z2_alg} ({hs_fa3_z2.unrefine().to_list()})"
)
print(f"OS E6 star [1]      : {hs_os_id} | PL={hs_os_id.pl()}")
print(f"OS E6 star [Z2]     : {hs_os_z2} | PL={hs_os_z2.pl()}")

plot_quivers(
    {
        "Framed A3 (Z2: A3 -> B2)": q_framed_a3,
        "Orthosymplectic E6 Star": q_e6_os,
    },
    label=["index", "algebra"],
    node_size=320,
    title="Section 7: Framed Unitary and Orthosymplectic Wreathed Quivers",
)
q_e6_os  # noqa: B018

# %% [markdown]
# ## 8. Cycle-Holonomy Molien--Weyl Integration on Affine $E_6^{(1)}$
#
# We now turn to the Higgs branch, where wreathing averages the
# $\gamma$-twisted Molien--Weyl contour integrals over the diagonal fixed
# subgroup $G^\gamma$. Each gauge cycle $c$ of length $L_c$ rescales the
# $\mathcal{F}$-term determinant to $t^{L_c}$ and each half-hypermultiplet
# edge orbit $\mathcal{O}$ to $t^{L_{\mathcal{O}}/2}$, giving
# $$
# \mathrm{HS}\!\left[\mathcal{H}(\mathcal{Q}) / \Gamma\right](t; \mathbf{f}) =
# \frac{1}{|\Gamma|} \sum_{\gamma \in \Gamma}
# \oint_{T_{G^\gamma}} \mathrm{d}\mu_{G^\gamma}(\mathbf{x})\,
# \frac{\det_{\mathfrak{g}_{\mathbb{C}}}\!\left(1 - t\, P(\gamma)\,
# \rho_{\text{adj}}(\mathbf{x})\right)}
# {\det_{\mathcal{R}_{\text{hyper}}}\!\left(1 - t^{1/2}\, P(\gamma)\,
# \rho_{\text{hyper}}(\mathbf{x}, \mathbf{f})\right)} \, . \tag{8}
# $$
# For affine $E_6^{(1)}$, the unwreathed Higgs branch
# $\mathcal{H}(\mathcal{Q}_{\hat{E}_6}) = \mathbb{C}^2 / \mathrm{BT}$ is
# invariant under even `"Z3"` leg permutations, whereas `"Z2"` and `"S3"`
# quotient $\mathbb{C}^2 / \mathrm{BT}$ further to the binary octahedral
# singularity $\mathbb{C}^2 / \mathrm{BO} = \mathbb{C}^2 / \hat{E}_7$.

# %%
hs_e6_hb_last = None
for grp_name in ["1", "Z3", "Z2", "S3"]:
    hs_hb = q_e6.wreathed_hs(grp_name, branch="higgs", order=6)
    hs_e6_hb_last = hs_hb
    print(f"Gamma = {grp_name:2s} | HS = {hs_hb} | PL = {hs_hb.pl()}")

hs_e6_hb_last  # noqa: B018

# %% [markdown]
# ## 9. Outer Automorphism Quotients on the Affine $D_4^{(1)}$ Higgs Branch
#
# The unwreathed Higgs branch of affine $D_4^{(1)}$ is the quaternion Kleinian
# singularity $\mathbb{C}^2 / \mathrm{BD}_2$ (with $\mathrm{BD}_2 \cong Q_8
# \subset \mathrm{SU}(2)$), whose rational Hilbert series and plethystic
# logarithm read
# $$
# \mathrm{HS}\!\left[\mathbb{C}^2 / \mathrm{BD}_2\right](t) =
# \frac{1 - t^6}{(1 - t^2)^2\,(1 - t^3)}
# = 1 + 2 t^2 + t^3 + 3 t^4 + \mathcal{O}(t^5) \, , \qquad
# \mathrm{PL} = 2 t^2 + t^3 - t^6 \, . \tag{9}
# $$
# Since $\operatorname{Out}(Q_8) \cong S_3 \cong S_4 / V_4$, both
# `"normal_klein"` and its `"double_transposition"` subgroups leave
# $\mathbb{C}^2 / \mathrm{BD}_2$ invariant, whereas `"S2"`, `"Z3"`, and
# `("S3", "S4")` project onto $\mathbb{C}^2 / \mathrm{BD}_4$,
# $\mathbb{C}^2 / \mathrm{BT}$, and $\mathbb{C}^2 / \mathrm{BO}$, respectively.

# %%
hs_d4_hb_last = None
for grp_name in [
    "1",
    "double_transposition",
    "normal_klein",
    "S2",
    "Z3",
    "S3",
    "S4",
]:
    hs_hb = q_d4.wreathed_hs(grp_name, branch="higgs", order=4)
    hs_d4_hb_last = hs_hb
    print(f"Gamma = {grp_name:<20} | HS = {str(hs_hb):<28} | PL = {hs_hb.pl()}")

hs_d4_hb_last  # noqa: B018

# %% [markdown]
# ## 10. Flavor Fugacity Orbit Folding on Symmetric Framed Quivers
#
# When $\Gamma$ permutes flavor nodes on a framed quiver, computing the
# wreathed Higgs branch with `refined=True` identifies flavor fugacities along
# $\Gamma$-orbits while keeping fixed flavor nodes independent. Let us check
# this on the reflection-symmetric quiver
# $$
# \mathcal{Q}_{\text{sym}}: \qquad
# [2]_0 - \mathfrak{u}(1)_1 - \mathfrak{u}(2)_2([2]_5) - \mathfrak{u}(1)_3 -
# [2]_4 \, , \tag{10}
# $$
# where $\mathbb{Z}_2$ wreathing folds the outer flavor pair $(0, 4)$ onto
# `(yf0_1, xf0)` together with the fixed central flavor `(yf5_1, xf5)`,
# reducing the unrefined half-integer graded coefficients from
# `[1, 0, 11, 16, 75]` to `[1, 0, 7, 8, 41]`.

# %%
q_sym_framed = Quiver("[2] - 1 - 2([2]) - 1 - [2]")
hs_sym_id_ref = q_sym_framed.wreathed_hs(
    "1", branch="higgs", order=2, refined=True
)
hs_sym_z2_ref = q_sym_framed.wreathed_hs(
    "Z2", branch="higgs", order=2, refined=True
)
cb_fa3_z2, hb_fa3_z2 = q_framed_a3.wreathed_hs("Z2", branch="both", order=4)

print(
    f"Gamma=1  fugs={[str(s) for s in hs_sym_id_ref.fugacities]} | "
    f"unref={hs_sym_id_ref.unrefine().to_list()}"
)
print(
    f"Gamma=Z2 fugs={[str(s) for s in hs_sym_z2_ref.fugacities]} | "
    f"unref={hs_sym_z2_ref.unrefine().to_list()}"
)
print(f"Framed A3 branch='both' [Z2] : CB={cb_fa3_z2} | HB={hb_fa3_z2}")

q_sym_framed.plot(label="index", figsize=(6.0, 2.7), node_size=430, font_size=8)
hs_sym_z2_ref  # noqa: B018

# %% [markdown]
# ## 11. Edge-Cutting Necklaces, Chiral-Ring Lifts, and Wreathing Anomalies
#
# On cyclic quivers without a $\Gamma$-fixed long node, `mqtools` decouples an
# admissible primitive $\gamma$-cycle in each twisted sector and solves the
# abelianized Bullimore--Dimofte--Gaiotto $2$-cocycle $[\delta s_0] \in
# H^2(\Gamma, \operatorname{Hom}(\Lambda_{\text{top}}, \mathbb{Z}_2))$ over
# $\mathbb{F}_2$ ([arXiv:2609.20917](https://arxiv.org/abs/2609.20917),
# Section 2.5 and Appendix A). On affine $\widetilde{A}_n$ necklaces,
# $[\delta s_0] = 0$ holds for every $\Gamma \subseteq D_{n+1}$, distinguishing
# the node-fixing symplectic ($B_2$), edge-cutting orthogonal ($A_1 \oplus
# A_1$), and half-turn inner ($A_1 \oplus A_1 \oplus \mathfrak{u}(1)$)
# involutions of $\widetilde{A}_3$.
#
# On unit-multiplicity even complete graphs $K_{2m}^{(1)}$ ($m \ge 2$), by
# contrast, the odd vertex degree $2m - 1$ assigns half-integer spin to the
# fundamental monopoles $u_i$ through
# $$
# \prod_{i=0}^{2m-1} u_i = \prod_{0 \le i < j < 2m} (\varphi_i - \varphi_j)
# \, , \tag{11}
# $$
# so that subgroups with $[\delta s_0] \neq 0$ (such as $\mathbb{Z}_4$ on
# $K_4^{(1)}$) raise a `ValueError`. By contrast, `"normal_klein"` on
# $K_4^{(1)}$ and all subgroups on odd-order $K_5^{(1)}$ remain anomaly-free.

# %%
q_a2_aff = affine_dynkin_quiver("A2")
hs_a2_s3 = q_a2_aff.wreathed_hs("S3", order=4, double_charge=True)
print(f"A2^(1) / S3 : HS = {hs_a2_s3} | PL = {hs_a2_s3.pl()}")

q_a3_aff = affine_dynkin_quiver("A3")
a3_z2_algebras = []
for tag, gens in [
    ("node-fixing (1 3)", [[(1, 3)]]),
    ("edge-cutting (0 1)(2 3)", [[(0, 1), (2, 3)]]),
    ("half-turn (0 2)(1 3)", [[(0, 2), (1, 3)]]),
]:
    hs_z2_a3 = q_a3_aff.wreathed_hs(
        generators=gens, order=2, refined=True, double_charge=True
    )
    alg_name = hs_z2_a3.identify_algebra().algebra
    a3_z2_algebras.append(alg_name)
    print(f"A3^(1) {tag:23s}: {alg_name:12s} | {hs_z2_a3.unrefine()}")

q_k4 = Quiver([1] * 4, [(i, j, 1) for i in range(4) for j in range(i + 1, 4)])
hs_k4_v4 = q_k4.wreathed_hs("normal_klein", order=3, double_charge=True)
k4_z4_anomalous = False
try:
    q_k4.wreathed_hs("Z4", order=2, double_charge=True)
except ValueError as exc:
    k4_z4_anomalous = "Discrete wreathing anomaly" in str(exc)
    print(f"K4^(1) / V4 : {hs_k4_v4} | Z4 anomalous = {k4_z4_anomalous}")

q_k5 = Quiver([1] * 5, [(i, j, 1) for i in range(5) for j in range(i + 1, 5)])
hs_k5_s5 = q_k5.wreathed_hs(q_k5.symmetries, order=4, double_charge=True)
print(f"K5^(1) / S5 : {hs_k5_s5}")
plot_quivers(
    {"Affine A3^(1) Necklace": q_a3_aff, "Complete Graph K_4^(1)": q_k4},
    label="index",
    node_size=360,
    title="Section 11: Necklace and Complete-Graph Wreathed Quivers",
)
hs_k5_s5  # noqa: B018
