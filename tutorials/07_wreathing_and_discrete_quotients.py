"""Tutorial 07: Wreathing and discrete quotients."""

# %% [markdown]
# # Tutorial 07: Wreathing and Discrete Quotients
#
# We now study discrete wreathing of quivers on 3d $\mathcal{N}=4$ moduli
# spaces. Whenever a quiver $\mathcal{Q}$ admits non-trivial automorphisms in
# $\operatorname{Aut}(\mathcal{Q})$, gauging a subgroup
# $\Gamma \subseteq \operatorname{Aut}(\mathcal{Q})$ replaces $\prod_v G_v$ by
# the semidirect product $(\prod_v G_v) \rtimes \Gamma$
# ([arXiv:2005.05273](https://arxiv.org/abs/2005.05273);
# [arXiv:2105.08755](https://arxiv.org/abs/2105.08755)).
#
# ## 1. Graph Automorphisms of Symmetric Star Quivers
#
# Wreathing projects the Coulomb or Higgs branch chiral ring onto
# $\Gamma$-invariant operators by averaging over all $\gamma$-twisted sectors
# $\gamma \in \Gamma$,
# $$
# \mathrm{HS}\!\left[\mathcal{M}(\mathcal{Q}) / \Gamma\right](t) =
# \frac{1}{|\Gamma|} \sum_{\gamma \in \Gamma}
# \mathrm{HS}^{(\gamma)}\!\left[\mathcal{M}(\mathcal{Q})\right](t) \, . \tag{1}
# $$
# Let us first inspect the star quiver of affine $E_6^{(1)}$,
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
# where every automorphism fixes the central $\mathfrak{u}(3)_2$ node while
# permuting the three outer rank-$(2, 1)$ legs among themselves. These leg
# permutations generate the symmetric group $S_3$ of order $6$ around the
# central vertex. Both `q_e6.symmetries` and `get_symmetries(q_e6)` return this
# automorphism group as a `SymmetryGroup` instance.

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
# The method `q_e6.get_subgroups()` enumerates all subgroups
# $\Gamma \subseteq \operatorname{Aut}(\mathcal{Q})$ ordered by cardinality,
# $$
# \operatorname{Sub}\!\left(S_3\right) =
# \left\{
#   \mathbf{1},\;
#   \mathbb{Z}_2^{(1)},\; \mathbb{Z}_2^{(2)},\; \mathbb{Z}_2^{(3)},\;
#   \mathbb{Z}_3,\;
#   S_3
# \right\} \, , \tag{3}
# $$
# while `generate_subgroup` builds a subgroup from disjoint cycles or
# dictionaries of node permutations.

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
# We can compute wreathed Hilbert series through four equivalent entry points.
# Specifically, `q.wreathed_hs(subgroup, branch=...)` gives the same polynomial
# expansion as enabling the wreathed flag on the Coulomb or Higgs branch
# methods (or invoking the functions imported from the package root). Here, the
# subgroup argument accepts a `SymmetryGroup` object or a string label from the
# subgroup catalog. One may equally pass lists of disjoint cycles or
# dictionaries of node permutations, and whenever a non-trivial element of
# $\Gamma$ moves the $\mathrm{U}(1)$ decoupling vertex, the solver shifts
# decoupling to the fixed cut-vertex at the center while issuing an
# `MqtoolsWarning`. We silence that warning when needed with `mute_warnings()`.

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
# On the Coulomb branch, each automorphism $\gamma \in \Gamma$ partitions the
# gauge vertices $V_G$ into disjoint cycles $c = (v_1, \dots, v_{L_c})$ of
# length $L_c = |c|$ with representative $u_c = \min(c)$. Along each cycle, the
# magnetic flux is constant,
# $\mathbf{m}_{v_1} = \dots = \mathbf{m}_{v_{L_c}} \equiv \mathbf{m}_c$.
# Writing $\widetilde{P}_{G_u}(\mathbf{m}_u; t)$ for the Casimir prefactor of
# node $u$ before $\mathrm{U}(1)$ decoupling, each cycle substitutes
# $t \mapsto t^{L_c}$, while on connected unframed quivers of unitary nodes
# ($\delta_{\text{dec}} = 1$) the $\gamma$-invariant diagonal
# $\mathrm{U}(1)_{\text{diag}}$ supplies $(1 - t)$ outside the cycle product on
# the quotient lattice
# $\Lambda_m = (\bigoplus_u \mathbb{Z}^{r_u})/\mathbb{Z}\mathbf{1}$ (with
# $\delta_{\text{dec}} = 0$ on framed or non-unitary quivers). Including the
# monopole parity $\epsilon_\gamma(\mathbf{m}) =$
# $\prod_c (-1)^{w_{\text{eff}}(\gamma, c)\sum_a m_{c,a}}$ summed over unitary
# cycles ($\epsilon_\gamma(\mathbf{m}) = 1$ on star quivers without odd edges
# reversed by $\Gamma$; see Section 11 for cyclic graphs), the wreathed
# monopole formula reads
# $$
# \mathrm{HS}\!\left[\mathcal{C}(\mathcal{Q}) / \Gamma\right]
# (t, \mathbf{z}_\Gamma) =
# \frac{(1 - t)^{\delta_{\text{dec}}}}{|\Gamma|} \sum_{\gamma \in \Gamma}
# \sum_{[\mathbf{m}] \in \Lambda_m^\gamma / \mathcal{W}_G^\gamma}
# \epsilon_\gamma(\mathbf{m})\,
# \mathbf{z}_\Gamma^{\,\mathbf{J}(\mathbf{m})}\,
# t^{\Delta(\mathbf{m})}
# \prod_{c \in \mathcal{O}_V(\gamma)}
# \widetilde{P}_{G_{u_c}}(\mathbf{m}_c; t^{L_c}) \, . \tag{4}
# $$
# Let us compute (4) for the subgroups of $\operatorname{Aut}(E_6^{(1)})$.
# Quotienting the closure of the minimal nilpotent orbit
# $\overline{\mathcal{O}}_{\min}(E_6)$ by a transposition subgroup $S_2$
# projects the $78$ spin-$1$ moment maps of $\mathfrak{e}_6$ down to
# $52 = \dim \mathfrak{f}_4$, whereas the cyclic subgroup $\mathbb{Z}_3$ and
# the full symmetric group $S_3$ leave $30$ and $28 = \dim \mathfrak{so}(8)$
# generators, respectively
# ([arXiv:2609.20917](https://arxiv.org/abs/2609.20917), Section 3.8).
# Preserving $\dim_{\mathbb{H}}\mathcal{M}_C = 11$ (with quadratic relation
# $-t^2$, versus $352$ Joseph relations on folded $F_4^{(1)}$ of
# $\dim_{\mathbb{H}}\mathcal{M}_C = 8$) distinguishes discrete wreathing from
# non-simply-laced quiver folding
# ([arXiv:2005.05273](https://arxiv.org/abs/2005.05273), Figures 3 and 4).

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
# Affine $D_4^{(1)}$ attaches four $\mathfrak{u}(1)$ leaves ($0, 1, 3, 4$) to a
# central $\mathfrak{u}(2)_2$ node. Therefore, its automorphism group $S_4$ of
# order $24$ contains $30$ subgroups split into $11$ conjugacy classes. Because
# non-conjugate subgroups of equal order act with distinct leaf-cycle
# partitions, they lead to inequivalent Coulomb branch chiral rings,
# $$
# \text{Order } 2: \;\;
# \langle (0, 1) \rangle \not\sim \langle (0, 1)(3, 4) \rangle \, ,
# \qquad
# \text{Order } 4: \;\;
# \mathbb{Z}_4 \not\sim V_4^{\text{normal}} \not\sim V_4^{\text{non-normal}}
# \, , \tag{5}
# $$
# which `mqtools` separates at order $2$ and order $4$ by cycle-structure
# labels.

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
# When `refined=True`, folding topological fugacities along $\Gamma$-orbits on
# $D_4^{(1)}$ recovers the triality chain $D_4 \to B_3 \to G_2$ subject to
# $$
# z_u \longmapsto z_{\min(\mathcal{O}_\Gamma(u))} \, , \qquad
# \prod_{\mathcal{O} \in V_G / \Gamma} z_{\mathcal{O}}^{R_{\mathcal{O}}} = 1
# \, , \qquad
# R_{\mathcal{O}} = \sum_{u \in \mathcal{O}} r_u \, . \tag{6}
# $$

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
# Wreathing applies in the same way to framed unitary quivers (with no
# decoupled $\mathfrak{u}(1)$) and to orthosymplectic star quivers, where
# $\mathbb{Z}_2$ leg exchange acts as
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
# We now turn to discrete wreathing on the Higgs branch of symmetric quivers.
# In each $\gamma$-twisted sector, integrating over the fixed torus
# $T_{G^\gamma}$ rescales gauge cycles of length $L_c$ to $t^{L_c}$ and
# half-hypermultiplet edge orbits $\mathcal{O}$ to $t^{L_{\mathcal{O}}/2}$,
# giving
# $$
# \mathrm{HS}\!\left[\mathcal{H}(\mathcal{Q}) / \Gamma\right](t; \mathbf{f}) =
# \frac{1}{|\Gamma|} \sum_{\gamma \in \Gamma}
# \oint_{T_{G^\gamma}} \mathrm{d}\mu_{G^\gamma}(\mathbf{x})\,
# \frac{\det_{\mathfrak{g}_{\mathbb{C}}}\!\left(1 - t\, P(\gamma)\,
# \rho_{\text{adj}}(\mathbf{x})\right)}
# {\det_{\mathcal{R}_{\text{hyper}}}\!\left(1 - t^{1/2}\, P(\gamma)\,
# \rho_{\text{hyper}}(\mathbf{x}, \mathbf{f})\right)} \, . \tag{8}
# $$
# The unwreathed Higgs branch of $E_6^{(1)}$ is the Kleinian surface
# $\mathbb{C}^2 / \mathrm{BT}$ of binary tetrahedral type. Even $\mathbb{Z}_3$
# leg permutations leave $\mathbb{C}^2 / \mathrm{BT}$ invariant, whereas
# $\mathbb{Z}_2$ and $S_3$ quotient it further to $\mathbb{C}^2 / \mathrm{BO}$.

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
# The unwreathed Higgs branch of affine $D_4^{(1)}$ is the Kleinian singularity
# $\mathbb{C}^2 / \mathrm{BD}_2$
# ($\mathrm{BD}_2 \cong Q_8 \subset \mathrm{SU}(2)$), with
# $$
# \mathrm{HS}\!\left[\mathbb{C}^2 / \mathrm{BD}_2\right](t) =
# \frac{1 - t^6}{(1 - t^2)^2\,(1 - t^3)}
# = 1 + 2 t^2 + t^3 + 3 t^4 + \mathcal{O}(t^5) \, , \qquad
# \mathrm{PL} = 2 t^2 + t^3 - t^6 \, . \tag{9}
# $$
#
# Since $\operatorname{Out}(Q_8) \cong S_3 \cong S_4 / V_4$, the normal Klein
# subgroup $V_4$ and its double transpositions act trivially on (9). Single
# transpositions `"S2"` instead quotient $\mathbb{C}^2 / \mathrm{BD}_2$ to
# $\mathbb{C}^2 / \mathrm{BD}_4$. Finally, `"Z3"` produces
# $\mathbb{C}^2 / \mathrm{BT}$, while both `"S3"` and `"S4"` project onto
# $\mathbb{C}^2 / \mathrm{BO}$.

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
# We can also track flavor fugacities on framed quivers under wreathing. On the
# reflection-symmetric quiver
# $$
# \mathcal{Q}_{\text{sym}}: \qquad
# [2]_0 - \mathfrak{u}(1)_1 - \mathfrak{u}(2)_2([2]_5) - \mathfrak{u}(1)_3 -
# [2]_4 \, , \tag{10}
# $$
# setting `refined=True` under $\mathbb{Z}_2$ wreathing identifies the outer
# flavor pair $(0, 4)$ while keeping the central flavor node $5$ independent.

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
# On cyclic or multi-edge quivers of unitary nodes where $\Gamma$ reverses
# edges of odd multiplicity, adopting a $\Gamma$-equivariant orientation on
# non-self-reversing orbits of odd edges isolates the self-reversing edges
# $E_{\text{sr}}$ (oriented with $a < b$) of odd multiplicity. In the
# abelianized
# Bullimore--Dimofte--Gaiotto chiral ring
# ([arXiv:1503.04817](https://arxiv.org/abs/1503.04817)), bare monopoles
# acquire the inversion phase $S_0(\gamma, \mathbf{m}) =$
# $\sum_{(a,b) \in E_{\text{sr}},\, \gamma(a) > \gamma(b)}$
# $\sum_{p,q} [m_{b,q} - m_{a,p}]_+ \pmod{2}$, whose coboundary collapses to a
# linear functional of the topological charge defining $[\delta s_0] \in$
# $H^2(\Gamma, \operatorname{Hom}(\Lambda_{\text{top}}, \mathbb{F}_2))$.
# This construction extends to arbitrary $\Gamma$ the $\mathbb{Z}_2$
# edge-cutting sign $(-1)^{\sum_i m_i}$
# ([arXiv:2609.20917](https://arxiv.org/abs/2609.20917), Section 2.5). When
# $[\delta s_0] = 0$, solving $\chi_a(\gamma_1\gamma_2) +$
# $\chi_{\gamma_2(a)}(\gamma_1) + \chi_a(\gamma_2) \equiv$
# $(\delta s_0)_a(\gamma_1, \gamma_2) \pmod{2}$ with
# $\sum_a r_a \chi_a(\gamma) \equiv 0 \pmod{2}$ over $\mathbb{F}_2$ (an $H^1$
# torsor) telescopes on $\gamma$-invariant fluxes to
# $w_{\text{eff}}(\gamma, c) \equiv \sum_{u \in c} \chi_u(\gamma) +$
# $N_{\text{intra}}(\gamma, c)(r_c + 1) +$
# $\sum_{c' \neq c} K_{cc'}(\gamma) r_{c'} \pmod{2}$, satisfying
# $\sum_c r_c w_{\text{eff}}(\gamma, c) \equiv 0 \pmod{2}$. This cocycle
# vanishes for every dihedral subgroup on $\widetilde{A}_n$ necklaces: on
# $\widetilde{A}_3$, node-fixing and edge-cutting $\mathbb{Z}_2$ reflections
# fold $A_3$ to $B_2$ and $A_1 \oplus A_1$, whereas a half-turn rotation gives
# $A_1 \oplus A_1 \oplus \mathfrak{u}(1)$. On complete-graph quivers
# $K_N^{(k)}/\mathrm{U}(1)$ ($N \ge 2$, $k \ge 1$), single-spike monopoles
# $u_a^+ = v_{[\mathbf{e}_a]}$ satisfy
# $$
# \prod_{a=1}^{N} u_a^+ = \prod_{1 \le a < b \le N} (\varphi_a - \varphi_b)^k
# \, , \tag{11}
# $$
# so $[\delta s_0] = 0$ holds for all $\Gamma \subseteq S_N$ when $k$ is even
# or $N$ is odd, and for even $N = 2m$ with odd $k$ if and only if
# $\Gamma \hookrightarrow S_{2m}$ lifts to
# $(\{\pm 1\}^{2m} \rtimes S_{2m}) \cap \mathrm{SO}(2m)$ (for
# $N \in \{2, 4, 6\}$, i.e., $\Gamma \subseteq A_{2m}$ or $\Gamma$ has a vertex
# orbit of odd size; see the forthcoming study of Class $\mathcal{S}$
# permutation orbifolds). Wreathing $K_4^{(1)}$ by $\mathbb{Z}_4$ therefore
# raises a `ValueError`. By contrast, `"normal_klein"` on $K_4^{(1)}$ and all
# subgroups on odd-order $K_5^{(1)}$ remain unobstructed.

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
