"""Tutorial 07: Wreathing and discrete quotients."""

# %% [markdown]
# # Tutorial 07: Wreathing and Discrete Quotients
#
# When a 3d $\mathcal{N}=4$ quiver $\mathcal{Q}$ admits diagram automorphisms
# $\operatorname{Aut}(\mathcal{Q})$ permuting vertices of the same group, rank,
# and edge multiplicities, gauging a subgroup
# $\Gamma \subseteq \operatorname{Aut}(\mathcal{Q})$ defines the wreathed
# quiver $\mathcal{Q} \rtimes \Gamma$ with disconnected gauge group
# $(\prod_v G_v) \rtimes \Gamma$
# ([arXiv:2005.05273](https://arxiv.org/abs/2005.05273);
# [arXiv:2105.08755](https://arxiv.org/abs/2105.08755)).
#
# ## 1. Diagram Automorphisms of Star Quivers
#
# Wreathing projects the Coulomb- or Higgs-branch chiral ring onto
# $\Gamma$-invariants by averaging over all $\gamma$-twisted sectors,
# $$
# \mathrm{HS}\!\left[\mathcal{M}(\mathcal{Q}) / \Gamma\right](t) =
# \frac{1}{|\Gamma|} \sum_{\gamma \in \Gamma}
# \mathrm{HS}^{(\gamma)}\!\left[\mathcal{M}(\mathcal{Q})\right](t) \, . \tag{1}
# $$
# Let us first consider the affine $E_6^{(1)}$ star quiver,
# $$
# \mathcal{Q}_{E_6^{(1)}}: \qquad
# \begin{array}{ccccccccc}
# & & & & 1_5 & & & & \\
# & & & & \vert & & & & \\
# & & & & 2_3 & & & & \\
# & & & & \vert & & & & \\
# 1_0 & - & 2_1 & - & 3_2 & - & 2_4 & - & 1_6
# \end{array} \, , \tag{2}
# $$
# where every automorphism fixes the central $\mathrm{U}(3)_2$ node while
# permuting the three outer rank-$(2, 1)$ legs. These permutations generate
# $\operatorname{Aut}(E_6^{(1)}) \cong S_3$ of order $6$, computed by
# `q_e6.symmetries` (or `get_symmetries(q_e6)`).

# %%
from mqtools import (
    Quiver,
    affine_dynkin_quiver,
    find_all_subgroups,
    free_hypers_hilbert_series,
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
# ## 2. Enumerating Automorphism Subgroups
#
# `q_e6.get_subgroups()` (`find_all_subgroups`) enumerates all subgroups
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
# while `generate_subgroup` builds a subgroup from disjoint cycles or vertex
# permutation maps.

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
# ## 3. Wreathed Hilbert Series and Decoupling-Node Warnings
#
# We compute wreathed Coulomb or Higgs series with
# `q.wreathed_hs(subgroup, branch=...)` (or by passing `subgroup` to the branch
# solvers), specifying $\Gamma$ by name, cycle notation, or a `SymmetryGroup`
# object. Whenever $\Gamma$ moves the decoupling vertex, the solver shifts
# $\mathrm{U}(1)$ decoupling to a $\Gamma$-fixed node and raises an
# `MqtoolsWarning`. We can silence that warning with `mute_warnings()`.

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
# On the Coulomb branch, each $\gamma \in \Gamma$ partitions the gauge vertices
# $V_G$ into disjoint cycles $c$ of length $L_c = |c|$ with representative
# $u_c = \min(c)$ and cycle-constant flux $\mathbf{m}_v = \mathbf{m}_c$.
# Denoting by $\widetilde{P}_{G_u}(\mathbf{m}_u; t)$ the Casimir factor of node
# $u$ prior to $\mathrm{U}(1)_{\text{diag}}$ decoupling, the wreathed monopole
# formula reads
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
# Here, $\delta_{\text{dec}} = 1$ on unframed quivers of unitary nodes (when
# connected), where the $\gamma$-invariant $\mathrm{U}(1)_{\text{diag}}$
# supplies $(1 - t)$ outside the cycle product on
# $\Lambda_m = (\bigoplus_u \mathbb{Z}^{r_u})/\mathbb{Z}\mathbf{1}$, while
# $\delta_{\text{dec}} = 0$ on framed or non-unitary quivers. Moreover,
# $\epsilon_\gamma(\mathbf{m}) =$
# $\prod_c (-1)^{w_{\text{eff}}(\gamma, c)\sum_a m_{c,a}}$ reduces to $1$
# whenever $\Gamma$ fixes a decoupling vertex and reverses no edge of odd
# multiplicity (see Section 11 for cyclic quivers). Let us compute (4) on
# $E_6^{(1)}$. Quotienting $\overline{\mathcal{O}}_{\min}(E_6)$ by $S_2$
# projects the $78$ spin-$1$ moment maps of $\mathfrak{e}_6$ to
# $52 = \dim \mathfrak{f}_4$, whereas $\mathbb{Z}_3$ and $S_3$ leave $30$ and
# $28 = \dim \mathfrak{so}(8)$ generators, respectively
# ([arXiv:2609.20917](https://arxiv.org/abs/2609.20917), Section 3.8). All four
# quotients keep $\dim_{\mathbb{H}}\mathcal{M}_C = 11$ (with a single relation
# $-t^2$, unlike folded $F_4^{(1)}$ of $\dim_{\mathbb{H}}\mathcal{M}_C = 8$
# with $352$ Joseph relations), distinguishing wreathing from non-simply-laced
# folding ([arXiv:2005.05273](https://arxiv.org/abs/2005.05273), Figures 3 and
# 4).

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
# ## 5. Non-Conjugate Subgroups on Affine $D_4^{(1)}$
#
# In affine $D_4^{(1)}$, four $\mathrm{U}(1)$ legs ($0, 1, 3, 4$) attach to a
# central $\mathrm{U}(2)_2$ node, so that the automorphism group
# $\operatorname{Aut}(D_4^{(1)}) \cong S_4$ of order $24$ admits $30$ subgroups
# divided into $11$ conjugacy classes. Since isomorphic subgroups in distinct
# conjugacy classes act with different cycle structures on the legs, they give
# inequivalent Coulomb branches,
# $$
# \text{Order } 2: \;\;
# \langle (0, 1) \rangle \not\sim \langle (0, 1)(3, 4) \rangle \, ,
# \qquad
# \text{Order } 4: \;\;
# \mathbb{Z}_4 \not\sim V_4^{\text{normal}} \not\sim V_4^{\text{non-normal}}
# \, . \tag{5}
# $$
# Let us check all eleven classes below.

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
# ## 6. Orbit-Folded Topological Fugacities and Triality
#
# Setting `refined=True` identifies the topological fugacities along
# $\Gamma$-orbits on $D_4^{(1)}$ and recovers the triality chain
# $D_4 \to B_3 \to G_2$ subject to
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
# ## 7. Framed Unitary and Orthosymplectic Star Quivers
#
# Framed quivers of unitary nodes and orthosymplectic star quivers both have
# $\delta_{\text{dec}} = 0$ (no decoupled $\mathrm{U}(1)$), and $\mathbb{Z}_2$
# leg exchange acts on their Coulomb branches as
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
# ## 8. Higgs-Branch Wreathing on Affine $E_6^{(1)}$
#
# We now turn to the Higgs branch, where `wreathed_hs(..., branch="higgs")`
# applies the Weyl integration formula for disconnected groups,
# $$
# \mathrm{HS}\!\left[\mathcal{H}(\mathcal{Q}) / \Gamma\right](t; \mathbf{f}) =
# \frac{1}{|\Gamma|} \sum_{\gamma \in \Gamma}
# \oint_{T_{G^\gamma}} \mathrm{d}\mu_{G^\gamma}(\mathbf{x})\,
# \frac{\det_{\mathfrak{g}_{\mathbb{C}}}\!\left(1 - t\, P(\gamma)\,
# \rho_{\text{adj}}(\mathbf{x})\right)}
# {\det_{\mathcal{R}_{\text{hyper}}}\!\left(1 - t^{1/2}\, P(\gamma)\,
# \rho_{\text{hyper}}(\mathbf{x}, \mathbf{f})\right)} \, , \tag{8}
# $$
# with $P(\gamma)$ permuting gauge and matter copies so gauge cycles enter at
# $t^{L_c}$ and half-hypermultiplet orbits enter at $t^{L_{\mathcal{O}}/2}$
# (doubling the length of the undirected orbit whenever $\gamma$ reverses an
# edge and swaps $(Q_{uv}, \widetilde{Q}_{vu})$). The unwreathed Higgs branch
# of $E_6^{(1)}$ is the Kleinian singularity $\mathbb{C}^2 / \mathrm{BT}$. Even
# $\mathbb{Z}_3$ leg permutations leave $\mathbb{C}^2 / \mathrm{BT}$ invariant,
# whereas $\mathbb{Z}_2$ and $S_3$ extend $\mathrm{BT}$ to
# $\mathrm{BO} \cong \mathrm{BT} \rtimes \mathbb{Z}_2$ and give
# $\mathbb{C}^2 / \mathrm{BO}$.

# %%
hs_e6_hb_last = None
for grp_name in ["1", "Z3", "Z2", "S3"]:
    hs_hb = q_e6.wreathed_hs(grp_name, branch="higgs", order=6)
    hs_e6_hb_last = hs_hb
    print(f"Gamma = {grp_name:2s} | HS = {hs_hb} | PL = {hs_hb.pl()}")

hs_e6_hb_last  # noqa: B018

# %% [markdown]
# ## 9. Higgs-Branch Quotients of Affine $D_4^{(1)}$
#
# The unwreathed Higgs branch of $D_4^{(1)}$ is the Kleinian singularity
# $\mathbb{C}^2 / \mathrm{BD}_2$
# ($\mathrm{BD}_2 \cong Q_8 \subset \mathrm{SU}(2)$), whose Hilbert series is
# $$
# \mathrm{HS}\!\left[\mathbb{C}^2 / \mathrm{BD}_2\right](t) =
# \frac{1 - t^6}{(1 - t^2)^2\,(1 - t^3)}
# = 1 + 2 t^2 + t^3 + 3 t^4 + \mathcal{O}(t^5) \, , \qquad
# \mathrm{PL} = 2 t^2 + t^3 - t^6 \, . \tag{9}
# $$
# Since $\operatorname{Out}(Q_8) \cong S_3 \cong S_4 / V_4$, both the normal
# Klein four-group $V_4$ (`"normal_klein"`) and its double transpositions act
# as the identity on (9). Single leg exchanges (`"S2"`) instead quotient
# $\mathbb{C}^2 / \mathrm{BD}_2$ to $\mathbb{C}^2 / \mathrm{BD}_4$, while
# `"Z3"` produces $\mathbb{C}^2 / \mathrm{BT}$ and both $S_3$ and $S_4$
# project onto $\mathbb{C}^2 / \mathrm{BO}$.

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
# ## 10. Folding Flavor Fugacities on Framed Quivers
#
# On the symmetric quiver with framing
# $$
# \mathcal{Q}_{\text{sym}}: \qquad
# [2]_0 - \mathfrak{u}(1)_1 - \mathfrak{u}(2)_2([2]_5) - \mathfrak{u}(1)_3 -
# [2]_4 \, , \tag{10}
# $$
# setting `refined=True` under $\mathbb{Z}_2$ wreathing identifies the outer
# flavor fugacities at nodes $(0, 4)$ while keeping the central flavor node $5$
# independent.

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
# ## 11. Necklace Quivers, Chiral-Ring Lifts, and Wreathing Anomalies
#
# On cyclic or multi-edge quivers of unitary nodes where $\Gamma$ reverses
# edges of odd multiplicity, choosing a $\Gamma$-equivariant orientation on
# orbits of odd edges without self-reversal isolates the edges $E_{\text{sr}}$
# ($a < b$) of odd multiplicity in self-reversing orbits. In the abelianized
# description of the Coulomb-branch chiral ring
# ([arXiv:1503.04817](https://arxiv.org/abs/1503.04817)), bare monopoles pick
# up the inversion phase $S_0(\gamma, \mathbf{m}) =$
# $\sum_{(a,b) \in E_{\text{sr}},\, \gamma(a) > \gamma(b)}$
# $\sum_{p,q} [m_{b,q} - m_{a,p}]_+ \pmod{2}$, whose coboundary defines
# $[\delta s_0] \in$
# $H^2(\Gamma, \operatorname{Hom}(\Lambda_{\text{top}}, \mathbb{F}_2))$ and
# generalizes the $\mathbb{Z}_2$ bisected-edge sign $(-1)^{\sum_i m_i}$
# ([arXiv:2609.20917](https://arxiv.org/abs/2609.20917), Section 2.5).
# General subgroups require $[\delta s_0] = 0$. Solving
# $\chi_a(\gamma_1\gamma_2) + \chi_{\gamma_2(a)}(\gamma_1) + \chi_a(\gamma_2)$
# $\equiv (\delta s_0)_a(\gamma_1, \gamma_2) \pmod{2}$ subject to
# $\sum_a r_a \chi_a(\gamma) \equiv 0 \pmod{2}$ over $\mathbb{F}_2$ (an $H^1$
# torsor) then telescopes on $\gamma$-invariant fluxes to
# $w_{\text{eff}}(\gamma, c) \equiv \sum_{u \in c} \chi_u(\gamma) +$
# $N_{\text{intra}}(\gamma, c)(r_c + 1) +$
# $\sum_{c' \neq c} K_{cc'}(\gamma) r_{c'} \pmod{2}$ with
# $\sum_c r_c w_{\text{eff}}(\gamma, c) \equiv 0 \pmod{2}$. Every dihedral
# subgroup on $A_n^{(1)}$ necklaces has $[\delta s_0] = 0$: on $A_3^{(1)}$,
# node-fixing and edge-bisecting $\mathbb{Z}_2$ reflections fold $A_3$ to $B_2$
# and $A_1 \oplus A_1$, whereas a half-turn rotation gives
# $A_1 \oplus A_1 \oplus \mathfrak{u}(1)$.
#
# Complete-graph quivers $K_N^{(k)}/\mathrm{U}(1)$ ($N \ge 2$, $k \ge 1$) can
# instead carry a discrete anomaly. Single-spike monopoles
# $u_a^+ = v_{[\mathbf{e}_a]}$ satisfy
# $$
# \prod_{a=1}^{N} u_a^+ = \prod_{1 \le a < b \le N} (\varphi_a - \varphi_b)^k
# \, , \tag{11}
# $$
# so $[\delta s_0] = 0$ holds for all $\Gamma \subseteq S_N$ when $k$ is even
# or $N$ is odd, and for even $N = 2m$ with odd $k$ if and only if
# $\Gamma \hookrightarrow S_{2m} \subset \mathrm{O}(2m)$ lifts to
# $(\{\pm 1\}^{2m} \rtimes S_{2m}) \cap \mathrm{SO}(2m)$ (for
# $N \in \{2, 4, 6\}$, i.e., $\Gamma \subseteq A_{2m}$ or $\Gamma$ has an
# odd-size vertex orbit). Thus $\mathbb{Z}_4$ on $K_4^{(1)}$ has
# $[\delta s_0] \neq 0$ and raises a `ValueError`, whereas `"normal_klein"` on
# $K_4^{(1)}$ and all subgroups on $K_5^{(1)}$ remain unobstructed. We verify
# both graphs below.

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

# %% [markdown]
# ## 12. Wreathing Fractional Magnetic Cosets on $(A_3, E_6)$
#
# Let us check how leg permutations interact with $1$-form quotients in the
# $3\mathrm{d}$ mirror of the $(A_3, E_6)$ Argyres--Douglas theory
# ([arXiv:2203.16550](https://arxiv.org/abs/2203.16550), Section 4.1.3), where
# two $\mathrm{U}(1) - \mathrm{U}(2)$ legs and one $\mathrm{U}(1)$ node meet at
# a central node of rank two. With $\mathrm{SU}(3)$ at the center, the Coulomb
# branch is $\mathbb{H}^9 / \mathbb{Z}_3$; if we instead use `"PSU(3)"` (or
# pass `cyclic_quotient=3`), summing over the $\mathbb{Z}_3$ flux cosets
# $r \in \{0, 1, 2\}$ gives nine free hypermultiplets $\mathbb{H}^9$.
#
# Swapping the two $\mathrm{U}(1) - \mathrm{U}(2)$ legs transposes the
# $3 \times 3$ hypermultiplet matrix $X_{ij} \mapsto X_{ji}$ on $\mathbb{H}^9$
# and splits $\mathbb{C}^{18}$ into $12$ even ($\mathrm{Sym}^2 \mathbb{C}^3$)
# and $6$ odd ($\Lambda^2 \mathbb{C}^3$) half-hypermultiplets. For
# $\Gamma = \mathbb{Z}_2$, the wreathed Coulomb series takes the Molien form
# $$
# \mathrm{HS}_{\mathcal{C}}^{\Gamma}\!\left(
#   \mathcal{Q}_{(A_3, E_6)}^{\mathrm{PSU}(3)}; t
# \right) =
# \frac{1}{2}\!\left[
#   \frac{1}{(1 - t^{1/2})^{18}}
#   + \frac{1}{(1 - t^{1/2})^{12}(1 + t^{1/2})^6}
# \right] \, , \tag{12}
# $$
# whereas wreathing the $\mathrm{SU}(3)$ quiver without `cyclic_quotient=3`
# gives the $\mathbb{H}^9 / (\mathbb{Z}_3 \times \mathbb{Z}_2)$ quotient. Let
# us check both series against `free_hypers_hilbert_series`.

# %%
edges_a3e6 = [(0, 1), (1, 2), (2, 3), (3, 4), (2, 5)]
q_a3e6_su3 = Quiver(
    ["U(1)", "U(2)", "SU(3)", "U(2)", "U(1)", "U(1)"], edges_a3e6
)
q_a3e6_psu3 = Quiver(
    ["U(1)", "U(2)", "PSU(3)", "U(2)", "U(1)", "U(1)"], edges_a3e6
)
gen_leg_z2 = [[(0, 4), (1, 3)]]

hs_a3e6_psu3_z2 = q_a3e6_psu3.wreathed_hs(generators=gen_leg_z2, order=2)
hs_a3e6_cq3_z2 = q_a3e6_su3.wreathed_hs(
    generators=gen_leg_z2, order=2, cyclic_quotient=3
)
hs_a3e6_su3_z2 = q_a3e6_su3.wreathed_hs(generators=gen_leg_z2, order=2)
hs_h9_z2 = free_hypers_hilbert_series(
    9,
    order=2,
    quotient={"orders": [2], "charges": [(0,)] * 6 + [(1,)] * 3},
)
hs_h9_z3_z2 = free_hypers_hilbert_series(
    9,
    order=2,
    quotient={"orders": [3, 2], "charges": [(1, 0)] * 6 + [(1, 1)] * 3},
)

print(f"(A_3, E_6) PSU(3) / Z_2 : {hs_a3e6_psu3_z2}")
print(
    f"Matches cyclic_quot=3   : "
    f"{hs_a3e6_psu3_z2 == hs_a3e6_cq3_z2 == hs_h9_z2}"
)
print(
    f"(A_3, E_6) SU(3)  / Z_2 : {hs_a3e6_su3_z2} "
    f"(H^9/(Z_3xZ_2)={hs_a3e6_su3_z2 == hs_h9_z3_z2})"
)
hs_a3e6_psu3_z2  # noqa: B018

# %% [markdown]
# ## 13. Pólya-Folded Wreathed Hall--Littlewood Tail Collapse
#
# When a wreathed quiver $\mathcal{Q} \rtimes \Gamma$ attaches permuted
# $T_\rho[G]$ legs to a $\Gamma$-fixed central node, passing
# `method="hall_littlewood"` collapses each $L_c$-cycle of tails by Pólya
# substitution $t \mapsto t^{L_c}$ before summing over central fluxes. On
# orthosymplectic legs, this folding keeps the Cartan fugacities active. For
# Theory 1 ($A_3^{\mathfrak{so}(6)}([3, 1^3], [3, 1^3])$) in Section 5 of
# [arXiv:2504.03830](https://arxiv.org/abs/2504.03830), where
# $\Gamma = \mathbb{Z}_2$ swaps the two $\mathrm{SO}(2) - \mathrm{USp}(2)$
# tails on $\mathrm{SO}(6) - \mathrm{USp}(8)_{\mathrm{asym}}$, evaluating
# `wreathed_hs` with `refined=True` gives
# $$
# \mathrm{PL}\!\left[\mathrm{HS}_{\mathcal{C}}^{\mathbb{Z}_2}(t, x_1, w)\right]
# = \left(x_1^2 + 2 + x_1^{-2} + 2 w (x_1^2 + 1 + x_1^{-2})\right) t
# + O(t^2) \, , \tag{13}
# $$
# where $x_1 = 1$ recovers (5.21), namely $(4 + 6 w) t + (19 + 18 w) t^2$
# modulo $w^2 = 1$, while `identify_algebra()` finds
# $\mathfrak{g}_F = \mathfrak{b}_2$ (`"B2"`).
#
# Let us check this $\mathfrak{b}_2$ character against `method="monopole"`. We
# defer the general Hall--Littlewood tail formulas and $T_\rho^\sigma[G]$
# building blocks to Tutorial 21.

# %%
q_th1_os = Quiver(
    "0:SO(2)-1:USp(2)-2:SO(6)-3:USp(2)-4:SO(2), 2:SO(6)-5:USp(8)@asym"
)
hs_th1_hl = q_th1_os.wreathed_hs(
    order=2, refined=True, method="hall_littlewood"
)
hs_th1_mon = q_th1_os.wreathed_hs(order=2, refined="w", method="monopole")
match_th1 = hs_th1_hl.identify_algebra()

print(f"Theory 1 HL [t^1] : {hs_th1_hl[1]}")
print(
    f"x1=1 matches mon  : {hs_th1_hl.subs({'x1': 1}) == hs_th1_mon} | "
    f"algebra = {match_th1['algebra']} "
    f"(manifest = {match_th1['manifest_algebra']})"
)
hs_th1_hl  # noqa: B018
