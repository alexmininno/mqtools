"""Tutorial 11: Nilpotent orbits, Spaltenstein duality, and T_rho^sigma[G]."""

# %% [markdown]
# # Tutorial 11: Nilpotent Orbits and $T_\rho^\sigma[G]$ Theories
#
# In this tutorial, we construct nilpotent orbit closures and 3d
# $\mathcal{N}=4$ linear quivers $T_\rho^\sigma[G]$ associated with
# Gaiotto--Witten S-duality walls (arXiv:0807.3720). Let us pick a nilpotent
# element $e \in \mathfrak{g}$. Its adjoint $G_{\mathbb{C}}$-orbit
# $\mathcal{O}_e = G_{\mathbb{C}} \cdot e$ carries the
# Kostant--Kirillov--Souriau form and appears as a holomorphic-symplectic leaf
# on Higgs or Coulomb branches, with complex and quaternionic dimensions given
# by
# $$
# \dim_{\mathbb{C}}\mathcal{O}_e = \dim \mathfrak{g}
# - \dim \mathfrak{c}_{\mathfrak{g}}(e) \, , \qquad
# \dim_{\mathbb{H}}\mathcal{O}_e
# = \frac{1}{2}\dim_{\mathbb{C}}\mathcal{O}_e \, ,
# \tag{1}
# $$
# where $\mathfrak{c}_{\mathfrak{g}}(e) = \ker(\operatorname{ad}_e)$ is the
# centralizer subalgebra of $e$ inside $\mathfrak{g}$. We match both classical
# Jordan partitions and exceptional Bala--Carter tables (Collingwood--McGovern
# 1993).
#
# ## 1. Classical and Exceptional Nilpotent Orbit Catalogs
#
# Let us begin with `nilpotent_orbits`, which enumerates orbits for any simple
# algebra. Classical orbits correspond to Jordan-block partitions
# $\lambda = [\lambda_1, \dots, \lambda_k]$ of the defining dimension $N$
# subject to parity constraints imposed by the orthogonal or symplectic
# bilinear form. Very-even partitions in $\mathfrak{so}_{4k}$ ($D_{2k}$),
# however, carry an additional label for spinor chirality. Whenever every part
# of $\lambda$ is even and appears with even multiplicity, its
# $\mathrm{O}(4k)$ orbit splits under $\mathrm{SO}(4k)$ into two
# spinor-labeled orbits $\lambda^I$ and $\lambda^{II}$ of opposite chirality.
# Exceptional orbits in $G_2$ and $F_4$, as well as in $E_{6,7,8}$, are instead
# indexed by Bala--Carter labels naming the minimal Levi subalgebra in which
# $e$ is distinguished.
#
# We inspect the orbit catalogs of $\mathrm{SU}(4)$ and $\mathrm{SO}(8)$
# together with $E_6$ in the listing below.

# %%
import mqtools


orbs_su4 = mqtools.nilpotent_orbits("SU(4)")
orbs_so8 = mqtools.nilpotent_orbits("SO(8)")
orbs_e6 = mqtools.nilpotent_orbits("E6")

print(f"SU(4) ({orbs_su4.algebra}) [{len(orbs_su4):2d}]:", orbs_su4.labels)
print(f"SO(8) ({orbs_so8.algebra}) [{len(orbs_so8):2d}]:", orbs_so8.labels)
print(f"E6    ({orbs_e6.algebra})  [{len(orbs_e6):2d}]:", orbs_e6.labels)

print(
    f"SO(8) extremal orbits: zero={orbs_so8.zero.label}, "
    f"min={orbs_so8.minimal.label} "
    f"(dim_H={orbs_so8.minimal.quaternionic_dim}, "
    f"f={orbs_so8.minimal.centralizer}), "
    f"subreg={orbs_so8.subregular.label}, reg={orbs_so8.principal.label}"
)
print(
    "Partition/label lookups:",
    f"SU(4) [2,1,1] f={orbs_su4[[2, 1, 1]].centralizer},",
    f"E6 2A2 f={orbs_e6['2A2'].centralizer}",
)
orbs_su4  # noqa: B018

# %% [markdown]
# ## 2. Closed-Form Classical Dimensions and Inverse Dimension Lookups
#
# In terms of the transpose partition $\lambda^T$, the complex dimensions of
# $\mathcal{O}_\lambda$ for the unitary and orthosymplectic series take the
# following closed form:
# $$
# \begin{aligned}
# \dim_{\mathbb{C}}\mathcal{O}_\lambda(\mathfrak{sl}_N) &=
# N^2 - \sum_i (\lambda_i^T)^2 \, , \\
# \dim_{\mathbb{C}}\mathcal{O}_\lambda(\mathfrak{so}_N) &=
# \frac{1}{2}\!\left(N^2 - N - \sum_i (\lambda_i^T)^2
# + \lvert\{j : \lambda_j \text{ odd}\}\rvert\right) \, , \\
# \dim_{\mathbb{C}}\mathcal{O}_\lambda(\mathfrak{usp}_{2n}) &=
# \frac{1}{2}\!\left(4n^2 + 2n - \sum_i (\lambda_i^T)^2
# - \lvert\{j : \lambda_j \text{ odd}\}\rvert\right) \, .
# \end{aligned}
# \tag{2}
# $$
# The helper `dim_su` computes the unitary dimension, while `dim_so` and
# `dim_usp` handle the orthogonal and symplectic series. Note that odd parts
# enter with opposite signs in $\mathfrak{so}_N$ and $\mathfrak{usp}_{2n}$.
#
# On the other hand, `identify_nilpotent_orbit` and `identify_classical` invert
# the dimension map and return every orbit of a given complex dimension.

# %%
print(
    "Classical complex dims:",
    f"dim_su([3,1])={mqtools.dim_su([3, 1])},",
    f"dim_so([3,2,2,1])={mqtools.dim_so([3, 2, 2, 1])},",
    f"dim_usp([4,2])={mqtools.dim_usp([4, 2])},",
    f"dim_usp([4,1,1])={mqtools.dim_usp([4, 1, 1])}",
)

d4_dim20 = mqtools.identify_nilpotent_orbit("SO(8)", 20)
e6_dim60 = mqtools.identify_nilpotent_orbit("E6", 60)
b2_dim4 = mqtools.identify_classical("SO_odd", 5, 4)

print("SO(8) at dim_C = 20:", [(o.label, o.centralizer) for o in d4_dim20])
print("E6    at dim_C = 60:", [(o.label, o.centralizer) for o in e6_dim60])
print("SO(5) at dim_C =  4:", b2_dim4.labels)
d4_dim20  # noqa: B018

# %% [markdown]
# ## 3. Jacobson--Morozov Characteristics and Spinor-Chiral Diagrams
#
# The Jacobson--Morozov theorem embeds every nilpotent element
# $e \in \mathfrak{g}$ into an $\mathfrak{sl}_2$ triple $(e, h, f)$ whose
# Cartan generator $h$ defines the weighted Dynkin diagram
# $d_i = \alpha_i(h) \in \{0, 1, 2\}$. Orbits with $d_i \in \{0, 2\}$ on every
# node are called even. Outer $S_3$ triality in $\mathfrak{d}_4$, in
# particular, permutes the vector partition $[5, 1^3]$ with the two very-even
# spinor orbits $[4, 4]^I$ and $[4, 4]^{II}$ at $\dim_{\mathbb{C}} = 20$,
# cycling the label $2$ among the three outer nodes of $D_4$. We convert
# exceptional characteristics between Bourbaki and Slansky node numbering with
# `weighted_dynkin_diagram(slansky=True)`.

# %%
d_44_i = mqtools.classical_partition_to_weighted_dynkin("D", [4, 4], spinor="I")
d_44_ii = mqtools.classical_partition_to_weighted_dynkin(
    "D", [4, 4], spinor="II"
)
orb_e6_a2 = mqtools.get_nilpotent_orbit("E6", "A2")

print(f"D4 [4,4]^I: {d_44_i} | D4 [4,4]^II: {d_44_ii}")
print(
    "E6 orbit A2 characteristic (Bourbaki vs Slansky):",
    orb_e6_a2.weighted_dynkin_diagram(slansky=False),
    "vs",
    orb_e6_a2.weighted_dynkin_diagram(slansky=True),
    f"(is_even={orb_e6_a2.is_even})",
)

mqtools.plot_dynkins(
    [*d4_dim20, orb_e6_a2],
    titles=[*[f"D4: {o.label}" for o in d4_dim20], "E6: A2"],
    cols=4,
    show_indices=True,
    highlight_nonzero=True,
    title="Weighted Dynkin Characteristics d_i in {0, 1, 2}",
)
orb_e6_a2  # noqa: B018

# %% [markdown]
# ## 4. $\mathfrak{sl}_2$ Projection Matrices and Adjoint Branching Checks
#
# Let us cross-check these orbit dimensions from $\mathfrak{sl}_2$
# representation branching. From the Cartan matrix $\mathbf{A}$ and
# characteristic vector $\mathbf{d}$, the weight-projection row for
# $\mathfrak{sl}_2 \hookrightarrow \mathfrak{g}$ and the adjoint decomposition
# $\operatorname{adj}(\mathfrak{g})\big|_{\mathfrak{sl}_2} \simeq$
# $\bigoplus_{a=1}^m V_{j_a}$ satisfy
# $$
# P_{\mathfrak{sl}_2} = (\mathbf{A}^{-1}\mathbf{d})^T \, , \qquad
# \dim_{\mathbb{C}} \mathfrak{c}_{\mathfrak{g}}(e) = m =
# \dim \mathfrak{g}_0 + \dim \mathfrak{g}_1 \, , \qquad
# \dim_{\mathbb{C}}\mathcal{O}_e = \dim \mathfrak{g} - m \, ,
# \tag{3}
# $$
# since each spin-$j_a$ multiplet $V_{j_a}$ contributes one highest-weight
# vector to $\ker(\operatorname{ad}_e)$. This gives an independent check of
# both `(2)` and the Bala--Carter tables.

# %%
reps_d4 = {"8_v": (1, 0, 0, 0), "8_s": (0, 0, 1, 0), "8_c": (0, 0, 0, 1)}
for orb in d4_dim20:
    branched = {
        name: [
            (hw[0] + 1, mult) for hw, mult in orb.branch_sl2_irrep(w).items()
        ]
        for name, w in reps_d4.items()
    }
    print(f"D4 {orb.label:11s} (dim={orb.dim_from_branching()}): {branched}")

so6_match = all(
    o.dim == o.dim_from_branching() for o in mqtools.nilpotent_orbits("SO(6)")
)
adj_e6_a2 = orb_e6_a2.branch_sl2_adjoint()
print(
    f"SO(6) all dim==branching: {so6_match} | E6 A2 P_sl2="
    f"{orb_e6_a2.sl2_projection_matrix().tolist()}, "
    f"m={sum(adj_e6_a2.values())}, dim={orb_e6_a2.dim_from_branching()}"
)
adj_e6_a2  # noqa: B018

# %% [markdown]
# ## 5. Dominance Partial Order and $B/C/D$-Partition Collapse
#
# Inclusions $\overline{\mathcal{O}}_\mu \subset \overline{\mathcal{O}}_\lambda$
# between Zariski closures of classical nilpotent orbits follow the partial
# order of dominance on partitions,
# $$
# \lambda \ge \mu \quad \Longleftrightarrow \quad
# \sum_{i=1}^k \lambda_i \ge \sum_{i=1}^k \mu_i
# \quad \forall\, k \ge 1 \, ,
# \qquad \sum_i \lambda_i = \sum_i \mu_i \, .
# \tag{4}
# $$
# Note that dominance is only a partial order once $N \ge 6$. Since Young
# transposition $\sigma^T$ need not preserve orthogonal or symplectic parity
# rules, `collapse_partition` lowers an arbitrary partition $\nu$ to the
# largest partition $\nu_{\mathcal{A}} \le \nu$ satisfying those parity rules
# in dominance order.
#
# Let us test dominance comparisons and partition collapse in types $D$ and $C$
# on $\mathrm{SO}(6)$ and $\mathrm{USp}(4)$.

# %%
parts_so6 = mqtools.get_partitions("SO(6)")
parts_usp4 = mqtools.get_partitions(4, "USp")
col_d3 = mqtools.collapse_partition([4, 2], "D")
col_c2 = mqtools.collapse_partition([3, 1], "C")

print("Admissible SO(6) partitions :", parts_so6)
print("Admissible USp(4) partitions:", parts_usp4)
dom_strict = mqtools.dominates_partition([4, 1, 1], [3, 2, 1], strict=True)
dom_incomp = mqtools.dominates_partition([3, 3], [4, 1, 1])
print(
    "Parity & dominance checks   :",
    f"[4,2] in SO(6)={mqtools.is_partition([4, 2], 'SO_even')},",
    f"[4,1,1]>[3,2,1]={dom_strict}, [3,3]>=[4,1,1]={dom_incomp}",
)
print(f"D-collapse([4,2]) = {col_d3} | C-collapse([3,1]) = {col_c2}")
min_so8 = orbs_so8.minimal
min_so8  # noqa: B018

# %% [markdown]
# ## 6. Barbasch--Vogan--Spaltenstein Duality and Lusztig Special Orbits
#
# We now turn to Barbasch--Vogan--Spaltenstein duality $d_{\mathrm{BV}} :$
# $\mathcal{P}(\mathfrak{g}) \to \mathcal{P}(\mathfrak{g}^\vee)$
# (Spaltenstein 1982; Barbasch--Vogan 1985). On classical families,
# $d_{\mathrm{BV}}$ maps nilpotent orbits of $\mathfrak{g}$ onto special orbits
# (in the sense of Lusztig) of the Langlands-dual Lie algebra
# $\mathfrak{g}^\vee$ by combining transposition with partition collapse
# according to
# $$
# \begin{aligned}
# A_{N-1} \to A_{N-1}&:\quad \sigma^\vee = \sigma^T \, , &
# D_n \to D_n&:\quad \sigma^\vee = (\sigma^T)_D \, , \\
# B_n \to C_n&:\quad \sigma^\vee = \bigl((\sigma^T)^-\bigr)_C \, , &
# C_n \to B_n&:\quad \sigma^\vee = \bigl((\sigma \sqcup \{1\})^T\bigr)_B \, ,
# \end{aligned}
# \tag{5}
# $$
# where $\nu^-$ decreases the minimal part of $\nu$ by $1$. Every simple Lie
# algebra satisfies the identity $d_{\mathrm{BV}}^3 = d_{\mathrm{BV}}$.
# Therefore, non-special orbits collide with larger special orbits under
# $d_{\mathrm{BV}}$, and an orbit $\sigma$ is special if and only if
# $(\sigma^\vee)^\vee = \sigma$. Passing `"USp_prime"` to `spaltenstein_dual`
# instead computes
# $\sigma \mapsto d_{B \to C}\bigl((\sigma \sqcup \{1\})_B\bigr)$, which labels
# the nilpotent slice on the Higgs branch of
# $T_\rho^\sigma[\mathrm{USp}'(2n)]$.

# %%
for p in parts_usp4:
    p_dual = mqtools.spaltenstein_dual(p, "C")
    p_bidual = mqtools.spaltenstein_dual(p_dual, "B")
    is_spec = mqtools.get_nilpotent_orbit("USp(4)", p).is_special
    print(
        f"C2 {str(p):12s} -> B2 {str(p_dual):15s} -> "
        f"bidual {str(p_bidual):12s} (special={is_spec})"
    )

so4_dual = mqtools.get_nilpotent_orbit("SO(4)", "[2, 2]^I").spaltenstein_dual()
print(
    "Very-even spinor duality:",
    f"SO(8) [4,4]^I -> {orbs_so8['[4, 4]^I'].spaltenstein_dual().label},",
    f"SO(4) [2,2]^I -> {so4_dual.label}",
)
print(
    "Special orbits in E6:",
    f"{sum(o.is_special for o in orbs_e6)} / {len(orbs_e6)}",
)
dual_so8_44i = orbs_so8["[4, 4]^I"].spaltenstein_dual()
dual_so8_44i  # noqa: B018

# %% [markdown]
# ## 7. Unitary $T_\rho^\sigma[\mathrm{SU}(N)]$ Quivers and the $s$-Rule
#
# Let us consider $N$ D3-branes suspended between NS5-branes with linking
# partition $\rho = [\rho_1, \dots, \rho_{\ell'}]$ and D5-branes with linking
# partition $\sigma$. Writing $\hat{\sigma} = \sigma^T$, whenever the
# Hanany--Witten $s$-rule $\sigma^T > \rho$ (arXiv:hep-th/9611230) is
# satisfied, the low-energy
# worldvolume theory $T_\rho^\sigma[\mathrm{SU}(N)]$ flows to a 3d
# $\mathcal{N}=4$ linear quiver of unitary nodes whose gauge ranks $N_j$ and
# flavor multiplicities $M_j$ read
# $$
# N_j = \sum_{i=1}^{j} \hat{\sigma}_i - \sum_{k=1}^{j} \rho_k \, , \qquad
# M_j = \hat{\sigma}_j - \hat{\sigma}_{j+1}
# \qquad (1 \le j \le \ell' - 1) \, .
# \tag{6}
# $$
# Each unitary node carries non-negative excess
# $e_j = \rho_j - \rho_{j+1} \ge 0$. As a result, every non-empty
# $T_\rho^\sigma[\mathrm{SU}(N)]$ quiver is good in the Gaiotto--Witten
# classification (arXiv:0807.3720). Partition pairs violating
# $\sigma^T > \rho$, on the other hand, preserve no supersymmetric vacuum. The
# builders `t_su` and `Quiver.t_rho_sigma` return an empty quiver whenever the
# $s$-rule fails, whereas leading $N_1 = 0$ slots drop out at boundary
# partitions to leave shorter chains. Choosing $\rho = [2, 1, 1]$ and
# $\sigma = [2, 2]$ (on the boundary of the $s$-rule) reduces the chain to
# self-mirror $\mathrm{SQED}_2$.

# %%
q_su_e = mqtools.t_su([2, 1, 1], [1, 1, 1, 1])
q_su_m = mqtools.Quiver.t_rho_sigma([1, 1, 1, 1], [2, 1, 1], algebra="SU(4)")
q_sqed_a = mqtools.t_su([2, 1, 1], [2, 2])
q_sqed_b = mqtools.t_su([2, 2], [2, 1, 1])
q_srule_empty = mqtools.t_su([3, 3], [3, 1, 1, 1])

print(
    f"Electric T_[2,1,1]^[1^4][SU(4)]: {q_su_e} "
    f"(status={q_su_e.status}, CB={q_su_e.dim_cb}, HB={q_su_e.dim_hb})"
)
print(
    f"Mirror   T_[1^4]^[2,1,1][SU(4)]: {q_su_m} "
    f"(status={q_su_m.status}, CB={q_su_m.dim_cb}, HB={q_su_m.dim_hb})"
)
print(
    f"Boundary N_1=0 self-mirror: {q_sqed_a} <-> {q_sqed_b} "
    f"(iso={q_sqed_a.is_isomorphic(q_sqed_b)}) | "
    f"s-rule violation nodes={len(q_srule_empty.nodes)}"
)

mqtools.plot_quivers(
    {
        "Electric T_[2,1,1]^[1^4][SU(4)]": q_su_e,
        "3d Mirror T_[1^4]^[2,1,1][SU(4)]": q_su_m,
        "Self-Mirror T_[2,1,1]^[2,2][SU(4)]": q_sqed_a,
    },
    label="excess",
    node_size=550,
    font_size=7,
    title="Unitary T_rho^sigma[SU(4)] 3d Mirror Pairs",
)
q_su_e  # noqa: B018

# %% [markdown]
# ## 8. Slodowy Slices and Unitary 3d Mirror Symmetry
#
# Under 3d mirror symmetry, the brane linking partitions exchange as
# $\rho \leftrightarrow \sigma$. The Coulomb branch of
# $T_\rho^\sigma[\mathrm{SU}(N)]$ and the Higgs branch of its mirror
# $T_\sigma^\rho[\mathrm{SU}(N)]$ both realize the transverse Slodowy slice
# $\mathcal{S}_\rho = e_\rho + \mathfrak{c}_{\mathfrak{g}}(f_\rho)$ intersected
# with the closure of the nilpotent orbit
# $\overline{\mathcal{O}}_{\sigma^T} \subset \mathfrak{sl}_N$, namely
# $$
# \mathcal{M}_{\mathcal{C}}\!\left(T_\rho^\sigma[\mathrm{SU}(N)]\right)
# \cong \overline{\mathcal{O}}_{\sigma^T} \cap \mathcal{S}_\rho
# \cong \mathcal{M}_{\mathcal{H}}\!\left(
#     T_\sigma^\rho[\mathrm{SU}(N)]
# \right) \, , \qquad
# \dim_{\mathbb{H}}\mathcal{M}_{\mathcal{C}} =
# \frac{1}{2}\!\left(\dim_{\mathbb{C}}\mathcal{O}_{\sigma^T}
# - \dim_{\mathbb{C}}\mathcal{O}_\rho\right) \, ,
# \tag{7}
# $$
# so that the global symmetry on the Coulomb branch in the infrared agrees with
# the orbit centralizer $\mathfrak{c}_{\mathfrak{sl}_N}(e_\rho)$. This match
# holds at the level of the full Hilbert series.
#
# We test both mirror pairs at $z_i = 1$ and the centralizer symmetry match on
# $T_{[2,1,1]}^{[1^4]}[\mathrm{SU}(4)]$ below.

# %%
hs_cb_ref = q_su_e.coulomb_hs(order=4, refined=True)
hs_hb_mir = q_su_m.higgs_hs(order=4)
hs_cb_mir = q_su_m.coulomb_hs(order=4)
hs_hb_e = q_su_e.higgs_hs(order=4)

sym_cb = hs_cb_ref.identify_algebra()
orb_rho = mqtools.get_nilpotent_orbit("SU(4)", [2, 1, 1])

print("CB(T_[2,1,1][SU(4)]) == HB(mirror):", hs_cb_ref.unrefine() == hs_hb_mir)
print("CB(T^[2,1,1][SU(4)]) == HB(elec.) :", hs_cb_mir == hs_hb_e)
print("Unrefined Slodowy series          :", hs_hb_mir)
print(
    f"IR Coulomb symmetry = {sym_cb.algebra} "
    f"(orbit centralizer = {orb_rho.centralizer})"
)
sym_cb  # noqa: B018

# %% [markdown]
# ## 9. Orthosymplectic $T_\rho^\sigma[G]$ Quivers and Parity-Rounding Maps
#
# Including O3-orientifold planes parallel to the D3-branes engineers
# alternating $\mathrm{SO}/\mathrm{USp}$ linear quivers for
# $G \in \{\mathrm{SO}(2n), \mathrm{SO}(2n+1)\}$ and
# $G \in \{\mathrm{USp}(2n), \mathrm{USp}'(2n)\}$ (arXiv:1410.1548, Section 2).
# Here, $\sigma$ is a $G$-partition while $\rho$ is a $G^\vee$-partition for
# the Langlands dual. In `mqtools`, `r_o_even` rounds upward to the next even
# integer, while `r_o_odd` and `r_usp` round upward to an odd integer and
# downward to an even integer according to
# $$
# [x]_+ = \min\{2m \in 2\mathbb{Z} : 2m \ge x\} \, , \quad
# [x]_{\tilde{+}} = \min\{2m+1 \in 2\mathbb{Z}+1 : 2m+1 \ge x\} \, , \quad
# [x]_- = \max\{2m \in 2\mathbb{Z} : 2m \le x\} \, ,
# \tag{8}
# $$
# in terms of which the alternating orthogonal and symplectic ranks take the
# form
# $$
# N_j = \left[\delta_j + \sum_{k=j+1}^{\ell'} \rho_k\right]_{\epsilon_j}
# - \sum_{i=j+1}^{\hat{\ell}} \hat{\sigma}_i \, ,
# \tag{9}
# $$
# where $\delta_j$ and $\epsilon_j$ encode the O3-plane variant at the $j$-th
# interval. Generic $T[\mathrm{SO}(2n+1)]$ and $T[\mathrm{USp}'(2n)]$ theories
# contain orthogonal nodes with negative excess
# $e_{\mathfrak{so}(k)} = N_f - k + 1 < 0$ and are therefore bad.
#
# One can suppress monopole warnings on bad quivers during batch inspections
# either with `warn=False` or inside `mqtools.mute_warnings()`.

# %%
print(
    "Parity rounding on (2, 3, 4):",
    f"[x]_+={[mqtools.r_o_even(x) for x in (2, 3, 4)]},",
    f"[x]_+~={[mqtools.r_o_odd(x) for x in (2, 3, 4)]},",
    f"[x]_-={[mqtools.r_usp(x) for x in (2, 3, 4)]}",
)

q_t_so6 = mqtools.t_so_even(6)
q_t_so5 = mqtools.t_so_odd(5)
q_t_usp4 = mqtools.t_usp(4)
q_t_uspp4 = mqtools.t_usp_prime(4)

with mqtools.mute_warnings():
    for name, q in [
        ("T[SO(6)]", q_t_so6),
        ("T[SO(5)]", q_t_so5),
        ("T[USp(4)]", q_t_usp4),
        ("T[USp'(4)]", q_t_uspp4),
    ]:
        print(
            f"{name:10s}: {str(q):32s} | {q.status:4s} "
            f"(CB={q.coulomb_dim}, HB={q.higgs_dim})"
        )

mqtools.plot_quivers(
    {
        "T[SO(6)] (Good)": q_t_so6,
        "T[SO(5)] (Bad)": q_t_so5,
        "T[USp(4)] (Good)": q_t_usp4,
        "T[USp'(4)] (Bad)": q_t_uspp4,
    },
    label="excess",
    node_size=480,
    font_size=7,
    title="Orthosymplectic T[G] Families and Node Excess",
)
q_t_so6  # noqa: B018

# %% [markdown]
# ## 10. Self-Dual $\mathrm{SO}(6)$ Mirrors and Magnetic Flux Lattices
#
# Type IIB S-duality swaps the linking partitions $(\rho, \sigma)$ while acting
# by Langlands duality $G \leftrightarrow G^\vee$, producing the 3d mirror
# pairs
# $$
# T_\rho^\sigma[\mathrm{SO}(2n)] \longleftrightarrow
# T_\sigma^\rho[\mathrm{SO}(2n)] \, , \qquad
# T_\rho^\sigma[\mathrm{SO}(2n+1)] \longleftrightarrow
# T_\sigma^\rho[\mathrm{USp}(2n)] \, .
# \tag{10}
# $$
# The global topology of the gauge group enters through the lattice of magnetic
# fluxes. On orthosymplectic quivers with $\mathrm{SO}(2k)$ nodes, summing over
# integer magnetic fluxes (`half_integer=False`) computes the Coulomb branch of
# the $\mathrm{SO}(2k)$ gauge theory and matches the Higgs branch of the mirror
# $\mathrm{SO}$ quiver. Including the shifted cosets
# $(\mathbb{Z} + \frac{1}{2})^k$ via `half_integer=True` instead gauges
# $\mathrm{Spin}(2k)$ and adds spinorial monopoles at half-integer degrees
# $t^{k + 1/2}$.

# %%
q_so6_e = mqtools.t_so_even([1, 1, 1, 1, 1, 1], [3, 1, 1, 1])
q_so6_m = mqtools.t_so_even([3, 1, 1, 1], [1, 1, 1, 1, 1, 1])

cb_so6_int = q_so6_e.coulomb_hs(order=4, half_integer=False)
cb_so6_spin = q_t_so6.coulomb_hs(order=3, half_integer=True)
hb_so6_m = q_so6_m.higgs_hs(order=4)

print("CB(T^[3,1^3][SO(6)], SO lattice)  :", cb_so6_int)
print("HB(T_[3,1^3][SO(6)])              :", hb_so6_m)
print("CB(T[SO(6)], Spin lattice)        :", cb_so6_spin)
print("SO-lattice exact mirror match     :", cb_so6_int == hb_so6_m)

mqtools.plot_quivers(
    {
        "Electric T^[3,1^3][SO(6)]": q_so6_e,
        "3d Mirror T_[3,1^3][SO(6)]": q_so6_m,
    },
    label="algebra",
    node_size=480,
    font_size=7,
    title="Self-Dual SO(6) 3d Mirror Pair",
)
cb_so6_int  # noqa: B018

# %% [markdown]
# ## 11. Langlands-Dual $\mathrm{SO}(5)$ and $\mathrm{USp}(4)$ Mirror Pairs
#
# Let us next test the non-simply-laced Langlands pair
# $\mathrm{SO}(5) \leftrightarrow \mathrm{USp}(4)$. For $\rho = [2, 2]$ and
# $\sigma = [1^5]$, both $T_{[2,2]}^{[1^5]}[\mathrm{SO}(5)]$ and its mirror
# $T_{[1^5]}^{[2,2]}[\mathrm{USp}(4)]$ satisfy the good excess bounds
# ($e \ge 0$) on every orthogonal and symplectic node. Their integer-lattice
# Coulomb and Higgs series match in both directions.
#
# We also verify that $T[\mathrm{USp}(4)]$ reproduces the Hilbert-series
# coefficients `[1, 10, 54, 210, 659]` of the nilpotent cone
# $\mathcal{N}(\mathfrak{so}_5)$ (arXiv:1410.1548, Table 3).

# %%
q_so5_slice = mqtools.t_so_odd([2, 2], [1, 1, 1, 1, 1])
q_usp4_slice = mqtools.t_usp([1, 1, 1, 1, 1], [2, 2])

cb_so5 = q_so5_slice.coulomb_hs(order=4, half_integer=False)
hb_usp4 = q_usp4_slice.higgs_hs(order=4)
cb_usp4 = q_usp4_slice.coulomb_hs(order=4, half_integer=False)
hb_so5 = q_so5_slice.higgs_hs(order=4)
cb_reg_usp4 = q_t_usp4.coulomb_hs(order=4, half_integer=False)

print(
    f"CB(SO(5)) == HB(USp(4)): {cb_so5 == hb_usp4} -> {cb_so5}\n"
    f"CB(USp(4)) == HB(SO(5)): {cb_usp4 == hb_so5} -> {cb_usp4}"
)
print("CB(T[USp(4)]) -> N(so_5) coeffs:", cb_reg_usp4.to_list(order=4))

mqtools.plot_quivers(
    {
        "T_[2,2][SO(5)]": q_so5_slice,
        "Langlands Mirror T^[2,2][USp(4)]": q_usp4_slice,
    },
    label="algebra",
    node_size=500,
    font_size=7,
    title="Langlands-Dual SO(5) <-> USp(4) Mirror Pair",
)
cb_reg_usp4  # noqa: B018

# %% [markdown]
# ## 12. $\mathrm{USp}'(2n)$ Higgs Equivalence and $\mathrm{O}(2m+1)$ Baryons
#
# Gauging the orthogonal nodes of $T_\rho^\sigma[\mathrm{USp}'(2n)]$ as
# disconnected $\mathrm{O}(N_j)$ groups identifies its Higgs branch with that
# of $T_{\tilde{\rho}}^\sigma[\mathrm{USp}(2n)]$ (arXiv:1410.1548, Appendix E),
# namely
# $$
# \mathcal{M}_{\mathcal{H}}\!\left(
#     T_\rho^\sigma[\mathrm{USp}'(2n)]_{\mathrm{O}}
# \right)
# \cong \mathcal{M}_{\mathcal{H}}\!\left(
#     T_{\tilde{\rho}}^\sigma[\mathrm{USp}(2n)]
# \right)
# \cong \overline{\mathcal{O}}_{\tilde{\rho}^\vee}(\mathfrak{usp}_{2n})
# \cap \mathcal{S}_\sigma \, , \qquad
# \tilde{\rho} = (\rho \sqcup \{1\})_B \, .
# \tag{11}
# $$
# By default, `higgs_hs` integrates over the connected component
# $\mathrm{SO}(N_j)$. Since
# $\mathrm{O}(3) \cong \mathrm{SO}(3) \times \mathbb{Z}_2$ acts on
# half-hypermultiplets through $t^{1/2} \mapsto -t^{1/2}$, the integer-$t$
# coefficients of $T_{[4,2]}[\mathrm{USp}'(6)]$ project onto the
# $\mathrm{O}(3)$-even subring and match $T_{[3,3,1]}[\mathrm{USp}(6)]$. Both
# series begin with coefficients `[1, 21, 216, 1470, 7539]`. The half-integer
# powers isolate $\mathbb{Z}_2$-odd $\varepsilon$-baryons, starting at
# $t^{3/2}$ in the representation $\Lambda^3_0(\mathbf{6}) = \mathbf{14}'$ (the
# traceless part of $\Lambda^3\mathbf{6}$).

# %%
rho_p = [4, 2]
rho_tilde = mqtools.collapse_partition(rho_p + [1], "B")
q_uspp6 = mqtools.t_usp_prime(rho_p, [1, 1, 1, 1, 1, 1])
q_usp6 = mqtools.t_usp(rho_tilde, [1, 1, 1, 1, 1, 1])

hs_uspp6_so3 = q_uspp6.higgs_hs(order=4)
hs_usp6 = q_usp6.higgs_hs(order=4)
o3_even = [hs_uspp6_so3[k] for k in range(5)]
uspp_dual = mqtools.spaltenstein_dual(rho_p, "USp_prime")

print(f"rho' = {rho_p} -> rho_tilde = {rho_tilde}, dual = {uspp_dual}")
print("Integer O(3)-even coeffs :", o3_even)
print("HB(T_[3,3,1][USp(6)])    :", hs_usp6.to_list(order=4))
print(
    f"SO(3) Z2-odd baryon at t^(3/2): coeff = {hs_uspp6_so3[1.5]} "
    "(14' of USp(6))"
)

mqtools.plot_quivers(
    {
        "T_[4,2][USp'(6)]: SO(3)-[USp(6)]": q_uspp6,
        "T_[3,3,1][USp(6)]: SO(4)-[USp(6)]": q_usp6,
    },
    label="algebra",
    node_size=580,
    font_size=8,
    title="USp'(6) vs. USp(6) Higgs Branch Equivalence",
)
hs_usp6  # noqa: B018
