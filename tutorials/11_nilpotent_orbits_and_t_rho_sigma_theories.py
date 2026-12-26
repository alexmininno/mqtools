"""Tutorial 11: Nilpotent orbits, Spaltenstein duality, and T_rho^sigma[G]."""

# %% [markdown]
# # Tutorial 11: Nilpotent Orbits and $T_\rho^\sigma[G]$ Theories
#
# We construct nilpotent orbit closures and linear quivers $T_\rho^\sigma[G]$
# in 3d $\mathcal{N}=4$ gauge theory associated with Gaiotto--Witten S-duality
# walls (`arXiv:0807.3720`) in this tutorial. For any nilpotent element
# $e \in \mathfrak{g}$, the adjoint orbit
# $\mathcal{O}_e = G_{\mathbb{C}} \cdot e$ carries the
# Kostant--Kirillov--Souriau symplectic form and appears on Higgs or Coulomb
# branches with dimensions
# $$
# \dim_{\mathbb{C}}\mathcal{O}_e = \dim \mathfrak{g}
# - \dim \mathfrak{c}_{\mathfrak{g}}(e) \, , \qquad
# \dim_{\mathbb{H}}\mathcal{O}_e
# = \frac{1}{2}\dim_{\mathbb{C}}\mathcal{O}_e \, ,
# \tag{1}
# $$
# where $\mathfrak{c}_{\mathfrak{g}}(e) = \ker(\operatorname{ad}_e)$ denotes
# the centralizer of $e$ in $\mathfrak{g}$. Both classical partitions and
# Bala--Carter labels follow Collingwood--McGovern (1993).
#
# ## 1. Classical and Exceptional Nilpotent Orbits
#
# Let us start with `nilpotent_orbits`, which lists the orbits of any simple
# Lie algebra. Classical orbits are classified by integer partitions
# $\lambda = [\lambda_1, \dots, \lambda_k]$ of the fundamental dimension $N$,
# subject to even multiplicity on even parts in $\mathfrak{so}_N$ and on odd
# parts in $\mathfrak{usp}_{2n}$. Very-even partitions of $\mathfrak{so}_{4k}$
# ($D_{2k}$), however, split further under $\mathrm{SO}(4k)$. Whenever every
# part of $\lambda$ is even with even multiplicity, its $\mathrm{O}(4k)$ orbit
# decomposes into two spinor orbits $\lambda^I$ and $\lambda^{II}$ of opposite
# chirality. Exceptional orbits in $G_2$ and $F_4$, as well as in $E_{6,7,8}$,
# follow Bala--Carter labels naming the minimal Levi subalgebra in which $e$ is
# distinguished.
#
# We list the nilpotent orbits of $\mathrm{SU}(4)$ and $\mathrm{SO}(8)$
# together with $E_6$ below.

# %%
import matplotlib.pyplot as plt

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
# ## 2. Classical Orbit Dimensions and Matching by Dimension
#
# In terms of the transpose partition $\lambda^T$, the complex dimensions of
# $\mathcal{O}_\lambda$ for the classical series are given by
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
# Here, `dim_su` computes the unitary dimension, while `dim_so` and `dim_usp`
# compute the orthogonal and symplectic dimensions. Note that odd parts enter
# with opposite signs in $\mathfrak{so}_N$ and $\mathfrak{usp}_{2n}$.
#
# Conversely, `identify_nilpotent_orbit` and `identify_classical` return every
# orbit of a given dimension.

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
# ## 3. Jacobson--Morozov Triples and Weighted Dynkin Diagrams
#
# The Jacobson--Morozov theorem embeds every nilpotent element
# $e \in \mathfrak{g}$ into an $\mathfrak{sl}_2$ triple $(e, h, f)$ whose
# Cartan element $h$ fixes the weighted Dynkin diagram
# $d_i = \alpha_i(h) \in \{0, 1, 2\}$. Orbits with $d_i \in \{0, 2\}$ on every
# node are called even. In $\mathfrak{d}_4$, outer $S_3$ triality permutes the
# vector partition $[5, 1^3]$ with the spinor orbits $[4, 4]^I$ and
# $[4, 4]^{II}$ at $\dim_{\mathbb{C}} = 20$, cycling the label $2$ among the
# three outer nodes. We convert exceptional diagrams between Bourbaki and
# Slansky numbering with `.weighted_dynkin_diagram(slansky=True)`.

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
# ## 4. $\mathfrak{sl}_2$ Branching of the Adjoint Representation
#
# Let us cross-check these orbit dimensions from $\mathfrak{sl}_2$ branching.
# From the Cartan matrix $\mathbf{A}$ and weighted diagram $\mathbf{d}$, the
# projection matrix for $\mathfrak{sl}_2 \hookrightarrow \mathfrak{g}$ and the
# adjoint decomposition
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
# state to $\ker(\operatorname{ad}_e)$. Computing `.dim_from_branching()` thus
# checks both (2) and the Bala--Carter tables independently.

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
# ## 5. Dominance Order and $B/C/D$-Partition Collapse
#
# Closure inclusions $\overline{\mathcal{O}}_\mu \subset
# \overline{\mathcal{O}}_\lambda$ among classical nilpotent orbits follow the
# partial order of dominance on partitions,
# $$
# \lambda \ge \mu \quad \Longleftrightarrow \quad
# \sum_{i=1}^k \lambda_i \ge \sum_{i=1}^k \mu_i
# \quad \forall\, k \ge 1 \, ,
# \qquad \sum_i \lambda_i = \sum_i \mu_i \, .
# \tag{4}
# $$
# Dominance is only a partial order for $N \ge 6$. Since transposition
# $\sigma^T$ need not preserve the parity rules of $\mathfrak{so}_N$ or
# $\mathfrak{usp}_{2n}$, `collapse_partition` projects any partition $\nu$ onto
# the largest $B$-, $C$-, or $D$-partition $\nu_{\mathcal{A}} \le \nu$ that it
# dominates.
#
# Let us test dominance and partition collapse in types $D$ and $C$ on
# $\mathrm{SO}(6)$ and $\mathrm{USp}(4)$.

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
# ## 6. Spaltenstein Duality and Special Orbits
#
# We now turn to Spaltenstein duality $d_{\mathrm{BV}} :$
# $\mathcal{P}(\mathfrak{g}) \to \mathcal{P}(\mathfrak{g}^\vee)$ (Spaltenstein
# 1982; Barbasch and Vogan 1985). On classical algebras, $d_{\mathrm{BV}}$ maps
# nilpotent orbits of $\mathfrak{g}$ onto special orbits of the Langlands dual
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
# where $\nu^-$ decreases the smallest part of $\nu$ by $1$. Every simple Lie
# algebra satisfies $d_{\mathrm{BV}}^3 = d_{\mathrm{BV}}$. Non-special orbits
# therefore map onto larger special orbits under $d_{\mathrm{BV}}$. As a
# consequence, an orbit $\sigma$ is special (`.is_special`) if and only if
# $(\sigma^\vee)^\vee = \sigma$. Passing `"USp_prime"` to `spaltenstein_dual`
# computes $\sigma \mapsto d_{B \to C}\bigl((\sigma \sqcup \{1\})_B\bigr)$
# instead. This variant labels the orbit closure on the Higgs branch of
# $T_\rho^\sigma[\mathrm{USp}'(2n)]$ (`arXiv:1410.1548`).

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
# Consider $N$ D3-branes suspended between NS5-branes with linking partition
# $\rho = [\rho_1, \dots, \rho_{\ell'}]$ and D5-branes with linking partition
# $\sigma$. Writing $\hat{\sigma} = \sigma^T$, whenever the Hanany--Witten
# $s$-rule $\sigma^T > \rho$ (`arXiv:hep-th/9611230`) holds, the worldvolume
# theory $T_\rho^\sigma[\mathrm{SU}(N)]$ flows to a 3d $\mathcal{N}=4$ linear
# quiver of unitary nodes whose gauge ranks $N_j$ and flavor multiplicities
# $M_j$ read
# $$
# N_j = \sum_{i=1}^{j} \hat{\sigma}_i - \sum_{k=1}^{j} \rho_k \, , \qquad
# M_j = \hat{\sigma}_j - \hat{\sigma}_{j+1}
# \qquad (1 \le j \le \ell' - 1) \, .
# \tag{6}
# $$
# Each gauge node has non-negative excess $e_j = \rho_j - \rho_{j+1} \ge 0$.
# Every non-empty $T_\rho^\sigma[\mathrm{SU}(N)]$ quiver is therefore good
# (`arXiv:0807.3720`). Partition pairs violating $\sigma^T > \rho$ break
# supersymmetry, and `t_su` (or `Quiver.t_rho_sigma`) returns an empty quiver.
# Boundary slots with $N_j = 0$ are omitted. For $\rho = [2, 1, 1]$ and
# $\sigma = [2, 2]$ at the boundary of the $s$-rule, for instance, the chain
# shortens to self-mirror $\mathrm{SQED}_2$.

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
# Under 3d mirror symmetry, the linking partitions swap as
# $\rho \leftrightarrow \sigma$. Both the Coulomb branch of
# $T_\rho^\sigma[\mathrm{SU}(N)]$ and the Higgs branch of its mirror
# $T_\sigma^\rho[\mathrm{SU}(N)]$ realize the Slodowy slice
# $\mathcal{S}_\rho = e_\rho + \mathfrak{c}_{\mathfrak{g}}(f_\rho)$ intersected
# with the orbit closure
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
# so that the infrared Coulomb-branch symmetry matches the centralizer
# $\mathfrak{c}_{\mathfrak{sl}_N}(e_\rho)$.
#
# We check the unrefined Hilbert series of both mirror pairs together with the
# centralizer symmetry on $T_{[2,1,1]}^{[1^4]}[\mathrm{SU}(4)]$ below.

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
# ## 9. Orthosymplectic $T_\rho^\sigma[G]$ Quivers and Parity Rounding
#
# Adding O3-planes parallel to the D3-branes produces alternating
# $\mathrm{SO}/\mathrm{USp}$ linear quivers for
# $G \in \{\mathrm{SO}(2n), \mathrm{SO}(2n+1)\}$ and
# $G \in \{\mathrm{USp}(2n), \mathrm{USp}'(2n)\}$ (`arXiv:1410.1548`, Section
# 2), where $\sigma$ is a $G$-partition and $\rho$ is a $G^\vee$-partition. The
# rounding maps `r_o_even`, `r_o_odd`, and `r_usp` satisfy
# $$
# [x]_+ = \min\{2m \in 2\mathbb{Z} : 2m \ge x\} \, , \quad
# [x]_{\tilde{+}} = \min\{2m+1 \in 2\mathbb{Z}+1 : 2m+1 \ge x\} \, , \quad
# [x]_- = \max\{2m \in 2\mathbb{Z} : 2m \le x\} \, ,
# \tag{8}
# $$
# in terms of which the gauge parameters take the form
# $$
# N_j = \left[\delta_j + \sum_{k=j+1}^{\ell'} \rho_k\right]_{\epsilon_j}
# - \sum_{i=j+1}^{\hat{\ell}} \hat{\sigma}_i \, ,
# \tag{9}
# $$
# with $\delta_j$ and $\epsilon_j$ fixed by the O3-plane variant at the $j$-th
# interval. Full $T[\mathrm{SO}(2n+1)]$ and $T[\mathrm{USp}'(2n)]$ quivers
# contain orthogonal nodes of negative excess
# $e_{\mathfrak{so}(k)} = N_f - k + 1 < 0$ and are therefore bad.
#
# Passing `warn=False` or using `mqtools.mute_warnings()` suppresses bad-quiver
# warnings.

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
# Type IIB S-duality exchanges $(\rho, \sigma)$ together with Langlands duality
# $G \leftrightarrow G^\vee$, giving the 3d mirror pairs
# $$
# T_\rho^\sigma[\mathrm{SO}(2n)] \longleftrightarrow
# T_\sigma^\rho[\mathrm{SO}(2n)] \, , \qquad
# T_\rho^\sigma[\mathrm{SO}(2n+1)] \longleftrightarrow
# T_\sigma^\rho[\mathrm{USp}(2n)] \, .
# \tag{10}
# $$
# Here, the global form of the orthogonal gauge nodes enters through the
# magnetic lattice. Summing over integer fluxes (`half_integer=False`) computes
# the Coulomb branch for $\mathrm{SO}(2k)$ nodes and matches the Higgs branch
# of the mirror $\mathrm{SO}$ quiver. Including the cosets
# $(\mathbb{Z} + \frac{1}{2})^k$ (`half_integer=True`) instead gauges
# $\mathrm{Spin}(2k)$ and adds spinorial monopoles at half-integer powers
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
# Let us next test the non-simply-laced pair
# $\mathrm{SO}(5) \leftrightarrow \mathrm{USp}(4)$. For $\rho = [2, 2]$ and
# $\sigma = [1^5]$, both $T_{[2,2]}^{[1^5]}[\mathrm{SO}(5)]$ and its mirror
# $T_{[1^5]}^{[2,2]}[\mathrm{USp}(4)]$ are good ($e \ge 0$ on every node), so
# their Coulomb- and Higgs-branch series on the integer lattice match in both
# directions.
#
# We also verify that $T[\mathrm{USp}(4)]$ reproduces the coefficients
# `[1, 10, 54, 210, 659]` of the nilpotent cone $\mathcal{N}(\mathfrak{so}_5)$
# (`arXiv:1410.1548`, Table 3).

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
# of $T_{\tilde{\rho}}^\sigma[\mathrm{USp}(2n)]$ (`arXiv:1410.1548`, Appendix
# E), namely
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
# Unless specified otherwise, `higgs_hs` integrates over the connected group
# $\mathrm{SO}(N_j)$. On $T_{[4,2]}[\mathrm{USp}'(6)]$,
# $\mathrm{O}(3) \cong \mathrm{SO}(3) \times \mathbb{Z}_2$ acts on
# half-hypermultiplets by $t^{1/2} \mapsto -t^{1/2}$. Its integer-$t$
# coefficients therefore project onto the $\mathrm{O}(3)$-even subring and
# agree with $T_{[3,3,1]}[\mathrm{USp}(6)]$, starting with
# `[1, 21, 216, 1470, 7539]`. Half-integer powers instead count
# $\mathbb{Z}_2$-odd $\varepsilon$-baryons, beginning at $t^{3/2}$ in
# $\Lambda^3_0(\mathbf{6}) = \mathbf{14}'$.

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

# %% [markdown]
# ## 13. Closure Hasse Diagrams and Transverse Slices (`OrbitHasseDiagram`)
#
# Given a nilpotent element $e' \in \mathcal{O}'$ completed to a
# Jacobson--Morozov $\mathfrak{sl}_2$-triple $(e', h', f')$, the Slodowy slice
# transverse to $\mathcal{O}'$ is the affine subspace
# $\mathcal{S}_{\mathcal{O}'} = e' + \mathfrak{c}_{\mathfrak{g}}(f')$, where
# $\mathfrak{c}_{\mathfrak{g}}(f') = \ker(\operatorname{ad}_{f'})$. Each
# covering inclusion $\mathcal{O}' \prec \mathcal{O}$ in the nilpotent cone
# $\mathcal{N}(\mathfrak{g})$ then cuts out a minimal transverse degeneration
# $\mathcal{S}_{\mathcal{O},\mathcal{O}'} = \overline{\mathcal{O}} \cap
# \mathcal{S}_{\mathcal{O}'}$ of quaternionic dimension
# $$
# \dim_{\mathbb{H}}\mathcal{S}_{\mathcal{O},\mathcal{O}'}
# = \frac{1}{2}\!\left(\dim_{\mathbb{C}}\mathcal{O}
# - \dim_{\mathbb{C}}\mathcal{O}'\right) \, ,
# \tag{12}
# $$
# governed by the Kraft--Procesi classification on classical algebras and by
# the exceptional minimal-degeneration tables (arXiv:1502.05770; *Adv. Math.*
# **305**, 2017).
#
# Using `nilpotent_orbit_hasse_diagram`, we construct the slice-labeled closure
# diagram `OrbitHasseDiagram` for any simple Lie algebra. In $F_4$, the
# equidimensional orbits $B_3$ and $C_3$ at $\dim_{\mathbb{C}} = 42$ descend to
# $F_4(a_3)$ through $G_2$ and $4 G_2$, whereas in $\mathrm{SO}(8)$ outer $S_3$
# triality permutes $[5, 1^3]$ with $[4, 4]^{I,II}$ between $[5, 3]$ and
# $[3, 3, 1^2]$.

# %%
ohd_f4 = mqtools.nilpotent_orbit_hasse_diagram("F4")
ohd_so8 = mqtools.nilpotent_orbit_hasse_diagram("SO(8)")

f4_to_a3 = [e for e in ohd_f4.edges if e[1] == "F4(a3)"]
so8_triality = [e for e in ohd_so8.edges if e[0] == "[5, 3]"]
print(
    f"F4 OrbitHasseDiagram   : {len(ohd_f4.nodes)} orbits, "
    f"{len(ohd_f4.edges)} transitions | into F4(a3): {f4_to_a3}"
)
print(
    f"SO(8) OrbitHasseDiagram: {len(ohd_so8.nodes)} orbits, "
    f"{len(ohd_so8.edges)} transitions | from [5, 3]: {so8_triality}"
)

fig_ohd, axes_ohd = plt.subplots(1, 2, figsize=(13.4, 8.8))
ohd_f4.plot(
    ax=axes_ohd[0],
    layout="dimension",
    node_size=420,
    title="F4 Nilpotent Cone with Exceptional Slice Labels",
)
ohd_so8.plot(
    ax=axes_ohd[1],
    layout="dimension",
    node_size=420,
    title="SO(8) Nilpotent Cone with Kraft--Procesi Slices",
)
fig_ohd.tight_layout()
plt.show()

# %% [markdown]
# ## 14. Special Pieces and Lusztig--Spaltenstein Special Duality
#
# Let us next partition $\mathcal{N}(\mathfrak{g})$ into Lusztig's special
# pieces. Every special orbit $\mathcal{O}_{\mathrm{sp}}$ heads a piece
# (`orb.special_piece()`) formed by $\mathcal{O}_{\mathrm{sp}}$ and all
# non-special orbits having $\mathcal{O}_{\mathrm{sp}}$ as their smallest
# dominating special parent. This piece is governed by Lusztig's quotient
# (`orb.lusztig_quotient`), which takes the form
# $\bar{A}(\mathcal{O}_{\mathrm{sp}}) \cong (S_2)^k$ ($k \ge 0$) in classical
# algebras ($k = 0$ throughout $A_r$) and lies in $\{1, S_2, S_3, S_4, S_5\}$ in
# exceptional algebras. Whereas $d_{\mathrm{BV}}$ collapses the whole piece onto
# $d_{\mathrm{BV}}(\mathcal{O}_{\mathrm{sp}})$, the special duality map
# $d_{\mathrm{SD}}$ (`orb.special_dual()`, arXiv:2603.22433) pairs orbits
# between dual special pieces whenever both pieces have equal cardinality
# (returning `None` on non-special orbits when the dual piece is smaller),
# satisfying
# $$
# d_{\mathrm{SD}}\!\left(d_{\mathrm{SD}}(\mathcal{O})\right)
# = \mathcal{O} \, , \qquad
# \mathcal{O}\text{ special} \implies
# d_{\mathrm{SD}}(\mathcal{O}) = d_{\mathrm{BV}}(\mathcal{O}) \, .
# \tag{13}
# $$
# In $F_4$, the five-orbit piece of $F_4(a_3)$ has $\bar{A} = S_4$ and maps to
# itself orbit by orbit. On the other hand, $d_{\mathrm{SD}}$ exchanges
# $3A_1 \leftrightarrow A_5$ in $E_6$ and maps $[2, 2, 1^3]$ in
# $\mathrm{SO}(7)$ to $[4, 1, 1]$ in $\mathrm{USp}(6)$, while $[5, 3, 3, 1, 1]$
# in $\mathrm{SO}(13)$ carries $\bar{A} = S_2 \times S_2$ and $[2, 1^4]$ in
# $\mathrm{USp}(6)$ returns `None`.

# %%
orb_f4_a3 = mqtools.get_nilpotent_orbit("F4", "F4(a3)")
for orb_p in orb_f4_a3.special_piece():
    sd_p = orb_p.special_dual()
    print(
        f"F4 {orb_p.label:8s} (dim={orb_p.dim:2d}, "
        f"A_bar={orb_p.lusztig_quotient}, comp={orb_p.component_group}) "
        f"-> d_SD={sd_p.label if sd_p is not None else 'None'}"
    )

orb_e6_3a1 = mqtools.get_nilpotent_orbit("E6", "3A1")
sd_e6_3a1 = orb_e6_3a1.special_dual()
orb_so7_ns = mqtools.get_nilpotent_orbit("SO(7)", [2, 2, 1, 1, 1])
sd_so7 = orb_so7_ns.special_dual()
orb_so13_sp = mqtools.get_nilpotent_orbit("SO(13)", [5, 3, 3, 1, 1])
orb_usp6_unmatched = mqtools.get_nilpotent_orbit("USp(6)", [2, 1, 1, 1, 1])
print(
    f"E6 3A1 -> d_BV={orb_e6_3a1.spaltenstein_dual().label}, "
    f"d_SD={sd_e6_3a1.label if sd_e6_3a1 else None} | "
    f"SO(13) [5,3^2,1^2] A_bar={orb_so13_sp.lusztig_quotient}"
)
print(
    f"SO(7) {orb_so7_ns.label} -> d_SD={sd_so7.algebra}:"
    f"{sd_so7.label if sd_so7 else None} | "
    f"USp(6) [2,1^4] d_SD={orb_usp6_unmatched.special_dual()}"
)
mqtools.plot_dynkins(
    [orb_e6_3a1, sd_e6_3a1, orb_so7_ns, sd_so7],
    titles=[
        "E6: 3A1",
        "E6 d_SD: A5",
        "SO(7): [2,2,1^3]",
        "USp(6) d_SD: [4,1^2]",
    ],
    cols=4,
    highlight_nonzero=True,
    title="Non-Special Nilpotent Orbit Pairs Exchanged by d_SD",
)

# %% [markdown]
# ## 15. Slodowy Intersection Quivers (`slodowy_quiver` and `magnetic_quiver`)
#
# For supported dominating pairs $\mathcal{O}_{\mathrm{top}} \ge
# \mathcal{O}_{\mathrm{bot}}$, `slodowy_quiver` constructs a 3d $\mathcal{N}=4$
# quiver realizing the Slodowy intersection
# $\mathcal{S}_{\mathrm{top},\mathrm{bot}} =
# \overline{\mathcal{O}}_{\mathrm{top}} \cap
# \mathcal{S}_{\mathcal{O}_{\mathrm{bot}}}$ on its Coulomb branch
# (`quiver_type="magnetic"`) or Higgs branch (`quiver_type="electric"`), while
# `orb.magnetic_quiver()` specializes to $\mathcal{O}_{\mathrm{bot}} = \{0\}$.
# In classical algebras, this covers all dominating pairs in $A_r$ through
# $T_\rho^\sigma[\mathrm{SU}(r+1)]$, together with special
# $\mathcal{O}_{\mathrm{top}}$ pairs, minimal orbit closures, and elementary
# covering slices in $B_r$, $C_r$, and $D_r$ (arXiv:1807.02521). In exceptional
# algebras, it covers minimal nilpotent orbits, all $G_2$ orbits (returning the
# normalization on the non-normal orbit $\tilde{A}_1$, arXiv:2603.22433),
# height-$2$ exceptional orbits (arXiv:1709.05818), and single-cone covering
# slices.
#
# We compare the magnetic and electric realizations of
# $\mathcal{S}_{[3,1],[2,1,1]}(\mathfrak{sl}_4)$ below, together with the
# magnetic quivers of $G_2(a_1)$ in $G_2$ and $[3, 1^3]$ in $\mathrm{SO}(6)$.

# %%
q_slod_mag = mqtools.slodowy_quiver("SU(4)", [3, 1], [2, 1, 1])
q_slod_el = mqtools.slodowy_quiver(
    "SU(4)", [3, 1], [2, 1, 1], quiver_type="electric"
)
q_g2_subreg = mqtools.get_nilpotent_orbit("G2", "G2(a1)").magnetic_quiver()
q_so6_min = mqtools.get_nilpotent_orbit(
    "SO(6)", [3, 1, 1, 1]
).magnetic_quiver()

print(
    f"SU(4) S_[3,1],[2,1^2] : mag CB={q_slod_mag.dim_cb}, "
    f"elec HB={q_slod_el.dim_hb}, "
    f"HS match={q_slod_mag.coulomb_hs(order=3) == q_slod_el.higgs_hs(order=3)}"
)
print(
    f"G2(a1) magnetic quiver: CB={q_g2_subreg.dim_cb}, "
    f"t^1={q_g2_subreg.coulomb_hs(order=1).coeff(1)} | "
    f"SO(6) [3,1^3]: CB={q_so6_min.dim_cb}"
)

mqtools.plot_quivers(
    {
        "SU(4) S_[3,1],[2,1^2] (CB=2)": q_slod_mag,
        "G2 Orbit G2(a1) (CB=5)": q_g2_subreg,
        "SO(6) Orbit [3,1^3] (CB=4)": q_so6_min,
    },
    label="algebra",
    node_size=430,
    font_size=7,
    title="Slodowy Intersection and Orbit-Closure Magnetic Quivers",
)

# %% [markdown]
# ## 16. Direct Slodowy-Slice and $T_\rho^\sigma(G^\vee)$ Coulomb Series
#
# Even when a nilpotent transverse slice
# $\mathcal{S}_{\mathcal{N}, \rho}^{G} = \mathcal{N}_G \cap \mathcal{S}_\rho$
# lacks a Lagrangian magnetic quiver, `slodowy_slice_hs` computes its Hilbert
# series for classical and exceptional Lie algebras from the Kazhdan-graded
# Kostant factor $K_\rho^G(\mathbf{y}; t)$. In $G_2$, the subregular slice at
# $G_2(a_1)$ is $\mathbb{C}^2 / \mathfrak{S}_3$. On the other hand,
# `t_rho_sigma_coulomb_hs` computes the Coulomb series of
# $T_\rho^\sigma(G^\vee)$ from dual Hall--Littlewood polynomials and delegates
# non-representable orthosymplectic cases at zero background flux to the Higgs
# branch of the 3d mirror, so that $\rho = [1^4]$ in $G^\vee = \mathrm{SO}(5)$
# gives
# $$
# \mathrm{HS}_{\mathcal{C}}\!\left(T_{[1^4]}(\mathrm{SO}(5)); t\right)
# = \mathrm{HS}_{\mathcal{H}}\!\left(T[\mathrm{USp}(4)]; t\right)
# = 1 + 10 t + 54 t^2 + O(t^3) \, . \tag{14}
# $$
#
# Let us check both series below. Tutorial 21 covers non-zero background
# fluxes, dual Hall--Littlewood polynomials
# $\widehat{Q}_{\sigma, G}^{\mathbf{n}}$, and exceptional
# $T_\rho^\sigma(G^\vee)$ blocks in full.

# %%
hs_g2_slice = mqtools.slodowy_slice_hs("G2", "G2(a1)", order=4, refined=False)
hs_so5_cb = mqtools.t_rho_sigma_coulomb_hs(
    "SO(5)", [1] * 4, order=2, refined=False
)
q_t_usp4 = mqtools.t_rho_sigma(algebra="USp", n=4)
hs_usp4_hb = q_t_usp4.higgs_hs(order=2, refined=False)

print(f"Slodowy slice (G2, G2(a1)) : {hs_g2_slice}")
print(
    f"T_[1^4](SO(5)) CB          : {hs_so5_cb} "
    f"(matches T[USp(4)] HB = {hs_so5_cb == hs_usp4_hb})"
)
hs_so5_cb  # noqa: B018
