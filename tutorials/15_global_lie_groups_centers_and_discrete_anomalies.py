"""Tutorial 15: Global Lie groups, centers, and discrete 't Hooft anomalies."""

# %% [markdown]
# # Tutorial 15: Global Lie Groups, Centers, and Discrete 't Hooft Anomalies
#
# > **Execution Setup (`uv` Virtual Environment)**: To run this notebook in
# > JupyterLab, classic Jupyter Notebook, or an IDE (VS Code, Cursor,
# > Antigravity, PyCharm), select the **"Python 3 (mqtools)"** kernel or point
# > the notebook interpreter to `./.venv/bin/python` (register the kernel once
# > via `uv run python -m ipykernel install --user --name mqtools`, or launch
# > `uv run --with jupyterlab jupyter lab`; see `00_configure_mqtools.ipynb`).
# > To execute the companion script from the terminal, run:
# > ```bash
# > uv run python \
# >   tutorials/15_global_lie_groups_centers_and_discrete_anomalies.py
# > ```
#
# Building on the Kac automorphism and Chevalley lift machinery of
# **Tutorial 14**, this tutorial explores the global topology of compact Lie
# groups $G = \widetilde{G} / Z_{\text{quot}}$ and their cohomological
# lifting obstructions:
#
# 1. **Global Compact Lie Groups $G = \widetilde{G} / Z_{\text{quot}}$**: The
#    Smith normal form of the Cartan matrix determines the universal-cover
#    center $Z(\widetilde{G}) \cong P^\vee / Q^\vee$, enumerating all global
#    forms $G$, their fundamental groups $\pi_1(G) \cong Z_{\text{quot}}$,
#    representation selection rules, and $G$-conjugacy classes of torsion
#    homomorphisms $\mathrm{Hom}(\mathbb{Z}_N, G) / \mathrm{Ad}_G$.
# 2. **Stiefel--Whitney Obstructions and Discrete 't Hooft Anomalies**:
#    Pulling back the universal characteristic class
#    $\widetilde{w}_2 \in H^2(BG, \pi_1(G))$ along $\varphi: H \to G$ diagnoses
#    whether $\varphi$ lifts anomaly-free to $\widetilde{G}$.

# %%
import mqtools as mq


# %% [markdown]
# ---
#
# ## Block 1: Centers, Fundamental Groups, and Global Compact Lie Groups
#
# ### 1.1 Smith Normal Form of the Center $Z(\widetilde{G}) \cong P^\vee/Q^\vee$
#
# For a compact simply-connected semisimple Lie group $\widetilde{G}$, the
# center $Z(\widetilde{G})$ equals the quotient of the coweight lattice
# $P^\vee = \bigoplus_{i=1}^r \mathbb{Z}\omega_i^\vee$ by the coroot lattice
# $Q^\vee = \bigoplus_{j=1}^r \mathbb{Z}\alpha_j^\vee$. Since
# $\alpha_j^\vee = \sum_{i=1}^r A_{ij}\omega_i^\vee$ in the Bourbaki pairing
# $A_{ij} = \langle \alpha_i, \alpha_j^\vee \rangle$, the integer Smith normal
# form $U A V = S = \mathrm{diag}(d_1, \dots, d_r)$ gives
#
# $$\begin{equation}
# Z(\widetilde{G}) \cong P^\vee / Q^\vee \cong \mathbb{Z}^r / A\mathbb{Z}^r
# \cong \bigoplus_{d_q > 1} \mathbb{Z}_{d_q}, \qquad
# \chi_\Lambda(z) = \exp\!\bigl(2\pi i\,\langle \Lambda, c_z \rangle\bigr),
# \tag{1}
# \end{equation}$$
#
# where $\langle \Lambda, c_z \rangle \equiv (\Lambda^{\mathsf{T}} V) S^{-1}
# (U c_z) \pmod 1$ is the exact fractional central charge of an irreducible
# representation $V(\Lambda)$ on the coweight representative $c_z \in P^\vee$.

# %%
# 1. Exact center arithmetic, coweight projection, and character phases
for spec in ["SU(4)", "Spin(10)", "Spin(12)", "E6", "E8", "SU(6) + SU(4)"]:
    c_obj = mq.center_of(spec)
    print(
        f"Z({spec:13s}) = {c_obj.group_name:9s} "
        f"(order={c_obj.order:2d}, minuscule_nodes={c_obj.minuscule_nodes})"
    )

z_d6 = mq.center_of("D6")
assert z_d6.invariant_factors == (2, 2) and len(z_d6.subgroups()) == 5
e1, e2 = (1, 0), (0, 1)
e_sum = z_d6.add(e1, e2)
assert e_sum == (1, 1) and z_d6.scale(2, e_sum) == z_d6.identity
assert z_d6.element_order(e_sum) == 2
cw_sum = z_d6.coweight_representative(e_sum)
assert z_d6.project_coweight(cw_sum) == e_sum

# Fractional central phase of the E6 fundamental 27 under the Z3 generator
z_e6 = mq.parse_algebra("E6").center()
gen_e6 = (1,)
phase_27 = z_e6.character_phase(mq.irrep("E6", "27"), gen_e6)
phase_78 = z_e6.character_phase(mq.irrep("E6", "78"), gen_e6)
print(f"\nE6 Z3 phase on 27: {phase_27}, on adjoint 78: {phase_78}")
assert str(phase_27) in {"1/3", "2/3"} and phase_78 == 0
mq.center_of("E6")

# %% [markdown]
# ### 1.2 Global Forms $G = \widetilde{G}/Z_{\text{quot}}$ and Torsion Classes
#
# Every subgroup $Z_{\text{quot}} \le Z(\widetilde{G})$ defines a connected
# compact global Lie group $G = \widetilde{G} / Z_{\text{quot}}$ with
#
# $$\begin{equation}
# \pi_1(G) \cong Z_{\text{quot}}, \qquad
# Z(G) \cong Z(\widetilde{G}) / Z_{\text{quot}},
# \tag{2}
# \end{equation}$$
#
# admitting precisely those representations $V(\Lambda)$ whose central phase
# Eq. (1) vanishes on all $z \in Z_{\text{quot}}$. Moreover, inner torsion
# homomorphisms $\varphi: \mathbb{Z}_N \to G$ correspond to untwisted Kac
# tuples $\mathbf{s} = (s_0, s_1, \dots, s_r)$ whose coweight
# $c(\mathbf{s}) = \sum_{i=1}^r s_i \omega_i^\vee$ projects into
# $Z_{\text{quot}} \le P^\vee / Q^\vee$, modulo the alcove action of
# $\Omega_G = \{\omega \in \Omega(\mathfrak{g}) : z_\omega \in
# Z_{\text{quot}}\}$.

# %%
# 2. All 5 global forms of so(8), triality classes, and selection rules
forms_d4 = mq.global_forms("SO(8)")
iso_d4 = mq.global_forms("SO(8)", up_to_isomorphism=True)
iso_d6 = mq.global_forms("SO(12)", up_to_isomorphism=True)
print("=== All 5 Global Forms of so(8) and Admissible 8-Dim Irreps ===")
test_reps = ["8_v", "8_s", "8_c", "28"]
for grp in forms_d4:
    allowed = [r for r in test_reps if grp.admits_representation(r)]
    print(
        f"  {grp.standard_name:8s} | pi_1 = {grp.fundamental_group_name:7s} | "
        f"Z(G) = {grp.center_name:7s} | admits = {allowed}"
    )

assert len(forms_d4) == 5 and len(iso_d4) == 3 and len(iso_d6) == 4
assert forms_d4[0] == mq.simply_connected_group("D4")
assert forms_d4[-1] == mq.adjoint_group("D4")

# Low-rank classical coincidences and outer chirality isomorphism
assert mq.lie_group("SO(6)") != mq.lie_group("SU(4)/Z2")
assert mq.lie_group("SO(6)").is_isomorphic_to("SU(4)/Z2")
assert mq.lie_group("Spin(5)").is_isomorphic_to("USp(4)")
assert mq.lie_group("Ss(12)").is_isomorphic_to("Sc(12)")
assert not mq.lie_group("SO(12)").is_isomorphic_to("Ss(12)")

# Tensor product RepSum & diagonal semisimple global quotient selection rules
s8 = mq.irrep("SO(8)", "8_s")
so8 = mq.lie_group("SO(8)")
assert not so8.admits_representation(s8)
assert so8.admits_representation(s8 * s8)  # 8_s x 8_s = 35_s + 28 + 1

so4 = mq.lie_group("SO(4)")
assert so4.allows_representation(((1,), (1,)))
assert not so4.allows_representation(((1,), (0,)))

diag_grp = mq.lie_group("(SU(6) x SU(4))/Z2")
bf_6_4 = mq.irrep("SU(6) + SU(4)", ((1, 0, 0, 0, 0), (1, 0, 0)))
f_6_1 = mq.irrep("SU(6) + SU(4)", ((1, 0, 0, 0, 0), (0, 0, 0)))
assert diag_grp.admits_representation(bf_6_4)
assert not diag_grp.admits_representation(f_6_1)

# Compare Hom(Z2, G) / Ad_G across Spin(8), SO(8), and PSO(8)
for g_name in ["Spin(8)", "SO(8)", "PSO(8)"]:
    g_obj = mq.lie_group(g_name)
    t_homs = g_obj.torsion_homomorphisms(2)
    assert t_homs == mq.kac_automorphisms("D4", 2, conjugacy=g_obj)
    print(
        f"Hom(Z2, {g_name:7s})/Ad : {len(t_homs)} classes -> "
        f"{[h.kac_labels for h in t_homs]}"
    )
assert [
    len(mq.lie_group(n).torsion_homomorphisms(2))
    for n in ["Spin(8)", "SO(8)", "PSO(8)"]
] == [1, 3, 4]
mq.lie_group("(SU(6) x SU(4))/Z2")

# %% [markdown]
# ---
#
# ## Block 2: Stiefel--Whitney Obstructions and Discrete 't Hooft Anomalies
#
# ### 2.1 Central Extension Exact Sequence and Degree-2 Cohomology Pullback
#
# A global compact Lie group $G = \widetilde{G} / Z_{\text{quot}}$ sits in the
# central extension short exact sequence
#
# $$\begin{equation}
# 1 \longrightarrow Z_{\text{quot}} \longrightarrow \widetilde{G}
# \stackrel{\pi}{\longrightarrow} G \longrightarrow 1, \qquad
# Z_{\text{quot}} \cong \pi_1(G),
# \tag{3}
# \end{equation}$$
#
# classified by a universal second Stiefel--Whitney / Brauer class
# $\widetilde{w}_2 \in H^2(BG, Z_{\text{quot}})$. Given an inner discrete
# symmetry homomorphism $\varphi: \mathbb{Z}_N \to G$ represented by a coweight
# $c \in P^\vee$ via $\widetilde{\eta}(1) = \exp(2\pi i c / N) \in
# \widetilde{G}$, closure inside $G$ requires $[c] = \widetilde{\eta}(1)^N \in
# Z_{\text{quot}}$. Because shifting the lift $\widetilde{\eta}(1) \mapsto
# \widetilde{\eta}(1)\,z$ by any $z \in Z_{\text{quot}}$ shifts $[c] \mapsto
# [c] + N z$, the cohomological lifting obstruction is the coset
#
# $$\begin{equation}
# \varphi^* \widetilde{w}_2 = \bigl[[c]\bigr] \in
# H^2\bigl(B\mathbb{Z}_N, Z_{\text{quot}}\bigr) \cong
# Z_{\text{quot}} \big/ \bigl(N \cdot Z_{\text{quot}}\bigr).
# \tag{4}
# \end{equation}$$
#
# The morphism lifts to a genuine homomorphism $\widetilde{\varphi}:
# \mathbb{Z}_N \to \widetilde{G}$ (`lifts_to_simply_connected=True`, aliased as
# `is_anomaly_free=True`) if and only if $[c] \in Z_{\text{quot}}$
# (`lands_in_group=True`) and $[c] \in N \cdot Z_{\text{quot}}$
# (`has_cohomological_obstruction=False`).
#
# > **Scope & Physical Interpretation (`arXiv:1412.5148`, `arXiv:1712.09542`,
# > `arXiv:2105.08724`, `arXiv:2305.08185`, `arXiv:2609.20917`)**:
# > 1. **Closure vs. Cohomology (`lands_in_group` vs.
# >    `has_cohomological_obstruction`)**: When `lands_in_group=False` (e.g. an
# >    adjoint involution lifted to simply-connected `Spin(10)`, where
# >    $\pi_1 = 1$ and $H^2 = 1$), `is_anomaly_free` evaluates to `False`
# >    because the lift has order $4 > 2$ in `Spin(10)`, whereas
# >    `has_cohomological_obstruction` is `False`.
# > 2. **Central-Extension Obstruction vs. QFT Anomalies**: Eq. (4) is a
# >    group-extension lifting obstruction rather than a standalone spin-bordism
# >    invariant in $\mathrm{Hom}(\Omega_{d+1}^{\mathrm{Spin}}(BH),
# >    \mathrm{U}(1))$ (and `lifting_obstruction` does not inspect 3d quiver
# >    matter). Physically, $\varphi^*\widetilde{w}_2 \neq 0$ diagnoses a
# >    projective representation phase on matter charged under $Z_{\text{quot}}$,
# >    a mixed 0-form/1-form anomaly when $G$ is gauged, or a 5d mixed anomaly
# >    $\int_{M_6} w_2(G)\,(c_2(R) \bmod n)$ with $\mathrm{SU}(2)_R$
# >    (`arXiv:2305.08185`, `arXiv:2609.20917`).
# > 3. **Outer Automorphisms & Non-Cyclic Diagram Subgroups**: Passing a
# >    diagram symmetry subgroup $H \subseteq \mathrm{Aut}(\hat{D}_{\mathfrak{g}})$
# >    restricts to the inner subgroup $H_{\text{inn}} = H \cap
# >    \Omega(\mathfrak{g})$ (ignoring the outer quotient $H/H_{\text{inn}}$)
# >    and checks cyclic element pullbacks individually when $H_{\text{inn}}$ is
# >    non-cyclic, emitting an `MqtoolsWarning` in both cases (suppressible via
# >    `warn=False` or `with mq.mute_warnings():`).

# %%
# 1. PSU(3), SU(3), and E6/Z3: affine 3-cycles vs. fractional Kac shifts
obs_psu3_diag = mq.lifting_obstruction((1, 1, 1), "PSU(3)")
obs_psu3_frac1 = mq.lifting_obstruction((2, 1, 0), "PSU(3)")
obs_psu3_frac2 = mq.lifting_obstruction((2, 0, 1), "PSU(3)")
print("=== PSU(3) Z3 Lifting Obstructions in H^2(BZ3, Z3) = Z3 ===")
for lbl, obs in [
    ("Affine 3-cycle s=(1,1,1)", obs_psu3_diag),
    ("Fractional shift s=(2,1,0)", obs_psu3_frac1),
    ("Fractional shift s=(2,0,1)", obs_psu3_frac2),
]:
    print(
        f"  {lbl:26s}: class={obs.obstruction_class}, "
        f"order={obs.obstruction_order}, anomaly_free={obs.is_anomaly_free}"
    )

assert obs_psu3_diag.is_anomaly_free and obs_psu3_diag.obstruction_order == 1
assert obs_psu3_frac1.is_anomalous and obs_psu3_frac1.obstruction_order == 3
assert obs_psu3_frac1.obstruction_class != obs_psu3_frac2.obstruction_class

# Coprime order N=2 on PSU(3): H^2(BZ2, Z3) = Z3 / 2*Z3 = 1 (trivial), whereas
# the same Kac tuple s=(1,1,0) does not even close inside SU(3)!
obs_z2_psu3 = mq.stiefel_whitney_obstruction((1, 1, 0), "PSU(3)")
obs_z2_su3 = mq.lifting_obstruction((1, 1, 0), "SU(3)")
assert obs_z2_psu3.cohomology_group_name == "1" and obs_z2_psu3.is_anomaly_free
assert not obs_z2_su3.lands_in_group and obs_z2_su3.obstruction_order is None

# E6/Z3: wreathing E6^(1) by full S3 diagram group vs. fractional Kac shift
q_e6 = mq.affine_dynkin_quiver("E6")
obs_e6_s3 = mq.lifting_obstruction(q_e6.symmetries, "E6/Z3", quiver=q_e6)
kac_e6_frac = mq.kac_automorphism("E6", (2, 1, 0, 0, 0, 0, 0), slansky=True)
obs_e6_frac = kac_e6_frac.lifting_obstruction("E6/Z3")
print("\n" + obs_e6_frac.summary())
assert obs_e6_s3.inner_subgroup_order == 3
assert obs_e6_s3.outer_quotient_order == 2
assert obs_e6_s3.is_anomaly_free
assert obs_e6_frac.is_anomalous and obs_e6_frac.obstruction_order == 3

# %% [markdown]
# ### 2.2 Orthogonal Trivialization, Chirality Duality, and Diagonal Quotients
#
# Three subtler gauge-theoretic phenomena follow directly from Eq. (4):
#
# 1. **Anomaly Trivialization Under Further Quotienting ($\mathrm{SO}(10) \to
#    \mathrm{PSO}(10)$)**: On $D_5^{(1)}$, the inner $\mathbb{Z}_2$ diagram
#    involution (`D4 + U1`, Kac $\mathbf{s} = (1, 1, 0, 0, 0, 0)$) has defect
#    $[c] = (2,) \in Z(\mathrm{Spin}(10)) \cong \mathbb{Z}_4$. In
#    $\mathrm{SO}(10)$ ($Z_{\text{quot}} = \{0, 2\} \cong \mathbb{Z}_2$),
#    $2 \cdot Z_{\text{quot}} = \{0\}$, so $[c]$ carries a non-trivial
#    $\mathbb{Z}_2$ anomaly. Passing to $\mathrm{PSO}(10)$ enlarges
#    $Z_{\text{quot}}$ to $\mathbb{Z}_4$, where
#    $2 \cdot \mathbb{Z}_4 = \{0, 2\}$
#    absorbs $[c] = (2,)$ via a spinor center shift! By contrast, the order-$4$
#    inner $\mathbb{Z}_4$ diagram generator (`A1^4 + U1`,
#    $\mathbf{s} = (1, 1, 0, 0, 1, 1)$) also has $[c] = (2,) \notin
#    4 \cdot \mathbb{Z}_4 = \{0\}$ and remains obstructed even in
#    $\mathrm{PSO}(10)$.
# 2. **Semispinor Chirality Duality ($\mathrm{Ss}(12)$ vs. $\mathrm{Sc}(12)$)**:
#    On $D_6$ ($Z(\mathrm{Spin}(12)) \cong \mathbb{Z}_2 \times \mathbb{Z}_2$),
#    the two spinor diagram involutions exchange which semispinor global group
#    they close into, while the full Klein four-group $\Omega(D_6)$ triggers
#    three non-trivial `cyclic_obstructions` in $\mathrm{PSO}(12)$.
# 3. **Diagonal Composite Quotients**: On $G = (\mathrm{SU}(3) \times
#    \mathrm{SU}(2)) / \mathbb{Z}_6$, simultaneous factor Kac tuples couple in
#    $H^2(B\mathbb{Z}_6, \mathbb{Z}_6) \cong \mathbb{Z}_6$.

# %%
# 2. SO(10) vs. PSO(10) on D5^(1), Ss(12)/Sc(12) chirality, & (SU(3)xSU(2))/Z6
hom_d5 = mq.canonical_automorphism_lift("D5")
print("=== D5^(1) Diagram Subgroups: SO(10) vs. PSO(10) Anomalies ===")
for sg in hom_d5.conjugacy_classes_of_subgroups():
    f_alg = hom_d5.fixed_point_subalgebra(sg)
    o_so = hom_d5.lifting_obstruction(sg, "SO(10)")
    o_pso = hom_d5.lifting_obstruction(sg, "PSO(10)")
    print(
        f"  {sg.name:7s} (ord {sg.order}) -> {f_alg:22s} | "
        f"SO(10) free={str(o_so.is_anomaly_free):5s} "
        f"cls={str(o_so.obstruction_class):4s} | "
        f"PSO(10) free={str(o_pso.is_anomaly_free):5s} "
        f"cls={o_pso.obstruction_class}"
    )
    if sg.name == "Z2" and hom_d5.is_inner(sg):
        assert o_so.is_anomalous and o_pso.is_anomaly_free
    if sg.name == "Z4":
        assert o_so.is_anomalous and o_pso.is_anomalous
        assert o_pso.obstruction_order == 2

# Semispinor chirality duality on D6: Ss(12) vs. Sc(12) and full Klein V4
hom_d6 = mq.canonical_automorphism_lift("D6")
vec_inv = [(0, 1), (5, 6)]
spin_invs = [
    cyc
    for cyc in hom_d6.inner_group
    if len(cyc) > 0 and [tuple(c) for c in cyc] != vec_inv
]
ss12, sc12 = mq.lie_group("Ss(12)"), mq.lie_group("Sc(12)")
assert [ss12.lifting_obstruction(c).lands_in_group for c in spin_invs] != [
    sc12.lifting_obstruction(c).lands_in_group for c in spin_invs
]
obs_v4_pso12 = hom_d6.lifting_obstruction(hom_d6.inner_group, "PSO(12)")
assert len(obs_v4_pso12.cyclic_obstructions) == 3 and obs_v4_pso12.is_anomalous
assert obs_v4_pso12.cohomology_group_name == "Z2 x Z2"

# Diagonal semisimple quotient G = (SU(3) x SU(2)) / Z6
g_su3_su2 = mq.lie_group("(SU(3) x SU(2))/Z6")
obs_comp_anom = g_su3_su2.lifting_obstruction([(4, 2, 0), (5, 1)])
obs_comp_free = g_su3_su2.lifting_obstruction([(2, 2, 2), (4, 2)])
print(
    f"\n(SU(3)xSU(2))/Z6 [(4,2,0),(5,1)]: "
    f"class={obs_comp_anom.obstruction_class}, "
    f"order={obs_comp_anom.obstruction_order}, "
    f"free={obs_comp_anom.is_anomaly_free}"
)
print(
    f"(SU(3)xSU(2))/Z6 [(2,2,2),(4,2)]: "
    f"class={obs_comp_free.obstruction_class}, "
    f"order={obs_comp_free.obstruction_order}, "
    f"free={obs_comp_free.is_anomaly_free}"
)
assert obs_comp_anom.is_anomalous
assert obs_comp_anom.cohomology_group_name == "Z6"
assert obs_comp_free.is_anomaly_free

# Partial Z_2 central quotient on a Coulomb branch magnetic lattice:
q_c4_cq = mq.Quiver(
    ["U(1)", "U(2)", "SU(2)", "U(2)", "U(1)"],
    [(0, 1, 1), (1, 2, 1), (3, 2, (1, 2, 1)), (4, 1, (1, 2, 1))],
)
hs_cq_int = q_c4_cq.coulomb_hs(
    order=2, decoupling_node=False, half_integer=False
).to_list()
hs_cq_half = q_c4_cq.coulomb_hs(
    order=2,
    decoupling_node=False,
    half_integer={0: 0, 1: 0, 2: 0, 3: 1, 4: 1},
).to_list()
print(
    f"\nPartial Z_2 central quotient on C_4 quiver (nodes 3, 4 shifted by 1/2):"
    f"\n  Integer coset     : {hs_cq_int}"
    f"\n  Half-integer coset: {hs_cq_half}"
)
g_su3_su2.lifting_obstruction([(4, 2, 0), (5, 1)])
