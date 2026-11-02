"""Tutorial 12: Lie automorphisms, global Lie groups, and 't Hooft anomalies."""

# %% [markdown]
# # Tutorial 12: Lie Automorphisms, Global Lie Groups, and Discrete Anomalies
#
# A semisimple Lie algebra $\mathfrak{g}$ determines the local Lie bracket of
# conserved symmetry currents, but physical gauge and global symmetries depend
# on discrete and topological data beyond $\mathfrak{g}$ alone:
#
# 1. **Twisted Affine Kac--Moody Algebras $\mathfrak{g}^{(\ell)}$**: Outer
#    diagram automorphisms of order $\ell \in \{1, 2, 3\}$ fold $\mathfrak{g}$
#    into twisted affine extensions with generalized Cartan matrices
#    $\widetilde{A}^{(\ell)}$, Kac marks $a_i$, and dual comarks $a_i^\vee$.
# 2. **Kac's Classification of Finite-Order Automorphisms**: Every order-$N$
#    automorphism $\sigma \in \mathrm{Aut}(\mathfrak{g})$ corresponds up to
#    conjugacy to a tuple of non-negative integers $\mathbf{s} = (s_0, \dots,
#    s_m)$ on an affine Kac diagram satisfying
#    $N = \ell \sum_{i=0}^m a_i s_i$.
# 3. **Global Compact Lie Groups $G = \widetilde{G} / Z_{\text{quot}}$**: The
#    Smith normal form of the Cartan matrix determines the universal-cover
#    center $Z(\widetilde{G}) \cong P^\vee / Q^\vee$, enumerating all global
#    forms $G$, their fundamental groups $\pi_1(G) \cong Z_{\text{quot}}$,
#    representation selection rules, and $G$-conjugacy classes of torsion
#    homomorphisms $\mathrm{Hom}(\mathbb{Z}_N, G) / \mathrm{Ad}_G$.
# 4. **Canonical Chevalley Lift $\widehat{\rho}$ and Wreathed Quivers**:
#    Carter's torsion-free lift
#    $\widehat{\rho}: \mathrm{Aut}(\widetilde{D}(\mathfrak{g})) \hookrightarrow
#    \mathrm{Aut}(\mathfrak{g})$ projects $\mathfrak{g}$ onto the exact
#    fixed-point subalgebra $\mathfrak{g}^{\widehat{\rho}(H)}$ governing the
#    $t^1$ Noether current algebra of $H$-wreathed $3\mathrm{d}\ \mathcal{N}=4$
#    affine Dynkin magnetic quivers.
# 5. **Stiefel--Whitney Obstructions and Discrete 't Hooft Anomalies**:
#    Pulling back the universal characteristic class
#    $\widetilde{w}_2 \in H^2(BG, \pi_1(G))$ along $\varphi: H \to G$ diagnoses
#    whether $\varphi$ lifts anomaly-free to $\widetilde{G}$.
#
# Every calculation below runs strictly through the flat top-level `mqtools`
# namespace without external scientific imports or internal container classes.

# %%
import mqtools as mq


# %% [markdown]
# ---
#
# ## Block 1: Untwisted and Twisted Affine Kac--Moody Diagrams
#
# ### 1.1 Generalized Cartan Matrices, Kac Marks, and Dual Comarks
#
# For a simple Lie algebra $\mathfrak{g}$, an outer diagram automorphism
# $\vartheta \in \mathrm{Out}(\mathfrak{g})$ of order $\ell \in \{1, 2, 3\}$
# generates the twisted affine Kac--Moody algebra $\mathfrak{g}^{(\ell)}$ of
# affine rank $m + 1$. In the convention
# $A_{ij} = \langle \alpha_i, \alpha_j^\vee \rangle =
# 2(\alpha_i, \alpha_j) / (\alpha_j, \alpha_j)$, its $(m + 1) \times (m + 1)$
# generalized Cartan matrix $\widetilde{A}^{(\ell)}$ has corank $1$, with unique
# coprime positive integer left and right nullvectors given by the **Kac marks**
# $\mathbf{a} = (a_0, \dots, a_m)$ and **dual Kac comarks**
# $\mathbf{a}^\vee = (a_0^\vee, \dots, a_m^\vee)$:
#
# $$\begin{equation}
# \sum_{i=0}^m a_i\,\widetilde{A}_{ij}^{(\ell)} = 0, \qquad
# \sum_{j=0}^m \widetilde{A}_{ij}^{(\ell)}\,a_j^\vee = 0, \qquad
# a_0 = a_0^\vee = 1.
# \tag{1}
# \end{equation}$$
#
# Deleting node $0$ from $\mathfrak{g}^{(\ell)}$ yields the Dynkin diagram of
# the outer fixed-point subalgebra $\mathfrak{g}^\vartheta$: $\mathfrak{g}$ for
# $\ell = 1$, $B_k$ for $A_{2k}^{(2)}$ and $D_{k+1}^{(2)}$, $C_k$ for
# $A_{2k-1}^{(2)}$, $F_4$ for $E_6^{(2)}$, and $G_2$ for $D_4^{(3)}$.

# %%
# 1. Inspect valid twists and verify Eq. (1) across all 6 twisted families
for alg in ["A2", "A4", "A5", "D4", "D5", "E6", "E8", "F4"]:
    print(f"valid_affine_twists({alg!r:4s}) = {mq.valid_affine_twists(alg)}")

assert mq.valid_affine_twists("D4") == (1, 2, 3)
assert mq.valid_affine_twists("E6") == (1, 2)
assert mq.valid_affine_twists("E8") == (1,)

twisted_specs = [
    ("A2", 2),
    ("A4", 2),
    ("A5", 2),
    ("D5", 2),
    ("E6", 2),
    ("D4", 3),
]
print("\n=== Twisted Affine Kac--Moody Marks and Nullspace Verification ===")
for base_alg, ell in twisted_specs:
    spec = f"{base_alg}^({ell})"
    rs = mq.parse_algebra(base_alg)
    a_mat = rs.affine_cartan_matrix(twist=ell)
    marks = mq.kac_marks(spec)
    comarks = mq.kac_marks(base_alg, twist=ell, dual=True)
    m_cnt = len(marks)

    # Verify Eq. (1): a @ tilde_A = 0 and tilde_A @ a^v = 0
    assert all(
        sum(marks[i] * int(a_mat[i, j]) for i in range(m_cnt)) == 0
        for j in range(m_cnt)
    )
    assert all(
        sum(int(a_mat[i, j]) * comarks[j] for j in range(m_cnt)) == 0
        for i in range(m_cnt)
    )
    assert rs.kac_marks(twist=ell) == marks
    print(f"  {spec:7s}: marks a = {marks}, dual comarks a^v = {comarks}")

# Physics-string aliases, finite-only marks, and Bourbaki vs. Slansky ordering
assert mq.kac_marks("SU(5)^(2)") == mq.kac_marks("A4^(2)")
assert mq.kac_marks("SO(8)^(3)", dual=True) == (1, 2, 3)
assert mq.affine_marks("E6", include_affine=False, slansky=False) == (
    1,
    2,
    2,
    3,
    2,
    1,
)
assert mq.affine_marks("E6", include_affine=False, slansky=True) == (
    1,
    2,
    3,
    2,
    1,
    2,
)

mq.plot_dynkins(
    [f"{g}^({ell})" for g, ell in twisted_specs],
    cols=3,
    show_indices=True,
    marks=True,
    title="All Six Twisted Affine Kac--Moody Families g^(ell) with Kac Marks",
)

# %% [markdown]
# ### 1.2 Outer and Affine Diagram Automorphism Groups
#
# For an untwisted affine Dynkin diagram $\widetilde{D}(\mathfrak{g})$, the
# diagram automorphism group splits as a semidirect product
#
# $$\begin{equation}
# \mathrm{Aut}\bigl(\widetilde{D}(\mathfrak{g})\bigr)
# \cong \Omega(\mathfrak{g}) \rtimes \mathrm{Out}(\mathfrak{g}), \qquad
# \Omega(\mathfrak{g}) \cong Z(\widetilde{G}),
# \tag{2}
# \end{equation}$$
#
# where the normal inner subgroup $\Omega(\mathfrak{g})$ acts simply
# transitively on the minuscule affine nodes $\{i \in \{0, \dots, r\} :
# a_i = 1\}$, while $\mathrm{Out}(\mathfrak{g})$ is the stabilizer of the
# affine node $0$. On semisimple direct sums $\bigoplus_p \mathfrak{g}_p$,
# `allow_factor_permutations=True` includes wreath-product permutations of
# isomorphic simple ideals.

# %%
# 2. Outer vs. full vs. inner affine diagram automorphisms
for alg in ["A3", "D4", "D5", "E6", "E7", "E8"]:
    out_g = mq.outer_automorphism_group(alg)
    aff_g = mq.affine_diagram_automorphisms(alg)
    inn_g = mq.affine_diagram_automorphisms(alg, inner_only=True)
    assert aff_g.order == inn_g.order * out_g.order
    print(
        f"{alg:3s}: Out = {out_g.name:4s} (|{out_g.order}|), "
        f"Omega = {inn_g.name:7s} (|{inn_g.order}|), "
        f"Aut(D_aff) = {aff_g.name:4s} (|{aff_g.order}|)"
    )

# Twisted affine diagram symmetries and semisimple factor wreathing
assert mq.affine_diagram_automorphisms("A5^(2)").order == 2
assert mq.affine_diagram_automorphisms("E6", twist=2).order == 1

aff_3a2_wreath = mq.affine_diagram_automorphisms(
    "A2 + A2 + A2", allow_factor_permutations=True
)
aff_3a2_fixed = mq.affine_diagram_automorphisms(
    "A2 + A2 + A2", allow_factor_permutations=False
)
print(
    f"\nAut(A2^(1)^3) with factor permutations   : order {aff_3a2_wreath.order}"
    f" (= 6^3 * 3!)"
)
print(
    f"Aut(A2^(1)^3) without factor permutations: order {aff_3a2_fixed.order}"
    f" (= 6^3)"
)
assert aff_3a2_wreath.order == 1296 and aff_3a2_fixed.order == 216

# %% [markdown]
# ---
#
# ## Block 2: Kac Classification of Finite-Order Lie Automorphisms
#
# ### 2.1 Kac Coordinates, Fixed-Point Subalgebras, and $\mathbb{Z}_N$ Gradings
#
# By Kac's theorem, every finite-order automorphism $\sigma \in
# \mathrm{Aut}(\mathfrak{g})$ of period $N$ is conjugate in
# $\mathrm{Aut}(\mathfrak{g})$ to a canonical automorphism on
# $\mathfrak{g}^{(\ell)}$ ($\ell \in \{1, 2, 3\}$) labeled by non-negative
# integers $\mathbf{s} = (s_0, s_1, \dots, s_m)$ satisfying
#
# $$\begin{equation}
# N = \ell \sum_{i=0}^m a_i s_i, \qquad
# N_{\text{eff}} = \frac{N}{\gcd(s_0, s_1, \dots, s_m)}.
# \tag{3}
# \end{equation}$$
#
# Under $\sigma$, $\mathfrak{g}$ decomposes into $\mathbb{Z}_N$-eigenspaces
# $\mathfrak{g} = \bigoplus_{k=0}^{N-1} \mathfrak{g}_k$ for eigenvalues
# $e^{2\pi i k / N}$. The fixed-point subalgebra $\mathfrak{g}^\sigma =
# \mathfrak{g}_0$ is reductive: its semisimple derived part
# $[\mathfrak{g}^\sigma, \mathfrak{g}^\sigma]$ is read off by deleting every
# active node with $s_i > 0$ from $\mathfrak{g}^{(\ell)}$, accompanied by
# $m - |\mathcal{I}_0|$ abelian $\mathfrak{u}(1)$ generators when $\ell = 1$
# (where $\mathcal{I}_0 = \{i : s_i = 0\}$).

# %%
# 1. Complete classification of order-2 involutions of E6 (symmetric spaces)
e6_inv = mq.kac_automorphisms("E6", order=2)
print("=== All Order-2 Involutions of E6 Up to Aut(E6) Conjugacy ===")
for aut in e6_inv:
    kind = "inner" if aut.is_inner else f"outer (twist={aut.twist})"
    assert sum(aut.grading_dimensions) == mq.dim_of("E6") == 78
    assert aut.grading_dimensions[0] == mq.dim_of(aut.fixed_subalgebra)
    print(
        f"  E6^({aut.twist}) s={str(aut.kac_labels):22s} | {kind:15s} | "
        f"g^sigma = {aut.fixed_subalgebra:8s} | "
        f"grading = {aut.grading_dimensions}"
    )

assert {a.fixed_subalgebra for a in e6_inv} == {
    "A1 + A5",
    "D5 + U1",
    "F4",
    "C4",
}

# Compare faithful_only=False (adds trivial identity morphism s=(2,0,0,0,0,0,0))
e6_hom_z2 = mq.kac_automorphisms(
    "E6", order=2, include_outer=False, faithful_only=False
)
assert len(e6_hom_z2) == 3
assert any(not a.is_faithful and a.effective_order == 1 for a in e6_hom_z2)

# Direct Kac tuple construction and Bourbaki <-> Slansky conversion
kac_d5_u1 = mq.kac_automorphism("E6", (0, 1, 0, 0, 0, 0, 1), slansky=False)
assert kac_d5_u1.fixed_semisimple_part == "D5" and kac_d5_u1.fixed_u1_rank == 1
assert kac_d5_u1.active_nodes == (1, 6)
assert kac_d5_u1.zero_nodes == (0, 2, 3, 4, 5)
assert kac_d5_u1.coweight == (1, 0, 0, 0, 0, 1)
assert kac_d5_u1.in_slansky().in_bourbaki() == kac_d5_u1
print("\n" + kac_d5_u1.summary())

mq.plot_dynkins(
    {f"E6^({a.twist}) -> {a.fixed_subalgebra}": a for a in e6_inv},
    cols=2,
    show_indices=True,
    highlight_nonzero=True,
    title="Order-2 Kac Involutions of E6 (Active Nodes s_i > 0 Highlighted)",
)

# %% [markdown]
# ### 2.2 $\mathrm{Aut}$ vs. $\mathrm{Inn}$ Conjugacy, Triality, and $E_8$
#
# Two inner automorphisms with Kac tuples $\mathbf{s}$ and $\mathbf{s}'$ are
# conjugate inside the connected adjoint group $\mathrm{Inn}(\mathfrak{g}) =
# G_{\text{ad}}$ if and only if $\mathbf{s}' = \omega(\mathbf{s})$ for an
# **inner** diagram automorphism $\omega \in \Omega(\mathfrak{g})$, whereas
# $\mathrm{Aut}(\mathfrak{g})$-conjugacy additionally identifies orbits under
# $\mathrm{Out}(\mathfrak{g})$. On $\mathfrak{so}(8)$ ($D_4$), $S_3$ triality
# fuses distinct $\mathrm{Inn}(D_4)$ classes while introducing genuine order-$3$
# outer automorphisms on $D_4^{(3)}$ with fixed subalgebras $G_2$ and $A_2$.

# %%
# 2. Inner vs. full-automorphism conjugacy on D4 and order-3 triality on D4^(3)
d4_aut = mq.kac_automorphisms("SO(8)", order=2, twist=1, conjugacy="aut")
d4_inn = mq.kac_automorphisms("SO(8)", order=2, twist=1, conjugacy="inn")
d4_raw = mq.kac_automorphisms("SO(8)", order=2, twist=1, conjugacy="none")
print(
    f"D4 inner involutions: |Aut-classes| = {len(d4_aut)}, "
    f"|Inn-classes| = {len(d4_inn)}, |raw tuples| = {len(d4_raw)}"
)
assert len(d4_aut) == 2 and len(d4_inn) == 4 and len(d4_raw) == 7

# Order-3 outer triality automorphisms on D4^(3) (marks a = (1, 2, 1))
tri_g2 = mq.kac_automorphism("D4^(3)", (1, 0, 0))
tri_a2 = mq.kac_automorphism("D4^(3)", (0, 0, 1))
assert tri_g2.fixed_subalgebra == "G2" and tri_g2.grading_dimensions == (
    14,
    7,
    7,
)
assert tri_a2.fixed_subalgebra == "A2" and tri_a2.grading_dimensions == (
    8,
    10,
    10,
)

# High-rank benchmark: order-3 and order-6 automorphisms of E8
e8_rs = mq.parse_algebra("E8")
e8_ord3 = e8_rs.kac_automorphisms(3)
e8_ord6 = e8_rs.kac_automorphisms(6)
print(
    f"E8 order-3 classes ({len(e8_ord3)}): "
    f"{[a.fixed_subalgebra for a in e8_ord3]}"
)
print(f"E8 order-6 faithful classes: {len(e8_ord6)}")
assert {a.fixed_subalgebra for a in e8_ord3} == {
    "A8",
    "A2 + E6",
    "D7 + U1",
    "E7 + U1",
}

mq.plot_dynkins(
    {
        "D4^(3) s=(1,0,0) -> G2 (14 + 7 + 7)": tri_g2,
        "D4^(3) s=(0,0,1) -> A2 (8 + 10 + 10)": tri_a2,
    },
    cols=2,
    show_indices=True,
    removed_nodes=[tri_g2.active_nodes, tri_a2.active_nodes],
    title="Order-3 Triality Kac Diagrams of D4^(3) (Active Node Crossed Out)",
)

# %% [markdown]
# ---
#
# ## Block 3: Centers, Fundamental Groups, and Global Compact Lie Groups
#
# ### 3.1 Smith Normal Form of the Center $Z(\widetilde{G}) \cong P^\vee/Q^\vee$
#
# For a compact simply-connected semisimple Lie group $\widetilde{G}$, the
# center $Z(\widetilde{G})$ equals the quotient of the coweight lattice
# $P^\vee = \bigoplus_{i=1}^r \mathbb{Z}\omega_i^\vee$ by the coroot lattice
# $Q^\vee = \bigoplus_{j=1}^r \mathbb{Z}\alpha_j^\vee$. Since
# $\alpha_j^\vee = \sum_{i=1}^r A_{ji}\omega_i^\vee$, the integer Smith normal
# form $U A^{\mathsf{T}} V = S = \mathrm{diag}(d_1, \dots, d_r)$ gives
#
# $$\begin{equation}
# Z(\widetilde{G}) \cong P^\vee / Q^\vee \cong
# \bigoplus_{d_q > 1} \mathbb{Z}_{d_q}, \qquad
# \chi_\Lambda(z) = \exp\!\bigl(2\pi i\,\langle \Lambda, c_z \rangle\bigr),
# \tag{4}
# \end{equation}$$
#
# where $\langle \Lambda, c_z \rangle \equiv \Lambda^{\mathsf{T}} A^{-1} c_z
# \pmod 1$ is the exact fractional central charge of an irreducible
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
# ### 3.2 Global Forms $G = \widetilde{G}/Z_{\text{quot}}$ and Torsion Classes
#
# Every subgroup $Z_{\text{quot}} \le Z(\widetilde{G})$ defines a connected
# compact global Lie group $G = \widetilde{G} / Z_{\text{quot}}$ with
#
# $$\begin{equation}
# \pi_1(G) \cong Z_{\text{quot}}, \qquad
# Z(G) \cong Z(\widetilde{G}) / Z_{\text{quot}},
# \tag{5}
# \end{equation}$$
#
# admitting precisely those representations $V(\Lambda)$ whose central phase
# Eq. (4) vanishes on all $z \in Z_{\text{quot}}$. Moreover, inner torsion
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
# ## Block 4: Canonical Chevalley Lift $\widehat{\rho}$ and Wreathed Quivers
#
# ### 4.1 Exact Integer Chevalley Basis and Carter's Lift $\widehat{\rho}$
#
# Let $\{H_i, E_{\pm\alpha}\}$ be an integral Chevalley basis of $\mathfrak{g}$
# with $[E_\alpha, E_\beta] = N_{\alpha,\beta} E_{\alpha+\beta}$
# ($N_{\alpha,\beta} = \pm(p + 1)$). While an outer diagram symmetry fixing
# node $0$ permutes the pinned simple generators $E_{\pm\alpha_i}$ with unit
# signs, lifting an **inner** affine diagram symmetry $\omega \in
# \Omega(\mathfrak{g})$ (which moves $\alpha_0 = -\theta$ to a finite simple
# root) without introducing torsion signs requires Carter's phase assignment on
# the extended simple generators $\{E_{\alpha_0}, E_{\alpha_1}, \dots,
# E_{\alpha_r}\}$. This produces an exact group homomorphism
#
# $$\begin{equation}
# \widehat{\rho} : \mathrm{Aut}\bigl(\widetilde{D}(\mathfrak{g})\bigr)
# \hookrightarrow \mathrm{Aut}(\mathfrak{g}), \qquad
# P_H = \frac{1}{|H|} \sum_{h \in H} \widehat{\rho}(h), \qquad
# \mathrm{Im}(P_H) = \mathfrak{g}^{\widehat{\rho}(H)},
# \tag{6}
# \end{equation}$$
#
# where $\widehat{\rho}(h)$ acts by an exact $\dim\mathfrak{g} \times
# \dim\mathfrak{g}$ signed permutation matrix on the Chevalley basis and $P_H$
# is the idempotent Reynolds projector onto the invariant Lie subalgebra.

# %%
# 1. Inspect Chevalley matrices, Reynolds projectors, and Kac bridge on E6
hom_e6 = mq.canonical_automorphism_lift("E6")
print(hom_e6.summary())

# Verify group homomorphism, idempotence P_H^2 = P_H, and Kac correspondence
for row in hom_e6.subgroups_summary(up_to_conjugacy=True):
    sg = row["subgroup"]
    p_mat = hom_e6.projector(sg)
    dim_g = hom_e6.dimension
    trace_p = round(sum(float(p_mat[i, i]) for i in range(dim_g)))
    assert trace_p == row["fixed_dimension"]
    # Verify idempotence on diagonal entries: (P_H @ P_H)_{ii} == (P_H)_{ii}
    for i in range(5):
        p2_ii = sum(float(p_mat[i, k] * p_mat[k, i]) for k in range(dim_g))
        assert abs(p2_ii - float(p_mat[i, i])) < 1e-12
    print(
        f"  H = {row['name']:3s} (ord {row['order']}, "
        f"inner={row['is_inner']!s:5s})"
        f" -> g^rho_hat(H) = {row['fixed_subalgebra']:14s} "
        f"(dim {row['fixed_dimension']:2d}, rank {row['fixed_rank']})"
    )

# Convert individual inner Z3 and outer Z2 diagram elements into Kac coordinates
z3_elem = next(e for e in hom_e6.inner_group if len(e) > 0)
z2_elem = next(e for e in hom_e6.outer_group if len(e) > 0)
assert hom_e6.outer_order(z3_elem) == 1 and hom_e6.outer_order(z2_elem) == 2
kac_from_z3 = hom_e6.to_kac_automorphism(z3_elem, conjugacy="inn")
kac_from_z2 = hom_e6.to_kac_automorphism(z2_elem, conjugacy="aut")
assert kac_from_z3.fixed_subalgebra == "D4 + U1 + U1"
assert kac_from_z2.fixed_subalgebra == "F4"
mq.canonical_automorphism_lift("E6")

# %% [markdown]
# ### 4.2 Matching Wreathed $3\mathrm{d}\ \mathcal{N}=4$ Coulomb Branches
#
# For an unframed untwisted simply-laced affine Dynkin magnetic quiver
# $\mathsf{Q}(\mathfrak{g}^{(1)})$ with gauge ranks $N_i = a_i$, the
# unwreathed Coulomb branch is the minimal nilpotent orbit closure
# $\overline{\mathcal{O}}_{\min}(\mathfrak{g})$, whose refined Hilbert series at
# degree $t^1$ equals the adjoint character
# $\chi_{\mathrm{adj}}^{\mathfrak{g}}$.
# Wreathing $\mathsf{Q}(\mathfrak{g}^{(1)})$ by a diagram symmetry subgroup
# $H \le \mathrm{Aut}(\widetilde{D}(\mathfrak{g}))$ projects the $t^1$ monopole
# and Casimir operators onto the invariant subalgebra:
#
# $$\begin{equation}
# \bigl[t^1\bigr]\,\mathrm{HS}_{\mathcal{C}}\!\left(
# \mathsf{Q}(\mathfrak{g}^{(1)}) \wr H;\, t, \mathbf{z}\right)
# = \chi_{\mathrm{adj}}\!\left(\mathfrak{g}^{\widehat{\rho}(H)}\right).
# \tag{7}
# \end{equation}$$
#
# Passing `quiver=q` aligns the quiver's vertex numbering to extended Cartan
# indices automatically, allowing direct comparison between Chevalley
# projection Eq. (6) and the wreathed monopole formula Eq. (7) across every
# subgroup conjugacy class of $E_6^{(1)}$ (`S3`) and $D_5^{(1)}$ (`D4`). When
# sweeping `wreathed_hs` across larger families that include `'Ugly'`/`'Bad'`
# quivers, symmetry-breaking `decoupling_node` indices, or non-Lagrangian Higgs
# branches, pass `warn=False` or wrap the sweep in `with mq.mute_warnings():`
# so automated tables and database logs emit zero `MqtoolsWarning` lines.

# %%
# 2. Exact 1-to-1 physical match between Chevalley lift & wreathed Coulomb HS
for alg in ["E6", "D5"]:
    q_aff = mq.affine_dynkin_quiver(alg)
    hom = mq.canonical_automorphism_lift(alg)
    phi_map = hom.align_quiver(q_aff)
    inv_phi = {c_idx: q_idx for q_idx, c_idx in phi_map.items()}

    print(f"=== {alg}^(1) Chevalley Lift vs. Wreathed Coulomb Branch (t^1) ===")
    for row in hom.subgroups_summary(up_to_conjugacy=True):
        sg_cartan = row["subgroup"]
        # Map representative subgroup back to quiver node indices and round-trip
        q_cycles = [
            [[inv_phi[u] for u in cyc] for cyc in elem] for elem in sg_cartan
        ]
        sg_quiv = mq.generate_subgroup(q_cycles, nodes=list(q_aff.gauge_nodes))
        alg_chevalley = hom.fixed_point_subalgebra(sg_quiv, quiver=q_aff)

        hs_w = q_aff.wreathed_hs(sg_quiv, order=1, refined=True, warn=False)
        alg_coulomb = hs_w.identify_algebra().algebra
        assert alg_chevalley == row["fixed_subalgebra"] == alg_coulomb
        print(
            f"  H = {row['name']:7s} (ord {row['order']}, "
            f"inner={str(row['is_inner']):5s}) | "
            f"Chevalley: {alg_chevalley:22s} | Coulomb t^1: {alg_coulomb}"
        )

# %% [markdown]
# ---
#
# ## Block 5: Stiefel--Whitney Obstructions and Discrete 't Hooft Anomalies
#
# ### 5.1 Central Extension Exact Sequence and Degree-2 Cohomology Pullback
#
# A global compact Lie group $G = \widetilde{G} / Z_{\text{quot}}$ sits in the
# central extension short exact sequence
#
# $$\begin{equation}
# 1 \longrightarrow Z_{\text{quot}} \longrightarrow \widetilde{G}
# \stackrel{\pi}{\longrightarrow} G \longrightarrow 1, \qquad
# Z_{\text{quot}} \cong \pi_1(G),
# \tag{8}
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
# \tag{9}
# \end{equation}$$
#
# The morphism lifts to a genuine homomorphism $\widetilde{\varphi}:
# \mathbb{Z}_N \to \widetilde{G}$ (vanishing discrete 't Hooft anomaly) if and
# only if $[c] \in N \cdot Z_{\text{quot}}$.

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
# ### 5.2 Orthogonal Trivialization, Chirality Duality, and Diagonal Quotients
#
# Three subtler gauge-theoretic phenomena follow directly from Eq. (9):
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

# Spin(N) vs SO(N) global gauge group form on the Coulomb branch:
q_so7 = mq.Quiver("SO(7)-[USp(12)]")
q_spin7 = mq.Quiver("Spin(7)-[USp(12)]")
hs_so7 = q_so7.coulomb_hs(order=4)
hs_spin7 = q_spin7.coulomb_hs(order=4)
print(
    f"\nGlobal form comparison on B_3 gauge node with [USp(12)] flavor:"
    f"\n  SO(7)-[USp(12)]   CB HS: {hs_so7}"
    f"\n  Spin(7)-[USp(12)] CB HS: {hs_spin7}"
)
g_su3_su2.lifting_obstruction([(4, 2, 0), (5, 1)])
