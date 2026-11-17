"""Tutorial 14: Twisted affine algebras, Kac automorphisms & Chevalley lifts."""

# %% [markdown]
# # Tutorial 14: Twisted Affine Algebras, Kac Automorphisms, and Chevalley Lifts
#
# > **Execution Setup (`uv` Virtual Environment)**: To run this notebook in
# > JupyterLab, classic Jupyter Notebook, or an IDE (VS Code, Cursor,
# > Antigravity, PyCharm), select the **"Python 3 (mqtools)"** kernel or point
# > the notebook interpreter to `./.venv/bin/python` (register the kernel once
# > via `uv run python -m ipykernel install --user --name mqtools`, or launch
# > `uv run --with jupyterlab jupyter lab`; see `00_configure_mqtools.ipynb`).
# > To execute the companion script from the terminal, run:
# > ```bash
# > uv run python tutorials/14_twisted_affine_algebras_kac_automorphisms_and_chevalley_lifts.py  # noqa: E501
# > ```
#
# A semisimple Lie algebra $\mathfrak{g}$ determines the local Lie bracket of
# conserved symmetry currents, while its outer diagram automorphisms, Kac
# finite-order automorphisms, and Chevalley basis lifts govern twisted affine
# extensions and wreathed quiver symmetries:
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
# 3. **Canonical Chevalley Lift $\widehat{\rho}$ and Wreathed Quivers**:
#    Carter's torsion-free lift
#    $\widehat{\rho}: \mathrm{Aut}(\widetilde{D}(\mathfrak{g})) \hookrightarrow
#    \mathrm{Aut}(\mathfrak{g})$ projects $\mathfrak{g}$ onto the exact
#    fixed-point subalgebra $\mathfrak{g}^{\widehat{\rho}(H)}$ governing the
#    $t^1$ Noether current algebra of $H$-wreathed $3\mathrm{d}\ \mathcal{N}=4$
#    affine Dynkin magnetic quivers.
#
# Global compact Lie groups $G = \widetilde{G} / Z_{\text{quot}}$, centers, and
# Stiefel--Whitney discrete 't Hooft anomalies are covered next in
# **Tutorial 15**.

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
# $\mathbf{a}^\vee = (a_0^\vee, \dots, a_m^\vee)$, satisfying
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
# where the normal inner subgroup $\Omega(\mathfrak{g})$ acts transitively with
# trivial point stabilizers on the minuscule affine nodes $\{i \in \{0, \dots,
# r\} : a_i = 1\}$, while $\mathrm{Out}(\mathfrak{g})$ is the stabilizer of the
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
# $\mathrm{Aut}(\mathfrak{g})$-conjugacy also identifies orbits under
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
# ## Block 3: Canonical Chevalley Lift $\widehat{\rho}$ and Wreathed Quivers
#
# ### 3.1 Exact Integer Chevalley Basis and Carter's Lift $\widehat{\rho}$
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
# \tag{4}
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
# ### 3.2 Matching Wreathed $3\mathrm{d}\ \mathcal{N}=4$ Coulomb Branches
#
# For an unframed untwisted simply-laced affine Dynkin magnetic quiver
# $\mathsf{Q}(\mathfrak{g}^{(1)})$ with gauge ranks $N_i = a_i$, the
# unwreathed Coulomb branch is the minimal nilpotent orbit closure
# $\overline{\mathcal{O}}_{\min}(\mathfrak{g})$, whose refined Hilbert series at
# degree $t^1$ equals the adjoint character
# $\chi_{\mathrm{adj}}^{\mathfrak{g}}$.
# Wreathing $\mathsf{Q}(\mathfrak{g}^{(1)})$ by a diagram symmetry subgroup
# $H \le \mathrm{Aut}(\widetilde{D}(\mathfrak{g}))$ projects the $t^1$ monopole
# and Casimir operators onto the invariant subalgebra, i.e.,
#
# $$\begin{equation}
# \bigl[t^1\bigr]\,\mathrm{HS}_{\mathcal{C}}\!\left(
# \mathsf{Q}(\mathfrak{g}^{(1)}) \wr H;\, t, \mathbf{z}\right)
# = \chi_{\mathrm{adj}}\!\left(\mathfrak{g}^{\widehat{\rho}(H)}\right).
# \tag{5}
# \end{equation}$$
#
# Passing `quiver=q` aligns the quiver's vertex numbering to extended Cartan
# indices, allowing comparison between the Chevalley projection (4) and the
# wreathed monopole formula (5) across every subgroup conjugacy class of
# $E_6^{(1)}$ (`S3`) and $D_5^{(1)}$ (`D4`).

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
