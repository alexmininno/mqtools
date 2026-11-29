"""Tutorial 14: Twisted affine algebras, Kac automorphisms & Chevalley lifts."""

# %% [markdown]
# # Tutorial 14: Twisted Affine Algebras, Kac Automorphisms, and Chevalley Lifts
#
# While a semisimple Lie algebra $\mathfrak{g}$ fixes the local Lie bracket of
# conserved symmetry currents, its outer diagram automorphisms, finite-order Kac
# coordinates, and Chevalley basis lifts control twisted affine Kac--Moody
# extensions $\mathfrak{g}^{(\ell)}$ and the global symmetries of wreathed
# $3\mathrm{d}\ \mathcal{N}=4$ magnetic quivers. Global compact Lie groups
# $G = \widetilde{G} / Z_{\text{quot}}$, centers, and Stiefel--Whitney lifting
# obstructions are treated in Tutorial 15.
#
# ## 1. Twisted Affine Kac--Moody Algebras and Generalized Cartan Nullspaces
#
# An outer diagram automorphism $\vartheta \in \mathrm{Out}(\mathfrak{g})$ of
# order $\ell \in \{1, 2, 3\}$ folds a simple Lie algebra $\mathfrak{g}$ into
# the twisted affine Kac--Moody algebra $\mathfrak{g}^{(\ell)}$ of affine rank
# $m + 1$. In the Bourbaki pairing $A_{ij} = \langle \alpha_i, \alpha_j^\vee
# \rangle = 2(\alpha_i, \alpha_j) / (\alpha_j, \alpha_j)$, its $(m + 1) \times
# (m + 1)$ generalized Cartan matrix $\widetilde{A}^{(\ell)}$ has corank $1$,
# annihilated from the left and right by coprime positive integer Kac marks
# $\mathbf{a} = (a_0, \dots, a_m)$ and dual comarks
# $\mathbf{a}^\vee = (a_0^\vee, \dots, a_m^\vee)$ satisfying
# $$
# \sum_{i=0}^m a_i\,\widetilde{A}_{ij}^{(\ell)} = 0 \, , \qquad
# \sum_{j=0}^m \widetilde{A}_{ij}^{(\ell)}\,a_j^\vee = 0 \, , \qquad
# a_0 = 1 \, , \tag{1}
# $$
# where $a_0^\vee = 1$ for every affine family except $A_{2k}^{(2)}$
# ($k \ge 1$), which carries $\mathbf{a} = (1, 2, \dots, 2)$ and
# $\mathbf{a}^\vee = (2, \dots, 2, 1)$ ($a_0^\vee = 2$). Deleting node $0$
# from $\mathfrak{g}^{(\ell)}$ recovers the outer fixed-point subalgebra
# $\mathfrak{g}^\vartheta$: $B_k$ for $A_{2k}^{(2)}$ and $D_{k+1}^{(2)}$,
# $C_k$ for $A_{2k-1}^{(2)}$, $F_4$ for $E_6^{(2)}$, and $G_2$ for
# $D_4^{(3)}$.

# %%
import mqtools as mq


twists_table = {
    alg: mq.valid_affine_twists(alg)
    for alg in ("A2", "A4", "A5", "D4", "D5", "E6", "E8", "F4")
}
print("Admissible twist orders ell:", twists_table)

twisted_specs = [
    ("A2", 2),
    ("A4", 2),
    ("A5", 2),
    ("D5", 2),
    ("E6", 2),
    ("D4", 3),
]
for base_alg, ell in twisted_specs:
    spec = f"{base_alg}^({ell})"
    a_mat = mq.parse_algebra(base_alg).affine_cartan_matrix(twist=ell)
    marks = mq.kac_marks(spec)
    comarks = mq.kac_marks(base_alg, twist=ell, dual=True)
    left_null = [
        sum(marks[i] * int(a_mat[i, j]) for i in range(len(marks)))
        for j in range(len(marks))
    ]
    right_null = [
        sum(int(a_mat[i, j]) * comarks[j] for j in range(len(comarks)))
        for i in range(len(comarks))
    ]
    print(
        f"  {spec:7s}: a={marks}, a^v={comarks}, "
        f"nulls=({max(map(abs, left_null))}, {max(map(abs, right_null))})"
    )

mq.plot_dynkins(
    [f"{g}^({ell})" for g, ell in twisted_specs],
    cols=3,
    show_indices=True,
    marks=True,
    title="All Six Twisted Affine Kac--Moody Families g^(ell) with Kac Marks",
)

# %% [markdown]
# ## 2. Coxeter Numbers, Physics Aliases, and Bourbaki Versus Slansky Indexing
#
# Summing the untwisted Kac marks and dual comarks gives the Coxeter number
# $h(\mathfrak{g})$ and dual Coxeter number $h^\vee(\mathfrak{g})$,
# $$
# h(\mathfrak{g}) = \sum_{i=0}^r a_i \, , \qquad
# h^\vee(\mathfrak{g}) = \sum_{i=0}^r a_i^\vee \, , \tag{2}
# $$
# which coincide on simply-laced $ADE$ algebras and separate on $B_r$, $C_r$,
# $F_4$, and $G_2$. Both `kac_marks` and `affine_marks` accept physics strings
# (`"SU(5)^(2)"`, `"SO(8)^(3)"`) and toggle finite-node ordering via `slansky`.

# %%
for alg in ("B4", "C4", "F4", "G2", "E6"):
    h_val = mq.coxeter_number(alg)
    hv_val = mq.dual_coxeter_number(alg)
    print(
        f"{alg:2s}: h={h_val:2d} (a={mq.kac_marks(alg)}), "
        f"h^v={hv_val:2d} (a^v={mq.kac_marks(alg, dual=True)})"
    )

e6_bourbaki = mq.affine_marks("E6", include_affine=False, slansky=False)
e6_slansky = mq.affine_marks("E6", include_affine=False, slansky=True)
print(
    f"Physics aliases : SU(5)^(2)={mq.kac_marks('SU(5)^(2)')}, "
    f"SO(8)^(3) dual={mq.kac_marks('SO(8)^(3)', dual=True)}"
)
print(f"E6 finite marks : Bourbaki={e6_bourbaki} vs Slansky={e6_slansky}")

mq.plot_dynkins(
    ["E6", "E6"],
    titles=["E6^(1) Bourbaki Indexing", "E6^(1) Slansky Indexing"],
    cols=2,
    affine=True,
    slansky=[False, True],
    show_indices=True,
    marks=True,
    figsize=(9.6, 3.8),
)

# %% [markdown]
# ## 3. Semidirect Factorization of Affine Diagram Automorphism Groups
#
# For any untwisted affine Dynkin diagram $\widetilde{D}(\mathfrak{g})$, the
# full diagram automorphism group splits as the semidirect product
# $$
# \mathrm{Aut}\bigl(\widetilde{D}(\mathfrak{g})\bigr)
# \cong \Omega(\mathfrak{g}) \rtimes \mathrm{Out}(\mathfrak{g}) \, , \qquad
# \Omega(\mathfrak{g}) \cong Z(\widetilde{G}) \, , \tag{3}
# $$
# where the normal inner subgroup $\Omega(\mathfrak{g})$ acts transitively with
# trivial point stabilizers on the minuscule affine vertices $\{i : a_i = 1\}$,
# and $\mathrm{Out}(\mathfrak{g})$ is the stabilizer of the affine root node
# $0$.

# %%
for alg in ("A3", "D4", "D5", "E6", "E7", "E8"):
    out_g = mq.outer_automorphism_group(alg)
    inn_g = mq.affine_diagram_automorphisms(alg, inner_only=True)
    aff_g = mq.affine_diagram_automorphisms(alg)
    prod_ord = inn_g.order * out_g.order
    print(
        f"{alg:2s}: Out={out_g.name:4s} ({out_g.order}), "
        f"Omega={inn_g.name:7s} ({inn_g.order}), "
        f"Aut={aff_g.name:4s} ({aff_g.order} == {prod_ord})"
    )

mq.affine_diagram_automorphisms("E6")  # noqa: B018

# %% [markdown]
# ## 4. Twisted Diagram Symmetries and Semisimple Factor Wreathing
#
# Twisted affine diagrams can retain residual diagram symmetries (such as the
# $\mathbb{Z}_2$ fork exchange on $A_5^{(2)}$, whereas $E_6^{(2)}$ is rigid).
# On a semisimple direct sum $\mathfrak{g}^{\oplus k}$, setting
# `allow_factor_permutations=True` enlarges the componentwise product to the
# wreath product
# $$
# \mathrm{Aut}\!\left(\widetilde{D}\bigl(\mathfrak{g}^{\oplus k}\bigr)\right)
# \cong \mathrm{Aut}\bigl(\widetilde{D}(\mathfrak{g})\bigr)^k \rtimes S_k \, ,
# \qquad
# \bigl|\mathrm{Aut}\bigl((A_2^{(1)})^{\oplus 3}\bigr)\bigr|
# = 6^3 \cdot 3! = 1296 \, . \tag{4}
# $$

# %%
sym_a5_tw2 = mq.affine_diagram_automorphisms("A5^(2)")
sym_e6_tw2 = mq.affine_diagram_automorphisms("E6", twist=2)

aff_3a2_wreath = mq.affine_diagram_automorphisms(
    "A2 + A2 + A2", allow_factor_permutations=True
)
aff_3a2_fixed = mq.affine_diagram_automorphisms(
    "A2 + A2 + A2", allow_factor_permutations=False
)

print(
    f"Twisted diagram symmetries: |Aut(A5^(2))|={sym_a5_tw2.order}, "
    f"|Aut(E6^(2))|={sym_e6_tw2.order}"
)
print(
    f"Aut((A2^(1))^3) with factor permutations    : "
    f"{aff_3a2_wreath.order} (= 6^3 * 3!)"
)
print(
    f"Aut((A2^(1))^3) without factor permutations : "
    f"{aff_3a2_fixed.order} (= 6^3)"
)
sym_a5_tw2  # noqa: B018

# %% [markdown]
# ## 5. Kac Classification of Order-2 Involutions of $E_6$
#
# By Kac's theorem, every finite-order automorphism $\sigma \in
# \mathrm{Aut}(\mathfrak{g})$ of period $N$ is conjugate in
# $\mathrm{Aut}(\mathfrak{g})$ to a canonical automorphism on
# $\mathfrak{g}^{(\ell)}$ ($\ell \in \{1, 2, 3\}$) specified by non-negative
# integer Kac coordinates $\mathbf{s} = (s_0, \dots, s_m)$ obeying
# $$
# N = \ell \sum_{i=0}^m a_i s_i \, , \qquad
# N_{\text{eff}} = \frac{N}{\gcd(s_0, s_1, \dots, s_m)} \, . \tag{5}
# $$
# Under $\sigma$, $\mathfrak{g} = \bigoplus_{k=0}^{N-1} \mathfrak{g}_k$ splits
# into $e^{2\pi i k / N}$ eigenspaces whose invariant subalgebra
# $\mathfrak{g}^\sigma = \mathfrak{g}_0$ is obtained by deleting active nodes
# $s_i > 0$ from $\mathfrak{g}^{(\ell)}$ (plus $m - |\mathcal{I}_0| =
# |\{i : s_i > 0\}| - 1$ abelian $\mathfrak{u}(1)$ generators). On $E_6$, this
# gives all four
# compact symmetric-space involutions, while `faithful_only=False` appends the
# trivial $\mathbb{Z}_2 \to 1$ morphism $\mathbf{s} = (2, 0, 0, 0, 0, 0, 0)$.

# %%
e6_inv = mq.kac_automorphisms("E6", order=2)
e6_hom_z2 = mq.kac_automorphisms(
    "E6", order=2, include_outer=False, faithful_only=False
)

for aut in e6_inv:
    kind = "inner" if aut.is_inner else f"outer (ell={aut.twist})"
    print(
        f"  E6^({aut.twist}) s={str(aut.kac_labels):21s} | {kind:13s} | "
        f"g^sigma={aut.fixed_subalgebra:8s} | grading={aut.grading_dimensions} "
        f"(sum={sum(aut.grading_dimensions)})"
    )
print(
    f"Inner Hom(Z2, Inn(E6)) count (faithful_only=False): {len(e6_hom_z2)} "
    f"-> effective orders {[a.effective_order for a in e6_hom_z2]}"
)

mq.plot_dynkins(
    {f"E6^({a.twist}) -> {a.fixed_subalgebra}": a for a in e6_inv},
    cols=2,
    show_indices=True,
    highlight_nonzero=True,
    title="Order-2 Kac Involutions of E6 (Active Nodes s_i > 0 Highlighted)",
)
e6_inv[0]  # noqa: B018

# %% [markdown]
# ## 6. Direct Kac Coordinates, Abelian Centers, and Basis Conversions
#
# Calling `mq.kac_automorphism(algebra, kac_labels)` builds a `KacAutomorphism`
# from any concrete Kac vector $\mathbf{s}$, exposing `.fixed_semisimple_part`,
# `.fixed_u1_rank`, `.active_nodes`, `.zero_nodes`, the finite fundamental
# coweight `.coweight = (s_1, ..., s_r)` for untwisted inner morphisms, and
# lossless `.in_slansky()` / `.in_bourbaki()` conversions.

# %%
kac_d5_u1 = mq.kac_automorphism("E6", (0, 1, 0, 0, 0, 0, 1), slansky=False)
kac_d5_sl = kac_d5_u1.in_slansky()

print(kac_d5_u1.summary())
print(
    f"Derived={kac_d5_u1.fixed_semisimple_part}, "
    f"u(1) rank={kac_d5_u1.fixed_u1_rank}, "
    f"active={kac_d5_u1.active_nodes}, zero={kac_d5_u1.zero_nodes}"
)
print(
    f"Bourbaki coweight={kac_d5_u1.coweight} | "
    f"Slansky labels={kac_d5_sl.kac_labels} "
    f"(round-trip={kac_d5_sl.in_bourbaki() == kac_d5_u1})"
)
kac_d5_sl  # noqa: B018

# %% [markdown]
# ## 7. Inner Versus Outer Conjugacy on $\mathfrak{so}(8)$ and Triality
#
# Two untwisted Kac vectors $\mathbf{s}, \mathbf{s}'$ are conjugate inside
# $\mathrm{Inn}(\mathfrak{g}) = G_{\text{ad}}$ if and only if $\mathbf{s}' =
# \omega(\mathbf{s})$ for an inner diagram element $\omega \in
# \Omega(\mathfrak{g})$, whereas $\mathrm{Aut}(\mathfrak{g})$-conjugacy also
# quotients by $\mathrm{Out}(\mathfrak{g})$. On $\mathfrak{so}(8)$, $S_3$
# triality merges four $\mathrm{Inn}(D_4)$ involution classes into two
# $\mathrm{Aut}(D_4)$ classes while producing order-$3$ outer automorphisms on
# $D_4^{(3)}$ with fixed subalgebras $G_2$ and $A_2$.

# %%
d4_aut = mq.kac_automorphisms("SO(8)", order=2, twist=1, conjugacy="aut")
d4_inn = mq.kac_automorphisms("SO(8)", order=2, twist=1, conjugacy="inn")
d4_raw = mq.kac_automorphisms("SO(8)", order=2, twist=1, conjugacy="none")

tri_g2 = mq.kac_automorphism("D4^(3)", (1, 0, 0))
tri_a2 = mq.kac_automorphism("D4^(3)", (0, 0, 1))

print(
    f"D4 inner involutions: |Aut|={len(d4_aut)}, "
    f"|Inn|={len(d4_inn)}, |raw alcoves|={len(d4_raw)}"
)
print(
    f"D4^(3) s=(1,0,0): g^sigma={tri_g2.fixed_subalgebra}, "
    f"grading={tri_g2.grading_dimensions}"
)
print(
    f"D4^(3) s=(0,0,1): g^sigma={tri_a2.fixed_subalgebra}, "
    f"grading={tri_a2.grading_dimensions}"
)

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
tri_g2  # noqa: B018

# %% [markdown]
# ## 8. Higher-Order Kac Automorphisms of $E_8$
#
# Because $\mathrm{Out}(E_8) = 1$ and $\Omega(E_8) \cong Z(E_8) = 1$, every
# coprime Kac vector $\mathbf{s} = (s_0, \dots, s_8)$ on $E_8^{(1)}$ with
# $\sum_{i=0}^8 a_i s_i = N$ defines a distinct conjugacy class in
# $\mathrm{Aut}(E_8) = \mathrm{Inn}(E_8)$, partitioning $\dim E_8 = 248$ across
# its $\mathbb{Z}_N$-graded eigenspaces.

# %%
e8_rs = mq.parse_algebra("E8")
e8_ord3 = e8_rs.kac_automorphisms(3)
e8_ord6 = e8_rs.kac_automorphisms(6)

for aut in e8_ord3:
    print(
        f"  E8 s={aut.kac_labels} -> g^sigma={aut.fixed_subalgebra:8s} | "
        f"grading={aut.grading_dimensions} (sum={sum(aut.grading_dimensions)})"
    )
print(f"Total E8 order-6 faithful classes: {len(e8_ord6)}")
e8_ord3[1]  # noqa: B018

# %% [markdown]
# ## 9. Carter's Chevalley Lift $\widehat{\rho}$ and Reynolds Projectors
#
# Lifting an inner affine diagram symmetry $\omega \in \Omega(\mathfrak{g})$
# (mapping $\alpha_0 = -\theta$ to a simple root) into
# $\mathrm{Aut}(\mathfrak{g})$
# without doubling its order requires Carter's sign assignment on an integral
# Chevalley basis $\{H_i, E_{\pm\alpha}\}$. `canonical_automorphism_lift`
# constructs the group homomorphism and Reynolds averaging projector
# $$
# \widehat{\rho} : \mathrm{Aut}\bigl(\widetilde{D}(\mathfrak{g})\bigr)
# \hookrightarrow \mathrm{Aut}(\mathfrak{g}) \, , \qquad
# P_H = \frac{1}{|H|} \sum_{h \in H} \widehat{\rho}(h) \, , \qquad
# \mathrm{Im}(P_H) = \mathfrak{g}^{\widehat{\rho}(H)} \, , \tag{6}
# $$
# and maps individual diagram elements into Kac coordinates via
# `.to_kac_automorphism(...)`.

# %%
hom_e6 = mq.canonical_automorphism_lift("E6")
print(hom_e6.summary())

for row in hom_e6.subgroups_summary(up_to_conjugacy=True):
    p_mat = hom_e6.projector(row["subgroup"])
    dim_g = hom_e6.dimension
    tr_p = round(sum(float(p_mat[i, i]) for i in range(dim_g)))
    idem_err = max(
        abs(
            sum(float(p_mat[i, k] * p_mat[k, i]) for k in range(dim_g))
            - float(p_mat[i, i])
        )
        for i in range(5)
    )
    print(
        f"  H={row['name']:3s} (ord {row['order']}, "
        f"inner={str(row['is_inner']):5s}) -> {row['fixed_subalgebra']:12s} "
        f"(tr={tr_p:2d}, |P^2-P|={idem_err:.1e})"
    )

z3_elem = next(e for e in hom_e6.inner_group if len(e) > 0)
z2_elem = next(e for e in hom_e6.outer_group if len(e) > 0)
kac_from_z3 = hom_e6.to_kac_automorphism(z3_elem, conjugacy="inn")
kac_from_z2 = hom_e6.to_kac_automorphism(z2_elem, conjugacy="aut")
print(
    f"Diagram -> Kac: inner Z3 -> {kac_from_z3.fixed_subalgebra} "
    f"(ord={kac_from_z3.order}), outer Z2 -> {kac_from_z2.fixed_subalgebra} "
    f"(ord={kac_from_z2.order})"
)
hom_e6  # noqa: B018

# %% [markdown]
# ## 10. Wreathed $3\mathrm{d}\ \mathcal{N}=4$ Coulomb Branches at Degree $t^1$
#
# Wreathing an unframed simply-laced affine Dynkin magnetic quiver
# $\mathsf{Q}(\mathfrak{g}^{(1)})$ by a diagram symmetry subgroup
# $H \le \mathrm{Aut}(\widetilde{D}(\mathfrak{g}))$ projects the $t^1$ Noether
# current multiplet onto the Chevalley-invariant subalgebra,
# $$
# \bigl[t^1\bigr]\,\mathrm{HS}_{\mathcal{C}}\!\left(
# \mathsf{Q}(\mathfrak{g}^{(1)}) \wr H;\, t, \mathbf{z}\right)
# = \chi_{\mathrm{adj}}\!\left(\mathfrak{g}^{\widehat{\rho}(H)}\right) \, .
# \tag{7}
# $$
# Aligning quiver vertex indices to extended Cartan labels via
# `hom.align_quiver(q_aff)` confirms exact agreement between (6) and the
# wreathed monopole formula for all subgroup classes of $E_6^{(1)}$ (`S3`)
# and $D_5^{(1)}$ (`D4`); on unframed $A_n^{(1)}$ cycles, matching
# `wreathed_hs` to $\mathfrak{g}^{\widehat{\rho}(H)}$ requires decoupling the
# overall $\mathrm{U}(1)$ at an $H$-invariant node (`decoupling_node in
# sg.fixed_nodes`).

# %%
last_match = None
for alg in ("E6", "D5"):
    q_aff = mq.affine_dynkin_quiver(alg)
    hom = mq.canonical_automorphism_lift(alg)
    inv_phi = {c: q for q, c in hom.align_quiver(q_aff).items()}
    print(f"=== {alg}^(1) Chevalley Lift vs. Wreathed Coulomb Branch (t^1) ===")
    for row in hom.subgroups_summary(up_to_conjugacy=True):
        q_cycles = [
            [[inv_phi[u] for u in cyc] for cyc in elem]
            for elem in row["subgroup"]
        ]
        sg_quiv = mq.generate_subgroup(q_cycles, nodes=list(q_aff.gauge_nodes))
        alg_chev = hom.fixed_point_subalgebra(sg_quiv, quiver=q_aff)
        last_match = q_aff.wreathed_hs(
            sg_quiv, order=1, refined=True, warn=False
        ).identify_algebra()
        print(
            f"  H={row['name']:7s} (ord {row['order']}) | "
            f"Chevalley={alg_chev:20s} | Coulomb={last_match.algebra}"
        )
last_match  # noqa: B018
