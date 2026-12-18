"""Tutorial 14: Twisted affine algebras, Kac automorphisms, Chevalley lifts."""

# %% [markdown]
# # Tutorial 14: Twisted Affine Algebras, Kac Automorphisms, and Chevalley Lifts
#
# A simple Lie algebra $\mathfrak{g}$ equipped with a diagram automorphism
# $\vartheta \in \mathrm{Out}(\mathfrak{g})$ of order $\ell \in \{1, 2, 3\}$
# defines an affine Kac--Moody algebra $\mathfrak{g}^{(\ell)}$ that encodes
# both outer foldings of $\mathfrak{g}$ and finite-order conjugacy classes in
# $\mathrm{Aut}(\mathfrak{g})$. In this tutorial, we compute generalized Cartan
# matrices together with Kac marks and comarks for all untwisted and twisted
# series, before classifying finite-order Kac automorphisms and Chevalley lifts
# of diagram symmetries. We then match the invariant subalgebras
# $\mathfrak{g}^{\widehat{\rho}(H)}$ against the spin-$1$ Coulomb-branch
# symmetry of wreathed $3\text{d}\ \mathcal{N}=4$ quivers, leaving global Lie
# groups and Stiefel--Whitney obstructions to Tutorial 15.
#
# ## 1. Affine Kac--Moody Algebras and Kac Marks
#
# Let us start with a diagram automorphism
# $\vartheta \in \mathrm{Out}(\mathfrak{g})$ of order $\ell \in \{1, 2, 3\}$
# (`valid_affine_twists`). The Kac--Moody algebra $\mathfrak{g}^{(\ell)}$
# (untwisted for $\ell = 1$ and twisted for $\ell > 1$) has a generalized
# Cartan matrix $A^{(\ell)}$ of size $(p + 1) \times (p + 1)$
# (`RootSpace.affine_cartan_matrix`). Every such matrix has corank $1$. The
# function `kac_marks` computes the Kac marks $\mathbf{a} = (a_0, \dots, a_p)$
# (or the comarks $\mathbf{a}^\vee$ when `dual=True`). Normalizing these
# coprime left and right null vectors by $a_0 = 1$ so that deleting node $0$
# recovers $\mathfrak{g}^\vartheta$, we have
# $$
# \sum_{i=0}^p a_i\,A_{ij}^{(\ell)} = 0 \, , \qquad
# \sum_{j=0}^p A_{ij}^{(\ell)}\,a_j^\vee = 0 \, , \qquad
# a_0 = 1 \, , \tag{1}
# $$
# where $a_0^\vee = 1$ holds for every series except $A_{2k}^{(2)}$ ($k \ge 1$).
# On $A_{2k}^{(2)}$, setting $a_0 = 1$ gives $\mathbf{a} = (1, 2, \dots, 2)$
# and $\mathbf{a}^\vee = (2, \dots, 2, 1)$ with
# $\mathfrak{g}^\vartheta = \mathfrak{so}(2k+1)$, reversing nodes
# $0 \leftrightarrow k$ relative to Kac's Table Aff 2. Deleting node $0$
# likewise recovers $B_k$ from $D_{k+1}^{(2)}$ and $C_k$ from $A_{2k-1}^{(2)}$,
# while $E_6^{(2)}$ and $D_4^{(3)}$ restrict to $F_4$ and $G_2$.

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
# ## 2. Coxeter Numbers and Bourbaki Versus Slansky Indexing
#
# The untwisted algebra $\mathfrak{g}^{(1)}$ ($p = r$, $a_0 = a_0^\vee = 1$)
# has Coxeter number $h(\mathfrak{g})$ and dual Coxeter number
# $h^\vee(\mathfrak{g})$ (`coxeter_number` and `dual_coxeter_number`) given by
# $$
# h(\mathfrak{g}) = \sum_{i=0}^r a_i \, , \qquad
# h^\vee(\mathfrak{g}) = \sum_{i=0}^r a_i^\vee \, , \tag{2}
# $$
# which coincide on simply-laced $ADE$ algebras and differ on $B_r$ and $C_r$
# as well as $F_4$ and $G_2$ (recall that a unitary quiver $\mathfrak{g}^{(1)}$
# with $\gcd_i N_i = 1$ is balanced if and only if $N_i = a_i^\vee$).
#
# Both `kac_marks` and `affine_marks` accept group names such as `"SU(5)^(2)"`
# and switch between Bourbaki and Slansky node numbering through `slansky`.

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
# ## 3. Semidirect Factorization of Affine Diagram Automorphisms
#
# The extended Dynkin diagram $\widetilde{D}(\mathfrak{g})$ of
# $\mathfrak{g}^{(1)}$ has an automorphism group
# (`affine_diagram_automorphisms`) that splits as the semidirect product
# $$
# \mathrm{Aut}\bigl(\widetilde{D}(\mathfrak{g})\bigr)
# \cong \Omega(\mathfrak{g}) \rtimes \mathrm{Out}(\mathfrak{g}) \, , \qquad
# \Omega(\mathfrak{g}) \cong Z(\widetilde{G}) \, , \tag{3}
# $$
# where the normal inner subgroup $\Omega(\mathfrak{g})$ (`inner_only=True`)
# acts transitively on the minuscule vertices $\{i \mid a_i = 1\}$ with trivial
# point stabilizers, while $\mathrm{Out}(\mathfrak{g})$
# (`outer_automorphism_group`) is the stabilizer fixing node $0$.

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
# Twisted Dynkin diagrams can still carry residual symmetries. For instance,
# $A_5^{(2)}$ preserves a $\mathbb{Z}_2$ exchange of its fork nodes whereas
# $E_6^{(2)}$ admits only the trivial symmetry, and setting
# `allow_factor_permutations=True` on a semisimple direct sum
# $\mathfrak{g}^{\oplus k}$ extends its componentwise automorphism group to the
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
# By Kac's theorem, every conjugacy class of automorphisms
# $\sigma \in \mathrm{Aut}(\mathfrak{g})$ of finite order $m$ is parameterized
# on $\mathfrak{g}^{(\ell)}$ ($\ell \in \{1, 2, 3\}$) by non-negative integers
# $\mathbf{s} = (s_0, \dots, s_p)$ (`kac_automorphisms`) satisfying
# $$
# m = \ell \sum_{i=0}^p a_i s_i \, , \qquad
# m_{\text{eff}} = \frac{m}{\gcd(s_0, s_1, \dots, s_p)} \, , \tag{5}
# $$
# with $m_{\text{eff}} = m$ whenever the labels are coprime. Deleting positive
# labels isolates $\mathfrak{g}^\sigma$. More precisely, the subdiagram
# $\{i \mid s_i = 0\}$ generates the semisimple part of $\mathfrak{g}^\sigma$
# (`.fixed_subalgebra`), accompanied by $\mathfrak{u}(1)^k$ of rank
# $k = |\{i \mid s_i > 0\}| - 1$, while `.grading_dimensions` records the
# dimensions of the $m$ eigenspaces of $\sigma$ on $\mathfrak{g}$. For
# $\mathfrak{e}_6$ at order $m = 2$, we obtain four classes (two inner on
# $E_6^{(1)}$ and two outer on $E_6^{(2)}$, each summing to $\dim \mathfrak{e}_6
# = 78$). Passing `faithful_only=False` adds the trivial morphism
# $\mathbf{s} = (2, 0, 0, 0, 0, 0, 0)$ of effective order $1$.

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
# ## 6. Constructing a Kac Automorphism and Basis Conversions
#
# The function `mq.kac_automorphism` constructs a `KacAutomorphism` from any
# Kac vector $\mathbf{s}$, recording the semisimple part of
# $\mathfrak{g}^\sigma$ in `.fixed_semisimple_part` together with the
# $\mathfrak{u}(1)$ rank and the active or zero node sets. For inner
# automorphisms on $\mathfrak{g}^{(1)}$, `.coweight` returns the rational
# coweight $\mu_\sigma^\vee \in P^\vee(\mathfrak{g}) \otimes \mathbb{Q}$ in the
# Bourbaki basis, while `.in_slansky()` converts the node ordering.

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
# Two Kac vectors $\mathbf{s}$ and $\mathbf{s}'$ on $\mathfrak{g}^{(1)}$ are
# conjugate in $\mathrm{Inn}(\mathfrak{g})$ (`conjugacy="inn"`) if and only if
# $\mathbf{s}' = \omega(\mathbf{s})$ for some $\omega \in \Omega(\mathfrak{g})$,
# whereas $\mathrm{Aut}(\mathfrak{g})$-conjugacy (`conjugacy="aut"`) quotients
# by $\mathrm{Out}(\mathfrak{g})$ as well. On $\mathfrak{so}(8)$, the outer
# $S_3$ triality action merges four $\mathrm{Inn}(D_4)$ involution classes on
# $D_4^{(1)}$ into two $\mathrm{Aut}(D_4)$ classes, while order-$3$ triality on
# $D_4^{(3)}$ fixes either $G_2$ or $A_2$.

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
# The exceptional algebra $E_8$ has neither center nor outer automorphisms.
# Since $\mathrm{Out}(E_8)$ and $\Omega(E_8)$ are both trivial, every coprime
# Kac vector $\mathbf{s} = (s_0, \dots, s_8)$ on $E_8^{(1)}$ with
# $\sum_{i=0}^8 a_i s_i = N$ labels a distinct conjugacy class in
# $\mathrm{Aut}(E_8) = \mathrm{Inn}(E_8)$.
#
# We check below how the order-$3$ classes partition $\dim E_8 = 248$ into
# $\mathbb{Z}_3$ eigenspaces.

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
# ## 9. Chevalley Lifts and Reynolds Projectors
#
# When $\widetilde{D}(\mathfrak{g})$ carries a diagram subgroup
# $H \le \mathrm{Aut}(\widetilde{D}(\mathfrak{g}))$, the function
# `canonical_automorphism_lift` constructs an integer representation
# $\widehat{\rho} : \mathrm{Aut}(\widetilde{D}(\mathfrak{g})) \to
# \mathrm{GL}(\mathfrak{g})$ on the Chevalley basis of $\mathfrak{g}$ without
# order doubling. Its Reynolds projector reads
# $$
# P_H = \frac{1}{|H|} \sum_{\gamma \in H} \widehat{\rho}(\gamma) \, , \qquad
# \mathfrak{g}^{\widehat{\rho}(H)} = \mathrm{im}(P_H) \, , \tag{6}
# $$
# where $\mathrm{tr}(P_H) = \dim \mathfrak{g}^{\widehat{\rho}(H)}$ for every
# subgroup $H$.
#
# Each permutation of $\widetilde{D}(\mathfrak{g})$ also maps back to Kac
# coordinates through `.to_kac_automorphism(...)`.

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
# ## 10. Wreathed $3\text{d}\ \mathcal{N}=4$ Coulomb Branches at Order $t^1$
#
# For simply-laced $\mathfrak{g}$, wreathing the quiver $Q(\mathfrak{g}^{(1)})$
# by a diagram subgroup $H \le \mathrm{Aut}(\widetilde{D}(\mathfrak{g}))$
# projects the $t^1$ spin-$1$ Noether-current multiplet on the Coulomb branch
# onto the invariant subalgebra (6) (`arXiv:2005.05273`, `arXiv:2609.20917`),
# so that
# $$
# \bigl[t^1\bigr]\,\mathrm{HS}_{\mathcal{M}_C}\!\left(
# Q(\mathfrak{g}^{(1)}) \wr H;\, t, \mathbf{z}\right)
# = \chi_{\mathrm{adj}}\!\left(\mathfrak{g}^{\widehat{\rho}(H)}\right) \, .
# \tag{7}
# $$
# We align the quiver vertices with the extended Cartan numbering through
# `hom.align_quiver(q_aff)` and confirm (7) for every subgroup class of
# $E_6^{(1)}$ and $D_5^{(1)}$ using `q_aff.wreathed_hs(..., order=1)`.
#
# On unframed $A_n^{(1)}$ cycles, any explicit decoupling node must lie in
# `sg.fixed_nodes` when $H$ fixes a vertex, while free shifts factor $(1 - t)$
# outside the cycle product.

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
