"""Tutorial 15: Global Lie groups, centers, and discrete 't Hooft anomalies."""

# %% [markdown]
# # Tutorial 15: Global Lie Groups, Centers, and Discrete 't Hooft Anomalies
#
# Every compact connected semisimple Lie group with Lie algebra $\mathfrak{g}$
# is a central quotient $G = \widetilde{G} / Z_{\text{quot}}$ (with
# $\widetilde{G}$ its simply connected universal cover) by a subgroup
# $Z_{\text{quot}} \subset Z(\widetilde{G})$. All of these topological
# invariants follow from the Cartan matrix $A$. We continue from Tutorial 14
# using the Smith normal form over $\mathbb{Z}$ in `mqtools` to compute
# universal-cover centers and global forms $G$, together with Stiefel--Whitney
# lifting obstructions in $H^2(BH, \pi_1(G))$.
#
# ## 1. Universal-Cover Centers from the Smith Normal Form
#
# The center $Z(\widetilde{G})$ of a simply connected group $\widetilde{G}$ of
# rank $r$ is the quotient of the coweight lattice
# $P^\vee = \bigoplus_{i=1}^r \mathbb{Z}\omega_i^\vee$ by the coroot sublattice
# $Q^\vee$, where $\alpha_j^\vee = \sum_{i=1}^r A_{ij}\omega_i^\vee$ in the
# Bourbaki pairing $A_{ij} = \langle \alpha_i, \alpha_j^\vee \rangle$. From the
# Smith normal form $U A V = S = \mathrm{diag}(d_1, \dots, d_r)$ over
# $\mathbb{Z}$, `center_of` computes
# $$
# Z(\widetilde{G}) \cong P^\vee / Q^\vee \cong \mathbb{Z}^r / A\mathbb{Z}^r
# \cong \bigoplus_{d_q > 1} \mathbb{Z}_{d_q} \, . \tag{1}
# $$
# Its non-trivial elements match the minuscule nodes $a_i = 1$ of
# $\widetilde{D}(\mathfrak{g})$.

# %%
import warnings

import mqtools as mq


for spec in ("SU(4)", "Spin(10)", "Spin(12)", "E6", "E8", "SU(6) + SU(4)"):
    c_obj = mq.center_of(spec)
    print(
        f"Z({spec:13s}) = {c_obj.group_name:9s} "
        f"(order={c_obj.order:2d}, minuscule_nodes={c_obj.minuscule_nodes})"
    )

mq.plot_dynkins(
    ["A3", "D5", "D6", "E6"],
    cols=2,
    affine=True,
    show_indices=True,
    marks=True,
    title="Minuscule Affine Nodes (a_i = 1) Generating Z(G_sc)",
)
mq.center_of("Spin(12)")  # noqa: B018

# %% [markdown]
# ## 2. Center Arithmetic, Coweight Projections, and Central Phases
#
# The `LieGroupCenter` returned by `center_of` provides group addition and
# subgroup enumeration in $P^\vee / Q^\vee$, together with maps between
# central elements and coweights (`coweight_representative` and
# `project_coweight`). Given a coweight representative $c_z \in P^\vee$ of
# $z \in Z(\widetilde{G})$, `.character_phase` computes the phase acting on an
# irreducible representation $V(\Lambda)$ as
# $$
# \chi_\Lambda(z) = \exp\!\bigl(2\pi i\,\langle \Lambda, c_z \rangle\bigr) \, ,
# \qquad
# \langle \Lambda, c_z \rangle \equiv
# (\Lambda^{\mathsf{T}} V)\, S^{-1} (U c_z) \pmod{1} \, , \tag{2}
# $$
# where the unimodular matrices $U$ and $V$ diagonalize $A$, so that on $E_6$
# the fundamental $\mathbf{27}$ carries a $\mathbb{Z}_3$ phase while the
# adjoint $\mathbf{78}$ remains neutral.

# %%
z_d6 = mq.center_of("D6")
e1, e2 = (1, 0), (0, 1)
e_sum = z_d6.add(e1, e2)
cw_sum = z_d6.coweight_representative(e_sum)

z_e6 = mq.parse_algebra("E6").center()
gen_e6 = (1,)
phase_27 = z_e6.character_phase(mq.irrep("E6", "27"), gen_e6)
phase_78 = z_e6.character_phase(mq.irrep("E6", "78"), gen_e6)

print(
    f"Z(Spin(12)): factors={z_d6.invariant_factors}, "
    f"subgroups={len(z_d6.subgroups())}, "
    f"e1+e2={e_sum} (order={z_d6.element_order(e_sum)}, "
    f"2*e_sum={z_d6.scale(2, e_sum)})"
)
print(
    f"Coweight lift={cw_sum} -> projected={z_d6.project_coweight(cw_sum)} | "
    f"E6 Z3 phase on 27={phase_27}, on 78={phase_78}"
)
z_e6  # noqa: B018

# %% [markdown]
# ## 3. Global Forms of $\mathfrak{so}(8)$, Triality, and Selection Rules
#
# Quotients by subgroups $Z_{\text{quot}} \subset Z(\widetilde{G})$ classify
# all connected global forms $G = \widetilde{G} / Z_{\text{quot}}$
# (`global_forms`), whose homotopy and center groups satisfy
# $$
# \pi_1(G) \cong Z_{\text{quot}} \, , \qquad
# Z(G) \cong Z(\widetilde{G}) / Z_{\text{quot}} \, . \tag{3}
# $$
# A representation $V(\Lambda)$ of $\mathfrak{g}$ descends to $G$
# (`.admits_representation`) if and only if
# $\langle \Lambda, z \rangle \in \mathbb{Z}$ for all $z \in Z_{\text{quot}}$,
# since $Z_{\text{quot}}$ acts projectively on $V(\Lambda)$ otherwise. Outer
# automorphisms of $\mathfrak{g}$, however, can identify distinct central
# quotients as abstract Lie groups (`up_to_isomorphism=True`). In the case of
# $\mathfrak{so}(8)$, $S_3$ triality permutes the vector quotient
# $\mathrm{SO}(8)$ with the two semispinor groups $\mathrm{Ss}(8)$ and
# $\mathrm{Sc}(8)$, leaving $3$ isomorphism classes out of $5$ quotients. On
# $\mathfrak{so}(12)$, by contrast, conjugation by
# $\mathrm{Out}(D_6) \cong \mathbb{Z}_2$ exchanges only $\mathrm{Ss}(12)$ with
# $\mathrm{Sc}(12)$ while keeping $\mathrm{SO}(12)$ distinct, so $4$
# non-isomorphic global forms survive. We also check the classical low-rank
# isomorphisms $\mathrm{SO}(6) \cong \mathrm{SU}(4)/\mathbb{Z}_2$ and
# $\mathrm{Spin}(5) \cong \mathrm{USp}(4)$ through `lie_group`.

# %%
forms_d4 = mq.global_forms("SO(8)")
iso_d4 = mq.global_forms("SO(8)", up_to_isomorphism=True)
iso_d6 = mq.global_forms("SO(12)", up_to_isomorphism=True)

test_reps = ("8_v", "8_s", "8_c", "28")
for grp in forms_d4:
    allowed = [r for r in test_reps if grp.admits_representation(r)]
    print(
        f"  {grp.standard_name:7s} | pi_1={grp.fundamental_group_name:7s} | "
        f"Z(G)={grp.center_name:7s} | admits={allowed}"
    )
print(
    f"Quotient counts: |forms(D4)|={len(forms_d4)}, "
    f"|iso(D4)|={len(iso_d4)}, |iso(D6)|={len(iso_d6)}"
)
print(
    f"Classical coincidences: SO(6)~=SU(4)/Z2 is "
    f"{mq.lie_group('SO(6)').is_isomorphic_to('SU(4)/Z2')}, "
    f"Spin(5)~=USp(4) is {mq.lie_group('Spin(5)').is_isomorphic_to('USp(4)')}"
)
forms_d4[1]  # noqa: B018

# %% [markdown]
# ## 4. Tensor Products and Diagonal Semisimple Quotients
#
# Both `.admits_representation` and `.allows_representation` (for weight
# tuples) extend to `RepSum` tensor products on semisimple Lie groups. Thus
# $\mathbf{8}_s \otimes \mathbf{8}_s$ descends to $\mathrm{SO}(8)$ even though
# an isolated $\mathbf{8}_s$ spinor is odd under the center.
#
# Diagonal quotients such as
# $(\mathrm{SU}(6) \times \mathrm{SU}(4)) / \mathbb{Z}_2$ keep
# $(\mathbf{6}, \mathbf{4})$ while projecting out $(\mathbf{6}, \mathbf{1})$.

# %%
s8 = mq.irrep("SO(8)", "8_s")
so8 = mq.lie_group("SO(8)")
so4 = mq.lie_group("SO(4)")

diag_grp = mq.lie_group("(SU(6) x SU(4))/Z2")
bf_6_4 = mq.irrep("SU(6) + SU(4)", ((1, 0, 0, 0, 0), (1, 0, 0)))
f_6_1 = mq.irrep("SU(6) + SU(4)", ((1, 0, 0, 0, 0), (0, 0, 0)))

print(
    f"SO(8) admits 8_s: {so8.admits_representation(s8)} | "
    f"admits 8_s x 8_s: {so8.admits_representation(s8 * s8)}"
)
print(
    f"SO(4) vector ((1,),(1,)): {so4.allows_representation(((1,), (1,)))} | "
    f"chiral spinor ((1,),(0,)): {so4.allows_representation(((1,), (0,)))}"
)
print(
    f"(SU(6)xSU(4))/Z2 bifundamental: "
    f"{diag_grp.admits_representation(bf_6_4)} | "
    f"single factor (6, 1): {diag_grp.admits_representation(f_6_1)}"
)
diag_grp  # noqa: B018

# %% [markdown]
# ## 5. Torsion Homomorphisms and Adjoint Conjugacy Classes
#
# Inner homomorphisms $\varphi : \mathbb{Z}_N \to G$ up to $G$-conjugacy
# (`.torsion_homomorphisms`, or `kac_automorphisms` with `conjugacy=G`) are
# parameterized by Kac vectors $\mathbf{s} = (s_0, \dots, s_r)$ on
# $\mathfrak{g}^{(1)}$ whose coweight
# $c(\mathbf{s}) = \sum_{i=1}^r s_i \omega_i^\vee$ projects into
# $Z_{\text{quot}} \subset P^\vee / Q^\vee$. Modulo the alcove subgroup
# $\Omega_G$, this bijection reads
# $$
# \frac{\mathrm{Hom}(\mathbb{Z}_N, G)}{\mathrm{Ad}_G}
# \;\longleftrightarrow\;
# \Bigl\{\mathbf{s} \in \mathcal{K}_N^{(1)}(\mathfrak{g}) :
# \bigl[c(\mathbf{s})\bigr] \in Z_{\text{quot}}\Bigr\} \Big/ \Omega_G \, ,
# \qquad
# \Omega_G = \bigl\{\omega \in \Omega(\mathfrak{g}) :
# z_\omega \in Z_{\text{quot}}\bigr\} \, . \tag{4}
# $$
# On $D_4$ at $N = 2$, $\mathrm{Spin}(8)$ and $\mathrm{SO}(8)$ share the same
# class count ($4$) as $\mathrm{PSO}(8)$, whereas `adjoint_faithful=True` keeps
# $1$ class of order $2$ in $\mathrm{Ad}(\mathfrak{so}(8))$ for
# $\mathrm{Spin}(8)$ compared with $3$ for $\mathrm{SO}(8)$ and $4$ for
# $\mathrm{PSO}(8)$.

# %%
for g_name in ("Spin(8)", "SO(8)", "PSO(8)"):
    g_obj = mq.lie_group(g_name)
    t_homs = g_obj.torsion_homomorphisms(2)
    adj_homs = g_obj.torsion_homomorphisms(2, adjoint_faithful=True)
    kac_match = t_homs == mq.kac_automorphisms("D4", 2, conjugacy=g_obj)
    print(
        f"Hom(Z2, {g_name:7s})/Ad : {len(t_homs)} exact "
        f"({len(adj_homs)} adj-faithful, kac parity={kac_match}) -> "
        f"{[h.kac_labels for h in t_homs]}"
    )

so8_homs = mq.lie_group("SO(8)").torsion_homomorphisms(2)
mq.plot_dynkins(
    {f"{h.kac_labels} -> {h.fixed_subalgebra}": h for h in so8_homs},
    cols=2,
    show_indices=True,
    highlight_nonzero=True,
    title="Order-2 Conjugacy Classes in Hom(Z_2, SO(8)) / Ad",
)
mq.lie_group("PSO(8)")  # noqa: B018

# %% [markdown]
# ## 6. Central Extensions and Second Stiefel--Whitney Classes
#
# Each quotient $G = \widetilde{G} / Z_{\text{quot}}$ defines a central
# extension
# $$
# 1 \longrightarrow Z_{\text{quot}} \longrightarrow \widetilde{G}
# \stackrel{\pi}{\longrightarrow} G \longrightarrow 1 \, , \qquad
# Z_{\text{quot}} \cong \pi_1(G) \, , \tag{5}
# $$
# classified by the second Stiefel--Whitney class
# $\widetilde{w}_2 \in H^2(BG, Z_{\text{quot}})$ (`arXiv:1712.09542`, Section
# 2.2). Lifting a homomorphism $\varphi : \mathbb{Z}_N \to G$ to
# $\widetilde{\eta}(1) = \exp(2\pi i c / N) \in \widetilde{G}$ produces a
# central element $[c] = \widetilde{\eta}(1)^N \in Z_{\text{quot}}$ (up to
# $N$-th powers of central shifts), and `lifting_obstruction` computes its
# pullback class
# $$
# \varphi^* \widetilde{w}_2 = \bigl[[c]\bigr] \in
# H^2\bigl(B\mathbb{Z}_N, Z_{\text{quot}}\bigr) \cong
# Z_{\text{quot}} \big/ \bigl(N \cdot Z_{\text{quot}}\bigr) \, . \tag{6}
# $$
# A vanishing class guarantees that $\varphi$ lifts to $\widetilde{G}$. In
# quantum field theory, $\varphi^*\widetilde{w}_2 \neq 0$ instead signals a
# projective phase or mixed discrete 't Hooft anomaly under gauging. On
# $\mathrm{PSU}(3)$ at $N = 3$, for instance, the $3$-cycle
# $\mathbf{s} = (1, 1, 1)$ lifts to $\mathrm{SU}(3)$, whereas $(2, 1, 0)$ and
# $(2, 0, 1)$ carry opposite classes of order $3$ in
# $H^2(B\mathbb{Z}_3, \mathbb{Z}_3) \cong \mathbb{Z}_3$ (`arXiv:2305.08185`;
# `arXiv:2609.20917`, Section 2.3.1).

# %%
obs_psu3_diag = mq.lifting_obstruction((1, 1, 1), "PSU(3)")
obs_psu3_frac1 = mq.lifting_obstruction((2, 1, 0), "PSU(3)")
obs_psu3_frac2 = mq.lifting_obstruction((2, 0, 1), "PSU(3)")

for lbl, obs in (
    ("Affine 3-cycle s=(1,1,1)", obs_psu3_diag),
    ("Fractional shift s=(2,1,0)", obs_psu3_frac1),
    ("Fractional shift s=(2,0,1)", obs_psu3_frac2),
):
    print(
        f"  {lbl:26s}: class={obs.obstruction_class}, "
        f"order={obs.obstruction_order}, anomaly_free={obs.is_anomaly_free}"
    )

obs_psu3_frac1  # noqa: B018

# %% [markdown]
# ## 7. Coprime Orders, Order-$N$ Closure, and $E_6 / \mathbb{Z}_3$ Wreathing
#
# Whenever $\gcd(N, |Z_{\text{quot}}|) = 1$, multiplication by $N$ is an
# automorphism of $Z_{\text{quot}}$ and
# $H^2(B\mathbb{Z}_N, Z_{\text{quot}}) = 1$. On $\mathrm{PSU}(3)$, the
# order-$2$ involution $\mathbf{s} = (1, 1, 0)$ therefore has trivial
# obstruction (`stiefel_whitney_obstruction`) and lifts to $\mathrm{SU}(3)$,
# whereas on $\mathrm{SU}(3)$ itself the unshifted coweight fails to close at
# order $2$ (`lands_in_group=False`). The fractional shift
# $(2, 1, 0, 0, 0, 0, 0)$ of order $3$, by contrast, closes inside
# $E_6 / \mathbb{Z}_3$ with a non-trivial class in
# $H^2(B\mathbb{Z}_3, \mathbb{Z}_3)$ (`has_cohomological_obstruction=True`).
#
# When applied to a diagram subgroup
# $H \le \mathrm{Aut}(\widetilde{D}(\mathfrak{g}))$, `lifting_obstruction`
# restricts to the inner subgroup
# $H_{\text{inn}} = H \cap \Omega(\mathfrak{g})$ and issues an
# `MqtoolsWarning` if $[H : H_{\text{inn}}] > 1$ (`arXiv:2609.20917`).

# %%
obs_z2_psu3 = mq.stiefel_whitney_obstruction((1, 1, 0), "PSU(3)")
obs_z2_su3 = mq.lifting_obstruction((1, 1, 0), "SU(3)")

q_e6 = mq.affine_dynkin_quiver("E6")
with warnings.catch_warnings(record=True) as caught_w:
    warnings.simplefilter("always", mq.MqtoolsWarning)
    obs_e6_s3 = mq.lifting_obstruction(q_e6.symmetries, "E6/Z3", quiver=q_e6)

kac_e6_frac = mq.kac_automorphism("E6", (2, 1, 0, 0, 0, 0, 0), slansky=True)
obs_e6_frac = kac_e6_frac.lifting_obstruction("E6/Z3")

print(
    f"s=(1,1,0) on PSU(3): H^2={obs_z2_psu3.cohomology_group_name}, "
    f"lifts={obs_z2_psu3.lifts_to_simply_connected}"
)
print(
    f"s=(1,1,0) on SU(3) : lands_in_group={obs_z2_su3.lands_in_group}, "
    f"lifts={obs_z2_su3.lifts_to_simply_connected}"
)
print(
    f"E6^(1) S3 wreathing: inner_ord={obs_e6_s3.inner_subgroup_order}, "
    f"outer_idx={obs_e6_s3.outer_quotient_order}, "
    f"free={obs_e6_s3.is_anomaly_free}, warnings={len(caught_w)}"
)
print(obs_e6_frac.summary())
obs_e6_frac  # noqa: B018

# %% [markdown]
# ## 8. Anomaly Trivialization from $\mathrm{SO}(10)$ to $\mathrm{PSO}(10)$
#
# Quotients by larger central subgroups can trivialize a $\mathbb{Z}_2$ anomaly
# while leaving higher-order obstructions intact. We test all diagram subgroups
# of $D_5^{(1)}$ ($Z(\mathrm{Spin}(10)) \cong \mathbb{Z}_4$) with
# `canonical_automorphism_lift("D5")`. Here the inner $\mathbb{Z}_2$ subgroup
# with $[c] = (2,)$ is obstructed in $\mathrm{SO}(10)$ since
# $2 \cdot \{0, 2\} = \{0\}$, but becomes anomaly-free in $\mathrm{PSO}(10)$
# where $2 \cdot \mathbb{Z}_4 = \{0, 2\}$, whereas the inner $\mathbb{Z}_4$
# subgroup satisfies $[c] = (2,) \notin 4 \cdot \mathbb{Z}_4 = \{0\}$ and
# remains obstructed in both groups.

# %%
hom_d5 = mq.canonical_automorphism_lift("D5")
last_d5_obs = None
for sg in hom_d5.conjugacy_classes_of_subgroups():
    f_alg = hom_d5.fixed_point_subalgebra(sg)
    o_so = hom_d5.lifting_obstruction(sg, "SO(10)", warn=False)
    o_pso = hom_d5.lifting_obstruction(sg, "PSO(10)", warn=False)
    if sg.name == "Z4" and hom_d5.is_inner(sg):
        last_d5_obs = o_pso
    print(
        f"  {sg.name:6s} (ord {sg.order}) -> {f_alg:18s} | "
        f"SO(10) free={str(o_so.is_anomaly_free):5s} | "
        f"PSO(10) free={str(o_pso.is_anomaly_free):5s} "
        f"cls={o_pso.obstruction_class}"
    )

last_d5_obs  # noqa: B018

# %% [markdown]
# ## 9. Semispinor Quotients of $\mathrm{Spin}(12)$ and Semisimple Groups
#
# For $D_{2n}$, the center
# $Z(\mathrm{Spin}(4n)) \cong \mathbb{Z}_2 \times \mathbb{Z}_2$ admits three
# index-$2$ quotients. On $D_6$, the two spinor involutions of the diagram
# close at order $2$ in the semispinor quotients $\mathrm{Ss}(12)$ and
# $\mathrm{Sc}(12)$, while the inner subgroup
# $\Omega(D_6) \cong \mathbb{Z}_2 \times \mathbb{Z}_2$ produces three
# non-trivial pullbacks (`.cyclic_obstructions`) on $\mathrm{PSO}(12)$.
# Diagonal quotients such as
# $(\mathrm{SU}(3) \times \mathrm{SU}(2)) / \mathbb{Z}_6$ likewise couple the
# Kac coweights of each factor inside
# $H^2(B\mathbb{Z}_6, \mathbb{Z}_6) \cong \mathbb{Z}_6$.

# %%
hom_d6 = mq.canonical_automorphism_lift("D6")
vec_inv = [(0, 1), (5, 6)]
spin_invs = [
    cyc
    for cyc in hom_d6.inner_group
    if len(cyc) > 0 and [tuple(c) for c in cyc] != vec_inv
]
ss12, sc12 = mq.lie_group("Ss(12)"), mq.lie_group("Sc(12)")
ss_closures = [ss12.lifting_obstruction(c).lands_in_group for c in spin_invs]
sc_closures = [sc12.lifting_obstruction(c).lands_in_group for c in spin_invs]
obs_v4_pso12 = hom_d6.lifting_obstruction(
    hom_d6.inner_group, "PSO(12)", warn=False
)

g_su3_su2 = mq.lie_group("(SU(3) x SU(2))/Z6")
obs_comp_anom = g_su3_su2.lifting_obstruction([(4, 2, 0), (5, 1)])
obs_comp_free = g_su3_su2.lifting_obstruction([(2, 2, 2), (4, 2)])

print(f"Spinor closures: Ss(12)={ss_closures} vs Sc(12)={sc_closures}")
print(
    f"Klein V4 on PSO(12): H^2={obs_v4_pso12.cohomology_group_name}, "
    f"cyclic_obstructions={len(obs_v4_pso12.cyclic_obstructions)}"
)
print(
    f"(SU(3)xSU(2))/Z6: [(4,2,0),(5,1)] cls={obs_comp_anom.obstruction_class} "
    f"(free={obs_comp_anom.is_anomaly_free}) vs [(2,2,2),(4,2)] "
    f"cls={obs_comp_free.obstruction_class} "
    f"(free={obs_comp_free.is_anomaly_free})"
)
obs_comp_anom  # noqa: B018

# %% [markdown]
# ## 10. Partial $\mathbb{Z}_2$ Quotients on Magnetic Cocharacter Lattices
#
# A diagonal $\mathbb{Z}_2$ quotient on a subset
# $\mathcal{S} \subset V_{\text{gauge}}$ of gauge nodes in a
# $3\mathrm{d}\ \mathcal{N}=4$ quiver enlarges the magnetic cocharacter lattice
# to
# $$
# \Gamma_m\bigl(G / \mathbb{Z}_2\bigr)
# = \Gamma_m(G) \;\sqcup\;
# \left(\Gamma_m(G) + \frac{1}{2} \sum_{v \in \mathcal{S}} \mathbf{1}_v\right)
# \, . \tag{7}
# $$
# We select the shifted coset on a non-simply-laced $C_4$ quiver with
# `half_integer={...}` in `coulomb_hs` and add both sectors.

# %%
q_c4_cq = mq.Quiver(
    ["U(1)", "U(2)", "SU(2)", "U(2)", "U(1)"],
    [(0, 1, 1), (1, 2, 1), (3, 2, (1, 2, 1)), (4, 1, (1, 2, 1))],
)
hs_cq_int = q_c4_cq.coulomb_hs(
    order=2, decoupling_node=False, half_integer=False
)
hs_cq_half = q_c4_cq.coulomb_hs(
    order=2,
    decoupling_node=False,
    half_integer={0: 0, 1: 0, 2: 0, 3: 1, 4: 1},
)
hs_cq_total = hs_cq_int + hs_cq_half

c4_coords = {
    0: (0.0, 0.0),
    1: (1.5, 0.0),
    2: (3.0, 0.0),
    3: (4.5, 0.0),
    4: (1.5, 1.1),
}
print(f"Integer cocharacter sector      : {hs_cq_int.to_list()}")
print(f"Half-integer coset (nodes 3, 4) : {hs_cq_half.to_list()}")
print(f"Combined Z_2 quotient series    : {hs_cq_total.to_list()}")
q_c4_cq.plot(
    layout=c4_coords,
    label="algebra",
    node_size=460,
    figsize=(7.4, 3.3),
    title="C_4 Magnetic Quiver with Partial Z_2 Cocharacter Quotient",
)
hs_cq_total  # noqa: B018
