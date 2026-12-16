"""Tutorial 15: Global Lie groups, centers, and discrete 't Hooft anomalies."""

# %% [markdown]
# # Tutorial 15: Global Lie Groups, Centers, and Discrete 't Hooft Anomalies
#
# In this tutorial, we study the global topology of compact connected Lie
# groups $G = \widetilde{G} / Z_{\text{quot}}$ (continuing from the Kac
# automorphisms and Chevalley lifts of Tutorial 14) together with discrete
# lifting obstructions. The Cartan matrix of $\mathfrak{g}$ already fixes all
# of these invariants. Using the Smith normal form over $\mathbb{Z}$ in
# `mqtools`, we compute universal-cover centers
# $Z(\widetilde{G}) \cong P^\vee / Q^\vee$ and classify global forms before
# determining second Stiefel--Whitney classes in $H^2(BH, \pi_1(G))$.
#
# ## 1. Universal-Cover Centers from the Integer Smith Normal Form
#
# Let us first consider a compact, simply connected semisimple group
# $\widetilde{G}$ of rank $r$. Its center $Z(\widetilde{G})$ is the quotient of
# the coweight lattice
# $P^\vee = \bigoplus_{i=1}^r \mathbb{Z}\omega_i^\vee$ by the coroot sublattice
# $Q^\vee$, with $\alpha_j^\vee = \sum_{i=1}^r A_{ij}\omega_i^\vee$ in the
# Bourbaki pairing $A_{ij} = \langle \alpha_i, \alpha_j^\vee \rangle$.
# Computing the Smith normal form $U A V = S = \mathrm{diag}(d_1, \dots, d_r)$
# over $\mathbb{Z}$ gives
# $$
# Z(\widetilde{G}) \cong P^\vee / Q^\vee \cong \mathbb{Z}^r / A\mathbb{Z}^r
# \cong \bigoplus_{d_q > 1} \mathbb{Z}_{d_q} \, , \tag{1}
# $$
# where the non-trivial elements match the minuscule nodes
# $\{i \in \{1, \dots, r\} : a_i = 1\}$ of $\widetilde{D}(\mathfrak{g})$.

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
# ## 2. Center Group Arithmetic, Coweight Projections, and Central Phases
#
# Each `LieGroupCenter` object provides additive arithmetic in
# $P^\vee / Q^\vee$ together with subgroup enumeration and coweight lifting or
# projection. More precisely, for any coweight representative $c_z \in P^\vee$
# of $z \in Z(\widetilde{G})$, the central phase on an irreducible
# representation $V(\Lambda)$ reads
# $$
# \chi_\Lambda(z) = \exp\!\bigl(2\pi i\,\langle \Lambda, c_z \rangle\bigr) \, ,
# \qquad
# \langle \Lambda, c_z \rangle \equiv
# (\Lambda^{\mathsf{T}} V)\, S^{-1} (U c_z) \pmod{1} \, , \tag{2}
# $$
# where the unimodular matrices $U$ and $V$ diagonalize $A$ into $S$. Let us
# check $E_6$ as an illustration. The fundamental representation $\mathbf{27}$
# carries a non-trivial $\mathbb{Z}_3$ phase under triality, whereas the
# adjoint representation $\mathbf{78}$ has vanishing central charge.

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
# Every central subgroup $Z_{\text{quot}} \le Z(\widetilde{G})$ defines a
# connected Lie group $G = \widetilde{G} / Z_{\text{quot}}$ whose fundamental
# group and center are given by
# $$
# \pi_1(G) \cong Z_{\text{quot}} \, , \qquad
# Z(G) \cong Z(\widetilde{G}) / Z_{\text{quot}} \, , \tag{3}
# $$
# and which admits only representations $V(\Lambda)$ with trivial phase on
# $Z_{\text{quot}}$. Outer automorphisms of the Dynkin diagram can identify
# central subgroups inside $Z(\widetilde{G})$. In the case of
# $\mathfrak{so}(8)$, $S_3$ triality permutes the vector quotient
# $\mathrm{SO}(8)$ with the two semispinor groups, leaving $3$ isomorphism
# classes out of $5$ quotients. Higher-rank even orthogonal algebras behave
# quite differently. For $\mathfrak{so}(12)$, on the other hand, conjugation by
# $\mathrm{Out}(D_6)$ exchanges only $\mathrm{Ss}(12)$ with $\mathrm{Sc}(12)$
# and keeps $4$ distinct isomorphism classes since
# $\mathrm{SO}(12) \not\cong \mathrm{Ss}(12)$. We tabulate both quotient counts
# and low-rank coincidences among classical groups with `global_forms` below.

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
# ## 4. Tensor-Product Descent and Diagonal Semisimple Quotients
#
# We now test tensor products of representations together with diagonal
# quotients on semisimple products. Both `.admits_representation(...)` and
# `.allows_representation(...)` accept `RepSum` decompositions on any
# semisimple Lie algebra, confirming that the tensor square
# $\mathbf{8}_s \otimes \mathbf{8}_s$ descends to the vector quotient
# $\mathrm{SO}(8)$ even though an isolated $\mathbf{8}_s$ spinor is odd under
# the center.
#
# A diagonal quotient such as
# $(\mathrm{SU}(6) \times \mathrm{SU}(4)) / \mathbb{Z}_2$ likewise correlates
# the central charges of both simple factors.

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
# ## 5. Adjoint Conjugacy Classes of Torsion Homomorphisms
#
# Let us next turn to inner homomorphisms $\varphi : \mathbb{Z}_N \to G$ up to
# $G$-conjugacy. These classes correspond to Kac vectors
# $\mathbf{s} = (s_0, s_1, \dots, s_r)$ on $\mathfrak{g}^{(1)}$ whose coweight
# $c(\mathbf{s}) = \sum_{i=1}^r s_i \omega_i^\vee$ projects into
# $Z_{\text{quot}} \le P^\vee / Q^\vee$, modulo the alcove subgroup $\Omega_G$
# according to
# $$
# \frac{\mathrm{Hom}(\mathbb{Z}_N, G)}{\mathrm{Ad}_G}
# \;\longleftrightarrow\;
# \Bigl\{\mathbf{s} \in \mathcal{K}_N^{(1)}(\mathfrak{g}) :
# \bigl[c(\mathbf{s})\bigr] \in Z_{\text{quot}}\Bigr\} \Big/ \Omega_G \, ,
# \qquad
# \Omega_G = \bigl\{\omega \in \Omega(\mathfrak{g}) :
# z_\omega \in Z_{\text{quot}}\bigr\} \, . \tag{4}
# $$
# Taking central quotients on $D_4$ trades central elements for
# adjoint-faithful involutions while preserving the class count. Whereas
# $\mathrm{Spin}(8)$ and $\mathrm{SO}(8)$ share $4$ order-$2$ classes with
# $\mathrm{PSO}(8)$, setting `adjoint_faithful=True` isolates $1$ faithful
# class in $\mathrm{Spin}(8)$ versus $3$ in $\mathrm{SO}(8)$ and $4$ in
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
# ## 6. Central Extensions and Second Stiefel--Whitney Pullbacks
#
# Every global Lie group $G = \widetilde{G} / Z_{\text{quot}}$ sits inside the
# central extension
# $$
# 1 \longrightarrow Z_{\text{quot}} \longrightarrow \widetilde{G}
# \stackrel{\pi}{\longrightarrow} G \longrightarrow 1 \, , \qquad
# Z_{\text{quot}} \cong \pi_1(G) \, , \tag{5}
# $$
# which is classified by the universal second Stiefel--Whitney class
# $\widetilde{w}_2 \in H^2(BG, Z_{\text{quot}})$. Any homomorphism from a
# finite group pulls this obstruction class back (`arXiv:1712.09542`). When we
# lift $\varphi : \mathbb{Z}_N \to G$ by
# $\widetilde{\eta}(1) = \exp(2\pi i c / N) \in \widetilde{G}$, its $N$-th
# power defines $[c] = \widetilde{\eta}(1)^N \in Z_{\text{quot}}$ (up to $N$-th
# powers of central shifts) with cohomology class
# $$
# \varphi^* \widetilde{w}_2 = \bigl[[c]\bigr] \in
# H^2\bigl(B\mathbb{Z}_N, Z_{\text{quot}}\bigr) \cong
# Z_{\text{quot}} \big/ \bigl(N \cdot Z_{\text{quot}}\bigr) \, . \tag{6}
# $$
# Let us check $\mathrm{PSU}(3)$ at $N = 3$. In $\mathrm{PSU}(3)$, the
# $3$-cycle $\mathbf{s} = (1, 1, 1)$ lifts to $\mathrm{SU}(3)$ without
# obstruction. The fractional shifts $(2, 1, 0)$ and $(2, 0, 1)$, however,
# carry opposite classes of order $3$ in
# $H^2(B\mathbb{Z}_3, \mathbb{Z}_3) \cong \mathbb{Z}_3$ (`arXiv:2305.08185`;
# `arXiv:2609.20917`, Section 2.3.1). We compute all three cohomology classes
# with `mq.lifting_obstruction` in the next cell.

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
# ## 7. Coprime Pullbacks, Closure Defects, and $E_6 / \mathbb{Z}_3$ Wreathing
#
# If $\gcd(N, |Z_{\text{quot}}|) = 1$, the cohomology group
# $H^2(B\mathbb{Z}_N, Z_{\text{quot}})$ vanishes. In particular, the involution
# $\mathbf{s} = (1, 1, 0)$ ($N = 2$) on $\mathrm{PSU}(3)$ satisfies
# $\mathbb{Z}_3 / 2\mathbb{Z}_3 = 1$ and lifts to $\mathrm{SU}(3)$, whereas on
# $\mathrm{SU}(3)$ itself its unshifted coweight fails to close at order $2$
# (`lands_in_group=False`) rather than hitting an $H^2$ anomaly. By contrast,
# the order-$3$ fractional shift $(2, 1, 0, 0, 0, 0, 0)$ closes inside
# $E_6 / \mathbb{Z}_3$ yet carries `has_cohomological_obstruction=True` in
# $H^2(B\mathbb{Z}_3, \mathbb{Z}_3)$.
#
# For a diagram subgroup $H \le \mathrm{Aut}(\widetilde{D}(\mathfrak{g}))$,
# `mq.lifting_obstruction` restricts to
# $H_{\text{inn}} = H \cap \Omega(\mathfrak{g})$ and raises an
# `MqtoolsWarning` whenever $[H : H_{\text{inn}}] > 1$ (`arXiv:2609.20917`).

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
# Larger central quotients can trivialize an inner discrete anomaly without
# removing higher-order cohomology classes. On $D_5^{(1)}$ (where
# $Z(\mathrm{Spin}(10)) \cong \mathbb{Z}_4$), the inner $\mathbb{Z}_2$
# involution with $[c] = (2,)$ is obstructed in $\mathrm{SO}(10)$ since
# $2 \cdot \{0, 2\} = \{0\}$, yet becomes anomaly-free in $\mathrm{PSO}(10)$
# because $2 \cdot \mathbb{Z}_4 = \{0, 2\}$ absorbs $[c]$. The inner
# $\mathbb{Z}_4$ generator, by contrast, carries $[c] = (2,) \notin 4 \cdot
# \mathbb{Z}_4 = \{0\}$ and therefore stays obstructed in both global groups.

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
# ## 9. Semispinor Chirality Duality on $D_6$ and Diagonal Quotients
#
# Let us also examine even spin groups $D_{2n}$, whose universal cover has
# center $\mathbb{Z}_2 \times \mathbb{Z}_2$. On $D_6$, the two spinor diagram
# involutions exchange the semispinor quotients $\mathrm{Ss}(12)$ and
# $\mathrm{Sc}(12)$ in which they close at order $2$, while the Klein
# four-group $\Omega(D_6)$ populates three non-trivial entries in
# `.cyclic_obstructions` on $\mathrm{PSO}(12)$. Diagonal quotients of
# semisimple groups likewise couple the Kac coweights of their simple factors.
#
# We check this coupling below on
# $(\mathrm{SU}(3) \times \mathrm{SU}(2)) / \mathbb{Z}_6$ inside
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
# Finally, discrete quotients shift magnetic fluxes in
# $3\mathrm{d}\ \mathcal{N}=4$ quivers. A diagonal $\mathbb{Z}_2$ quotient of
# the center acting on a subset $\mathcal{S} \subset V^{\text{gauge}}$ of gauge
# nodes adds a half-integer coset of magnetic fluxes (shifted on $\mathcal{S}$)
# to the cocharacter lattice according to
# $$
# \Gamma_m\bigl(G / \mathbb{Z}_2\bigr)
# = \Gamma_m(G) \;\sqcup\;
# \left(\Gamma_m(G) + \frac{1}{2} \sum_{v \in \mathcal{S}} \mathbf{1}_v\right)
# \, , \tag{7}
# $$
# where the two disjoint sectors contribute additively to the monopole sum.
# Each cocharacter coset is computed in a separate pass. We select the shifted
# sector through `half_integer={...}` in `coulomb_hs` and sum both series
# below.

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
