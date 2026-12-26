"""Tutorial 21: Hall--Littlewood gluing, Slodowy slices, and refinement."""

# %% [markdown]
# # Tutorial 21: Hall--Littlewood Gluing, Slodowy Slices, and Refinement
#
# In Tutorials 05 and 11, monopole sums traversed the magnetic lattice of every
# gauge node in a linear $T_\rho^\sigma[G]$ quiver. When several long
# $T_\rho[G]$ tails meet at a central gauge group, however, the total lattice
# rank grows with each leg length even though all tail nodes enter only through
# Hall--Littlewood factors on the central dual root lattice (arXiv:1403.0585).
#
# ## 1. Overview and Entry Points
#
# We organize the Hall--Littlewood machinery from root-system polynomials up to
# wreathed orthosymplectic quivers. Section 2 introduces
# `hall_littlewood_polynomial` and `dual_hall_littlewood_polynomial` on
# classical and exceptional root systems. Sections 3 and 4 compute transverse
# and resolved Slodowy slices (`slodowy_slice_hs`) together with
# $T_\rho^\sigma[G]$ Coulomb branches (`t_rho_sigma_coulomb_hs`). Here, five
# non-representable orthosymplectic families fall back at zero flux to their
# $3\text{d}$ mirror Higgs branches. Sections 5 and 6 glue legs onto $3\text{d}$
# star quivers (`hilbert_series_star_quiver`) and $4\text{d}$ Class
# $\mathcal{S}$ superconformal indices (`class_s_hl_index`), with or without
# outer-automorphism twist lines. Sections 7 and 8 cover Mode A tail collapse
# (`Quiver.hall_littlewood_hs`) and Mode B $[\mathrm{SO}(2N+1)]$-bridged mirrors
# of $D_p(\mathrm{USp}(2N))$, while Sections 9 and 10 treat continuous
# refinement under $\mathbb{Z}_2$ wreathing and $O(L)$ partition inversion.
#
# Let us check the active `mqtools` session first.

# %%
import sympy as sp

import mqtools as mq


t = sp.Symbol("t", positive=True)
w = sp.Symbol("w", positive=True)
hl_entrypoints = (
    "class_s_hl_index",
    "dual_hall_littlewood_polynomial",
    "get_generating_partitions",
    "hall_littlewood_polynomial",
    "hilbert_series_star_quiver",
    "slodowy_slice_hs",
    "t_rho_sigma_coulomb_hs",
)
hl_entrypoints_ready = all(hasattr(mq, name) for name in hl_entrypoints)

print("mqtools version          :", mq.__version__)
print("Top-level HL entry points:", hl_entrypoints_ready, len(hl_entrypoints))
print("Quiver.hall_littlewood_hs:", hasattr(mq.Quiver, "hall_littlewood_hs"))

# %% [markdown]
# ## 2. Hall--Littlewood and Dual Hall--Littlewood Polynomials
#
# A reductive group $G$ of rank $r$ with positive roots $\Delta_+$ and Weyl
# group $W$ associates to each coweight $\lambda$ the unnormalized dual
# Hall--Littlewood polynomial (arXiv:1403.0585, Section 2)
# $$
# \Psi_G^\lambda(\mathbf{x}; t)
# = \sum_{w \in W} w\!\left(
# \mathbf{x}^\lambda \prod_{\alpha \in \Delta_+}
# \frac{1 - t\,\mathbf{x}^{-\alpha}}{1 - \mathbf{x}^{-\alpha}}
# \right) \, , \tag{1}
# $$
# where dividing `(1)` by $W_\lambda(t) = \prod_i (1 - t^{d_i(W_\lambda)}) /
# (1 - t)$ defines the normalized polynomial $P_\lambda^G(\mathbf{x}; t) =
# \Psi_G^\lambda(\mathbf{x}; t) / W_\lambda(t)$. Here, $d_i(W_\lambda)$ denote
# the Casimir degrees of the stabilizer $W_\lambda \subseteq W$. The routine
# `hall_littlewood_polynomial` reproduces the Weyl character
# $\chi_\lambda^G(\mathbf{x})$ at $t = 0$ (`order=0`) without poles and accepts
# half-integer spinor weights on $\mathfrak{so}(2r)$ as well as Dynkin labels.
# Meanwhile, `dual_hall_littlewood_polynomial` computes the Levi-modified dual
# $\widehat{Q}_{\sigma, G}^\lambda$ (reducing to $\Psi_G^\lambda$ when
# `sigma=None`), which at $\lambda = \mathbf{0}$ becomes independent of
# $\mathbf{x}$ and satisfies
# $$
# \widehat{Q}_{\mathbf{0}}^G(\mathbf{x}; t)
# = W_G(t)
# = \prod_{i=1}^{r} \frac{1 - t^{d_i(G)}}{1 - t} \, . \tag{2}
# $$
#
# We check the $t = 0$ limit on $G_2$, the two spinors of $D_4$, and `(2)` on
# $G_2$ and $E_8$.

# %%
z1, z2 = sp.symbols("z1 z2", positive=True)
half = sp.Rational(1, 2)

hl_g2_7 = mq.hall_littlewood_polynomial(
    "G2", [1, 0], basis="dynkin", fugacities=[z1, z2], order=0
)
chi_g2_7 = mq.irrep_character("G2", (1, 0), fugacities=[z1, z2])
hl_g2_14 = mq.hall_littlewood_polynomial(
    "G2", [0, 1], basis="dynkin", fugacities=[z1, z2], order=0
)
chi_g2_14 = mq.irrep_character("G2", (0, 1), fugacities=[z1, z2])

d4_sp1_orth = mq.hall_littlewood_polynomial(
    "D4", [half, half, half, -half], basis="orthogonal", order=2, refined=False
)
d4_sp1_dyn = mq.hall_littlewood_polynomial(
    "D4", [0, 0, 1, 0], basis="dynkin", order=2, refined=False
)
d4_sp2_orth = mq.hall_littlewood_polynomial(
    "D4", [half, half, half, half], basis="orthogonal", order=2, refined=False
)

qhat_g2_0 = mq.dual_hall_littlewood_polynomial(
    "G2", [0, 0], basis="dynkin", order=6
)
qhat_e8_0 = mq.dual_hall_littlewood_polynomial(
    "E8", [0] * 8, basis="dynkin", order=6
)

print(
    "G2 t=0 Weyl limits (7, 14):",
    (int(hl_g2_7.unrefine().expr), int(hl_g2_14.unrefine().expr)),
    sp.expand(hl_g2_7.expr - chi_g2_7.expr) == 0,
    sp.expand(hl_g2_14.expr - chi_g2_14.expr) == 0,
)
print(
    "D4 spinor coweights       :",
    (d4_sp1_orth.expr, d4_sp1_dyn.expr, d4_sp2_orth.expr),
)
print("G2 zero-weight Poincare   :", qhat_g2_0.expr)
print("E8 zero-weight (order=6)  :", qhat_e8_0.expr)

# %% [markdown]
# ## 3. Transverse and Resolved Slodowy Slices
#
# The transverse Slodowy slice $\mathcal{S}_{\mathcal{N}, \rho}^G =
# \mathcal{S}_\rho \cap \mathcal{N}_G$ to a nilpotent orbit $\mathcal{O}_\rho
# \subset \mathcal{N}_G$ coincides with the Coulomb branch of $T_\rho[G^\vee]$.
# At zero background flux, `slodowy_slice_hs` computes the plethystic product
# $$
# \mathrm{HS}\!\left(\mathcal{S}_{\mathcal{N}, \rho}^G;\, \mathbf{y}, t\right)
# = \left(\prod_{i=1}^{r} \bigl(1 - t^{d_i(G)}\bigr)\right)
# K_\rho^G(\mathbf{y}; t) \, , \tag{3}
# $$
# where $K_\rho^G(\mathbf{y}; t)$ is determined by the branching of
# $\mathfrak{g}$ under $\rho(\mathfrak{su}(2)) \oplus \mathfrak{f}_\rho$ with
# commutant fugacities $\mathbf{y}$. Non-zero background flux $\mathbf{n}$
# resolves the boundary and satisfies the Langlands-dual relation
# $\mathrm{HS}(\mathcal{S}_{\mathcal{N}, \rho, \mathbf{n}}^G) =
# \mathrm{HS}(\mathcal{M}_C(T_\rho[G^\vee])|_{\mathbf{n}})$ (arXiv:2007.04667,
# Appendix A, (A.3)--(A.5)). We test `(3)` on the subregular orbit `"G2(a1)"`
# ($\mathbb{C}^2 / S_3$) and minimal orbit `"A1"` of $G_2$. Next, we compare
# both very-even `[2, 2, 2, 2]` spinor branches `"I"` and `"II"` of $D_4$
# against `[3, 1, 1, 1, 1, 1]` under triality and check the resolved flux
# identity between $B_2$ and $\mathrm{USp}(4)$.

# %%
sl_g2_subreg = mq.slodowy_slice_hs("G2", "G2(a1)", order=6, refined=False)
sl_g2_min = mq.slodowy_slice_hs("G2", "A1", order=2, refined=True)

sl_d4_vec = mq.slodowy_slice_hs("D4", [3, 1, 1, 1, 1, 1], order=2, refined=True)
sl_d4_i = mq.slodowy_slice_hs(
    "D4", [2, 2, 2, 2], spinor="I", order=2, refined=True
)
sl_d4_ii = mq.slodowy_slice_hs(
    "D4", [2, 2, 2, 2], spinor="II", order=2, refined=True
)

sl_b2_flux = mq.slodowy_slice_hs(
    "B2",
    [3, 1, 1],
    background_flux=[1, 0],
    basis="orthogonal",
    order=3,
    refined=False,
)
tr_usp4_flux = mq.t_rho_sigma_coulomb_hs(
    "USp(4)",
    [3, 1, 1],
    [1, 1, 1, 1],
    background_flux=[1, 0],
    basis="orthogonal",
    order=3,
    refined=False,
)

print("G2 subregular G2(a1)      :", sl_g2_subreg.expr)
print(
    "G2 minimal A1 commutant   :",
    sl_g2_min.identify_algebra().algebra,
    "|",
    sl_g2_min.unrefine().expr,
)
print(
    "D4 triality (vec, I, II)  :",
    (
        sl_d4_vec.identify_algebra().algebra,
        sl_d4_i.identify_algebra().algebra,
        sl_d4_ii.identify_algebra().algebra,
    ),
    "|",
    sl_d4_i.unrefine().expr,
)
print(
    "Resolved B2 vs USp(4) flux:",
    sp.expand(sl_b2_flux.expr - tr_usp4_flux.expr) == 0,
    "|",
    sl_b2_flux.expr,
)

# %% [markdown]
# ## 4. Generalized $T_\rho^\sigma[G]$ Coulomb Branches
#
# The intersection $\mathcal{S}_{\mathcal{N}, \rho}^G \cap
# \overline{\mathcal{O}}_\sigma$ realizes the Coulomb branch of
# $T_\rho^\sigma[G^\vee]$. At background flux $\mathbf{n}$,
# `t_rho_sigma_coulomb_hs` computes (arXiv:1403.0585, Section 4;
# arXiv:1410.1548, Sections 3--4)
# $$
# \mathrm{HS}\!\left(
# \mathcal{M}_C\bigl(T_\rho^\sigma[G^\vee]\bigr)\big|_{\mathbf{n}};\,
# \mathbf{y}, t
# \right)
# = t^{p_\sigma(\mathbf{n})/2}\,(1 - t)^r\,K_\rho^G(\mathbf{y}; t)\,
# \widehat{Q}_{\sigma, G}^{\mathbf{n}}\!\left(
# \mathbf{a}_\rho(t^{1/2}, \mathbf{y});\, t
# \right) \, , \tag{4}
# $$
# where $p_\sigma(\mathbf{n})$ is the signed-block shift of the flavor dressing
# and $\mathbf{a}_\rho$ substitutes the $\mathfrak{su}(2)_\rho \oplus
# \mathfrak{f}_\rho$ weights into $\widehat{Q}_{\sigma, G}^{\mathbf{n}}$. Here,
# `ortho_global_form` separates `"O+"` (Variant I) from `"SO"` (Variant II).
# Five orthosymplectic families—including $\mathrm{USp}'(2N)$ legs and
# non-Richardson orbits such as $\sigma = [5, 3]$ in $\mathrm{SO}(8)$—do not
# admit `(4)` (arXiv:1410.1548, Sections 3--4), so `t_rho_sigma_coulomb_hs`
# delegates them at zero flux to their $3\text{d}$ mirror Higgs branches.
#
# Let us check these regimes on $\mathrm{SO}(5)$, $\mathrm{USp}(6)$,
# $\mathrm{USp}'(4)$, and $\mathrm{SO}(8)$.

# %%
trs_so5_op = mq.t_rho_sigma_coulomb_hs(
    "SO(5)", [1] * 5, [2, 2, 1], ortho_global_form="O+", order=3, refined=False
)
trs_so5_so = mq.t_rho_sigma_coulomb_hs(
    "SO(5)", [1] * 4, [3, 1, 1], ortho_global_form="SO", order=2, refined=False
)

trs_usp6_m0 = mq.t_rho_sigma_coulomb_hs(
    "USp(6)",
    [1] * 7,
    [4, 1, 1],
    background_flux=[0, 0, 0],
    order=2,
    refined=False,
)
trs_usp6_m1 = mq.t_rho_sigma_coulomb_hs(
    "USp(6)",
    [1] * 7,
    [4, 1, 1],
    background_flux=[1, 0, 0],
    order=sp.Rational(5, 2),
    refined=False,
)

trs_uspp4_fb = mq.t_rho_sigma_coulomb_hs(
    "USp'(4)", [1] * 4, [1] * 4, order=2, refined=False, warn=False
)
trs_so8_53 = mq.t_rho_sigma_coulomb_hs(
    "SO(8)", [1] * 8, [5, 3], order=2, refined=False, warn=False
)

print("SO(5) Variant I (O+)      :", trs_so5_op.expr)
print("SO(5) Variant II (SO)     :", trs_so5_so.expr)
print("USp(6) [4,1,1] flux [0]   :", trs_usp6_m0.expr)
print("USp(6) [4,1,1] flux [1,0] :", trs_usp6_m1.expr)
print("USp'(4) mirror fallback   :", trs_uspp4_fb.expr)
print("SO(8) [5,3] fallback      :", trs_so8_53.expr)

# %% [markdown]
# ## 5. Star-Quiver Gluing and Untwisted Class $\mathcal{S}$ Indices
#
# Gauging $k$ legs $T_{\rho^{(a)}}[G^\vee]$ ($a = 1, \dots, k$) at a central
# group $G^\vee$ with $g$ adjoint loops leaves only the central coweights
# $\mathbf{n}$ in the monopole sum, so `hilbert_series_star_quiver` computes
# (arXiv:1403.0585, Section 5)
# $$
# \mathrm{HS}_{\text{star}}(\mathbf{y}; t)
# = \sum_{\mathbf{n} \ge 0} t^{\Delta_{\text{vec}}(\mathbf{n}, g)}\,
# P_{G^\vee}(\mathbf{n}; t)\,\prod_{a=1}^{k}
# \mathrm{HS}\!\left(
# \mathcal{M}_C\bigl(T_{\rho^{(a)}}[G^\vee]\bigr)\big|_{\mathbf{n}};\,
# \mathbf{y}^{(a)}, t
# \right) \, , \tag{5}
# $$
# where $P_{G^\vee}(\mathbf{n}; t)$ is the central Casimir factor. The routine
# `class_s_hl_index` computes the $4\text{d}$ Class $\mathcal{S}$ index of type
# $J \in \{A_r, D_r, E_{6,7,8}\}$ by summing normalized structure constants over
# representations of $J$ (arXiv:1403.4604, Section 3.2).
#
# We compute the one-instanton $E_6$ and $E_8$ star quivers together with the
# untwisted $E_6$ fixture `["0", "A2+A1", "E6(a1)"]` ($27$ free hypermultiplets
# plus the minimal $E_8$ orbit, giving $\binom{55}{2} + 248 = 1733$ at $t$).

# %%
hs_e6_star_ref = mq.hilbert_series_star_quiver(
    "SU(3)", [[1, 1, 1]] * 3, order=1, refined=True
)
hs_e6_star = mq.hilbert_series_star_quiver(
    "SU(3)", [[1, 1, 1]] * 3, order=3, refined=False
)
hs_e8_star = mq.hilbert_series_star_quiver(
    "SU(6)", [[2, 2, 2], [3, 3], [1] * 6], order=1, refined=False
)
idx_e6_cs = mq.class_s_hl_index(
    "E6", ["0", "A2+A1", "E6(a1)"], order=1, refined=False
)

print(
    "1-instanton E6 star       :",
    hs_e6_star_ref.identify_algebra().algebra,
    "|",
    hs_e6_star.expr,
)
print("1-instanton E8 (order=1)  :", hs_e8_star.expr)
print("Untwisted E6 Class S index:", idx_e6_cs.expr)

# %% [markdown]
# ## 6. Twisted Root-Length-Duality Foldings
#
# Outer-automorphism twist lines on a punctured Riemann surface restrict the
# $4\text{d}$ representation sum in `class_s_hl_index` to invariant weights of
# $J$ descending to $G_{\text{fold}}$ ($A_{2r-1} \to C_r$, $D_N \to B_{N-1}$,
# $A_{2n} \to B_n$, $E_6 \to F_4$, or $D_4 \to G_2$). Mirror symmetry glues the
# dual legs onto a central $G_{\text{fold}}^\vee$ node in
# `hilbert_series_star_quiver`. Root-length duality identifies the twisted $A_3$
# sphere carrying two $B_2$ punctures $[1^5]$ and one untwisted $[2, 2]$ with
# the twisted $D_4$ sphere carrying two $C_3$ punctures $[2^3]$ and one
# untwisted $[3^2, 1^2]$ (arXiv:1403.2384, Section 3.1). Both $4\text{d}$
# indices and both $3\text{d}$ mirrors with central $\mathrm{USp}(4)$ or
# $\mathrm{SO}(7)$ nodes give $1 + 39\,t + 878\,t^2 + 13396\,t^3$. We also
# compute Fixtures `#99` ($[(E_6)_6]^3$, $234 = 3 \times 78$) and `#14`
# ($(E_8)_{12} \times (E_6)_6$, $326 = 248 + 78$) in twisted $E_6 \to F_4$
# (arXiv:1501.00357, Section 4.2). Finally, we check the four-punctured twisted
# $A_2$ sphere against its $3\text{d}$ mirror with two $\mathrm{USp}'(2)$ legs
# on $\mathrm{USp}(2)$ (arXiv:1412.8129).

# %%
a3_puncs = [("B2", [1] * 5), ("B2", [1] * 5), ("A3", [2, 2])]
d4_puncs = [("C3", [2, 2, 2]), ("C3", [2, 2, 2]), ("D4", [3, 3, 1, 1])]
tw_a3_4d = mq.class_s_hl_index("A3", a3_puncs, order=3, refined=False)
tw_a3_3d = mq.hilbert_series_star_quiver(
    "USp(4)", a3_puncs, order=3, refined=False
)
tw_d4_4d = mq.class_s_hl_index("D4", d4_puncs, order=3, refined=False)
tw_d4_3d = mq.hilbert_series_star_quiver(
    "SO(7)", d4_puncs, order=3, refined=False
)

fix_99 = mq.class_s_hl_index(
    "E6", ["F4(a3)_t", "0_t", "E6(a1)"], order=2, refined=False
)
fix_14 = mq.class_s_hl_index(
    "E6", ["F4_t", "0_t", "2A2"], order=1, refined=False
)

tw_a2_4d = mq.class_s_hl_index(
    "A2",
    [("USp(2)", [1, 1])] * 2 + [("A2", [1, 1, 1])] * 2,
    order=2,
    refined=False,
)
tw_a2_3d = mq.hilbert_series_star_quiver(
    "USp(2)",
    [("USp'(2)", [1, 1])] * 2 + [("A2", [1, 1, 1])] * 2,
    order=2,
    refined=False,
)

print(
    "4-way A3<->D4 folding     :",
    tw_a3_4d == tw_a3_3d == tw_d4_4d == tw_d4_3d,
    "|",
    tw_a3_4d.expr,
)
print("Twisted E6 Fixture #99    :", fix_99.expr)
print("Twisted E6 Fixture #14    :", fix_14.expr)
print(
    "Twisted A2 4d/3d parity   :",
    tw_a2_4d == tw_a2_3d,
    "|",
    tw_a2_3d.expr,
)

# %% [markdown]
# ## 7. Mode A Tail Collapse and Wreathed Star Quivers
#
# On any `Quiver`, `coulomb_hs(..., method=...)` accepts `"monopole"`,
# `"hall_littlewood"` (aliased by `q.hall_littlewood_hs(...)`), or the default
# `"auto"`. In Mode A, every recognized $T_\rho[G]$ chain is replaced by its
# glued factor `(4)` on the attachment node while preserving any non-$T_\rho$
# subgraphs and topological fugacities. Since diagram automorphisms permute
# identical $T_\rho[G]$ legs by exchanging their Hall--Littlewood factors at the
# central coweight $\mathbf{n}$, Mode A applies to `q.wreathed_hs(...)` as well.
# The Sicilian $T_4$ quiver collapses from ten gauge nodes of total rank $22$ to
# a single $\mathrm{U}(4)$ sum with $45 = 3 \times 15$ moment maps of
# $\mathfrak{su}(4)^3$ at $t$ and $128 = 2 \times 4^3$ trifundamentals at
# $t^{3/2}$, while $\mathbb{Z}_2$ leg wreathing on $E_6^{(1)}$ folds
# $\mathfrak{e}_6$ ($78$) to $\mathfrak{f}_4$ ($52$).

# %%
q_t4 = mq.star_quiver([[1, 1, 1, 1]] * 3)
hs_t4_hl = q_t4.hall_littlewood_hs(order=2)
hs_t4_auto = q_t4.coulomb_hs(order=2, method="auto")
hs_t4_mono_o1 = q_t4.coulomb_hs(order=1, method="monopole")
hs_t4_ref = q_t4.hall_littlewood_hs(order=1, refined=True)

q_e6_aff = mq.affine_dynkin_quiver("E6")
hs_e6_hl = q_e6_aff.hall_littlewood_hs(order=1, refined=True)
hs_e6_z2_hl = q_e6_aff.wreathed_hs(
    "Z2", order=1, refined=True, method="hall_littlewood"
)
hs_e6_z2_mono = q_e6_aff.wreathed_hs(
    "Z2", order=1, refined=True, method="monopole"
)

print(
    "Sicilian T4 parity & alg  :",
    (hs_t4_hl == hs_t4_auto, hs_t4_ref.unrefine() == hs_t4_mono_o1),
    "|",
    hs_t4_ref.identify_algebra().algebra,
    "|",
    hs_t4_hl.expr,
)
print(
    "E6^(1) unwreathed -> Z2   :",
    hs_e6_hl.identify_algebra().algebra,
    "->",
    hs_e6_z2_hl.identify_algebra().algebra,
    "|",
    hs_e6_z2_hl == hs_e6_z2_mono,
    "|",
    hs_e6_z2_hl.unrefine().expr,
)

# %% [markdown]
# ## 8. Mode B $[\mathrm{SO}(2N+1)]$-Flavor-Bridge Gluing
#
# Three-dimensional mirrors of $4\text{d}$ Argyres--Douglas theories
# $D_p(\mathrm{USp}(2N))$ couple a bad $T_\rho[\mathrm{SO}(2N+1)]$ tail
# $\mathrm{SO}(1) - \mathrm{USp}(2) - \dots - \mathrm{USp}(2N)$ to unitary gauge
# nodes together with an $[\mathrm{SO}(1)]$ half-hypermultiplet flavor bridge on
# $\mathrm{USp}(2N)$ (arXiv:2208.11130, Section 3.2.1, (3.31)--(3.33)). Since
# the standalone tail is bad in the Gaiotto--Witten sense, a direct monopole sum
# over the orthosymplectic chain diverges; decomposing the
# $\mathfrak{so}(2N+1)$ Higgs symmetry of $T_\rho[\mathrm{SO}(2N+1)]$ into
# $\mathfrak{u}(1)^N \oplus \mathfrak{so}(1)$ allows Mode B to glue the tail
# over the $C_N$ dual root lattice (arXiv:2505.03875, Section 6.2)
# $$
# \mathrm{HS}_{\text{Mode B}}(z, \mathbf{x}; t)
# = \sum_{\mathbf{n} \ge 0} \sum_{m \in \mathbb{Z}}
# t^{\Delta_{\text{bridge}}(\mathbf{n}, m)}\,z^m\,P_{\mathrm{U}(1)}(t)\,
# \mathrm{HS}_{\text{unitary}}(m; t)\,
# \mathrm{HS}\!\left(
# \mathcal{M}_C\bigl(T_\rho[\mathrm{SO}(2N+1)]\bigr)\big|_{|m|};\,
# \mathbf{x}, t
# \right) \, , \tag{6}
# $$
# keeping both the unitary topological fugacity $z$ and the $\mathrm{USp}(2N)$
# Cartan fugacities $\mathbf{x}$.
#
# We test `(6)` on $D_1(\mathrm{USp}(2))$, $D_3(\mathrm{USp}(2))$,
# $D_5(\mathrm{USp}(4))$, and the shortened $\rho = [2, 2]$ puncture closure
# (arXiv:2208.11130, Section 3.3.2, (3.40)).

# %%
q_d1 = mq.Quiver(
    ["SO(1)", "USp(2)", "[SO(1)]", "U(1)"], [(0, 1), (1, 2), (1, 3)]
)
hs_d1 = q_d1.coulomb_hs(order=2)

q_d3 = mq.Quiver(
    ["SO(1)", "USp(2)", "[SO(1)]", "U(1)", "[2]"],
    [(0, 1), (1, 2), (1, 3), (3, 4)],
)
hs_d3_u = q_d3.coulomb_hs(order=3)
hs_d3_unitary = mq.Quiver("[1] - 1 - 1 - [2]").coulomb_hs(order=3)
hs_d3_ref = q_d3.coulomb_hs(order=2, refined=True)

q_d5 = mq.Quiver(
    ["SO(1)", "USp(2)", "SO(3)", "USp(4)", "[SO(1)]", "U(1)", "[2]"],
    [(0, 1), (1, 2), (2, 3), (3, 4), (3, 5, 2), (5, 6)],
)
hs_d5_u = q_d5.coulomb_hs(order=3)
hs_d5_ref = q_d5.coulomb_hs(order=2, refined=True)

q_22_so = mq.Quiver(
    ["SO(1)", "USp(2)", "[SO(1)]", "U(1)", "[1]", "U(1)", "[1]"],
    [(0, 1), (1, 2), (1, 3), (3, 4), (1, 5), (5, 6)],
)
hs_22_so = q_22_so.coulomb_hs(order=3)

print("D1(USp(2)) free hyper     :", hs_d1.expr)
print(
    "D3(USp(2)) mirror & alg   :",
    hs_d3_u == hs_d3_unitary,
    "|",
    hs_d3_ref.identify_algebra().algebra,
    "|",
    hs_d3_u.expr,
)
print(
    "D5(USp(4)) alg & series   :",
    hs_d5_ref.identify_algebra().algebra,
    "|",
    hs_d5_u.expr,
)
print("Shortened [2, 2] closure  :", hs_22_so.expr)

# %% [markdown]
# ## 9. Continuous Orthosymplectic Refinement and $\mathbb{Z}_2$ Wreathing
#
# Magnetic quivers for $6\text{d}$ $(1, 0)$ conformal matter probing $D$-type
# singularities attach two $T_\rho[\mathrm{SO}(2N)]$ legs and an antisymmetric
# $\mathrm{USp}(2k)$ E-string node to a central $\mathrm{SO}(2N)$ group
# (arXiv:2504.03830, Section 5, (5.15)). Setting `refined="w"` grades the
# monopole sum only by the $\mathbb{Z}_2$ magnetic-parity fugacity $w$
# ($w^2 = 1$). Passing `refined=True` instead collapses both
# $T_\rho[\mathrm{SO}(2N)]$ tails with continuous Cartan fugacities $x_i$ while
# retaining $w$ on the central core, so `.identify_algebra()` decomposes the
# $t^1$ adjoint character in $(x_i, w)$. We compare both refinements under
# $\mathbb{Z}_2$ wreathing on Theory 1 ($A_3^{\mathfrak{so}(6)}([3, 1^3],
# [3, 1^3])$, arXiv:2504.03830, Section 5, (5.18), (5.21)) and Theory 4
# ($A_2^{\mathfrak{so}(8)}([3^2, 1^2], [3^2, 1^2])$, arXiv:2504.03830,
# Section 6, (6.1)--(6.2)). Wreathing Theory 1 projects $\mathfrak{su}(4)$ down
# to $\mathfrak{usp}(4) \cong B_2$ ($10$ at $t$). Theory 4 starts from
# $\mathfrak{su}(3) \oplus \mathfrak{su}(3)$ of dimension $16$, and its
# $\mathbb{Z}_2$-wreathed series $1 + (5 + 6 w)\,t + (65 + 56 w)\,t^2$ leaves
# both $\mathfrak{su}(2) \oplus \mathfrak{su}(3)$ (`"A1 + A2"`) and
# $\mathfrak{usp}(4) \oplus \mathfrak{u}(1)$ (`"B2 + U1"`) open under $w$ alone.
# Two continuous leg fugacities survive under `refined=True`, selecting
# `"A1 + A2"`.

# %%
q_th1 = mq.Quiver(
    ["SO(2)", "USp(2)", "SO(6)", "USp(2)", "SO(2)", "USp(8)"],
    [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),
        (2, 5),
        (5, 5, (1, 1, "antisymmetric")),
    ],
)
hs_th1_unw_w = q_th1.coulomb_hs(order=2, refined="w")
hs_th1_wr_w = q_th1.wreathed_hs("Z2", order=2, refined="w")
hs_th1_wr_ref = q_th1.wreathed_hs("Z2", order=2, refined=True)

q_th4 = mq.Quiver(
    ["SO(2)", "USp(4)", "SO(8)", "USp(4)", "SO(2)", "USp(6)"],
    [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),
        (2, 5),
        (5, 5, (1, 1, "antisymmetric")),
    ],
)
hs_th4_ref = q_th4.coulomb_hs(order=2, refined=True)
hs_th4_wr_w = q_th4.wreathed_hs("Z2", order=2, refined="w")
hs_th4_wr_ref = q_th4.wreathed_hs("Z2", order=2, refined=True)
th4_w_cands = sorted(
    {m.algebra for m in hs_th4_wr_w.identify_algebra(return_all=True)}
)
th4_ref_cands = [
    m.algebra for m in hs_th4_wr_ref.identify_algebra(return_all=True)
]

print("Theory 1 unwreathed (w)   :", hs_th1_unw_w.expr)
print(
    "Theory 1 Z2 (w vs True)   :",
    hs_th1_wr_w.expr,
    "|",
    hs_th1_wr_ref.identify_algebra().algebra,
)
print("Theory 4 unwreathed alg   :", hs_th4_ref.identify_algebra().algebra)
print("Theory 4 Z2 (w-only cands):", th4_w_cands)
print(
    "Theory 4 Z2 (refined=True):",
    [s.name for s in hs_th4_wr_ref.fugacities],
    "->",
    th4_ref_cands,
)

# %% [markdown]
# ## 10. Linear-Time Partition Inversion on Star Quivers
#
# The function `get_generating_partitions(Q)` walks outward from the central
# node of an unframed star quiver $Q$ along each leg of length $L$ and recovers
# the $T_{\rho^{(a)}}[G]$ partitions from the rank-jump differences in $O(L)$
# steps, distinguishing $T_\rho[\mathrm{USp}(2N)]$ ($B$-partitions of $2N + 1$)
# from $T_\rho[\mathrm{USp}'(2N)]$ ($C$-partitions of $2N$) on the same
# $\mathrm{USp}(2N)$ hub.
#
# Let us test this inversion on four unitary and orthosymplectic star quivers.

# %%
parts_e8 = sorted(mq.get_generating_partitions(mq.affine_dynkin_quiver("E8")))

q_so8_star = mq.star_quiver(
    [[3, 3, 1, 1], [3, 3, 1, 1], [2, 2, 2, 2]], algebra="SO"
)
parts_so8 = sorted(q_so8_star.get_generating_partitions())

q_mix_usp = mq.star_quiver(
    [
        mq.t_rho_sigma([3, 3, 1], algebra="USp"),
        mq.t_rho_sigma([2, 2, 2], algebra="USp_prime"),
        mq.t_rho_sigma([1] * 6, algebra="USp_prime"),
    ],
    algebra="USp",
)
parts_mix_usp = sorted(mq.get_generating_partitions(q_mix_usp))

q_su60_star = mq.star_quiver([[1] * 60, [30, 30], [20, 20, 20]])
parts_su60 = sorted(q_su60_star.get_generating_partitions())

print("Affine E8^(1) partitions  :", parts_e8)
print("SO(8) star partitions     :", parts_so8)
print("Mixed USp/USp' (USp(6))   :", parts_mix_usp)
print(
    "Rank-60 unitary star sums :",
    [(len(p), p[0], sum(p)) for p in parts_su60],
)
