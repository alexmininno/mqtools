"""Tutorial 06: Gauging, Haar measures, and Molien--Weyl integration."""

# %% [markdown]
# # Tutorial 06: Gauging, Haar Measures, and Molien--Weyl Integration
#
# The Higgs-branch Hilbert series of a 3d $\mathcal{N}=4$ gauge theory with
# continuous or finite group $G$ projects the matter chiral ring onto
# $G$-invariants after imposing the complex moment-map relations.
#
# ## 1. Positive-Root Haar Measures for Reductive Lie Groups
#
# Let $G$ be a reductive Lie group of rank $r$. Any Weyl-invariant Laurent
# series $\mathcal{I}(\vec{z}; t)$ on the maximal torus has the same constant
# term against the positive-root factor $\Delta_{\text{Haar}}^+(\vec{z})$ (with
# no $1/|\mathcal{W}_G|$ prefactor) as against the full Haar measure, so the
# Molien--Weyl integral reads
# $$
# \mathrm{HS}_G(t) =
# \oint_{|z_i|=1} \prod_{i=1}^r \frac{\mathrm{d}z_i}{2\pi i z_i}\,
# \Delta_{\text{Haar}}^+(\vec{z})\,
# \mathrm{PE}\!\left[-\chi_{\text{adj}}^G(\vec{z})\, t^{p_{\text{vec}}}\right]
# \mathcal{I}(\vec{z}; t) \, , \qquad
# \Delta_{\text{Haar}}^+(\vec{z}) =
# \prod_{\alpha \in \Phi^+(G)} \left(1 - \vec{z}^{\,\alpha}\right) \, . \tag{1}
# $$
# Here, $p_{\text{vec}} \in \{1, 2\}$ sets the $F$-term grading. The function
# `haar_measure` builds $(\Delta_{\text{Haar}}^+, [z_1, \dots, z_r])$ in
# fundamental-weight coordinates $z_i = e^{\omega_i}$ from Cartan labels or
# compact-group names. On orthogonal groups $\mathrm{SO}(2r + \epsilon)$,
# `epsilon` separates $D_r$ ($\epsilon = 0$) from $B_r$ ($\epsilon = 1$), while
# `slansky=True` switches the root ordering from Bourbaki to Slansky.

# %%
from mqtools import (
    Quiver,
    adjoint_character,
    get_dynkin,
    haar_measure,
    higgs_bifundamental_character,
    integrate_series,
    irrep_character,
    mute_warnings,
    pe,
    plot_quivers,
)


specs = [
    ("U(1)", 0),
    ("SU(2)", 1),
    ("SU(3)", 3),
    ("U(3)", 3),
    ("SO(4)", 2),
    ("SO(5)", 4),
    ("USp(4)", 4),
    ("G2", 6),
    ("E6", 36),
]
for spec, n_pos in specs:
    meas, z_vars = haar_measure(spec)
    preview = f"<{n_pos} root factors>" if spec == "E6" else str(meas)
    print(f"haar_measure({spec!r:<8}) -> vars={str(z_vars):<24} | {preview}")

m_so4, v_so4 = haar_measure("SO", 2, epsilon=0, fugacity_prefix="y")
m_so5, v_so5 = haar_measure("SO", 2, epsilon=1, fugacity_prefix="y")
m_g2_b, _ = haar_measure("G2", slansky=False)
m_g2_s, _ = haar_measure("G2", slansky=True)
print(f"SO(4) vs SO(5)  : {m_so4} | {m_so5}")
print(f"G2 B vs Slansky : {m_g2_b} | {m_g2_s}")
haar_measure("SU(3)")[0]

# %% [markdown]
# ## 2. Dynkin Labels in Bourbaki and Slansky Conventions
#
# `get_dynkin` returns highest-weight Dynkin labels
# $\lambda = [a_1, \dots, a_r]$ for fundamental or adjoint representations of
# classical and exceptional Lie algebras, permuting simple roots to Slansky
# numbering under `slansky=True` so that on $\mathfrak{e}_6$ we obtain
# $$
# \lambda_{\text{adj}}^{\text{Bourbaki}}(\mathfrak{e}_6) =
# [0, 1, 0, 0, 0, 0] \, , \qquad
# \lambda_{\text{adj}}^{\text{Slansky}}(\mathfrak{e}_6) =
# [0, 0, 0, 0, 0, 1] \, . \tag{2}
# $$

# %%
print(
    f"{'Algebra':<8} | {'fund (Bourbaki)':<20} | "
    f"{'adj (Bourbaki)':<20} | {'adj (Slansky)':<20}"
)
print("-" * 76)
for alg in ["SU(3)", "U(3)", "B2", "C2", "D4", "E6", "E7", "F4", "G2"]:
    f_b = get_dynkin(alg, irrep="fundamental", slansky=False)
    adj_b = get_dynkin(alg, irrep="adjoint", slansky=False)
    adj_s = get_dynkin(alg, irrep="adjoint", slansky=True)
    print(f"{alg:<8} | {str(f_b):<20} | {str(adj_b):<20} | {str(adj_s):<20}")

print(
    "E6 family syntax (fund / antifund):",
    get_dynkin("E", 6, "fundamental"),
    get_dynkin("E", 6, "antifundamental"),
)
adjoint_character("G2")

# %% [markdown]
# ## 3. Bifundamental Hypermultiplet Characters
#
# An edge between nodes $U$ and $V$ carries a full hypermultiplet
# $(Q, \tilde{Q}) \in (R_U \otimes \bar{R}_V) \oplus (\bar{R}_U \otimes R_V)$,
# whose character in `higgs_bifundamental_character` is given by
# $$
# \chi_{\text{hyp}}^{U \times V}(\vec{u}, \vec{v}) =
# \chi_{R_U}(\vec{u})\, \chi_{\bar{R}_V}(\vec{v})
# + \chi_{\bar{R}_U}(\vec{u})\, \chi_{R_V}(\vec{v}) \, . \tag{3}
# $$

# %%
bif_short = higgs_bifundamental_character("SU(3)", "SU(2)", "y", "z_1")
bif_named = higgs_bifundamental_character(
    "SU(3)", "fundamental", "SU(2)", "fundamental", "y_1, y_2", "z_1"
)
bif_explicit = higgs_bifundamental_character(
    "A2", [1, 0], "A1", [1], "y_1, y_2", "z_1"
)
bif_u3_u2 = higgs_bifundamental_character(
    "U(3)", "U(2)", "y_1, y_2, x_1", "z_1, x_2"
)

print(f"SU(3) x SU(2) character      : {bif_short}")
print(f"Unrefined dim (2 * 3 * 2)    : {bif_short.unrefine()}")
print(
    f"4-arg == 6-arg named/Dynkin  : {bif_short == bif_named == bif_explicit}"
)
print(f"U(3) x U(2) unrefined dim    : {bif_u3_u2.unrefine()}")
bif_short  # noqa: B018

# %% [markdown]
# ## 4. Character Orthogonality and Singlet Multiplicities
#
# Integrating a product of Weyl characters (`irrep_character`) against
# $\Delta_{\text{Haar}}^+(\vec{z})$ counts $G$-invariant tensors in
# $R_1 \otimes \dots \otimes R_k$ by character orthogonality,
# $$
# \dim\!\left(R_1 \otimes \dots \otimes R_k\right)^G =
# \oint_{|z_i|=1} \prod_{i=1}^r \frac{\mathrm{d}z_i}{2\pi i z_i}\,
# \Delta_{\text{Haar}}^+(\vec{z}) \prod_{a=1}^k \chi_{R_a}(\vec{z}) \, . \tag{4}
# $$
# Let us check this on $\mathrm{SU}(3)$ tensor products. We compare
# `.integrate("SU(3)", ...)` with the constant term $[\vec{y}^{\,0}]$ of the
# expanded integrand.

# %%
haar_su3, y_su3 = haar_measure("SU(3)", fugacity_prefix="y")
y1_s, y2_s = y_su3
chi_3 = irrep_character("SU(3)", [1, 0], y_su3)
chi_3b = irrep_character("SU(3)", [0, 1], y_su3)
chi_8 = irrep_character("SU(3)", [1, 1], y_su3)

products = [
    ("3 x 3", chi_3 * chi_3, "no invariant bilinear"),
    ("3 x 3bar", chi_3 * chi_3b, "Kronecker delta^i_j"),
    ("3 x 3 x 3", chi_3**3, "epsilon_{ijk} baryon"),
    ("8 x 8", chi_8**2, "Killing form tr(T_a T_b)"),
    ("8 x 8 x 8", chi_8**3, "f_{abc} and d_{abc}"),
]
for label, char_prod, tensor_note in products:
    c_weyl = int(char_prod.integrate("SU(3)", fugacities=y_su3).expr)
    haar_int = (char_prod * haar_su3).expand()
    c_torus = int(haar_int.integrate("U(1) x U(1)", fugacities=y_su3).expr)
    c_coeff = int(haar_int.coeff(y1_s, 0).coeff(y2_s, 0))
    print(
        f"< {label:<9} >_SU(3) = {c_weyl} "
        f"(torus={c_torus}, coeff={c_coeff}) -> {tensor_note}"
    )
chi_8  # noqa: B018

# %% [markdown]
# ## 5. Higgs-Branch Hilbert Series of Non-Abelian SQCD
#
# Let us now build the Higgs-branch integral of $\mathrm{SU}(N_c)$ SQCD with
# $N_f$ fundamental flavors from its character factors. Chiral scalars in the
# hypermultiplets generate $\mathrm{PE}[\chi_{\text{hyp}}(\vec{z})\, t]$ under
# spin grading $t^{2\Delta}$, whereas the complex moment-map constraint
# $\mu_{\mathbb{C}} = 0$ removes $\mathfrak{g}$-adjoint $F$-terms at $t^2$.
# Because `.pe(order=6)` grades the chiral multiplets at $t^1$, setting
# `vector_factor=True` with `vector_power=2` inserts
# $\mathrm{PE}[-\chi_{\text{adj}}^G(\vec{z})\, t^2]$ (matching
# `double_charge=True` on `higgs_hs`), so that
# $$
# \mathrm{HS}_{\mathcal{H}}(t) =
# \left[\vec{z}^{\,0}\right]\!
# \left(
#   \Delta_{\text{Haar}}^+(\vec{z})\,
#   \mathrm{PE}\!\left[\chi_{\text{hyp}}(\vec{z})\, t\right]
#   \mathrm{PE}\!\left[-\chi_{\text{adj}}^G(\vec{z})\, t^2\right]
# \right) \, . \tag{5}
# $$
# This integral reproduces the closure
# $\overline{\mathcal{O}}_{\min}(\mathfrak{so}_8)$ of quaternionic dimension
# $5$ on $\mathrm{SU}(2)-[4]$. We verify both $\mathrm{SU}(2)-[4]$ and
# $\mathrm{SU}(3)-[5]$ below.

# %%
hs_sqcd_last = None
for q_str, gauge_alg, rk, n_f in [
    ("SU(2) - [4]", "SU(2)", 1, 4),
    ("SU(3) - [5]", "SU(3)", 2, 5),
]:
    haar_g, z_vars = haar_measure(gauge_alg, fugacity_prefix="z")
    chi_hyp = higgs_bifundamental_character(gauge_alg, f"SU({n_f})", z_vars, 1)
    chi_adj = adjoint_character(gauge_alg, z_vars)
    pe_matter = chi_hyp.pe(order=6)
    pe_vector = (-chi_adj).pe(order=6, degree=2)
    torus_group = "U(1)" if rk == 1 else "U(1) x U(1)"

    hs_explicit = (
        (pe_matter * pe_vector * haar_g)
        .expand(order=6)
        .integrate(torus_group, fugacities=z_vars)
    )
    hs_via_int = pe_matter.integrate(
        gauge_alg, fugacities=z_vars, vector_factor=True, vector_power=2
    )
    hs_quiver = Quiver(q_str).higgs_hs(order=3, double_charge=True)
    hs_sqcd_last = hs_quiver
    print(f"{q_str} HS (up to t^6) : {hs_quiver}")
    print(
        f"  3-way parity={hs_explicit == hs_via_int == hs_quiver} | "
        f"PL={hs_quiver.pl()}"
    )

hs_sqcd_last  # noqa: B018

# %% [markdown]
# ## 6. Flavor-Refined SQED and Incomplete Higgsing
#
# The matter character of $\mathrm{SQED}_3$ with split flavor framing
# $[1]_0 - \mathrm{U}(1)_1 - [2]_2$ is the sum of its two bifundamental edges,
# $$
# \chi_{\text{matter}}^{\mathrm{SQED}_3}(z; x_{f_0}, y_{f_2,1}, x_{f_2}) =
# \chi_{\text{hyp}}^{\mathrm{U}(1) \times \mathrm{U}(1)}(x_{f_0}, z)
# + \chi_{\text{hyp}}^{\mathrm{U}(1) \times \mathrm{U}(2)}(z, \{y_{f_2,1},
# x_{f_2}\}) \, . \tag{6}
# $$
# Exponentiating (6) and integrating over $\mathrm{U}(1)_z$ matches the refined
# series from `higgs_hs`. On the other hand, under-flavored quivers with
# $n_H - n_V < 0$ (such as $\mathrm{SU}(3) - [2]$, where $n_H - n_V = -2$)
# cannot be Higgsed in full; the solver then returns `None` and raises an
# `MqtoolsWarning` (silenced with `warn=False` or `mute_warnings()`).

# %%
q_sqed3 = Quiver("[1] - 1 - [2]")
chi_edge_01 = higgs_bifundamental_character("U(1)", "U(1)", "xf0", "z")
chi_edge_12 = higgs_bifundamental_character("U(1)", "U(2)", "z", "yf2_1, xf2")
pe_sqed3_matter = (chi_edge_01 + chi_edge_12).pe(order=4)

hs_sqed3_manual = pe_sqed3_matter.integrate(
    "U(1)", fugacities="z", vector_factor=True, vector_power=2
)
hs_sqed3_kernel = q_sqed3.higgs_hs(order=2, refined=True, double_charge=True)

unhiggsed_quiet = Quiver("SU(3) - [2]").higgs_hs(order=2, warn=False)
with mute_warnings():
    unhiggsed_ctx = Quiver("SU(3) - [2]").higgs_hs(order=2)

print(f"SQED_3 manual == kernel refined : {hs_sqed3_manual == hs_sqed3_kernel}")
print(f"Under-flavored SU(3)-[2] return : {unhiggsed_quiet} / {unhiggsed_ctx}")

plot_quivers(
    {
        "SU(2) - [4] SQCD": "SU(2) - [4]",
        "SU(3) - [5] SQCD": "SU(3) - [5]",
        "Split SQED_3: [1]-1-[2]": q_sqed3,
    },
    label=["algebra", "algebra", "index"],
    node_size=420,
    title="Section 6: Non-Abelian SQCD and Split-Flavor SQED_3",
)
hs_sqed3_manual  # noqa: B018

# %% [markdown]
# ## 7. Abelian Flavor Gauging and Quiver Unframing
#
# Integrating a series refined at flavor node $a$ (`hs.node_fugacities[a]`)
# over $G_a$ with `vector_factor=True` reproduces `q.unframe(decouple_node=a)`,
# $$
# \mathrm{HS}_{\mathcal{H}}\!\left(\mathcal{Q}.\texttt{unframe}(a)\right) =
# \oint_{T_{G_a}} \mathrm{d}\mu_{G_a}(\vec{z}_a)\,
# \mathrm{PE}\!\left[-\chi_{\text{adj}}^{G_a}(\vec{z}_a)\, t\right]
# \mathrm{HS}_{\mathcal{H}}\!\left(\mathcal{Q}; t, \vec{z}_a\right) \, , \tag{7}
# $$
# where `fugacities` takes either the node index $a$ or its torus variables.

# %%
q_framed_u1 = Quiver("[1] - 2 - [3]")
q_gauged_u1 = q_framed_u1.unframe(decouple_node=0)
hs_framed_u1 = q_framed_u1.higgs_hs(order=3, refined=[0])

xf0 = hs_framed_u1.node_fugacities[0][0]
hs_u1_by_idx = hs_framed_u1.integrate("U(1)", fugacities=0, vector_factor=True)
hs_u1_by_str = hs_framed_u1.integrate(
    "U(1)", fugacities="xf0", vector_factor=True
)
hs_u1_by_sym = hs_framed_u1.integrate(
    "U(1)", fugacities=[xf0], vector_factor=True
)
hs_u1_direct = q_gauged_u1.higgs_hs(order=3, refined=False)

print(f"Framed -> unframed quiver : {q_framed_u1!r} -> {q_gauged_u1!r}")
print(f"Node 0 fugacities         : {hs_framed_u1.node_fugacities}")
print(f"Gauged U(1) series        : {hs_u1_by_idx}")
print(
    f"Index/str/sym/unframe ok  : "
    f"{hs_u1_by_idx == hs_u1_by_str == hs_u1_by_sym == hs_u1_direct}"
)
q_gauged_u1  # noqa: B018

# %% [markdown]
# ## 8. Gauging $\mathrm{U}(2)$ versus $\mathrm{SU}(2)$ Flavor Nodes
#
# Let us compare $\mathrm{U}(2)$ and $\mathrm{SU}(2)$ flavor gauging at node $0$
# of $[2]_0 - 2_1 - [4]_2$. Node $0$ carries the $\mathrm{SU}(2)$ Cartan
# variable $y_{f_0,1}$ together with the baryonic $\mathrm{U}(1)$ fugacity
# $x_{f_0}$ in `hs.node_fugacities[0]`. Integrating over both variables gauges
# $\mathrm{U}(2)$ to match `unframe(decouple_node=0)`, whereas setting
# $x_{f_0} = 1$ before integrating over $y_{f_0,1}$ gauges
# $\mathrm{SU}(2) \subset \mathrm{U}(2)$,
# $$
# \left([2]_0 - 2_1 - [4]_2\right)
# \;\xlongrightarrow{\text{gauge }\mathrm{U}(2)_0}\;
# 2_0 - 2_1 - [4]_2 \, , \qquad
# \left([2]_0 - 2_1 - [4]_2\right)
# \;\xlongrightarrow{\text{gauge }\mathrm{SU}(2)_0}\;
# \mathrm{SU}(2)_0 - 2_1 - [4]_2 \, . \tag{8}
# $$

# %%
q_framed_u2 = Quiver("[2] - 2 - [4]")
q_gauged_u2 = q_framed_u2.unframe(decouple_node=0)
hs_framed_u2 = q_framed_u2.higgs_hs(order=4, refined=[0])

hs_gauged_u2 = hs_framed_u2.integrate("U(2)", fugacities=0, vector_factor=True)
hs_direct_u2 = q_gauged_u2.higgs_hs(order=4, refined=False)

yf0_1, xf0_u2 = hs_framed_u2.node_fugacities[0]
hs_gauged_su2 = hs_framed_u2.subs({xf0_u2: 1}).integrate(
    "SU(2)", fugacities=[yf0_1], vector_factor=True
)
q_gauged_su2 = Quiver("SU(2) - 2 - [4]")
hs_direct_su2 = q_gauged_su2.higgs_hs(order=4, refined=False)

print(
    f"Gauged U(2)  HS : {hs_gauged_u2} (match={hs_gauged_u2 == hs_direct_u2})"
)
su2_ok = hs_gauged_su2 == hs_direct_su2
print(f"Gauged SU(2) HS : {hs_gauged_su2} (match={su2_ok})")

plot_quivers(
    {
        "Framed: [2]-2-[4]": q_framed_u2,
        "U(2) Gauged: 2-2-[4]": q_gauged_u2,
        "SU(2) Gauged: SU(2)-2-[4]": q_gauged_su2,
    },
    label="algebra",
    node_size=400,
    title="Section 8: Full U(2) versus Subgroup SU(2) Flavor Gauging",
)
hs_gauged_u2  # noqa: B018

# %% [markdown]
# ## 9. Finite-Group Molien Projections and Kleinian Singularities
#
# A finite subgroup $\Gamma \subset \mathrm{GL}(N, \mathbb{C})$ splits into
# conjugacy classes $C \subset \Gamma$ with eigenvalues $\lambda_i(g_C)$, for
# which `hs.integrate` computes the $\rho$-isotypic Molien projection
# $$
# \mathrm{HS}_{\Gamma, \rho}(t) =
# \frac{1}{|\Gamma|} \sum_{C \subset \Gamma}
# |C|\, \overline{\chi_{\rho}(g_C)}\,
# \mathcal{I}\!\left(\lambda_1(g_C), \dots, \lambda_N(g_C); t\right) \, ,
# \tag{9}
# $$
# with $\chi_\rho = 1$ for $\Gamma$-invariants. Let us apply (9) to
# $\mathbb{C}^2 = \mathrm{PE}[(z_1 + z_2)\, t]$. Cyclic groups $\mathbb{Z}_n$
# together with the binary polyhedral subgroups ($\mathrm{BD}_n$,
# $\mathrm{BT}$, $\mathrm{BO}$, $\mathrm{BI}$) of $\mathrm{SU}(2)$ recover the
# coordinate rings and hypersurface syzygies of all $ADE$ Kleinian
# singularities $\mathbb{C}^2 / \Gamma$, complementing quiver wreathing in
# Tutorial 07. One-variable $\mathrm{SU}(2)$ series require a choice of torus
# map. When $\mathbb{C}^2$ is written as $\mathrm{PE}[(z_1 + z_1^{-1})\, t]$,
# `representation="fundamental"` sets $z_1 = \lambda_1$ so that
# $z_1 + z_1^{-1} = \lambda_1 + \lambda_2$, whereas `representation="torus"`
# assigns the root ratio $z_1 = \lambda_1 / \lambda_2$ suited to adjoint
# characters $z_1 + 1 + z_1^{-1}$.

# %%
c2_fund = pe("(z_1 + z_2) * t", order=12)
c2_cartan = pe("(z_1 + 1/z_1) * t", order=12)

ade_cases = [
    ("Z2", "A1 (C^2 / Z_2)", True),
    ("Z3", "A2 (C^2 / Z_3)", True),
    ("BD2", "D4 (C^2 / Q_8)", False),
    ("BD4", "D6 (C^2 / BD_4)", False),
    ("BT", "E6 (C^2 / 2T)", False),
    ("BO", "E7 (C^2 / 2O)", False),
    ("BI", "E8 (C^2 / 2I)", False),
]
for grp, label, is_cyclic in ade_cases:
    if is_cyclic:
        hs_klein = c2_cartan.integrate(grp, fugacities="z_1")
        cartan_ok = True
    else:
        hs_klein = c2_fund.integrate(
            grp, fugacities="z_1, z_2", representation="fundamental"
        )
        hs_klein_1v = c2_cartan.integrate(
            grp, fugacities="z_1", representation="fundamental"
        )
        cartan_ok = hs_klein == hs_klein_1v
    print(f"{label:<16} | 1v_ok={str(cartan_ok):<5} | PL = {hs_klein.pl()}")

hs_z2xz2 = c2_fund.integrate(
    "Z2 x Z2", fugacities="z_1, z_2", representation="fundamental"
)
print(f"C^2 / (Z2 x Z2)  | HS = {hs_z2xz2} | PL = {hs_z2xz2.pl()}")
hs_klein  # noqa: B018

# %% [markdown]
# ## 10. Isotypic Projections and Character Completeness
#
# Non-trivial representations $\rho$ of $\Gamma$ in (9) are selected through
# `irrep_chi`, while `conjugacy_classes` takes explicit class sizes and
# eigenvalue lists. Summing the $S_3$ projections of
# $\mathbb{C}^3 = \mathrm{PE}[(z_1 + z_2 + z_3)\, t]$ weighted by $\dim(\rho)$
# over the trivial and sign sectors together with the two-dimensional standard
# representation recovers the free ring,
# $$
# \sum_{\rho \in \widehat{S_3}} \dim(\rho)\, \mathrm{HS}_{S_3, \rho}(t)
# = \mathrm{HS}_{S_3, \text{triv}}(t)
# + \mathrm{HS}_{S_3, \text{sign}}(t)
# + 2\,\mathrm{HS}_{S_3, \text{std}}(t)
# = \frac{1}{(1 - t)^3} \, , \tag{10}
# $$
# whereas restricting to $A_3 \subset S_3$ (`"Alt3"`) gives the sum of the
# trivial and sign sectors.

# %%
c3_free = pe("(z_1 + z_2 + z_3) * t", order=8)
hs_s3_triv = c3_free.integrate("S3", fugacities="z_1, z_2, z_3")
hs_s3_sign = c3_free.integrate(
    "S3", fugacities="z_1, z_2, z_3", irrep_chi=[1, -1, 1]
)
hs_s3_std = c3_free.integrate(
    "S3", fugacities="z_1, z_2, z_3", irrep_chi=[2, 0, -1]
)
hs_total_s3 = hs_s3_triv + hs_s3_sign + 2 * hs_s3_std

hs_alt3 = c3_free.integrate("Alt3", fugacities="z_1, z_2, z_3")
w3 = (-1 + 3**0.5 * 1j) / 2
hs_custom_s3 = integrate_series(
    c3_free,
    group=None,
    fugacities="z_1, z_2, z_3",
    conjugacy_classes=[
        (1, [1, 1, 1]),
        (3, [1, 1, -1]),
        (2, [1, w3, w3.conjugate()]),
    ],
)

print(f"S_3 trivial HS (PL={hs_s3_triv.pl()}) : {hs_s3_triv}")
print(f"S_3 sign    HS (Vandermonde)       : {hs_s3_sign}")
print(f"S_3 2D std  HS                     : {hs_s3_std}")
print(
    f"Completeness & Alt_3 / custom ok   : "
    f"sum={hs_total_s3 == c3_free.unrefine()}, "
    f"alt3={hs_alt3 == hs_s3_triv + hs_s3_sign}, "
    f"custom={hs_s3_triv == hs_custom_s3}"
)
hs_s3_triv  # noqa: B018
