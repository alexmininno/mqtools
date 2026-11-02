"""Tutorial 05: Gauging, Haar measures, and Molien--Weyl integration."""

# %% [markdown]
# # Tutorial 05: Gauging, Haar Measures, and Molien--Weyl Integration
#
# > **Execution Setup (`uv` Virtual Environment)**: To run this notebook in
# > JupyterLab, classic Jupyter Notebook, or an IDE (VS Code, Cursor,
# > Antigravity, PyCharm), select the **"Python 3 (mqtools)"** kernel or point
# > the notebook interpreter to `./.venv/bin/python` (register the kernel once
# > via `uv run python -m ipykernel install --user --name mqtools`, or launch
# > `uv run --with jupyterlab jupyter lab`; see `00_configure_mqtools.ipynb`).
# > To execute the companion script from the terminal, run:
# > ```bash
# > uv run python tutorials/05_gauging_haar_measures_and_weyl_integration.py
# > ```
#
# This tutorial covers the continuous Molien--Weyl contour integration and
# discrete finite-group projection functions in `mqtools`—without requiring
# users to import or instantiate any internal container classes:
#
# - **Reduced Weyl Haar Measures**: `haar_measure` across abelian, classical,
#   exceptional, and reductive Lie groups in Bourbaki and Slansky root bases.
# - **Highest-Weight & Bifundamental Builders**: `get_dynkin` and
#   `higgs_bifundamental_character` (supporting both 6-argument explicit
#   weights and 4-argument fundamental shorthand).
# - **Character Orthogonality & Manual Molien--Weyl Assembly**: Extracting
#   gauge-singlet multiplicities and assembling the complete Higgs branch
#   Molien--Weyl integrand $\mathrm{PE}[\chi_{\text{hyp}} t]\,
#   \mathrm{PE}[-\chi_{\text{adj}} t^2]\,\Delta_{\text{Haar}}^+(z)$ using top-
#   level `pe` and `integrate_series` / `.integrate()`.
# - **Continuous Flavor Gauging & Discrete Finite-Group Projections**: Gauging
#   quiver flavor nodes (`hs.integrate` vs. `q.unframe`), constructing McKay
#   ADE Klein singularities $\mathbb{C}^2 / \Gamma$, and projecting onto
#   trivial and non-trivial irreducible characters (`irrep_chi`) of symmetric
#   and alternating groups (`"S3"`, `"Alt3"`).
#
# Given a graded matter series $\mathcal{I}(\vec{z}; t)$ refined by maximal-
# torus fugacities $\vec{z} = (z_1, \dots, z_r)$ of a continuous gauge group
# $G$, projecting onto $G$-invariant operators extracts the unit-torus residue:
# $$
# \mathrm{HS}_G(t) =
# \oint_{|z_i|=1} \prod_{i=1}^r \frac{\mathrm{d}z_i}{2\pi i z_i}\,
# \Delta_{\text{Haar}}^+(\vec{z})\,
# \mathrm{PE}\!\left[-\chi_{\text{adj}}^G(\vec{z})\, t^{p_{\text{vec}}}\right]
# \mathcal{I}(\vec{z}; t)\,,
# \qquad
# \Delta_{\text{Haar}}^+(\vec{z}) =
# \prod_{\alpha \in \Phi^+(G)} \left(1 - \vec{z}^{\,\alpha}\right)\,.
# \tag{1}
# $$
# For a finite subgroup $\Gamma \subset \text{U}(N)$ partitioned into conjugacy
# classes $C \subset \Gamma$ with eigenvalues
# $(\lambda_1(g_C), \dots, \lambda_N(g_C))$, projecting onto the
# $\Gamma$-isotypic component with character $\chi_{\text{irrep}}$ evaluates
# the finite Molien average:
# $$
# \mathrm{HS}_{\Gamma, \text{irrep}}(t) =
# \frac{1}{|\Gamma|} \sum_{C \subset \Gamma}
# |C|\, \overline{\chi_{\text{irrep}}(g_C)}\,
# \mathcal{I}\!\left(\lambda_1(g_C), \dots, \lambda_N(g_C); t\right)\,.
# \tag{2}
# $$

# %%
# Copy-paste friendly top-level mqtools preamble (zero external imports)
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


# %% [markdown]
# ## Block 1: Reduced Weyl Haar Measures & Bifundamental Characters
#
# ### 1.1 Reduced Weyl Haar Measures Across Lie Groups (`haar_measure`)
#
# For any Weyl-invariant Laurent polynomial $f(\vec{z})$, averaging over the
# full Weyl group $\mathcal{W}_G$ coincides with extracting the constant term
# against the reduced positive-root Vandermonde factor
# $\Delta_{\text{Haar}}^+(\vec{z}) = \prod_{\alpha \in \Phi^+}
# (1 - \vec{z}^{\,\alpha})$ without dividing by $|\mathcal{W}_G|$.
#
# `haar_measure(algebra, rank=None, epsilon=0, fugacity_prefix="z",
# slansky=False)` returns `(measure_series, variables_list)` in fundamental-
# weight (Dynkin) coordinates $z_i = e^{\omega_i}$:
# - **Single-string invocation**: Accepts Cartan labels (`"A2"`, `"B2"`,
#   `"C2"`, `"D2"`, `"G2"`, `"E6"`) or physics group names (`"U(1)"`,
#   `"SU(3)"`, `"U(3)"`, `"SO(4)"`, `"SO(5)"`, `"USp(4)"`). For `"U(N)"`,
#   `variables_list` has length $N$ (`[z_1, ..., z_{N-1}, z_N]` where $z_N$ is
#   the central $\text{U}(1)$ fugacity) while `measure_series` depends on the
#   $N-1$ $\text{SU}(N)$ Cartan fugacities.
# - **Two-argument family invocation**: Accepts
#   `haar_measure("SO", rank, epsilon=0 | 1)` where `epsilon=0` selects
#   $\text{SO}(2r) = D_r$ and `epsilon=1` selects $\text{SO}(2r+1) = B_r$.
# - **Basis convention**: `slansky=True` permutes the Dynkin coordinates from
#   Bourbaki to Slansky root numbering.

# %%
print("=== 1A. Single-string calls across Cartan and physics notations ===")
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
for spec, expected_pos_roots in specs:
    meas, z_vars = haar_measure(spec)
    meas_str = (
        f"<{expected_pos_roots} positive-root factors>"
        if spec == "E6"
        else str(meas)
    )
    print(
        f"haar_measure({spec!r:<8}) -> vars={str(z_vars):<26} | "
        f"|Phi+|={expected_pos_roots:<2} | measure={meas_str}"
    )

print(
    "\n=== 1B. Two-argument family calls, prefix, and Bourbaki vs. Slansky ==="
)
m_so4, v_so4 = haar_measure("SO", 2, epsilon=0, fugacity_prefix="y")
m_so5, v_so5 = haar_measure("SO", 2, epsilon=1, fugacity_prefix="y")
print(f"SO(2*2)   [epsilon=0, D2]: vars={v_so4}, measure={m_so4}")
print(f"SO(2*2+1) [epsilon=1, B2]: vars={v_so5}, measure={m_so5}")

m_g2_bourbaki, _ = haar_measure("G2", slansky=False)
m_g2_slansky, _ = haar_measure("G2", slansky=True)
print(f"G2 (Bourbaki, slansky=False): {m_g2_bourbaki}")
print(f"G2 (Slansky,  slansky=True) : {m_g2_slansky}")
print(f"SU(3) Haar LaTeX            : {haar_measure('SU(3)')[0].to_latex()}")


# %% [markdown]
# ### 1.2 Highest-Weight Lookups & Bifundamental Characters (`get_dynkin`)
#
# In $3\text{d}\ \mathcal{N}=4$ quiver gauge theories, an edge connecting nodes
# $U$ and $V$ carries a full hypermultiplet
# $(Q, \tilde{Q}) \in (R_U \otimes \bar{R}_V) \oplus (\bar{R}_U \otimes R_V)$
# with character:
# $$
# \chi_{\text{hyp}}^{U \times V}(\vec{u}, \vec{v}) =
# \chi_{R_U}(\vec{u})\, \chi_{\bar{R}_V}(\vec{v})
# + \chi_{\bar{R}_U}(\vec{u})\, \chi_{R_V}(\vec{v})\,.
# \tag{3}
# $$
#
# - `get_dynkin(algebra, rank=None, irrep="fundamental", slansky=False)`
#   returns the highest-weight Dynkin label list `[a_1, ..., a_r]` for
#   `"fundamental"`, `"antifundamental"`, or `"adjoint"` representations across
#   all classical and exceptional families.
# - `higgs_bifundamental_character` evaluates Eq. (3), supporting both the
#   concise 4-argument shorthand
#   `higgs_bifundamental_character(u_alg, v_alg, u_fugs, v_fugs)` (where both
#   endpoints default to `"fundamental"`) and the 6-argument form with explicit
#   representation names or Dynkin weight vectors.

# %%
print("=== 1.2A. Highest-weight Dynkin labels across Lie algebras ===")
print(
    f"{'Algebra':<8} | {'fundamental (B)':<20} | {'antifundamental (B)':<20} | "
    f"{'adjoint (Bourbaki)':<20} | {'adjoint (Slansky)':<20}"
)
print("-" * 98)
for alg in [
    "SU(3)",
    "U(3)",
    "B2",
    "C2",
    "D2",
    "D3",
    "D4",
    "E6",
    "E7",
    "E8",
    "F4",
    "G2",
]:
    f_b = get_dynkin(alg, irrep="fundamental", slansky=False)
    af_b = get_dynkin(alg, irrep="antifundamental", slansky=False)
    adj_b = get_dynkin(alg, irrep="adjoint", slansky=False)
    adj_s = get_dynkin(alg, irrep="adjoint", slansky=True)
    print(
        f"{alg:<8} | {str(f_b):<20} | {str(af_b):<20} | "
        f"{str(adj_b):<20} | {str(adj_s):<20}"
    )

print("\n=== 1.2B. Two-argument family syntax for get_dynkin ===")
print(
    "get_dynkin('E', 6, 'fundamental')    :",
    get_dynkin("E", 6, "fundamental"),
)
print(
    "get_dynkin('E', 6, 'antifundamental'):",
    get_dynkin("E", 6, "antifundamental"),
)

print("\n=== 1.2C. Hypermultiplet characters via higgs_bifundamental ===")
# 1. Concise 4-arg shorthand (string prefixes) vs. 6-arg named vs. Dynkin
bif_short = higgs_bifundamental_character("SU(3)", "SU(2)", "y", "z_1")
bif_named = higgs_bifundamental_character(
    "SU(3)", "fundamental", "SU(2)", "fundamental", "y_1, y_2", "z_1"
)
bif_explicit = higgs_bifundamental_character(
    "A2", [1, 0], "A1", [1], "y_1, y_2", "z_1"
)
assert bif_short == bif_named == bif_explicit
print("SU(3) x SU(2) hypermultiplet character:", bif_short)
print("Unrefined dimension (2 * 3 * 2 = 12)  :", bif_short.unrefine())
print("4-arg == 6-arg named == 6-arg Dynkin  :", bif_short == bif_explicit)

# 2. U(3) x U(2) bifundamental hypermultiplet including U(1) fugacities
bif_u3_u2 = higgs_bifundamental_character(
    "U(3)", "U(2)", "y_1, y_2, x_1", "z_1, x_2"
)
print("U(3) x U(2) hypermultiplet character  :", bif_u3_u2)
print("U(3) x U(2) unrefined dimension       :", bif_u3_u2.unrefine())


# %% [markdown]
# ## Block 2: Character Orthogonality & Manual Molien--Weyl Assembly
#
# ### 2.1 Schur Character Orthogonality & Tensor-Product Singlet Multiplicities
#
# By Schur orthogonality, the multiplicity of the gauge-singlet representation
# in a tensor product $R_1 \otimes \dots \otimes R_k$ equals the constant term
# $[\vec{z}^{\,0}]$ of
# $\Delta_{\text{Haar}}^+(\vec{z}) \prod_{a=1}^k \chi_{R_a}(\vec{z})$:
# $$
# \dim\!\left(R_1 \otimes \dots \otimes R_k\right)^G =
# \oint_{|z_i|=1} \prod_{i=1}^r \frac{\mathrm{d}z_i}{2\pi i z_i}\,
# \Delta_{\text{Haar}}^+(\vec{z}) \prod_{a=1}^k \chi_{R_a}(\vec{z})\,.
# \tag{4}
# $$
# Because `irrep_character` and `haar_measure` return `SeriesResult` objects,
# we can extract this zero-weight torus residue in three ways without importing
# any internal helper classes:
# 1. **Direct Weyl integration**:
#    `char_prod.integrate("SU(3)", fugacities=y_su3)` or
#    `integrate_series(char_prod, "SU(3)", fugacities=y_su3)`.
# 2. **Torus contour residue on the explicit Haar product**:
#    `(char_prod * haar_su3).integrate("U(1) x U(1)", fugacities=y_su3)`.
# 3. **Iterated constant-term extraction**:
#    `(char_prod * haar_su3).coeff(y1, 0).coeff(y2, 0)`.

# %%
haar_su3, y_su3 = haar_measure("SU(3)", fugacity_prefix="y")
y1_s, y2_s = y_su3
chi_3 = irrep_character("SU(3)", [1, 0], y_su3)
chi_3b = irrep_character("SU(3)", [0, 1], y_su3)
chi_8 = irrep_character("SU(3)", [1, 1], y_su3)

products = [
    ("3 x 3", chi_3 * chi_3, "0 (no invariant bilinear in 3 x 3)"),
    ("3 x 3bar", chi_3 * chi_3b, "1 (delta^i_j)"),
    ("3 x 3 x 3", chi_3**3, "1 (epsilon_{ijk} baryon)"),
    ("8 x 8", chi_8**2, "1 (Killing form tr(T_a T_b))"),
    ("8 x 8 x 8", chi_8**3, "2 (f_{abc} and d_{abc})"),
]
print("=== 2.1. SU(3) tensor-product singlet multiplicities ===")
for label, char_prod, meaning in products:
    # Method 1: Direct Weyl integration on the character product
    c_weyl = int(char_prod.integrate("SU(3)", fugacities=y_su3).expr)
    # Method 2: Torus residue on the explicit Haar integrand
    haar_integrand = (char_prod * haar_su3).expand()
    c_torus = int(
        haar_integrand.integrate("U(1) x U(1)", fugacities=y_su3).expr
    )
    # Method 3: Direct constant-term lookup .coeff(y_1, 0).coeff(y_2, 0)
    c_coeff = int(haar_integrand.coeff(y1_s, 0).coeff(y2_s, 0))
    assert c_weyl == c_torus == c_coeff
    print(
        f"  < {label:<9} >_SU(3) = {c_weyl}  "
        f"[integrate('SU(3)')={c_weyl}, torus_residue={c_torus}, "
        f"coeff(0)={c_coeff}] -> {meaning}"
    )


# %% [markdown]
# ### 2.2 Assembling the $3\text{d}\ \mathcal{N}=4$ Higgs Branch Integral
#
# For a $3\text{d}\ \mathcal{N}=4$ gauge theory with gauge group $G$ and
# hypermultiplets in representation $\mathcal{R}$, the Higgs branch coordinate
# ring is generated by half-hypermultiplets modulo the complex moment-map
# $\mathcal{F}$-term relations $\mu_{\mathbb{C}} = 0$ transforming in the
# adjoint representation $\mathfrak{g}$:
# - In the **half-hypermultiplet grading** (`double_charge=True`), chiral
#   multiplets enter at $t^1$ via $\mathrm{PE}[\chi_{\text{hyp}}(\vec{z})\, t]$
#   and $\mathcal{F}$-terms enter at $t^2$ (`vector_power=2`) via
#   $\mathrm{PE}[-\chi_{\text{adj}}^G(\vec{z})\, t^2]$.
# - In the **meson grading** (`double_charge=False`, the default of
#   `q.higgs_hs()`), $t_{\text{meson}} = t_{\text{half}}^2$, so bilinear mesons
#   sit at $t^1$ and $\mathcal{F}$-terms sit at $t^1$ (`vector_power=1`).
#
# Because `pe(...)` automatically routes integer-coefficient Laurent
# polynomials through the fast sparse `PolySeries` engine and returns a
# `SeriesResult`, we can assemble the complete Molien--Weyl integral using
# standard `pe(...)` and `.integrate(...)` calls—both for non-abelian SQCD
# ($\text{SU}(2)$ with $N_f = 4$ and $\text{SU}(3)$ with $N_f = 5$) and for a
# multi-edge refined quiver (`[1] - 1 - [2]`).
#
# > **Muting Higgs Branch & Plethystic `MqtoolsWarning`s**: Calling
# > `q.higgs_hs(...)` (or `hilbert_series_higgs_branch`) on a quiver with a
# > non-Lagrangian non-simply-laced bond on a non-abelian node, incomplete
# > Higgsing ($n_H - n_V < 0$), or negative unrefined Taylor coefficients from
# > subquiver $\mathcal{F}$-term syzygies emits an `MqtoolsWarning`
# > (`UserWarning`) and returns `None` (while `.pl()` emits an `MqtoolsWarning`
# > if $c_0 \neq 1$). Pass `warn=False` (e.g. `q.higgs_hs(order=3, warn=False)`)
# > or wrap batch evaluations in `with mute_warnings():` so database runs record
# > clean `None` (`null`) values without printing warning lines.

# %%
# 1. Non-abelian SQCD benchmarks: SU(2)-[4] (min. so_8 orbit) and SU(3)-[5]
for q_str, gauge_alg, rk, n_f in [
    ("SU(2) - [4]", "SU(2)", 1, 4),
    ("SU(3) - [5]", "SU(3)", 2, 5),
]:
    haar_g, z_vars = haar_measure(gauge_alg, fugacity_prefix="z")

    # Hypermultiplet (flavor leg unrefined via 1) and adjoint characters:
    chi_hyp = higgs_bifundamental_character(gauge_alg, f"SU({n_f})", z_vars, 1)
    chi_adj = adjoint_character(gauge_alg, z_vars)

    # Plethystic exponentials in double_charge=True grading (up to t^6)
    # without needing to declare t = symbols("t"):
    pe_matter = chi_hyp.pe(order=6)  # static character auto-placed at t^1
    pe_vector = (-chi_adj).pe(order=6, degree=2)  # F-terms placed at t^2

    # Route A: Explicit product of PE[matter] * PE[-adj * t^2] * Haar,
    #          then extract the torus constant term [z^0]:
    torus_group = "U(1)" if rk == 1 else "U(1) x U(1)"
    hs_explicit = (
        (pe_matter * pe_vector * haar_g)
        .expand(order=6)
        .integrate(torus_group, fugacities=z_vars)
    )

    # Route B: One-step Molien--Weyl integration with vector_factor=True:
    hs_via_int = pe_matter.integrate(
        gauge_alg, fugacities=z_vars, vector_factor=True, vector_power=2
    )

    # Route C: Built-in Quiver.higgs_hs(order=3, double_charge=True):
    hs_quiver = Quiver(q_str).higgs_hs(order=3, double_charge=True)

    assert hs_explicit == hs_via_int == hs_quiver
    print(f"=== {q_str} (double_charge=True, up to t^6) ===")
    print("  Explicit (pe_matter * pe_vec * haar)[z^0]:", hs_explicit)
    print("  One-step pe_matter.integrate(vector=True):", hs_via_int)
    print("  Quiver.higgs_hs(double_charge=True)      :", hs_quiver)
    print("  Plethystic Logarithm PL[HS]              :", hs_quiver.pl())

# 2. Refined multi-edge quiver assembly on [1]_0 - U(1)_1 - [2]_2 (U(1) SQED):
q_sqed3 = Quiver("[1] - 1 - [2]")
chi_edge_01 = higgs_bifundamental_character("U(1)", "U(1)", "xf0", "z")
chi_edge_12 = higgs_bifundamental_character("U(1)", "U(2)", "z", "yf2_1, xf2")
pe_sqed3_matter = (chi_edge_01 + chi_edge_12).pe(order=4)
hs_sqed3_manual = pe_sqed3_matter.integrate(
    "U(1)", fugacities="z", vector_factor=True, vector_power=2
)
hs_sqed3_kernel = q_sqed3.higgs_hs(order=2, refined=True, double_charge=True)
assert hs_sqed3_manual == hs_sqed3_kernel
print("\n=== Refined two-edge assembly on [1]_0 - U(1)_1 - [2]_2 ===")
print("  Manual 2-edge Molien--Weyl series:", hs_sqed3_manual)
print(
    "  Exact match with q.higgs_hs()    :",
    hs_sqed3_manual == hs_sqed3_kernel,
)

# Incompletely Higgsed quivers (such as SU(3) - [2], n_H - n_V = -2 < 0) return
# None; warn=False or mute_warnings() silences the diagnostic warning cleanly:
assert Quiver("SU(3) - [2]").higgs_hs(order=2, warn=False) is None
with mute_warnings():
    assert Quiver("SU(3) - [2]").higgs_hs(order=2) is None

plot_quivers(
    {
        "SU(2) - [4] SQCD": "SU(2) - [4]",
        "SU(3) - [5] SQCD": "SU(3) - [5]",
        "Split-Flavor SQED_3: [1]-1-[2]": q_sqed3,
    },
    label=["algebra", "algebra", "index"],
    node_size=440,
    title="Block 2.2: Non-Abelian SQCD & Split-Flavor SQED_3",
)


# %% [markdown]
# ## Block 3: Flavor Gauging, ADE Klein Singularities & Discrete Projections
#
# ### 3.1 Continuous Gauging of Quiver Flavor Nodes (`hs.integrate`)
#
# When a quiver Higgs branch Hilbert series is refined with respect to a subset
# of flavor nodes (`refined=[node_id]`), the resulting `SeriesResult` stores
# the flavor node's torus fugacities in `hs.node_fugacities[node_id]`.
#
# Calling `hs.integrate(group, fugacities=node_id, vector_factor=True)` gauges
# that flavor node directly on the series, multiplying by
# $\mathrm{PE}[-\chi_{\text{adj}}^G\, t^{p_{\text{vec}}}]\,
# \Delta_{\text{Haar}}^+$
# and integrating out the node's fugacities. Physically, this coincides with
# converting the flavor node into a gauge node via
# `q.unframe(decouple_node=node_id)` (the inverse of `q.frame(node_id)`).
#
# Both `hs.integrate` and `integrate_series` accept flexible `fugacities`
# specifications:
# - An integer node index `fugacities=0` (or list `[0, 2]`), looked up in
#   `hs.node_fugacities`.
# - A comma/space-separated string `"xf0"` or `"yf0_1, xf0"`.
# - A symbol or list of symbols `[xf0]`.

# %%
print("=== 3.1A. Gauging U(1) Flavor Node: [1] - 2 - [3] -> 1 - 2 - [3] ===")
q_framed_u1 = Quiver("[1] - 2 - [3]")
q_gauged_u1 = q_framed_u1.unframe(decouple_node=0)
print("Framed quiver  :", repr(q_framed_u1))
print("Unframed quiver:", repr(q_gauged_u1))

hs_framed_u1 = q_framed_u1.higgs_hs(order=3, refined=[0])
print("Refined hs_framed_u1     :", hs_framed_u1)
print("hs_framed_u1.node_fugs   :", hs_framed_u1.node_fugacities)

# Gauge node 0 via (i) node index, (ii) string name, and (iii) symbol list
xf0 = hs_framed_u1.node_fugacities[0][0]
hs_u1_by_idx = hs_framed_u1.integrate("U(1)", fugacities=0, vector_factor=True)
hs_u1_by_str = hs_framed_u1.integrate(
    "U(1)", fugacities="xf0", vector_factor=True
)
hs_u1_by_sym = hs_framed_u1.integrate(
    "U(1)", fugacities=[xf0], vector_factor=True
)
hs_u1_direct = q_gauged_u1.higgs_hs(order=3, refined=False)

assert hs_u1_by_idx == hs_u1_by_str == hs_u1_by_sym == hs_u1_direct
print("Gauged via fugacities=0  :", hs_u1_by_idx)
print("Direct q.unframe(0) HS   :", hs_u1_direct)

print("\n=== 3.1B. Gauging Non-Abelian U(2) vs. SU(2) Node: [2] - 2 - [4] ===")
q_framed_u2 = Quiver("[2] - 2 - [4]")
q_gauged_u2 = q_framed_u2.unframe(decouple_node=0)
hs_framed_u2 = q_framed_u2.higgs_hs(order=4, refined=[0])
print("hs_framed_u2.node_fugacities:", hs_framed_u2.node_fugacities)

# Full U(2) = SU(2) x U(1) gauging on node 0 (uses both (yf0_1, xf0))
hs_gauged_u2 = hs_framed_u2.integrate("U(2)", fugacities=0, vector_factor=True)
hs_direct_u2 = q_gauged_u2.higgs_hs(order=4, refined=False)
assert hs_gauged_u2 == hs_direct_u2
print("Gauged U(2) via hs.integrate :", hs_gauged_u2)
print("Direct q.unframe(0) HS       :", hs_direct_u2)

# Gauging only the SU(2) subgroup of node 0 (setting xf0=1)
yf0_1, xf0_u2 = hs_framed_u2.node_fugacities[0]
hs_gauged_su2 = hs_framed_u2.subs({xf0_u2: 1}).integrate(
    "SU(2)", fugacities=[yf0_1], vector_factor=True
)
q_gauged_su2 = Quiver("SU(2) - 2 - [4]")
hs_direct_su2 = q_gauged_su2.higgs_hs(order=4, refined=False)
assert hs_gauged_su2 == hs_direct_su2
print("Gauged SU(2) subgroup HS     :", hs_gauged_su2)
print("Direct Quiver('SU(2)-2-[4]') :", hs_direct_su2)

plot_quivers(
    {
        "Before: [1] - 2 - [3]": q_framed_u1,
        "U(1) Gauged: 1 - 2 - [3]": q_gauged_u1,
        "Before: [2] - 2 - [4]": q_framed_u2,
        "U(2) Gauged: 2 - 2 - [4]": q_gauged_u2,
        "SU(2) Subgroup Gauged: SU(2) - 2 - [4]": q_gauged_su2,
    },
    label="algebra",
    node_size=400,
    title="Block 3.1: Continuous Flavor Gauging vs. Quiver Unframing",
)


# %% [markdown]
# ### 3.2 McKay ADE Klein Singularities $\mathbb{C}^2 / \Gamma$
#
# > **Important Distinction: Three Types of Discrete Gauging in `mqtools`**
# >
# > Before projecting series over finite groups $\Gamma$, note how `mqtools`
# > distinguishes three physically different discrete quotient operations:
# > 1. **Flavor / Higgs-Branch Molien Projection (`hs.integrate(group, ...)` /
# >    `integrate_series(...)`, Sections 3.2--3.3 below)**: Acts on a refined
# >    Hilbert or character series $\mathcal{I}(\vec{z}; t)$ by substituting the
# >    eigenvalues $(\lambda_1(g), \dots, \lambda_N(g))$ of $g \in \Gamma$
# >    $\subset G_F$ into the flavor fugacities $\vec{z}$ and averaging via
# >    Eq. (2).
# > 2. **Coulomb-Branch Charge-Conjugation `discrete_gauging`
# >    (`q.coulomb_hs(..., discrete_gauging=...)`, Tutorial 06 Block 4.3)**:
# >    Acts inside the Coulomb-branch monopole formula by gauging a simultaneous
# >    $\mathbb{Z}_2$ charge conjugation $m_u \mapsto -m_u$ on specified unitary
# >    gauge nodes (folding their magnetic chambers to $m_{u,a} \ge 0$ with
# >    $B/C/BC$ Casimir factors) and reflection on an attached flavor node.
# > 3. **Quiver Automorphism Wreathing (`q.wreathed_hs(subgroup, ...)`,
# >    Tutorial 06 Blocks 1--4)**: Gauges a graph permutation group
# >    $\Gamma \le \operatorname{Aut}(\mathcal{Q})$ permuting identical quiver
# >    nodes and edges on either the Coulomb or Higgs branch.
#
# Under the McKay correspondence, quotienting a free hypermultiplet
# $\mathbb{C}^2$ with coordinate ring $\mathrm{PE}[(z_1 + z_2)\, t]$ by a
# finite subgroup $\Gamma \subset \text{SU}(2)$ produces an ADE du Val Klein
# surface singularity $\mathbb{C}^2 / \Gamma$:
# - **Abelian cyclic groups** (`"Zn"`, `"Z_n"`, or direct products
#   `"Z2 x Z2"`):
#   - With `representation="torus"` on a single $\text{SU}(2)$ Cartan fugacity
#     $z_1$ in $\mathrm{PE}[(z_1 + z_1^{-1})\, t]$, $g_k \in \mathbb{Z}_n$ acts
#     by $z_1 \mapsto e^{2\pi i k / n} z_1$, projecting onto
#     $\mathbb{C}^2 / \mathbb{Z}_n$ ($A_{n-1}$ singularity $u v = w^n$).
#   - With `representation="fundamental"` on $k$ fugacities for
#     `"Zn_1 x ... x Zn_k"`, each factor averages over its $n_j$-th roots of
#     unity independently.
# - **Non-abelian binary polyhedral subgroups of $\text{SU}(2)$**:
#   - `"BDn"` / `"Dic_n"` (binary dihedral group of order $4n$, $D_{n+2}$
#     singularity; e.g., `"BD2"` $= Q_8$ for $D_4$ and `"BD4"` for $D_6$).
#   - `"BT"` / `"2T"` (binary tetrahedral group of order 24, $E_6$
#     singularity).
#   - `"BO"` / `"2O"` (binary octahedral group of order 48, $E_7$ singularity).
#   - `"BI"` / `"2I"` (binary icosahedral group of order 120, $E_8$
#     singularity).
#   - When 2 fugacities `[z_1, z_2]` are passed to
#     $\mathrm{PE}[(z_1 + z_2)\, t]$, `integrate_series` substitutes the
#     fundamental $\mathbf{2}$ eigenvalues $(\lambda_1, \lambda_2)$ directly;
#     when 1 Cartan fugacity `[z_1]` is passed to
#     $\mathrm{PE}[(z_1 + z_1^{-1})\, t]$, `representation="fundamental"`
#     substitutes $z_1 \mapsto \lambda_1$.

# %%
c2_fund = pe("(z_1 + z_2) * t", order=12)
c2_cartan = pe("(z_1 + 1/z_1) * t", order=12)

print("=== 3.2A. McKay ADE Klein Singularities C^2 / Gamma and their PLs ===")
ade_cases = [
    ("Z2", "A1 (C^2 / Z_2)", True),
    ("Z3", "A2 (C^2 / Z_3)", True),
    ("Z4", "A3 (C^2 / Z_4)", True),
    ("BD2", "D4 (C^2 / Q_8)", False),
    ("BD4", "D6 (C^2 / BD_4)", False),
    ("BT", "E6 (C^2 / 2T)", False),
    ("BO", "E7 (C^2 / 2O)", False),
    ("BI", "E8 (C^2 / 2I)", False),
]
for grp, label, is_cyclic in ade_cases:
    if is_cyclic:
        hs_klein = c2_cartan.integrate(
            grp, fugacities="z_1", representation="torus"
        )
    else:
        hs_klein = c2_fund.integrate(
            grp, fugacities="z_1, z_2", representation="fundamental"
        )
        # Verify 1-fugacity Cartan form gives the exact same series:
        hs_klein_1v = c2_cartan.integrate(
            grp, fugacities="z_1", representation="fundamental"
        )
        assert hs_klein == hs_klein_1v
    pl_klein = hs_klein.pl()
    print(f"{label:<18} | HS = {str(hs_klein):<52} | PL = {pl_klein}")

print("\n=== 3.2B. Direct Product Abelian Gauging: C^2 / (Z_2 x Z_2) ===")
hs_z2xz2 = c2_fund.integrate(
    "Z2 x Z2", fugacities="z_1, z_2", representation="fundamental"
)
print("C^2 / (Z2 x Z2) HS:", hs_z2xz2, "| PL:", hs_z2xz2.pl())


# %% [markdown]
# ### 3.3 Permutation Gauging ($S_n, \text{Alt}_n$) & Isotypic Projections
#
# Beyond $\text{SU}(2)$ subgroups, `integrate_series` and `hs.integrate`
# support:
# 1. **Built-in permutation groups** `"Sn"` / `"Sym(n)"` and alternating groups
#    `"Alt_n"` / `"Alt(n)"` acting on $n$ variables $(z_1, \dots, z_n)$ via
#    cycle-type eigenvalue partitions (ordered from identity $[1^n]$ to
#    $n$-cycle $[n]$).
# 2. **Custom `conjugacy_classes`**: Any finite matrix group
#    $\Gamma \subset \text{GL}(N, \mathbb{C})$ specified as a list of
#    `(class_size, [eig_1, ..., eig_N])` tuples.
# 3. **Non-trivial isotypic projection (`irrep_chi`)**: Passing the character
#    values `irrep_chi=[chi(g_1), ..., chi(g_k)]` projects onto the
#    $\Gamma$-isotypic component $\mathcal{H}_{\text{irrep}}$ via Eq. (2). By
#    completeness of irreducible characters, weighting each isotypic series by
#    $\dim(\text{irrep})$ recovers the unprojected parent series:
#    $$
#    \sum_{\rho \in \widehat{\Gamma}}
#    \dim(\rho)\, \mathrm{HS}_{\Gamma, \rho}(t)
#    = \mathcal{I}(1, \dots, 1; t)\,.
#    \tag{5}
#    $$

# %%
c3_free = pe("(z_1 + z_2 + z_3) * t", order=8)

print("=== 3.3A. Symmetric Group S_3 Isotypic Decomposition ===")
# Conjugacy classes of S_3: [1,1,1] (size 1), [2,1] (size 3), [3] (size 2)
hs_s3_triv = c3_free.integrate("S3", fugacities="z_1, z_2, z_3")
hs_s3_sign = c3_free.integrate(
    "S3", fugacities="z_1, z_2, z_3", irrep_chi=[1, -1, 1]
)
hs_s3_std = c3_free.integrate(
    "S3", fugacities="z_1, z_2, z_3", irrep_chi=[2, 0, -1]
)

print("Trivial irrep [1,  1,  1] (e_1, e_2, e_3)     :", hs_s3_triv)
print("  PL[HS_triv] (degrees 1, 2, 3 generators)    :", hs_s3_triv.pl())
print("Sign irrep    [1, -1,  1] (Vandermonde Delta) :", hs_s3_sign)
print("Standard 2D   [2,  0, -1]                     :", hs_s3_std)

# Verify completeness: 1 * HS_triv + 1 * HS_sign + 2 * HS_std == unrefined C^3
hs_total_s3 = hs_s3_triv + hs_s3_sign + 2 * hs_s3_std
print("Unrefined C^3 HS (1/(1-t)^3)                  :", c3_free.unrefine())
print(
    "Completeness (1*HS_triv + 1*HS_sign + 2*HS_std):",
    hs_total_s3 == c3_free.unrefine(),
)

print("\n=== 3.3B. Alternating Group Alt_3 vs. Custom conjugacy_classes ===")
hs_alt3 = c3_free.integrate("Alt3", fugacities="z_1, z_2, z_3")
w3 = (-1 + 3**0.5 * 1j) / 2
custom_s3_classes = [
    (1, [1, 1, 1]),
    (3, [1, 1, -1]),
    (2, [1, w3, w3.conjugate()]),
]
hs_custom_s3 = integrate_series(
    c3_free,
    group=None,
    fugacities="z_1, z_2, z_3",
    conjugacy_classes=custom_s3_classes,
)
print("Alt_3 invariant HS (HS_triv + HS_sign)        :", hs_alt3)
print(
    "Alt_3 == HS_triv + HS_sign                    :",
    hs_alt3 == hs_s3_triv + hs_s3_sign,
)
print(
    "Built-in 'S3' == custom conjugacy_classes     :",
    hs_s3_triv == hs_custom_s3,
)
