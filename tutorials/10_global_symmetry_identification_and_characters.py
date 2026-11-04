"""Tutorial 10: Global symmetry identification, characters, and HWGs."""

# %% [markdown]
# # Tutorial 10: Global Symmetry Identification, Characters, and HWGs
#
# > **Execution Setup (`uv` Virtual Environment)**: To run this notebook in
# > JupyterLab, classic Jupyter Notebook, or an IDE (VS Code, Cursor,
# > Antigravity, PyCharm), select the **"Python 3 (mqtools)"** kernel or point
# > the notebook interpreter to `./.venv/bin/python` (register the kernel once
# > via `uv run python -m ipykernel install --user --name mqtools`, or launch
# > `uv run --with jupyterlab jupyter lab`; see `00_configure_mqtools.ipynb`).
# > To execute the companion script from the terminal, run:
# > ```bash
# > uv run python tutorials/10_global_symmetry_identification_and_characters.py
# > ```
#
# ## 1. Weyl Characters, Star Products, and Weight-Space Extraction
#
# Operators parametrizing the Coulomb and Higgs branches of $3\text{d}\
# \mathcal{N}=4$ quiver gauge theories assemble into irreducible representations
# of the infrared global symmetry algebra $\mathfrak{g}_F$. When a Hilbert
# series is refined by topological fugacities $\mathbf{z} = (z_1, \dots, z_r)$
# on the Coulomb branch or flavor fugacities on the Higgs branch, each graded
# coefficient at $R$-charge $t^k$ is a Laurent polynomial over the maximal
# torus $T \subset G_F$. Weyl's character formula fixes each polynomial. In the
# canonical simple-root fugacity basis $y_i = e^{\alpha_i}$, the character
# $\chi_\Lambda(\mathbf{y})$ of an irreducible representation $R_\Lambda$ with
# highest weight $\Lambda = (\lambda_1, \dots, \lambda_r)$ and the adjoint
# character $\chi_{\text{adj}}(\mathbf{y})$ take the form:
#
# $$\begin{equation}
# \chi_\Lambda(\mathbf{y}) = \sum_{\mu \in \Omega(\Lambda)}
# \operatorname{mult}_\Lambda(\mu) \prod_{i=1}^r
# y_i^{(\mathbf{A}^{-1}\mu)_i}, \qquad
# \chi_{\text{adj}}(\mathbf{y}) = r + \sum_{\alpha \in \Delta}
# \prod_{i=1}^r y_i^{\alpha_i},
# \tag{1}
# \end{equation}$$
#
# where $\Omega(\Lambda)$ denotes the weight system of $R_\Lambda$,
# $\operatorname{mult}_\Lambda(\mu)$ is the Freudenthal multiplicity, and
# $\mathbf{A}$ is the Cartan matrix of $\mathfrak{g}_F$. Given a matrix of
# weight or root vectors $M = \{\mathbf{m}^{(a)}\}_{a=1}^d \subset \mathbb{Z}^r$
# and a fugacity tuple $\mathbf{y} = (y_1, \dots, y_r)$, the row-wise Laurent
# monomial map---computed by `star_product`---evaluates each weight vector to
# its torus monomial:
#
# $$\begin{equation}
# (M \star \mathbf{y})_a = \prod_{i=1}^r y_i^{m_i^{(a)}}, \qquad
# a = 1, \dots, d.
# \tag{2}
# \end{equation}$$

# %%
import mqtools


# 1. Irreducible and adjoint characters in simple-root fugacities
chi_a2_fund = mqtools.irrep_character("A2", (1, 0), "y")
chi_a2_antifund = mqtools.irrep_character("A2", (0, 1), "y")
chi_a2_adj = mqtools.adjoint_character("A2", "y")

print("SU(3) fundamental character chi_(1,0)(y):", chi_a2_fund)
print("SU(3) adjoint character chi_(1,1)(y):    ", chi_a2_adj)
assert chi_a2_fund.unrefine() == 3
assert chi_a2_adj.unrefine() == 8
assert chi_a2_adj == mqtools.irrep_character("A2", (1, 1), "y")

# Composite character construction via make_character (both dict and list forms)
chi_comb_dict = mqtools.make_character("A2", {1: (1, 1), 2: (1, 0)}, "y")
chi_cand_list = mqtools.make_character(["A2 + U1", "B2"], ["y1", "y2", "y3"])
print("Composite A2 character (adj + 2 * fund):", chi_comb_dict.unrefine())
print(
    "Candidate adjoint characters [A2 + U1, B2] at y=1:",
    [c.unrefine() for c in chi_cand_list],
)
assert chi_comb_dict.unrefine() == 8 + 2 * 3
assert [c.unrefine() for c in chi_cand_list] == [9, 10]

# %%
# 2. Row-wise star_product, monomial_coefficient, and highest_weights_from
a2_pos_roots = mqtools.parse_algebra("A2").get_positive_roots_dynkin()
root_monomials = mqtools.star_product(a2_pos_roots, "y")
hw_coeff = mqtools.monomial_coefficient(chi_a2_adj, "y", [1, 1])
zero_wt_coeff = mqtools.monomial_coefficient(chi_a2_adj, [0, 0])

print("A2 positive-root monomials via star_product:", root_monomials)
print(
    f"Adjoint highest-root coeff = {hw_coeff}, "
    f"Cartan zero-weight = {zero_wt_coeff}"
)
assert len(root_monomials) == 3 and hw_coeff == 1 and zero_wt_coeff == 2

# Extract highest-weight tuples directly from a multi-representation polynomial
poly_e6 = mqtools.irrep_character(
    "E6", "78", "y"
) + 2 * mqtools.irrep_character("E6", "27", "y")
extracted_hws = mqtools.highest_weights_from(poly_e6, "y", "E6")
print("Extracted E6 highest weights from chi_78 + 2*chi_27:", extracted_hws)
assert (0, 1, 0, 0, 0, 0) in extracted_hws
assert (1, 0, 0, 0, 0, 0) in extracted_hws

# %% [markdown]
# ## 2. Automated Global Symmetry Identification Across Depths 1--4
#
# Extracting the infrared flavor symmetry $\mathfrak{g}_F$ from a refined
# Hilbert series traditionally requires isolating the spin-$1$ coefficient
# ($t^1$ for `double_charge=False` or $t^2$ for `double_charge=True`), testing
# candidate semisimple and $\mathfrak{u}(1)$ combinations whose adjoint
# dimensions match the zero-weight constant term, and solving a nonlinear
# monomial change of variables between topological and root-space fugacities.
# `mqtools` automates this workflow via `identify_algebra` across a four-depth
# hierarchy:
#
# $$\begin{equation}
# \left.\mathcal{H}(t; \mathbf{z})\right|_{\text{spin } 1} =
# \chi_{\text{adj}}^{\mathfrak{g}_F}\!\left(\mathbf{y}(\mathbf{z})\right),
# \qquad y_i(\mathbf{z}) = \prod_{j=1}^r z_j^{M_{ij}}, \qquad
# M \in \operatorname{GL}(r, \mathbb{Q}).
# \tag{3}
# \end{equation}$$
#
# Depth 1 tests the simple Dynkin diagram formed by the balanced gauge nodes;
# Depth 2 scans semisimple and $\mathfrak{u}(1)$ direct sums supported on the
# balanced subgraph (both Depth 1 and Depth 2 validate higher-order $t^k$
# character decompositions via `character_decomposition`); Depth 3 traverses a
# bounded breadth-first search ($\le 45$ visited subalgebra nodes, depth $\le
# 5$) of maximal regular and special subalgebra embeddings; and Depth 4 searches
# Lie algebras compatible with the rank and adjoint dimension, including
# heuristic spin-$1$ partial fugacity unrefinements (`unrefinement=True`,
# pre-filtered numerically at prime evaluations without higher-order $t^k$
# character validation, which emits an `MqtoolsWarning`).
#
# When a quiver is *ugly* in the Gaiotto--Witten classification (minimum node
# balance $e_i = -1$), monopole operators of conformal dimension $\Delta = 1/2$
# decouple as $N_{\text{free}}/2$ free twisted hypermultiplets at $t^{1/2}$
# when `double_charge=False` (or $t^1$ when `double_charge=True`). In the
# ultraviolet topological fugacity basis $\mathbf{z}$, the free
# half-hypermultiplet character $\chi_{\text{free}}(\mathbf{z})$ shares
# fugacities with the interacting sector while carrying charge under the ugly
# node's $\text{U}(1)_J$ fugacity, and its symmetric powers
# $\operatorname{Sym}^k(\chi_{\text{free}})$ contaminate every higher order.
# Calling `identify_algebra` on a full `SeriesResult` factors out the free
# hypermultiplets first:
#
# $$\begin{equation}
# \mathcal{H}_{\text{ugly}}(t; \mathbf{z}) =
# \operatorname{PE}\!\left[\chi_{\text{free}}(\mathbf{z})\,
# t^{\text{half\_deg}}\right]
# \cdot \mathcal{H}_{\text{int}}(t; \mathbf{z}), \qquad
# \operatorname{HWG}_{\text{ugly}}(t; \boldsymbol{\mu}) =
# \operatorname{PE}\!\left[N_{\text{free}}\,t^{\text{half\_deg}}\right]
# \cdot \operatorname{HWG}_{\text{int}}(t; \boldsymbol{\mu}).
# \tag{4}
# \end{equation}$$
#
# The interacting symmetry $\mathfrak{g}_F$ and fugacity map
# $\mathbf{z} \mapsto \mathbf{y}$ are identified on $\mathcal{H}_{\text{int}}$
# (validating all higher-order $t^k$ coefficients via
# `character_decomposition`), and `rewrite_in_fugacities` / `to_hwg` restore
# the $N_{\text{free}} = \chi_{\text{free}}(\mathbf{1})$ free
# half-hypermultiplets unrefined at $t^{\text{half\_deg}}$.
#
# > **Muting `'Ugly'` / `'Bad'` & Wreathed `MqtoolsWarning`s**: Evaluating
# > `coulomb_hs`, `higgs_hs`, `wreathed_hs`, or `pl` on `'Ugly'`/`'Bad'`
# > quivers, mixed orthosymplectic-unitary refinements, incompletely Higgsed
# > quivers, or non-unit-constant series emits `mqtools.MqtoolsWarning`
# > (`UserWarning`). Pass `warn=False` to the Hilbert series call or wrap batch
# > symmetry-identification loops in `with mqtools.mute_warnings():` (or call
# > `mqtools.set_warnings(False)`) so warning text never prints or leaks into
# > symmetry/HWG database records.

# %%
# 1. Depth 1 (Simple D4 & E6) and Depth 2 (Composite A2 + U1 with U(1) factor)
q_d4 = mqtools.affine_dynkin_quiver("D4")
hs_d4 = q_d4.coulomb_hs(order=2, refined=True)
match_d4 = hs_d4.identify_algebra(nodes=q_d4)
print(
    f"Affine D4 quiver -> algebra = {match_d4.algebra}, "
    f"depth = {match_d4.depth}"
)
assert match_d4.algebra == "D4" and match_d4.depth == 1

# Balanced A2 tail (1 - 2) attached to overbalanced U(3) node -> A2 + U1
q_comp = mqtools.Quiver("1 - 2 - 3([6])")
hs_comp = q_comp.coulomb_hs(order=2, refined=True)
match_comp = hs_comp.identify_algebra(nodes=q_comp)
print(
    f"Composite quiver -> algebra = {match_comp.algebra}, "
    f"depth = {match_comp.depth}"
)
print("Forward fugacity map (z -> y):", match_comp.forward_map)
print("Inverse fugacity map (y -> z):", match_comp.inverse_map)
assert match_comp.algebra == "A2 + U1" and match_comp.depth == 2

# Direct find_fugacity_mapping between spin-1 coefficient and target character
target_d4_adj = mqtools.adjoint_character("D4", match_d4.target_fugacities)
direct_map = mqtools.find_fugacity_mapping(
    hs_d4[1],
    hs_d4.fugacities,
    target_d4_adj,
    match_d4.target_fugacities,
)
assert hs_d4.rewrite_in_fugacities(direct_map)[1] == target_d4_adj

mqtools.plot_quivers(
    {
        "Depth 1: Affine D4^(1) -> D4": q_d4,
        "Depth 2: 1 - 2 - 3([6]) -> A2 + U1": q_comp,
    },
    label="excess",
    node_size=390,
    title="Section 2.1: Depth 1 vs. Depth 2 Balanced Subgraphs",
)

# %%
# 2. Depth 3 (Subalgebra branching) and Depth 4 (Blind search without quiver)
sub_cands = mqtools.get_subalgebras("D4")
print("Maximal subalgebras of D4:", sub_cands)

# Blind Depth 4 search directly on the spin-1 character polynomial (nodes=None)
blind_matches = mqtools.identify_algebra(hs_comp[1], depth=4, return_all=True)
print(
    "Depth 4 blind matches on spin-1 polynomial:",
    [m.algebra for m in blind_matches],
)
assert any(m.algebra == "A2 + U1" for m in blind_matches)

# %%
# 3. Ugly quivers: factoring out free hypermultiplets and restoring them in HWG
q_ugly = mqtools.Quiver("1 - 1 - 2([4])")
print(
    f"Quiver {q_ugly}: status = {q_ugly.status}, "
    f"node excesses = {q_ugly.excess}"
)
assert q_ugly.is_ugly

# Case A: double_charge=False -> free hyper at t^(1/2), Sym^2 + adj at t^1
# Pass warn=False to silence the 'Ugly' MqtoolsWarning during evaluation:
hs_ugly_half = q_ugly.coulomb_hs(
    order=2, refined=True, double_charge=False, warn=False
)
pl_ugly_half = hs_ugly_half.pl()
# Passing the isolated spin-1 polynomial hs_ugly_half[1] without factoring out
# the free hyper at t^(1/2) misidentifies Sym^2(2) + adj(A1+U1) as D2 + U1:
match_raw_poly = mqtools.identify_algebra(hs_ugly_half[1])
# Calling identify_algebra() on the full SeriesResult automatically strips out
# PE[chi_free * t^(1/2)], identifies A1 + U1 on the interacting theory, and
# restores the 2 free half-hypers unrefined at t^(1/2) in to_hwg():
match_ugly_sr = hs_ugly_half.identify_algebra()
hwg_ugly_half = match_ugly_sr.to_hwg()
print("Ugly HS (double_charge=False) free hyper at t^(1/2):", hs_ugly_half[0.5])
print(
    f"Isolated polynomial HS[1] misidentifies {match_raw_poly.algebra} "
    f"(dim 7 = 4 + Sym^2(2)), whereas SeriesResult.identify_algebra() "
    f"factors out {match_ugly_sr['free_hyper_count']} free half-hypers and "
    f"identifies {match_ugly_sr.algebra} (dim 4) | "
    f"PL(HWG) = {hwg_ugly_half.pl()}"
)
assert match_raw_poly.algebra == "D2 + U1"
assert match_ugly_sr.algebra == "A1 + U1"
assert (
    match_ugly_sr["has_free_hypers"] and match_ugly_sr["free_hyper_count"] == 2
)
assert pl_ugly_half.identify_algebra().algebra == "A1 + U1"

# Case B: Ugly star quiver [[1,1,1], [2,1], [2,1], [2,1]] (double_charge=True)
# 6 free half-hypers at t^1 share (z1, z2) with the interacting affine D4 tail.
# Wrap in mqtools.mute_warnings() to suppress 'Ugly' MqtoolsWarning in batch:
q_star_ugly = mqtools.star_quiver(
    [[1, 1, 1], [2, 1], [2, 1], [2, 1]], central_node_type="U"
)
with mqtools.mute_warnings():
    hs_star_ugly = q_star_ugly.wreathed_hs(
        order=2, group=[[()]], refined=True, double_charge=True
    )
match_star_ugly = hs_star_ugly.identify_algebra(
    depth=3, nodes=q_star_ugly, use_pl=True, power=2
)
hwg_star_ugly = match_star_ugly.to_hwg()
print(
    f"Ugly star quiver [[1,1,1],[2,1],[2,1],[2,1]]: "
    f"free half-hypers = {match_star_ugly['free_hyper_count']}, "
    f"interacting algebra = {match_star_ugly.algebra}, "
    f"PL(HWG) = {hwg_star_ugly.pl()}"
)
assert match_star_ugly.algebra == "D4"
assert str(hwg_star_ugly.pl()) == "6*t + m1_2*t**2"

mqtools.plot_quivers(
    {
        "Ugly Linear: 1 - 1 - 2([4])": q_ugly,
        "Ugly Star: [[1,1,1], [2,1]^3]": q_star_ugly,
    },
    label="excess",
    node_size=330,
    title="Section 2.3: Gaiotto-Witten Ugly Quivers (e = -1 Free Hypers)",
)

# %% [markdown]
# ## 3. Fugacity Basis Rewriting, Character Decomposition, and HWGs
#
# Once `identify_algebra` determines the unimodular map $\mathbf{z} \mapsto
# \mathbf{y}$ (and orthogonalizes any $\mathfrak{u}(1)$ charges against
# higher-$t$ representations so that the abelian generators are traceless),
# `rewrite_in_fugacities` transforms the full refined Hilbert series into the
# canonical root-space basis. Each $t^k$ coefficient then decomposes into
# irreducible characters $\chi_\Lambda^{\mathfrak{g}_F}(\mathbf{y})$, which
# repackage into a Highest Weight Generating (HWG) function over highest-weight
# fugacities $\boldsymbol{\mu} = (\mu_1, \dots, \mu_r)$:
#
# $$\begin{equation}
# \mathcal{H}(t; \mathbf{y}) = \sum_{k \ge 0} \left(
# \sum_{\Lambda} c_{k,\Lambda}\,\chi_\Lambda^{\mathfrak{g}_F}(\mathbf{y})
# \right) t^k
# \quad \Longleftrightarrow \quad
# \operatorname{HWG}(t; \boldsymbol{\mu}) = \sum_{k \ge 0} \left(
# \sum_{\Lambda} c_{k,\Lambda} \prod_{i=1}^r \mu_i^{\lambda_i}
# \right) t^k.
# \tag{5}
# \end{equation}$$
#
# For $\overline{\mathcal{O}}_{\text{min}}(D_4)$, this collapses to
# $\operatorname{HWG}(t; \boldsymbol{\mu}) = \operatorname{PE}[\mu_2 t] =
# (1 - \mu_2 t)^{-1}$ in Bourbaki numbering ($\Lambda_{\text{adj}} = \omega_2$).
# For composite symmetries with abelian factors such as
# $\mathfrak{a}_2 \oplus \mathfrak{u}(1)$ or $\mathfrak{a}_1 \oplus
# \mathfrak{u}(1)^2$, the weight tuples simultaneously track non-abelian Dynkin
# labels and integer $\mathfrak{u}(1)$ charges.

# %%
# 1. Single simple algebra (D4): rewrite, decompose, HWG, and LaTeX/Mathematica
hs_d4_y = match_d4.rewrite()
assert hs_d4_y == match_d4.rewrite(hs_d4)
assert hs_d4_y == hs_d4.rewrite_in_fugacities(match_d4)
assert hs_d4_y == mqtools.rewrite_in_fugacities(hs_d4, match_d4)

# Decompose a single coefficient, a list of RepSums, and a symbolic SeriesResult
c1_d4_decomp = mqtools.character_decomposition(
    hs_d4_y[1], hs_d4_y.fugacities, "D4"
)
series_d4_decomp = hs_d4_y.character_decomposition("D4", as_list=True)
dec_d4 = match_d4.decompose()
print("Symbolic D4 character series:   ", dec_d4)
print("LaTeX character series:         ", dec_d4.to_latex())
print("Mathematica character series:   ", dec_d4.to_mathematica())
print("Unrefined character series:     ", dec_d4.unrefine())
assert c1_d4_decomp == {(0, 1, 0, 0): 1}
assert series_d4_decomp == [1, {(0, 1, 0, 0): 1}, {(0, 2, 0, 0): 1}]
assert mqtools.decompose_series_characters(hs_d4_y, "D4") == series_d4_decomp
assert dec_d4.unrefine() == hs_d4.unrefine()

hwg_d4 = match_d4.to_hwg()
print("Minimal D4 Coulomb HWG (t^2):   ", hwg_d4)
print("LaTeX D4 HWG:                   ", hwg_d4.to_latex())
print("Mathematica D4 HWG:             ", hwg_d4.to_mathematica())
print("PL of Minimal D4 HWG:           ", hwg_d4.pl())
assert hwg_d4 == mqtools.highest_weight_generating_function(
    hs_d4_y, algebra="D4"
)
assert hwg_d4.pl()[1] != 0 and hwg_d4.pl()[2] == 0

# Invert the closed-form rational HWG 1/(1 - m1_2*t) back to the refined HS
hs_d4_reconstructed = mqtools.hwg_to_hs(
    "1 / (1 - m1_2*t)",
    "D4",
    hw_fugacities="m",
    fugacities=hs_d4_y.fugacities,
    order=2,
)
assert hs_d4_reconstructed == hs_d4_y
assert hwg_d4.to_hs(fugacities=hs_d4_y.fugacities, order=2) == hs_d4_y

# %%
# 2. Composite algebra with U(1) factor (A2 + U1) on the Coulomb branch
decomp_comp = match_comp.decompose(hs_comp, as_list=True)
dec_comp_sr = match_comp.decompose()
hwg_comp = match_comp.to_hwg()
print("A2 + U1 character series:    ", dec_comp_sr)
print("A2 + U1 character LaTeX:     ", dec_comp_sr.to_latex())
print("A2 + U1 character Math:      ", dec_comp_sr.to_mathematica())
print("A2 + U1 decomposition at t^1:", decomp_comp[1])
print("A2 + U1 decomposition at t^2:", decomp_comp[2])
print("A2 + U1 HWG (up to t^2):     ", hwg_comp)
print("A2 + U1 HWG LaTeX:           ", hwg_comp.to_latex())
print("A2 + U1 HWG Mathematica:     ", hwg_comp.to_mathematica())
print("PL of A2 + U1 HWG:           ", hwg_comp.pl())
assert dec_comp_sr.unrefine() == hs_comp.unrefine()
assert decomp_comp[1] == {((0, 0), (0,)): 1, ((1, 1), (0,)): 1}
assert decomp_comp[2].total_dimension == 51
assert decomp_comp[2][((2, 2), (0,))] == 1
assert decomp_comp[2][((1, 1), (0,))] == 2
assert hwg_comp.to_hs(
    fugacities=match_comp.target_fugacities, order=2
) == match_comp.rewrite(hs_comp)

# %%
# 3. Multi-U(1) Coulomb branch (A1 + U1 + U1) & Higgs branch characters/HWGs
q_multi_u1 = mqtools.Quiver("1 - 2([3]) - 1([1])")
hs_multi_u1 = q_multi_u1.coulomb_hs(order=2, refined=True)
match_multi_u1 = hs_multi_u1.identify_algebra()
hwg_multi_u1 = match_multi_u1.to_hwg()
print(
    f"Quiver 1 - 2([3]) - 1([1]) -> {match_multi_u1.algebra} "
    f"| HWG = {hwg_multi_u1}"
)
assert match_multi_u1.algebra == "A1 + U1 + U1"
assert (
    hwg_multi_u1.to_hs(fugacities=match_multi_u1.target_fugacities, order=2)
    == match_multi_u1.rewrite()
)

# Higgs branch 1: SQED U(1) with [3]+[1] flavor -> A3 minimal orbit
q_hb = mqtools.Quiver("[3] - 1 - [1]")
hb_series = q_hb.higgs_hs(order=3, refined=True)
match_hb = hb_series.identify_algebra()
dec_hb = match_hb.decompose()
hwg_hb = match_hb.to_hwg()
print("Higgs branch [3] - 1 - [1] flavor algebra ->", match_hb.algebra)
print("Higgs character series:     ", dec_hb)
print("Higgs character LaTeX:      ", dec_hb.to_latex())
print("Higgs character Mathematica:", dec_hb.to_mathematica())
print("Unrefined Higgs series:     ", dec_hb.unrefine())
print("Higgs HWG (up to t^3):      ", hwg_hb)
print("Higgs HWG LaTeX:            ", hwg_hb.to_latex())
print("Higgs HWG Mathematica:      ", hwg_hb.to_mathematica())
print("PL of Higgs branch HWG:     ", hwg_hb.pl())
assert match_hb.algebra == "A3"
assert dec_hb.unrefine() == hb_series.unrefine()
assert (
    hwg_hb.to_hs(fugacities=match_hb.target_fugacities, order=3)
    == match_hb.rewrite()
)

# Higgs branch 2: U(2) SQCD with [4] flavors -> A3 nilpotent orbit [2, 2]
q_hb_u2 = mqtools.Quiver("[4] - 2")
hb_u2 = q_hb_u2.higgs_hs(order=2, refined=True)
match_hb_u2 = hb_u2.identify_algebra()
dec_hb_u2 = match_hb_u2.decompose()
hwg_hb_u2 = match_hb_u2.to_hwg()
print("Higgs branch [4] - 2 flavor algebra ->", match_hb_u2.algebra)
print("Higgs [4] - 2 character series:     ", dec_hb_u2)
print("Higgs [4] - 2 HWG (up to t^2):      ", hwg_hb_u2)
print("PL of Higgs [4] - 2 HWG:            ", hwg_hb_u2.pl())
assert match_hb_u2.algebra == "A3"
assert dec_hb_u2.unrefine() == hb_u2.unrefine()
assert (
    hwg_hb_u2.to_hs(fugacities=match_hb_u2.target_fugacities, order=2)
    == match_hb_u2.rewrite()
)

mqtools.plot_quivers(
    {
        "CB: 1-2([3])-1([1]) -> A1+U1^2": q_multi_u1,
        "HB: [3]-1-[1] -> A3 min.": q_hb,
        "HB: [4]-2 -> A3 [2,2]": q_hb_u2,
    },
    label="algebra",
    node_size=420,
    title="Section 3.3: Multi-U(1) Coulomb & Higgs Branch Benchmarks",
)

# %% [markdown]
# ## 4. Flavor Symmetry Discovery on Wreathed and Orthosymplectic Quivers
#
# Gauging a discrete diagram automorphism group $\Gamma \subset
# \operatorname{Aut}(Q)$ of a star-shaped quiver $Q$ produces a wreathed quiver
# whose Coulomb branch is a non-abelian orbifold of the parent moduli space.
# Wreathing the affine $\hat{E}_6$ and $\hat{D}_5$ quivers across their
# leg-permutation subgroups projects the parent global symmetry $\mathfrak{g}_F$
# onto the enhanced $\Gamma$-invariant flavor symmetry $\mathfrak{g}_F^\Gamma$.
# When $\Gamma$ folds the balanced gauge nodes into $k <
# \operatorname{rank}(\mathfrak{g}_F^\Gamma)$ orbits, only $k$ independent
# topological fugacities survive in the refined wreathed Hilbert series, making
# manifest a rank-$k$ subalgebra $\mathfrak{h}_{\text{manifest}} \subseteq
# \mathfrak{g}_F^\Gamma$:
#
# $$\begin{equation}
# \hat{E}_6:\ \mathfrak{e}_6 \xrightarrow{\Gamma \subseteq S_3}
# \begin{cases}
# \mathfrak{e}_6 \ (\mathfrak{h} = \mathfrak{e}_6), & \Gamma = 1, \\
# \mathfrak{f}_4 \ (\mathfrak{h} = \mathfrak{f}_4), & \Gamma = \mathbb{Z}_2, \\
# \mathfrak{d}_4 \oplus \mathfrak{u}(1)^2 \ (\mathfrak{h} = \mathfrak{a}_2),
#   & \Gamma = \mathbb{Z}_3, \\
# \mathfrak{d}_4 \ (\mathfrak{h} = \mathfrak{a}_2), & \Gamma = S_3,
# \end{cases}
# \qquad
# \hat{D}_5:\ \mathfrak{d}_5 \xrightarrow{\Gamma \subseteq D_4}
# \begin{cases}
# \mathfrak{b}_4 \ (\mathfrak{h} = \mathfrak{b}_4),
#   & \Gamma = \mathbb{Z}_2^{\text{fork}}, \\
# \mathfrak{d}_4 \oplus \mathfrak{u}(1)
#   \ (\mathfrak{h} = \mathfrak{a}_1 \oplus \mathfrak{c}_2),
#   & \Gamma = \mathbb{Z}_2^{\text{double}}, \\
# \mathfrak{b}_2 \oplus \mathfrak{b}_2 \ (\mathfrak{h} = \mathfrak{b}_2),
#   & \Gamma = \mathbb{Z}_2^{\text{stem}}, \\
# \mathfrak{d}_4 \ (\mathfrak{h} = \mathfrak{a}_1 \oplus \mathfrak{c}_2),
#   & \Gamma = \mathbb{Z}_2 \times \mathbb{Z}_2, \\
# \mathfrak{a}_1^{\oplus 4} \oplus \mathfrak{u}(1)
#   \ (\mathfrak{h} = \mathfrak{a}_1), & \Gamma = \mathbb{Z}_4, \\
# \mathfrak{a}_1^{\oplus 4} \ (\mathfrak{h} = \mathfrak{a}_1),
#   & \Gamma = D_4.
# \end{cases}
# \tag{6}
# \end{equation}$$
#
# `identify_algebra(depth=3)` recovers both the enhanced flavor symmetry
# `match.algebra` ($\mathfrak{g}_F^\Gamma$) and the rank-$k$ manifest subalgebra
# `match.manifest_algebra` ($\mathfrak{h}_{\text{manifest}}$), and expands
# `match.decompose()` and `match.to_hwg()` in representations of
# `match.manifest_algebra`. Under $\Gamma = S_3$ on $\hat{E}_6$, for instance,
# the $28$-dimensional $\mathfrak{d}_4$ adjoint at $t^1$ branches under
# $\mathfrak{d}_4 \to \mathfrak{a}_2$ into
# $\mathbf{8}_{(1,1)} \oplus \mathbf{10}_{(3,0)} \oplus
# \overline{\mathbf{10}}_{(0,3)}$ (while $\Gamma = \mathbb{Z}_3$ adds two
# neutral $\mathfrak{u}(1)$ singlets to yield dimension $30$).
#
# For orthosymplectic magnetic quivers, only a discrete $\mathbb{Z}_2^{[0]}$
# topological fugacity $w$ ($w^2 = 1$) refines the Coulomb branch Hilbert
# series. At spin $1$ ($t^2$ for `double_charge=True`), the coefficient
# $c_2(w) = d_+ + d_- w$ records the dimensions of the $\mathbb{Z}_2$-even
# subalgebra $\mathfrak{g}_+$ and the $\mathbb{Z}_2$-odd module $\mathfrak{g}_-$
# under an involution $\theta \in \operatorname{Aut}(\mathfrak{g}_F)$ with
# $\mathfrak{g}_F = \mathfrak{g}_+ \oplus \mathfrak{g}_-$. For the
# orthosymplectic magnetic quiver of $\overline{\mathcal{O}}_{\text{min}}(E_7)$
# and its $\mathbb{Z}_2$ leg-exchange wreathing, the spin-$1$ coefficients
# decompose as:
#
# $$\begin{equation}
# E_7^{\text{OS}}:\ \begin{cases}
# c_2(w) = 69 + 64 w \implies \mathfrak{g}_F = \mathfrak{e}_7,\
#   \mathfrak{g}_+ = \mathfrak{a}_1 \oplus \mathfrak{d}_6
#   \quad \left(\mathbf{133} \to (\mathbf{1},\mathbf{3})_+ \oplus
#   (\mathbf{66},\mathbf{1})_+ \oplus
#   (\overline{\mathbf{32}},\mathbf{2})_-\right),
#   & \Gamma = 1, \\
# c_2(w) = 39 + 40 w \implies \mathfrak{g}_F^{\mathbb{Z}_2} =
#   \mathfrak{e}_6 \oplus \mathfrak{u}(1),\
#   \mathfrak{g}_+ = \mathfrak{a}_1 \oplus \mathfrak{a}_5 \oplus \mathfrak{u}(1)
#   \quad \left(\mathbf{78} \oplus \mathbf{1} \to
#   (\mathbf{3},\mathbf{1})_+ \oplus (\mathbf{1},\mathbf{35})_+ \oplus
#   (\mathbf{1},\mathbf{1})_+ \oplus (\mathbf{2},\mathbf{20})_-\right),
#   & \Gamma = \mathbb{Z}_2.
# \end{cases}
# \tag{7}
# \end{equation}$$
#
# Calling `hs.identify_algebra()` (or passing `orthosymplectic=True`) matches
# $(d_+, d_-)$ against all inner and outer $\mathbb{Z}_2$ involutions of
# semisimple Lie algebras plus $\mathfrak{u}(1)^{r_0}$ and validates the $t^4$
# coefficient against $\operatorname{PE}[c_2(w)t^2]$ to recover both
# `match.algebra` ($\mathfrak{g}_F$) and `match.manifest_algebra`
# ($\mathfrak{g}_+$).

# %%
# 1. Affine E6 wreathed by 1, Z2, Z3, and S3: enhanced vs. manifest symmetry
q_e6 = mqtools.affine_dynkin_quiver("E6")
expected_e6 = {
    "1": ("E6", "E6"),
    "Z2": ("F4", "F4"),
    "Z3": ("D4 + U1 + U1", "A2"),
    "S3": ("D4", "A2"),
}

for grp_name, (true_alg, man_alg) in expected_e6.items():
    hs_w_e6 = q_e6.wreathed_hs(
        grp_name, branch="coulomb", order=1, refined=True
    )
    m_w_e6 = hs_w_e6.identify_algebra(depth=3)
    dec_w_e6 = m_w_e6.decompose()
    hwg_w_e6 = m_w_e6.to_hwg()
    print(
        f"Affine E6 [{grp_name:2s}]: dim(t^1) = {hs_w_e6.unrefine()[1]:2d} "
        f"-> algebra = {m_w_e6.algebra:14s} "
        f"(manifest = {m_w_e6.manifest_algebra:2s}) | HWG = {hwg_w_e6}"
    )
    assert m_w_e6.algebra == true_alg
    assert m_w_e6.manifest_algebra == man_alg
    assert dec_w_e6.unrefine() == hs_w_e6.unrefine()

q_e6.plot(
    label="index",
    title="Affine E6^(1) Wreathed by 1, Z2, Z3, S3",
    figsize=(5.4, 3.6),
    node_size=380,
    font_size=8,
)

# %%
# 2. Affine D5 wreathed across its subgroup lattice (8 conjugacy classes)
q_d5 = mqtools.affine_dynkin_quiver("D5")
d5_subgroups = q_d5.get_subgroups()
print("Affine D5 subgroup lattice:\n", d5_subgroups.summary())

expected_d5 = [
    (0, "1", "D5", "D5"),
    (1, "Z2 (fork)", "B4", "B4"),
    (2, "double_transposition", "D4 + U1", "A1 + C2"),
    (3, "stem_reflection", "B2 + B2", "B2"),
    (6, "Z2 x Z2 (fork)", "D4", "A1 + C2"),
    (7, "Z4", "A1 + A1 + A1 + A1 + U1", "A1"),
    (8, "Z2 x Z2 (DT x stem)", "A1 + A1 + A1 + A1", "A1"),
    (9, "D4", "A1 + A1 + A1 + A1", "A1"),
]

for sg_idx, label, true_alg, man_alg in expected_d5:
    hs_w_d5 = q_d5.wreathed_hs(
        d5_subgroups[sg_idx], branch="coulomb", order=1, refined=True
    )
    m_w_d5 = hs_w_d5.identify_algebra(depth=3)
    dec_w_d5 = m_w_d5.decompose()
    hwg_w_d5 = m_w_d5.to_hwg()
    print(
        f"Affine D5 [{label:20s}]: dim(t^1) = {hs_w_d5.unrefine()[1]:2d} "
        f"-> {m_w_d5.algebra:22s} "
        f"(manifest = {m_w_d5.manifest_algebra:7s}) | HWG = {hwg_w_d5}"
    )
    assert m_w_d5.algebra == true_alg
    assert m_w_d5.manifest_algebra == man_alg
    assert dec_w_d5.unrefine() == hs_w_d5.unrefine()

q_d5.plot(
    label="index",
    title="Affine D5^(1) Wreathed Across 8 D4 Subgroup Classes",
    figsize=(5.4, 3.4),
    node_size=400,
    font_size=8,
)

# %%
# 3. Orthosymplectic E7 magnetic quiver and its Z2 wreathing (Z2 fugacity w)
q_e7_os = mqtools.Quiver.star(
    "SO(6)",
    [
        ["USp(4)", "SO(4)", "USp(2)", "SO(2)"],
        ["USp(4)", "SO(4)", "USp(2)", "SO(2)"],
        ["USp(2)", "SO(2)"],
    ],
)
expected_e7_os = {
    "1": ("E7", "A1 + D6", 69, 64),
    "Z2": ("E6 + U1", "A1 + A5 + U1", 39, 40),
}

for grp_name, (true_alg, man_alg, d_plus, d_minus) in expected_e7_os.items():
    hs_e7_os = q_e7_os.wreathed_hs(
        grp_name,
        branch="coulomb",
        order=2,
        refined=True,
        double_charge=True,
    )
    pl_e7_os = hs_e7_os.pl()
    m_e7_os = hs_e7_os.identify_algebra(orthosymplectic=True)
    print(
        f"Orthosymplectic E7 [{grp_name:2s}]: "
        f"HS[t^2] = {hs_e7_os[2]} | PL[t^4] = {pl_e7_os[4]}\n"
        f"  -> algebra = {m_e7_os.algebra:7s} "
        f"(manifest Z2-even = {m_e7_os.manifest_algebra})"
    )
    assert m_e7_os.algebra == true_alg
    assert m_e7_os.manifest_algebra == man_alg
    assert m_e7_os["d_plus"] == d_plus and m_e7_os["d_minus"] == d_minus

q_e7_os.plot(
    label="algebra",
    title="11-Node Orthosymplectic E7 Star (Z2 Parity Fugacity w)",
    figsize=(6.2, 4.4),
    node_size=290,
    font_size=7,
)
