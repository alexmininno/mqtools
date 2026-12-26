"""Tutorial 10: Global symmetry identification, characters, and HWGs."""

# %% [markdown]
# # Tutorial 10: Global Symmetry Identification, Characters, and HWGs
#
# We determine infrared global symmetries and highest weight generating
# functions (HWGs) (`arXiv:1408.4690`) from refined Hilbert series in this
# tutorial. On the Coulomb branch of a 3d $\mathcal{N}=4$ unitary quiver, the
# UV Lagrangian makes only the topological torus $\mathrm{U}(1)^r$ manifest.
# Monopole operators of conformal dimension $\Delta = 1$, however, often
# enhance this torus to a non-abelian algebra $\mathfrak{g}_F$ at strong
# coupling (`arXiv:0807.3720`, `arXiv:1309.2657`). Finding $\mathfrak{g}_F$
# requires an invertible monomial map from the quiver fugacities $\mathbf{z}$
# to fundamental-weight coordinates $\mathbf{y}$.
#
# ## 1. Weyl and Adjoint Characters
#
# Let us introduce fundamental-weight fugacities $y_i = e^{\omega_i}$ for
# $i = 1, \dots, r$. The Weyl character $\chi_\Lambda(\mathbf{y})$ of an
# irreducible representation $R_\Lambda$ with highest weight
# $\Lambda = (\lambda_1, \dots, \lambda_r)$ and the adjoint character
# $\chi_{\text{adj}}(\mathbf{y})$ read
# $$
# \chi_\Lambda(\mathbf{y}) = \sum_{\mu \in \Omega(\Lambda)}
# \operatorname{mult}_\Lambda(\mu) \prod_{i=1}^r y_i^{\mu_i} \, , \qquad
# \chi_{\text{adj}}(\mathbf{y}) = r + \sum_{\alpha \in \Delta}
# \prod_{i=1}^r y_i^{\langle \alpha, \alpha_i^\vee \rangle} \, ,
# \tag{1}
# $$
# where $\Omega(\Lambda)$ is the weight system of $R_\Lambda$ in integer Dynkin
# labels $\mu_i$ with Freudenthal multiplicity
# $\operatorname{mult}_\Lambda(\mu)$, while
# $\langle \alpha, \alpha_i^\vee \rangle = (\mathbf{A}\mathbf{n}_\alpha)_i$
# gives the Dynkin coordinates of each root $\alpha \in \Delta$. The functions
# `irrep_character` and `adjoint_character` compute single characters, whereas
# `make_character` forms linear combinations or lists of candidate algebras.
#
# We specialize all fugacities to unity with `.unrefine()` to check dimensions.

# %%
import mqtools


chi_a2_fund = mqtools.irrep_character("A2", (1, 0), "y")
chi_a2_antifund = mqtools.irrep_character("A2", (0, 1), "y")
chi_a2_adj = mqtools.adjoint_character("A2", "y")

chi_comb_dict = mqtools.make_character("A2", {1: (1, 1), 2: (1, 0)}, "y")
chi_cand_list = mqtools.make_character(["A2 + U1", "B2"], ["y1", "y2", "y3"])

print("SU(3) fundamental chi_(1,0)(y):", chi_a2_fund)
print("SU(3) adjoint     chi_(1,1)(y):", chi_a2_adj)
print(
    f"Unrefined dims: fund={chi_a2_fund.unrefine()}, "
    f"adj={chi_a2_adj.unrefine()}, "
    f"adj+2*fund={chi_comb_dict.unrefine()}, "
    f"[A2+U1, B2]={[c.unrefine() for c in chi_cand_list]}"
)
chi_a2_adj  # noqa: B018

# %% [markdown]
# ## 2. Weight Coefficients and Highest-Weight Extraction
#
# In a Laurent polynomial $P(\mathbf{y})$ in fundamental-weight fugacities
# $\mathbf{y} = (y_1, \dots, y_r)$, `monomial_coefficient` extracts the integer
# coefficient of any weight $\boldsymbol{\mu} \in \mathbb{Z}^r$. On
# $\chi_{(1,1)}^{\mathfrak{a}_2}(\mathbf{y})$, the zero weight $[0, 0]$ has
# multiplicity $2$. The function `highest_weights_from` decomposes any positive
# sum of Weyl characters by subtracting irreducible summands in descending
# weight order.

# %%
hw_coeff = mqtools.monomial_coefficient(chi_a2_adj, "y", [1, 1])
zero_wt_coeff = mqtools.monomial_coefficient(chi_a2_adj, [0, 0])

print(
    f"Highest-root coeff = {hw_coeff}, "
    f"zero-weight Cartan coeff = {zero_wt_coeff}"
)

poly_e6 = mqtools.irrep_character(
    "E6", "78", "y"
) + 2 * mqtools.irrep_character("E6", "27", "y")
extracted_hws = mqtools.highest_weights_from(poly_e6, "y", "E6")
print("Extracted E6 highest weights:", extracted_hws)
chi_a2_fund  # noqa: B018

# %% [markdown]
# ## 3. Identifying Flavor Symmetries at Depths 1 and 2
#
# In a 3d $\mathcal{N}=4$ SCFT without free fields, the $\Delta = 1$ moment-map
# operators sit at $t^1$ (or at $t^2$ when `double_charge=True`) and form the
# adjoint multiplet of $\mathfrak{g}_F$, so that
# $$
# \left.\mathcal{H}(t; \mathbf{z})\right|_{\text{spin } 1} =
# \chi_{\text{adj}}^{\mathfrak{g}_F}\!\left(\mathbf{y}(\mathbf{z})\right) \, ,
# \qquad y_i(\mathbf{z}) = \prod_{j=1}^r z_j^{M_{ij}} \, , \qquad
# M \in \operatorname{GL}(r, \mathbb{Q}) \, .
# \tag{2}
# $$
# Here, $M$ maps the quiver fugacities onto fundamental-weight coordinates. The
# function `identify_algebra` solves (2) in four progressive levels. Depth 1
# tests simple Lie algebras matching the rank and spin-$1$ dimension, such as
# $D_4^{(1)}$ giving $\mathfrak{d}_4$. Depth 2 instead scans semisimple and
# reductive sums, bounding the candidate rank when the quiver is passed through
# `nodes`. On $\mathrm{U}(1) - \mathrm{U}(2) - \mathrm{U}(3) - [\mathrm{U}(6)]$,
# the balanced subchain $\mathrm{U}(1) - \mathrm{U}(2)$ couples to an
# overbalanced $\mathrm{U}(3)$ node, and Depth 2 finds
# $\mathfrak{a}_2 \oplus \mathfrak{u}(1)$. We accept $M$ only after checking
# that higher-order $t^k$ coefficients decompose into Weyl characters with
# non-negative multiplicities.
#
# Let us compare $D_4^{(1)}$ with
# $\mathrm{U}(1) - \mathrm{U}(2) - \mathrm{U}(3) - [\mathrm{U}(6)]$ and check
# the monomial map using `find_fugacity_mapping`.

# %%
q_d4 = mqtools.affine_dynkin_quiver("D4")
hs_d4 = q_d4.coulomb_hs(order=2, refined=True)
match_d4 = hs_d4.identify_algebra(nodes=q_d4)

q_comp = mqtools.Quiver("1 - 2 - 3([6])")
hs_comp = q_comp.coulomb_hs(order=2, refined=True)
match_comp = hs_comp.identify_algebra(nodes=q_comp)

target_d4_adj = mqtools.adjoint_character("D4", match_d4.target_fugacities)
direct_map = mqtools.find_fugacity_mapping(
    hs_d4[1], hs_d4.fugacities, target_d4_adj, match_d4.target_fugacities
)
print(f"Affine D4^(1)  -> {match_d4.algebra} (depth={match_d4.depth})")
print(f"1 - 2 - 3([6]) -> {match_comp.algebra} (depth={match_comp.depth})")
print("Forward map z -> y:", match_comp.forward_map)
print(
    "Direct map spin-1 match:",
    hs_d4.rewrite_in_fugacities(direct_map)[1] == target_d4_adj,
)

mqtools.plot_quivers(
    {
        "Depth 1: Affine D4^(1) -> D4": q_d4,
        "Depth 2: 1 - 2 - 3([6]) -> A2 + U1": q_comp,
    },
    label="excess",
    node_size=390,
    title="Depth 1 vs. Depth 2 Balanced Subgraphs",
)
match_comp  # noqa: B018

# %% [markdown]
# ## 4. Subalgebra Branching (Depth 3) and Unrefined Matching (Depth 4)
#
# Whenever unframed quivers or quiver wreathing leave only
# $k < \operatorname{rank}(\mathfrak{g}_F)$ fugacities spanning a manifest
# subalgebra $\mathfrak{h}_{\text{manifest}} \subset \mathfrak{g}_F$, Depth 3
# restricts candidate adjoint characters along regular and special embeddings
# $\mathfrak{h}_{\text{manifest}} \subset \mathfrak{g}_F$ and checks their
# multiplicities above spin $1$. On the other hand, unrefined series carry no
# torus fugacities. At $k = 0$, Depth 4 therefore lists every reductive Lie
# algebra whose dimension matches the spin-$1$ coefficient, as we check for
# dimension $9$ with `return_all=True` below.

# %%
print("Maximal subalgebras of D4:", mqtools.get_subalgebras("D4"))

blind_matches = mqtools.identify_algebra(
    hs_comp.unrefine()[1], depth=4, return_all=True, warn=False
)
print(
    "Depth 4 unrefined matches on spin-1 dimension d=9:",
    [(m.algebra, m.depth) for m in blind_matches],
)
top_blind = blind_matches[0]
top_blind  # noqa: B018

# %% [markdown]
# ## 5. Ugly Quivers and Free Hypermultiplets
#
# Let us now consider ugly quivers satisfying $\min_i e_i = -1$
# (`arXiv:0807.3720`). Their $\Delta = 1/2$ monopole operators decouple as
# $N_{\text{free}}/2$ free hypermultiplets at $t^{1/2}$ (or at $t^1$ when
# `double_charge=True`), whose symmetric bilinears enter at spin $1$. These
# bilinears obscure the conserved currents of $\mathfrak{g}_F$. Matching the
# spin-$1$ polynomial of
# $\mathrm{U}(1) - \mathrm{U}(1) - \mathrm{U}(2) - [\mathrm{U}(4)]$ alone
# misidentifies $\mathfrak{a}_1 \oplus \mathfrak{u}(1)$ as
# $\mathfrak{d}_2 \oplus \mathfrak{u}(1)$, whereas
# `hs_ugly_half.identify_algebra()` factors out the free sector before solving
# (2) as
# $$
# \mathcal{H}_{\text{ugly}}(t; \mathbf{z}) =
# \operatorname{PE}\!\left[\chi_{\text{free}}(\mathbf{z})\,
# t^{\text{half\_deg}}\right]
# \cdot \mathcal{H}_{\text{int}}(t; \mathbf{z}) \, , \qquad
# \operatorname{HWG}_{\text{ugly}}(t; \boldsymbol{\mu}) =
# \operatorname{PE}\!\left[N_{\text{free}}\,t^{\text{half\_deg}}\right]
# \cdot \operatorname{HWG}_{\text{int}}(t; \boldsymbol{\mu}) \, ,
# \tag{3}
# $$
# where $\mathcal{H}_{\text{int}}$ and $\operatorname{HWG}_{\text{int}}$ denote
# the interacting factors while $N_{\text{free}}$ (`free_hyper_count`) counts
# the decoupled half-hypermultiplets.
#
# We silence free-monopole warnings during scans with `warn=False` or
# `mqtools.mute_warnings()`.

# %%
q_ugly = mqtools.Quiver("1 - 1 - 2([4])")
hs_ugly_half = q_ugly.coulomb_hs(
    order=2, refined=True, double_charge=False, warn=False
)
match_raw_poly = mqtools.identify_algebra(hs_ugly_half[1])
match_ugly_sr = hs_ugly_half.identify_algebra()
hwg_ugly_half = match_ugly_sr.to_hwg()

print(
    f"Linear ugly {q_ugly} ({q_ugly.status}): isolated HS[1] -> "
    f"{match_raw_poly.algebra}, full SeriesResult -> {match_ugly_sr.algebra} "
    f"({match_ugly_sr['free_hyper_count']} free half-hypers), "
    f"PL(HWG) = {hwg_ugly_half.pl()}"
)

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
print(
    f"Star ugly [[1,1,1],[2,1]^3]: {match_star_ugly['free_hyper_count']} free "
    f"half-hypers, interacting {match_star_ugly.algebra}, "
    f"PL(HWG) = {match_star_ugly.to_hwg().pl()}"
)
mqtools.plot_quivers(
    {
        "Ugly Linear: 1-1-2([4])": q_ugly,
        "Ugly Star: [[1^3],[2,1]^3]": q_star_ugly,
    },
    label="excess",
    node_size=330,
    title="Gaiotto-Witten Ugly Quivers (e = -1 Free Hypers)",
)
match_star_ugly  # noqa: B018

# %% [markdown]
# ## 6. Character Expansions and Highest Weight Generating Functions
#
# Once `identify_algebra` determines $\mathbf{z} \mapsto \mathbf{y}$,
# `match.rewrite()` substitutes $\mathbf{z}(\mathbf{y})$ into the series and
# `match.decompose()` expands each $t^k$ term in $\mathfrak{g}_F$ characters.
# We introduce Dynkin-label fugacities
# $\boldsymbol{\mu} = (\mu_1, \dots, \mu_r)$ so that `match.to_hwg()` collects
# the multiplicities $c_{k,\Lambda}$ into an HWG satisfying
# $$
# \mathcal{H}(t; \mathbf{y}) = \sum_{k \ge 0} \left(
# \sum_{\Lambda} c_{k,\Lambda}\,\chi_\Lambda^{\mathfrak{g}_F}(\mathbf{y})
# \right) t^k
# \quad \Longleftrightarrow \quad
# \operatorname{HWG}(t; \boldsymbol{\mu}) = \sum_{k \ge 0} \left(
# \sum_{\Lambda} c_{k,\Lambda} \prod_{i=1}^r \mu_i^{\lambda_i}
# \right) t^k \, .
# \tag{4}
# $$
#
# For $\overline{\mathcal{O}}_{\text{min}}(D_4)$ on $D_4^{(1)}$, (4) gives
# $\operatorname{HWG}(t; \boldsymbol{\mu}) = \operatorname{PE}[\mu_2 t] =
# (1 - \mu_2 t)^{-1}$. Both `hwg_to_hs` and `.to_hs(...)` recover the character
# series $\mathcal{H}(t; \mathbf{y})$ from (4).

# %%
hs_d4_y = match_d4.rewrite()
dec_d4 = match_d4.decompose()
hwg_d4 = match_d4.to_hwg()
hs_d4_rec = mqtools.hwg_to_hs(
    "1 / (1 - m1_2*t)",
    "D4",
    hw_fugacities="m",
    fugacities=hs_d4_y.fugacities,
    order=2,
)

print("D4 character series :", dec_d4)
print("D4 LaTeX series     :", dec_d4.to_latex())
print("D4 HWG (order 2)    :", hwg_d4, "| PL(HWG) =", hwg_d4.pl())
print(
    "HWG -> HS round-trip:",
    hs_d4_rec == hs_d4_y,
    "|",
    hwg_d4.to_hs(fugacities=hs_d4_y.fugacities, order=2) == hs_d4_y,
)
hwg_d4  # noqa: B018

# %% [markdown]
# ## 7. Reductive $\mathfrak{a}_2 \oplus \mathfrak{u}(1)$ Characters and HWGs
#
# Abelian factors require an orthogonal charge basis. Whenever $\mathfrak{g}_F$
# contains $\mathfrak{u}(1)$ summands, `identify_algebra` orthogonalizes their
# fugacities against charged states at higher order in $t$ so that each charge
# is integer-quantized. Each multiplet of
# $\mathfrak{a}_2 \oplus \mathfrak{u}(1)$ on
# $\mathrm{U}(1) - \mathrm{U}(2) - \mathrm{U}(3) - [\mathrm{U}(6)]$ then
# carries weight labels `((\lambda_1, \lambda_2), (q,))`.

# %%
decomp_comp = match_comp.decompose(hs_comp, as_list=True)
dec_comp_sr = match_comp.decompose()
hwg_comp = match_comp.to_hwg()
comp_rt_ok = hwg_comp.to_hs(
    fugacities=match_comp.target_fugacities, order=2
) == match_comp.rewrite(hs_comp)

print("A2 + U1 character series :", dec_comp_sr)
print("A2 + U1 at t^1           :", decomp_comp[1])
print(
    f"A2 + U1 at t^2 (dim {decomp_comp[2].total_dimension}): {decomp_comp[2]}"
)
print("A2 + U1 HWG PL           :", hwg_comp.pl(), "| to_hs match:", comp_rt_ok)
decomp_comp_t2 = decomp_comp[2]
decomp_comp_t2  # noqa: B018

# %% [markdown]
# ## 8. Multi-$\mathfrak{u}(1)$ Coulomb Branches and Higgs-Branch HWGs
#
# We apply the same character expansion when several $\mathfrak{u}(1)$ factors
# appear or when we analyze the Higgs branch. Consider first the Coulomb branch
# of $1 - 2([3]) - 1([1])$. Its two unbalanced gauge nodes leave
# $\mathfrak{g}_F = \mathfrak{a}_1 \oplus \mathfrak{u}(1)^2$. Higgs-branch
# Hilbert series computed from the Molien--Weyl integral follow (4) in the same
# way. The abelian quiver $[3] - 1 - [1]$, in particular, realizes
# $\overline{\mathcal{O}}_{\text{min}}(\mathfrak{a}_3)$ with
# $\operatorname{PL}(\operatorname{HWG}) = \mu_1 \mu_3 t$. By contrast,
# $\mathrm{U}(2)$ SQCD with four flavors ($[4] - 2$) gives the orbit closure
# $\overline{\mathcal{O}}_{[2,2]}(\mathfrak{a}_3)$, whose plethystic logarithm
# acquires a second generator $\mu_2^2 t^2$ at order $t^2$. Let us compute the
# flavor symmetries and HWGs of all three quivers below.

# %%
q_multi_u1 = mqtools.Quiver("1 - 2([3]) - 1([1])")
match_multi_u1 = q_multi_u1.coulomb_hs(order=2, refined=True).identify_algebra()
hwg_multi_u1 = match_multi_u1.to_hwg()

q_hb = mqtools.Quiver("[3] - 1 - [1]")
match_hb = q_hb.higgs_hs(order=3, refined=True).identify_algebra()
hwg_hb = match_hb.to_hwg()

q_hb_u2 = mqtools.Quiver("[4] - 2")
match_hb_u2 = q_hb_u2.higgs_hs(order=2, refined=True).identify_algebra()
hwg_hb_u2 = match_hb_u2.to_hwg()

print(f"CB 1-2([3])-1([1]) -> {match_multi_u1.algebra} | HWG = {hwg_multi_u1}")
print(f"HB [3]-1-[1]       -> {match_hb.algebra:12s} | PL(HWG) = {hwg_hb.pl()}")
print(
    f"HB [4]-2           -> {match_hb_u2.algebra:12s} "
    f"| PL(HWG) = {hwg_hb_u2.pl()}"
)

mqtools.plot_quivers(
    {
        "CB: 1-2([3])-1([1]) -> A1+U1^2": q_multi_u1,
        "HB: [3]-1-[1] -> A3 min.": q_hb,
        "HB: [4]-2 -> A3 [2,2]": q_hb_u2,
    },
    label="algebra",
    node_size=420,
    title="Multi-U(1) Coulomb and Higgs Branch Benchmarks",
)
hwg_hb_u2  # noqa: B018

# %% [markdown]
# ## 9. Manifest and Enhanced Symmetries on Wreathed $E_6^{(1)}$
#
# Wreathing a quiver $Q$ by a diagram subgroup
# $\Gamma \subseteq \operatorname{Aut}(Q)$ folds its gauge nodes into
# $k \le \operatorname{rank}(\mathfrak{g}_F^\Gamma)$ orbits (`arXiv:2005.05273`,
# `arXiv:2609.20917`). These $k$ orbit fugacities span only a manifest
# subalgebra $\mathfrak{h}_{\text{manifest}} \subseteq \mathfrak{g}_F^\Gamma$.
# On $E_6^{(1)}$ with $\operatorname{Aut}(E_6^{(1)}) \cong S_3$, Depth 3
# recovers both $\mathfrak{g}_F^\Gamma$ and $\mathfrak{h}_{\text{manifest}}$ as
# $$
# E_6^{(1)}:\quad \mathfrak{e}_6 \xrightarrow{\Gamma \subseteq S_3}
# \begin{cases}
# \mathfrak{e}_6 \ (\mathfrak{h}_{\text{manifest}} = \mathfrak{e}_6),
#   & \Gamma = 1, \\
# \mathfrak{f}_4 \ (\mathfrak{h}_{\text{manifest}} = \mathfrak{f}_4),
#   & \Gamma = \mathbb{Z}_2, \\
# \mathfrak{d}_4 \oplus \mathfrak{u}(1)^2
#   \ (\mathfrak{h}_{\text{manifest}} = \mathfrak{a}_2),
#   & \Gamma = \mathbb{Z}_3, \\
# \mathfrak{d}_4 \ (\mathfrak{h}_{\text{manifest}} = \mathfrak{a}_2),
#   & \Gamma = S_3
# \end{cases} \, .
# \tag{5}
# $$

# %%
q_e6 = mqtools.affine_dynkin_quiver("E6")
for grp_name in ("1", "Z2", "Z3", "S3"):
    hs_w_e6 = q_e6.wreathed_hs(
        grp_name, branch="coulomb", order=1, refined=True
    )
    m_w_e6 = hs_w_e6.identify_algebra(depth=3)
    print(
        f"E6^(1) [{grp_name:2s}]: dim(t^1)={hs_w_e6.unrefine()[1]:2d} -> "
        f"algebra={m_w_e6.algebra:14s} "
        f"(manifest={m_w_e6.manifest_algebra:2s}) | HWG={m_w_e6.to_hwg()}"
    )

q_e6.plot(
    label="index",
    title="Affine E6^(1) Wreathed by 1, Z2, Z3, and S3",
    figsize=(5.4, 3.6),
    node_size=380,
    font_size=8,
)
m_w_e6  # noqa: B018

# %% [markdown]
# ## 10. Wreathing $D_5^{(1)}$ by Subgroups of $D_4$
#
# Let us next consider $D_5^{(1)}$, whose dihedral automorphism group
# $\operatorname{Aut}(D_5^{(1)}) \cong D_4$ contains $10$ subgroups in $8$
# conjugacy classes (`arXiv:2609.20917`, Section 3.7). Fork reflections act
# differently from stem reflections that bisect the central
# $\mathrm{U}(2) - \mathrm{U}(2)$ edge. Consequently, the wreathed
# Coulomb-branch symmetry depends on the conjugacy class of
# $\Gamma \subseteq D_4$ according to
# $$
# D_5^{(1)}:\quad \mathfrak{d}_5 \xrightarrow{\Gamma \subseteq D_4}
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
#   & \Gamma = D_4
# \end{cases} \, .
# \tag{6}
# $$
# Here, $\mathfrak{h}$ denotes the manifest subalgebra refined after folding.

# %%
q_d5 = mqtools.affine_dynkin_quiver("D5")
d5_subgroups = q_d5.get_subgroups()
d5_reps = [
    (0, "1"),
    (1, "Z2 (fork)"),
    (2, "double_transposition"),
    (3, "stem_reflection"),
    (6, "Z2 x Z2 (fork)"),
    (7, "Z4"),
    (8, "Z2 x Z2 (DT x stem)"),
    (9, "D4"),
]
for sg_idx, label in d5_reps:
    hs_w_d5 = q_d5.wreathed_hs(
        d5_subgroups[sg_idx], branch="coulomb", order=1, refined=True
    )
    m_w_d5 = hs_w_d5.identify_algebra(depth=3)
    print(
        f"D5^(1) [{label:20s}]: dim(t^1)={hs_w_d5.unrefine()[1]:2d} -> "
        f"{m_w_d5.algebra:22s} (manifest={m_w_d5.manifest_algebra})"
    )

q_d5.plot(
    label="index",
    title="Affine D5^(1) Wreathed Across 8 D4 Subgroup Classes",
    figsize=(5.4, 3.4),
    node_size=400,
    font_size=8,
)
d5_subgroups  # noqa: B018

# %% [markdown]
# ## 11. $\mathbb{Z}_2$-Graded Symmetries of Orthosymplectic Quivers
#
# An orthosymplectic quiver without unitary nodes carries at most a
# $\mathbb{Z}_2$ fugacity $w$ ($w^2 = 1$), which induces an involution
# $\theta \in \operatorname{Aut}(\mathfrak{g}_F)$ (`arXiv:2007.04667`). Under
# `double_charge=True`, the spin-$1$ coefficient reads $c_2(w) = d_+ + d_- w$
# and splits $\mathfrak{g}_F = \mathfrak{g}_+ \oplus \mathfrak{g}_-$. Matching
# $(d_+, d_-)$ against $(\dim \mathfrak{g}_+, \dim \mathfrak{g}_-)$ on the
# $11$-node orthosymplectic star quiver for
# $\overline{\mathcal{O}}_{\text{min}}(E_7)$ before and after $\mathbb{Z}_2$
# wreathing (`arXiv:2609.20917`, Section 3.9.3) gives
# $$
# E_7^{\text{OS}}:\quad \begin{cases}
# c_2(w) = 69 + 64 w \implies \mathfrak{g}_F = \mathfrak{e}_7,\
#   \mathfrak{g}_+ = \mathfrak{a}_1 \oplus \mathfrak{d}_6, & \Gamma = 1, \\
# c_2(w) = 39 + 40 w \implies \mathfrak{g}_F^{\mathbb{Z}_2} =
#   \mathfrak{e}_6 \oplus \mathfrak{u}(1),\
#   \mathfrak{g}_+ = \mathfrak{a}_1 \oplus \mathfrak{a}_5
#   \oplus \mathfrak{u}(1), & \Gamma = \mathbb{Z}_2
# \end{cases} \, .
# \tag{7}
# $$
#
# We enable this involution match by passing `orthosymplectic=True` to
# `identify_algebra`.

# %%
q_e7_os = mqtools.Quiver.star(
    "SO(6)",
    [
        ["USp(4)", "SO(4)", "USp(2)", "SO(2)"],
        ["USp(4)", "SO(4)", "USp(2)", "SO(2)"],
        ["USp(2)", "SO(2)"],
    ],
)
for grp_name in ("1", "Z2"):
    hs_e7_os = q_e7_os.wreathed_hs(
        grp_name, branch="coulomb", order=2, refined="w", double_charge=True
    )
    m_e7_os = hs_e7_os.identify_algebra(orthosymplectic=True)
    print(
        f"E7^OS [{grp_name:2s}]: HS[t^2]={hs_e7_os[2]} "
        f"(d+={m_e7_os['d_plus']}, d-={m_e7_os['d_minus']}) -> "
        f"{m_e7_os.algebra} (Z2-even={m_e7_os.manifest_algebra})"
    )

q_e7_os.plot(
    label="algebra",
    title="11-Node Orthosymplectic E7 Star (Z2 Parity Fugacity w)",
    figsize=(6.2, 4.4),
    node_size=290,
    font_size=7,
)
m_e7_os  # noqa: B018

# %% [markdown]
# ## 12. Hybrid $(\mathbf{x}, w)$ Disambiguation on Wreathed Quivers
#
# Whenever two candidate Lie algebras admit $\mathbb{Z}_2$ involutions with the
# same $(d_+, d_-)$ split, grading by $w$ alone leaves the global symmetry
# ambiguous. A sharp example is $\mathbb{Z}_2$-wreathed Theory 4
# ($A_2^{\mathfrak{so}(8)}([3^2, 1^2], [3^2, 1^2])$) in Section 6 of
# [arXiv:2504.03830](https://arxiv.org/abs/2504.03830), where (6.2) gives
# $(d_+, d_-) = (5, 6)$ at `refined="w"` and therefore matches both
# $\mathfrak{a}_1 \oplus \mathfrak{a}_2$ (`"A1 + A2"`) and
# $\mathfrak{b}_2 \oplus \mathfrak{u}(1)$ (`"B2 + U1"`). Passing
# `method="hall_littlewood"` with `refined=True` breaks this tie. With the
# folded $\mathrm{SO}(2) - \mathrm{USp}(4)$ tail fugacities
# $\mathbf{x} = (x_{1,1}, x_{1,2})$ kept active, the spin-$1$ hybrid character
# $\chi_+(\mathbf{x}) + w\,\chi_-(\mathbf{x})$ reads
# $$
# c_1(\mathbf{x}, w)
# = \left(x_{1,1}^2 x_{1,2}^2 + 3 + x_{1,1}^{-2} x_{1,2}^{-2}\right)
# + w\!\left(x_{1,1}^2 + x_{1,2}^2 + 2 + x_{1,1}^{-2} + x_{1,2}^{-2}\right)
# \, , \tag{8}
# $$
# so `identify_algebra()` checks the Cartan weights against each involution and
# selects $\mathfrak{g}_F = \mathfrak{a}_1 \oplus \mathfrak{a}_2$
# (`"A1 + A2"`) in under $0.1\,\mathrm{s}$.
#
# We compare the $w$-only and hybrid $(\mathbf{x}, w)$ candidate lists below;
# Tutorial 21 develops the full Hall--Littlewood formalism for $T_\rho[G]$
# tails.

# %%
q_th4_os = mqtools.Quiver(
    "0:SO(2)-1:USp(4)-2:SO(8)-3:USp(4)-4:SO(2), 2:SO(8)-5:USp(6)@asym"
)
hs_th4_w = q_th4_os.wreathed_hs(
    order=1, refined="w", method="hall_littlewood"
)
hs_th4_hyb = q_th4_os.wreathed_hs(
    order=1, refined=True, method="hall_littlewood"
)
cands_th4_w = [
    c["algebra"] for c in hs_th4_w.identify_algebra()["candidates"]
]
m_th4_hyb = hs_th4_hyb.identify_algebra()
cands_th4_hyb = [c["algebra"] for c in m_th4_hyb["candidates"]]

print(f"Theory 4 (w-only) candidates : {cands_th4_w}")
print(
    f"Theory 4 hybrid (x, w)       : {m_th4_hyb.algebra} "
    f"(manifest = {m_th4_hyb.manifest_algebra}, candidates = {cands_th4_hyb})"
)
m_th4_hyb  # noqa: B018
