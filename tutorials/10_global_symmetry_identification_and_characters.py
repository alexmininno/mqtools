"""Tutorial 10: Global symmetry identification, characters, and HWGs."""

# %% [markdown]
# # Tutorial 10: Global Symmetry Identification, Characters, and HWGs
#
# In this tutorial, we determine infrared global symmetries and highest weight
# generating functions (HWGs) from refined Hilbert series. Let us consider a 3d
# $\mathcal{N}=4$ quiver gauge theory. Its Coulomb and Higgs branch chiral-ring
# operators fall into representations of the global symmetry algebra
# $\mathfrak{g}_F$, so introducing topological or flavor fugacities
# $\mathbf{z} = (z_1, \dots, z_r)$ writes each $t^k$ coefficient of the Hilbert
# series as a Laurent polynomial on the maximal torus of $G_F$. We match the
# spin-$1$ coefficient against adjoint characters. This fixes the fugacity map
# from $\mathbf{z}$ to fundamental-weight coordinates and allows us to read off
# the Weyl-character expansion at higher orders.
#
# ## 1. Weyl Characters and Composite Character Builders
#
# Let us introduce the fundamental-weight fugacities $y_i = e^{\omega_i}$ for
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
# coordinates $\mu_i$ with Freudenthal multiplicity
# $\operatorname{mult}_\Lambda(\mu)$, while
# $\langle \alpha, \alpha_i^\vee \rangle = (\mathbf{A}\mathbf{n}_\alpha)_i$
# gives the Dynkin labels of each root $\alpha \in \Delta$. The functions
# `irrep_character` and `adjoint_character` return single characters as
# symbolic `SeriesResult` objects. We also use `make_character` whenever we
# need weighted linear combinations of characters or lists of candidate
# algebras.
#
# Setting all fugacities to unity with `.unrefine()` checks the representation
# dimensions on $\mathfrak{a}_2$ and $\mathfrak{b}_2$.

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
# ## 2. Torus Monomial Maps and Highest-Weight Extraction
#
# For a weight matrix $M = \{\mathbf{m}^{(a)}\} \subset \mathbb{Z}^r$ with
# integer entries and torus fugacities $\mathbf{y} = (y_1, \dots, y_r)$,
# `star_product` maps row $a$ to the Laurent monomial
# $$
# (M \star \mathbf{y})_a = \prod_{i=1}^r y_i^{m_i^{(a)}} \, , \qquad
# a = 1, \dots, d \, .
# \tag{2}
# $$
# Conversely, `monomial_coefficient` extracts the integer coefficient of any
# weight vector. Any positive sum of Weyl characters can then be passed to
# `highest_weights_from`, which strips each irreducible summand in descending
# weight order and returns its highest-weight tuple together with the
# multiplicity.

# %%
a2_pos_roots = mqtools.parse_algebra("A2").get_positive_roots_dynkin()
root_monomials = mqtools.star_product(a2_pos_roots, "y")
hw_coeff = mqtools.monomial_coefficient(chi_a2_adj, "y", [1, 1])
zero_wt_coeff = mqtools.monomial_coefficient(chi_a2_adj, [0, 0])

print("A2 positive-root monomials :", root_monomials)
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
# ## 3. Automated Global Symmetry Identification at Depths 1 and 2
#
# We identify $\mathfrak{g}_F$ from the spin-$1$ term of the refined Hilbert
# series. This term at spin $1$ sits at $t^1$ (or at $t^2$ in doubled-exponent
# grading) and matches the adjoint character of $\mathfrak{g}_F$ after a
# monomial change of fugacities, namely
# $$
# \left.\mathcal{H}(t; \mathbf{z})\right|_{\text{spin } 1} =
# \chi_{\text{adj}}^{\mathfrak{g}_F}\!\left(\mathbf{y}(\mathbf{z})\right) \, ,
# \qquad y_i(\mathbf{z}) = \prod_{j=1}^r z_j^{M_{ij}} \, , \qquad
# M \in \operatorname{GL}(r, \mathbb{Q}) \, .
# \tag{3}
# $$
# In `mqtools`, `identify_algebra` tests candidate symmetries in four
# progressive depths. Depth 1 checks simple Lie algebras (both classical and
# exceptional) whose dimension and rank match the spin-$1$ polynomial, such as
# balanced affine $\hat{D}_4$ giving $\mathfrak{d}_4$. Depth 2, in turn,
# extends the search to semisimple and reductive direct sums, where passing
# the quiver through `nodes` bounds the flavor rank by the number of balanced
# and flavor nodes. On the unitary tail $1 - 2 - 3 - [6]$, Depth 2 finds
# $\mathfrak{a}_2 \oplus \mathfrak{u}(1)$ at leading order. Higher-order $t^k$
# coefficients are checked against expansions in Weyl characters with
# non-negative multiplicities using `character_decomposition` before the matrix
# $M$ is accepted.
#
# Let us compare `identify_algebra` on $\hat{D}_4$ and $1 - 2 - 3 - [6]$ and
# check the monomial map with `find_fugacity_mapping`.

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
# ## 4. Subalgebra Branching (Depth 3) and Unrefined Searches (Depth 4)
#
# Discrete gauging or diagram folding reduces the number of active fugacities.
# Whenever fewer than $\operatorname{rank}(\mathfrak{g}_F)$ independent
# fugacities survive in the refined series, Depth 3 searches up to $64$ maximal
# subalgebras of types $R$ and $S$ down to branching depth $5$.
# Unrefined series, however, carry no torus fugacities at all. In that $k = 0$
# regime (or under partial specializations with `unrefinement=True`), Depth 4
# partitions the spin-$1$ integer dimension into all admissible simple and
# abelian summands. We pass `return_all=True` below to list every reductive
# algebra compatible with spin-$1$ dimension $9$.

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
# ## 5. Gaiotto--Witten `"Ugly"` Quivers and Free-Hypermultiplet Stripping
#
# Let us now consider Gaiotto--Witten ugly quivers satisfying
# $\min_i e_i = -1$. Their $\Delta = 1/2$ monopole operators decouple in the
# infrared as $N_{\text{free}}/2$ free twisted hypermultiplets at degree
# $t^{1/2}$, or at $t^1$ when `double_charge=True`. Since quadratic symmetric
# products $\operatorname{Sym}^2(\chi_{\text{free}})$ sit at spin $1$ together
# with the conserved currents of $\mathfrak{g}_F$, passing the isolated
# spin-$1$ polynomial of $1 - 1 - 2 - [4]$ to `identify_algebra` misreads
# $\mathfrak{a}_1 \oplus \mathfrak{u}(1)$ as
# $\mathfrak{d}_2 \oplus \mathfrak{u}(1)$ of dimension $7$. Running the
# symmetry search on the full `SeriesResult` instead strips the plethystic
# prefactor of the free hypermultiplets before matching spin $1$, so that the
# series factorizes as
# $$
# \mathcal{H}_{\text{ugly}}(t; \mathbf{z}) =
# \operatorname{PE}\!\left[\chi_{\text{free}}(\mathbf{z})\,
# t^{\text{half\_deg}}\right]
# \cdot \mathcal{H}_{\text{int}}(t; \mathbf{z}) \, , \qquad
# \operatorname{HWG}_{\text{ugly}}(t; \boldsymbol{\mu}) =
# \operatorname{PE}\!\left[N_{\text{free}}\,t^{\text{half\_deg}}\right]
# \cdot \operatorname{HWG}_{\text{int}}(t; \boldsymbol{\mu}) \, ,
# \tag{4}
# $$
# where $\mathcal{H}_{\text{int}}$ and $\operatorname{HWG}_{\text{int}}$ denote
# the interacting factors. Here, $N_{\text{free}}$ counts the decoupled
# half-hypermultiplets removed at $t^{\text{half\_deg}}$.
#
# We can silence ugly-quiver warnings during batch scans either with
# `warn=False` or inside `mqtools.mute_warnings()`.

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
# ## 6. Root-Space Rewriting, Character Series, and HWG Inversion on $D_4$
#
# Once `identify_algebra` fixes $\mathbf{z} \mapsto \mathbf{y}$,
# `match.rewrite()` converts $\mathcal{H}(t; \mathbf{z})$ to
# fundamental-weight coordinates $\mathbf{y}$ while `match.decompose()` expands
# each $t^k$ term in $\mathfrak{g}_F$ characters. From that expansion,
# `match.to_hwg()` collects the highest-weight multiplicities $c_{k,\Lambda}$
# into an HWG in fugacities $\boldsymbol{\mu} = (\mu_1, \dots, \mu_r)$ as
# follows:
# $$
# \mathcal{H}(t; \mathbf{y}) = \sum_{k \ge 0} \left(
# \sum_{\Lambda} c_{k,\Lambda}\,\chi_\Lambda^{\mathfrak{g}_F}(\mathbf{y})
# \right) t^k
# \quad \Longleftrightarrow \quad
# \operatorname{HWG}(t; \boldsymbol{\mu}) = \sum_{k \ge 0} \left(
# \sum_{\Lambda} c_{k,\Lambda} \prod_{i=1}^r \mu_i^{\lambda_i}
# \right) t^k \, .
# \tag{5}
# $$
# For the closure of the minimal nilpotent orbit
# $\overline{\mathcal{O}}_{\text{min}}(D_4)$, `(5)` reduces to a single
# generator, $\operatorname{HWG}(t; \boldsymbol{\mu}) =$
# $\operatorname{PE}[\mu_2 t] = (1 - \mu_2 t)^{-1}$.
#
# We invert `(5)` back into the character series $\mathcal{H}(t; \mathbf{y})$
# using `hwg_to_hs` and `SeriesResult.to_hs`.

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
# ## 7. Composite $\mathfrak{a}_2 \oplus \mathfrak{u}(1)$ Characters and HWGs
#
# Abelian summands require an orthogonal basis of charges. Whenever
# $\mathfrak{g}_F$ contains $\mathfrak{u}(1)$ factors, `identify_algebra`
# orthogonalizes their torus fugacities against all charged operators at $t^1$
# and $t^2$ so that each abelian generator is traceless and integer-quantized.
# On $1 - 2 - 3 - [6]$ with
# $\mathfrak{g}_F = \mathfrak{a}_2 \oplus \mathfrak{u}(1)$, every `RepSum`
# entry carries a nested `((\lambda_1, \lambda_2), (q,))` weight tuple.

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
# ## 8. Multi-$\mathfrak{u}(1)$ Coulomb Branches and Higgs Branch Flavor HWGs
#
# We apply the same methods to multi-$\mathfrak{u}(1)$ Coulomb and Higgs
# branches. The unbalanced quiver $1 - 2([3]) - 1([1])$ of unitary nodes has
# two independent $\mathfrak{u}(1)$ combinations, giving
# $\mathfrak{g}_F = \mathfrak{a}_1 \oplus \mathfrak{u}(1)^2$ on its Coulomb
# branch. Molien--Weyl Higgs branch series, i.e., invariants integrated over
# the compact gauge group, follow the same character decomposition. The abelian
# quiver $[3] - 1 - [1]$, in particular, realizes the closure of the minimal
# nilpotent orbit $\overline{\mathcal{O}}_{\text{min}}(\mathfrak{a}_3)$ with
# $\operatorname{PL}(\operatorname{HWG}) = \mu_1 \mu_3 t$, whereas
# $\mathrm{U}(2)$ SQCD $[4] - 2$ gives
# $\overline{\mathcal{O}}_{[2,2]}(\mathfrak{a}_3)$. Its plethystic logarithm
# acquires a second generator $\mu_2^2 t^2$ at degree $t^2$.
#
# Let us compute the global symmetries and HWGs of all three benchmarks below.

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
# ## 9. Enhanced vs. Manifest Symmetries on Wreathed $\hat{E}_6$ Quivers
#
# Gauging a leg-permutation subgroup $\Gamma \subseteq \operatorname{Aut}(Q)$
# on a star-shaped quiver $Q$ folds its balanced nodes into
# $k \le \operatorname{rank}(\mathfrak{g}_F^\Gamma)$ orbits, leaving only $k$
# independent topological fugacities. Those $k$ fugacities refine a manifest
# subalgebra $\mathfrak{h}_{\text{manifest}} \subseteq \mathfrak{g}_F^\Gamma$.
# For affine $\hat{E}_6$ wreathed by $\Gamma \subseteq S_3$, Depth 3 recovers
# both the enhanced symmetry and $\mathfrak{h}_{\text{manifest}}$ as
# $$
# \hat{E}_6:\quad \mathfrak{e}_6 \xrightarrow{\Gamma \subseteq S_3}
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
# \tag{6}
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
# ## 10. Wreathing Over the $D_4$ Subgroup Lattice of $\hat{D}_5$
#
# Let us next consider the affine $\hat{D}_5$ quiver. Its dihedral diagram
# automorphism group $\operatorname{Aut}(\hat{D}_5) \cong D_4$ contains $10$
# subgroups divided into $8$ conjugacy classes. Since reflection subgroups
# acting on the two spinor forks identify balanced nodes differently from stem
# involutions or cyclic $\mathbb{Z}_4$ permutations, the wreathed Coulomb
# branch symmetry depends on the conjugacy class of $\Gamma \subseteq D_4$ as
# $$
# \hat{D}_5:\quad \mathfrak{d}_5 \xrightarrow{\Gamma \subseteq D_4}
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
# \tag{7}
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
# ## 11. $\mathbb{Z}_2$-Graded Involution Matching on Orthosymplectic Quivers
#
# Finally, an orthosymplectic magnetic quiver carries a discrete
# $\mathbb{Z}_2^{[0]}$ parity fugacity $w$ ($w^2 = 1$) in the topological
# sector, which grades the spin-$1$ coefficient as $c_2(w) = d_+ + d_- w$ when
# `double_charge=True`. An involution
# $\theta \in \operatorname{Aut}(\mathfrak{g}_F)$ splits $\mathfrak{g}_F$ into
# $\mathfrak{g}_+ \oplus \mathfrak{g}_-$. Matching $(d_+, d_-)$ against
# $(\dim \mathfrak{g}_+, \dim \mathfrak{g}_-)$ on the $11$-node orthosymplectic
# $E_7$ star quiver before and after $\mathbb{Z}_2$ leg wreathing gives
# $$
# E_7^{\text{OS}}:\quad \begin{cases}
# c_2(w) = 69 + 64 w \implies \mathfrak{g}_F = \mathfrak{e}_7,\
#   \mathfrak{g}_+ = \mathfrak{a}_1 \oplus \mathfrak{d}_6, & \Gamma = 1, \\
# c_2(w) = 39 + 40 w \implies \mathfrak{g}_F^{\mathbb{Z}_2} =
#   \mathfrak{e}_6 \oplus \mathfrak{u}(1),\
#   \mathfrak{g}_+ = \mathfrak{a}_1 \oplus \mathfrak{a}_5
#   \oplus \mathfrak{u}(1), & \Gamma = \mathbb{Z}_2
# \end{cases} \, .
# \tag{8}
# $$
#
# We enable this $\mathbb{Z}_2$-graded search over involutions by passing
# `orthosymplectic=True` to `identify_algebra`.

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
        grp_name, branch="coulomb", order=2, refined=True, double_charge=True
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
