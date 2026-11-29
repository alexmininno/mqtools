"""Tutorial 10: Global symmetry identification, characters, and HWGs."""

# %% [markdown]
# # Tutorial 10: Global Symmetry Identification, Characters, and HWGs
#
# Chiral-ring operators parametrizing the Coulomb and Higgs branches of 3d
# $\mathcal{N}=4$ quiver gauge theories assemble into irreducible
# representations of the infrared global symmetry algebra $\mathfrak{g}_F$. When
# a Hilbert series is refined by topological fugacities $\mathbf{z} = (z_1,
# \dots, z_r)$ on the Coulomb branch or flavor fugacities on the Higgs branch,
# each graded coefficient at $R$-charge $t^k$ forms a Laurent polynomial over
# the maximal torus $T \subset G_F$.
#
# ## 1. Weyl Characters and Composite Character Builders
#
# In the fundamental-weight fugacity basis $y_i = e^{\omega_i}$, the character
# $\chi_\Lambda(\mathbf{y})$ of an irreducible representation $R_\Lambda$ with
# highest weight $\Lambda = (\lambda_1, \dots, \lambda_r)$ and the adjoint
# character $\chi_{\text{adj}}(\mathbf{y})$ take the form
# $$
# \chi_\Lambda(\mathbf{y}) = \sum_{\mu \in \Omega(\Lambda)}
# \operatorname{mult}_\Lambda(\mu) \prod_{i=1}^r y_i^{\mu_i} \, , \qquad
# \chi_{\text{adj}}(\mathbf{y}) = r + \sum_{\alpha \in \Delta}
# \prod_{i=1}^r y_i^{\langle \alpha, \alpha_i^\vee \rangle} \, ,
# \tag{1}
# $$
# where $\Omega(\Lambda)$ denotes the weight system of $R_\Lambda$ in integer
# Dynkin coordinates $\mu_i$, $\operatorname{mult}_\Lambda(\mu)$ is the
# Freudenthal multiplicity, and $\langle \alpha, \alpha_i^\vee \rangle =
# (\mathbf{A}\mathbf{n}_\alpha)_i$ are the Dynkin labels of each root
# $\alpha \in \Delta$. `irrep_character`, `adjoint_character`, and
# `make_character` evaluate single, linear-combination, and candidate-list
# characters as symbolic `SeriesResult` objects.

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
# Given an integer matrix of weight or root vectors $M = \{\mathbf{m}^{(a)}\}
# \subset \mathbb{Z}^r$ and a fugacity tuple $\mathbf{y} = (y_1, \dots, y_r)$,
# `star_product` maps each row to its torus Laurent monomial
# $$
# (M \star \mathbf{y})_a = \prod_{i=1}^r y_i^{m_i^{(a)}} \, , \qquad
# a = 1, \dots, d \, .
# \tag{2}
# $$
# Conversely, `monomial_coefficient` reads off individual weight multiplicities
# (such as the Cartan rank at $\mathbf{0}$), and `highest_weights_from` peels
# dominant highest-weight tuples off any multi-representation character
# polynomial.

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
# Recovering $\mathfrak{g}_F$ from a refined Hilbert series requires matching
# the spin-$1$ coefficient ($t^1$ for `double_charge=False`, $t^2$ for
# `double_charge=True`) to an adjoint character via an invertible monomial map
# $$
# \left.\mathcal{H}(t; \mathbf{z})\right|_{\text{spin } 1} =
# \chi_{\text{adj}}^{\mathfrak{g}_F}\!\left(\mathbf{y}(\mathbf{z})\right) \, ,
# \qquad y_i(\mathbf{z}) = \prod_{j=1}^r z_j^{M_{ij}} \, , \qquad
# M \in \operatorname{GL}(r, \mathbb{Q}) \, .
# \tag{3}
# $$
# `identify_algebra` tests candidate symmetries across four depths: Depth 1
# tests single simple Lie algebras matching the spin-$1$ dimension and rank
# (such as balanced $\hat{D}_4 \to \mathfrak{d}_4$), while Depth 2 tests
# semisimple and reductive direct sums matching dimension and rank (such as
# disconnected balanced subgraphs plus overbalanced $\mathfrak{u}(1)$ nodes in
# `1 - 2 - 3([6])` $\to \mathfrak{a}_2 \oplus \mathfrak{u}(1)$, using `nodes`
# to bound the maximal flavor rank), validating higher-order $t^k$ coefficients
# via `character_decomposition`.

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
# When diagram folding or discrete gauging leaves fewer active fugacities than
# $\operatorname{rank}(\mathfrak{g}_F)$, Depth 3 runs a bounded breadth-first
# search ($\le 64$ visited subalgebra nodes, depth $\le 5$) over maximal
# regular and special embeddings. When fugacities are specialized or unrefined
# ($k < \operatorname{rank}(\mathfrak{g}_F)$ or $k = 0$), Depth 4 searches
# partial fugacity specializations and reductive dimension partitions
# (`unrefinement=True`, `return_all=True`).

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
# In a Gaiotto--Witten `"Ugly"` quiver ($\min_i e_i = -1$), monopole operators
# of dimension $\Delta = 1/2$ decouple as $N_{\text{free}}/2$ free twisted
# hypermultiplets at $t^{1/2}$ (`double_charge=False`) or $t^1$
# (`double_charge=True`). Because $\operatorname{Sym}^2(\chi_{\text{free}})$
# contaminates spin $1$, inspecting the isolated spin-$1$ polynomial misreads
# $\mathfrak{a}_1 \oplus \mathfrak{u}(1)$ on `1 - 1 - 2([4])` as $\mathfrak{d}_2
# \oplus \mathfrak{u}(1)$ ($\dim 7 = 4 + 3$). Calling `identify_algebra` on the
# full `SeriesResult` strips the free-hypermultiplet factor first according to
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
# while `warn=False` or `with mqtools.mute_warnings():` silences diagnostic
# `'Ugly'` `MqtoolsWarning` emissions during batch evaluations.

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
# Once `identify_algebra` determines $\mathbf{z} \mapsto \mathbf{y}$,
# `match.rewrite()` transforms $\mathcal{H}(t; \mathbf{z})$ into the
# fundamental-weight basis $\mathbf{y}$, `match.decompose()` expands each
# $t^k$ coefficient into $\mathfrak{g}_F$ characters, and `match.to_hwg()`
# packages the highest-weight multiplicities into a Highest Weight Generating
# function over fugacities $\boldsymbol{\mu} = (\mu_1, \dots, \mu_r)$:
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
# For $\overline{\mathcal{O}}_{\text{min}}(D_4)$, $\operatorname{HWG}(t;
# \boldsymbol{\mu}) = \operatorname{PE}[\mu_2 t] = (1 - \mu_2 t)^{-1}$, which
# `hwg_to_hs` and `SeriesResult.to_hs` invert back to $\mathcal{H}(t;
# \mathbf{y})$.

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
# When $\mathfrak{g}_F$ contains abelian $\mathfrak{u}(1)$ summands,
# `identify_algebra` orthogonalizes the $\mathfrak{u}(1)$ fugacities against
# charged operators at $t^1$ and $t^2$ so that the abelian generators are
# traceless and integer-quantized. On `1 - 2 - 3([6])` ($\mathfrak{g}_F =
# \mathfrak{a}_2 \oplus \mathfrak{u}(1)$), each `RepSum` entry is indexed by a
# nested `((lambda_1, lambda_2), (q,))` weight tuple.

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
# The same `identify_algebra().to_hwg()` pipeline applies both to Coulomb
# branches with multiple abelian factors (`1 - 2([3]) - 1([1])` $\to
# \mathfrak{a}_1 \oplus \mathfrak{u}(1)^2$) and to Molien--Weyl Higgs branch
# series refined by flavor fugacities: `[3] - 1 - [1]` realizes the minimal
# nilpotent orbit closure $\overline{\mathcal{O}}_{\text{min}}(\mathfrak{a}_3)$
# with $\operatorname{PL}(\operatorname{HWG}) = \mu_1 \mu_3 t$, while
# $\mathrm{U}(2)$ SQCD `[4] - 2` realizes $\overline{\mathcal{O}}_{[2,2]}
# (\mathfrak{a}_3)$ with $\operatorname{PL}(\operatorname{HWG}) = \mu_1 \mu_3 t
# + \mu_2^2 t^2$.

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
# Gauging a leg-permutation subgroup $\Gamma \subseteq \operatorname{Aut}(Q)$ of
# a star-shaped quiver $Q$ folds its balanced nodes into $k \le
# \operatorname{rank}(\mathfrak{g}_F^\Gamma)$ orbits, leaving $k$ independent
# topological fugacities that refine a manifest subalgebra
# $\mathfrak{h}_{\text{manifest}} \subseteq \mathfrak{g}_F^\Gamma$. On affine
# $\hat{E}_6$ across $\Gamma \subseteq S_3$, the enhanced and manifest algebras
# follow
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
# ## 10. Wreathing Across the $D_4$ Subgroup Lattice of $\hat{D}_5$
#
# The dihedral diagram symmetry $\operatorname{Aut}(\hat{D}_5) \cong D_4$ has
# $10$ subgroups in $8$ conjugacy classes, distinguishing single-fork
# reflections, double transpositions, stem reflections, Klein four-groups,
# $\mathbb{Z}_4$, and full $D_4$:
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
# On orthosymplectic magnetic quivers, the discrete $\mathbb{Z}_2^{[0]}$
# topological fugacity $w$ ($w^2 = 1$) grades the spin-$1$ coefficient
# $c_2(w) = d_+ + d_- w$ (`double_charge=True`) into the $\mathbb{Z}_2$-even
# fixed subalgebra $\mathfrak{g}_+$ and odd module $\mathfrak{g}_-$ of an
# involution $\theta \in \operatorname{Aut}(\mathfrak{g}_F)$:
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
