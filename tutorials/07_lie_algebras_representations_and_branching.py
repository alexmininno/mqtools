"""Tutorial 07: Lie algebras, representations, and branching rules."""

# %% [markdown]
# # Tutorial 07: Lie Algebras, Representations, and Branching Rules
#
# > **Execution Setup (`uv` Virtual Environment)**: To run this notebook in
# > JupyterLab, classic Jupyter Notebook, or an IDE (VS Code, Cursor,
# > Antigravity, PyCharm), select the **"Python 3 (mqtools)"** kernel or point
# > the notebook interpreter to `./.venv/bin/python` (register the kernel once
# > via `uv run python -m ipykernel install --user --name mqtools`, or launch
# > `uv run --with jupyterlab jupyter lab`; see `00_configure_mqtools.ipynb`).
# > To execute the companion script from the terminal, run:
# > ```bash
# > uv run python tutorials/07_lie_algebras_representations_and_branching.py
# > ```
#
# Semisimple and reductive Lie algebras govern the flavor symmetries, gauge
# groups, and operator multiplets of supersymmetric quantum field theories.
# When a gauge group higgses or a flavor symmetry fractures along a
# renormalization group flow, representations of the parent algebra
# $\mathfrak{g}$ decompose into direct sums of irreducible representations of a
# subalgebra $\mathfrak{h} \subset \mathfrak{g}$.
#
# In the Cartan--Weyl basis of a semisimple Lie algebra $\mathfrak{g}$ of rank
# $r$, the geometry of simple roots $\{\alpha_1, \dots, \alpha_r\}$ and
# fundamental weights $\{\omega_1, \dots, \omega_r\}$ is encoded by the Cartan
# matrix $A$, its inverse $A^{-1}$, and the symmetric quadratic form matrix $G$:
#
# $$\begin{equation}
# A_{ij} = \frac{2(\alpha_i, \alpha_j)}{(\alpha_j, \alpha_j)}, \qquad
# \omega_i = \sum_{j=1}^r (A^{-1})_{ij}\,\alpha_j, \qquad
# G_{ij} = (\omega_i, \omega_j) = (A^{-1})_{ik}\,\frac{(\alpha_k, \alpha_k)}{2}.
# \tag{1}
# \end{equation}$$
#
# Two numbering conventions for simple roots appear in the physics literature:
# the Bourbaki ordering (used by default throughout `mqtools`) and the Slansky
# ordering common in grand unified model building. They coincide on the
# classical series $\mathfrak{a}_n$, $\mathfrak{b}_n$, $\mathfrak{c}_n$,
# $\mathfrak{d}_n$, and on $\mathfrak{f}_4$, and differ by permutations of the
# Dynkin nodes in $\mathfrak{e}_6$, $\mathfrak{e}_7$, $\mathfrak{e}_8$, and
# $\mathfrak{g}_2$.

# %%
import mqtools


# 1. Canonicalizing Cartan labels, physics group names, and direct sums
assert mqtools.canonicalize_algebra("SU(5)") == "A4"
assert mqtools.canonicalize_algebra("SO(10)") == "D5"
assert mqtools.canonicalize_algebra("USp(6)") == "C3"
assert mqtools.canonicalize_algebra("SU(3) + SU(2) + U(1)") == "A2 + A1 + U1"

for label in ["A4", "D5", "E6", "E7", "E8", "A2 + A1 + U1"]:
    rk = mqtools.rank_of(label)
    dm = mqtools.dim_of(label)
    dm_alias = mqtools.dimension_of(label)
    print(
        f"{label:14s} -> rank = {rk:2d}, dim = {dm:3d} (alias: {dm_alias:3d})"
    )

# Candidate algebras matching a target adjoint dimension (e.g. from O(t^2))
candidates_78 = mqtools.find_lie_algebras_by_dimension(
    78, allow_combinations=False
)
print("Simple Lie algebras of dimension 78:", candidates_78)
assert "E6" in candidates_78 and "B6" in candidates_78 and "C6" in candidates_78

# %%
# 2. RootSpace geometry and Bourbaki vs. Slansky root-ordering conventions
e6 = mqtools.parse_algebra("E6")
assert isinstance(e6, mqtools.RootSpace)
print("E6 Cartan matrix (Bourbaki):\n", e6.cartan_matrix)
print("E6 Positive roots count:", len(e6.positive_roots))
print("E6 Orthogonal simple roots shape:", e6.orthogonal_simple_roots.shape)

# Convert E6 adjoint weight (0, 1, 0, 0, 0, 0) between Bourbaki and Slansky
w_bourbaki = (0, 1, 0, 0, 0, 0)
w_slansky = mqtools.dynkin_bourbaki_to_slansky("E6", w_bourbaki)
w_roundtrip = mqtools.dynkin_slansky_to_bourbaki("E6", w_slansky)
perm_e6 = mqtools.get_slansky_permutation("E6")
print(
    f"E6 78-plet weight: Bourbaki {w_bourbaki} -> "
    f"Slansky {w_slansky} (perm={perm_e6})"
)
assert w_roundtrip == w_bourbaki and w_slansky == (0, 0, 0, 0, 0, 1)

# Composite direct-sum conventions work for flat and nested weight tuples
w_comp_b = ((1, 0, 0, 0, 0, 0), (1,), (2,))
w_comp_s = mqtools.dynkin_bourbaki_to_slansky("E6 + A1 + U1", w_comp_b)
assert mqtools.dynkin_slansky_to_bourbaki("E6 + A1 + U1", w_comp_s) == w_comp_b

# %% [markdown]
# ## 2. Dynkin Diagrams, Extended (Affine) Diagrams, Kac Marks, and Root Systems
#
# In the Dynkin diagram of $\mathfrak{g}$, each simple root $\alpha_i$
# ($i = 1, \dots, r$) corresponds to a node, and distinct nodes $i \neq j$ are
# joined by $n_{ij} = A_{ij} A_{ji} \in \{0, 1, 2, 3\}$ laces. Whenever
# $\lvert A_{ij} \rvert \neq \lvert A_{ji} \rvert$, an arrow points from the
# longer root to the shorter root ($\lvert A_{ji} \rvert > \lvert A_{ij} \rvert$
# implies $(\alpha_i, \alpha_i) < (\alpha_j, \alpha_j)$, so the arrow points
# $j \to i$).
#
# Expanding the highest root $\theta \in \Delta^+$ in the simple-root basis
# defines the Kac marks $(a_1, \dots, a_r)$. Adjoining the affine simple root
# $\alpha_0 = -\theta$ with $a_0 = a_0^\vee = 1$ produces the $(r + 1) \times
# (r + 1)$ untwisted affine Cartan matrix $\tilde{A}$ of $\mathfrak{g}^{(1)}$,
# whose left and right integer nullvectors are the Kac marks $a_i$ and dual Kac
# comarks $a_i^\vee$:
#
# $$\begin{equation}
# \theta = \sum_{i=1}^r a_i\,\alpha_i, \qquad
# \alpha_0 = -\theta, \qquad
# \sum_{i=0}^r a_i\,\tilde{A}_{ij} = 0, \qquad
# \sum_{j=0}^r \tilde{A}_{ij}\,a_j^\vee = 0,
# \tag{2}
# \end{equation}$$
#
# summing to the Coxeter number $h = \sum_{i=0}^r a_i$ and dual Coxeter number
# $h^\vee = \sum_{i=0}^r a_i^\vee$.

# %%
# 1. All finite simple Lie algebra Dynkin diagrams with explicit node indices
#    (taking A5, B5, C5, D5 as rank-5 representatives of the classical series)
all_simple_families = ["A5", "B5", "C5", "D5", "E6", "E7", "E8", "F4", "G2"]

mqtools.plot_dynkins(
    all_simple_families,
    titles=all_simple_families,
    cols=3,
    show_indices=True,
    title="Finite Simple Lie Algebras (Bourbaki Node Indices)",
)

# %%
# 2. All untwisted affine Dynkin diagrams g^(1) with node indices and Kac marks
for alg in all_simple_families:
    rs_alg = mqtools.parse_algebra(alg)
    a_marks = mqtools.kac_marks(alg)
    a_comarks = mqtools.kac_marks(alg, dual=True)
    a_tilde = rs_alg.affine_cartan_matrix()
    h_num = mqtools.coxeter_number(alg)
    hv_num = mqtools.dual_coxeter_number(alg)
    assert sum(a_marks) == h_num and sum(a_comarks) == hv_num
    assert all(
        sum(a_marks[i] * int(a_tilde[i, j]) for i in range(len(a_marks))) == 0
        for j in range(len(a_marks))
    )
    assert all(
        sum(int(a_tilde[i, j]) * a_comarks[j] for j in range(len(a_comarks)))
        == 0
        for i in range(len(a_comarks))
    )
    print(
        f"{alg + '^(1)':7s}: h = {h_num:2d}, h^v = {hv_num:2d}, "
        f"marks = {a_marks}, comarks = {a_comarks}"
    )

affine_titles = [
    f"{g}^(1)  (h={mqtools.coxeter_number(g)}, "
    f"h^v={mqtools.dual_coxeter_number(g)})"
    for g in all_simple_families
]
mqtools.plot_dynkins(
    all_simple_families,
    titles=affine_titles,
    cols=3,
    affine=True,
    show_indices=True,
    marks=True,
    title="Untwisted Affine Dynkin Diagrams g^(1) (Indices Inside, Kac Marks)",
)

# %%
# 3. Bourbaki vs. Slansky numbering on E6, E7, E8, G2 and dual Kac comarks
diff_families = ["E6", "E7", "E8", "G2"]
bs_algebras = diff_families + diff_families
bs_titles = [f"{g}^(1) (Bourbaki)" for g in diff_families] + [
    f"{g}^(1) (Slansky)" for g in diff_families
]
mqtools.plot_dynkins(
    bs_algebras,
    titles=bs_titles,
    cols=4,
    affine=True,
    slansky=[False] * 4 + [True] * 4,
    show_indices=True,
    marks=True,
    title=(
        "Bourbaki vs. Slansky Root Numbering on E6^(1), E7^(1), E8^(1), G2^(1)"
    ),
)

non_simply_laced = ["B5", "C5", "F4", "G2"]
mqtools.plot_dynkins(
    non_simply_laced,
    titles=[f"{g}^(1) dual comarks a_i^v" for g in non_simply_laced],
    cols=4,
    affine=True,
    show_indices=True,
    marks="comarks",
    title="Dual Kac Comarks a_i^v on Non-Simply Laced Affine Algebras",
)

# %%
# 4. 2D Euclidean root systems and Steinberg Coxeter-plane projections
mqtools.plot_roots(
    "G2",
    show_fundamental_weights=True,
    title="G2 Root System, Fundamental Weights, and Weyl Chamber",
)
mqtools.plot_roots(
    "E8",
    show_simple=False,
    title="E8 Root System (240 Roots Projected onto the Coxeter Plane)",
)

# %% [markdown]
# ## 3. Irreducible Representations, Weyl Dimension, Casimir, and Reality
#
# Each finite-dimensional irreducible representation $R_\Lambda$ of
# $\mathfrak{g}$ is uniquely specified by a dominant integral highest weight
# $\Lambda = (\lambda_1, \dots, \lambda_r)$ with non-negative integer Dynkin
# labels $\lambda_i \in \mathbb{Z}_{\ge 0}$. Its dimension $\dim R_\Lambda$,
# quadratic Casimir eigenvalue $C_2(\Lambda)$, and Dynkin index $I(\Lambda)$
# follow from the Weyl vector $\rho = \sum_{i=1}^r \omega_i = (1, 1, \dots, 1)$:
#
# $$\begin{equation}
# \dim R_\Lambda = \prod_{\alpha \in \Delta^+}
# \frac{(\Lambda + \rho, \alpha)}{(\rho, \alpha)}, \qquad
# C_2(\Lambda) = \frac{1}{2}(\Lambda, \Lambda + 2\rho), \qquad
# I(\Lambda) = \frac{\dim R_\Lambda}{\dim \mathfrak{g}}\,C_2(\Lambda).
# \tag{3}
# \end{equation}$$
#
# Representations can be constructed from Dynkin weight tuples, physics
# dimension strings (`"27"`, `"27bar"`, `"10"`), or directly from a `RootSpace`
# or bound `HighestWeight`, and rendered as decorated Dynkin diagrams placing
# the Dynkin labels $\lambda_i$ outside the numbered nodes.

# %%
# Constructing representations via irrep(), Representation(), and RootSpace
rep_27 = mqtools.irrep("E6", "27")
rep_27_bar = e6.irrep("27bar")
rep_78 = mqtools.resolve_representation(
    "E6", mqtools.adjoint_highest_weight("E6")
)

print("E6 fundamental:", rep_27, "highest weight:", rep_27.highest_weight)
print(
    "E6 antifundamental:",
    rep_27_bar,
    "highest weight:",
    rep_27_bar.highest_weight,
)
print("E6 adjoint:", rep_78, "highest weight:", rep_78.highest_weight)

assert (
    rep_27.dimension
    == mqtools.weyl_dimension("E6", rep_27.highest_weight)
    == 27
)
assert rep_27.casimir == mqtools.casimir_invariant("E6", rep_27.highest_weight)
assert rep_27.index == mqtools.index_of("E6", rep_27.highest_weight)
assert (
    rep_27.is_complex
    == mqtools.is_complex_irrep("E6", rep_27.highest_weight)
    is True
)
assert (
    rep_78.is_real == mqtools.is_real_irrep("E6", rep_78.highest_weight) is True
)
assert (
    rep_27.conjugate == mqtools.get_conjugate_irrep("E6", rep_27) == rep_27_bar
)
assert rep_27.conjugate_weight == mqtools.get_conjugate_weight(
    "E6", rep_27.highest_weight
)

# Bound HighestWeight objects carry representation invariants directly
hw_56 = mqtools.find_highest_weights_by_dimension("E7", 56)[0]
assert isinstance(hw_56, mqtools.HighestWeight)
hw_56_name = mqtools.find_name_by_highest_weights("E7", hw_56)
print(
    f"E7 56-plet HighestWeight: {hw_56}, name={hw_56_name}, "
    f"dim={hw_56.dimension}, index={hw_56.index}, real={hw_56.is_real}"
)
assert hw_56.dimension == 56 and hw_56.is_real is True

# RepresentationList for multiple irreps of a common dimension
reps_d4_8 = mqtools.RepresentationList(
    [
        mqtools.irrep("D4", hw)
        for hw in mqtools.find_highest_weights_by_dimension("D4", 8)
    ]
)
print("SO(8) 8-dimensional triality triplet:", reps_d4_8)
assert len(reps_d4_8) == 3

# Decorated Dynkin diagrams showing highest-weight labels outside each node
mqtools.plot_dynkins(
    [rep_27, rep_27_bar, rep_78],
    titles=["E6: 27", "E6: 27bar (conjugate)", "E6: 78 (adjoint)"],
    cols=3,
    show_indices=True,
    highlight_nonzero=True,
    title="Decorated E6 Dynkin Diagrams for 27, 27bar, and 78",
)

# %% [markdown]
# ## 4. Weyl Orbits, Weight Multiplicities, and Freudenthal Recursion
#
# Acting with the Weyl group $W(\mathfrak{g})$ on a dominant weight $\mu$
# partitions the weight system $\Pi(\Lambda)$ of an irreducible representation
# $R_\Lambda$ into disjoint Weyl orbits $W \cdot \mu$. Within the dominant Weyl
# chamber, the multiplicity $m_\Lambda(\mu)$ of an interior weight $\mu$ is
# determined recursively from $m_\Lambda(\Lambda) = 1$ via Freudenthal's
# formula:
#
# $$\begin{equation}
# \bigl((\Lambda + \rho, \Lambda + \rho) - (\mu + \rho, \mu + \rho)\bigr)\,
# m_\Lambda(\mu) = 2 \sum_{\alpha \in \Delta^+} \sum_{k \ge 1}
# (\mu + k\alpha, \alpha)\, m_\Lambda(\mu + k\alpha).
# \tag{4}
# \end{equation}$$
#
# Summing $m_\Lambda(\mu)\,\lvert W \cdot \mu \rvert$ over all dominant weights
# $\mu$ reproduces $\dim R_\Lambda$.

# %%
g2 = mqtools.parse_algebra("G2")
g2_adj = g2.irrep((0, 1))  # 14-dimensional adjoint of G2

# Weyl orbit of the highest root (0, 1) (long roots) and (1, 0) (short roots)
long_root_orbit = mqtools.orbit("G2", (0, 1))
short_root_orbit = g2.orbit((1, 0))
min_nontrivial_orbit = mqtools.lowest_orbit("G2")
print(
    f"G2 long roots: {len(long_root_orbit)}, "
    f"short roots: {len(short_root_orbit)}, "
    f"minimal non-trivial orbit size: {len(min_nontrivial_orbit)}"
)
assert len(long_root_orbit) == mqtools.dim_orbit("G2", (0, 1)) == 6
assert len(short_root_orbit) == g2.dim_orbit((1, 0)) == 6

# Dominant weights and Freudenthal multiplicities of the 14-dim adjoint of G2
dom_weights = g2_adj.dominant_weights
print("G2 adjoint dominant weights:", dom_weights)
assert g2_adj.weight_multiplicity((0, 0)) == 2  # Cartan subalgebra has rank 2
assert sum(g2_adj.weights.values()) == 14
assert len(g2_adj.orthogonal_weights) == len(g2_adj.weights)

# Minimal non-trivial Weyl orbits for E7 (56) and E8 (240 roots in 248 adjoint)
assert len(mqtools.lowest_orbit("E7")) == 56
assert len(mqtools.lowest_orbit("E8")) == 240

# Plot the 14-dimensional G2 adjoint weight diagram (double ring at origin)
g2_adj.plot_weights(show_chamber=True)

# %% [markdown]
# ## 5. Tensor Products and Klimyk's Algorithm
#
# The tensor product of two irreducible representations
# $R_\Lambda \otimes R_{\Lambda'}$ decomposes into irreducible summands via the
# Racah--Speiser / Klimyk formula. Shifting every weight $\mu \in \Pi(\Lambda)$
# by $\Lambda' + \rho$ and reflecting into the dominant Weyl chamber by
# $w \in W(\mathfrak{g})$ gives
#
# $$\begin{equation}
# R_\Lambda \otimes R_{\Lambda'} = \sum_{\mu \in \Pi(\Lambda)}
# m_\Lambda(\mu)\,\det(w)\, R_{w(\mu + \Lambda' + \rho) - \rho},
# \tag{5}
# \end{equation}$$
#
# where terms stabilizing the boundary of the shifted Weyl chamber
# ($\mu + \Lambda' + \rho$ orthogonal to a root) vanish identically. In
# `mqtools`, tensor products can be evaluated with `decompose_product` or the
# multiplication operator `*` on `Representation`, `HighestWeight`, and `RepSum`
# objects—including multi-factor tensor chains and composite direct-sum algebras
# with $\mathfrak{u}(1)$ charges.

# %%
# SU(3) tensor products: 3 x 3bar = 1 + 8, and 3 x 3 x 3 = 1 + 8 + 8 + 10
su3_3 = mqtools.irrep("SU(3)", "3")
su3_3bar = su3_3.conjugate

prod_3_3bar = su3_3 * su3_3bar
prod_3_cubed = su3_3 * su3_3 * su3_3
print("SU(3) 3 x 3bar =", prod_3_3bar, "->", prod_3_3bar.names)
print("SU(3) 3 x 3 x 3 =", prod_3_cubed, "->", prod_3_cubed.names)
assert prod_3_3bar.dimension == 9 and prod_3_cubed.dimension == 27

# Exceptional E6 tensor product: 27 x 27 = 27bar + 351 + 351'
prod_27_27 = mqtools.decompose_product(rep_27, rep_27)
print("E6 27 x 27 =", prod_27_27)
print("E6 27 x 27 names:", prod_27_27.names)
assert prod_27_27.dimension == 27 * 27 == 729

# Tensor products on composite direct-sum algebras with U(1) charge addition
sm_alg = "SU(3) + SU(2) + U(1)"
q_doublet = mqtools.irrep(sm_alg, ((1, 0), (1,), (1,)))
q_bar = q_doublet.conjugate
sm_prod = q_doublet * q_bar
print("SU(3) + SU(2) + U(1) (3, 2)_{+1} x (3bar, 2)_{-1} =", sm_prod)
assert sm_prod.dimension == 6 * 6 == 36

# %% [markdown]
# ## 6. Maximal Regular, Special ($S$-), and Non-Semisimple Embeddings
#
# Maximal subalgebras $\mathfrak{h} \subset \mathfrak{g}$ fall into two classes
# in Dynkin's classification:
#
# 1. **Regular subalgebras (`type="R"`)**: root subsystems of $\mathfrak{g}$,
#    constructed via Borel--de Siebenthal theory by deleting a node with prime
#    Kac mark from the extended Dynkin diagram $\mathfrak{g}^{(1)}$ (semisimple
#    regular subalgebras of equal rank) or deleting a node from the ordinary
#    Dynkin diagram of $\mathfrak{g}$ while adjoining the orthogonal
#    $\mathfrak{u}(1)$ generator (non-semisimple regular subalgebras).
# 2. **Special $S$-subalgebras (`type="S"`)**: embeddings whose simple roots are
#    linear combinations of simple roots of $\mathfrak{g}$ that do not form a
#    closed sub-root system, classified into sporadic exceptional embeddings and
#    infinite classical tensor, symmetric, and alternating families.
#
# In both cases, a $r_{\mathfrak{h}} \times r_{\mathfrak{g}}$ integer projection
# matrix $P$ maps every weight vector $\mu_{\mathfrak{g}}$ of $\mathfrak{g}$ to
# a weight vector of $\mathfrak{h}$:
#
# $$\begin{equation}
# \mu_{\mathfrak{h}} = P\,\mu_{\mathfrak{g}}, \qquad
# \left. R_\Lambda \right|_{\mathfrak{h}} = \bigoplus_{\lambda}
# c_{\Lambda}^{\lambda}\, R_{\lambda}^{(\mathfrak{h})}.
# \tag{6}
# \end{equation}$$

# %%
# 1. Inspecting maximal regular and special subalgebras of E6
print("All maximal subalgebras of E6:", mqtools.get_subalgebras("E6"))
print(
    "Regular maximal subalgebras of E6:",
    mqtools.get_subalgebras("E6", include_types="R"),
)
print(
    "Special maximal subalgebras of E6:",
    mqtools.get_subalgebras("E6", include_types="S"),
)
print(
    "Non-semisimple regular subalgebras of E6:",
    mqtools.get_subalgebras("E6", include_types="non-semisimple"),
)

# Compare regular trinification (E6 -> A2+A2+A2) vs. special (E6 -> A2+G2, F4)
p_e6_trin_reg = mqtools.projection_matrix(
    "E6", "A2 + A2 + A2", embedding_type="R"
)
p_e6_a2g2_spec = mqtools.projection_matrix("E6", "A2 + G2", embedding_type="S")
print("E6 -> A2 + A2 + A2 (Regular trinification):\n", p_e6_trin_reg)
print("E6 -> A2 + G2 (Special):\n", p_e6_a2g2_spec)
print(
    "27 under E6 -> A2 + A2 + A2 (R):",
    rep_27.branch_to("A2 + A2 + A2", embedding_type="R").names,
)
print(
    "27 under E6 -> A2 + G2 (S):",
    rep_27.branch_to("A2 + G2", embedding_type="S").names,
)
print(
    "27 under E6 -> F4 (S):",
    rep_27.branch_to("F4", embedding_type="S").names,
)

# Visualize Borel--de Siebenthal deletion of node 4 (a_4 = 3) on E6^(1)
mqtools.plot_dynkin(
    "E6",
    affine=True,
    show_indices=True,
    marks=True,
    removed_nodes=4,
    title="Borel-de Siebenthal Deletion: E6^(1) \\ {alpha_4} -> A2 + A2 + A2",
)

# %%
# 2. Multiple inequivalent embeddings: SO(8) -> SO(7) triality and E7 -> SU(2)
d4_all_b3 = mqtools.projection_matrix("D4", "B3", return_all=True)
print(
    f"Discovered {len(d4_all_b3)} triality-inequivalent "
    f"D4 -> B3 projection matrices."
)
assert len(d4_all_b3) == 3

d4_triplet = [
    mqtools.irrep("D4", (1, 0, 0, 0)),
    mqtools.irrep("D4", (0, 0, 1, 0)),
    mqtools.irrep("D4", (0, 0, 0, 1)),
]
for idx in range(3):
    row_branch = [
        f"{r.name} -> "
        f"{' + '.join(r.branch_to('B3', embedding_index=idx).names)}"
        for r in d4_triplet
    ]
    print(f"D4 -> B3 (embedding_index={idx}): " + " | ".join(row_branch))

# Two inequivalent special embeddings of SU(2) inside E7
e7_56 = mqtools.irrep("E7", "56")
for idx in range(2):
    b_su2 = e7_56.branch_to("A1", embedding_type="S", embedding_index=idx)
    print(f"E7 56 under special A1 (index={idx}): {b_su2.names}")
    assert b_su2.dimension == 56

# %%
# 3. Infinite classical special families: SU(15) -> SU(5) + SU(3)
su15_fund = mqtools.irrep("A14", (1,) + (0,) * 13)
su15_adj = mqtools.irrep("A14", mqtools.adjoint_highest_weight("A14"))
b_15_fund = su15_fund.branch_to("A4 + A2", embedding_type="S")
b_15_adj = su15_adj.branch_to("A4 + A2", embedding_type="S")
print("SU(15) 15 -> SU(5) + SU(3):", b_15_fund, "->", b_15_fund.names)
print("SU(15) 224 -> SU(5) + SU(3):", b_15_adj, "->", b_15_adj.names)
assert b_15_fund.dimension == 15 and b_15_adj.dimension == 224

# %% [markdown]
# ## 7. Non-Maximal Chains, Diagonal Contractions, and Branching Trees
#
# Physical symmetry-breaking patterns frequently traverse several intermediate
# subalgebras, drop abelian $\mathfrak{u}(1)$ factors, or lock identical
# gauge/flavor factors into a diagonal subgroup
# $\mathfrak{h}_{\text{diag}} \subset \mathfrak{h} \oplus \mathfrak{h}$. When
# `target_algebra` is not a single-step maximal subalgebra of `source_algebra`,
# `projection_matrix` and `decompose_irrep` perform a breadth-first search over
# the subalgebra lattice, composing step-wise projection matrices:
#
# $$\begin{equation}
# P_{\mathfrak{g} \to \mathfrak{h}_k} =
# P_{\mathfrak{h}_{k-1} \to \mathfrak{h}_k} \cdots
# P_{\mathfrak{h}_1 \to \mathfrak{h}_2}\, P_{\mathfrak{g} \to \mathfrak{h}_1}.
# \tag{7}
# \end{equation}$$
#
# Multi-step decompositions can also be rendered directly as layered genealogy
# trees via `plot_branching` (or `rep.plot_branching([...])`), tracking how each
# intermediate irreducible representation splits at subsequent symmetry-breaking
# stages.

# %%
# 1. Grand unified chain E6 -> SO(10)+U(1) -> SU(5)+U(1)^2 -> SU(3)+SU(2)+U(1)^3
# Chained directly on RepSum objects or jumped in a single non-maximal call:
chain_step1 = rep_27.branch_to("D5 + U1")
chain_step2 = chain_step1.branch_to("A4 + U1 + U1")
chain_step3 = chain_step2.branch_to("A2 + A1 + U1 + U1 + U1")
print("E6 27 -> SO(10) + U(1):", chain_step1.names)
print("SO(10) + U(1) -> SU(5) + U(1)^2:", chain_step2.names)
assert chain_step3.dimension == 27

# Direct non-maximal semisimple reductions (dropping U(1) or multi-step chains)
e6_to_so10 = rep_27.branch_to("SO(10)")
e6_to_su5 = rep_27.branch_to("SU(5)")
e6_to_su3_su2_spec = rep_27.branch_to("SU(3) + SU(2)")
e6_to_su3_su2_gg = e6_to_su5.branch_to("SU(3) + SU(2)")
print("Direct non-maximal E6 27 -> SO(10):", e6_to_so10.names)
print("Direct non-maximal E6 27 -> SU(5):", e6_to_su5.names)
print(
    "Shortest 2-step E6 27 -> SU(6)+SU(2) -> SU(3)+SU(2):",
    e6_to_su3_su2_spec.names,
)
print(
    "Georgi--Glashow E6 27 -> SU(5) -> SU(3) + SU(2):",
    e6_to_su3_su2_gg.names,
)
assert (
    e6_to_so10.dimension
    == e6_to_su5.dimension
    == e6_to_su3_su2_spec.dimension
    == e6_to_su3_su2_gg.dimension
    == 27
)

# Visualize the full E6 -> SO(10) -> SU(5) -> SU(3) + SU(2) branching tree
rep_27.plot_branching(
    ["SO(10)", "SU(5)", "SU(3) + SU(2)"],
    show_dims=True,
    title=(
        "Grand Unified Branching Tree: "
        "E6 (27) -> SO(10) -> SU(5) -> SU(3)+SU(2)"
    ),
)

# %%
# 2. Distinguishing regular vs. special SU(3) -> SU(2) embeddings
su3_fund = mqtools.irrep("A2", (1, 0))
su3_adj = mqtools.irrep("A2", (1, 1))
print(
    "SU(3) 3 -> SU(2) (Special, 3 -> 3):",
    su3_fund.branch_to("A1", embedding_type="S").names,
)
print(
    "SU(3) 3 -> SU(2) (Regular, 3 -> 2 + 1):",
    su3_fund.branch_to("A1", embedding_type="R").names,
)
print(
    "SU(3) 8 -> SU(2) (Special, 8 -> 3 + 5):",
    su3_adj.branch_to("A1", embedding_type="S").names,
)
print(
    "SU(3) 8 -> SU(2) (Regular, 8 -> 1 + 2 + 2 + 3):",
    su3_adj.branch_to("A1", embedding_type="R").names,
)

# %%
# 3. Diagonal contractions h_diag subset h + h + h across composite algebras
su2_triple = "A1 + A1 + A1"
trifund = mqtools.irrep(su2_triple, ((1,), (1,), (1,)))
diag_pairs = mqtools.projection_matrix(
    su2_triple, "A1 + A1", embedding_type="D", return_all=True
)
print(
    f"Pairwise diagonal contractions A1 + A1 + A1 -> A1 + A1 "
    f"({len(diag_pairs)} ways):"
)
for idx, mat in enumerate(diag_pairs):
    print(f"  Way {idx}: P =\n{mat}")
assert len(diag_pairs) == 3

full_diag = trifund.branch_to("A1")
print(
    "Trifundamental (2, 2, 2) branched to full diagonal SU(2)_diag:",
    full_diag,
    "->",
    full_diag.names,
)
assert full_diag.dimension == 8

# %%
# 4. Uncached high-rank classical special embedding (rank 34 > cache limit 30)
p_a34 = mqtools.projection_matrix("A34", "A6 + A4", embedding_type="S")
a34_fund = mqtools.irrep("A34", (1,) + (0,) * 33)
b_a34 = a34_fund.branch_to("A6 + A4", embedding_type="S")
print("Uncached rank-34 special projection A34 -> A6 + A4 shape:", p_a34.shape)
print("SU(35) 35 -> SU(7) + SU(5):", b_a34, "->", b_a34.names)
assert b_a34.dimension == 35

# %% [markdown]
# ## 8. Weyl Characters, Haar Integration, and Symmetry Identification
#
# In torus fugacities $z = (z_1, \dots, z_r) \in (\mathbb{C}^\times)^r$, the
# character $\chi_\Lambda(z)$ of an irreducible representation $R_\Lambda$ sums
# over the full weight system $\Pi(\Lambda)$:
#
# $$\begin{equation}
# \chi_\Lambda(z) = \sum_{\mu \in \Pi(\Lambda)} m_\Lambda(\mu)
# \prod_{i=1}^r z_i^{\mu_i}.
# \tag{8}
# \end{equation}$$
#
# The multiplicity of gauge-invariant singlets in any representation with
# character $\chi_R(z)$ follows from the Molien--Weyl contour integral over the
# maximal torus $\mathbb{T}^r$. By Weyl's denominator identity, folding the Weyl
# group symmetry into the positive-root Vandermonde factor
# $\Delta_+(z) = \prod_{\alpha \in \Delta^+}(1 - z^\alpha)$ reduces the singlet
# projection to extracting the constant term $[z^0]$:
#
# $$\begin{equation}
# n_{\text{singlet}} = \oint_{\mathbb{T}^r} \prod_{i=1}^r
# \frac{dz_i}{2\pi i\, z_i}\, \Delta_+(z)\,\chi_R(z)
# = [z^0]\left(\chi_R(z)\,\prod_{\alpha \in \Delta^+}
# \bigl(1 - z^\alpha\bigr)\right).
# \tag{9}
# \end{equation}$$

# %%
# 1. Constructing Weyl characters and decomposing character polynomials
haar_a2, (z1, z2) = mqtools.haar_measure("SU(3)", fugacity_prefix="z")
char_3 = mqtools.irrep_character("A2", (1, 0), [z1, z2])
char_3bar = mqtools.irrep_character("A2", (0, 1), [z1, z2])
char_8 = mqtools.adjoint_character("A2", [z1, z2])

# Verify 3 x 3bar = 1 + 8 at the character level
char_prod = char_3 * char_3bar
decomp_3_3bar = mqtools.character_decomposition(char_prod, "A2", [z1, z2])
print("Character decomposition of chi_3 * chi_3bar:", decomp_3_3bar)
assert decomp_3_3bar == {(0, 0): 1, (1, 1): 1}

# Reconstruct a character from a dictionary of highest-weight multiplicities
rebuilt_char = mqtools.make_character("A2", dict(decomp_3_3bar), [z1, z2])
assert rebuilt_char == char_prod
hw_list = mqtools.highest_weights_from(char_prod, "A2", [z1, z2])
print("Dominant highest weights in chi_3 * chi_3bar:", hw_list)
assert set(hw_list) == {(1, 1), (0, 0)}

# %%
# 2. star_product, Haar measure factor, and Molien--Weyl singlet projection
a2_pos_roots = mqtools.parse_algebra("A2").positive_roots
root_monomials = mqtools.star_product(a2_pos_roots, [z1, z2])
print("SU(3) positive root monomials via star_product:", root_monomials)
print("SU(3) positive-root Haar factor:", haar_a2)

# Orthonormality of irreducible characters: <chi_8 | chi_8> = 1
norm_8 = mqtools.monomial_coefficient(
    haar_a2 * char_8 * char_8, [z1, z2], [0, 0]
)
# Number of singlets in 3 x 3 x 3 of SU(3) is 1 (via epsilon_{ijk})
singlets_3_cubed = mqtools.monomial_coefficient(
    haar_a2 * char_3 * char_3 * char_3, [z1, z2], [0, 0]
)
print(f"SU(3) <chi_8, chi_8> = {norm_8}, singlets in 3^3 = {singlets_3_cubed}")
assert norm_8 == 1 and singlets_3_cubed == 1

# %%
# 3. Global symmetry identification and fugacity mapping from a character
u1, u2 = mqtools.symbols("u1, u2")
mystery_adj_poly = char_8.subs({z1: u2, z2: u1})

match = mqtools.identify_algebra(mystery_adj_poly, [u1, u2])
print("Identified global symmetry match:", match)
assert isinstance(match, mqtools.AlgebraMatch) and match.algebra == "A2"

mapping = mqtools.find_fugacity_mapping(
    mystery_adj_poly, [u1, u2], char_8, [z1, z2]
)
print("Discovered fugacity mapping:", mapping)
assert mapping is not None
