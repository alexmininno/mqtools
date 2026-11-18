"""Tutorial 08: Lie algebras, root systems, and representations."""

# %% [markdown]
# # Tutorial 08: Lie Algebras, Root Systems, and Representations
#
# > **Execution Setup (`uv` Virtual Environment)**: To run this notebook in
# > JupyterLab, classic Jupyter Notebook, or an IDE (VS Code, Cursor,
# > Antigravity, PyCharm), select the **"Python 3 (mqtools)"** kernel or point
# > the notebook interpreter to `./.venv/bin/python` (register the kernel once
# > via `uv run python -m ipykernel install --user --name mqtools`, or launch
# > `uv run --with jupyterlab jupyter lab`; see `00_configure_mqtools.ipynb`).
# > To execute the companion script from the terminal, run:
# > ```bash
# > uv run python tutorials/08_lie_algebras_root_systems_and_representations.py
# > ```
#
# Semisimple and reductive Lie algebras govern the flavor symmetries, gauge
# groups, and operator multiplets of supersymmetric quantum field theories.
#
# In the Cartan--Weyl basis of a semisimple Lie algebra $\mathfrak{g}$ of rank
# $r$, the geometry of simple roots $\{\alpha_1, \dots, \alpha_r\}$ and
# fundamental weights $\{\omega_1, \dots, \omega_r\}$ is encoded by the Cartan
# matrix $A$, its inverse $A^{-1}$, and the symmetric quadratic form matrix $G$
# according to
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
# $\mathfrak{g}_2$. Subalgebra embeddings and branching rules are covered next
# in **Tutorial 09**.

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
# comarks $a_i^\vee$, satisfying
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
# $\mathfrak{g}$ is specified by a dominant integral highest weight
# $\Lambda = (\lambda_1, \dots, \lambda_r)$ with non-negative integer Dynkin
# labels $\lambda_i \in \mathbb{Z}_{\ge 0}$. Its dimension $\dim R_\Lambda$,
# quadratic Casimir eigenvalue $C_2(\Lambda)$, and Dynkin index $I(\Lambda)$
# follow from the Weyl vector $\rho = \sum_{i=1}^r \omega_i = (1, 1, \dots, 1)$
# via
#
# $$\begin{equation}
# \dim R_\Lambda = \prod_{\alpha \in \Delta^+}
# \frac{(\Lambda + \rho, \alpha)}{(\rho, \alpha)}, \qquad
# C_2(\Lambda) = \frac{1}{2}(\Lambda, \Lambda + 2\rho), \qquad
# l(\Lambda) = \frac{2\dim R_\Lambda}{r_{\mathfrak{g}}\,\dim \mathfrak{g}}
# \,C_2(\Lambda),
# \tag{3}
# \end{equation}$$
#
# where $r_{\mathfrak{g}} = \max_i (D_{\text{int}})_i \in \{1, 2, 3\}$ is the
# lacing ratio of $\mathfrak{g}$ so that $l(\text{adj}) = 2h^\vee(\mathfrak{g})$
# in the long-root normalization.
# Representations can be constructed from Dynkin weight tuples, physics
# dimension strings (`"27"`, `"27bar"`, `"10"`), or a `RootSpace` or bound
# `HighestWeight`, and rendered as decorated Dynkin diagrams placing the Dynkin
# labels $\lambda_i$ outside the numbered nodes.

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

# Bound HighestWeight objects carry representation invariants:
hw_56 = mqtools.find_highest_weights_by_dimension("E7", 56)[0]
assert isinstance(hw_56, mqtools.HighestWeight)
hw_56_name = mqtools.find_name_by_highest_weights("E7", hw_56)
print(
    f"E7 56-plet HighestWeight: {hw_56}, name={hw_56_name}, "
    f"dim={hw_56.dimension}, index={hw_56.index}, real={hw_56.is_real}, "
    f"FS={hw_56.frobenius_schur}"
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
# determined from $m_\Lambda(\Lambda) = 1$ by Freudenthal's recursion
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
# ($\mu + \Lambda' + \rho$ orthogonal to a root) vanish. In `mqtools`, tensor
# products can be evaluated with `decompose_product` or the multiplication
# operator `*` on `Representation`, `HighestWeight`, and `RepSum` objects,
# including multi-factor tensor chains and composite direct-sum algebras with
# $\mathfrak{u}(1)$ charges.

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
