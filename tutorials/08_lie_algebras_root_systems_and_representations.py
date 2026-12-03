"""Tutorial 08: Lie algebras, root systems, and representations."""

# %% [markdown]
# # Tutorial 08: Lie Algebras, Root Systems, and Representations
#
# In this tutorial, we introduce the Lie-algebraic and representation-theoretic
# tools in `mqtools` that underlie flavor symmetries, gauge groups, and chiral-
# ring multiplets. In the Cartan--Weyl basis of a semisimple Lie algebra
# $\mathfrak{g}$ of rank $r$, the geometry of simple roots
# $\{\alpha_1, \dots, \alpha_r\}$ and fundamental weights
# $\{\omega_1, \dots, \omega_r\}$ is determined by the Cartan matrix $A$, its
# inverse $A^{-1}$, and the symmetric quadratic form $G$, which satisfy
# $$
# A_{ij} = \frac{2(\alpha_i, \alpha_j)}{(\alpha_j, \alpha_j)} \, , \qquad
# \omega_i = \sum_{j=1}^r (A^{-1})_{ij}\,\alpha_j \, , \qquad
# G_{ij} = (\omega_i, \omega_j)
# = (A^{-1})_{ij}\,\frac{(\alpha_j, \alpha_j)}{2} \, ,
# \tag{1}
# $$
# where $A_{ii} = 2$, $A_{ij} \in \{0, -1, -2, -3\}$ for $i \neq j$, and short
# roots are normalized by $(\alpha_{\text{short}}, \alpha_{\text{short}}) = 2$.
#
# ## 1. Cartan--Killing Notation and Dimension Queries
#
# Physics papers alternate between compact group names such as
# $\mathrm{SU}(5)$, $\mathrm{SO}(10)$, or $\mathrm{USp}(6)$ and Cartan--Killing
# labels ($A_4$, $D_5$, $C_3$), including reductive direct sums with abelian
# $\mathfrak{u}(1)$ factors. In `mqtools`, `canonicalize_algebra` converts all
# input spellings to standard Cartan strings, `rank_of` and `dim_of` return
# the rank and adjoint dimension, and `find_lie_algebras_by_dimension` lists
# all simple or composite algebras matching a spin-$1$ Hilbert-series
# coefficient.

# %%
import mqtools


physics_spellings = [
    "SU(5)",
    "SO(10)",
    "USp(6)",
    "SU(3) + SU(2) + U(1)",
]
for raw in physics_spellings:
    canon = mqtools.canonicalize_algebra(raw)
    print(f"{raw:22s} -> {canon}")

for label in ["A4", "D5", "E6", "E7", "E8", "A2 + A1 + U1"]:
    rk = mqtools.rank_of(label)
    dm = mqtools.dim_of(label)
    print(f"{label:14s} : rank = {rk:2d}, dim = {dm:3d}")

candidates_78 = mqtools.find_lie_algebras_by_dimension(
    78, allow_combinations=False
)
print("Simple Lie algebras of dimension 78:", candidates_78)
sm_space = mqtools.parse_algebra("SU(3) + SU(2) + U(1)")
sm_space  # noqa: B018

# %% [markdown]
# ## 2. `RootSpace` Geometry and Bourbaki vs. Slansky Root Ordering
#
# Constructing a `RootSpace` with `mqtools.parse_algebra` provides the Cartan
# matrix, positive root system $\Delta^+$, Euclidean orthogonal root
# coordinates, and fundamental-weight metric $G$. Two root-numbering
# conventions are common in grand unified models and representation tables:
# Bourbaki ordering (the default in `mqtools`) and Slansky ordering. Both
# agree on $\mathfrak{a}_n$, $\mathfrak{b}_n$, $\mathfrak{c}_n$,
# $\mathfrak{d}_n$, and $\mathfrak{f}_4$, whereas on $\mathfrak{e}_6$,
# $\mathfrak{e}_7$, $\mathfrak{e}_8$, and $\mathfrak{g}_2$ a permutation $P$ of
# the simple-root indices relates the Dynkin weight coordinates by
# $$
# \lambda^{\text{Slansky}}_a = \lambda^{\text{Bourbaki}}_{P(a)} \, , \qquad
# \omega_2^{\text{Bourbaki}}(\mathfrak{e}_6) = (0, 1, 0, 0, 0, 0)
# \;\longleftrightarrow\;
# \omega_6^{\text{Slansky}}(\mathfrak{e}_6) = (0, 0, 0, 0, 0, 1) \, .
# \tag{2}
# $$
# The converters `dynkin_bourbaki_to_slansky` and `dynkin_slansky_to_bourbaki`
# map both single weight tuples and nested tuples on reductive direct sums.

# %%
e6 = mqtools.parse_algebra("E6")
print("E6 rank and adjoint dim  :", (e6.rank, e6.dim))
print("E6 positive roots |Delta+|:", len(e6.positive_roots))
print("E6 orthogonal roots shape :", e6.orthogonal_simple_roots.shape)

w_bourbaki = (0, 1, 0, 0, 0, 0)
w_slansky = mqtools.dynkin_bourbaki_to_slansky("E6", w_bourbaki)
w_roundtrip = mqtools.dynkin_slansky_to_bourbaki("E6", w_slansky)
perm_e6 = mqtools.get_slansky_permutation("E6")
print(
    f"E6 78 weight : Bourbaki {w_bourbaki} -> Slansky {w_slansky} "
    f"-> round-trip {w_roundtrip} (perm={perm_e6})"
)

w_comp_b = ((0, 1, 0, 0, 0, 0), (1,), (2,))
w_comp_s = mqtools.dynkin_bourbaki_to_slansky("E6 + A1 + U1", w_comp_b)
w_comp_rt = mqtools.dynkin_slansky_to_bourbaki("E6 + A1 + U1", w_comp_s)
print(f"E6 + A1 + U1 : {w_comp_b} -> {w_comp_s} -> {w_comp_rt}")
e6  # noqa: B018

# %% [markdown]
# ## 3. Finite Simple Dynkin Diagrams and Lacing Conventions
#
# In the Dynkin diagram of a finite simple Lie algebra $\mathfrak{g}$, each
# simple root $\alpha_i$ ($i = 1, \dots, r$) corresponds to a node, and
# distinct nodes $i \neq j$ are connected by $n_{ij} = A_{ij} A_{ji} \in
# \{0, 1, 2, 3\}$ edges. Whenever $\lvert A_{ij} \rvert \neq \lvert A_{ji}
# \rvert$, an arrow points from the longer root toward the shorter root; in
# particular, $\lvert A_{ji} \rvert > \lvert A_{ij} \rvert$ implies
# $(\alpha_i, \alpha_i) < (\alpha_j, \alpha_j)$, orienting the multiple bond as
# $j \to i$. Let us plot rank-$5$ representatives of the four classical series
# together with all five exceptional algebras in Bourbaki node numbering.

# %%
all_simple_families = ["A5", "B5", "C5", "D5", "E6", "E7", "E8", "F4", "G2"]
for fam in all_simple_families:
    rs_fam = mqtools.parse_algebra(fam)
    print(
        f"{fam:3s}: rank={rs_fam.rank}, "
        f"|Delta+|={len(rs_fam.positive_roots):3d}, "
        f"highest_root(omega)={rs_fam.highest_root}"
    )

mqtools.plot_dynkins(
    all_simple_families,
    titles=all_simple_families,
    cols=3,
    show_indices=True,
    title="Finite Simple Lie Algebras (Bourbaki Node Indices)",
)

# %% [markdown]
# ## 4. Extended Affine Diagrams, Kac Marks, and Coxeter Numbers
#
# Expanding the highest root $\theta \in \Delta^+$ in the simple-root basis
# defines the integer Kac marks $(a_1, \dots, a_r)$. Adding the affine root
# $\alpha_0 = \delta - \theta$ (with imaginary null root $\delta$ and
# $a_0 = a_0^\vee = 1$) gives the $(r + 1) \times (r + 1)$ untwisted affine
# Cartan matrix $\tilde{A}$ of $\mathfrak{g}^{(1)}$, whose left and right null
# vectors are the Kac marks $a_i$ and dual Kac comarks $a_i^\vee$, satisfying
# $$
# \theta = \sum_{i=1}^r a_i\,\alpha_i \, , \qquad
# \sum_{i=0}^r a_i\,\tilde{A}_{ij} = 0 \, , \qquad
# \sum_{j=0}^r \tilde{A}_{ij}\,a_j^\vee = 0 \, , \qquad
# h = \sum_{i=0}^r a_i \, , \qquad
# h^\vee = \sum_{i=0}^r a_i^\vee \, ,
# \tag{3}
# $$
# where $h$ and $h^\vee$ denote the Coxeter and dual Coxeter numbers of
# $\mathfrak{g}$.

# %%
for alg in all_simple_families:
    rs_alg = mqtools.parse_algebra(alg)
    a_marks = mqtools.kac_marks(alg)
    a_comarks = mqtools.kac_marks(alg, dual=True)
    a_tilde = rs_alg.affine_cartan_matrix()
    left_null = [
        sum(a_marks[i] * int(a_tilde[i, j]) for i in range(len(a_marks)))
        for j in range(len(a_marks))
    ]
    h_num = mqtools.coxeter_number(alg)
    hv_num = mqtools.dual_coxeter_number(alg)
    print(
        f"{alg + '^(1)':7s}: h={h_num:2d}, h^v={hv_num:2d}, "
        f"marks={a_marks}, max|a*A_tilde|={max(map(abs, left_null))}"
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
    title="Untwisted Affine Dynkin Diagrams g^(1) (Indices and Kac Marks)",
)

# %% [markdown]
# ## 5. Slansky Affine Relabelings and Non-Simply-Laced Dual Comarks
#
# On simply-laced ADE algebras, all roots have equal length, so that
# $\tilde{A}$ is symmetric and $a_i = a_i^\vee$ ($h = h^\vee$). On non-simply-
# laced algebras ($\mathfrak{b}_n$, $\mathfrak{c}_n$, $\mathfrak{f}_4$, and
# $\mathfrak{g}_2$), however, short-root Kac marks exceed their dual comarks by
# the squared root-length ratio, leading to $h > h^\vee$. Passing
# `slansky=[...]` and `marks="comarks"` to `plot_dynkins` allows us to compare
# Bourbaki and Slansky node indices on $\mathfrak{e}_6^{(1)}$,
# $\mathfrak{e}_7^{(1)}$, $\mathfrak{e}_8^{(1)}$, and $\mathfrak{g}_2^{(1)}$,
# and to display the dual comarks $a_i^\vee$ that fix the gauge ranks of
# minimal nilpotent orbit quivers.

# %%
diff_families = ["E6", "E7", "E8", "G2"]
bs_titles = [f"{g}^(1) (Bourbaki)" for g in diff_families] + [
    f"{g}^(1) (Slansky)" for g in diff_families
]
mqtools.plot_dynkins(
    diff_families + diff_families,
    titles=bs_titles,
    cols=4,
    affine=True,
    slansky=[False] * 4 + [True] * 4,
    show_indices=True,
    marks=True,
    title="Bourbaki vs. Slansky Numbering on E6^(1), E7^(1), E8^(1), G2^(1)",
)

non_simply_laced = ["B5", "C5", "F4", "G2"]
for g in non_simply_laced:
    print(
        f"{g}^(1): marks={mqtools.kac_marks(g)} vs "
        f"comarks={mqtools.kac_marks(g, dual=True)}"
    )
mqtools.plot_dynkins(
    non_simply_laced,
    titles=[f"{g}^(1) dual comarks a_i^v" for g in non_simply_laced],
    cols=4,
    affine=True,
    show_indices=True,
    marks="comarks",
    title="Dual Kac Comarks a_i^v on Non-Simply-Laced Affine Algebras",
)

# %% [markdown]
# ## 6. Euclidean Root Systems and Coxeter-Plane Projections
#
# Rank-$2$ root systems such as $\mathfrak{g}_2$, which has $12$ roots in two
# length shells with $\lvert \alpha_{\text{long}} \rvert^2 / \lvert
# \alpha_{\text{short}} \rvert^2 = 3$, embed into $\mathbb{R}^2$ together with
# their fundamental weights $\omega_1, \omega_2$ and positive Weyl chamber. For
# higher-rank algebras such as $\mathfrak{e}_8$ (with $240$ roots in
# $\mathbb{R}^8$), `plot_roots` projects $\Delta$ onto the Coxeter plane
# spanned by the $e^{\pm 2\pi i / h}$ eigenvectors of a Coxeter element
# $w_C \in W(\mathfrak{g})$, arranging the $240$ roots into concentric $h$-fold
# ($30$-fold) rings.

# %%
g2_space = mqtools.parse_algebra("G2")
e8_space = mqtools.parse_algebra("E8")
print(
    f"G2 roots: {2 * len(g2_space.positive_roots)} "
    f"(h={g2_space.coxeter_number}) | "
    f"E8 roots: {2 * len(e8_space.positive_roots)} "
    f"(h={e8_space.coxeter_number})"
)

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
# ## 7. Irreducible Representations, Weyl Dimension, Casimir, and Index
#
# Every finite-dimensional irreducible representation $R_\Lambda$ of
# $\mathfrak{g}$ is labeled by a dominant integral highest weight
# $\Lambda = (\lambda_1, \dots, \lambda_r) \in \mathbb{Z}_{\ge 0}^r$. Denoting
# by $\rho = \sum_{i=1}^r \omega_i = (1, 1, \dots, 1)$ the Weyl vector, its
# dimension, quadratic Casimir eigenvalue $C_2(\Lambda)$, and long-root
# normalized Dynkin index $l(\Lambda)$ are given by
# $$
# \dim R_\Lambda = \prod_{\alpha \in \Delta^+}
# \frac{(\Lambda + \rho, \alpha)}{(\rho, \alpha)} \, , \qquad
# C_2(\Lambda) = \frac{1}{2}(\Lambda, \Lambda + 2\rho) \, , \qquad
# l(\Lambda) = \frac{2\dim R_\Lambda}{r_{\mathfrak{g}}\,\dim \mathfrak{g}}
# \,C_2(\Lambda) \, ,
# \tag{4}
# $$
# where $r_{\mathfrak{g}} \in \{1, 2, 3\}$ is the lacing number of
# $\mathfrak{g}$, normalized so that $l(\text{adj}) = 2 h^\vee(\mathfrak{g})$.

# %%
rep_27 = mqtools.irrep("E6", "27")
rep_27_bar = e6.irrep("27bar")
rep_78 = mqtools.resolve_representation(
    "E6", mqtools.adjoint_highest_weight("E6")
)

for tag, r in [("27", rep_27), ("27bar", rep_27_bar), ("78", rep_78)]:
    hw = r.highest_weight
    print(
        f"E6 {tag:5s}: hw={tuple(hw)}, dim={r.dimension:2d} "
        f"(Weyl={mqtools.weyl_dimension('E6', hw):2d}), "
        f"C2={str(r.casimir):5s}, index={r.index:2d}, "
        f"complex={r.is_complex}"
    )

print(
    "Conjugation check 27^* == 27bar:",
    rep_27.conjugate == rep_27_bar,
    "| weight:",
    mqtools.get_conjugate_weight("E6", rep_27.highest_weight),
)
rep_27  # noqa: B018

# %% [markdown]
# ## 8. Frobenius--Schur Reality, Dimension Lookups, and Decorated Diagrams
#
# Self-conjugate representations ($\Lambda^* = \Lambda$) divide into orthogonal
# (real, $\iota(\Lambda) = +1$) and symplectic (pseudo-real, $\iota(\Lambda) =
# -1$, admitting half-hypermultiplets when coupled to orthogonal or symplectic
# gauge groups) classes according to their Frobenius--Schur indicator, whereas
# complex representations have $\iota(\Lambda) = 0$. Given a target dimension,
# `find_highest_weights_by_dimension` returns a `RepresentationList` of
# `HighestWeight` objects, and `plot_dynkins` decorates the Dynkin diagram with
# the labels $\lambda_i$ at each node.

# %%
hw_56 = mqtools.find_highest_weights_by_dimension("E7", 56)[0]
hw_56_name = mqtools.find_name_by_highest_weights("E7", hw_56)
print(
    f"E7 {hw_56_name}: hw={tuple(hw_56)}, dim={hw_56.dimension}, "
    f"index={hw_56.index}, is_real={hw_56.is_real}, "
    f"Frobenius-Schur={hw_56.frobenius_schur}"
)

reps_d4_8 = mqtools.find_highest_weights_by_dimension("D4", 8)
print("SO(8) 8-plet triality weights:", reps_d4_8.by_name)

mqtools.plot_dynkins(
    [rep_27, rep_27_bar, rep_78],
    titles=["E6: 27", "E6: 27bar (conjugate)", "E6: 78 (adjoint)"],
    cols=3,
    show_indices=True,
    highlight_nonzero=True,
    title="Decorated E6 Dynkin Diagrams for 27, 27bar, and 78",
)
reps_d4_8  # noqa: B018

# %% [markdown]
# ## 9. Weyl Orbits and Minimal Orbit Cardinalities
#
# Generated by the simple reflections $s_i(\mu) = \mu - \langle \mu,
# \alpha_i^\vee \rangle \alpha_i$, the Weyl group $W(\mathfrak{g})$ partitions
# the weight system $\Pi(\Lambda)$ into disjoint orbits $W \cdot \mu$. In
# `mqtools`, `orbit` and `dim_orbit` enumerate or count the Weyl images of any
# Dynkin weight vector, whereas `lowest_orbit` finds the smallest non-trivial
# Weyl orbit of $\mathfrak{g}$ (for instance, the $6$ short roots of
# $\mathfrak{g}_2$, the $56$ weights of the fundamental representation of
# $\mathfrak{e}_7$, or the $240$ roots of $\mathfrak{e}_8$).

# %%
g2 = mqtools.parse_algebra("G2")
g2_adj = g2.irrep((0, 1))

long_root_orbit = mqtools.orbit("G2", (0, 1))
short_root_orbit = g2.orbit((1, 0))
min_g2 = mqtools.lowest_orbit("G2")
print(
    f"G2 long-root orbit: {len(long_root_orbit)} "
    f"(dim_orbit={mqtools.dim_orbit('G2', (0, 1))}) | "
    f"short-root orbit: {len(short_root_orbit)} | "
    f"lowest_orbit: {len(min_g2)}"
)
print(
    f"Exceptional minimal Weyl orbits: |W_E7 . omega_7| = "
    f"{len(mqtools.lowest_orbit('E7'))}, "
    f"|W_E8 . theta| = {len(mqtools.lowest_orbit('E8'))}"
)
g2_adj  # noqa: B018

# %% [markdown]
# ## 10. Freudenthal's Multiplicity Recursion and Weight Diagrams
#
# Inside the dominant Weyl chamber, the multiplicity $m_\Lambda(\mu)$ of an
# interior weight $\mu \prec \Lambda$ is determined recursively from
# $m_\Lambda(\Lambda) = 1$ by Freudenthal's formula
# $$
# \bigl((\Lambda + \rho, \Lambda + \rho) - (\mu + \rho, \mu + \rho)\bigr)\,
# m_\Lambda(\mu) = 2 \sum_{\alpha \in \Delta^+} \sum_{k \ge 1}
# (\mu + k\alpha, \alpha)\, m_\Lambda(\mu + k\alpha) \, .
# \tag{5}
# $$
# Summing $m_\Lambda(\mu)\,\lvert W \cdot \mu \rvert$ over all dominant weights
# $\mu$ reproduces $\dim R_\Lambda$. For the $14$-dimensional adjoint
# representation $(0, 1)$ of $\mathfrak{g}_2$, the $6$ long roots, $6$ short
# roots, and zero weight of Cartan multiplicity $m_{(0,1)}(0, 0) =
# \operatorname{rank}(\mathfrak{g}_2) = 2$ appear in `plot_weights` as two
# concentric hexagrams surrounding a double ring at the origin.

# %%
for dom_w in g2_adj.dominant_weights:
    mult = g2_adj.weight_multiplicity(dom_w)
    orb_sz = g2.dim_orbit(dom_w)
    print(
        f"Dominant weight {str(tuple(dom_w)):8s}: "
        f"multiplicity = {mult}, |W . mu| = {orb_sz}, "
        f"states = {mult * orb_sz}"
    )
print(
    "Total states summed over full weight system:", sum(g2_adj.weights.values())
)

g2_adj.plot_weights(
    show_chamber=True,
    title="G2 Adjoint (14) Weight System and Freudenthal Multiplicity Rings",
)

# %% [markdown]
# ## 11. Tensor Products, Klimyk's Formula, and Reductive Direct Sums
#
# Tensor products $R_\Lambda \otimes R_{\Lambda'}$ decompose into irreducible
# summands by means of the Racah--Speiser and Brauer--Klimyk formula: shifting
# each weight $\mu \in \Pi(\Lambda)$ by $\Lambda' + \rho$ and reflecting into
# the dominant chamber with $w \in W(\mathfrak{g})$ gives
# $$
# R_\Lambda \otimes R_{\Lambda'} = \sum_{\mu \in \Pi(\Lambda)}
# m_\Lambda(\mu)\,\det(w)\, R_{w(\mu + \Lambda' + \rho) - \rho} \, ,
# \tag{6}
# $$
# where any term with $\mu + \Lambda' + \rho$ on a Weyl chamber wall cancels.
# Both `decompose_product` and the `*` operator return `RepSum` objects and
# apply as well to reductive direct sums carrying additive $\mathfrak{u}(1)$
# charges.

# %%
su3_3 = mqtools.irrep("SU(3)", "3")
prod_3_3bar = su3_3 * su3_3.conjugate
prod_3_cubed = su3_3 * su3_3 * su3_3
print(
    f"SU(3) 3 x 3bar  (dim {prod_3_3bar.dimension:2d}): "
    f"{prod_3_3bar.format('names')}\n"
    f"SU(3) 3 x 3 x 3 (dim {prod_3_cubed.dimension:2d}): "
    f"{prod_3_cubed.format('names')}"
)

prod_27_27 = mqtools.decompose_product(rep_27, rep_27)
print(
    f"E6 27 x 27      (dim {prod_27_27.dimension}): "
    f"{prod_27_27.format('names')}"
)

q_doublet = mqtools.irrep("SU(3) + SU(2) + U(1)", ((1, 0), (1,), (1,)))
sm_prod = q_doublet * q_doublet.conjugate
print(
    f"SM (3,2)_+1 x (3bar,2)_-1 (dim {sm_prod.dimension}): "
    f"{sm_prod.format('names')}"
)
prod_27_27  # noqa: B018
