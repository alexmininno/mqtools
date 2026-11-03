"""Tutorial 11: Nilpotent orbits, Spaltenstein duality, and T_rho^sigma[G]."""

# %% [markdown]
# # Tutorial 11: Nilpotent Orbits and $T_\rho^\sigma[G]$ Theories
#
# > **Execution Setup (`uv` Virtual Environment)**: To run this notebook in
# > JupyterLab, classic Jupyter Notebook, or an IDE (VS Code, Cursor,
# > Antigravity, PyCharm), select the **"Python 3 (mqtools)"** kernel or point
# > the notebook interpreter to `./.venv/bin/python` (register the kernel once
# > via `uv run python -m ipykernel install --user --name mqtools`, or launch
# > `uv run --with jupyterlab jupyter lab`; see `00_configure_mqtools.ipynb`).
# > To execute the companion script from the terminal, run:
# > ```bash
# > uv run python tutorials/11_nilpotent_orbits_and_t_rho_sigma_theories.py
# > ```
#
# ## 1. Classical & Exceptional Nilpotent Orbit Catalogs
#
# Nilpotent orbits $\mathcal{O}_e = G_{\mathbb{C}} \cdot e \subset \mathfrak{g}$
# of a complex semisimple Lie algebra $\mathfrak{g}$ govern both the algebraic
# stratification of Higgs and Coulomb branches in $3\text{d}\ \mathcal{N}=4$
# gauge theories and the classification of half-BPS Gaiotto--Witten boundary
# conditions of $4\text{d}\ \mathcal{N}=4$ super Yang--Mills theory. Every
# orbit $\mathcal{O}_e$ is a holomorphic symplectic manifold equipped with the
# Kostant--Kirillov--Souriau form, so its complex dimension
# $$\dim_{\mathbb{C}}\mathcal{O}_e = \dim \mathfrak{g}
# - \dim \mathfrak{c}_{\mathfrak{g}}(e)$$
# is even and its hyper-Kähler (quaternionic) dimension is
# $$\dim_{\mathbb{H}}\mathcal{O}_e
# = \frac{1}{2}\dim_{\mathbb{C}}\mathcal{O}_e\,.$$
#
# For classical Lie algebras, nilpotent orbits are classified up to outer
# automorphisms by Jordan block partitions
# $\lambda = [\lambda_1, \dots, \lambda_k]$
# of the defining vector dimension $N$ subject to bilinear-form parity rules,
# with closed-form complex dimensions expressed through the conjugate partition
# $\lambda^T$:
#
# $$\begin{equation}
# \begin{aligned}
# \dim_{\mathbb{C}}\mathcal{O}_\lambda(\mathfrak{sl}_N) &=
# N^2 - \sum_i (\lambda_i^T)^2, \\
# \dim_{\mathbb{C}}\mathcal{O}_\lambda(\mathfrak{so}_N) &=
# \frac{1}{2}\!\left(N^2 - N - \sum_i (\lambda_i^T)^2
# + \lvert\{j : \lambda_j \text{ odd}\}\rvert\right), \\
# \dim_{\mathbb{C}}\mathcal{O}_\lambda(\mathfrak{usp}_{2n}) &=
# \frac{1}{2}\!\left(4n^2 + 2n - \sum_i (\lambda_i^T)^2
# - \lvert\{j : \lambda_j \text{ odd}\}\rvert\right).
# \end{aligned}
# \tag{1}
# \end{equation}$$
#
# In $\mathfrak{so}_{4k}$ ($D_{2k}$), any *very-even* partition (all parts
# $\lambda_j$ even, each necessarily appearing with even multiplicity) splits
# under $\mathrm{SO}(4k)$ into two distinct chiral spinor orbits $\lambda^I$
# and $\lambda^{II}$ fused only by the disconnected reflection in
# $\mathrm{O}(4k) \setminus \mathrm{SO}(4k)$. For exceptional Lie algebras
# ($G_2, F_4, E_6, E_7, E_8$), orbits are indexed by Bala--Carter labels
# specifying the minimal Levi subalgebra in which $e$ is distinguished.

# %%
import mqtools


# 1. Enumerate classical and exceptional orbit catalogs
orbs_su4 = mqtools.nilpotent_orbits("SU(4)")
orbs_so8 = mqtools.nilpotent_orbits("SO(8)")
orbs_e6 = mqtools.nilpotent_orbits("E6")

print(f"SU(4) ({orbs_su4.algebra}) orbits ({len(orbs_su4)}):", orbs_su4.labels)
print(f"SO(8) ({orbs_so8.algebra}) orbits ({len(orbs_so8)}):", orbs_so8.labels)
print(f"E6    ({orbs_e6.algebra})  orbits ({len(orbs_e6)}):", orbs_e6.labels)

assert len(orbs_su4) == 5
assert len(orbs_so8) == 12  # 10 O(8) partitions -> 12 SO(8) orbits via I/II
assert len(orbs_e6) == 21

# Special-orbit accessors and dictionary/partition lookup on NilpotentOrbitList
print(
    "SO(8) extremal orbits:",
    f"zero={orbs_so8.zero.label} (f={orbs_so8.zero.centralizer}),",
    f"min={orbs_so8.minimal.label} (dim_C={orbs_so8.minimal.dim},",
    f"f={orbs_so8.minimal.centralizer}),",
    f"subreg={orbs_so8.subregular.label} (dim_C={orbs_so8.subregular.dim}),",
    f"reg={orbs_so8.principal.label} (dim_C={orbs_so8.principal.dim})",
)
assert orbs_so8.minimal.quaternionic_dim == 5
assert orbs_so8.minimal.centralizer == "A1+A1+A1"
assert orbs_su4[[2, 1, 1]] == mqtools.get_nilpotent_orbit("SU(4)", [2, 1, 1])
assert orbs_su4[[2, 1, 1]].centralizer == "A1+U1"
assert orbs_e6["2A2"].centralizer == "G2"
assert [2, 1, 1] in orbs_su4 and "D4(a1)" in orbs_e6

# %%
# 2. Closed-form classical dimensions and inverse lookup by complex dimension
assert mqtools.dim_su([3, 1]) == mqtools.dim_su(4, [3, 1]) == 10
assert mqtools.dim_so([3, 2, 2, 1]) == 16
assert mqtools.dim_usp([4, 2]) == 16 and mqtools.dim_usp([4, 1, 1]) == 14

# Unified identify_nilpotent_orbit across classical and exceptional algebras
d4_dim20 = mqtools.identify_nilpotent_orbit("SO(8)", 20)
e6_dim60 = mqtools.identify_nilpotent_orbit("E6", 60)
b2_dim4 = mqtools.identify_classical("SO_odd", 5, 4)

print(
    "SO(8) orbits at dim_C = 20 (D4 triality triplet):",
    [(o.label, o.weighted_dynkin, o.centralizer) for o in d4_dim20],
)
print(
    "E6 orbits at dim_C = 60:",
    [(o.label, o.weighted_dynkin, o.centralizer, o.is_even) for o in e6_dim60],
)
assert d4_dim20.labels == ["[5, 1, 1, 1]", "[4, 4]^I", "[4, 4]^II"]
assert e6_dim60.labels == ["A4", "D4"]
assert b2_dim4.labels == ["[2, 2, 1]"]
assert mqtools.identify_nilpotent_orbit("E6", 0)[0].label == "0"

# %% [markdown]
# ## 2. Jacobson--Morozov $\mathfrak{sl}_2$ Triples, Characteristics & Branching
#
# By the Jacobson--Morozov theorem, every nilpotent element $e \in \mathfrak{g}$
# embeds into an $\mathfrak{sl}_2$ triple $(e, h, f)$ satisfying $[h, e] = 2e$,
# $[h, f] = -2f$, and $[e, f] = h$, unique up to conjugation by the reductive
# centralizer. Conjugating $h$ into the dominant Weyl chamber fixes the
# *weighted Dynkin diagram* (characteristic)
# $d_i = \alpha_i(h) \in \{0, 1, 2\}$,
# which decomposes $\mathfrak{g} = \bigoplus_{k \in \mathbb{Z}} \mathfrak{g}_k$
# into $\operatorname{ad}_h$-eigenspaces.
#
# In terms of the Cartan matrix $\mathbf{A}$ of $\mathfrak{g}$, the $1 \times r$
# weight-space projection matrix embedding $\mathfrak{sl}_2 \hookrightarrow
# \mathfrak{g}$ and the resulting orbit dimension from branching
# $\operatorname{adj}(\mathfrak{g}) \big|_{\mathfrak{sl}_2} \simeq
# \bigoplus_{a=1}^m V_{j_a}$ (where $V_j$ has $\mathfrak{sl}_2$ highest weight
# $j \in \mathbb{Z}_{\ge 0}$ and dimension $j + 1$) satisfy:
#
# $$\begin{equation}
# P_{\mathfrak{sl}_2} = (\mathbf{A}^{-1}\mathbf{d})^T, \qquad
# \dim_{\mathbb{C}} \mathfrak{c}_{\mathfrak{g}}(e) = m =
# \dim \mathfrak{g}_0 + \dim \mathfrak{g}_1, \qquad
# \dim_{\mathbb{C}}\mathcal{O}_e = \dim \mathfrak{g} - m.
# \tag{2}
# \end{equation}$$
#
# Every $\mathfrak{sl}_2$ multiplet $V_{j_a}$ inside
# $\operatorname{adj}(\mathfrak{g})$
# contributes precisely one highest-weight vector to $\ker(\operatorname{ad}_e)
# = \mathfrak{c}_{\mathfrak{g}}(e)$, providing an independent representation-
# theoretic cross-check of Eq. (1) and the Bala--Carter dimension tables.

# %%
# 1. Weighted Dynkin diagrams: classical spinor branches and Bourbaki vs Slansky
d_44_i = mqtools.classical_partition_to_weighted_dynkin("D", [4, 4], spinor="I")
d_44_ii = mqtools.classical_partition_to_weighted_dynkin(
    "D", [4, 4], spinor="II"
)
orb_e6_a2 = mqtools.get_nilpotent_orbit("E6", "A2")

print("D4 [4, 4]^I  weighted Dynkin:", d_44_i)
print("D4 [4, 4]^II weighted Dynkin:", d_44_ii)
print(
    "E6 orbit A2 weighted Dynkin (Bourbaki vs Slansky):",
    orb_e6_a2.weighted_dynkin_diagram(slansky=False),
    "vs",
    orb_e6_a2.weighted_dynkin_diagram(slansky=True),
)
assert d_44_i == [0, 2, 2, 0] and d_44_ii == [0, 2, 0, 2]
assert orb_e6_a2.is_even is True

# %%
# 2. D4 triality: branching 8_v, 8_s, 8_c across the dim_C = 20 triplet
reps_d4 = {
    "8_v": (1, 0, 0, 0),
    "8_s": (0, 0, 1, 0),
    "8_c": (0, 0, 0, 1),
}
for orb in d4_dim20:
    branched = {
        name: [
            (hw[0] + 1, mult) for hw, mult in orb.branch_sl2_irrep(w).items()
        ]
        for name, w in reps_d4.items()
    }
    print(f"D4 {orb.label:12s} d={orb.weighted_dynkin} -> {branched}")
    assert orb.dim == orb.dim_from_branching() == 20
    assert orb.centralizer_dim == 28 - 20 == 8

# Cross-check dim == dim_from_branching across SO(6) (D3 ~= A3) and E6
for orb in mqtools.nilpotent_orbits("SO(6)"):
    assert orb.dim == orb.dim_from_branching()

adj_e6_a2 = orb_e6_a2.branch_sl2_adjoint()
print(
    f"E6 A2 sl(2) projection matrix: {orb_e6_a2.sl2_projection_matrix()}, "
    f"centralizer multiplets m = {sum(adj_e6_a2.values())}, "
    f"dim_from_branching = {orb_e6_a2.dim_from_branching()}"
)
assert orb_e6_a2.dim == orb_e6_a2.dim_from_branching() == 42
assert orb_e6_a2.dim_from_branching(slansky=True) == 42

# %% [markdown]
# ## 3. Partition Combinatorics, $B/C/D$-Collapse & Spaltenstein Duality
#
# Closure inclusions $\overline{\mathcal{O}}_\mu \subset
# \overline{\mathcal{O}}_\lambda$ among classical nilpotent orbits follow the
# dominance partial order $\lambda \ge \mu$, defined by comparing all prefix
# sums:
#
# $$\begin{equation}
# \lambda \ge \mu \quad \Longleftrightarrow \quad
# \sum_{i=1}^k \lambda_i \ge \sum_{i=1}^k \mu_i
# \quad \forall\, k \ge 1,
# \qquad \text{with } \sum_i \lambda_i = \sum_i \mu_i.
# \tag{3}
# \end{equation}$$
#
# In orthogonal and symplectic Lie algebras, taking the Young transpose
# $\sigma^T$ of an admissible partition need not preserve the parity rules
# (even parts having even multiplicity in types $B, D$; odd parts having even
# multiplicity in type $C$). Given any partition $\nu$, the
# $B/C/D$-*collapse* $\nu_{\mathcal{A}}$ is the unique maximal admissible
# $\mathcal{A}$-partition dominated by $\nu$. Barbasch--Vogan--Spaltenstein
# duality $d_{\mathrm{BV}} : \mathcal{P}(\mathfrak{g}) \to
# \mathcal{P}(\mathfrak{g}^\vee)$ maps orbits of $\mathfrak{g}$ to *special*
# orbits of the Langlands dual algebra $\mathfrak{g}^\vee$ (plus the self-dual
# orientifold variant $\mathrm{USp}'(2n)$ of Cremonesi, Ferlito, Hanany, and
# Zaffaroni):
#
# $$\begin{equation}
# \begin{aligned}
# A_{N-1} \to A_{N-1}&:\quad \sigma^\vee = \sigma^T, &
# D_n \to D_n&:\quad \sigma^\vee = (\sigma^T)_D, \\
# B_n \to C_n&:\quad \sigma^\vee = \bigl((\sigma^T)^-\bigr)_C, &
# C_n \to B_n&:\quad \sigma^\vee = \bigl((\sigma \sqcup \{1\})^T\bigr)_B, \\
# \mathrm{USp}'(2n) \to \mathrm{USp}'(2n)&:\quad
# \sigma^\vee = \Bigl(\bigl((\sigma \sqcup \{1\})_B\bigr)^T{}^{\,-}\Bigr)_C,
# \end{aligned}
# \tag{4}
# \end{equation}$$
#
# where $\nu^-$ decrements the smallest positive part of $\nu$ by $1$. Because
# $d_{\mathrm{BV}}^3 = d_{\mathrm{BV}}$, an orbit is special if and only if
# $(\sigma^\vee)^\vee = \sigma$.

# %%
# 1. Classical parity constraints, dominance ordering, and B/C/D-collapse
parts_so6 = mqtools.get_partitions("SO(6)")
parts_usp4 = mqtools.get_partitions(4, "USp")
print("Admissible D3 = SO(6) partitions:", parts_so6)
print("Admissible C2 = USp(4) partitions:", parts_usp4)

assert mqtools.is_partition([2, 2, 1, 1], "SO_even")
assert not mqtools.is_partition([4, 2], "SO_even")  # even parts mult 1 -> bad
assert mqtools.dual_partition([3, 1, 1, 1]) == [4, 1, 1]
assert mqtools.dominates_partition([4, 1, 1], [3, 2, 1], strict=True)
assert not mqtools.dominates_partition([3, 3], [4, 1, 1])  # incomparable!

# Collapsing [4, 2] into D3 and [3, 1] into C2
col_d3 = mqtools.collapse_partition([4, 2], "D")
col_c2 = mqtools.collapse_partition([3, 1], "C")
print("D-collapse of [4, 2]:", col_d3, "| C-collapse of [3, 1]:", col_c2)
assert col_d3 == [3, 3] and col_c2 == [2, 2]
assert mqtools.dominates_partition([4, 2], col_d3)

# %%
# 2. Spaltenstein duality: non-injectivity on non-special orbits & involution
c2_table = [
    (
        p,
        mqtools.spaltenstein_dual(p, "C"),
        mqtools.spaltenstein_dual(mqtools.spaltenstein_dual(p, "C"), "B"),
        mqtools.get_nilpotent_orbit("USp(4)", p).is_special,
    )
    for p in parts_usp4
]
for p, p_dual, p_bidual, is_spec in c2_table:
    print(
        f"C2 partition {str(p):12s} -> B2 dual {str(p_dual):15s} "
        f"-> bidual {str(p_bidual):12s} (special={is_spec})"
    )

# Both [2, 2] (special) and [2, 1, 1] (non-special) map to [3, 1, 1] in B2
assert mqtools.spaltenstein_dual([2, 2], "C") == [3, 1, 1]
assert mqtools.spaltenstein_dual([2, 1, 1], "C") == [3, 1, 1]
assert (
    mqtools.spaltenstein_dual([1, 1, 1, 1], "USp_prime")
    == mqtools.spaltenstein_dual([2, 1, 1], "USp_prime")
    == [4]
)
assert (
    mqtools.spaltenstein_dual([2, 2], "USp_prime")
    == mqtools.spaltenstein_dual([4], "USp_prime")
    == [2, 2]
)

# Very-even spinor behavior: D_{4m} preserves I/II, whereas D_{4m+2} swaps I/II
assert orbs_so8["[4, 4]^I"].spaltenstein_dual().label == "[2, 2, 2, 2]^I"
assert orbs_so8["[4, 4]^II"].spaltenstein_dual().label == "[2, 2, 2, 2]^II"
assert (
    mqtools.get_nilpotent_orbit("SO(4)", "[2, 2]^I").spaltenstein_dual().label
    == "[2, 2]^II"
)
assert sum(1 for o in orbs_e6 if o.is_special) == 18  # 18 of 21 E6 orbits

# %% [markdown]
# ## 4. Unitary $T_\rho^\sigma[\mathrm{SU}(N)]$ Quivers & 3d Mirror Symmetry
#
# Realized on $N$ D3-branes suspended between NS5-branes (linking pattern
# $\rho = [\rho_1, \dots, \rho_{\ell'}]$) and D5-branes (linking pattern
# $\sigma = [\sigma_1, \dots, \sigma_\ell]$, with transpose $\hat{\sigma} =
# \sigma^T = [\hat{\sigma}_1, \dots, \hat{\sigma}_{\hat{\ell}}]$), the theory
# $T_\rho^\sigma[\mathrm{SU}(N)]$ flows in the infrared to a non-empty
# $3\text{d}\ \mathcal{N}=4$ SCFT if and only if the Hanany--Witten $s$-rule
# $\sigma^T > \rho$ holds (or a trivial $0$-dimensional theory when
# $\sigma^T = \rho$). Indexing intervals $j = 1, \dots, \ell' - 1$ from the
# flavor (head) end toward the tail (returned in reversed tail-to-head order by
# `t_su_ranks`), its linear unitary quiver has gauge ranks $N_j$ and
# fundamental flavor multiplicities $M_j$:
#
# $$\begin{equation}
# N_j = \sum_{k=j+1}^{\ell'} \rho_k
# - \sum_{i=j+1}^{\hat{\ell}} \hat{\sigma}_i
# = \sum_{i=1}^{j} \hat{\sigma}_i - \sum_{k=1}^{j} \rho_k, \qquad
# M_j = \hat{\sigma}_j - \hat{\sigma}_{j+1}
# \qquad (1 \le j \le \ell' - 1).
# \tag{5}
# \end{equation}$$
#
# Every non-empty $T_\rho^\sigma[\mathrm{SU}(N)]$ quiver is *good* in the
# Gaiotto--Witten sense ($e_j = N_{j-1} + N_{j+1} + M_j - 2N_j =
# \rho_j - \rho_{j+1} \ge 0$). Its Coulomb and Higgs branches are transverse
# Slodowy slices inside nilpotent orbit closures of $\mathfrak{sl}_N$,
# exchanged under $3\text{d}$ mirror symmetry $\rho \leftrightarrow \sigma$:
#
# $$\begin{equation}
# \mathcal{M}_{\mathcal{C}}\!\left(T_\rho^\sigma[\mathrm{SU}(N)]\right)
# \cong \overline{\mathcal{O}}_{\sigma^T} \cap \mathcal{S}_\rho
# \cong \mathcal{M}_{\mathcal{H}}\!\left(T_\sigma^\rho[\mathrm{SU}(N)]\right),
# \qquad
# \dim_{\mathbb{H}}\mathcal{M}_{\mathcal{C}} =
# \frac{1}{2}\!\left(\dim_{\mathbb{C}}\mathcal{O}_{\sigma^T}
# - \dim_{\mathbb{C}}\mathcal{O}_\rho\right).
# \tag{6}
# \end{equation}$$

# %%
# 1. Rank profiles, Slodowy slice dimensions, and boundary-zero s-rule cases
ranks_asym = mqtools.t_su_ranks([2, 1, 1], [1, 1, 1, 1])
q_su_e = mqtools.t_su([2, 1, 1], [1, 1, 1, 1])
q_su_m = mqtools.Quiver.t_rho_sigma([1, 1, 1, 1], [2, 1, 1], algebra="SU(4)")

print("T_[2,1,1]^[1^4][SU(4)] (gauge, flavor) ranks:", ranks_asym)
print("Electric quiver T_[2,1,1]^[1^4][SU(4)]:\n", q_su_e)
print("Mirror   quiver T_[1^4]^[2,1,1][SU(4)]:\n", q_su_m)

expected_cb = (mqtools.dim_su([4]) - mqtools.dim_su([2, 1, 1])) // 2
expected_hb = (mqtools.dim_su([3, 1]) - mqtools.dim_su([1, 1, 1, 1])) // 2
assert q_su_e.dim_cb() == q_su_m.dim_hb() == expected_cb == 3
assert q_su_e.dim_hb() == q_su_m.dim_cb() == expected_hb == 5
assert q_su_e.is_good and q_su_m.is_good
assert (
    mqtools.Quiver.t_su([2, 1, 1])
    .unframe()
    .is_isomorphic(
        mqtools.t_rho_sigma([2, 1, 1], algebra="SU(4)", framed=False)
    )
)

# Non-dominant pairs violate the s-rule and return an empty quiver
assert mqtools.t_su_ranks([3, 3], [3, 1, 1, 1]) == []

# Leading N_1 = 0 boundary case: T_[2,1,1]^[2,2][SU(4)] ~= SQED_2 ~= mirror
q_sqed_a = mqtools.t_su([2, 1, 1], [2, 2])
q_sqed_b = mqtools.t_su([2, 2], [2, 1, 1])
print(
    "Boundary-zero mirror pair T_[2,1,1]^[2,2] vs T_[2,2]^[2,1,1]:",
    mqtools.t_su_ranks([2, 1, 1], [2, 2]),
    "<->",
    mqtools.t_su_ranks([2, 2], [2, 1, 1]),
)
assert q_sqed_a.is_isomorphic(q_sqed_b)
assert q_sqed_a.coulomb_hs(order=6) == q_sqed_b.higgs_hs(order=6)

mqtools.plot_quivers(
    {
        "Electric T_[2,1,1]^[1^4][SU(4)]": q_su_e,
        "3d Mirror T_[1^4]^[2,1,1][SU(4)]": q_su_m,
        "Self-Mirror T_[2,1,1]^[2,2][SU(4)]": q_sqed_a,
    },
    label="excess",
    node_size=550,
    font_size=7,
    title="Section 4.1: Unitary T_rho^sigma[SU(4)] 3d Mirror Symmetry",
)

# %%
# 2. Exact Hilbert-series 3d mirror symmetry and centralizer global symmetry
hs_cb_ref = q_su_e.coulomb_hs(order=4, refined=True)
hs_hb_mir = q_su_m.higgs_hs(order=4)
hs_cb_mir = q_su_m.coulomb_hs(order=4)
hs_hb_e = q_su_e.higgs_hs(order=4)

sym_cb = hs_cb_ref.identify_algebra()
orb_rho = mqtools.get_nilpotent_orbit("SU(4)", [2, 1, 1])
print("CB(T_[2,1,1][SU(4)]) unrefined:", hs_cb_ref.unrefine())
print("HB(T^[2,1,1][SU(4)]) unrefined:", hs_hb_mir)
print(
    f"IR Coulomb symmetry = {sym_cb.algebra} "
    f"(matches orbit centralizer f = {orb_rho.centralizer})"
)
assert hs_cb_ref.unrefine() == hs_hb_mir
assert hs_cb_mir == hs_hb_e

# %% [markdown]
# ## 5. Orthosymplectic $T_\rho^\sigma[G]$ Quivers & Parity-Rounding Rules
#
# Introducing O3-orientifold planes parallel to the D3-branes yields
# alternating $\mathrm{SO}/\mathrm{USp}$ linear quivers for
# $G \in \{\mathrm{SO}(2n),\, \mathrm{SO}(2n+1),\, \mathrm{USp}(2n),\,
# \mathrm{USp}'(2n)\}$ (Cremonesi, Ferlito, Hanany, and Zaffaroni,
# `arXiv:1410.1548`, Section 2). Here $\sigma$ is a $G$-partition while $\rho$
# is a $G^\vee$-partition (so for $G = \mathrm{SO}(2n+1)$, $\sigma$ is a
# $B$-partition of $2n+1$ and $\rho$ is a $C$-partition of $2n$, and vice versa
# for $G = \mathrm{USp}(2n)$). Let $[x]_+$, $[x]_{\tilde{+}}$, and $[x]_-$
# denote the three integer parity-rounding maps implemented by `r_o_even`,
# `r_o_odd`, and `r_usp`:
#
# $$\begin{equation}
# [x]_+ = \min\{2m \in 2\mathbb{Z} : 2m \ge x\}, \quad
# [x]_{\tilde{+}} = \min\{2m+1 \in 2\mathbb{Z}+1 : 2m+1 \ge x\}, \quad
# [x]_- = \max\{2m \in 2\mathbb{Z} : 2m \le x\}.
# \tag{7}
# \end{equation}$$
#
# Writing $\hat{\sigma} = \sigma^T$ and indexing intervals $j \ge 1$ from the
# flavor end toward the tail, the alternating gauge ranks $N_j$ and
# opposite-type flavor ranks $M_j = \hat{\sigma}_j - \hat{\sigma}_{j+1}$ take a
# unified form across all four orthosymplectic families:
#
# $$\begin{equation}
# N_j = \left[\delta_j + \sum_{k=j+1}^{\ell'} \rho_k\right]_{\epsilon_j}
# - \sum_{i=j+1}^{\hat{\ell}} \hat{\sigma}_i,
# \tag{8}
# \end{equation}$$
#
# where $(\delta_j, \epsilon_j)$ alternates between odd and even $j$: $(0, -)$
# on odd $\mathrm{USp}$ slots and $(0, +)$ on even $\mathrm{SO}$ slots for
# $\mathrm{SO}(2n)$; $(+1, -)$ on odd $\mathrm{USp}$ slots and
# $(+1, \tilde{+})$ on even $\mathrm{SO}$ slots for $\mathrm{SO}(2n+1)$;
# $(0, +)$ on odd $\mathrm{SO}$ slots and $(0, -)$ on even $\mathrm{USp}$ slots
# for $\mathrm{USp}(2n)$; and $((1 \text{ if } \ell' \text{ even else } 0),
# \tilde{+})$ on odd $\mathrm{SO}$ slots and $(0, -/+)$ on even $\mathrm{USp}$
# slots for $\mathrm{USp}'(2n)$. Unlike the
# unitary family, generic $T^\sigma[\mathrm{SO}(2n+1)]$ and
# $T_\rho^\sigma[\mathrm{USp}'(2n)]$ quivers contain underbalanced (*bad*)
# orthogonal nodes ($e_{\mathrm{SO}(k)} = N_f - k + 1 < 0$).
#
# > **Muting `'Bad'` / `'Ugly'` & Incomplete-Higgsing `MqtoolsWarning`s**:
# > Evaluating `coulomb_hs` on bad/ugly $T_\rho^\sigma[G]$ quivers (such as
# > $T[\mathrm{SO}(5)]$ or $T[\mathrm{USp}'(4)]$) or calling `dim_hb` /
# > `higgs_hs` on incompletely Higgsed partition pairs ($n_H - n_V < 0$, which
# > returns `None`) emits `mqtools.MqtoolsWarning` (`UserWarning`). Pass
# > `warn=False` (e.g. `q.coulomb_hs(order=2, warn=False)`,
# > `mqtools.dim_hb(q, warn=False)`) or wrap partition sweeps in
# > `with mqtools.mute_warnings():` so batch catalog builders record clean
# > `SeriesResult` / `None` entries with zero `stderr` output.

# %%
# 1. Parity-rounding operators and the four orthosymplectic rank constructors
assert [mqtools.r_o_even(x) for x in (2, 3, 4)] == [2, 4, 4]
assert [mqtools.r_o_odd(x) for x in (2, 3, 4)] == [3, 3, 5]
assert [mqtools.r_usp(x) for x in (2, 3, 4)] == [2, 2, 4]

print("T[SO(6)]   ranks:", mqtools.t_so_even_ranks(6))
print("T[SO(5)]   ranks:", mqtools.t_so_odd_ranks(5))
print("T[USp(4)]  ranks:", mqtools.t_usp_ranks(4))
print("T[USp'(4)] ranks:", mqtools.t_usp_prime_ranks(4))

q_t_so6 = mqtools.t_so_even(6)
q_t_so5 = mqtools.t_so_odd(5)
q_t_usp4 = mqtools.t_usp(4)
q_t_uspp4 = mqtools.t_usp_prime(4)

for name, q in [
    ("T[SO(6)]", q_t_so6),
    ("T[SO(5)]", q_t_so5),
    ("T[USp(4)]", q_t_usp4),
    ("T[USp'(4)]", q_t_uspp4),
]:
    print(
        f"{name:10s} -> status={q.status:4s}, dim_CB={q.dim_cb()}, "
        f"dim_HB={q.dim_hb()}, excess={mqtools.compute_excess(q)}"
    )
    assert mqtools.classify_quiver(q) == q.status

assert q_t_so6.is_good and q_t_usp4.is_good
assert q_t_so5.is_bad and q_t_uspp4.is_bad

# Silent batch inspection on 'Bad' T[SO(5)] via warn=False / mute_warnings():
with mqtools.mute_warnings():
    bad_dims = (q_t_so5.coulomb_dim, q_t_so5.higgs_dim)
assert bad_dims == (4, 4)
assert mqtools.dim_hb(q_t_so5, warn=False) == 4

# Unified dispatcher and Quiver factory aliases
assert mqtools.t_rho_sigma(algebra="SO(6)").is_isomorphic(q_t_so6)
assert mqtools.Quiver.t_so_even(6).is_isomorphic(q_t_so6)
assert mqtools.Quiver.t_so_odd(5).is_isomorphic(q_t_so5)
assert mqtools.Quiver.t_usp(4).is_isomorphic(q_t_usp4)
assert mqtools.Quiver.t_usp_prime(4).is_isomorphic(q_t_uspp4)

mqtools.plot_quivers(
    {
        "T[SO(6)] (Good)": q_t_so6,
        "T[SO(5)] (Bad)": q_t_so5,
        "T[USp(4)] (Good)": q_t_usp4,
        "T[USp'(4)] (Bad)": q_t_uspp4,
    },
    label="excess",
    node_size=480,
    font_size=7,
    title="Section 5.1: Orthosymplectic T[G] Families & Node Excess",
)

# %% [markdown]
# ## 6. Orthosymplectic 3d Mirror Symmetry, Magnetic Lattices & $\mathrm{USp}'$
#
# Under S-duality of Type IIB orientifold brane configurations, $3\text{d}$
# mirror symmetry exchanges $\rho \leftrightarrow \sigma$ while mapping $G$ to
# its Langlands dual $G^\vee$:
#
# $$\begin{equation}
# T_\rho^\sigma[\mathrm{SO}(2n)] \longleftrightarrow
# T_\sigma^\rho[\mathrm{SO}(2n)], \qquad
# T_\rho^\sigma[\mathrm{SO}(2n+1)] \longleftrightarrow
# T_\sigma^\rho[\mathrm{USp}(2n)].
# \tag{9}
# \end{equation}$$
#
# Evaluating the monopole formula on an orthosymplectic quiver containing
# $\mathrm{SO}(2k)$ gauge nodes requires specifying the global form of the
# gauge group: summing over integer magnetic fluxes $\mathbf{m} \in
# \mathbb{Z}^k$ (`half_integer=False`) corresponds to $\mathrm{SO}(2k)$ (whose
# GNO dual is $\mathrm{SO}(2k)$) and reproduces the Higgs branch of the mirror
# $\mathrm{SO}$ quiver, whereas including half-integer fluxes $\mathbf{m} \in
# (\mathbb{Z} + \frac{1}{2})^k$ (`half_integer=True`, the `mqtools` default for
# $\mathrm{Spin}(2k)$) gauges the discrete magnetic $\mathbb{Z}_2$ and adds
# spinorial monopole states at half-integer powers $t^{k + 1/2}$.
#
# For self-dual $\mathrm{USp}'(2n)$, Appendix E of `arXiv:1410.1548` shows that
# the Higgs branch of $T_\rho^\sigma[\mathrm{USp}'(2n)]$ with $\mathrm{O}(N_j)$
# orthogonal gauge factors coincides with that of
# $T_{\tilde{\rho}}^\sigma[\mathrm{USp}(2n)]$, where $\tilde{\rho} =
# (\rho \sqcup \{1\})_B$ is a $B$-partition of $2n + 1$:
#
# $$\begin{equation}
# \mathcal{M}_{\mathcal{H}}\!\left(
#     T_\rho^\sigma[\mathrm{USp}'(2n)]_{\mathrm{O}}
# \right)
# \cong \mathcal{M}_{\mathcal{H}}\!\left(
#     T_{\tilde{\rho}}^\sigma[\mathrm{USp}(2n)]
# \right)
# \cong \overline{\mathcal{O}}_{\tilde{\rho}^\vee}(\mathfrak{usp}_{2n})
# \cap \mathcal{S}_\sigma, \qquad
# \tilde{\rho} = (\rho \sqcup \{1\})_B.
# \tag{10}
# \end{equation}$$
#
# Because $\mathrm{O}(2m+1) \cong \mathrm{SO}(2m+1) \times \mathbb{Z}_2$ where
# $-I_{2m+1}$ acts by $-1$ on vector half-hypermultiplets ($t^{1/2} \mapsto
# -t^{1/2}$) and trivially on $\mathfrak{so}_{2m+1}$, projecting the
# $\mathrm{SO}(2m+1)$ Higgs series onto integer powers of $t$ isolates the
# exact $\mathrm{O}(2m+1)$-invariant coordinate ring while the half-integer
# terms expose the $\mathbb{Z}_2$-odd $\epsilon$-baryon multiplets.

# %%
# 1. Self-dual SO(6) mirror pair & SO vs Spin magnetic lattices
q_so6_e = mqtools.t_so_even([1, 1, 1, 1, 1, 1], [3, 1, 1, 1])
q_so6_m = mqtools.t_so_even([3, 1, 1, 1], [1, 1, 1, 1, 1, 1])

cb_so6_int = q_so6_e.coulomb_hs(order=4, half_integer=False)
cb_so6_spin = q_so6_e.coulomb_hs(order=4, half_integer=True)
hb_so6_m = q_so6_m.higgs_hs(order=4)

print("CB(T^[3,1^3][SO(6)], SO lattice):  ", cb_so6_int)
print("CB(T^[3,1^3][SO(6)], Spin lattice):", cb_so6_spin)
print("HB(T_[3,1^3][SO(6)]):              ", hb_so6_m)
assert cb_so6_int == hb_so6_m
assert [cb_so6_spin[k] for k in range(5)] == [hb_so6_m[k] for k in range(5)]

mqtools.plot_quivers(
    {
        "Electric T^[3,1^3][SO(6)]": q_so6_e,
        "3d Mirror T_[3,1^3][SO(6)]": q_so6_m,
    },
    label="algebra",
    node_size=480,
    font_size=7,
    title="Section 6.1: Self-Dual SO(6) 3d Mirror Pair",
)

# %%
# 2. Langlands-dual SO(5) <-> USp(4) two-way 3d mirror symmetry & Table 4 check
q_so5_slice = mqtools.t_so_odd([2, 2], [1, 1, 1, 1, 1])
q_usp4_slice = mqtools.t_usp([1, 1, 1, 1, 1], [2, 2])

cb_so5 = q_so5_slice.coulomb_hs(order=4, half_integer=False)
hb_usp4 = q_usp4_slice.higgs_hs(order=4)
cb_usp4 = q_usp4_slice.coulomb_hs(order=4, half_integer=False)
hb_so5 = q_so5_slice.higgs_hs(order=4)

print("CB(T_[2,2][SO(5)]) == HB(T^[2,2][USp(4)]):", cb_so5)
print("CB(T^[2,2][USp(4)]) == HB(T_[2,2][SO(5)]):", cb_usp4)
assert cb_so5 == hb_usp4
assert cb_usp4 == hb_so5

# Reproduce Table 4 of arXiv:1410.1548: regular nilpotent cone N(so(5))
cb_reg_usp4 = q_t_usp4.coulomb_hs(order=4, half_integer=False)
print("CB(T[USp(4)], SO lattice) [arXiv:1410.1548 Table 4]:", cb_reg_usp4)
assert [cb_reg_usp4[k] for k in range(5)] == [1, 10, 54, 210, 659]

mqtools.plot_quivers(
    {
        "T_[2,2][SO(5)]": q_so5_slice,
        "Langlands Mirror T^[2,2][USp(4)]": q_usp4_slice,
    },
    label="algebra",
    node_size=500,
    font_size=7,
    title="Section 6.2: Langlands-Dual SO(5) <-> USp(4) Mirror Pair",
)

# %%
# 3. USp'(6) -> USp(6) Higgs equivalence & O(3) = SO(3) x Z2 baryon projection
rho_p = [4, 2]
rho_tilde = mqtools.collapse_partition(rho_p + [1], "B")
assert rho_tilde == [3, 3, 1]
assert (
    mqtools.spaltenstein_dual(rho_p, "USp_prime")
    == mqtools.spaltenstein_dual(rho_tilde, "B")
    == [2, 2, 2]
)

q_uspp6 = mqtools.t_usp_prime(rho_p, [1, 1, 1, 1, 1, 1])  # SO(3) - [USp(6)]
q_usp6 = mqtools.t_usp(rho_tilde, [1, 1, 1, 1, 1, 1])  # SO(4) - [USp(6)]

hs_uspp6_so3 = q_uspp6.higgs_hs(order=4)
hs_usp6 = q_usp6.higgs_hs(order=4)
o3_even_sector = [hs_uspp6_so3[k] for k in range(5)]

print("HB(T_[4,2][USp'(6)]) with SO(3) gauge:", hs_uspp6_so3)
print("HB(T_[3,3,1][USp(6)]) [orbit [2,2,2]]:", hs_usp6)
print(
    f"SO(3) Z2-odd baryon at t^(3/2): coeff = {hs_uspp6_so3[1.5]} "
    "(dim 14' = Lambda^3_0(6) of USp(6))"
)
assert (
    o3_even_sector
    == [hs_usp6[k] for k in range(5)]
    == [
        1,
        21,
        216,
        1470,
        7539,
    ]
)

mqtools.plot_quivers(
    {
        "T_[4,2][USp'(6)]: SO(3)-[USp(6)]": q_uspp6,
        "T_[3,3,1][USp(6)]: SO(4)-[USp(6)]": q_usp6,
    },
    label="algebra",
    node_size=580,
    font_size=8,
    title="Section 6.3: USp'(6) vs. USp(6) Higgs Branch Equivalence",
)
