"""Tutorial 05: Monopole building blocks and cut-vertex decomposition."""

# %% [markdown]
# # Tutorial 05: Monopole Building Blocks and Cut-Vertex Decomposition
#
# In this tutorial, we examine the algebraic and graph-theoretic building
# blocks that underlie `q.coulomb_hs(...)` (and
# `hilbert_series_coulomb_branch`). Rather than treating the Coulomb branch
# computation as a black box, `mqtools` provides direct access to Weyl-ordered
# magnetic weight lattices, local and link conformal dimensions, residual
# Casimir prefactors, and cut-vertex branch factorizations.
#
# ## 1. Weyl-Ordered GNO Magnetic Weight Lattices
#
# Let us first consider a unitary gauge group $\mathrm{U}(N)$ of rank $r = N$,
# whose Goddard--Nuyts--Olive (GNO) magnetic weight lattice
# $\Gamma_{\mathrm{U}(N)^\vee} \cong \mathbb{Z}^N$ is permuted by the Weyl
# group $\mathcal{W}_{\mathrm{U}(N)} \cong S_N$. Since both the conformal
# dimension $\Delta(\mathbf{m})$ and the topological fugacity monomial
# $z^{\sum_{a=1}^N m_a}$ are invariant under $S_N$, `generate_fluxes(rank=r,
# max_flux=M)` enumerates only the $\binom{2M + r}{r}$ ordered tuples in the
# dominant Weyl chamber
# $$
# \Gamma_{\mathrm{U}(N)^\vee} / S_N =
# \left\{
#   (m_1, m_2, \dots, m_N) \in \mathbb{Z}^N
#   \;\middle|\;
#   M \ge m_1 \ge m_2 \ge \cdots \ge m_N \ge -M
# \right\} \, , \tag{1}
# $$
# instead of scanning all $(2M + 1)^r$ points of $[-M, M]^r$. For other
# classical gauge groups, the dominant chamber imposes $\sum_{a=1}^N m_a = 0$
# for $\mathrm{SU}(N)$, $m_r \ge 0$ for $\mathrm{USp}(2r)$ and
# $\mathrm{SO}(2r+1)$, and $m_{r-1} \ge |m_r|$ for $\mathrm{SO}(2r)$ with
# $r \ge 2$.

# %%
import sympy as sp

from mqtools import (
    Quiver,
    affine_dynkin_quiver,
    decompose_branches,
    delta_contribution,
    estimate_hs_complexity,
    find_cut_vertices,
    generate_fluxes,
    get_best_cut_vertex,
    group_isomorphic_branches,
    local_monopole_dim_2x,
    mixing_dim_2x,
    mute_warnings,
    plot_quivers,
    prefactor,
    prefactor_series_2x,
    symbols,
)


q_tsu3 = Quiver("1 - 2 - [3]")
fluxes_u1_m2 = list(generate_fluxes(rank=1, max_flux=2))
fluxes_u2_m1 = list(generate_fluxes(rank=2, max_flux=1))
fluxes_u3_m2 = list(generate_fluxes(rank=3, max_flux=2))
fluxes_su2_m2 = [m for m in generate_fluxes(rank=2, max_flux=2) if sum(m) == 0]
fluxes_usp4_m1 = [m for m in generate_fluxes(rank=2, max_flux=1) if m[-1] >= 0]
fluxes_so4_m1 = [
    m for m in generate_fluxes(rank=2, max_flux=1) if m[-2] >= abs(m[-1])
]

print(f"U(1), M=2 (5 vs 5^1=5)      : {fluxes_u1_m2}")
print(f"U(2), M=1 (6 vs 3^2=9)      : {fluxes_u2_m1}")
print(
    f"U(3), M=2 ({len(fluxes_u3_m2)} vs 5^3=125)  : "
    f"first 5 = {fluxes_u3_m2[:5]}"
)
print(f"SU(2), M=2 (traceless)      : {fluxes_su2_m2}")
print(f"USp(4)/SO(5) vs SO(4), M=1  : {fluxes_usp4_m1} | {fluxes_so4_m1}")
q_tsu3  # noqa: B018

# %% [markdown]
# ## 2. Additive Node-Local and Edge-Mixing Conformal Dimensions
#
# In the Cremonesi--Hanany--Zaffaroni monopole formula, twice the conformal
# dimension $2\Delta(\mathbf{m})$ of a magnetic flux configuration
# $\mathbf{m} = \{\mathbf{m}_u\}_{u \in V_G}$ decomposes into local node terms
# and pairwise gauge--gauge link terms as
# $$
# 2\Delta(\mathbf{m}) =
# \sum_{u \in V_G} 2\Delta_{\text{local}}(u, \mathbf{m}_u)
# + \sum_{(u, v, w) \in E_G} 2\Delta_{\text{mix}}(\mathbf{m}_u, \mathbf{m}_v; w)
# \, , \tag{2}
# $$
# where `local_monopole_dim_2x(quiver, u, m_u)` sums the flavor and self-loop
# hypermultiplets together with the vector-multiplet root contribution
# $-2\sum_{\alpha \in \Phi^+_u} |\alpha(\mathbf{m}_u)|$, while
# `mixing_dim_2x(m_u, m_v, edge_weight)` gives
# $$
# 2\Delta_{\text{mix}}(\mathbf{m}_u, \mathbf{m}_v; w) =
# w \sum_{a=1}^{r_u} \sum_{b=1}^{r_v} \left|q_u m_{u,a} - q_v m_{v,b}\right|
# \, , \tag{3}
# $$
# for unitary two-node edges carrying an integer multiplicity $w$, a charge
# pair $(q_u, q_v)$, or a triple $(w, q_u, q_v)$.
#
# For orthosymplectic half-hypermultiplets or exceptional two-node edges, one
# can pass the quiver and node indices to `mixing_dim_2x(quiver, u, v, m_u,
# m_v)` (or specify the endpoint algebras and ranks by keyword). On the other
# hand, hyperedges joining three or more gauge nodes enter
# $2\Delta(\mathbf{m})$ through `delta_contribution(quiver, m_map)` rather
# than pairwise link sums.

# %%
sample_fluxes = [
    {0: (0,), 1: (0, 0)},
    {0: (1,), 1: (0, 0)},
    {0: (0,), 1: (1, 0)},
    {0: (1,), 1: (1, 0)},
    {0: (1,), 1: (1, -1)},
    {0: (2,), 1: (2, -1)},
]

for m_cfg in sample_fluxes:
    m0, m1 = m_cfg[0], m_cfg[1]
    loc_0 = local_monopole_dim_2x(q_tsu3, 0, m0)
    loc_1 = local_monopole_dim_2x(q_tsu3, 1, m1)
    mix_01 = mixing_dim_2x(m0, m1, edge_weight=1)
    tot_2x = loc_0 + loc_1 + mix_01
    two_delta = 2 * delta_contribution(q_tsu3, m_cfg)
    print(
        f"m0={str(m0):<4} m1={str(m1):<7} -> loc=({loc_0:2d}, {loc_1:2d}), "
        f"mix={mix_01:2d} | sum={tot_2x:2d} (2*Delta={two_delta:2d})"
    )

mix_cases = [1, 2, (2, 1), (3, 2, 1)]
print(
    "mixing_dim_2x((1,), (1,0), w) :",
    {w: mixing_dim_2x((1,), (1, 0), edge_weight=w) for w in mix_cases},
)
delta_contribution(q_tsu3, {0: (2,), 1: (2, -1)}, grading_var="t")

# %% [markdown]
# ## 3. Conformal Dimensions on Half-Integer, ADHM, and OS Nodes
#
# The function `delta_contribution(quiver, m_map, grading_var=None,
# as_exponent=False)` accepts either sparse node dictionaries (setting omitted
# gauge nodes to zero flux) or ordered flux lists. Depending on the optional
# flags, it returns an integer or rational number by default, a floating-point
# exponent when `as_exponent=True`, or a monomial `SeriesResult` in $t$ when
# `grading_var="t"`. Let us check this on the $2$-instanton $\mathbb{C}^2$ ADHM
# quiver `Quiver("2@ - [1]")`, where the adjoint hypermultiplet cancels the
# $\mathrm{U}(2)$ vector-multiplet root contribution so that only the
# fundamental flavor remains, giving
# $$
# 2\Delta_{\text{ADHM}}(m_1, m_2) =
# |m_1| + |m_2| + \underbrace{2|m_1 - m_2|}_{\text{adj hyper}}
# - \underbrace{2|m_1 - m_2|}_{\text{U}(2)\text{ vector}}
# = |m_1| + |m_2| \, . \tag{4}
# $$

# %%
q_u1_nf3 = Quiver("1 - [3]")
q_adhm = Quiver("2@ - [1]")
q_os = Quiver("SO(4) - [USp(6)]")

d_dict = delta_contribution(q_tsu3, {1: (1, 0)})
d_seq = delta_contribution(q_tsu3, [0, (1, 0)])
d_rat = delta_contribution(q_u1_nf3, {0: 1})
d_flt = delta_contribution(q_u1_nf3, {0: 1}, as_exponent=True)
d_mon = delta_contribution(q_u1_nf3, {0: 1}, grading_var="t")
loc2_adhm = local_monopole_dim_2x(q_adhm, 0, (2, 0))
loc2_os = local_monopole_dim_2x(q_os, 0, (1, 0))

print(f"Sparse dict vs sequence on T[SU(3)] : dict={d_dict}, seq={d_seq}")
print(f"Half-int 1 - [3] at m=1             : exact={d_rat!r}, float={d_flt!r}")
print(f"ADHM 2@ - [1] at m=(2, 0)           : 2*Delta_loc={loc2_adhm}")
print(f"Orthosymplectic SO(4) - [USp(6)]    : 2*Delta_loc={loc2_os}")

plot_quivers(
    {
        "T[SU(3)]: 1_0 - 2_1 - [3]_2": q_tsu3,
        "Half-Int C^2/Z_3: 1 - [3]": q_u1_nf3,
        "ADHM: 2@ - [1]": q_adhm,
        "OS: SO(4) - [USp(6)]": q_os,
    },
    label=["index", "algebra", "algebra", "algebra"],
    node_size=400,
    title="Section 3: Monopole Conformal Dimension Benchmark Quivers",
)
d_mon  # noqa: B018

# %% [markdown]
# ## 4. Residual Gauge Casimir Prefactors
#
# Turning on a magnetic flux $\mathbf{m}_u$ breaks the gauge group $G_u$ to its
# Levi centralizer subgroup $G_u(\mathbf{m}_u) \subset G_u$ and dresses the
# bare monopole operator by the $\mathcal{W}_{G_u(\mathbf{m}_u)}$-invariant
# Casimir operators, whose generating function is given by
# $$
# P_{G_u}(t; \mathbf{m}_u) =
# \prod_{k=1}^{\operatorname{rank}(G_u)}
# \frac{1}{1 - t^{d_k(\mathbf{m}_u)}} \, . \tag{5}
# $$
# In particular, repeated entries in $\mathbf{m}_u$ with multiplicities
# $(n_1, \dots, n_s)$ break $\mathrm{U}(N) \to \prod_{i=1}^s \mathrm{U}(n_i)$
# with degrees $\{1, \dots, n_i\}$ (removing one overall $(1 - t)^{-1}$ factor
# for $\mathrm{SU}(N)$). By contrast, $f_0$ vanishing entries in
# $\mathrm{USp}(2r)$ or $\mathrm{SO}(N)$ leave $\mathrm{USp}(2f_0)$ or
# $\mathrm{SO}(2f_0 + \varepsilon)$ unbroken with degrees $\{2, 4, \dots,
# 2f_0\}$, where $2f_0$ is replaced by the Pfaffian degree $f_0$ for
# $\mathrm{SO}(2f_0)$. In `mqtools`, `prefactor` returns (5) as a rational
# `SeriesResult`, whereas `prefactor_series_2x` expands it on the half-integer
# $t^{1/2}$ grid.

# %%
casimir_cases = [
    ("U(3) unbroken", (0, 0, 0), "U", None),
    ("U(3) -> U(2) x U(1)", (1, 0, 0), "U", None),
    ("U(3) -> U(1)^3", (1, 0, -1), "U", None),
    ("SU(3) unbroken", (0, 0, 0), "SU", None),
    ("USp(4) -> U(1) x USp(2)", (1, 0), "USp", None),
    ("SO(5) unbroken (B2)", (0, 0), "SO", 5),
    ("SO(4) unbroken (D2)", (0, 0), "SO", 4),
    ("SO(2) abelian", (1,), "SO", 2),
]

p_usp_broken = prefactor((1, 0), algebra="USp")
for label, m_vec, alg, n_val in casimir_cases:
    p_rat = prefactor(m_vec, algebra=alg, N=n_val)
    p_2x = prefactor_series_2x(m_vec, order_2x=6, algebra=alg, N=n_val)
    grid_ok = p_rat.to_list(order=3) == [p_2x.get(2 * k, 0) for k in range(4)]
    print(f"{label:<24}: P(t,m)={str(p_rat):<25} | 2x_ok={grid_ok}")

p_usp_broken  # noqa: B018

# %% [markdown]
# ## 5. Manual Monopole Formula Assembly and Balance Warnings
#
# We can now combine `generate_fluxes`, `delta_contribution`, and `prefactor`
# (together with the local and link dimension routines) to assemble the refined
# Coulomb branch Hilbert series of $T[\mathrm{SU}(3)] = \mathfrak{u}(1)_0 -
# \mathfrak{u}(2)_1 - [3]_2$ from the lattice sum
# $$
# \mathrm{HS}_{\mathcal{C}}(t; z_0, z_1) =
# \sum_{m_0 \in \mathbb{Z}}
# \sum_{m_{1,1} \ge m_{1,2}}
# t^{\Delta(m_0, \mathbf{m}_1)}\,
# z_0^{m_0}\, z_1^{m_{1,1} + m_{1,2}}\,
# P_{\mathrm{U}(1)}(t; m_0)\, P_{\mathrm{U}(2)}(t; \mathbf{m}_1) \, . \tag{6}
# $$
#
# Note that these low-level functions do not issue balance warnings, whereas
# `q.coulomb_hs(...)` issues an `MqtoolsWarning` on ugly or bad quivers. One
# can suppress this warning on underbalanced theories such as `[1] - (2)@`
# either by passing `warn=False` or by using `with mute_warnings():`.

# %%
t, z0, z1 = symbols("t z0 z1")
order = 2
manual_series = 0
sectors_le1 = []

for m0 in generate_fluxes(rank=1, max_flux=order):
    loc0_2x = local_monopole_dim_2x(q_tsu3, 0, m0)
    p0_t = prefactor(m0, grading_var=t, algebra="U").expand(order=order)
    for m1 in generate_fluxes(rank=2, max_flux=order):
        delta_2x = (
            loc0_2x
            + local_monopole_dim_2x(q_tsu3, 1, m1)
            + mixing_dim_2x(m0, m1, edge_weight=1)
        )
        if delta_2x <= 2 * order:
            p1_t = prefactor(m1, grading_var=t, algebra="U").expand(
                order=order - (delta_2x // 2)
            )
            t_del = delta_contribution(q_tsu3, {0: m0, 1: m1}, grading_var=t)
            top_z = (z0 ** sum(m0)) * (z1 ** sum(m1))
            manual_series += (t_del * top_z * p0_t * p1_t).expand(order=order)
            if delta_2x <= 2:
                sectors_le1.append((m0, m1, delta_2x // 2))

hs_manual_ref = manual_series.expand(order=order)
hs_kernel_ref = q_tsu3.coulomb_hs(order=order, refined=True)
q_ugly_2inst = Quiver("[1] - (2)@")
with mute_warnings():
    ugly_list = q_ugly_2inst.coulomb_hs(order=2).to_list()

print(f"Delta <= 1 sectors (count={len(sectors_le1)}) : {sectors_le1}")
print(f"Manual == kernel refined series  : {hs_manual_ref == hs_kernel_ref}")
print(
    f"Muted ugly [1]-(2)@ HS (order=2) : {ugly_list} "
    f"(t^1={q_ugly_2inst.coulomb_hs(order=2, warn=False)[1]})"
)
hs_manual_ref  # noqa: B018

# %% [markdown]
# ## 6. Solver Routing Between Frontier DP and Parallel DFS
#
# Before summing over magnetic fluxes, `coulomb_hs` splits tree or star quivers
# along cut-vertices with `decompose_branches` and chooses an algorithm for
# each biconnected block. More precisely, `estimate_hs_complexity` selects
# depth-first search (DFS) when `force_dfs=True`, when fugacity refinement is
# enabled, or when hyperedges connect three or more gauge nodes. Otherwise, it
# strips degree-$1$ leaves and checks the cyclic core cutwidth
# $w_{\text{core}}$, state count $N_{\text{states}}$, and packed frontier bit
# width $B_{\text{frontier}}$ as follows:
# $$
# \text{route}(\mathcal{Q}) =
# \begin{cases}
# \text{DFS (}\texttt{True}\text{)} \, , &
# \text{if } \texttt{force\_dfs} \lor \texttt{refined}
# \lor (w_{\text{core}} > w_{\max})
# \lor (N_{\text{states}} > N_{\max}) \lor (B_{\text{frontier}} > 62) \, , \\
# \text{DP (}\texttt{False}\text{)} \, , & \text{otherwise} \, ,
# \end{cases} \tag{7}
# $$
# where both the dynamic-programming (DP) transfer-matrix algorithm and the DFS
# routine run in parallel over the configured CPU threads using `numba.prange`.

# %%
q_e6 = affine_dynkin_quiver("E6")
q_grid = Quiver(
    [1, 1, 1, 1, 1, 1],
    [(0, 1), (1, 2), (3, 4), (4, 5), (0, 3), (1, 4), (2, 5), (0, 4), (1, 5)],
)

routing_examples = [
    ("T[SU(3)], max_flux=4", estimate_hs_complexity(q_tsu3, max_flux=4)),
    ("Affine E6^(1), max_flux=10", estimate_hs_complexity(q_e6, max_flux=10)),
    (
        "Affine E6^(1), refined=True",
        estimate_hs_complexity(q_e6, max_flux=3, refined=True),
    ),
    (
        "Affine E6^(1), force_dfs=True",
        estimate_hs_complexity(q_e6, max_flux=3, force_dfs=True),
    ),
    (
        "6-node grid, dp_state_threshold=10",
        estimate_hs_complexity(q_grid, max_flux=3, dp_state_threshold=10),
    ),
    (
        "6-node grid, dp_width_threshold=1",
        estimate_hs_complexity(q_grid, max_flux=2, dp_width_threshold=1),
    ),
]
for desc, uses_dfs in routing_examples:
    mode = "DFS" if uses_dfs else "DP"
    print(f"{desc:<36}: uses_dfs={str(uses_dfs):<5} -> {mode}")

plot_quivers(
    {
        "Tree E6^(1) (Cutwidth 1 -> DP)": q_e6,
        "Looped 6-Node Grid (DFS)": q_grid,
    },
    label="index",
    node_size=350,
    title="Section 6: Tree DP versus Biconnected Grid Topologies",
)
q_e6  # noqa: B018

# %% [markdown]
# ## 7. Articulation Nodes, Branch Splitting, and Isomorphism Grouping
#
# Removing an articulation gauge node (cut-vertex) $c \in V_G$ splits a tree or
# star quiver $\mathcal{Q}$ into $B \ge 2$ branches $\mathcal{B}_1, \dots,
# \mathcal{B}_B$ that intersect only at $c$:
# - `find_cut_vertices(quiver)` lists all articulation gauge indices, whereas
#   `get_best_cut_vertex(quiver)` chooses the gauge node maximizing $B$ (or
#   returns `None` on biconnected graphs such as the necklace $A_3^{(1)}$).
# - `decompose_branches(quiver, c)` collects the nodes of each branch
#   $\mathcal{B}_\ell$ together with $c$ and any attached flavor nodes, while
#   `group_isomorphic_branches(quiver, branches)` groups isomorphic legs into
#   equivalence classes `(rep_branch, [map_1, map_2, ...])`.

# %%
q_e7 = affine_dynkin_quiver("E7")
q_e8 = affine_dynkin_quiver("E8")
q_d5 = affine_dynkin_quiver("D5")
q_a3_aff = affine_dynkin_quiver("A3")
q_leg_flav = Quiver("1 - 2 - 1 - [2]")

for name, q_obj in [
    ("E6^(1) (3 equal legs)", q_e6),
    ("E7^(1) (legs 1, 3, 3)", q_e7),
    ("E8^(1) (legs 1, 2, 4)", q_e8),
    ("D5^(1) (double star)", q_d5),
    ("A3^(1) (necklace loop)", q_a3_aff),
    ("1 - 2 - 1 - [2] (flavored leg)", q_leg_flav),
]:
    cvs = sorted(find_cut_vertices(q_obj))
    best = get_best_cut_vertex(q_obj)
    n_cls = (
        len(group_isomorphic_branches(q_obj, decompose_branches(q_obj, best)))
        if best is not None
        else 0
    )
    print(
        f"{name:<32}: cut_vertices={str(cvs):<14} best={best} classes={n_cls}"
    )

plot_quivers(
    {
        "E7^(1) (cv=#3)": q_e7,
        "E8^(1) (cv=#2)": q_e8,
        "A3^(1) (no cv)": q_a3_aff,
        "Flavored Leg 1-2-1-[2]": q_leg_flav,
    },
    layout=["auto", "auto", "circular", "linear"],
    label="index",
    node_size=300,
    font_size=7,
    title="Section 7: Articulation Nodes and Leg Isomorphism Topologies",
)
q_leg_flav  # noqa: B018

# %% [markdown]
# ## 8. Cut-Vertex Factorization on $T_{[2,1,1]}[\mathrm{SU}(4)]$
#
# Fixing the magnetic flux $\mathbf{m}_c$ at a cut-vertex $c \in V_G$ decouples
# the $B$ branches $\mathcal{B}_1, \dots, \mathcal{B}_B$ from one another, so
# that the refined Coulomb branch Hilbert series factorizes as
# $$
# \mathrm{HS}_{\mathcal{C}}(\mathcal{Q}; t, \mathbf{z}) =
# \sum_{\mathbf{m}_c \in \Gamma_{G_c^\vee} / \mathcal{W}_{G_c}}
# t^{\Delta_{\text{local}}(c, \mathbf{m}_c)}\,
# z_c^{\sum m_c}\,
# P_{G_c}(t; \mathbf{m}_c)
# \prod_{\ell=1}^{B}
# Z_{\mathcal{B}_\ell}\!\left(t, \mathbf{z}_{\mathcal{B}_\ell} \mid
# \mathbf{m}_c\right) \, . \tag{8}
# $$
# Let us illustrate this factorization on $T_{[2,1,1]}[\mathrm{SU}(4)] =
# \mathfrak{u}(1)_0 - \mathfrak{u}(2)_1([2]_3) - \mathfrak{u}(1)_2$. Here,
# `group_isomorphic_branches` places the two outer legs `{0, 1}` and `{1, 2}`
# into a single isomorphism class of multiplicity $2$. Hence, computing
# $Z_{\text{leg}}(t, z_0 \mid \mathbf{m}_1)$ once per central flux
# $\mathbf{m}_1$ and substituting $z_0 \mapsto z_2$ reproduces the full
# refined series.

# %%
q_star = Quiver("1 - 2([2]) - 1")
cv_star = get_best_cut_vertex(q_star)
rep_branch_star, leg_mappings_star = group_isomorphic_branches(
    q_star, decompose_branches(q_star, cv_star)
)[0]

t, z0, z1, z2 = symbols("t z0 z1 z2")
leaf_z = {0: z0, 2: z2}
order_star = 2
factorized_total = 0

for m_c in generate_fluxes(rank=2, max_flux=order_star):
    loc_c_2x = local_monopole_dim_2x(q_star, cv_star, m_c)
    leg_order = order_star + max(0, (-loc_c_2x + 1) // 2)
    p_c = prefactor(m_c, grading_var=t, algebra="U").expand(order=order_star)
    z_rep_leg = 0
    for m_leaf in generate_fluxes(rank=1, max_flux=order_star):
        leg_2x = local_monopole_dim_2x(q_star, 0, m_leaf) + mixing_dim_2x(
            m_leaf, m_c, edge_weight=1
        )
        if leg_2x <= 2 * order_star - loc_c_2x:
            p_leaf = prefactor(m_leaf, grading_var=t, algebra="U").expand(
                order=leg_order
            )
            z_rep_leg += (
                (t ** sp.Rational(leg_2x, 2)) * (z0 ** sum(m_leaf)) * p_leaf
            )
    if z_rep_leg == 0:
        continue
    prod_legs = 1
    for mp in leg_mappings_star:
        leaf_id = next(k for k, v in mp.items() if v == 0)
        prod_legs = (prod_legs * z_rep_leg.subs(z0, leaf_z[leaf_id])).expand(
            order=leg_order
        )
    factorized_total += (
        (t ** sp.Rational(loc_c_2x, 2)) * (z1 ** sum(m_c)) * p_c * prod_legs
    ).expand(order=order_star)

hs_star_factorized = factorized_total.expand(order=order_star)
hs_star_kernel = q_star.coulomb_hs(order=order_star, refined=True)
print(f"Single leg class {sorted(rep_branch_star)} x {len(leg_mappings_star)}")
unref_star = hs_star_factorized.unrefine().to_list()
print(f"Unrefined coeffs (dim su(4)=15) : {unref_star}")
print(
    f"Factorized == kernel refined    : {hs_star_factorized == hs_star_kernel}"
)
q_star.plot(label="index", figsize=(5.0, 3.0), node_size=440, font_size=8)
hs_star_factorized  # noqa: B018

# %% [markdown]
# ## 9. High-Rank Frontier DP Beyond 64 Cumulative Bits
#
# On high-rank tree quivers such as affine $D_6^{(1)}$ ($\dim_{\mathbb{H}}
# \mathcal{C} = 16$, with global symmetry $\mathfrak{so}(12)$ of dimension
# $66$), the total lattice bit width $\sum_{u \in V_G} \lceil \log_2(|\Gamma_u|
# + 1) \rceil$ exceeds $64$ bits. Since degree-$1$ leaves are contracted
# bottom-up into the transfer tables of their parent nodes before advancing
# along the spine, the active DP frontier keeps at most one open boundary node
# (`max_frontier_bits <= 62`) and computes the Hilbert series of the minimal
# nilpotent orbit of $\mathfrak{so}(12)$,
# $$
# \mathrm{HS}_{\overline{\mathcal{O}}_{\min}(\mathfrak{so}_{12})}(t) =
# 1 + 66 t + 1638 t^2 + 23100 t^3 + 222156 t^4 + 1613898 t^5 + \mathcal{O}(t^6)
# \, , \tag{9}
# $$
# without falling back to an exponential DFS scan.

# %%
q_d6_aff = affine_dynkin_quiver("D6")
uses_dfs_d6 = estimate_hs_complexity(q_d6_aff, max_flux=5)
hs_d6_aff = q_d6_aff.coulomb_hs(order=5, max_flux=5)

print(
    f"Affine D6^(1) (dim_cb={q_d6_aff.dim_cb}) | "
    f"uses_dfs={uses_dfs_d6} (routes to leaf-peeling DP)"
)
print(f"Coulomb HS coefficients (order=5) : {hs_d6_aff.to_list()}")
hs_d6_aff  # noqa: B018

# %% [markdown]
# ## 10. Rank-2 Tensor and Determinant Self-Loop Contributions
#
# Beyond adjoint hypermultiplets, `local_monopole_dim_2x` and
# `delta_contribution` also compute rank-$2$ tensor and determinant self-loop
# hypermultiplets on unitary and orthosymplectic gauge nodes according to
# $$
# 2\Delta_{\text{asym}}^{\mathrm{U}(N)}(\mathbf{m}) =
# \sum_{a < b} |m_a + m_b| \, , \qquad
# 2\Delta_{\text{sym}}^{\mathrm{U}(N)}(\mathbf{m}) =
# \sum_{a \le b} |m_a + m_b| \, , \qquad
# 2\Delta_{\det}^{\mathrm{U}(N)}(\mathbf{m}) =
# \left|q \sum_{a=1}^N m_a\right| \, , \tag{10}
# $$
# whereas symmetric self-loops on $\mathrm{SO}(N)$ include the doubled diagonal
# weights $\sum_a |2 m_a|$, which are absent for antisymmetric
# $\mathrm{USp}(2r)$ self-loops.

# %%
q_usp4_adj = Quiver.from_string("USp(4)@adj")
q_usp4_asym = Quiver.from_string("USp(4)@asym")
q_u2_asym = Quiver(
    ["U(2)", "[U(4)]"],
    [(0, 0, (1, 1, 1, "antisymmetric")), (0, 1, 1)],
)
q_so3_sym = Quiver(
    ["SO(3)", "[USp(4)]"],
    [(0, 0, (1, 1, 1, "symmetric")), (0, 1, 1)],
)
q_u3_det = Quiver(
    ["U(3)", "[U(6)]"],
    [(0, 0, (1, 1, 1, "determinant")), (0, 1, 1)],
)

print(
    f"USp(4)@adj vs @asym at m=(2, 1)    : "
    f"Delta_adj={delta_contribution(q_usp4_adj, {0: (2, 1)})}, "
    f"Delta_asym={delta_contribution(q_usp4_asym, {0: (2, 1)})}"
)
print(
    f"U(2)@asym + [U(4)] at m=(1, 0)     : "
    f"2*Delta={local_monopole_dim_2x(q_u2_asym, 0, (1, 0))}, "
    f"Delta={delta_contribution(q_u2_asym, {0: (1, 0)}, as_exponent=True)}"
)
det_del = delta_contribution(q_u3_det, {0: (1, 0, 0)}, as_exponent=True)
print(
    f"SO(3)@sym + [USp(4)] at m=(1,)     : "
    f"2*Delta={local_monopole_dim_2x(q_so3_sym, 0, (1,))} | "
    f"U(3)@det at (1,0,0): Delta={det_del}"
)
q_u2_asym  # noqa: B018
