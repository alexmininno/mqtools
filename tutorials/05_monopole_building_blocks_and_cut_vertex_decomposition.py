"""Tutorial 05: Monopole building blocks and cut-vertex decomposition."""

# %% [markdown]
# # Tutorial 05: Monopole Building Blocks and Cut-Vertex Decomposition
#
# We examine here the routines for magnetic lattices, conformal dimensions, and
# cut-vertex factorization used by `q.coulomb_hs`, assembling the monopole sum
# on the Coulomb branch step by step.
#
# ## 1. GNO Magnetic Lattices and Weyl Chambers
#
# Let us first consider a unitary gauge group $\mathrm{U}(N)$ of rank $r = N$.
# Its Goddard--Nuyts--Olive (GNO) coweight lattice
# $\Gamma_{\mathrm{U}(N)^\vee} \cong \mathbb{Z}^N$ carries an $S_N$ Weyl action
# preserving both $\Delta(\mathbf{m})$ and $z^{\sum_{a=1}^N m_a}$, so
# `generate_fluxes` enumerates only the $\binom{2M + r}{r}$ ordered tuples in
# the dominant Weyl chamber
# $$
# \Gamma_{\mathrm{U}(N)^\vee} / S_N =
# \left\{
#   (m_1, m_2, \dots, m_N) \in \mathbb{Z}^N
#   \;\middle|\;
#   M \ge m_1 \ge m_2 \ge \cdots \ge m_N \ge -M
# \right\} \, , \tag{1}
# $$
# rather than scanning all $(2M + 1)^r$ points of $[-M, M]^r$. Other classical
# groups restrict this chamber further. For $\mathrm{SU}(N)$ one imposes the
# traceless condition $\sum_{a=1}^N m_a = 0$, whereas $\mathrm{USp}(2r)$ and
# $\mathrm{SO}(2r+1)$ require $m_r \ge 0$. Even orthogonal groups
# $\mathrm{SO}(2r)$ (with $r \ge 2$) instead satisfy $m_{r-1} \ge |m_r|$.

# %%
import sympy as sp

import mqtools as mq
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
# ## 2. Node and Edge Contributions to the Conformal Dimension
#
# In the monopole formula (`arXiv:1309.2657`), twice the conformal dimension
# $2\Delta(\mathbf{m})$ of a flux configuration
# $\mathbf{m} = \{\mathbf{m}_u\}_{u \in V_G}$ splits into node and edge terms,
# $$
# 2\Delta(\mathbf{m}) =
# \sum_{u \in V_G} 2\Delta_{\text{local}}(u, \mathbf{m}_u)
# + \sum_{(u, v, w) \in E_G} 2\Delta_{\text{mix}}(\mathbf{m}_u, \mathbf{m}_v; w)
# \, , \tag{2}
# $$
# where `local_monopole_dim_2x` sums the attached flavor or self-loop matter
# together with the root sum $-2\sum_{\alpha \in \Phi^+_u}
# |\alpha(\mathbf{m}_u)|$ from the vector multiplet. For an edge between two
# unitary nodes, `mixing_dim_2x` gives
# $$
# 2\Delta_{\text{mix}}(\mathbf{m}_u, \mathbf{m}_v; w) =
# w \sum_{a=1}^{r_u} \sum_{b=1}^{r_v} \left|q_u m_{u,a} - q_v m_{v,b}\right|
# \, , \tag{3}
# $$
# where $w$ is the multiplicity of the edge and $(q_u, q_v)$ are the abelian
# charges (with $q_u = q_v = 1$ for an integer weight $w$).
#
# Orthosymplectic half-hypermultiplets and exceptional links pass the quiver
# and endpoint indices to `mixing_dim_2x`, while hyperedges coupling three or
# more nodes enter through `delta_contribution`.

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
# ## 3. Conformal Dimensions on ADHM and Orthosymplectic Quivers
#
# The function `delta_contribution` accepts either a dictionary of node fluxes
# (defaulting omitted gauge nodes to zero) or a list of fluxes, returning
# $\Delta(\mathbf{m})$ as an integer or rational number (`as_exponent=True`
# converts it to a float, and `grading_var="t"` returns $t^{\Delta(\mathbf{m})}$
# as a `SeriesResult`). Matter in the adjoint representation simplifies this
# sum on ADHM quivers. For the $2$-instanton quiver `Quiver("2@ - [1]")` on
# $\mathbb{C}^2$, in particular, the loop cancels the root sum of the
# $\mathrm{U}(2)$ vector multiplet so that only the fundamental hypermultiplet
# contributes,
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
# ## 4. Casimir Factors of the Unbroken Gauge Group
#
# A magnetic flux $\mathbf{m}_u$ breaks $G_u$ to its Levi subgroup
# $G_u(\mathbf{m}_u) \subseteq G_u$ and dresses the monopole operator with
# Casimir invariants of the scalars in the unbroken vector multiplet, whose
# generating factor reads
# $$
# P_{G_u}(t; \mathbf{m}_u) =
# \prod_{k=1}^{\operatorname{rank}(G_u)}
# \frac{1}{1 - t^{d_k(\mathbf{m}_u)}} \, . \tag{5}
# $$
# Here, $d_k(\mathbf{m}_u)$ are the Casimir degrees of $G_u(\mathbf{m}_u)$.
# Whenever $\mathbf{m}_u$ has repeated entries with multiplicities $(n_1,
# \dots, n_s)$, $\mathrm{U}(N)$ breaks to $\prod_{i=1}^s \mathrm{U}(n_i)$
# (dropping one trace of degree $1$ for $\mathrm{SU}(N)$) and contributes
# degrees $\{1, \dots, n_i\}$ per block. Zero entries behave in a distinct way
# for orthosymplectic groups. When $f_0$ components vanish on a symplectic or
# orthogonal node, the unbroken subgroup at the origin contributes even degrees
# $\{2, 4, \dots, 2f_0\}$, except that $\mathrm{SO}(2f_0)$ replaces the top
# degree $2f_0$ by the Pfaffian of degree $f_0$. For abelian $\mathrm{SO}(2)$,
# the single Casimir degree is $d_1 = 1$. We compute (5) as a rational fraction
# with `prefactor` and on the $t^{1/2}$ grid with `prefactor_series_2x`.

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
# ## 5. Assembling the Monopole Sum on $T[\mathrm{SU}(3)]$
#
# We can now combine these conformal dimensions and Casimir factors to sum the
# refined Hilbert series on the Coulomb branch of $T[\mathrm{SU}(3)] =
# \mathrm{U}(1)_0 - \mathrm{U}(2)_1 - [\mathrm{U}(3)]_2$,
# $$
# \mathrm{HS}_{\mathcal{C}}(t; z_0, z_1) =
# \sum_{m_0 \in \mathbb{Z}}
# \sum_{m_{1,1} \ge m_{1,2}}
# t^{\Delta(m_0, \mathbf{m}_1)}\,
# z_0^{m_0}\, z_1^{m_{1,1} + m_{1,2}}\,
# P_{\mathrm{U}(1)}(t; m_0)\, P_{\mathrm{U}(2)}(t; \mathbf{m}_1) \, . \tag{6}
# $$
#
# These routines do not check node balance. Since `q.coulomb_hs` issues an
# `MqtoolsWarning` on ugly or bad quivers, one can silence that warning with
# `warn=False` or `mute_warnings()`.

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
# ## 6. Dynamic Programming vs. Depth-First Search
#
# The helper `estimate_hs_complexity` determines whether `coulomb_hs` sums over
# magnetic fluxes by dynamic programming (DP, returning `False`) or by
# depth-first search (DFS) with branch pruning (returning `True`).
#
# Unrefined series without multi-vertex hyperedges contract leaves of degree
# $1$ into their neighboring gauge nodes and use DP whenever the cutwidth and
# state count of the cyclic core stay within `dp_width_threshold` and
# `dp_state_threshold`. Setting `refined=True` or `force_dfs=True` (or
# exceeding either bound) switches the sum to DFS.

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
# ## 7. Cut-Vertices and Isomorphic Leg Grouping
#
# A cut-vertex $c \in V_G$ splits a tree-like or star-shaped quiver
# $\mathcal{Q}$ into $B \ge 2$ branches $\mathcal{B}_1, \dots, \mathcal{B}_B$
# meeting only at $c$. We find all such gauge nodes with `find_cut_vertices`.
# `get_best_cut_vertex` picks the vertex maximizing $B$ (returning `None` on
# necklace quivers such as $A_3^{(1)}$), after which `decompose_branches`
# separates each branch $\mathcal{B}_\ell$ together with its attached flavors
# and `group_isomorphic_branches` groups identical legs so that each class is
# computed only once.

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
# the $B$ branches, so the refined Hilbert series on the Coulomb branch
# factorizes as
# $$
# \mathrm{HS}_{\mathcal{C}}(\mathcal{Q}; t, \mathbf{z}) =
# \sum_{\mathbf{m}_c \in \Gamma_{G_c^\vee} / \mathcal{W}_{G_c}}
# t^{\Delta_{\text{local}}(c, \mathbf{m}_c)}\,
# z_c^{\sum m_c}\,
# P_{G_c}(t; \mathbf{m}_c)
# \prod_{\ell=1}^{B}
# Z_{\mathcal{B}_\ell}\!\left(t, \mathbf{z}_{\mathcal{B}_\ell} \mid
# \mathbf{m}_c\right) \, , \tag{7}
# $$
# where $Z_{\mathcal{B}_\ell}$ sums over the fluxes of $\mathcal{B}_\ell
# \setminus \{c\}$ at fixed $\mathbf{m}_c$.
#
# Let us check (7) on $T_{[2,1,1]}[\mathrm{SU}(4)] = \mathrm{U}(1)_0 -
# \mathrm{U}(2)_1([\mathrm{U}(2)]_3) - \mathrm{U}(1)_2$. The two outer legs
# $\{0, 1\}$ and $\{1, 2\}$ belong to one isomorphism class of multiplicity $2$
# around the central junction $c = 1$. Hence, we compute the leg series
# $Z_{\text{leg}}(t, z_0 \mid \mathbf{m}_1)$ once per central flux
# $\mathbf{m}_1$ and substitute $z_0 \mapsto z_2$ on the second leg.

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
# ## 9. Leaf Contraction on High-Rank Trees ($D_6^{(1)}$)
#
# Contracting leaves of degree $1$ into their neighboring gauge nodes sums one
# node at a time along the spine of a tree quiver. We verify this on affine
# $D_6^{(1)}$ ($\dim_{\mathbb{H}}\mathcal{M}_{\mathcal{C}} = 16$, where
# $\Delta = 1$ monopoles enhance the topological symmetry to
# $\mathfrak{so}_{12}$ of dimension $66$), whose series on the minimal
# nilpotent orbit reads
# $$
# \mathrm{HS}_{\overline{\mathcal{O}}_{\min}(\mathfrak{so}_{12})}(t) =
# 1 + 66 t + 1638 t^2 + 23100 t^3 + 222156 t^4 + 1613898 t^5 + \mathcal{O}(t^6)
# \, , \tag{8}
# $$
# without enumerating the full magnetic lattice.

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
# ## 10. Tensor and Determinant Hypermultiplets
#
# Self-loop matter is not restricted to the adjoint representation. Both
# `local_monopole_dim_2x` and `delta_contribution` also support hypermultiplets
# in rank-$2$ tensor or determinant representations, which contribute
# $$
# 2\Delta_{\text{asym}}^{\mathrm{U}(N)}(\mathbf{m}) =
# \sum_{a < b} |m_a + m_b| \, , \qquad
# 2\Delta_{\text{sym}}^{\mathrm{U}(N)}(\mathbf{m}) =
# \sum_{a \le b} |m_a + m_b| \, , \qquad
# 2\Delta_{\det}^{\mathrm{U}(N)}(\mathbf{m}) =
# \left|q \sum_{a=1}^N m_a\right| \, , \tag{9}
# $$
# on a unitary gauge node of rank $N$. For orthosymplectic nodes, symmetric
# $\mathrm{SO}(N)$ tensors include the weights $\pm 2 m_a$, whereas
# antisymmetric $\mathrm{USp}(2r)$ tensors omit them.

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

# %% [markdown]
# ## 11. Fractional Weyl-Chamber Cosets and Shifted Baryonic Traces
#
# Let us now turn to fractional magnetic lattices (`flux_scale=k`), where a
# central $\mathbb{Z}_k$ quotient shifts the coweights onto
# $\mathbf{m} = \mathbf{M} / k$ with `flux_residue`
# $r \in \{0, \dots, k - 1\}$. In each coset, `mq.generate_fluxes` returns
# `sympy.Rational` tuples in
# $$
# \Gamma_{\mathrm{U}(N)^\vee}^{(k, r)} / S_N =
# \left\{
#   \mathbf{m} = \frac{\mathbf{M}}{k} \in
#   \left(\mathbb{Z} + \frac{r}{k}\right)^N
#   \;\middle|\;
#   k M \ge M_1 \ge \cdots \ge M_N \ge -k M \, , \quad
#   M_a \equiv r \pmod{k}
# \right\} \, , \tag{10}
# $$
# and on `"SU"` nodes we also impose $\sum_{a=1}^N M_a = T$ using
# `trace_target=T`. For $T = 0$, we obtain the traceless $\mathrm{PSU}(N)$
# cosets, whereas $T = k N m_B \neq 0$ fixes the background baryonic
# $\mathrm{U}(1)_B$ flux sector $m_B \in \mathbb{Z}$ used by `baryonic_flux` in
# `coulomb_hs`.
#
# Let us compare the $\mathbb{Z}_3$ coset $r = 1$ with shifted `"SU"` baryonic
# sectors below.

# %%
fluxes_u2_z3 = list(mq.generate_fluxes(2, 1, flux_scale=3, flux_residue=1))
fluxes_psu3_z3 = list(
    mq.generate_fluxes(
        2,
        1,
        algebra="SU",
        N=3,
        global_form="PSU",
        flux_scale=3,
        flux_residue=1,
    )
)
fluxes_su3_bary1 = list(
    mq.generate_fluxes(2, 2, algebra="SU", N=3, trace_target=3)
)
fluxes_su3_z3_bary = list(
    mq.generate_fluxes(
        2,
        1,
        algebra="SU",
        N=3,
        global_form="PSU",
        flux_scale=3,
        flux_residue=1,
        trace_target=-3,
    )
)
q_bary_su2 = Quiver("[4]-(SU(2))")
hs_bary_mb1 = q_bary_su2.coulomb_hs(order=2, baryonic_flux={1: 1})

print(f"U(2) Z_3 coset (k=3, r=1)          : {fluxes_u2_z3}")
print(f"PSU(3) Z_3 coset (k=3, r=1, T=0)   : {fluxes_psu3_z3}")
print(f"SU(3) baryonic m_B=1 (T=3)         : {fluxes_su3_bary1}")
print(f"SU(3) Z_3 shifted trace (k=3, T=-3): {fluxes_su3_z3_bary}")
print(f"[4]-(SU(2)) sector m_B=1 HS        : {hs_bary_mb1}")
hs_bary_mb1  # noqa: B018
