"""Tutorial 05: Monopole building blocks and cut-vertex decomposition."""

# %% [markdown]
# # Tutorial 05: Monopole Building Blocks and Cut-Vertex Decomposition
#
# > **Execution Setup (`uv` Virtual Environment)**: To run this notebook in
# > JupyterLab, classic Jupyter Notebook, or an IDE (VS Code, Cursor,
# > Antigravity, PyCharm), select the **"Python 3 (mqtools)"** kernel or point
# > the notebook interpreter to `./.venv/bin/python` (register the kernel once
# > via `uv run python -m ipykernel install --user --name mqtools`, or launch
# > `uv run --with jupyterlab jupyter lab`; see `00_configure_mqtools.ipynb`).
# > To execute the companion script from the terminal, run:
# > ```bash
# > uv run python \
# >   tutorials/05_monopole_building_blocks_and_cut_vertex_decomposition.py
# > ```
#
# The high-level Coulomb branch evaluator `q.coulomb_hs(...)` (and
# `hilbert_series_coulomb_branch(q, ...)`) assembles its graded expansion from
# modular algebraic and graph-theoretic building blocks exported at the root
# `mqtools` namespace. Calling these primitives exposes the individual
# contributions of GNO magnetic fluxes, Casimir prefactors, and cut-vertex leg
# factorizations, allowing users or automated workflows to construct custom
# lattice sums, complexity filters, or partial branch factorizations without
# re-implementing the underlying root-space or graph-traversal machinery.
#
# This tutorial is organized into two blocks:
#
# 1. **Block 1 (Monopole Flux Lattices, Conformal Dimensions & Casimir
#    Factors)**: Enumerating Weyl-ordered magnetic weight lattices via
#    `generate_fluxes`, decomposing twice the monopole conformal dimension
#    $2\Delta(\mathbf{m})$ into node-local terms (`local_monopole_dim_2x`) and
#    pairwise edge-mixing terms (`mixing_dim_2x`) whose sum equals
#    $2\,\text{delta\_contribution}(\mathcal{Q}, \mathbf{m})$, evaluating
#    residual gauge group Casimir factors via `prefactor` and
#    `prefactor_series_2x`, and assembling the refined Coulomb branch Hilbert
#    series of $T[\mathrm{SU}(3)]$ from scratch.
# 2. **Block 2 (Cut-Vertex Decomposition, Branch Isomorphism Grouping & Solver
#    Routing)**: Predicting Dynamic Programming (DP) versus parallel
#    Depth-First Search (DFS) execution via `estimate_hs_complexity`, locating
#    articulation gauge nodes via `find_cut_vertices` and
#    `get_best_cut_vertex`, splitting star-shaped quivers into leg subquivers
#    via `decompose_branches`, deduplicating identical legs into isomorphism
#    classes via `group_isomorphic_branches`, and reconstructing the refined
#    Coulomb branch Hilbert series of $T_{[2,1,1]}[\mathrm{SU}(4)]$ from a
#    single representative leg.

# %%
# Copy-paste friendly top-level mqtools preamble (no submodule imports needed)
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


# %% [markdown]
# ## Block 1: Monopole Flux Lattices, Conformal Dimensions & Casimir Factors
#
# ### 1.1 Weyl-Ordered GNO Magnetic Lattices (`generate_fluxes`)
#
# For a unitary gauge group $\mathrm{U}(N)$ of rank $r = N$, the
# Goddard--Nuyts--Olive (GNO) magnetic weight lattice
# $\Gamma_{\mathrm{U}(N)^\vee} \cong \mathbb{Z}^N$ is permuted by the Weyl group
# $\mathcal{W}_{\mathrm{U}(N)} \cong S_N$. Because both the conformal dimension
# $\Delta(\mathbf{m})$ and the topological fugacity weight
# $z^{\sum_{a=1}^N m_a}$ are symmetric under $S_N$, the monopole sum restricts
# to a single dominant Weyl chamber truncated at $|m_a| \le M =
# \text{max\_flux}$, namely
# $$
# \Gamma_{\text{U}(N)^\vee} / S_N =
# \left\{
#   (m_1, m_2, \dots, m_N) \in \mathbb{Z}^N
#   \;\middle|\;
#   M \ge m_1 \ge m_2 \ge \cdots \ge m_N \ge -M
# \right\}\,.
# \tag{1}
# $$
# Whereas the unrestricted hypercube $[-M, M]^r$ contains $(2M+1)^r$ lattice
# points, `generate_fluxes(rank=r, max_flux=M)` yields only the
# $\binom{2M + r}{r}$ Weyl-ordered tuples. For non-unitary gauge groups,
# additional Weyl chamber constraints filter this sequence:
# - $\mathrm{SU}(N)$: tracelessness $\sum_{a=1}^N m_a = 0$,
# - $\mathrm{USp}(2r)$ and $\mathrm{SO}(2r+1)$ ($\mathcal{W} = S_r \ltimes
#   \mathbb{Z}_2^r$): $m_r \ge 0$, and
# - $\mathrm{SO}(2r)$ ($r \ge 2$, $\mathcal{W} = S_r \ltimes
#   \mathbb{Z}_2^{r-1}$): $m_{r-1} \ge |m_r|$.

# %%
# 1. Inspect Weyl-ordered flux lattices for U(1), U(2), and U(3):
fluxes_u1_m2 = list(generate_fluxes(rank=1, max_flux=2))
fluxes_u2_m1 = list(generate_fluxes(rank=2, max_flux=1))
fluxes_u3_m2 = list(generate_fluxes(rank=3, max_flux=2))

print("1. Weyl-ordered U(N) flux lattices via generate_fluxes(rank, max_flux):")
print(
    f"  rank=1, max_flux=2 (count={len(fluxes_u1_m2)}, full=(2*2+1)^1=5):\n"
    f"    {fluxes_u1_m2}"
)
print(
    f"  rank=2, max_flux=1 (count={len(fluxes_u2_m1)}, full=(2*1+1)^2=9):\n"
    f"    {fluxes_u2_m1}"
)
print(
    f"  rank=3, max_flux=2 (count={len(fluxes_u3_m2)}, "
    f"full=(2*2+1)^3=125): first 6 = {fluxes_u3_m2[:6]}"
)

# 2. Filtering generate_fluxes into SU(N), USp(2r)/SO(2r+1), and SO(2r) chambers
fluxes_su2_m2 = [m for m in generate_fluxes(rank=2, max_flux=2) if sum(m) == 0]
fluxes_usp4_m1 = [m for m in generate_fluxes(rank=2, max_flux=1) if m[-1] >= 0]
fluxes_so4_m1 = [
    m for m in generate_fluxes(rank=2, max_flux=1) if m[-2] >= abs(m[-1])
]

print("\n2. Dominant Weyl chambers for SU(2), USp(4)/SO(5), and SO(4):")
print(f"  SU(2) (m_1 + m_2 = 0, |m_a| <= 2)       : {fluxes_su2_m2}")
print(f"  USp(4) / SO(5) (m_1 >= m_2 >= 0, M=1)   : {fluxes_usp4_m1}")
print(f"  SO(4) (m_1 >= |m_2|, M=1)               : {fluxes_so4_m1}")


# %% [markdown]
# ### 1.2 Additive Decomposition of $2\Delta(\mathbf{m})$
#
# In the Cremonesi--Hanany--Zaffaroni monopole formula, twice the conformal
# dimension $2\Delta(\mathbf{m})$ of a magnetic flux configuration
# $\mathbf{m} = \{\mathbf{m}_u\}_{u \in V_G}$ splits into node-local
# contributions and pairwise gauge-gauge edge interactions according to
# $$
# 2\Delta(\mathbf{m}) =
# \sum_{u \in V_G} 2\Delta_{\text{local}}(u, \mathbf{m}_u)
# + \sum_{(u, v, w) \in E_G} 2\Delta_{\text{mix}}(\mathbf{m}_u, \mathbf{m}_v; w)
# = 2\,\text{delta\_contribution}(\mathcal{Q}, \mathbf{m})\,.
# \tag{2}
# $$
# - `local_monopole_dim_2x(quiver, node_idx, m_vec)` evaluates the node-local
#   contribution at gauge node $u \in V_G$, given by
#   $$
#   2\Delta_{\text{local}}(u, \mathbf{m}_u) =
#   \sum_{f \in V_F,\, f \sim u} w_{uf}\, N_f
#   \sum_{a=1}^{r_u} |q_{uf}\, m_{u,a}|
#   + 2\Delta_{\text{self}}(u, \mathbf{m}_u)
#   - 2 \sum_{\alpha \in \Phi^+_u} |\alpha(\mathbf{m}_u)|\,,
#   \tag{3}
#   $$
#   combining attached flavor hypermultiplets, adjoint/antisymmetric self-loop
#   hypermultiplets, and the negative vector multiplet root sum.
# - `mixing_dim_2x(m_u, m_v, edge_weight=1)` evaluates the interaction along a
#   gauge-gauge link $(u, v) \in E_G$ with multiplicity $w$ and directed
#   abelian/non-simply-laced charges $(q_u, q_v)$ via
#   $$
#   2\Delta_{\text{mix}}(\mathbf{m}_u, \mathbf{m}_v; w) =
#   w \sum_{a=1}^{r_u} \sum_{b=1}^{r_v} |q_u m_{u,a} - q_v m_{v,b}|\,.
#   \tag{4}
#   $$
# - `delta_contribution(quiver, m_map, grading_var=None, as_exponent=False)`
#   evaluates the total conformal dimension $\Delta(\mathbf{m})$ as an exact
#   `int` or `sp.Rational` (default), a numeric `int`/`float`
#   (`as_exponent=True`), or the symbolic monomial `SeriesResult(t**Delta(m))`
#   (`grading_var="t"`). Missing nodes in `m_map` default to zero flux.

# %%
# 1. Verify (2) on T[SU(3)] = U(1)_0 - U(2)_1 - [3]_2:
q_tsu3 = Quiver("1 - 2 - [3]")
sample_fluxes = [
    {0: (0,), 1: (0, 0)},
    {0: (1,), 1: (0, 0)},
    {0: (0,), 1: (1, 0)},
    {0: (1,), 1: (1, 0)},
    {0: (1,), 1: (1, -1)},
    {0: (2,), 1: (2, -1)},
]

print(
    "1. Additive decomposition of 2*Delta(m) on T(SU(3)) = 1_0 - 2_1 - [3]_2:"
)
for m_cfg in sample_fluxes:
    m0, m1 = m_cfg[0], m_cfg[1]
    loc_0 = local_monopole_dim_2x(q_tsu3, 0, m0)
    loc_1 = local_monopole_dim_2x(q_tsu3, 1, m1)
    mix_01 = mixing_dim_2x(m0, m1, edge_weight=1)
    tot_2x = loc_0 + loc_1 + mix_01
    delta_val = delta_contribution(q_tsu3, m_cfg)
    delta_mon = delta_contribution(q_tsu3, m_cfg, grading_var="t")
    assert tot_2x == 2 * delta_val
    print(
        f"  m_0={str(m0):<4} m_1={str(m1):<7} -> "
        f"2*Delta_loc(0)={loc_0:2d}, 2*Delta_loc(1)={loc_1:2d}, "
        f"2*Delta_mix(0,1)={mix_01:2d} | "
        f"sum={tot_2x:2d} == 2*Delta={2 * delta_val:2d} "
        f"(monomial={delta_mon})"
    )

# 2. Edge multiplicity and directed charge tuples in mixing_dim_2x:
mix_unit = mixing_dim_2x((1,), (1, 0), edge_weight=1)
mix_mult2 = mixing_dim_2x((1,), (1, 0), edge_weight=2)
mix_q21 = mixing_dim_2x((1,), (1, 0), edge_weight=(2, 1))
mix_m3_q21 = mixing_dim_2x((1,), (1, 0), edge_weight=(3, 2, 1))
assert mix_mult2 == 2 * mix_unit
assert mix_m3_q21 == 3 * mix_q21

print("\n2. Edge multiplicities and directed charges in mixing_dim_2x:")
print(f"  mixing_dim_2x((1,), (1, 0), edge_weight=1)         = {mix_unit}")
print(f"  mixing_dim_2x((1,), (1, 0), edge_weight=2)         = {mix_mult2}")
print(f"  mixing_dim_2x((1,), (1, 0), edge_weight=(2, 1))    = {mix_q21}")
print(f"  mixing_dim_2x((1,), (1, 0), edge_weight=(3, 2, 1)) = {mix_m3_q21}")

# 3. Calling conventions of delta_contribution across diverse quiver types:
q_u1_nf3 = Quiver("1 - [3]")  # half-integer monopole dimensions for odd m
q_adhm = Quiver("2@ - [1]")  # U(2) with 1 adjoint self-loop and 1 flavor
q_os = Quiver("SO(4) - [USp(6)]")  # Good orthosymplectic gauge node

d_dict = delta_contribution(q_tsu3, {1: (1, 0)})  # node 0 defaults to (0,)
d_seq = delta_contribution(q_tsu3, [0, (1, 0)])  # sequence m_map
d_rat = delta_contribution(q_u1_nf3, {0: 1})  # sp.Rational(3, 2)
d_flt = delta_contribution(q_u1_nf3, {0: 1}, as_exponent=True)  # 1.5
d_mon = delta_contribution(q_u1_nf3, {0: 1}, grading_var="t")  # t**(3/2)
d_adhm = delta_contribution(q_adhm, {0: (2, 0)})  # self-loop cancels vector
d_os = delta_contribution(q_os, {0: (1, 0)})

assert d_dict == d_seq == 1
assert local_monopole_dim_2x(q_adhm, 0, (2, 0)) == 2 * d_adhm == 2
assert local_monopole_dim_2x(q_os, 0, (1, 0)) == 2 * d_os == 2

print("\n3. delta_contribution calling conventions & quiver families:")
print(f"  Sparse dict vs. sequence on T(SU(3)): dict={d_dict}, seq={d_seq}")
print(
    f"  Half-integer on Quiver('1 - [3]') at m=1: "
    f"exact={d_rat!r} ({type(d_rat).__name__}), "
    f"as_exponent={d_flt!r} ({type(d_flt).__name__}), "
    f"grading_var='t' -> {d_mon}"
)
print(
    f"  Adjoint self-loop ADHM Quiver('2@ - [1]') at m=(2, 0): "
    f"Delta = {d_adhm} "
    f"(2*Delta_loc = {local_monopole_dim_2x(q_adhm, 0, (2, 0))})"
)
print(
    f"  Orthosymplectic Quiver('SO(4) - [USp(6)]') at m=(1, 0): "
    f"Delta = {d_os} (2*Delta_loc = {local_monopole_dim_2x(q_os, 0, (1, 0))})"
)
q_usp4_adj = Quiver.from_string("USp(4)@adj")
q_usp4_asym = Quiver.from_string("USp(4)@asym")
assert delta_contribution(q_usp4_adj, {0: (2, 1)}) == 0
assert delta_contribution(q_usp4_asym, {0: (2, 1)}) == -6
print(
    f"  USp(4)@adj vs @asym at m=(2, 1): "
    f"Delta_adj = {delta_contribution(q_usp4_adj, {0: (2, 1)})} "
    f"(2x={local_monopole_dim_2x(q_usp4_adj, 0, (2, 1))}), "
    f"Delta_asym = {delta_contribution(q_usp4_asym, {0: (2, 1)})} "
    f"(2x={local_monopole_dim_2x(q_usp4_asym, 0, (2, 1))})"
)

plot_quivers(
    {
        "T[SU(3)]: 1_0 - 2_1 - [3]_2": q_tsu3,
        "Half-Integer C^2/Z_3: 1 - [3]": q_u1_nf3,
        "Adjoint Loop ADHM: 2@ - [1]": q_adhm,
        "Orthosymplectic: SO(4) - [USp(6)]": q_os,
    },
    label=["index", "algebra", "algebra", "algebra"],
    node_size=420,
    title="Block 1.2: Monopole Conformal Dimension Benchmark Quivers",
)


# %% [markdown]
# ### 1.3 Residual Gauge Casimir Factors (`prefactor` & `prefactor_series_2x`)
#
# A magnetic flux $\mathbf{m}_u$ breaks the gauge group $G_u$ to its
# centralizer subgroup $G_u(\mathbf{m}_u) \subset G_u$, dressing the monopole
# operator by the generating function of $\mathcal{W}_{G_u(\mathbf{m}_u)}$-
# invariant Casimir operators,
# $$
# P_{G_u}(t; \mathbf{m}_u) =
# \prod_{k=1}^{\operatorname{rank}(G_u)} \frac{1}{1 - t^{d_k(\mathbf{m}_u)}}\,.
# \tag{5}
# $$
# - For $G_u = \mathrm{U}(N)$, grouping identical entries of $\mathbf{m}_u$ into
#   multiplicities $(n_1, \dots, n_s)$ breaks $\mathrm{U}(N) \to \prod_{i=1}^s
#   \mathrm{U}(n_i)$, contributing Casimir degrees $d \in \bigcup_{i=1}^s \{1,
#   2, \dots, n_i\}$ (with one overall $1/(1-t)$ factor omitted for
#   $G_u = \mathrm{SU}(N)$).
# - For $G_u = \mathrm{USp}(2r)$ or $\mathrm{SO}(N)$, $f_0$ vanishing components
#   leave an unbroken $\mathrm{USp}(2f_0)$ or $\mathrm{SO}(2f_0 + \varepsilon)$
#   subgroup with Casimir degrees $\{2, 4, \dots, 2f_0\}$ (or $\{2, 4, \dots,
#   2f_0 - 2\} \cup \{f_0\}$ for even $\mathrm{SO}(2f_0)$), while equal non-zero
#   magnitudes $|m_a| > 0$ contribute $\mathrm{U}(n_i)$ factors.
#
# `prefactor(m_vec, grading_var="t", algebra=..., N=...)` returns (5) as a
# rational `SeriesResult`, while `prefactor_series_2x(m_vec, order_2x,
# algebra=..., N=...)` returns the truncated Taylor dictionary `{2*k: c_k}` in
# exponents of $t^{1/2}$ ($e_2 = 2k$).

# %%
casimir_cases = [
    ("U(3) unbroken", (0, 0, 0), "U", None),
    ("U(3) -> U(2) x U(1)", (1, 0, 0), "U", None),
    ("U(3) -> U(1)^3", (1, 0, -1), "U", None),
    ("SU(3) unbroken", (0, 0, 0), "SU", None),
    ("SU(3) -> U(1)^2", (1, 0, -1), "SU", None),
    ("USp(4) unbroken", (0, 0), "USp", None),
    ("USp(4) -> U(1) x USp(2)", (1, 0), "USp", None),
    ("SO(5) unbroken (B2)", (0, 0), "SO", 5),
    ("SO(4) unbroken (D2)", (0, 0), "SO", 4),
    ("SO(2) abelian", (1,), "SO", 2),
]

print(
    "Casimir prefactor P_G(t; m) vs. prefactor_series_2x (up to t^3 / e_2=6):"
)
for label, m_vec, alg, n_val in casimir_cases:
    p_rat = prefactor(m_vec, algebra=alg, N=n_val)
    p_dict_2x = dict(
        sorted(
            prefactor_series_2x(m_vec, order_2x=6, algebra=alg, N=n_val).items()
        )
    )
    list_from_rat = p_rat.to_list(order=3)
    list_from_2x = [p_dict_2x.get(2 * k, 0) for k in range(4)]
    assert list_from_rat == list_from_2x
    print(
        f"  {label:<24} m={str(m_vec):<10}: "
        f"P(t,m) = {str(p_rat):<26} | "
        f"series_2x = {p_dict_2x}"
    )


# %% [markdown]
# ### 1.4 Manual Monopole Formula Assembly vs. `q.coulomb_hs()`
#
# We now combine `generate_fluxes`, `local_monopole_dim_2x`, `mixing_dim_2x`,
# `delta_contribution`, and `prefactor` to evaluate the refined and unrefined
# Coulomb branch Hilbert series of $T[\mathrm{SU}(3)] = \mathfrak{u}(1)_0 -
# \mathfrak{u}(2)_1 - [\mathfrak{u}(3)]_2$ up to `order=2` from the monopole
# formula
# $$
# \text{HS}_{\mathcal{C}}(t; z_0, z_1) =
# \sum_{m_0 \in \mathbb{Z}}
# \sum_{m_{1,1} \ge m_{1,2}}
# t^{\Delta(m_0, \mathbf{m}_1)}\,
# z_0^{m_0}\, z_1^{m_{1,1} + m_{1,2}}\,
# P_{\text{U}(1)}(t; m_0)\, P_{\text{U}(2)}(t; \mathbf{m}_1)\,,
# $$
# and verify that the result coincides with
# `q_tsu3.coulomb_hs(order=2, refined=True)`.
#
# > **Muting Coulomb Balance & Refinement `MqtoolsWarning`s**: While the
# > low-level monopole building blocks (`generate_fluxes`,
# > `local_monopole_dim_2x`, `mixing_dim_2x`, `delta_contribution`, `prefactor`)
# > never emit warnings, calling `q.coulomb_hs(...)` (or
# > `hilbert_series_coulomb_branch`) on an `'Ugly'` or `'Bad'` quiver, or with
# > `refined=True` on a mixed orthosymplectic-unitary quiver, emits an
# > `MqtoolsWarning` (`UserWarning`). Pass `warn=False` (e.g.,
# > `q.coulomb_hs(order=2, warn=False)`), wrap loops in
# > `with mute_warnings():`, or call `set_warnings(False)` to prevent `stderr`
# > diagnostic output during automated evaluations or database population.

# %%
t, z0, z1 = symbols("t z0 z1")
order = 2
max_flux = order

manual_series = 0
contributing_sectors = []

for m0 in generate_fluxes(rank=1, max_flux=max_flux):
    loc0_2x = local_monopole_dim_2x(q_tsu3, 0, m0)
    p0_t = prefactor(m0, grading_var=t, algebra="U").expand(order=order)
    for m1 in generate_fluxes(rank=2, max_flux=max_flux):
        loc1_2x = local_monopole_dim_2x(q_tsu3, 1, m1)
        mix_2x = mixing_dim_2x(m0, m1, edge_weight=1)
        delta_2x = loc0_2x + loc1_2x + mix_2x
        assert delta_2x == 2 * delta_contribution(q_tsu3, {0: m0, 1: m1})

        if delta_2x <= 2 * order:
            rem_order = order - (delta_2x // 2)
            p1_t = prefactor(m1, grading_var=t, algebra="U").expand(
                order=rem_order
            )
            t_delta = delta_contribution(q_tsu3, {0: m0, 1: m1}, grading_var=t)
            top_monomial = (z0 ** sum(m0)) * (z1 ** sum(m1))
            manual_series += (t_delta * top_monomial * p0_t * p1_t).expand(
                order=order
            )
            if delta_2x <= 2:
                contributing_sectors.append((m0, m1, delta_2x // 2))

hs_manual_ref = manual_series.expand(order=order)
hs_kernel_ref = q_tsu3.coulomb_hs(order=order, refined=True)

assert hs_manual_ref == hs_kernel_ref
assert hs_manual_ref.unrefine() == q_tsu3.coulomb_hs(order=order, refined=False)

print(
    f"Manual monopole sum on T(SU(3)) up to order={order} "
    f"({len(contributing_sectors)} flux sectors with Delta <= 1):"
)
print(f"  Delta <= 1 flux sectors (m0, m1, Delta): {contributing_sectors}")
print(f"  Manual refined t^1 coefficient         : {hs_manual_ref[1]}")
print(f"  Kernel refined t^1 coefficient         : {hs_kernel_ref[1]}")
print(f"  Manual unrefined series (order=2)      : {hs_manual_ref.unrefine()}")
print(
    f"  Exact match (hs_manual == hs_kernel)   : "
    f"{hs_manual_ref == hs_kernel_ref}"
)

# Silent Coulomb evaluation on an 'Ugly' 2-instanton quiver via warn=False /
# mute_warnings() (zero stderr output in batch or database pipelines):
q_ugly_2inst = Quiver("[1] - (2)@")
with mute_warnings():
    assert q_ugly_2inst.coulomb_hs(order=2).to_list() == [1, 2, 6, 10, 19]
assert q_ugly_2inst.coulomb_hs(order=2, warn=False)[1] == 6


# %% [markdown]
# ## Block 2: Cut-Vertex Decomposition, Branch Grouping & Solver Routing
#
# ### 2.1 Solver Routing (`estimate_hs_complexity`: DP vs. Parallel DFS)
#
# Before evaluating the monopole sum, `mqtools` orders gauge nodes via bottom-up
# degree-1 leaf-peeling (`_order_nodes_for_dp`), enumerates exact Weyl-chamber
# magnetic lattices (`_generate_weyl_chamber_fluxes`), and inspects the active
# core frontier cutwidth and 64-bit frontier key capacity via
# `estimate_hs_complexity(quiver, max_flux=10, force_dfs=False,
# decoupling_node=None, dp_width_threshold=5, dp_state_threshold=1000000)`:
# - Returns `False` when the solver routes to **Dynamic Programming (DP)**
#   (bottom-up leaf-peeling transfer matrices + active-frontier state-table
#   elimination on trees and low-cutwidth graphs, parallelized across
#   `num_cpus` threads via `numba.prange`, even when the cumulative bit
#   sum $\sum_u \lceil \log_2(|\Gamma_u| + 1) \rceil$ exceeds $64$ bits).
# - Returns `True` when the solver routes to **Depth-First Search (DFS)**
#   (also parallelized across `num_cpus` threads via `numba.prange`), triggered
#   whenever `force_dfs=True`, the cyclic-core active frontier cutwidth exceeds
#   `dp_width_threshold`, the estimated active-frontier state count exceeds
#   `dp_state_threshold`, or the peak active-frontier bit width exceeds $62$
#   bits.

# %%
q_e6 = affine_dynkin_quiver("E6")
q_grid = Quiver(
    [1, 1, 1, 1, 1, 1],
    [(0, 1), (1, 2), (3, 4), (4, 5), (0, 3), (1, 4), (2, 5), (0, 4), (1, 5)],
)

routing_examples = [
    (
        "T(SU(3)) at max_flux=4 (default)",
        estimate_hs_complexity(q_tsu3, max_flux=4),
    ),
    (
        "Affine E6^(1) at max_flux=3 (default)",
        estimate_hs_complexity(q_e6, max_flux=3),
    ),
    (
        "Affine E6^(1) at max_flux=10 (>64-bit total, peeled to 0)",
        estimate_hs_complexity(q_e6, max_flux=10),
    ),
    (
        "Affine E6^(1) with force_dfs=True",
        estimate_hs_complexity(q_e6, max_flux=3, force_dfs=True),
    ),
    (
        "Looped 6-node grid with dp_state_threshold=10",
        estimate_hs_complexity(q_grid, max_flux=3, dp_state_threshold=10),
    ),
    (
        "Looped 6-node grid with dp_width_threshold=1",
        estimate_hs_complexity(q_grid, max_flux=2, dp_width_threshold=1),
    ),
]

print("Solver routing via estimate_hs_complexity (False -> DP, True -> DFS):")
for desc, uses_dfs in routing_examples:
    engine = "DFS (parallelizable)" if uses_dfs else "DP  (frontier table)"
    print(f"  {desc:<44}: {str(uses_dfs):<5} -> {engine}")

plot_quivers(
    {
        "Tree Topology: E6^(1) (Cutwidth 1 -> DP)": q_e6,
        "Biconnected 6-Node Grid (Looped -> DFS)": q_grid,
    },
    label="index",
    node_size=360,
    title="Block 2.1: Tree DP vs. Looped Grid DFS Topologies",
)


# %% [markdown]
# ### 2.2 Articulation Nodes, Branch Splitting & Isomorphism Grouping
#
# In a tree-shaped or star-shaped quiver $\mathcal{Q}$, removing an
# articulation gauge node (cut-vertex) $c \in V_G$ partitions the remaining
# gauge nodes $V_G \setminus \{c\}$ into $B \ge 2$ disconnected legs:
# - `find_cut_vertices(quiver)` returns the `set[int]` of all articulation
#   gauge node indices in the gauge subgraph $V_G$.
# - `get_best_cut_vertex(quiver)` returns the `int` index of the gauge node
#   $c \in V_G$ whose removal maximizes the number of disconnected branches $B$
#   (or `None` if $V_G$ has no cut-vertices).
# - `decompose_branches(quiver, cut_vertex)` returns `list[set[int]]`, where
#   each set $\mathcal{B}_\ell$ contains the gauge nodes of leg $\ell$, any
#   flavor nodes attached to those gauge nodes, and the shared cut-vertex $c$.
# - `group_isomorphic_branches(quiver, branches)` groups structurally identical
#   branches into equivalence classes
#   `[(rep_branch, [map_1, map_2, ...]), ...]`, where each dictionary
#   `map_m: dict[int, int]` maps the node indices of an isomorphic leg onto the
#   representative branch `rep_branch`.

# %%
q_e7 = affine_dynkin_quiver("E7")
q_e8 = affine_dynkin_quiver("E8")
q_d5 = affine_dynkin_quiver("D5")
q_a3_aff = affine_dynkin_quiver("A3")  # 4-node necklace loop (biconnected)
q_framed_star = Quiver("1 - 2([1]) - 1")  # flavor [1] attached to center 2

print("1. Cut-vertex discovery across quiver topologies:")
for name, q_obj in [
    ("Affine E6^(1) (legs 2,2,2)", q_e6),
    ("Affine E7^(1) (legs 1,3,3)", q_e7),
    ("Affine E8^(1) (legs 1,2,4)", q_e8),
    ("Affine D5^(1) (double star)", q_d5),
    ("Framed star 1 - 2([1]) - 1", q_framed_star),
    ("Affine A3^(1) (necklace loop)", q_a3_aff),
]:
    cvs = sorted(find_cut_vertices(q_obj))
    best_cv = get_best_cut_vertex(q_obj)
    print(
        f"  {name:<30}: cut_vertices={str(cvs):<18} best_cut_vertex={best_cv}"
    )

print(
    "\n2. Branch decomposition & isomorphism grouping on "
    "E6^(1), E7^(1), E8^(1):"
)
for name, q_obj in [
    ("Affine E6^(1) (3 identical legs -> 1 class of size 3)", q_e6),
    ("Affine E7^(1) (2 long + 1 short -> 2 classes of sizes 2, 1)", q_e7),
    ("Affine E8^(1) (3 distinct legs  -> 3 classes of sizes 1, 1, 1)", q_e8),
]:
    cv = get_best_cut_vertex(q_obj)
    branches = decompose_branches(q_obj, cv)
    grouped = group_isomorphic_branches(q_obj, branches)
    print(f"\n  {name}:")
    print(f"    cut_vertex = {cv} (N={q_obj[cv].N}), branches = {branches}")
    for cls_idx, (rep_b, mappings) in enumerate(grouped):
        print(
            f"    class {cls_idx}: rep_branch={sorted(rep_b)}, "
            f"multiplicity={len(mappings)}, mappings={mappings}"
        )

# 3. Flavor-node inclusion in decompose_branches:
q_leg_flav = Quiver("1 - 2 - 1 - [2]")  # flavor node 3 attached to leg node 2
cv_lf = get_best_cut_vertex(q_leg_flav)
branches_lf = decompose_branches(q_leg_flav, cv_lf)
grouped_lf = group_isomorphic_branches(q_leg_flav, branches_lf)
print(
    "\n3. Branch decomposition with leg flavor nodes on "
    f"Quiver('1_0 - 2_1 - 1_2 - [2]_3'):\n"
    f"  N_dict={q_leg_flav.N_dict}, best_cut_vertex={cv_lf}\n"
    f"  decompose_branches={branches_lf} "
    "(flavor node 3 stays with leg {1, 2, 3})\n"
    f"  group_isomorphic_branches classes={len(grouped_lf)} "
    "(flavored leg != unflavored leg)"
)

plot_quivers(
    {
        "E7^(1) (cv=#3)": q_e7,
        "E8^(1) (cv=#2)": q_e8,
        "D5^(1) (cv=#2,#3)": q_d5,
        "Framed Star 1-2([1])-1 (cv=#1)": q_framed_star,
        "Necklace A3^(1) (no cv)": q_a3_aff,
        "Flavored Leg 1-2-1-[2] (cv=#1)": q_leg_flav,
    },
    layout=["auto", "auto", "auto", "auto", "circular", "linear"],
    label="index",
    node_size=290,
    font_size=7,
    title="Block 2.2: Articulation Nodes & Branch Decomposition Topologies",
)


# %% [markdown]
# ### 2.3 Manual Cut-Vertex Factorization on $T_{[2,1,1]}[\mathrm{SU}(4)]$
#
# Conditioning on the magnetic flux $\mathbf{m}_c$ at the cut-vertex $c$
# decouples the $B$ branches $\mathcal{B}_1, \dots, \mathcal{B}_B$, yielding
# $$
# \text{HS}_{\mathcal{C}}(\mathcal{Q}; t, \mathbf{z}) =
# \sum_{\mathbf{m}_c \in \Gamma_{G_c^\vee} / \mathcal{W}_{G_c}}
# t^{\Delta_{\text{local}}(c, \mathbf{m}_c)}\,
# z_c^{\sum m_c}\,
# P_{G_c}(t; \mathbf{m}_c)
# \prod_{\ell=1}^{B}
# Z_{\mathcal{B}_\ell}(t, \mathbf{z}_{\mathcal{B}_\ell} \mid \mathbf{m}_c)\,.
# \tag{6}
# $$
# On the framed star quiver $T_{[2,1,1]}[\mathrm{SU}(4)] = \mathfrak{u}(1)_0 -
# \mathfrak{u}(2)_1([\mathfrak{u}(2)]_3) - \mathfrak{u}(1)_2$
# (`Quiver("1 - 2([2]) - 1")`), `get_best_cut_vertex` selects the central
# $\mathfrak{u}(2)_1$ node, and `group_isomorphic_branches` groups the two legs
# `{0, 1}` and `{1, 2}` into a **single** isomorphism class of multiplicity $2$.
# For each central flux $\mathbf{m}_1 = (m_{1,1}, m_{1,2})$, we evaluate the leg
# partition function $Z_{\text{leg}}(t, z_0 \mid \mathbf{m}_1)$ on the
# representative leg `{0, 1}` once and obtain the second leg `{1, 2}` via the
# isomorphism mapping `{2: 0, 1: 1}`.

# %%
q_star = Quiver("1 - 2([2]) - 1")
cv_star = get_best_cut_vertex(q_star)
branches_star = decompose_branches(q_star, cv_star)
grouped_star = group_isomorphic_branches(q_star, branches_star)
rep_branch_star, leg_mappings_star = grouped_star[0]

print(
    f"T_[2,1,1](SU(4)): N_dict={q_star.N_dict}, cut_vertex={cv_star}, "
    f"single isomorphism class of {len(leg_mappings_star)} legs:\n"
    f"  rep_branch={sorted(rep_branch_star)}, mappings={leg_mappings_star}"
)

t, z0, z1, z2 = symbols("t z0 z1 z2")
leaf_z = {0: z0, 2: z2}
order_star = 2
max_flux_star = order_star

factorized_total = 0
for m_c in generate_fluxes(rank=2, max_flux=max_flux_star):
    loc_c_2x = local_monopole_dim_2x(q_star, cv_star, m_c)
    parity = sum(m_c) % 2  # each leg has 2*Delta_leg === sum(m_c) (mod 2)
    p_c = prefactor(m_c, grading_var=t, algebra="U").expand(order=order_star)

    # Evaluate the single representative leg {0, 1} conditioned on m_c:
    z_rep_leg = 0
    for m_leaf in generate_fluxes(rank=1, max_flux=max_flux_star):
        loc_leaf_2x = local_monopole_dim_2x(q_star, 0, m_leaf)
        mix_leaf_2x = mixing_dim_2x(m_leaf, m_c, edge_weight=1)
        leg_2x = loc_leaf_2x + mix_leaf_2x
        if leg_2x <= 2 * order_star - loc_c_2x:
            p_leaf = prefactor(m_leaf, grading_var=t, algebra="U").expand(
                order=order_star
            )
            z_rep_leg += (
                (t ** ((leg_2x - parity) // 2)) * (z0 ** sum(m_leaf)) * p_leaf
            )
    if z_rep_leg == 0:
        continue

    # Reconstruct both legs via the isomorphism mappings {leaf_id: 0, 1: 1}:
    prod_legs = 1
    for mp in leg_mappings_star:
        leaf_node = next(k for k, v in mp.items() if v == 0)
        leg_poly = z_rep_leg.subs(z0, leaf_z[leaf_node])
        prod_legs = (prod_legs * leg_poly).expand(order=order_star)

    term_mc = (
        (t ** ((loc_c_2x // 2) + parity)) * (z1 ** sum(m_c)) * p_c * prod_legs
    ).expand(order=order_star)
    factorized_total += term_mc

hs_star_factorized = factorized_total.expand(order=order_star)
hs_star_kernel = q_star.coulomb_hs(order=order_star, refined=True)

assert hs_star_factorized == hs_star_kernel
assert (
    hs_star_factorized.unrefine().to_list()
    == [1, 15, 104]  # dim su(4) = 15 at t^1, 104 at t^2
)

print("\nFactorized cut-vertex recombination on T_[2,1,1](SU(4)) (order=2):")
print(
    f"  Evaluated representative leg {sorted(rep_branch_star)} "
    "only once per m_c!"
)
print(f"  Factorized unrefined series : {hs_star_factorized.unrefine()}")
print(f"  Kernel unrefined series     : {hs_star_kernel.unrefine()}")
print(f"  Factorized refined t^1      : {hs_star_factorized[1]}")
print(
    f"  Exact refined match (hs_star_factorized == hs_star_kernel): "
    f"{hs_star_factorized == hs_star_kernel}"
)

q_star.plot(
    label="index",
    title="T_[2,1,1][SU(4)]: Cut-Vertex #1 U(2) & Symmetric Leaves #0, #2",
    figsize=(5.4, 3.2),
    node_size=460,
    font_size=8,
)


# %% [markdown]
# ### 2.4 High-Rank Cut-Vertex & Leaf-Peeling DP (`total_bits > 64`)
#
# On high-rank tree and star quivers (such as affine $D_6^{(1)}$ or multi-node
# legs where the cumulative bit-width $\sum_u \lceil \log_2(|\Gamma_u| + 1)
# \rceil$ exceeds $64$ bits), `mqtools` combines cut-vertex branch decomposition
# with bottom-up degree-1 leaf-peeling transfer matrices and active-frontier
# 64-bit key packing (`max_frontier_bits <= 62`). Because each degree-1 leaf is
# contracted into its parent's series table before advancing up the branch, the
# active DP frontier retains only the open boundary nodes, evaluating high-rank
# branches in milliseconds without falling back to exponential DFS.

# %%
q_d6_aff = affine_dynkin_quiver("D6")
assert estimate_hs_complexity(q_d6_aff, max_flux=5) is False

hs_d6_aff = q_d6_aff.coulomb_hs(order=5, max_flux=5)
assert hs_d6_aff.to_list() == [1, 66, 1638, 23100, 222156, 1613898]

print(
    "\nHigh-rank cut-vertex + leaf-peeling DP on affine D6^(1) "
    "(order=5, max_flux=5):"
)
print(
    f"  estimate_hs_complexity(D6^(1), max_flux=5) -> "
    f"{estimate_hs_complexity(q_d6_aff, max_flux=5)} (routes to DP)"
)
print(f"  Coulomb HS (up to t^5): {hs_d6_aff}")

# %% [markdown]
# ### 3.4 Rank-2 Tensor, Determinant, and Multi-Channel Self-Loops
#
# Both `local_monopole_dim_2x` and `delta_contribution` evaluate non-adjoint
# self-loop representations on `U(N)`, `SU(N)`, `SO(N)`, and `USp(2k)` gauge
# nodes:
# - **`"antisymmetric"` (`U(N)`/`SU(N)`)**: Contributes
#   $\sum_{a < b} |m_a + m_b|$ to $2\Delta(\mathbf{m})$.
# - **`"symmetric"` (`U(N)`/`SU(N)`)**: Contributes
#   $\sum_{a \le b} |m_a + m_b|$ to $2\Delta(\mathbf{m})$.
# - **`"determinant"` (`U(N)`)**: Contributes
#   $\tfrac{1}{2}|q \sum_a m_a|$ to $\Delta(\mathbf{m})$.
# - **`"symmetric"` (`SO(N)`) and `"antisymmetric"` (`USp(2k)`)**: Include the
#   doubled diagonal root contributions $\sum_a |2 m_a|$ on `"symmetric"`
#   `SO(N)` self-loops (and omit them on `"antisymmetric"` `USp(2k)`
#   self-loops).

# %%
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

dim2_u2 = local_monopole_dim_2x(q_u2_asym, 0, (1, 0))
delta_u2 = delta_contribution(q_u2_asym, {0: (1, 0)}, as_exponent=True)
dim2_so3 = local_monopole_dim_2x(q_so3_sym, 0, (1,))
delta_u3 = delta_contribution(q_u3_det, {0: (1, 0, 0)}, as_exponent=True)

print("Rank-2 & determinant self-loop monopole conformal dimensions:")
print(
    f"  U(2) antisymmetric + [U(4)] at m=(1,0): "
    f"2*Delta={dim2_u2}, Delta={delta_u2}"
)
print(f"  SO(3) symmetric + [USp(4)]  at m=(1,):    2*Delta={dim2_so3}")
print(f"  U(3) determinant + [U(6)]   at m=(1,0,0): Delta={delta_u3}")
