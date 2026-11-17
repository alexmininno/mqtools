"""Tutorial 03: Hilbert series and SeriesResult workflows."""

# %% [markdown]
# # Tutorial 03: Hilbert Series and `SeriesResult` Workflows
#
# > **Execution Setup (`uv` Virtual Environment)**: To run this notebook in
# > JupyterLab, classic Jupyter Notebook, or an IDE (VS Code, Cursor,
# > Antigravity, PyCharm), select the **"Python 3 (mqtools)"** kernel or point
# > the notebook interpreter to `./.venv/bin/python` (register the kernel once
# > via `uv run python -m ipykernel install --user --name mqtools`, or launch
# > `uv run --with jupyterlab jupyter lab`; see `00_configure_mqtools.ipynb`).
# > To execute the companion script from the terminal, run:
# > ```bash
# > uv run python tutorials/03_hilbert_series_and_series_result_workflows.py
# > ```
#
# For a 3d $\mathcal{N}=4$ quiver gauge theory $\mathcal{Q}$, the
# chiral rings of the Coulomb branch $\mathcal{M}_{\mathcal{C}}(\mathcal{Q})$
# and Higgs branch $\mathcal{M}_{\mathcal{H}}(\mathcal{Q})$ are graded by the
# Cartan subalgebra $\mathrm{U}(1)_C \times \mathrm{U}(1)_H \subset
# \mathrm{SU}(2)_C \times \mathrm{SU}(2)_H$ of the R-symmetry group and refined
# by topological or flavor global symmetry fugacities.
#
# In `mqtools`, both moduli space branches are evaluated through three
# equivalent interfaces:
#
# 1. **Unified top-level dispatcher**:
#    `hilbert_series(q, branch="coulomb" | "cb" | "higgs" | "hb" | "both" |
#    "all", ...)` (also callable on the module via `mq.hilbert_series(q, ...)`),
# 2. **Explicit top-level branch functions**:
#    `hilbert_series_coulomb_branch(q, ...)` and
#    `hilbert_series_higgs_branch(q, ...)`, and
# 3. **Fluent `Quiver` methods**: `q.hilbert_series(...)`, `q.coulomb_hs(...)`,
#    and `q.higgs_hs(...)`.
#
# When `as_list=False` (the default), every evaluator returns a `SeriesResult`
# object, a SymPy-interoperable power series container that formats expansions
# in ascending powers of the grading variable $t$ and provides methods for
# degree indexing, fugacity substitution, progressive unrefinement, and LaTeX
# or Mathematica export (with plethystic calculus and rational resummation
# covered in **Tutorial 04**, and exotic gauge groups and generalized matter in
# **Tutorial 16**).

# %%
# Copy-paste friendly top-level mqtools preamble (no submodule imports needed)
import mqtools as mq
from mqtools import (
    Quiver,
    affine_dynkin_quiver,
    collect_expansion,
    hilbert_series,
    hilbert_series_coulomb_branch,
    hilbert_series_higgs_branch,
    omega_z2_replace,
    plot_quivers,
    symbols,
    to_latex,
    to_mathematica,
    unrefine,
)


# %% [markdown]
# ## Block 1: All Entry Points & Aliases for Coulomb and Higgs Branches
#
# ### 1.1 Monopole Formula and Molien--Weyl Contour Integral
#
# On the Coulomb branch $\mathcal{M}_{\mathcal{C}}(\mathcal{Q})$ of a quiver
# $\mathcal{Q}$ with gauge group $G = \prod_{i \in V_G} G_i$, the
# Cremonesi--Hanany--Zaffaroni monopole formula sums dressed 't Hooft monopole
# operators over the GNO magnetic weight lattice modulo the Weyl group
# $\Gamma_{G^\vee} / \mathcal{W}_G$, i.e.,
# $$
# \text{HS}_{\mathcal{C}}(t; \mathbf{z}) =
# \sum_{\mathbf{m} \in \Gamma_{G^\vee} / \mathcal{W}_G}
# t^{\Delta(\mathbf{m})}\, \mathbf{z}^{\mathbf{J}(\mathbf{m})}\,
# P_G(t; \mathbf{m})\,,
# \tag{1}
# $$
# where $P_G(t; \mathbf{m}) = \prod_{i \in V_G} P_{G_i}(t; \mathbf{m}_i)$ is
# the Casimir dressing factor of the residual gauge group $G(\mathbf{m})
# \subset G$ preserved by the magnetic flux $\mathbf{m}$,
# $\mathbf{z}^{\mathbf{J}(\mathbf{m})} = \prod_{i} z_i^{\sum_a m_{i,a}}$
# weights unitary gauge nodes by their topological $\mathfrak{u}(1)_{J_i}$
# charges, and twice the conformal dimension $2\Delta(\mathbf{m})$ is
# $$
# 2\Delta(\mathbf{m}) =
# \sum_{e \in E(\mathcal{Q})} \sum_{\rho_e} |\rho_e(\mathbf{m})|
# - 2 \sum_{i \in V_G} \sum_{\alpha \in \Phi^+_i} |\alpha(\mathbf{m}_i)|\,.
# \tag{2}
# $$
# By default (`double_charge=False`), `mqtools` grades the series so that
# $\Delta = 1$ sits at $t^1$ (matching the standard nilpotent-orbit grading
# where spin-$1$ $\mathrm{SU}(2)_R$ generators carry degree $t^1$); passing
# `double_charge=True` rescales $t^{1/2} \mapsto t$ so half-integer monopole
# dimensions $\Delta \in \mathbb{Z} + \frac{1}{2}$ map to odd integer powers
# of $t$.
#
# On the Higgs branch $\mathcal{M}_{\mathcal{H}}(\mathcal{Q}) =
# \mu_{\mathbb{C}}^{-1}(0) // G_{\mathbb{C}}$, the Hilbert series is given by
# the Molien--Weyl plethystic contour integral over the maximal torus
# $T_G \subset G$, namely
# $$
# \text{HS}_{\mathcal{H}}(t; \mathbf{x}) =
# \oint_{T_G} d\mu_G(\mathbf{y})\,
# \text{PE}\!\left[
#   \chi_{\mathcal{R}_{\text{hyper}}}(\mathbf{y}, \mathbf{x})\, t^{1/2}
#   - \chi_{\text{adj}(G)}(\mathbf{y})\, t
# \right]\,,
# \tag{3}
# $$
# where $d\mu_G(\mathbf{y})$ is the Weyl Haar measure on $T_G$,
# $\chi_{\mathcal{R}_{\text{hyper}}}(\mathbf{y}, \mathbf{x})$ is the character
# of the hypermultiplet representation under $G \times G_F$, and
# $-\chi_{\text{adj}(G)}(\mathbf{y})\, t$ subtracts the complex moment map
# ($\mathcal{N}=2$ F-term) constraints.
#
# ### 1.2 Benchmark Verification on Self-Mirror $T[\mathrm{SU}(3)]$
#
# The linear quiver $T[\mathrm{SU}(3)] = \mathfrak{u}(1) - \mathfrak{u}(2) -
# [\mathrm{SU}(3)]$ is self-dual under 3d mirror symmetry: both
# $\mathcal{M}_{\mathcal{C}}(T[\mathrm{SU}(3)])$ and
# $\mathcal{M}_{\mathcal{H}}(T[\mathrm{SU}(3)])$ coincide with the closure of
# the regular nilpotent orbit $\overline{\mathcal{O}}_{[3]}(\mathfrak{sl}_3)$ of
# quaternionic dimension $\dim_{\mathbb{H}} = 3$, with unrefined Hilbert series
# $(1 + 2t + 2t^2 + t^3)/(1 - t)^6 = 1 + 8t + 35t^2 + 111t^3 + 286t^4 + \cdots$.

# %%
# Construct T(SU(3)): node 0 = U(1), node 1 = U(2), node 2 = [3]
q_tsu3 = Quiver("1 - 2 - [3]")
print(
    f"Quiver T(SU(3)): N_dict={q_tsu3.N_dict}, "
    f"dim_cb={q_tsu3.dim_cb}, dim_hb={q_tsu3.dim_hb}"
)

# 1. Unified top-level dispatcher: hilbert_series(q, branch=..., order=6)
hs_cb_disp = hilbert_series(q_tsu3, branch="coulomb", order=6)
hs_cb_alias = mq.hilbert_series(q_tsu3, branch="cb", order=6)
hs_hb_disp = hilbert_series(q_tsu3, branch="higgs", order=6)
hs_hb_alias = mq.hilbert_series(q_tsu3, branch="hb", order=6)
hs_both_cb, hs_both_hb = hilbert_series(q_tsu3, branch="both", order=6)
hs_all_cb, hs_all_hb = hilbert_series(q_tsu3, branch="all", order=6)

# 2. Explicit top-level branch evaluators:
hs_cb_func = hilbert_series_coulomb_branch(q_tsu3, order=6)
hs_hb_func = hilbert_series_higgs_branch(q_tsu3, order=6)

# 3. Fluent Quiver methods:
hs_cb_meth = q_tsu3.coulomb_hs(order=6)
hs_hb_meth = q_tsu3.higgs_hs(order=6)
hs_q_cb, hs_q_hb = q_tsu3.hilbert_series(branch="both", order=6)

assert hs_cb_disp == hs_cb_alias == hs_both_cb == hs_all_cb
assert hs_cb_disp == hs_cb_func == hs_cb_meth == hs_q_cb
assert hs_hb_disp == hs_hb_alias == hs_both_hb == hs_all_hb
assert hs_hb_disp == hs_hb_func == hs_hb_meth == hs_q_hb
assert hs_cb_meth == hs_hb_meth  # 3d self-mirror identity: HS_C == HS_H

print("\nAll Coulomb and Higgs entry points on T(SU(3)) (order=6):")
print(f"  hilbert_series(q, 'coulomb')      : {hs_cb_disp}")
print(f"  hilbert_series_coulomb_branch(q)  : {hs_cb_func}")
print(f"  q.coulomb_hs(order=6)             : {hs_cb_meth}")
print(f"  hilbert_series(q, 'higgs')        : {hs_hb_disp}")
print(f"  hilbert_series_higgs_branch(q)    : {hs_hb_func}")
print(f"  q.higgs_hs(order=6)               : {hs_hb_meth}")
print(f"  3d self-mirror match (HS_C==HS_H) : {hs_cb_meth == hs_hb_meth}")

q_tsu3.plot(
    label="index",
    title="Self-Mirror T[SU(3)]: 1_0 - 2_1 - [3]_2",
    figsize=(5.4, 2.5),
    node_size=500,
    font_size=8,
)


# %% [markdown]
# ### 1.3 Format Toggle (`as_list`), `hs.to_list()` & `SeriesResult` Metadata
#
# Both the Coulomb and Higgs kernels accumulate coefficients on the half-integer
# $R$-charge grid $e = 2\Delta \in \{0, 1, \dots, 2\,\text{order}\}$
# corresponding to powers $t^{e/2}$:
# - Passing `as_list=True` to `hilbert_series`, `coulomb_hs`, or `higgs_hs`
#   returns the raw `2 * order + 1` accumulator list `[c_0, c_{1/2}, c_1, ...]`.
# - Calling `hs.to_list()` on the default `SeriesResult` (`as_list=False`)
#   extracts `[c_0, c_1, ..., c_order]` in integer steps $t^k$ whenever odd
#   half-integer powers vanish (and uses half-integer steps only when genuine
#   $t^{k/2}$ terms are present).
#
# > **Muting Diagnostic `MqtoolsWarning`s (`warn=False` / `mq.mute_warnings`)**:
# > Hilbert series evaluators emit `mq.MqtoolsWarning` (`UserWarning`) on four
# > non-fatal conditions: (1) `'Ugly'` or `'Bad'` quiver balance in
# > `coulomb_hs`, (2) mixed orthosymplectic-unitary `coulomb_hs(refined=True)`
# > (evaluated via the discrete $\mathbb{Z}_2$ fugacity $w$), (3) undefined
# > Higgs branches in `higgs_hs` (non-Lagrangian non-simply-laced bonds on
# > non-abelian nodes, $n_H - n_V < 0$, or negative Taylor coefficients from
# > subquiver F-term syzygies, all returning `None`), and (4) non-unit constant
# > terms $c_0 \neq 1$ normalized in `pl` / `plf`. Pass `warn=False` to any
# > call, wrap blocks in `with mq.mute_warnings():`, or call
# > `mq.set_warnings(False)` so automated pipelines and database exports never
# > print or capture warning strings.

# %%
# Compare raw kernel list (as_list=True, 2*order+1 slots) vs. hs.to_list():
cb_list = q_tsu3.coulomb_hs(order=6, as_list=True)
hb_list = q_tsu3.higgs_hs(order=6, as_list=True)
assert cb_list == hb_list == [1, 0, 8, 0, 35, 0, 111, 0, 286, 0, 637, 0, 1274]
assert (
    hs_cb_meth.to_list()
    == hs_hb_meth.to_list()
    == cb_list[::2]
    == [1, 8, 35, 111, 286, 637, 1274]
)

# Inspect SeriesResult metadata on both unrefined and refined evaluations:
hs_cb_ref = q_tsu3.coulomb_hs(order=2, refined=True)
hs_hb_ref = q_tsu3.higgs_hs(order=2, refined=True)

print("Output format comparison (order=6):")
print(f"  as_list=False -> type={type(hs_cb_meth).__name__}: {hs_cb_meth}")
print(f"  as_list=True  (2*order+1 slots t^(e/2)): {cb_list}")
print(f"  hs.to_list()  (integer slots t^k)      : {hs_cb_meth.to_list()}")

print("\nSeriesResult metadata on refined T(SU(3)) (order=2):")
print(
    f"  Coulomb branch: branch={hs_cb_ref.branch!r}, order={hs_cb_ref.order}, "
    f"grading_var={hs_cb_ref.grading_var}, "
    f"double_charge={hs_cb_ref.double_charge}"
)
print(f"    fugacities     = {hs_cb_ref.fugacities}")
print(f"    node_fugacities= {hs_cb_ref.node_fugacities}")
print(
    f"  Higgs branch  : branch={hs_hb_ref.branch!r}, order={hs_hb_ref.order}, "
    f"grading_var={hs_hb_ref.grading_var}, "
    f"double_charge={hs_hb_ref.double_charge}"
)
print(f"    fugacities     = {hs_hb_ref.fugacities}")
print(f"    node_fugacities= {hs_hb_ref.node_fugacities}")

# Muting warnings on 'Ugly' Coulomb evaluations and non-Lagrangian Higgs checks
# for clean batch or database recording (no stdout/stderr diagnostic text):
q_ugly_inst = Quiver("[1] - (2)@")
q_f4_nsl = affine_dynkin_quiver("F4")
hs_ugly_silent = q_ugly_inst.coulomb_hs(order=2, warn=False)
with mq.mute_warnings():
    cb_f4, hb_f4 = hilbert_series(q_f4_nsl, branch="both", order=1)
assert hb_f4 is None and cb_f4[1] == 52
print(
    f"\nSilent batch check: [1]-(2)@ CB={hs_ugly_silent.to_list()}, "
    f"F4^(1) (CB t^1={cb_f4[1]}, HB={hb_f4})"
)


# %% [markdown]
# ## Block 2: Refinement Control, Custom Fugacities, Decoupling Node & Grading
#
# ### 2.1 Coulomb Branch Refinement (`refined`, `unrefine_nodes`, `fugacities`)
#
# Topological fugacity refinement on the Coulomb branch is controlled by three
# parameters:
# - `refined=True` retains all unitary topological fugacities $z_i$ (`i`
#   indexing gauge nodes), whereas `refined=[i, ...]` refines only the listed
#   gauge node indices and sets all others to $1$.
# - `unrefine_nodes=[j, ...]` (or an integer `unrefine_nodes=j`) sets the
#   topological fugacity of node $j$ to $1$ during kernel evaluation.
# - `fugacities` accepts an ordered sequence of symbols/strings (mapped to the
#   active refined gauge nodes) or a node-indexed dictionary
#   `{node_idx: symbol_or_1}` that renames fugacities and unrefines any node
#   mapped to `1` or `False`.

# %%
# Full, partial, and custom-fugacity refinement on T(SU(3)) = 1_0 - 2_1 - [3]_2:
u1, u2 = symbols("u1 u2")

hs_c_unref = q_tsu3.coulomb_hs(order=2, refined=False)
hs_c_full = q_tsu3.coulomb_hs(order=2, refined=True)
hs_c_node0_a = q_tsu3.coulomb_hs(order=2, refined=[0])
hs_c_node0_b = q_tsu3.coulomb_hs(order=2, refined=True, unrefine_nodes=[1])
hs_c_custom_seq = q_tsu3.coulomb_hs(order=2, refined=True, fugacities=[u1, u2])
hs_c_custom_str = q_tsu3.coulomb_hs(order=2, refined=True, fugacities="u1, u2")
hs_c_custom_dict = q_tsu3.coulomb_hs(order=2, fugacities={0: "q1", 1: "q2"})
hs_c_custom_part = q_tsu3.coulomb_hs(order=2, fugacities={0: u1, 1: 1})

assert hs_c_node0_a == hs_c_node0_b
assert hs_c_custom_seq == hs_c_custom_str
assert hs_c_node0_a.subs(z0=u1) == hs_c_custom_part

print("Coulomb branch refinement modes on T(SU(3)) (order=2):")
print(f"  refined=False                       : {hs_c_unref}")
print(f"  refined=True (t^1 su(3) adjoint)    : t^1 coeff = {hs_c_full[1]}")
print(
    f"  refined=[0]                         : {hs_c_node0_a}\n"
    f"    (node_fugacities = {hs_c_node0_a.node_fugacities})"
)
print(
    f"  refined=True, unrefine_nodes=[1]    : {hs_c_node0_b}\n"
    f"    (matches refined=[0]: {hs_c_node0_a == hs_c_node0_b})"
)
print(
    f"  fugacities=[u1, u2]                 : t^1 coeff = {hs_c_custom_seq[1]}"
)
print(
    "  fugacities={0: 'q1', 1: 'q2'}       : "
    f"t^1 coeff = {hs_c_custom_dict[1]}"
)
print(f"  fugacities={{0: u1, 1: 1}} (partial)  : {hs_c_custom_part}")


# %% [markdown]
# ### 2.2 Higgs Branch Refinement (`refined`, `unrefine_nodes`, `fugacities`)
#
# On the Higgs branch, each flavor node $f \in V_F$ of fundamental dimension
# $N_f$ introduces $\mathfrak{su}(N_f)$ Cartan fugacities
# `yf{f}_1, ..., yf{f}_{N_f-1}` together with a baryonic $\mathfrak{u}(1)$
# fugacity `xf{f}` (for $\mathrm{U}(N_f)$ flavor nodes). When a quiver has
# multiple flavor nodes---such as $\mathfrak{u}(1)$ SQED with $N_f = 2 + 2 = 4$
# flavors split into `[2]_0 - 1_1 - [2]_2`---passing `refined=[0]`,
# `unrefine_nodes=[2]`, or `fugacities={0: ("a", "b"), 2: 1}` refines only the
# selected flavor sector prior to gauge integration.

# %%
# Two-flavor-node quiver: node 0 = [2], node 1 = U(1), node 2 = [2] (N_f = 4)
q_sqed4 = Quiver("[2] - 1 - [2]")
print(
    f"Quiver [2]_0 - U(1)_1 - [2]_2: flavor_nodes={q_sqed4.flavor_nodes}, "
    f"gauge_nodes={q_sqed4.gauge_nodes}, dim_hb={q_sqed4.dim_hb}"
)

hb_unref = q_sqed4.higgs_hs(order=3, refined=False)
hb_full = q_sqed4.higgs_hs(order=2, refined=True)
hb_flav0_a = q_sqed4.higgs_hs(order=2, refined=[0])
hb_flav0_b = q_sqed4.higgs_hs(order=2, refined=True, unrefine_nodes=[2])
hb_custom = q_sqed4.higgs_hs(order=2, fugacities={0: ("a", "b"), 2: 1})

assert hb_flav0_a == hb_flav0_b

print("\nHiggs branch refinement modes on [2]_0 - U(1)_1 - [2]_2:")
print(f"  refined=False (order=3)             : {hb_unref}")
print(
    f"  refined=True  (node_fugacities)     : {hb_full.node_fugacities}\n"
    f"    t^1 coeff (16 meson states)       = {hb_full[1]}"
)
print(
    f"  refined=[0]   (node_fugacities)     : {hb_flav0_a.node_fugacities}\n"
    f"    series                            = {hb_flav0_a}"
)
print(
    f"  refined=True, unrefine_nodes=[2]    : {hb_flav0_b}\n"
    f"    (matches refined=[0]: {hb_flav0_a == hb_flav0_b})"
)
print(f"  fugacities={{0: ('a', 'b'), 2: 1}}    : {hb_custom}")

q_sqed4.plot(
    label="index",
    title="Split-Flavor SQED_4: [2]_0 - U(1)_1 - [2]_2",
    figsize=(5.4, 2.5),
    node_size=500,
    font_size=8,
)


# %% [markdown]
# ### 2.3 Overall $\mathfrak{u}(1)$ Decoupling (`decoupling_node`)
#
# In an unframed quiver composed only of unitary gauge nodes
# $\prod_i \mathrm{U}(N_i)$ with cycle-consistent charge ratios
# $q_{ij} L_i = q_{ji} L_j$, the weighted abelian subgroup
# $(\mathrm{e}^{\mathrm{i} L_i \theta})$ leaves all hypermultiplets invariant
# and shifts magnetic fluxes by $m_{i,a} \mapsto m_{i,a} + k L_i$. By default
# (`decoupling_node=None` or `decoupling_node=True`), `mqtools` restricts
# automatic gauge fixing to **long** $\mathfrak{u}(N)$ nodes ($|L_i| = 1$),
# preferring `get_best_cut_vertex(q)` when it is long and choosing maximal rank
# otherwise so the slice $m_{i,-1} = 0$ meets each integer shift orbit once and
# preserves isomorphic-leg caching on star quivers. Refined topological
# fugacities obey $\prod_i z_i^{N_i L_i} = 1$; passing an explicit short-node
# index `decoupling_node=i_short` evaluates short-node ungauging (incorporating
# the residual $\mathbb{Z}_{|L_{i_{\text{short}}}|}$ quotient).

# %%
# Unframed affine A2^(1) quiver: triangle of three U(1) gauge nodes {0, 1, 2}
q_a2_aff = affine_dynkin_quiver("A2")
print(
    f"Affine A2^(1): N_dict={q_a2_aff.N_dict}, edges={q_a2_aff.edges}, "
    f"dim_cb={q_a2_aff.dim_cb}, dim_hb={q_a2_aff.dim_hb}"
)

cb_dec_auto = q_a2_aff.coulomb_hs(order=3, refined=True, decoupling_node=None)
cb_dec_0 = q_a2_aff.coulomb_hs(order=3, refined=True, decoupling_node=0)
cb_dec_1 = q_a2_aff.coulomb_hs(order=3, refined=True, decoupling_node=1)
cb_dec_2 = q_a2_aff.coulomb_hs(order=3, refined=True, decoupling_node=2)

hb_dec_0 = q_a2_aff.higgs_hs(order=3, decoupling_node=0)
hb_dec_1 = q_a2_aff.higgs_hs(order=3, decoupling_node=1)
hb_dec_2 = q_a2_aff.higgs_hs(order=3, decoupling_node=2)

assert cb_dec_auto == cb_dec_0
assert cb_dec_0.unrefine() == cb_dec_1.unrefine() == cb_dec_2.unrefine()
assert hb_dec_0 == hb_dec_1 == hb_dec_2

print("\nExplicit decoupling_node choice on affine A2^(1) (order=3):")
for idx, sr in [(0, cb_dec_0), (1, cb_dec_1), (2, cb_dec_2)]:
    print(
        f"  Coulomb decoupling_node={idx}: fugacities={sr.fugacities}, "
        f"t^1={sr[1]}, unrefined={sr.unrefine()}"
    )
print(
    f"  Higgs   decoupling_node=0,1,2 all equal: {hb_dec_0} "
    f"(minimal A2 nilpotent orbit closure)"
)

# Non-simply-laced C2^(1): nodes 0, 2 are long (|L|=1), node 1 is short (|L|=2)
q_c2_aff = affine_dynkin_quiver("C2")
cb_c2_auto = q_c2_aff.coulomb_hs(order=3, decoupling_node=True)
cb_c2_long2 = q_c2_aff.coulomb_hs(order=3, decoupling_node=2)
cb_c2_short1 = q_c2_aff.coulomb_hs(order=3, decoupling_node=1)
assert cb_c2_auto == cb_c2_long2
assert cb_c2_short1 != cb_c2_auto
print(f"\nNSL C2^(1) long-node auto/node-2 HS : {cb_c2_auto}")
print(f"NSL C2^(1) explicit short-node-1 HS : {cb_c2_short1}")

q_a2_aff.plot(
    layout="circular",
    label="index",
    title="Necklace Affine A2^(1) (Decoupling Nodes 0, 1, 2)",
    figsize=(4.6, 3.6),
    node_size=520,
    font_size=8,
)


# %% [markdown]
# ### 2.4 Grading (`double_charge`, `half_integer`) & `omega_z2_replace`
#
# When a gauge node is coupled to an odd number of fundamental flavors---such
# as $\mathfrak{u}(1)$ with $N_f = 3$ (`Quiver("1 - [3]")`, whose Coulomb branch
# is $\mathbb{C}^2 / \mathbb{Z}_3$)---monopole operators of odd magnetic charge
# $m \in 2\mathbb{Z} + 1$ carry half-integer conformal dimensions
# $\Delta(m) = \frac{3}{2}|m|$. Setting `double_charge=True` rescales
# $t^{1/2} \mapsto t$ so that all exponents become integers.
#
# For orthosymplectic quivers without $\mathrm{SO}(2r+1)$ gauge nodes, the
# monopole sum splits into an integer flux sector $m \in \mathbb{Z}^r$ and a
# Dirac-admissible half-integer coset $m_u \in \mathbb{Z} + \frac{s_u}{2}$
# ($s_u \in \{0, 1\}$) satisfying $q_u s_u \equiv q_v s_v \pmod 2$ across every
# gauge-gauge bond. You can pass `half_integer=True/False`, or specify a partial
# $\mathbb{Z}_2$ central-quotient subset as a list/set of shifted node indices
# or a `{node_id: phase}` mapping. When `refined=True`, the half-integer sector
# is weighted by the discrete $\mathbb{Z}_2$ magnetic parity fugacity $w$
# ($w^2 = 1$), and `omega_z2_replace(expr, omega_var="w")` reduces higher powers
# $w^{2k} \to 1$ and $w^{2k+1} \to w$.

# %%
# 1. Half-integer vs. doubled R-charge grading on U(1) with 3 flavors (C^2/Z_3):
q_u1_nf3 = Quiver("1 - [3]")
hs_half_grade = q_u1_nf3.coulomb_hs(order=3, double_charge=False)
hs_doub_grade = q_u1_nf3.coulomb_hs(order=3, double_charge=True)

print("Grading convention toggle on Quiver('1 - [3]') (C^2 / Z_3, order=3):")
print(
    f"  double_charge=False (half-int t^(3/2), t^(5/2)): {hs_half_grade}\n"
    f"    (double_charge={hs_half_grade.double_charge})"
)
print(
    f"  double_charge=True  (integer  t^3, t^5)        : {hs_doub_grade}\n"
    f"    (double_charge={hs_doub_grade.double_charge})"
)

# 2. Integer vs. half-integer magnetic fluxes & Z_2 fugacity w on SO(2)-[USp(4)]
q_os = Quiver("SO(2) - [USp(4)]")
hs_os_int_only = q_os.coulomb_hs(order=3, half_integer=False)
hs_os_full_unr = q_os.coulomb_hs(order=3, half_integer=True, refined=False)
hs_os_full_ref = q_os.coulomb_hs(order=3, half_integer=True, refined=True)

# Square the w-refined series and reduce w^2 -> 1 via omega_z2_replace:
sq_raw = (hs_os_full_ref * hs_os_full_ref).expand(order=2)
sq_z2_reduced = omega_z2_replace(sq_raw, omega_var="w")

print("\nOrthosymplectic flux sectors & Z_2 fugacity on SO(2) - [USp(4)]:")
print(f"  half_integer=False (m in Z only)            : {hs_os_int_only}")
print(f"  half_integer=True, refined=False (w=1)      : {hs_os_full_unr}")
print(f"  half_integer=True, refined=True  (w-graded) : {hs_os_full_ref}")
print(f"  (hs_os_ref^2) before omega_z2_replace (t<=2): {sq_raw}")
print(f"  (hs_os_ref^2) after  omega_z2_replace (w^2=1): {sq_z2_reduced}")

# 3. Even-lacing NSL Dirac coset (USp(2) ==4==> SO(2)) & USp(2)@adj vs @asym:
q_osp_nsl4 = Quiver(["USp(2)", "SO(2)"], [(0, 1, (1, 4, 1))])
hs_osp_nsl4 = q_osp_nsl4.coulomb_hs(order=4).to_list()
q_usp2_adj = Quiver.from_string("[SO(4)] - USp(2)@adj")
q_usp2_asym = Quiver.from_string("[SO(4)] - USp(2)@asym")
print(
    f"\nEven-lacing OSp NSL USp(2) ==4==> SO(2) CB HS (C^3): {hs_osp_nsl4}"
    f"\n[SO(4)] - USp(2)@adj  (dim_hb={q_usp2_adj.dim_hb}) HB HS: "
    f"{q_usp2_adj.higgs_hs(order=3).to_list()}"
    f"\n[SO(4)] - USp(2)@asym (dim_hb={q_usp2_asym.dim_hb}) HB HS: "
    f"{q_usp2_asym.higgs_hs(order=3).to_list()}"
)

plot_quivers(
    {
        "U(1) - [3] (C^2 / Z_3)": q_u1_nf3,
        "SO(2) - [USp(4)] (Z_2 parity w)": q_os,
    },
    label="algebra",
    node_size=460,
    title="Block 2.4: Half-Integer Grading & Orthosymplectic Parity",
)


# %% [markdown]
# ### 2.5 Per-Node Flux Cutoffs (`max_flux`: Lacing, $\mathrm{SU}(N)$ & Dicts)
#
# When `max_flux=None` (the default), `coulomb_hs` assigns an automatic
# per-node flux bound `max_flux_map[u]` tailored to the quiver geometry:
#
# 1. **`Ugly` theories**: Doubles the base cutoff `base_flux = 2 * order` to
#    capture $\Delta = \frac{1}{2}$ free twisted hypermultiplets.
# 2. **Non-simply-laced lacing ratios**: Scales each gauge node by its
#    normalized root-length ratio $r_u \ge 1$ (`ceil(r_u * node_base)`), giving,
#    e.g., `{0: 2, 1: 2, 2: 6}` on $G_2^{(1)}$ at `order=2` without inflating
#    long-root nodes.
# 3. **$\mathrm{SU}(N \ge 3)$ traceless Weyl chambers**: Enforces the floor
#    $\lfloor 2\,\text{base\_flux}\,(N - 1)/N \rfloor$ across unframed
#    $\mathrm{SU}(N \ge 3)$ components so asymmetric traceless fluxes such as
#    $m = (2, 2, -4)$ ($|m_a| = 4 > 3$ at $\Delta = 3$) are retained.
# 4. **Manual overrides**: Passing an `int` enforces a uniform bound on all
#    gauge nodes, whereas passing a `dict[int, int]` overrides specific nodes
#    and leaves omitted nodes at their automatic defaults.

# %%
q_g2_aff = affine_dynkin_quiver("G2")
hs_g2_auto = q_g2_aff.coulomb_hs(order=2)
hs_g2_dict = q_g2_aff.coulomb_hs(order=2, max_flux={2: 6})
assert hs_g2_auto == hs_g2_dict
assert hs_g2_auto.to_list() == [1, 14, 77]

q_su3_star = Quiver(
    [1, 2, "SU(3)", 2, 1, 1],
    [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 4, 1), (2, 5, 1)],
)
hs_su3_auto = q_su3_star.coulomb_hs(order=3)
hs_su3_ref = q_su3_star.coulomb_hs(order=3, max_flux=5)
assert hs_su3_auto == hs_su3_ref

print(f"G2^(1) auto / dict max_flux (order=2): {hs_g2_auto}")
print(f"SU(3)-hub star auto max_flux (order=3): {hs_su3_auto}")


# %% [markdown]
# ## Block 3: Progressive Manipulation, Arithmetic & Export of `SeriesResult`
#
# ### 3.1 Indexing, Slicing, `.coeff()`, `.coefficients()` & `.to_list()`
#
# A `SeriesResult` supports direct subscripting `hs[k]` by integer or
# half-integer degree $k$, slice extraction `hs[start:stop:step]`,
# multi-signature coefficient extraction via `hs.coeff(...)`, ordered
# dictionary conversion via `hs.coefficients(as_sympy=...)`, and dense list
# conversion via `hs.to_list(order=...)`.

# %%
# Use refined T(SU(3)) Coulomb series (order=3) and half-integer U(1)-[3]:
hs_ref3 = q_tsu3.coulomb_hs(order=3, refined=True)
z0, z1 = hs_ref3.fugacities

print("1. Degree indexing hs[k] and slicing hs[start:stop:step]:")
print(f"  hs_ref3[0]         = {hs_ref3[0]}")
print(f"  hs_ref3[1]         = {hs_ref3[1]}")
print(f"  hs_ref3.unrefine()[0:4]   = {hs_ref3.unrefine()[0:4]}")
print(f"  hs_ref3.unrefine()[0:4:2] = {hs_ref3.unrefine()[0:4:2]}")
print(
    f"  Half-integer lookup hs_half_grade[1.5] = {hs_half_grade[1.5]}, "
    f"hs_half_grade[2.5] = {hs_half_grade[2.5]}"
)

print("\n2. Flexible .coeff(...) lookups:")
print(f"  hs_ref3.coeff(1)          (coeff of t^1)   = {hs_ref3.coeff(1)}")
print(
    f"  hs_ref3.coeff('z0', 1)    (coeff of z0^1)  = {hs_ref3.coeff('z0', 1)}"
)
print(
    f"  hs_ref3.coeff(1, 'z0')    (degree-first)   = {hs_ref3.coeff(1, 'z0')}"
)
print(
    f"  hs_ref3.coeff('z0', 0)[1] (z0^0 terms at t^1) = "
    f"{hs_ref3.coeff('z0', 0)[1]}"
)
assert hs_ref3.coeff("z0", 1) == hs_ref3.coeff(1, "z0") == hs_ref3.coeff(z0, 1)

print("\n3. .coefficients() and .to_list():")
print(
    f"  hs_ref3.unrefine().coefficients() = {hs_ref3.unrefine().coefficients()}"
)
print(f"  hs_ref3.unrefine().to_list()      = {hs_ref3.unrefine().to_list()}")
print(
    f"  hs_ref3.unrefine().to_list(order=2)= "
    f"{hs_ref3.unrefine().to_list(order=2)}"
)
print(f"  hs_half_grade.coefficients()      = {hs_half_grade.coefficients()}")
print(f"  hs_half_grade.to_list() (1/2 step)= {hs_half_grade.to_list()}")


# %% [markdown]
# ### 3.2 Symbolic Substitution `hs.subs(...)` & Unrefinement (`unrefine`)
#
# `hs.subs(...)` accepts a mapping dictionary, a positional `(old, new)` pair,
# an iterable of pairs, or keyword arguments, automatically matching string
# names against the free `Symbol` instances in the series.
#
# `hs.unrefine(...)` and top-level `unrefine(hs, ...)` specialize all or
# selected fugacities to $1$ by quiver node index (`int`), fugacity name or
# prefix (`str`), or `Symbol`, pruning `hs.node_fugacities` in place.

# %%
# 1. All four calling forms of hs.subs(...):
sub_dict = hs_ref3.subs({"z0": 1})
sub_pair = hs_ref3.subs("z0", 1)
sub_list = hs_ref3.subs([("z0", 1), ("z1", 1)])
sub_kw = hs_ref3.subs(z0=1, z1=1)

assert sub_dict == sub_pair
assert sub_list == sub_kw == hs_ref3.unrefine()

print("1. Symbolic substitution via hs.subs(...):")
print(f"  hs_ref3.subs({{'z0': 1}})[1]           = {sub_dict[1]}")
print(f"  hs_ref3.subs('z0', 1)[1]             = {sub_pair[1]}")
print(f"  hs_ref3.subs([('z0', 1), ('z1', 1)]) = {sub_list}")
print(f"  hs_ref3.subs(z0=1, z1=1)             = {sub_kw}")

# 2. Progressive unrefinement by node index, symbol/name, prefix, or full:
step1_node0 = hs_ref3.unrefine(0)  # unrefine gauge node 0 (z0 -> 1)
step2_node1 = step1_node0.unrefine("z1")  # unrefine remaining fugacity z1 -> 1
top_unref_0 = unrefine(hs_ref3, 0)
top_unref_all = unrefine(hs_ref3)

assert step1_node0 == top_unref_0
assert step2_node1 == top_unref_all == hs_ref3.unrefine()

# Prefix unrefinement on the two-flavor-node Higgs series hb_full:
hb_drop_yf0 = hb_full.unrefine("yf0")  # drops SU(2)_0 fugacity yf0_1, keeps xf0
hb_drop_node0 = hb_full.unrefine(0)  # drops both yf0_1 and xf0 on flavor node 0

print("\n2. Progressive unrefinement on Coulomb and Higgs series:")
print(
    f"  hs_ref3.unrefine(0)      : t^1={step1_node0[1]}, "
    f"node_fugacities={step1_node0.node_fugacities}"
)
print(
    f"  step1_node0.unrefine('z1'): {step2_node1}, "
    f"node_fugacities={step2_node1.node_fugacities}"
)
print(f"  unrefine(hs_ref3)        : {top_unref_all}")
print(f"  hb_full.unrefine('yf0')  : fugacities={hb_drop_yf0.fugacities}")
print(
    f"  hb_full.unrefine(0)      : fugacities={hb_drop_node0.fugacities}, "
    f"node_fugacities={hb_drop_node0.node_fugacities}"
)


# %% [markdown]
# ### 3.3 Arithmetic, `.collect()` / `collect_expansion` & LaTeX / Mathematica
#
# Because the moduli space of a disconnected quiver $\mathcal{Q}_1 \sqcup
# \mathcal{Q}_2$ is the direct product $\mathcal{M}(\mathcal{Q}_1) \times
# \mathcal{M}(\mathcal{Q}_2)$, its Hilbert series equals the product
# $\text{HS}(\mathcal{Q}_1)\,\text{HS}(\mathcal{Q}_2)$ truncated to the common
# expansion order. Expanded multivariate polynomials are grouped by powers of
# $t$ via `hs.collect()` or `collect_expansion(expr)`, and exported in
# ascending powers of $t$ via `hs.to_latex()` / `to_latex(hs)` and
# `hs.to_mathematica()` / `to_mathematica(hs)`.

# %%
# 1. Product factorization on a disconnected union Q = (1 - [2]) |_| (1 - [2]):
q_a1 = Quiver("1 - [2]")
q_disj = Quiver(
    [1, "[2]", 1, "[2]"],
    [(0, 1), (2, 3)],
)
hs_a1 = q_a1.coulomb_hs(order=4)
hs_disj = q_disj.coulomb_hs(order=4)
hs_prod = (hs_a1 * hs_a1).expand(order=4)
assert hs_prod == hs_disj

print("1. Disconnected quiver product factorization (order=4):")
print(f"  HS(1 - [2])                        = {hs_a1}")
print(f"  (HS(1 - [2])^2).expand(order=4)    = {hs_prod}")
print(f"  HS((1 - [2]) |_| (1 - [2]))        = {hs_disj}")
print(f"  Exact match (hs_prod == hs_disj)   : {hs_prod == hs_disj}")

# 2. Grouping terms in powers of t via .collect() and collect_expansion():
hs_c2 = q_tsu3.coulomb_hs(order=2, refined=True)
collected_meth = hs_c2.collect()
collected_func = collect_expansion(hs_c2.expr)
assert collected_meth == collected_func

print("\n2. Grouping in powers of t and exporting to LaTeX / Mathematica:")
print(
    "  hs_c2.collect() == collect_expansion(hs_c2.expr): "
    f"{collected_meth == collected_func}"
)
print(f"  hs_c2.to_latex()       : {hs_c2.to_latex()}")
print(f"  to_latex(hs_c2)        : {to_latex(hs_c2)}")
print(f"  hs_c2._repr_latex_()   : {hs_c2._repr_latex_()}")
print(f"  hs_c2.to_mathematica() : {hs_c2.to_mathematica()}")
print(f"  to_mathematica(hs_c2)  : {to_mathematica(hs_c2)}")

plot_quivers(
    {
        "Connected: 1 - [2]": q_a1,
        "Disconnected Union: (1 - [2]) |_| (1 - [2])": q_disj,
    },
    node_size=420,
    title="Block 3.3: Disconnected Quiver Product Factorization",
)
