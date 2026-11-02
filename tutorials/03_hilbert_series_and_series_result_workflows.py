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
# For a $3\text{d}\;\mathcal{N}=4$ quiver gauge theory $\mathcal{Q}$, the
# chiral rings of the Coulomb branch $\mathcal{M}_{\mathcal{C}}(\mathcal{Q})$
# and Higgs branch $\mathcal{M}_{\mathcal{H}}(\mathcal{Q})$ are graded by the
# Cartan subalgebra $\text{U}(1)_C \times \text{U}(1)_H \subset \text{SU}(2)_C
# \times \text{SU}(2)_H$ of the R-symmetry group and refined by topological or
# flavor global symmetry fugacities.
#
# In `mqtools`, both moduli space branches are evaluated through three
# equivalent interfaces:
#
# 1. **Unified top-level dispatcher**:
#    `hilbert_series(q, branch="coulomb" | "cb" | "higgs" | "hb" | "both" |
#    "all", ...)` (also directly callable on the module via
#    `mq.hilbert_series(q, ...)`),
# 2. **Explicit top-level branch functions**:
#    `hilbert_series_coulomb_branch(q, ...)` and
#    `hilbert_series_higgs_branch(q, ...)`, and
# 3. **Fluent `Quiver` methods**: `q.hilbert_series(...)`, `q.coulomb_hs(...)`,
#    and `q.higgs_hs(...)`.
#
# When `as_list=False` (the default), every evaluator returns a `SeriesResult`
# object—a SymPy-interoperable power series container that formats expansions
# in ascending powers of the grading variable $t$ and provides methods for
# degree indexing, fugacity substitution, progressive unrefinement, plethystic
# calculus (`pl`, `pe`, `pef`, `plf`), palindromic rational resummation
# (`resum`), and LaTeX or Mathematica export.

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
    pe,
    pef,
    pl,
    plf,
    plot_quivers,
    resum_hilbert_series,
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
# $\Gamma_{G^\vee} / \mathcal{W}_G$:
# $$
# \text{HS}_{\mathcal{C}}(t; \mathbf{z}) =
# \sum_{\mathbf{m} \in \Gamma_{G^\vee} / \mathcal{W}_G}
# t^{2\Delta(\mathbf{m})}\, \mathbf{z}^{\mathbf{J}(\mathbf{m})}\,
# P_G(t; \mathbf{m})\,,
# \tag{1}
# $$
# where $P_G(t; \mathbf{m}) = \prod_{i \in V_G} P_{G_i}(t; \mathbf{m}_i)$ is
# the Casimir dressing factor of the residual gauge group $G(\mathbf{m})
# \subset G$ preserved by the magnetic flux $\mathbf{m}$,
# $\mathbf{z}^{\mathbf{J}(\mathbf{m})} = \prod_{i} z_i^{\sum_a m_{i,a}}$
# weights unitary gauge nodes by their topological $\text{U}(1)_{J_i}$ charges,
# and twice the conformal dimension $2\Delta(\mathbf{m})$ is
# $$
# 2\Delta(\mathbf{m}) =
# \sum_{e \in E(\mathcal{Q})} \sum_{\rho_e} |\rho_e(\mathbf{m})|
# - 2 \sum_{i \in V_G} \sum_{\alpha \in \Phi^+_i} |\alpha(\mathbf{m}_i)|\,.
# \tag{2}
# $$
# By default (`double_charge=False`), `mqtools` grades the series so that
# $\Delta = 1$ sits at $t^1$ (matching the standard nilpotent-orbit grading
# where spin-$1$ $\text{SU}(2)_R$ generators carry degree $t^1$); passing
# `double_charge=True` rescales $t^{1/2} \mapsto t$ so half-integer monopole
# dimensions $\Delta \in \mathbb{Z} + \frac{1}{2}$ map to odd integer powers
# of $t$.
#
# On the Higgs branch $\mathcal{M}_{\mathcal{H}}(\mathcal{Q}) =
# \mu_{\mathbb{C}}^{-1}(0) // G_{\mathbb{C}}$, the Hilbert series is given by
# the Molien--Weyl plethystic contour integral over the maximal torus
# $T_G \subset G$:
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
# ### 1.2 Benchmark Verification on Self-Mirror $T(\text{SU}(3))$
#
# The linear quiver $T(\text{SU}(3)) = \text{U}(1) - \text{U}(2) -
# [\text{SU}(3)]$ is self-dual under $3\text{d}$ mirror symmetry: both
# $\mathcal{M}_{\mathcal{C}}(T(\text{SU}(3)))$ and
# $\mathcal{M}_{\mathcal{H}}(T(\text{SU}(3)))$ coincide with the closure of the
# regular nilpotent orbit $\overline{\mathcal{O}}_{[3]}(\mathfrak{sl}_3)$ of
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
# $N_f$ introduces $\text{SU}(N_f)$ Cartan fugacities
# `yf{f}_1, ..., yf{f}_{N_f-1}` together with a baryonic $\text{U}(1)$ fugacity
# `xf{f}` (for $\text{U}(N_f)$ flavor nodes). When a quiver has multiple flavor
# nodes—such as $\text{U}(1)$ SQED with $N_f = 2 + 2 = 4$ flavors split into
# `[2]_0 - 1_1 - [2]_2`—passing `refined=[0]`, `unrefine_nodes=[2]`, or
# `fugacities={0: ("a", "b"), 2: 1}` refines only the selected flavor sector
# prior to gauge integration.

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
# ### 2.3 Overall $\text{U}(1)$ Decoupling (`decoupling_node`)
#
# In an unframed quiver composed exclusively of unitary gauge nodes
# $\prod_i \text{U}(N_i)$ with cycle-consistent charge ratios
# $q_{ij} L_i = q_{ji} L_j$, the weighted abelian subgroup
# $(\mathrm{e}^{\mathrm{i} L_i \theta})$ acts trivially on all hypermultiplets
# and shifts magnetic fluxes by $m_{i,a} \mapsto m_{i,a} + k L_i$. By default
# (`decoupling_node=None` or `decoupling_node=True`), `mqtools` restricts
# automatic gauge fixing to **long** $\text{U}(N)$ nodes ($|L_i| = 1$),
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
# When a gauge node is coupled to an odd number of fundamental flavors—such as
# $\text{U}(1)$ with $N_f = 3$ (`Quiver("1 - [3]")`, whose Coulomb branch is
# $\mathbb{C}^2 / \mathbb{Z}_3$)—monopole operators of odd magnetic charge
# $m \in 2\mathbb{Z} + 1$ carry half-integer conformal dimensions
# $\Delta(m) = \frac{3}{2}|m|$. Setting `double_charge=True` rescales
# $t^{1/2} \mapsto t$ so that all exponents become integers.
#
# For orthosymplectic quivers without $\text{SO}(2r+1)$ gauge nodes, the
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
# ### 2.5 Per-Node Flux Cutoffs (`max_flux`: Lacing, $\text{SU}(N)$ & Dicts)
#
# When `max_flux=None` (the default), `coulomb_hs` assigns an automatic
# per-node flux bound `max_flux_map[u]` tailored to the quiver geometry:
#
# 1. **`Ugly` theories**: Doubles the base cutoff `base_flux = 2 * order` to
#    capture $\Delta = \frac{1}{2}$ free twisted hypermultiplets.
# 2. **Non-simply-laced lacing ratios**: Scales each gauge node by its
#    normalized root-length ratio $r_u \ge 1$ (`ceil(r_u * node_base)`), giving
#    e.g. `{0: 2, 1: 2, 2: 6}` on $G_2^{(1)}$ at `order=2` without inflating
#    long-root nodes.
# 3. **$\text{SU}(N \ge 3)$ traceless Weyl chambers**: Enforces the floor
#    $\lfloor 2\,\text{base\_flux}\,(N - 1)/N \rfloor$ across unframed
#    $\text{SU}(N \ge 3)$ components so asymmetric traceless fluxes such as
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
# prefix (`str`), or `Symbol`, pruning `hs.node_fugacities` automatically.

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


# %% [markdown]
# ## Block 4: Plethystic Calculus (`pl`, `pe`, `pef`, `plf`) & Resummation
#
# ### 4.1 Bosonic Plethystic Logarithm (`pl`) and Exponential (`pe`)
#
# Given a multi-graded series $f(t; \mathbf{z}) = \sum_{n \ge 1} c_n(\mathbf{z})
# t^n$ with vanishing constant term, the bosonic **Plethystic Exponential**
# $\text{PE}[f]$ generates the character of the symmetric algebra
# $\text{Sym}^\bullet(V)$, while its inverse—the **Plethystic Logarithm**
# $\text{PL}[g]$ defined via Möbius inversion on $g(t; \mathbf{z}) = 1 +
# \sum_{n \ge 1} a_n(\mathbf{z})\, t^n$—isolates single-trace chiral ring
# generators and their syzygy relations:
# $$
# \text{PE}\!\left[f(t; \mathbf{z})\right] =
# \exp\!\left(\sum_{k=1}^{\infty} \frac{f(t^k; \mathbf{z}^k)}{k}\right)\,,
# \qquad
# \text{PL}\!\left[g(t; \mathbf{z})\right] =
# \sum_{k=1}^{\infty} \frac{\mu(k)}{k} \log g(t^k; \mathbf{z}^k)\,,
# \tag{4}
# $$
# where $\mu(k)$ is the Möbius function and $\mathbf{z}^k = (z_1^k, \dots,
# z_r^k)$ is the $k$-th Adams operation.
#
# In $\text{PL}[\text{HS}(t; \mathbf{z})] = \sum_{m \ge 1} p_m(\mathbf{z})\,
# t^m$:
# - **Positive terms ($p_m > 0$)** count single-trace chiral ring **generators**
#   at degree $t^m$,
# - **Negative terms ($p_m < 0$)** count **relations** (syzygies) among those
#   generators, and
# - **Finite termination** ($p_m = 0$ for all $m > m_{\max}$) characterizes a
#   **complete intersection** (such as $\mathbb{C}^2 / \mathbb{Z}_N$ or the
#   regular nilpotent orbit closure
#   $\overline{\mathcal{O}}_{[3]}(\mathfrak{sl}_3)$), whereas an infinite
#   alternating tail characterizes a **non-complete intersection** (such as the
#   minimal nilpotent orbit closure
#   $\overline{\mathcal{O}}_{\text{min}}(\mathfrak{sl}_3)$).

# %%
# 1. Complete intersection hypersurface: C^2 / Z_3 (Quiver("1 - [3]"))
# With order=4 and double_charge=True, t^(1/2) -> t^1 so the series reaches t^8:
hs_c2z3 = q_u1_nf3.coulomb_hs(order=4, double_charge=True)
pl_c2z3 = hs_c2z3.pl(order=8)

# 2. Complete intersection orbit closure: T(SU(3)) (regular sl_3 orbit, order=6)
hs_tsu3_6 = q_tsu3.coulomb_hs(order=6)
pl_tsu3_meth = hs_tsu3_6.pl()
pl_tsu3_func = pl(hs_tsu3_6, order=6)
assert pl_tsu3_meth == pl_tsu3_func

# 3. Non-complete intersection: affine A2^(1) (minimal sl_3 orbit, order=6)
hs_min_a2 = q_a2_aff.coulomb_hs(order=6)
pl_min_meth = hs_min_a2.pl()
pl_min_func = pl(hs_min_a2, order=6)
pl_min_list_u = hs_min_a2.pl(as_list=True)  # u = t^(1/2) grid (2*order+1)
pl_min_list_t = pl(hs_min_a2.to_list())  # integer t^k grid (order+1)

assert pl_min_meth == pl_min_func
assert (
    pl_min_meth.to_list()
    == pl_min_list_t
    == pl_min_list_u[::2]
    == [0, 8, -9, 16, -45, 144, -456]
)

# 4. Refined Plethystic Logarithm on T(SU(3)) (order=2, Adams z_i -> z_i^k):
pl_tsu3_ref = hs_c2.pl(order=2)

# 5. Exact round-trip inversion PE[PL[HS]] == HS (unrefined, refined, and list):
pe_c2z3 = pl_c2z3.pe(order=8)
pe_tsu3 = pl_tsu3_meth.pe(order=6)
pe_tsu3_func = pe(pl_tsu3_meth, order=6)
pe_min_list = pe(pl_min_list_t)
pe_tsu3_ref = pl_tsu3_ref.pe(order=2)

assert pe_c2z3 == hs_c2z3
assert pe_tsu3 == pe_tsu3_func == hs_tsu3_6
assert pe_min_list == hs_min_a2.to_list()
assert pe_tsu3_ref == hs_c2

print(
    "1. Complete intersection hypersurface C^2 / Z_3 "
    "(Quiver('1 - [3]'), double_charge=True):"
)
print(f"  HS(t)         = {hs_c2z3}")
print(
    f"  PL[HS](t)     = {pl_c2z3}  "
    "(terminates at t^6: 1 gen at t^2, 2 gens at t^3, 1 relation at t^6)"
)
print(f"  PE[PL[HS]](t) = {pe_c2z3}  (matches HS: {pe_c2z3 == hs_c2z3})")

print(
    "\n2. Complete intersection orbit closure T(SU(3)) "
    "(regular sl_3 orbit, order=6):"
)
print(f"  HS(t)         = {hs_tsu3_6}")
print(
    f"  PL[HS](t)     = {pl_tsu3_meth}  "
    "(terminates at t^3: 8 adj gens at t^1, Casimir relations at t^2 and t^3)"
)
print(f"  PE[PL[HS]] == HS: {pe_tsu3 == hs_tsu3_6}")

print(
    "\n3. Non-complete intersection affine A2^(1) "
    "(minimal sl_3 orbit, order=6):"
)
print(f"  HS(t)               = {hs_min_a2}")
print(
    f"  hs.pl() / pl(hs)    = {pl_min_meth}  "
    "(8 adj gens at t^1, 9 relations at t^2, infinite syzygy tower)"
)
print(f"  pl(hs.to_list())    = {pl_min_list_t}")
print(f"  hs.pl(as_list=True) = {pl_min_list_u} (t^(1/2) grid)")
print(f"  pe(pl_list) == list : {pe_min_list == hs_min_a2.to_list()}")

print("\n4. Refined PL and PE on T(SU(3)) (order=2):")
print(f"  PL[HS_ref] coeff t^1 (+chi_[1,1])        = {pl_tsu3_ref[1]}")
print(f"  PL[HS_ref] coeff t^2 (-Tr(M^2) singlet)  = {pl_tsu3_ref[2]}")
print(f"  pl_tsu3_ref.pe(order=2) == hs_c2         : {pe_tsu3_ref == hs_c2}")


# %% [markdown]
# ### 4.2 Fermionic Plethystic Calculus (`pef`, `plf`) & Multi-Fugacity Dispatch
#
# For grassmannian (anticommuting) generators, the **fermionic Plethystic
# Exponential** $\text{PEF}[f]$ and its inverse $\text{PLF}[g]$ weight the
# $k$-th Adams operation by $(-1)^{k+1}$, generating the exterior algebra
# $\Lambda^\bullet(V)$:
# $$
# \text{PEF}\!\left[f(t; \mathbf{z})\right] =
# \exp\!\left(
#   \sum_{k=1}^{\infty} \frac{(-1)^{k+1} f(t^k; \mathbf{z}^k)}{k}
# \right)\,,
# \qquad
# \text{PLF}\!\left[g(t; \mathbf{z})\right] =
# \sum_{k=1}^{\infty} \frac{h(k)}{k} \log g(t^k; \mathbf{z}^k)\,,
# \tag{5}
# $$
# where $h(k)$ is the Dirichlet inverse of $(-1)^{k+1}$ ($h(m) = \mu(m)$ for
# odd $m$ and $h(2^a m) = 2^{a-1}\mu(m)$ for $a \ge 1$). Because an
# $N$-dimensional grassmannian multiplet $\psi_1, \dots, \psi_N$ anticommutes
# ($\psi_a \psi_b = -\psi_b \psi_a$), $\text{PEF}[\chi_V\, t] =
# \sum_{k=0}^N \chi_{\Lambda^k V}\, t^k$ terminates at degree $t^N$.
#
# All four plethystic operators (`pe`, `pl`, `pef`, `plf`) accept symbolic
# expressions, strings, coefficient lists, or existing series directly without
# requiring any manual container imports, routing integer-coefficient Laurent
# polynomials through the fast sparse `PolySeries` engine automatically. When
# `pl` or `plf` receives a series whose constant term is $c_0 \neq 1$, it
# divides the series by $c_0$ and emits an `MqtoolsWarning`; pass `warn=False`
# (e.g. `pl(expr, t, order=4, warn=False)` or `hs.pl(warn=False)`) or use
# `with mq.mute_warnings():` to silence that normalization notice.

# %%
# 1. Fermionic SU(3) triplet at degree t^1: chi_3(y1, y2) = y1 + y2/y1 + 1/y2
t, y1, y2 = symbols("t y1 y2")
f_ferm = (y1 + y2 / y1 + 1 / y2) * t

ext_func = pef(f_ferm, order=4)
ext_meth = ext_func.plf(order=4).pef(order=4)
ext_unr = ext_func.unrefine()

# Invert via .plf() and plf(...) across SeriesResult, strings, and lists:
inv_meth = ext_func.plf(order=4)
inv_func = plf(ext_func, order=4)
ferm_str = pef("3*t", order=4)
ferm_list = pef([0, 3, 0, 0, 0])
inv_list = plf(ferm_list)

assert ext_meth == ext_func
assert inv_meth == inv_func == f_ferm
assert ferm_str == ext_unr
assert ferm_list == [1, 3, 3, 1, 0]
assert inv_list == [0, 3, 0, 0, 0]

print("1. Fermionic Plethystic Calculus (PEF & PLF) on an SU(3) triplet:")
print(f"  Input f_ferm(t; y1, y2)        = {f_ferm}")
print(f"  pef(f_ferm, order=4)           = {ext_func}")
print(
    f"  pef(f_ferm, order=4).unrefine()= {ext_unr}  "
    "(exterior algebra Lambda^0 + Lambda^1 t + Lambda^2 t^2 + Lambda^3 t^3)"
)
print(f"  PLF[PEF[f_ferm]] == f_ferm     : {inv_meth == f_ferm}")
print(f"  String mode pef('3*t', order=4)= {ferm_str}")
print(f"  List mode pef([0, 3, 0, 0, 0]) = {ferm_list}")
print(f"  List mode plf({ferm_list}) = {inv_list}")

# 2. Multi-variable Laurent plethystic round-trips on an SU(2)_x x SU(2)_y
#    bifundamental (4 states) without manual container imports:
x, y = symbols("x y")
gen_xy = (x + 1 / x) * (y + 1 / y) * t

bos_xy = pe(gen_xy, order=4)
bos_pl_back = bos_xy.pl(order=4)
ferm_xy = pef(gen_xy, order=4)
ferm_plf_back = ferm_xy.plf(order=4)

assert bos_pl_back == pl(bos_xy, order=4) == gen_xy
assert ferm_plf_back == plf(ferm_xy, order=4) == gen_xy

print("\n2. Multi-variable SU(2)_x x SU(2)_y bifundamental plethystics:")
print(f"  Input gen_xy                   = {gen_xy}")
print(f"  pe(gen_xy, order=4).unrefine() = {bos_xy.unrefine()} (Sym^k(C^4))")
print(f"  pl(pe(gen_xy)) == gen_xy       : {bos_pl_back == gen_xy}")
print(
    f"  pef(gen_xy, order=4).unrefine()= {ferm_xy.unrefine()} "
    "(Lambda^k(C^4), terminates at t^4)"
)
print(f"  plf(pef(gen_xy)) == gen_xy     : {ferm_plf_back == gen_xy}")


# %% [markdown]
# ### 4.3 Palindromic Rational Resummation (`resum` & `resum_hilbert_series`)
#
# Conical $3\text{d}\;\mathcal{N}=4$ Coulomb and Higgs branches are symplectic
# singularities (and therefore Gorenstein), so their unrefined Hilbert series
# admit a closed rational generating function
# $$
# \text{HS}(t) = \frac{P(t)}{\prod_{i} (1 - t^{d_i})^{a_i}}\,,
# \qquad
# P(t) = t^{\deg P}\, P(t^{-1})\,,
# \tag{6}
# $$
# with a palindromic numerator $P(t)$ displayed in ascending powers of $t$.
# Both `hs.resum(max_denom_power=...)` and `resum_hilbert_series(hs, ...)`
# extract candidate generator degrees $d_i$ from the positive terms of
# $\text{PL}[\text{HS}(t)]$ and search over exponent tuples $(a_1, \dots, a_s)$
# until the truncated product $\text{HS}(t)\prod_i (1 - t^{d_i})^{a_i}$ forms
# a palindromic polynomial. When half-integer powers $t^{k/2}$ are present
# (`double_charge=False`), `resum_hilbert_series` automatically substitutes
# $u = t^{1/2}$ and returns a closed rational function in $t^{1/2}$.
#
# Because `resum()` returns a `SeriesResult`, the closed rational fraction
# supports every `SeriesResult` and plethystic method (`to_latex`,
# `to_mathematica`, `rat[k]`, `rat.coeff(k)`, `rat.coefficients()`,
# `rat.to_list(order=...)`, `rat.expand(order=...)`, and `rat.pl(order=...)` /
# `pl(rat, order=...)`), including higher-order Taylor extrapolation beyond the
# truncation order used to compute the original series.

# %%
# 1. Benchmark table of truncated series -> closed rational functions:
resum_benchmarks = [
    ("T(SU(2)) [C^2/Z_2]", Quiver("1 - [2]"), 6, False),
    ("Affine A2^(1) [min. A2]", affine_dynkin_quiver("A2"), 8, False),
    ("T(SU(3)) [reg. A2]", Quiver("1 - 2 - [3]"), 8, False),
    ("U(1)-[3] (double_charge=True)", Quiver("1 - [3]"), 4, True),
    ("U(1)-[3] (half-int t^(1/2))", Quiver("1 - [3]"), 6, False),
]

print("1. Palindromic Rational Resummation (hs.resum & resum_hilbert_series):")
for label, q_bench, ord_k, dbl in resum_benchmarks:
    hs_trunc = q_bench.coulomb_hs(order=ord_k, double_charge=dbl)
    eff_ord = 2 * ord_k if dbl else ord_k
    rat_meth = hs_trunc.resum(order=eff_ord)
    rat_func = resum_hilbert_series(hs_trunc, order=eff_ord)
    assert rat_meth is not None and rat_meth == rat_func
    # Directly Taylor-expand rat_meth via .expand(order=eff_ord) & .to_list():
    reexpanded = rat_meth.expand(order=eff_ord)
    assert reexpanded == hs_trunc
    assert rat_meth.to_list(order=eff_ord) == hs_trunc.to_list(order=eff_ord)
    print(f"  {label:<30}:")
    print(f"    truncated (order={ord_k}) = {hs_trunc}")
    print(f"    resummed P(t)/Q(t)  = {rat_meth}")
    print(f"    rat.to_latex()      = {rat_meth.to_latex()}")
    print(f"    rat.to_mathematica()= {rat_meth.to_mathematica()}")

# 2. Full SeriesResult & plethystic methods on a resummed rational fraction
#    and on a refined complete-intersection series (C^2 / Z_2):
hs_tsu3_8 = q_tsu3.coulomb_hs(order=8)
rat_tsu3 = hs_tsu3_8.resum()
rat_min_a2 = hs_min_a2.resum()
assert rat_tsu3 is not None and rat_min_a2 is not None
assert str(rat_tsu3) == "(1 + 2*t + 2*t**2 + t**3)/(1 - t)**6"
assert str(rat_min_a2) == "(1 + 4*t + t**2)/(1 - t)**4"

# Extrapolate to degree k=10 beyond original truncation order:
assert rat_tsu3[10] == rat_tsu3.coeff(10) == 10373
assert rat_min_a2[10] == rat_min_a2.coeff(10) == 1331  # (10 + 1)^3 = 1331
assert rat_tsu3.pl(order=6) == pl(rat_tsu3, order=6) == hs_tsu3_6.pl()
assert rat_min_a2.pl(order=6) == pl(rat_min_a2, order=6) == hs_min_a2.pl()

# Refined complete-intersection series on C^2 / Z_2 via string pe(...) without
# declaring symbols or importing SeriesResult:
ref_c2z2 = pe("(1 + z + 1/z)*t - t^2", order=4)
assert ref_c2z2.unrefine() == q_a1.coulomb_hs(order=4)
assert str(ref_c2z2.pl(order=4).unrefine()) == "3*t - t**2"

print(
    "\n2. Methods & higher-order extrapolation on resummed T(SU(3)) "
    f"({rat_tsu3}):"
)
print(f"  rat_tsu3.to_list(order=8)     = {rat_tsu3.to_list(order=8)}")
print(f"  rat_tsu3[10] (extrapolated!)  = {rat_tsu3[10]}")
print(f"  rat_min_a2[10] ((10+1)^3)     = {rat_min_a2[10]}")
print(f"  rat_tsu3.expand(order=4)      = {rat_tsu3.expand(4)}")
print(f"  rat_tsu3.pl(order=6)          = {rat_tsu3.pl(order=6)}")
print(f"  rat_min_a2.pl(order=6)        = {rat_min_a2.pl(order=6)}")
print(f"  Refined C^2/Z_2 via pe(...)   = {ref_c2z2}")
print(f"  ref_c2z2.unrefine().resum()   = {ref_c2z2.unrefine().resum()}")
print(f"  ref_c2z2.pl(order=3)          = {ref_c2z2.pl(order=3)}")

# %% [markdown]
# ### 4.4 `Spin(N)` Gauge Nodes and Parallel Signed Unitary Edges
#
# Both Coulomb- and Higgs-branch Hilbert series support:
# - **`Spin(N)` gauge nodes**: Restricting the orthogonal coweight lattice to
#   the even-sum spinor sublattice $\sum_a m_a \in 2\mathbb{Z}$ (plus half-odd
#   sectors $\mathbb{Z} + \tfrac{1}{2}$) on the Coulomb branch, while matching
#   the continuous `SO(N)` Weyl integration on the Higgs branch.
# - **Parallel and opposite-sign unitary edges**: Passing multiple edges
#   `((1, 1, 1), (1, 1, -1))` between two `U(1)` nodes evaluates both
#   $|q_u m_u - q_v m_v|$ (for $q_u q_v > 0$) and $|q_u m_u + |q_v| m_v|$ (for
#   $q_u q_v < 0$), matching the integer-flux `SO(2)-SO(2)` orthosymplectic
#   bifundamental on both branches.

# %%
# 1. Spin(3)-[USp(6)] vs SU(2)-[SO(6)] (Coulomb) and SO(3)-[USp(6)] (Higgs)
q_spin3 = Quiver("Spin(3)-[USp(6)]")
q_su2_so6 = Quiver("SU(2)-[SO(6)]")
q_so3_usp6 = Quiver("SO(3)-[USp(6)]")

hs_cb_spin3 = q_spin3.coulomb_hs(order=6)
hs_cb_su2 = q_su2_so6.coulomb_hs(order=6)
assert hs_cb_spin3 == hs_cb_su2

hs_hb_spin3 = q_spin3.higgs_hs(order=4, refined=False)
hs_hb_so3 = q_so3_usp6.higgs_hs(order=4, refined=False)
assert hs_hb_spin3 == hs_hb_so3

print("1. Spin(3)-[USp(6)] Coulomb & Higgs Branch Hilbert Series:")
print(f"  CB HS (Spin(3)-[USp(6)]) = {hs_cb_spin3}")
print(f"  CB HS (SU(2)-[SO(6)])    = {hs_cb_su2}")
print(f"  HB HS (Spin(3)-[USp(6)]) = {hs_hb_spin3}")

# 2. Parallel opposite-sign unitary edges ((1, 1, 1), (1, 1, -1)) vs SO(2)-SO(2)
q_par_u1 = Quiver(
    ["U(1)", "U(1)", "[U(2)]"],
    [(0, 1, (1, 1, 1)), (0, 1, (1, 1, -1)), (0, 2, 1), (1, 2, 1)],
)
q_so2_pair = Quiver(
    ["SO(2)", "SO(2)", "[USp(2)]"],
    [(0, 1, 1), (0, 2, 1), (1, 2, 1)],
)
hs_cb_par = q_par_u1.coulomb_hs(order=6, decoupling_node=False)
hs_cb_so2 = q_so2_pair.coulomb_hs(
    order=6, decoupling_node=False, half_integer=False
)
assert hs_cb_par == hs_cb_so2

hs_hb_par = q_par_u1.higgs_hs(order=2, refined=False, decoupling_node=False)
hs_hb_so2 = q_so2_pair.higgs_hs(order=2, refined=False, decoupling_node=False)
assert hs_hb_par == hs_hb_so2

print("\n2. Parallel Signed Unitary Edges ((1,1,1) + (1,1,-1)) vs SO(2)-SO(2):")
print(f"  CB HS (parallel U(1)-U(1)) = {hs_cb_par}")
print(f"  HB HS (parallel U(1)-U(1)) = {hs_hb_par}")

# %% [markdown]
# ### 4.5 Disconnected Orthogonal/Pin Global Forms and Exceptional Gauge Groups
#
# `mqtools` natively evaluates Coulomb- and Higgs-branch Hilbert series for:
# - **Disconnected orthogonal & Pin global forms (`O`, `O+`, `O-`, `Pin+`,
#   `Pin-`, and rank-$0$ `O(1)`)**:
#   - On the **Coulomb branch**, gauging charge conjugation $\mathbb{Z}_2^C$
#     averages the classical dressing factor (`O_+(2r+1)` vs `O_-(2r+1)`
#     folded $C_r$/$BC_r$ root systems in odd $N$, and $\text{SO}(2r)$ vs
#     folded $B_{r-1}$ stabilizer in even $N$ with $m_r = 0$) and weights each
#     monopole flux by $(-1)^{\eta_{\text{eff}}\sum m}$ where
#     $\eta_{\text{eff}} \equiv \eta_u + \sum_{v \sim u}\sum m_v \pmod 2$.
#     For `Pin+(N)` and `Pin-(N)`, the integer-flux sector is restricted to
#     even sum $\sum_a m_a \in 2\mathbb{Z}$ and the half-integer coset
#     $m_a \in \mathbb{Z} + \tfrac{1}{2}$ is included (`arXiv:2505.03875`).
#   - On the **Higgs branch**, disconnected `O(N)`, `O+(N)`, and `O-(N)` gauge
#     nodes average the Molien--Weyl integrand over the connected (`SO(N)`) and
#     improper (`O_-(N)`) components.
# - **All five exceptional gauge groups (`G2`, `F4`, `E6`, `E7`, `E8`)**:
#   - On the **Coulomb branch**, the monopole formula sums over dominant
#     coweights in the fundamental Weyl chamber using the exact Weyl orbit
#     stabilizer indices $|\mathcal{W}_{\mathfrak{g}}| / |\mathcal{W}_H(m)|$
#     and dressing factors
#     $P_{\mathfrak{g}}(t, m) = \prod_{i=1}^r (1 - t^{d_i(m)})^{-1}$ (graded
#     by conformal dimension $\Delta$ when `double_charge=False`, the default).
#     Because every semisimple (traceless) gauge group has
#     $\mathrm{Tr}(\Phi) = 0$, there is no degree-$1$ Casimir at $m=0$: its
#     lowest Casimir invariant is the quadratic invariant $\mathrm{Tr}(\Phi^2)$
#     at $\Delta = 2$ ($t^2$). A linear $t^1$ ($\Delta = 1$) term therefore
#     appears if and only if the minimal non-zero monopole has
#     $\Delta(m_{\min}) = 1$ (e.g. `G2-[SO(7)]` with $7$ half-hypermultiplets,
#     whereas `G2-[USp(8)]` has $\Delta(m_{\min}) = 2$ and starts at
#     $1 + 2 t^2 + t^3 + \dots$).
#   - On the **Higgs branch**, Molien--Weyl integration uses the exact
#     positive-root Haar measure and fundamental/adjoint weight systems of
#     `G2`, `F4`, `E6`, `E7`, and `E8`.

# %%
# 1. SO(3) / Spin(3) / O+(3) / O-(3) / Pin+(3) / Pin-(3) coupled to [USp(6)]
ortho3_forms = ["SO(3)", "Spin(3)", "O+(3)", "O-(3)", "Pin+(3)", "Pin-(3)"]
print("1. Orthogonal & Pin Global Forms on [USp(6)] (Coulomb, order=6):")
for gf in ortho3_forms:
    hs_gf = Quiver(f"{gf}-[USp(6)]").coulomb_hs(order=6)
    print(f"  {gf:<8}-[USp(6)] : {hs_gf}")

# Rank-0 O+(1) vs O-(1) charge-conjugation nodes coupled to USp(2)-[SO(6)]
hs_o1_plus = Quiver("O+(1)-USp(2)-[SO(6)]").coulomb_hs(order=4)
hs_o1_minus = Quiver("O-(1)-USp(2)-[SO(6)]").coulomb_hs(order=4)
print(f"  O+(1)-USp(2)-[SO(6)] : {hs_o1_plus}")
print(f"  O-(1)-USp(2)-[SO(6)] : {hs_o1_minus}")

# Disconnected O(N) vs connected SO(N) on the Higgs branch
hs_hb_so2_usp4 = Quiver("SO(2)-[USp(4)]").higgs_hs(order=4, refined=False)
hs_hb_o2_usp4 = Quiver("O(2)-[USp(4)]").higgs_hs(order=4, refined=False)
print("\n2. Disconnected O(2) vs Connected SO(2) on the Higgs Branch:")
print(f"  HB HS (SO(2)-[USp(4)]) = {hs_hb_so2_usp4}")
print(
    f"  HB HS (O(2)-[USp(4)])  = {hs_hb_o2_usp4} "
    "(baryonic invariants projected out)"
)

# 3. Exceptional Gauge Groups (G2, F4, E6, E7, E8) on the Coulomb Branch
# Note: double_charge=False is the default (grading by t^Delta, as shown by odd
# powers t^3, t^5). Semisimple groups have no degree-1 Casimir Tr(Phi) at m=0
# (their quadratic Casimir Tr(Phi^2) sits at Delta=2, t^2), so a t^1 term only
# appears when a non-zero monopole has Delta(m_min) = 1 (such as G2-[SO(7)]):
exc_cb_benchmarks = [
    ("G2-[SO(7)]", 4),
    ("G2-[USp(8)]", 5),
    ("F4-[U(3)]", 4),
    ("E6-[U(4)]", 4),
    ("E7-[USp(6)]", 4),
    ("E8-[U(2)]", 4),
]
print("\n3. Exceptional Gauge Groups on the Coulomb Branch (G2..E8):")
for q_str, ord_k in exc_cb_benchmarks:
    hs_exc_cb = Quiver(q_str).coulomb_hs(order=ord_k)
    print(f"  {q_str:<14} (order={ord_k}): {hs_exc_cb}")

# 4. Exceptional G2 on the Higgs Branch (unrefined and refined)
q_g2_u2 = Quiver("[U(2)]-G2")
hs_hb_g2_unr = q_g2_u2.higgs_hs(order=3, refined=False)
hs_hb_g2_ref = q_g2_u2.higgs_hs(order=2, refined=True)
assert hs_hb_g2_ref.unrefine() == q_g2_u2.higgs_hs(order=2, refined=False)
print("\n4. Exceptional G2 on the Higgs Branch ([U(2)]-G2):")
print(f"  Unrefined HB HS ([U(2)]-G2, order=3) = {hs_hb_g2_unr}")
print(f"  Refined   HB HS ([U(2)]-G2, order=2) = {hs_hb_g2_ref}")
print(
    "  Refined PL[HB HS]([U(2)]-G2, order=2) = "
    f"{hs_hb_g2_ref.pl(order=2).unrefine()}"
)

# %% [markdown]
# ### 4.6 Multi-Node Hyperedges, Fixed-Charge Ungauging & Lattice Constraints
#
# Both `coulomb_hs` and `higgs_hs` (including their `wreathed=True` and
# `refined=True` modes) support three generalizations beyond standard edges
# (`arXiv:2610.37766` Sec. 3.3):
#
# 1. **Fixed-charge $\text{U}(1)$ ungauging (`ungauge_mode="fixed-charge"`)**:
#    Instead of pinning a single Cartan entry $m_{u_0, r_{u_0}} = 0$ on the
#    decoupling node $u_0$ (`ungauge_mode="standard"`), `"fixed-charge"` keeps
#    all $r_{u_0}$ Cartan fluxes on $u_0$ free in the Weyl chamber, restores the
#    full $\text{U}(r_{u_0})$ Casimir factor multiplied by $(1 - t^2)$, and
#    enforces the linear trace constraint $\sum_{a=1}^{r_{u_0}} m_{u_0, a} = 0$
#    (equivalent on the Higgs branch to gauging $\text{SU}(r_{u_0}) \subset
#    \text{U}(r_{u_0})$ by setting the baryonic $\text{U}(1)$ fugacity of $u_0$
#    to $1$).
# 2. **Linear determinant / magnetic trace constraints
#    (`lattice_constraints`)**:
#    Each constraint `{"nodes": [u_1, ...], "coefficients": [c_1, ...]}` (or
#    `{"terms": [{"node": u_k, "coeff": c_k}, ...]}`) enforces
#    $\sum_k c_k \sum_a m_{u_k, a} = 0$ on the magnetic flux lattice (and drops
#    one constrained baryonic $\text{U}(1)$ torus integration on the Higgs
#    branch when redundant).
# 3. **Multi-node hyperedges (`hyperedges=[...]`)**:
#    Evaluates arbitrary $k$-leg tensor-product hypermultiplets
#    $\bigotimes_{a=1}^k \mathcal{R}_a^{(q_a)}$ across the six canonical
#    `Quiver` representations (`"fundamental"`, `"antifundamental"`,
#    `"adjoint"`, `"antisymmetric"`, `"symmetric"`, `"determinant"`).
#
# > **Distinguishing Coulomb `discrete_gauging` from Higgs Discrete Flavor
# > Integration**: The `discrete_gauging` parameter of `q.coulomb_hs(...)`
# > averages the monopole formula over a simultaneous $\mathbb{Z}_2$ charge
# > conjugation on unitary gauge nodes and reflection on an attached flavor node
# > (illustrated in `06_wreathing_and_discrete_quotients.py`). By contrast,
# > quotienting a Higgs branch by a finite flavor group $\Gamma \subset G_F$ is
# > performed post-evaluation via Molien averaging on the refined series,
# > `hs.integrate(group, fugacities=...)` (illustrated in
# > `05_gauging_haar_measures_and_weyl_integration.py`).

# %%
# 1. Fixed-charge ungauging on U(2)-U(2) with weight 3 (2205.00013-table5-r1)
q_fc = Quiver(["U(2)", "U(2)"], [(0, 1, 3)])
cb_fc_unr = q_fc.coulomb_hs(
    order=3, decoupling_node=0, ungauge_mode="fixed-charge", warn=False
)
cb_fc_ref = q_fc.coulomb_hs(
    order=2,
    decoupling_node=0,
    ungauge_mode="fixed-charge",
    refined=True,
    warn=False,
)
hb_fc_unr = q_fc.higgs_hs(
    order=3, decoupling_node=0, ungauge_mode="fixed-charge"
)
assert cb_fc_unr.to_list() == [1, 2, 11, 25]
assert cb_fc_ref.unrefine() == q_fc.coulomb_hs(
    order=2, decoupling_node=0, ungauge_mode="fixed-charge", warn=False
)
print("1. Fixed-charge U(1) ungauging on U(2) === U(2):")
print(f"  CB HS (ungauge_mode='fixed-charge', order=3) = {cb_fc_unr}")
print(f"  CB HS (refined=True, order=2)                = {cb_fc_ref}")
print(f"  HB HS (ungauge_mode='fixed-charge', order=3) = {hb_fc_unr}")

# 2. Determinant / lattice_constraints on U(2)-U(2) with parallel signed edges
q_lc = Quiver(
    ["U(2)", "U(2)"],
    [(0, 1, ((2, 1, 1), (1, 1, -1)))],
)
constraints = [{"nodes": [0, 1], "coefficients": [1, -1]}]
cb_lc_unr = q_lc.coulomb_hs(
    order=3,
    decoupling_node=False,
    lattice_constraints=constraints,
    warn=False,
)
cb_lc_ref = q_lc.coulomb_hs(
    order=2,
    decoupling_node=False,
    lattice_constraints=constraints,
    refined=True,
    warn=False,
)
assert cb_lc_unr.to_list() == [1, 1, 6, 12]
assert cb_lc_ref.unrefine() == q_lc.coulomb_hs(
    order=2,
    decoupling_node=False,
    lattice_constraints=constraints,
    warn=False,
)
print("\n2. Linear lattice_constraints on signed U(2)-U(2) (m_0 - m_1 = 0):")
print(f"  CB HS (lattice_constraints, order=3) = {cb_lc_unr}")
print(f"  CB HS (refined=True, order=2)        = {cb_lc_ref}")

# 3. Trifundamental hyperedges on Coulomb and Higgs branches (unrefined/refined)
q_tri_cb = Quiver(
    ["U(1)", "U(1)", "U(1)"],
    [(0, 1, 2), (1, 2, 2), (0, 2, 2)],
    hyperedges=[{"nodes": [0, 1, 2], "multiplicity": 1, "charges": [1, 1, 1]}],
)
cb_tri_unr = q_tri_cb.coulomb_hs(order=3, decoupling_node=0, warn=False)
cb_tri_ref = q_tri_cb.coulomb_hs(
    order=2, decoupling_node=0, refined=True, warn=False
)
assert cb_tri_unr.to_list() == [1, 0, 2, 0, 3, 4, 6]
assert cb_tri_ref.unrefine() == q_tri_cb.coulomb_hs(
    order=2, decoupling_node=0, warn=False
)

q_tri_hb = Quiver(
    ["U(1)", "U(1)", "[U(2)]"],
    [],
    hyperedges=[{"nodes": [0, 1, 2], "multiplicity": 2, "charges": [1, 1, -1]}],
)
hb_tri_unr = q_tri_hb.higgs_hs(order=3, decoupling_node=0)
hb_tri_ref = q_tri_hb.higgs_hs(order=2, decoupling_node=0, refined=True)
assert hb_tri_ref.unrefine() == q_tri_hb.higgs_hs(order=2, decoupling_node=0)
print("\n3. Trifundamental hyperedges on Coulomb & Higgs branches:")
print(f"  CB HS (U(1)^3 + trifund, order=3)           = {cb_tri_unr}")
print(f"  HB HS (U(1)xU(1)x[U(2)], 2 trifunds, ord=3) = {hb_tri_unr}")
print(f"  HB HS (refined=True, order=2)               = {hb_tri_ref}")

