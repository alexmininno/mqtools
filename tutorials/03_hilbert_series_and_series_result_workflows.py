"""Tutorial 03: Hilbert series and SeriesResult calculations."""

# %% [markdown]
# # Tutorial 03: Hilbert Series and `SeriesResult` Calculations
#
# In a 3d $\mathcal{N}=4$ quiver gauge theory $\mathcal{Q}$, the chiral rings
# of the Coulomb branch $\mathcal{M}_{\mathcal{C}}(\mathcal{Q})$ and Higgs
# branch $\mathcal{M}_{\mathcal{H}}(\mathcal{Q})$ carry natural gradings under
# $\mathrm{SU}(2)_C \times \mathrm{SU}(2)_H$. Topological and flavor symmetry
# fugacities refine these chiral-ring generators. We compute both generating
# functions here with `hilbert_series(q, branch=...)` as well as `q.coulomb_hs`
# and `q.higgs_hs`, obtaining ascending-degree `SeriesResult` objects.
#
# ## 1. Monopole Formula, Molien--Weyl Integral, and $T[\mathrm{SU}(3)]$
#
# On the Coulomb branch, the monopole formula (`arXiv:1309.2657`) computes the
# Hilbert series by summing Casimir-dressed monopole operators over the GNO
# magnetic lattice modulo the Weyl group $\Gamma_{G^\vee} / \mathcal{W}_G$,
# $$
# \mathrm{HS}_{\mathcal{C}}(t; \mathbf{z})
# = \sum_{\mathbf{m} \in \Gamma_{G^\vee} / \mathcal{W}_G}
# t^{\Delta(\mathbf{m})} \, \mathbf{z}^{\mathbf{J}(\mathbf{m})} \,
# P_G(t; \mathbf{m}) \,, \tag{1}
# $$
# where $P_G(t; \mathbf{m})$ counts Casimir invariants of the residual
# stabilizer $G(\mathbf{m}) \subset G$ while
# $\mathbf{z}^{\mathbf{J}(\mathbf{m})}$ tracks unitary topological charges.
# Twice the monopole conformal dimension is given by
# $$
# 2\Delta(\mathbf{m})
# = \sum_{e \in E(\mathcal{Q})} \sum_{\rho_e} |\rho_e(\mathbf{m})|
# - 2 \sum_{i \in V_G} \sum_{\alpha \in \Phi_i^+} |\alpha(\mathbf{m}_i)| \,.
# \tag{2}
# $$
# On the hyperkähler quotient $\mathcal{M}_{\mathcal{H}}(\mathcal{Q}) =
# \mu_{\mathbb{C}}^{-1}(0) // G_{\mathbb{C}}$, the Molien--Weyl integral over
# the maximal torus $T_G \subset G$ takes the form
# $$
# \mathrm{HS}_{\mathcal{H}}(t; \mathbf{x})
# = \oint_{T_G} d\mu_G(\mathbf{y}) \, \mathrm{PE}\!\left[
#   \chi_{\mathcal{R}_{\text{hyper}}}(\mathbf{y}, \mathbf{x}) \, t^{1/2}
#   - \chi_{\mathrm{adj}(G)}(\mathbf{y}) \, t
# \right] \,. \tag{3}
# $$
# For the self-mirror tail $T[\mathrm{SU}(3)] = \mathfrak{u}(1) -
# \mathfrak{u}(2) - [\mathrm{SU}(3)]$, both expansions agree and reproduce the
# closure of the regular nilpotent orbit
# $\overline{\mathcal{O}}_{[3]}(\mathfrak{sl}_3)$ of quaternionic dimension
# $\dim_{\mathbb{H}} = 3$.

# %%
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


q_tsu3 = Quiver("1 - 2 - [3]")

hs_cb_disp = hilbert_series(q_tsu3, branch="coulomb", order=6)
hs_hb_disp = hilbert_series(q_tsu3, branch="higgs", order=6)
hs_both_cb, hs_both_hb = hilbert_series(q_tsu3, branch="both", order=6)
hs_cb_func = hilbert_series_coulomb_branch(q_tsu3, order=6)
hs_hb_func = hilbert_series_higgs_branch(q_tsu3, order=6)
hs_cb_meth = q_tsu3.coulomb_hs(order=6)
hs_hb_meth = q_tsu3.higgs_hs(order=6)

cb_sync = hs_cb_disp == hs_both_cb == hs_cb_func == hs_cb_meth
hb_sync = hs_hb_disp == hs_both_hb == hs_hb_func == hs_hb_meth
print(f"Coulomb entry points agree : {cb_sync} -> {hs_cb_meth}")
print(f"Higgs entry points agree   : {hb_sync} -> {hs_hb_meth}")
print(f"3d self-mirror HS_C == HS_H: {hs_cb_meth == hs_hb_meth}")

q_tsu3.plot(
    label="index",
    title="Self-Mirror T[SU(3)]: 1_0 - 2_1 - [3]_2",
    figsize=(5.2, 2.4),
    node_size=480,
)
hs_cb_meth  # noqa: B018

# %% [markdown]
# ## 2. Half-Integer Grids (`as_list`), Metadata, and Muted Runs
#
# Both branch routines store coefficients on the half-integer grid
# $e = 2\Delta \in \{0, 1, \dots, 2\,\text{order}\}$. Whereas `as_list=True`
# returns all $2\,\text{order} + 1$ half-integer slots as a Python list,
# `hs.to_list()` omits vanishing half-integer entries whenever the truncated
# expansion contains only integer powers. Each `SeriesResult` also records its
# active branch and node-fugacity mapping.
#
# We can silence balance or non-Lagrangian warnings on quivers like $F_4^{(1)}$
# with `warn=False` or `mq.mute_warnings()`.

# %%
cb_list = q_tsu3.coulomb_hs(order=6, as_list=True)
hs_cb_ref = q_tsu3.coulomb_hs(order=2, refined=True)
hs_hb_ref = q_tsu3.higgs_hs(order=2, refined=True)

q_ugly_inst = Quiver("[1] - (2)@")
q_f4_nsl = affine_dynkin_quiver("F4")
hs_ugly_silent = q_ugly_inst.coulomb_hs(order=2, warn=False)
with mq.mute_warnings():
    cb_f4, hb_f4 = hilbert_series(q_f4_nsl, branch="both", order=1)

print(f"as_list=True (13 slots) : {cb_list}")
print(f"hs.to_list() (7 slots)  : {hs_cb_meth.to_list()}")
print(
    f"Refined CB metadata     : branch={hs_cb_ref.branch!r}, "
    f"node_fugacities={hs_cb_ref.node_fugacities}"
)
print(
    f"Refined HB metadata     : branch={hs_hb_ref.branch!r}, "
    f"node_fugacities={hs_hb_ref.node_fugacities}"
)
print(
    f"Muted checks            : [1]-(2)@ CB={hs_ugly_silent.to_list()}, "
    f"F4^(1) (CB t^1={cb_f4[1]}, HB={hb_f4})"
)
cb_f4  # noqa: B018

# %% [markdown]
# ## 3. Coulomb Branch Topological Refinement and Custom Fugacities
#
# Let us inspect topological refinement on the Coulomb branch
# $\mathcal{M}_{\mathcal{C}}(\mathcal{Q})$. Each unitary gauge vertex
# $\mathrm{U}(N_i)$ carries a topological symmetry with charge
# $J_i = \sum_{a=1}^{N_i} m_{i,a}$. Passing `refined=True` introduces one
# fugacity $z_i$ per unitary gauge node so that dressed monopoles on balanced
# chains assemble the character of the enhanced flavor symmetry in the infrared
# at order $t^1$. On $T[\mathrm{SU}(3)]$, those six charged monopoles join the
# two Cartan Casimirs to form the adjoint character of dimension eight for
# $\mathfrak{su}(3)$. Often we only need a partial torus. Supplying an index
# list `refined=[0]` (or complementing it through `unrefine_nodes=[1]`)
# restricts the active fugacities to a chosen subset of vertices while setting
# the remaining $z_j$ to unity. We can likewise pass user-chosen symbols to
# `fugacities` either as a symbol sequence (or comma string) or through a
# node-indexed dictionary `{0: u1, 1: 1}` that renames active vertices while
# setting unrefined ones to $1$.

# %%
u1, u2 = symbols("u1 u2")

hs_c_full = q_tsu3.coulomb_hs(order=2, refined=True)
hs_c_node0_a = q_tsu3.coulomb_hs(order=2, refined=[0])
hs_c_node0_b = q_tsu3.coulomb_hs(order=2, refined=True, unrefine_nodes=[1])
hs_c_seq = q_tsu3.coulomb_hs(order=2, refined=True, fugacities=[u1, u2])
hs_c_str = q_tsu3.coulomb_hs(order=2, refined=True, fugacities="u1, u2")
hs_c_part = q_tsu3.coulomb_hs(order=2, fugacities={0: u1, 1: 1})

print(f"t^1 su(3) character (z0, z1) : {hs_c_full[1]}")
print(
    f"refined=[0] == unrefine=[1]  : {hs_c_node0_a == hs_c_node0_b} -> "
    f"{hs_c_node0_a}"
)
print(
    f"Seq == string fugacities     : {hs_c_seq == hs_c_str} "
    f"-> t^1={hs_c_seq[1]}"
)
print(f"Partial dict {{0: u1, 1: 1}}   : {hs_c_part}")
hs_c_full  # noqa: B018

# %% [markdown]
# ## 4. Multi-Flavor Higgs Branch Refinement on Split-Flavor $\mathrm{SQED}_4$
#
# Let us turn next to flavor refinement on
# $\mathcal{M}_{\mathcal{H}}(\mathcal{Q})$. For each unitary flavor node
# $f \in V_F$ of rank $N_f$, the Molien--Weyl integrand (3) depends on the
# $\mathfrak{su}(N_f)$ Cartan fugacities $y_{f,1}, \dots, y_{f,N_f-1}$ together
# with a baryonic $\mathfrak{u}(1)$ fugacity $x_f$ (unless $f$ couples to
# $\mathrm{SU}(2)$, where the flavor group enhances to $\mathrm{SO}(2N_f)$).
# Note that non-Lagrangian quivers give `None` for `higgs_hs`. Since each extra
# fugacity complicates the sum over contour residues in (3), setting inactive
# flavor nodes to $1$ beforehand with `refined=[0]` or `unrefine_nodes`
# simplifies multi-flavor integrals without altering the pole structure.
# Unrefined flavor vertices then contribute only powers of
# $(1 - y_g t^{1/2})^{-N_f}$.
#
# On split-flavor $\mathrm{SQED}_4$ (`[2]_0 - 1_1 - [2]_2`), we verify below
# that `refined=[0]` agrees with `fugacities={0: ("a", "b"), 2: 1}`.

# %%
q_sqed4 = Quiver("[2] - 1 - [2]")

hb_unref = q_sqed4.higgs_hs(order=3, refined=False)
hb_full = q_sqed4.higgs_hs(order=2, refined=True)
hb_flav0_a = q_sqed4.higgs_hs(order=2, refined=[0])
hb_flav0_b = q_sqed4.higgs_hs(order=2, refined=True, unrefine_nodes=[2])
hb_custom = q_sqed4.higgs_hs(order=2, fugacities={0: ("a", "b"), 2: 1})

print(f"Unrefined SQED_4 HB (order=3) : {hb_unref}")
print(f"Full node_fugacities          : {hb_full.node_fugacities}")
print(f"refined=[0] == unrefine=[2]   : {hb_flav0_a == hb_flav0_b}")
print(f"Custom {{0: ('a', 'b'), 2: 1}}  : {hb_custom}")

q_sqed4.plot(
    label="index",
    title="Split-Flavor SQED_4: [2]_0 - U(1)_1 - [2]_2",
    figsize=(5.2, 2.4),
    node_size=480,
)
hb_custom  # noqa: B018

# %% [markdown]
# ## 5. Center-of-Mass $\mathfrak{u}(1)$ Decoupling on Unitary Quivers
#
# An unframed unitary quiver whose edge charges satisfy
# $q_{ij} L_i = q_{ji} L_j$ around every cycle admits a diagonal subgroup
# $(\mathrm{e}^{\mathrm{i} L_i \theta})$ that decouples and shifts magnetic
# fluxes by $m_{i,a} \mapsto m_{i,a} + k L_i$. We fix this $\mathrm{U}(1)$
# gauge freedom through the `decoupling_node` parameter. The default choice
# selects a long vertex with $|L_i| = 1$ and pins $m_{i,-1} = 0$, imposing the
# topological fugacity constraint $\prod_i z_i^{N_i L_i} = 1$. Here, all three
# vertices of simply-laced $A_2^{(1)}$ have $|L_i| = 1$. On the other hand,
# fixing the overall $\mathfrak{u}(1)$ at the short middle vertex ($|L_1| = 2$)
# of non-simply-laced $C_2^{(1)}$ divides the GNO magnetic lattice by an extra
# $\mathbb{Z}_2$ factor and alters the coefficients of the Coulomb branch
# Hilbert series.

# %%
q_a2_aff = affine_dynkin_quiver("A2")
cb_dec_0 = q_a2_aff.coulomb_hs(order=3, refined=True, decoupling_node=0)
cb_dec_1 = q_a2_aff.coulomb_hs(order=3, refined=True, decoupling_node=1)
cb_dec_2 = q_a2_aff.coulomb_hs(order=3, refined=True, decoupling_node=2)
hb_dec_0 = q_a2_aff.higgs_hs(order=3, decoupling_node=0)

q_c2_aff = affine_dynkin_quiver("C2")
cb_c2_long = q_c2_aff.coulomb_hs(order=3, decoupling_node=True)
cb_c2_short = q_c2_aff.coulomb_hs(order=3, decoupling_node=1)

for idx, sr in ((0, cb_dec_0), (1, cb_dec_1), (2, cb_dec_2)):
    print(f"A2^(1) dec={idx}: fugs={sr.fugacities}, t^1={sr[1]}")
print(f"A2^(1) unrefined CB / HB : {cb_dec_0.unrefine()} | {hb_dec_0}")
print(f"C2^(1) long vs short node: {cb_c2_long}  vs  {cb_c2_short}")

q_a2_aff.plot(
    layout="circular",
    label="index",
    title="Necklace Affine A2^(1) (Nodes 0, 1, 2)",
    figsize=(4.2, 3.2),
    node_size=480,
)
cb_dec_0  # noqa: B018

# %% [markdown]
# ## 6. Half-Integer $R$-Charge Grading on $\mathbb{C}^2 / \mathbb{Z}_3$
#
# When a $\mathfrak{u}(1)$ gauge vertex couples to three fundamental flavors on
# `Quiver("1 - [3]")` ($\mathcal{M}_{\mathcal{C}} = \mathbb{C}^2 /
# \mathbb{Z}_3$), monopoles of odd charge carry half-integer dimension
# $\Delta(m) = \frac{3}{2}|m|$ rescaled by $t^{1/2} \mapsto t$ under
# `double_charge=True`.

# %%
q_u1_nf3 = Quiver("1 - [3]")
hs_half_grade = q_u1_nf3.coulomb_hs(order=3, double_charge=False)
hs_doub_grade = q_u1_nf3.coulomb_hs(order=3, double_charge=True)

print(
    f"double_charge=False : {hs_half_grade} "
    f"(flag={hs_half_grade.double_charge})"
)
print(
    f"double_charge=True  : {hs_doub_grade} "
    f"(flag={hs_doub_grade.double_charge})"
)
hs_half_grade  # noqa: B018

# %% [markdown]
# ## 7. Orthosymplectic Half-Integer Cosets and $\mathbb{Z}_2$ Parity Reduction
#
# Let us now examine orthosymplectic quivers without $\mathrm{SO}(2r+1)$ gauge
# vertices. Their GNO fluxes split into an integer lattice $m \in \mathbb{Z}^r$
# plus a half-integer coset $m_u \in \mathbb{Z} + \frac{s_u}{2}$ fixed by Dirac
# quantization, subject to $q_u s_u \equiv q_v s_v \pmod 2$ on every gauge
# bond. With `refined=True`, the half-integer coset carries a $\mathbb{Z}_2$
# fugacity $w$ ($w^2 = 1$) for magnetic parity, simplified in polynomial
# products by `omega_z2_replace`.

# %%
q_os = Quiver("SO(2) - [USp(4)]")
hs_os_int_only = q_os.coulomb_hs(order=3, half_integer=False)
hs_os_full_unr = q_os.coulomb_hs(order=3, half_integer=True, refined=False)
hs_os_full_ref = q_os.coulomb_hs(order=3, half_integer=True, refined=True)

sq_raw = (hs_os_full_ref * hs_os_full_ref).expand(order=2)
sq_z2_reduced = omega_z2_replace(sq_raw, omega_var="w")

q_osp_nsl4 = Quiver(["USp(2)", "SO(2)"], [(0, 1, (1, 4, 1))])
q_usp2_adj = Quiver.from_string("[SO(4)] - USp(2)@adj")
q_usp2_asym = Quiver.from_string("[SO(4)] - USp(2)@asym")

print(f"SO(2)-[USp(4)] integer vs full : {hs_os_int_only}  |  {hs_os_full_unr}")
print(f"w-refined square (w^2 -> 1)    : {sq_raw}  ->  {sq_z2_reduced}")
print(
    f"USp(2)==4==>SO(2) CB={q_osp_nsl4.coulomb_hs(order=3).to_list()} | "
    f"@adj HB={q_usp2_adj.higgs_hs(order=2).to_list()} vs "
    f"@asym HB={q_usp2_asym.higgs_hs(order=2).to_list()}"
)
plot_quivers(
    {"U(1) - [3] (C^2/Z_3)": q_u1_nf3, "SO(2) - [USp(4)]": q_os},
    label="algebra",
    node_size=440,
    title="Half-Integer Grading and Orthosymplectic Z_2 Parity",
)
sq_z2_reduced  # noqa: B018

# %% [markdown]
# ## 8. Automatic and Per-Node Flux Cutoffs (`max_flux`)
#
# Magnetic lattice sums on the Coulomb branch truncate according to `max_flux`.
# When `max_flux=None`, `coulomb_hs` derives per-node bounds covering
# weight-one monopoles and root-length ratios $r_u \ge 1$ on non-simply-laced
# bonds (giving cutoffs $(2, 2, 6)$ on $G_2^{(1)}$ at quadratic order) as well
# as traceless $\mathrm{SU}(N)$ Weyl chambers. An integer argument imposes a
# uniform cutoff whereas a dictionary overrides selected gauge vertices.

# %%
q_g2_aff = affine_dynkin_quiver("G2")
hs_g2_auto = q_g2_aff.coulomb_hs(order=2)
hs_g2_dict = q_g2_aff.coulomb_hs(order=2, max_flux={2: 6})

q_su3_star = Quiver(
    [1, 2, "SU(3)", 2, 1, 1],
    [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 4, 1), (2, 5, 1)],
)
hs_su3_auto = q_su3_star.coulomb_hs(order=3)
hs_su3_manual = q_su3_star.coulomb_hs(order=3, max_flux=5)

print(
    f"G2^(1) auto == dict max_flux : {hs_g2_auto == hs_g2_dict} -> "
    f"{hs_g2_auto.to_list()}"
)
print(
    f"SU(3)-hub auto == max_flux=5 : {hs_su3_auto == hs_su3_manual} -> "
    f"{hs_su3_auto}"
)
hs_g2_auto  # noqa: B018

# %% [markdown]
# ## 9. Degree Indexing, Slicing, and `.coeff()` Extraction on `SeriesResult`
#
# Every `SeriesResult` supports integer or half-integer degree indexing and
# slices together with `hs.coeff(...)` queries, while `hs.coefficients()`
# extracts a sparse dictionary keyed by degree.

# %%
hs_ref3 = q_tsu3.coulomb_hs(order=3, refined=True)
z0, z1 = hs_ref3.fugacities
z0_charge1 = hs_ref3.coeff("z0", 1)

unref3 = hs_ref3.unrefine()
print(f"hs_ref3[0], hs_ref3[1]     : {hs_ref3[0]} | {hs_ref3[1]}")
print(f"Slices [0:4] and [0:4:2]   : {unref3[0:4]} | {unref3[0:4:2]}")
print(
    f"Half-integer [1.5], [2.5]  : {(hs_half_grade[1.5], hs_half_grade[2.5])}"
)
print(
    f".coeff('z0', 1) parity     : "
    f"{z0_charge1 == hs_ref3.coeff(1, 'z0') == hs_ref3.coeff(z0, 1)}"
)
print(f"Unrefined .coefficients()  : {hs_ref3.unrefine().coefficients()}")
print(f"Half-int .to_list()        : {hs_half_grade.to_list()}")
z0_charge1  # noqa: B018

# %% [markdown]
# ## 10. Symbolic Substitution (`subs`) and Node-Aware `unrefine`
#
# Notice that fugacity specialization preserves all positive symbol
# assumptions. The method `hs.subs(...)` takes dictionaries or keyword pairs
# and matches string names against the series variables, whereas
# `hs.unrefine(...)` sets chosen vertices or symbol prefixes (such as `"yf0"`)
# to $1$. Each call updates `hs.node_fugacities` on the returned `SeriesResult`.

# %%
sub_dict = hs_ref3.subs({"z0": 1})
sub_pair = hs_ref3.subs("z0", 1)
sub_list = hs_ref3.subs([("z0", 1), ("z1", 1)])
sub_kw = hs_ref3.subs(z0=1, z1=1)

step1_node0 = hs_ref3.unrefine(0)
step2_node1 = step1_node0.unrefine("z1")
hb_drop_yf0 = hb_full.unrefine("yf0")
hb_drop_node0 = hb_full.unrefine(0)

print(
    f"subs forms agree           : "
    f"{(sub_dict == sub_pair, sub_list == sub_kw == unrefine(hs_ref3))}"
)
print(
    f"unrefine(0) -> 'z1'        : node_fugs={step1_node0.node_fugacities} "
    f"-> {step2_node1}"
)
print(
    f"Higgs prefix vs node 0     : 'yf0'->{hb_drop_yf0.fugacities} | "
    f"node 0->{hb_drop_node0.fugacities}"
)
step1_node0  # noqa: B018

# %% [markdown]
# ## 11. Product Factorization, Term Collection, and Export
#
# Since the moduli space of a disjoint quiver union $\mathcal{Q}_1 \sqcup
# \mathcal{Q}_2$ is the Cartesian product $\mathcal{M}(\mathcal{Q}_1) \times
# \mathcal{M}(\mathcal{Q}_2)$, its Hilbert series factorizes into the truncated
# product $\mathrm{HS}(\mathcal{Q}_1) \, \mathrm{HS}(\mathcal{Q}_2)$. Let us
# verify this factorization on two disjoint $\mathfrak{u}(1) - [2]$ copies.
#
# Refined expansions can then be grouped in powers of $t$ with `hs.collect()`
# and exported through `to_latex` or `to_mathematica` (see Tutorial 04 for
# plethystic logarithms).

# %%
q_a1 = Quiver("1 - [2]")
q_disj = Quiver([1, "[2]", 1, "[2]"], [(0, 1), (2, 3)])
hs_a1 = q_a1.coulomb_hs(order=4)
hs_disj = q_disj.coulomb_hs(order=4)
hs_prod = (hs_a1 * hs_a1).expand(order=4)

hs_c2 = q_tsu3.coulomb_hs(order=2, refined=True)
collected_ok = hs_c2.collect() == collect_expansion(hs_c2.expr)

print(f"Disjoint union factorization : {hs_prod == hs_disj} -> {hs_disj}")
print(f"collect() == collect_expansion: {collected_ok}")
print(f"LaTeX export       : {to_latex(hs_c2)}")
print(f"Mathematica export : {to_mathematica(hs_c2)}")

plot_quivers(
    {"1 - [2]": q_a1, "(1 - [2]) |_| (1 - [2])": q_disj},
    node_size=420,
    title="Disconnected Quiver Product Factorization",
)
hs_c2  # noqa: B018
