"""Tutorial 03: Hilbert series and SeriesResult calculations."""

# %% [markdown]
# # Tutorial 03: Hilbert Series and `SeriesResult` Calculations
#
# The Hilbert series of the Coulomb branch
# $\mathcal{M}_{\mathcal{C}}(\mathcal{Q})$ and Higgs branch
# $\mathcal{M}_{\mathcal{H}}(\mathcal{Q})$ of a 3d $\mathcal{N}=4$ quiver
# $\mathcal{Q}$ count $\tfrac{1}{2}$-BPS operators in the chiral ring weighted
# by their $\mathrm{SU}(2)_{C/H}$ R-charge and global symmetry fugacities.
# `mqtools` computes both series through `hilbert_series` (or `q.coulomb_hs`
# and `q.higgs_hs`) and represents every expansion as a `SeriesResult`.
#
# ## 1. Monopole Formula, Molien--Weyl Integral, and $T[\mathrm{SU}(3)]$
#
# For a good or ugly quiver with gauge group $G = \prod_{i \in V_G} G_i$, the
# monopole formula (`arXiv:1309.2657`) sums dressed monopole operators over the
# Goddard--Nuyts--Olive (GNO) magnetic lattice modulo the Weyl group,
# $$
# \mathrm{HS}_{\mathcal{C}}(t; \mathbf{z})
# = \sum_{\mathbf{m} \in \Gamma_{G^\vee} / \mathcal{W}_G}
# t^{\Delta(\mathbf{m})} \, \mathbf{z}^{\mathbf{J}(\mathbf{m})} \,
# P_G(t; \mathbf{m}) \,, \tag{1}
# $$
# where $P_G(t; \mathbf{m})$ generates the Casimir invariants of the unbroken
# subgroup $G(\mathbf{m}) \subseteq G$ while
# $\mathbf{z}^{\mathbf{J}(\mathbf{m})}$ refines the topological charges on
# unitary nodes. Twice the conformal dimension is given by
# $$
# 2\Delta(\mathbf{m})
# = \sum_{e \in E(\mathcal{Q})} \sum_{\rho_e} |\rho_e(\mathbf{m})|
# - 2 \sum_{i \in V_G} \sum_{\alpha \in \Phi_i^+} |\alpha(\mathbf{m}_i)| \,.
# \tag{2}
# $$
# Here, $\rho_e$ runs over half-hypermultiplet weights and $\Phi_i^+$ denotes
# the positive roots of $G_i$. On the Higgs branch
# $\mathcal{M}_{\mathcal{H}}(\mathcal{Q})$
# $= \mu_{\mathbb{C}}^{-1}(0) // G_{\mathbb{C}}$, the Molien--Weyl contour
# integral over the maximal torus $T_G \subset G$ takes the form
# $$
# \mathrm{HS}_{\mathcal{H}}(t; \mathbf{x})
# = \oint_{T_G} d\mu_G(\mathbf{y}) \, \mathrm{PE}\!\left[
#   \chi_{\mathcal{R}_{\text{hyper}}}(\mathbf{y}, \mathbf{x}) \, t^{1/2}
#   - \chi_{\mathrm{adj}(G)}(\mathbf{y}) \, t
# \right] \,, \tag{3}
# $$
# where $d\mu_G(\mathbf{y})$ is the Haar measure and
# $-\chi_{\mathrm{adj}(G)}(\mathbf{y}) \, t$ subtracts the $F$-term relations.
# For the self-mirror quiver
# $T[\mathrm{SU}(3)] = \mathrm{U}(1) - \mathrm{U}(2) - [\mathrm{U}(3)]$, both
# branches reproduce the regular nilpotent orbit closure
# $\overline{\mathcal{O}}_{[3]}(\mathfrak{sl}_3)$ of quaternionic dimension $3$.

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
# ## 2. Coefficient Grids, Branch Attributes, and Warnings
#
# Coefficients are stored on the half-integer grid
# $e = 2\Delta \in \{0, 1, \dots, 2\,\text{order}\}$. Passing `as_list=True`
# returns all $2\,\text{order} + 1$ entries as a list, whereas `hs.to_list()`
# drops vanishing half-integer powers whenever the truncated series has only
# integer exponents. Each `SeriesResult` also records `hs.branch` and
# `hs.node_fugacities`.
#
# Warnings on ugly, bad, or non-Lagrangian quivers such as $F_4^{(1)}$ can be
# silenced with `warn=False` or `mq.mute_warnings()`.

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
# ## 3. Topological Refinement on the Coulomb Branch
#
# Each unitary gauge node $\mathrm{U}(N_i)$ carries a topological
# $\mathrm{U}(1)$ symmetry with charge $J_i = \sum_{a=1}^{N_i} m_{i,a}$,
# weighted by a fugacity $z_i$ under `refined=True`. On $T[\mathrm{SU}(3)]$,
# six charged monopoles at $\Delta = 1$ combine with the two Cartan Casimirs to
# form the eight-dimensional adjoint character of $\mathfrak{su}(3)$ at order
# $t$. To refine only selected vertices, we pass an index list such as
# `refined=[0]` or exclude nodes with `unrefine_nodes=[1]`. Custom symbol names
# can be supplied through `fugacities` as a list, a comma-separated string, or
# a node dictionary `{0: u1, 1: 1}` that sets the remaining fugacities to $1$.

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
# ## 4. Flavor Refinement on the Higgs Branch
#
# We now turn to the Higgs branch $\mathcal{M}_{\mathcal{H}}(\mathcal{Q})$. For
# each unitary flavor node $f \in V_F$ of rank $N_f$, the Molien--Weyl
# integrand (3) introduces $\mathfrak{su}(N_f)$ Cartan fugacities
# $y_{f,1}, \dots, y_{f,N_f-1}$ together with a baryonic $\mathrm{U}(1)$
# fugacity $x_f$ (or $\mathrm{SO}(2N_f)$ fugacities when $f$ couples to
# $\mathrm{SU}(2)$), while non-Lagrangian quivers return `None`. Since each
# extra variable enlarges the residue sum in (3), restricting refinement to a
# subset of flavor nodes with `refined=[0]` or a partial `fugacities`
# dictionary collapses every unrefined vertex to $(1 - y_g t^{1/2})^{-N_f}$, as
# checked below on $[\mathrm{U}(2)] - \mathrm{U}(1) - [\mathrm{U}(2)]$.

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
# ## 5. Overall $\mathrm{U}(1)$ Decoupling on Unitary Quivers
#
# A quiver of unitary nodes without framing whose edge charges satisfy
# $q_{ij} L_i = q_{ji} L_j$ around every cycle admits a diagonal subgroup
# $(\mathrm{e}^{\mathrm{i} L_i \theta})$ that decouples from all matter fields
# and shifts magnetic fluxes by $m_{i,a} \mapsto m_{i,a} + k L_i$. We factor
# out this $\mathrm{U}(1)$ through `decoupling_node`. By default, `mqtools`
# picks a long vertex with $|L_i| = 1$ and fixes $m_{i,-1} = 0$, imposing the
# topological relation $\prod_i z_i^{N_i L_i} = 1$. Every vertex of
# simply-laced $A_2^{(1)}$ has $|L_i| = 1$. On the other hand, decoupling at
# the short middle node ($|L_1| = 2$) of non-simply-laced $C_2^{(1)}$ divides
# the GNO lattice by an extra $\mathbb{Z}_2$ factor and changes the Coulomb
# branch Hilbert series.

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
# ## 6. $R$-Charge Grading Conventions (`double_charge`)
#
# Odd magnetic fluxes on $\mathrm{SQED}(3) = \mathrm{U}(1) - [\mathrm{U}(3)]$
# ($\mathcal{M}_{\mathcal{C}} \cong \mathbb{C}^2 / \mathbb{Z}_3$) carry
# half-integer dimension $\Delta(m) = \tfrac{3}{2}|m|$. Operators carry weights
# $t^{\Delta}$ by default, whereas `double_charge=True` substitutes
# $t \mapsto t^2$ to weight them by integer spin $t^{2\Delta}$ without changing
# the truncation bound $\Delta \le \text{order}$.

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
# ## 7. Orthosymplectic $\mathbb{Z}_2$ Quotients and Half-Integer Cosets
#
# Let us now consider orthosymplectic quivers of $\mathrm{SO}(2r)$ and
# $\mathrm{USp}(2r)$ nodes (`arXiv:2007.04667`). Whenever the diagonal center
# $\mathbb{Z}_2^{\text{diag}}$ acts as the identity on all matter fields (with
# $q_u s_u \equiv q_v s_v \pmod 2$ on every bond), setting `half_integer=True`
# implements the quotient by $\mathbb{Z}_2^{\text{diag}}$ by adding the
# half-integer coset $m_u \in (\mathbb{Z} + \tfrac{s_u}{2})^{r_u}$ to the GNO
# lattice. Under `refined=True`, this coset carries a $\mathbb{Z}_2$ magnetic
# fugacity $w$ with $w^2 = 1$, which `omega_z2_replace` reduces in series
# products.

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
# bonds (giving cutoffs $(2, 2, 6)$ on $G_2^{(1)}$ at order $2$) together with
# traceless $\mathrm{SU}(N)$ Weyl chambers. An integer argument sets a uniform
# bound, whereas a dictionary overrides chosen gauge nodes.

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
# ## 9. Indexing, Slicing, and Coefficient Extraction
#
# A `SeriesResult` can be indexed or sliced at integer and half-integer
# degrees. Individual fugacity terms are extracted with `hs.coeff`, while
# `hs.coefficients()` returns a dictionary of nonzero degrees.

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
# ## 10. Fugacity Specialization (`subs` and `unrefine`)
#
# Fugacities can be specialized on an existing `SeriesResult` without
# recomputing the series. While `hs.subs` substitutes values from a dictionary,
# pair, or keyword argument, `hs.unrefine` sets all fugacities (or only those
# attached to a given node index or prefix such as `"yf0"`) to $1$ and updates
# `hs.node_fugacities`.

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
# ## 11. Disjoint Unions, Term Collection, and Export
#
# Since the moduli space of a disjoint union
# $\mathcal{Q}_1 \sqcup \mathcal{Q}_2$ is the Cartesian product
# $\mathcal{M}(\mathcal{Q}_1) \times \mathcal{M}(\mathcal{Q}_2)$, its Hilbert
# series factorizes into
# $\mathrm{HS}(\mathcal{Q}_1)\,\mathrm{HS}(\mathcal{Q}_2)$, as checked below on
# two copies of $\mathrm{U}(1) - [\mathrm{U}(2)]$.
#
# Refined expansions can also be grouped in ascending powers of $t$ with
# `hs.collect()` and formatted for LaTeX or Mathematica with `to_latex` and
# `to_mathematica`.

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

# %% [markdown]
# ## 12. Fractional $\mathbb{Z}_k$ Magnetic Flux Cosets
#
# Let us next consider the 3d mirror of the circle-reduced $(A_3, E_6)$
# Argyres--Douglas theory, obtained by gluing two
# $\mathrm{U}(1) - \mathrm{U}(2)$ tails and one $\mathrm{U}(1)$ node to a
# central $\mathfrak{su}(3)$ vertex (`arXiv:2203.16550`, Section 4.1.3). When
# the central gauge group is simply connected $\mathrm{SU}(3)$, its Coulomb
# branch is the orbifold $\mathbb{H}^9 / \mathbb{Z}_3$. Quotienting by the
# diagonal $\mathbb{Z}_3$ center adds GNO cosets
# $m_{u,a} \in \mathbb{Z} + \tfrac{c\, N_u}{3}$ ($c \in \{0, 1, 2\}$) together
# with twisted $\mathfrak{su}(3)$ coweights, whether we set `"PSU(3)"` on the
# central node or pass `cyclic_quotient=3` to `coulomb_hs`. Here, the
# fractional monopoles give eighteen generators at $\Delta = \tfrac{1}{2}$ and
# lift the Coulomb branch to $\mathbb{H}^9$.

# %%
edges_a3e6 = [(0, 1), (1, 2), (2, 3), (3, 4), (2, 5)]
q_a3e6_su3 = Quiver(
    ["U(1)", "U(2)", "SU(3)", "U(2)", "U(1)", "U(1)"], edges_a3e6
)
q_a3e6_psu3 = Quiver(
    ["U(1)", "U(2)", "PSU(3)", "U(2)", "U(1)", "U(1)"], edges_a3e6
)

hs_a3e6_su3 = q_a3e6_su3.coulomb_hs(order=2)
hs_h9_z3 = mq.free_hypers_hilbert_series(9, order=2, quotient=3)
hs_a3e6_psu3 = q_a3e6_psu3.coulomb_hs(order=2)
hs_a3e6_cq = q_a3e6_su3.coulomb_hs(order=2, cyclic_quotient=3)
hs_h9 = mq.free_hypers_hilbert_series(9, order=2)
hs_a3e6_ref = q_a3e6_psu3.coulomb_hs(order=0.5, refined=True)

print(f"SU(3) == H^9/Z_3          : {hs_a3e6_su3 == hs_h9_z3} -> {hs_a3e6_su3}")
print(
    f"PSU(3) == cq=3 == H^9     : "
    f"{hs_a3e6_psu3 == hs_a3e6_cq == hs_h9} -> {hs_a3e6_psu3}"
)
print(f"Refined t^(1/2) count     : {hs_a3e6_ref.unrefine()[0.5]}")
hs_a3e6_psu3  # noqa: B018

# %% [markdown]
# ## 13. Baryonic $\mathrm{U}(1)_B$ Sectors on Coulomb and Higgs Branches
#
# Let us now track baryonic $\mathrm{U}(1)_B$ charges on both branches. Gauging
# the trace $\mathrm{U}(1)_B \subset \mathrm{U}(2)$ of
# $\mathrm{U}(2) - [\mathrm{U}(4)]$ into $\mathrm{SU}(2) - [\mathrm{U}(4)]$
# strips the Casimir factor $(1 - t)^{-1}$ and projects onto sectors of
# baryonic flux $m_B \in \mathbb{Z}$. Passing `baryonic_flux={0: m_B}` to
# `coulomb_hs` isolates one sector, whereas `baryonic_flux=True` sums over all
# $m_B$ weighted by $b_0$. On the Higgs branch, no framing is required. Even
# when a quiver has no square flavor vertices, `higgs_hs` with `refined=True`
# finds anomaly-free abelian symmetries on the edges in row-reduced echelon
# form. For the unframed quiver
# $(\mathrm{SU}(2)) \stackrel{3}{=} (\mathrm{SU}(2))$, this procedure assigns
# the fugacity $b_0$ to node $0$. Note that node $1$ carries no independent
# abelian factor. Setting $b_0 = 1$ recovers $1 + 21 t + 216 t^2$.

# %%
q_su2_u4 = Quiver("(SU(2))-[U(4)]")
hs_cb_bary = q_su2_u4.coulomb_hs(order=4, baryonic_flux=True)
hs_cb_m0 = q_su2_u4.coulomb_hs(order=4, baryonic_flux={0: 0})
hs_cb_m1 = q_su2_u4.coulomb_hs(order=4, baryonic_flux={0: 1})

q_su2_pair = Quiver("(SU(2))=3=(SU(2))")
hb_bary_ref = q_su2_pair.higgs_hs(order=2, refined=True)

print(f"CB baryonic fugs & series : {hs_cb_bary.fugacities} -> {hs_cb_bary}")
print(f"Fixed sectors m_B = 0, +1 : {hs_cb_m0}  |  {hs_cb_m1}")
print(
    f"HB RREF node_fugacities   : {hb_bary_ref.node_fugacities} "
    f"-> unref={hb_bary_ref.unrefine()}"
)
print(f"HB b0-refined series      : {hb_bary_ref}")
hb_bary_ref  # noqa: B018

# %% [markdown]
# ## 14. Free-Hypermultiplet Orbifolds and `convolve_free_hypers`
#
# For $n$ free hypermultiplets quotiented by a finite abelian subgroup
# $\Gamma \subset \mathrm{USp}(2n)$, `mq.free_hypers_hilbert_series` computes
# the Molien average
# $$
# \mathrm{HS}_{\mathbb{H}^n / \Gamma}(t)
# = \frac{1}{|\Gamma|} \sum_{g \in \Gamma}
# \mathrm{PE}\!\left[\chi_{\mathbf{2n}}(g)\, t^{1/2}\right] \,, \tag{4}
# $$
# where `order=None` returns the closed rational function in $t^{1/2}$. Setting
# $n = 4$ and $\Gamma = \mathbb{Z}_2$ reproduces the Higgs branch
# $\mathbb{C}^8 / \mathbb{Z}_2$ of $(\mathrm{O}^+(1)) - [\mathrm{USp}(8)]$
# (`arXiv:2105.08064`, Section 5.3).
#
# We can also multiply any `SeriesResult` by a decoupled orbifold factor using
# `hs.convolve_free_hypers`, which matches the Hilbert series of a quiver
# carrying `+ k free / Z_m`.

# %%
hs_h4_z2 = mq.free_hypers_hilbert_series(4, order=3, quotient=2)
hs_h4_z2_rat = mq.free_hypers_hilbert_series(4, order=None, quotient=2)
hs_o1_usp8 = Quiver("(O+(1))-[USp(8)]").higgs_hs(order=3)

q_sqed2 = Quiver("[U(2)]-(U(1))")
hs_sqed2_conv = q_sqed2.higgs_hs(order=3).convolve_free_hypers(4, quotient=2)
hs_sqed2_dsl = Quiver("[U(2)]-(U(1)) + 4 free / Z2").higgs_hs(order=3)

print(
    f"H^4/Z_2 == (O+(1))-[USp(8)] : {hs_h4_z2 == hs_o1_usp8} -> {hs_h4_z2}"
)
print(f"Closed rational H^4/Z_2     : {hs_h4_z2_rat}")
print(
    f"convolve_free_hypers == DSL : "
    f"{hs_sqed2_conv == hs_sqed2_dsl} -> {hs_sqed2_conv}"
)
hs_sqed2_conv  # noqa: B018
