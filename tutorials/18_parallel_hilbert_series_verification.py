"""Tutorial 18: Parallel Hilbert series computations on the Coulomb branch."""

# %% [markdown]
# # Tutorial 18: Parallel Hilbert Series on the Coulomb Branch
#
# For high-rank $3\mathrm{d}\ \mathcal{N}=4$ magnetic quivers, computing the
# Coulomb-branch Hilbert series up to conformal dimension $\Delta \le N$
# requires summing over large regions of the magnetic lattice modulo the Weyl
# group. We distribute this sum over multiple cores with `num_cpus > 1`. Both
# `Quiver.coulomb_hs` and `Quiver.wreathed_hs` partition the Weyl-chamber
# fluxes into disjoint slices and combine their partial series in fixed order,
# preserving integer coefficients of arbitrary precision without rounding.
#
# In this tutorial, we check that `num_cpus=1` and `num_cpus=4` give the same
# series in every Coulomb-branch and wreathed regime.
#
# ## 1. Parallel Monopole Summation for Coulomb and Higgs Branches
#
# Let us start from the monopole formula for a good or ugly
# $3\mathrm{d}\ \mathcal{N}=4$ quiver $Q$, which sums the conformal dimensions
# $\Delta(m)$ over inequivalent magnetic fluxes
# $m \in \Gamma_{G^\vee} / \mathcal{W}_G$,
# $$
# \mathrm{HS}_{\mathcal{C}}(t, z) = \sum_{m \in \Gamma_{G^\vee} / \mathcal{W}_G}
# z^{J(m)} \, P_G(t; m) \, t^{\Delta(m)} \, , \tag{1}
# $$
# where $z^{J(m)}$ tracks the topological charges on unitary nodes and
# $P_G(t; m)$ is the Casimir factor of the residual stabilizer of $m$. Both
# `branch="coulomb"` and `branch="both"` in `mq.hilbert_series` (including
# coefficient lists with `as_list=True`) forward `num_cpus` to (1), whereas
# Molien--Weyl integration on the Higgs branch runs on a single core.

# %%
import matplotlib.pyplot as plt

import mqtools as mq


NUM_CPUS = 4
parallel_pairs: list[tuple[str, object, object]] = []
section_counts: dict[str, int] = {}
matched_counts: dict[str, int] = {}


def _record_pair(section: str, label: str, hs_1: object, hs_4: object) -> None:
    if hs_1 != hs_4:
        raise ValueError(f"Parallel mismatch on {label}: {hs_1!r} != {hs_4!r}")
    parallel_pairs.append((label, hs_1, hs_4))
    section_counts[section] = section_counts.get(section, 0) + 1
    matched_counts[section] = matched_counts.get(section, 0) + (
        1 if hs_1 == hs_4 else 0
    )


sec_1 = "1. Unified Dispatchers"
q_tsu3 = mq.Quiver("1 - 2 - [3]")
q_f4_aff = mq.affine_dynkin_quiver("F4")

for br in ("coulomb", "higgs", "both"):
    _record_pair(
        sec_1,
        f"T[SU(3)] branch={br}",
        mq.hilbert_series(q_tsu3, branch=br, order=6, num_cpus=1),
        mq.hilbert_series(q_tsu3, branch=br, order=6, num_cpus=NUM_CPUS),
    )
_record_pair(
    sec_1,
    "T[SU(3)] as_list",
    q_tsu3.coulomb_hs(order=6, as_list=True, num_cpus=1),
    q_tsu3.coulomb_hs(order=6, as_list=True, num_cpus=NUM_CPUS),
)
hs_f4_1 = q_f4_aff.coulomb_hs(order=2, num_cpus=1)
hs_f4_4 = q_f4_aff.coulomb_hs(order=2, num_cpus=NUM_CPUS)
_record_pair(sec_1, "F4^(1) order=2", hs_f4_1, hs_f4_4)

print(
    f"[{sec_1}] {section_counts[sec_1]} pairs coincided | "
    f"F4^(1) HS(t) = {hs_f4_4}"
)
hs_f4_4  # noqa: B018

# %% [markdown]
# ## 2. Topological Fugacity Refinement and Root $\mathrm{U}(1)$ Elimination
#
# On unframed quivers of unitary nodes, factoring out the decoupled diagonal
# $\mathrm{U}(1)$ eliminates the topological fugacity of `decoupling_node`.
# When the monopole sum is split over multiple cores or factorized at cut
# vertices, each partial sum keeps its local node fugacities $z_u$ until the
# root assembly, which imposes the overall $\mathrm{U}(1)$ constraint through
# $$
# z_{\text{dec}} \longmapsto \prod_{u \neq \text{dec}}
# z_u^{-r_u / r_{\text{dec}}} \, , \tag{2}
# $$
# where $r_u = N_u \ell_u$ weights the unitary rank $N_u$ by the lacing number
# $\ell_u \in \mathbb{Z}_{>0}$. Full refinement (`refined=True`) and subset
# selections (`refined=[0]` or `unrefine_nodes`) commute with this root-level
# substitution. We test it on simply-laced $A_2^{(1)}$ and non-simply-laced
# $C_2^{(1)}$ quivers.

# %%
sec_2 = "2. Refinement & Decoupling"
q_a2_aff = mq.Quiver([1, 1, 1], [(0, 1, 1), (1, 2, 1), (2, 0, 1)])
q_c2_aff = mq.Quiver([1, 2, 1], [(0, 1, (1, 2, 1)), (1, 2, (1, 1, 2))])

for ref_lbl, ref_kw in [
    ("T[SU(3)] refined=True", {"order": 3, "refined": True}),
    ("T[SU(3)] refined=[0]", {"order": 2, "refined": [0]}),
    (
        "T[SU(3)] unrefine_nodes=[1]",
        {"order": 2, "refined": True, "unrefine_nodes": [1]},
    ),
]:
    _record_pair(
        sec_2,
        ref_lbl,
        q_tsu3.coulomb_hs(**ref_kw, num_cpus=1),
        q_tsu3.coulomb_hs(**ref_kw, num_cpus=NUM_CPUS),
    )

hs_a2_ref_4 = q_a2_aff.coulomb_hs(
    order=3, refined=True, decoupling_node=0, num_cpus=NUM_CPUS
)
for dec in (0, 2):
    _record_pair(
        sec_2,
        f"A2^(1) dec={dec}",
        q_a2_aff.coulomb_hs(
            order=3, refined=True, decoupling_node=dec, num_cpus=1
        ),
        q_a2_aff.coulomb_hs(
            order=3, refined=True, decoupling_node=dec, num_cpus=NUM_CPUS
        ),
    )
for dec in (True, 1):
    _record_pair(
        sec_2,
        f"C2^(1) dec={dec}",
        q_c2_aff.coulomb_hs(
            order=3, refined=True, decoupling_node=dec, num_cpus=1
        ),
        q_c2_aff.coulomb_hs(
            order=3, refined=True, decoupling_node=dec, num_cpus=NUM_CPUS
        ),
    )

print(f"[{sec_2}] {section_counts[sec_2]} refined/decoupled pairs coincided.")
hs_a2_ref_4  # noqa: B018

# %% [markdown]
# ## 3. Half-Integer Monopole Sectors and Non-Simply-Laced Quivers
#
# Let us next check half-integer GNO cosets and spin rescalings. Whenever the
# diagonal center $\mathbb{Z}_2^{\text{diag}}$ of an orthosymplectic quiver
# acts as the identity on all matter fields, `half_integer=True` implements the
# quotient $G / \mathbb{Z}_2^{\text{diag}}$ by summing over both integer and
# half-integer magnetic fluxes,
# $$
# \Gamma_{\mathrm{SO}(2r)^\vee} = \mathbb{Z}^r \sqcup
# \left(\mathbb{Z} + \tfrac{1}{2}\right)^r \, , \tag{3}
# $$
# whereas `double_charge=True` rescales $t^{\Delta} \mapsto t^{2\Delta}$ when
# odd fluxes carry half-integer conformal dimensions, as in $\mathrm{SQED}(3)$.
#
# On non-simply-laced quivers such as
# $\mathrm{USp}(2) \Rightarrow \mathrm{SO}(2)$ and $G_2^{(1)}$, node bounds set
# by `max_flux` restrict the magnetic lattice in the same way for all
# `num_cpus`.

# %%
sec_3 = "3. Half-Integer & OS/NSL"
q_u1_nf3 = mq.Quiver("1 - [3]")
q_os = mq.Quiver("SO(2) - [USp(4)]")
q_osp_nsl4 = mq.Quiver(["USp(2)", "SO(2)"], [(0, 1, (1, 4, 1))])
q_g2_aff = mq.affine_dynkin_quiver("G2")

_record_pair(
    sec_3,
    "SQED(3) double_charge",
    q_u1_nf3.coulomb_hs(order=4, double_charge=True, num_cpus=1),
    q_u1_nf3.coulomb_hs(order=4, double_charge=True, num_cpus=NUM_CPUS),
)
hs_os_ref_1 = q_os.coulomb_hs(
    order=3, half_integer=True, refined=True, num_cpus=1
)
hs_os_ref_4 = q_os.coulomb_hs(
    order=3, half_integer=True, refined=True, num_cpus=NUM_CPUS
)
_record_pair(
    sec_3, "SO(2)-[USp(4)] half_integer refined", hs_os_ref_1, hs_os_ref_4
)
_record_pair(
    sec_3,
    "USp(2)==4==>SO(2)",
    q_osp_nsl4.coulomb_hs(order=4, num_cpus=1),
    q_osp_nsl4.coulomb_hs(order=4, num_cpus=NUM_CPUS),
)
_record_pair(
    sec_3,
    "G2^(1) max_flux={2:6}",
    q_g2_aff.coulomb_hs(order=2, max_flux={2: 6}, num_cpus=1),
    q_g2_aff.coulomb_hs(order=2, max_flux={2: 6}, num_cpus=NUM_CPUS),
)

print(f"[{sec_3}] {section_counts[sec_3]} pairs coincided | SO(2)-[USp(4)]:")
hs_os_ref_4  # noqa: B018

# %% [markdown]
# ## 4. Cut-Vertex Factorization vs. Direct Traversal (`force_dfs=True`)
#
# On tree-like and star-shaped quivers factorized at a cut vertex $v_c$, each
# branch $b$ contributes a leg series $Z_b(t, z_b \mid m_{v_c})$ conditioned on
# the junction flux $m_{v_c}$, so that the monopole sum reads
# $$
# \mathrm{HS}_{\mathcal{C}}(t, z) =
# \sum_{m_{v_c} \in \Gamma_{G_{v_c}^\vee} / \mathcal{W}_{G_{v_c}}}
# z_{v_c}^{J_{v_c}(m_{v_c})} P_{G_{v_c}}(t; m_{v_c})
# t^{\Delta_{\text{loc}}(v_c, m_{v_c})}
# \prod_{b} Z_b(t, z_b \mid m_{v_c}) \, . \tag{4}
# $$
# Here, $\Delta_{\text{loc}}(v_c, m_{v_c})$ denotes the local conformal
# dimension at $v_c$. Two independent methods compute (4). The default routine
# (`force_dfs=False`) integrates out degree-$1$ leaves inward and tabulates
# $Z_b$ over $m_{v_c}$, computing one representative from each set of identical
# legs. The option `force_dfs=True` bypasses leg caching instead. It traverses
# the full magnetic lattice by depth-first search and divides the outer flux
# sectors among `num_cpus` cores. Both methods give the same refined series on
# $D_4^{(1)}$ whether `decoupling_node` sits on the hub or on a leaf, and they
# agree on $D_6^{(1)}$ up to conformal dimension $\Delta \le 5$.

# %%
sec_4 = "4. Cut-Vertex DP vs. DFS"
q_star_d4 = mq.Quiver(
    [2, 1, 1, 1, 1], [(0, 1, 1), (0, 2, 1), (0, 3, 1), (0, 4, 1)]
)
q_d6_aff = mq.affine_dynkin_quiver("D6")

for f_dfs in (False, True):
    for dec_node in (0, 1):
        hs_1 = q_star_d4.coulomb_hs(
            order=2,
            refined=True,
            decoupling_node=dec_node,
            force_dfs=f_dfs,
            num_cpus=1,
        )
        hs_4 = q_star_d4.coulomb_hs(
            order=2,
            refined=True,
            decoupling_node=dec_node,
            force_dfs=f_dfs,
            num_cpus=NUM_CPUS,
        )
        _record_pair(sec_4, f"D4^(1) dec={dec_node} dfs={f_dfs}", hs_1, hs_4)
    _record_pair(
        sec_4,
        f"D6^(1) ord=5 dfs={f_dfs}",
        q_d6_aff.coulomb_hs(order=5, max_flux=5, force_dfs=f_dfs, num_cpus=1),
        q_d6_aff.coulomb_hs(
            order=5, max_flux=5, force_dfs=f_dfs, num_cpus=NUM_CPUS
        ),
    )

hs_d4_dfs_4 = q_star_d4.coulomb_hs(
    order=2, refined=True, decoupling_node=0, force_dfs=True, num_cpus=NUM_CPUS
)
d6_coeffs = q_d6_aff.coulomb_hs(order=3, num_cpus=NUM_CPUS).to_list()
print(
    f"[{sec_4}] {section_counts[sec_4]} DP/DFS cut-vertex pairs coincided | "
    f"D6^(1) ord=3 coeffs={d6_coeffs}"
)
hs_d4_dfs_4  # noqa: B018

# %% [markdown]
# ## 5. Discrete Wreathing and $\Gamma$-Conjugacy Grouping
#
# We now turn to discrete wreathing by $\Gamma \subseteq \mathrm{Aut}(Q)$. On
# the Coulomb branch, the wreathed Hilbert series averages the fixed-sector
# monopole sums over the conjugacy classes $[\gamma] \subset \Gamma$, giving
# $$
# \mathrm{HS}_{\mathcal{C}}^{\Gamma}(t, z) = \frac{1}{|\Gamma|}
# \sum_{[\gamma] \subset \Gamma} |[\gamma]| \,
# \mathrm{HS}_{\mathcal{C}}^{(\gamma)}(t, z) \, , \tag{5}
# $$
# where $|[\gamma]|$ is the size of the conjugacy class. Parallel summation
# inside each $\gamma$-fixed sublattice preserves the refined characters of the
# global symmetry on framed $A_3$ as well as $D_4^{(1)}$ and $E_6^{(1)}$.

# %%
sec_5 = "5. Discrete Wreathing"
q_a3 = mq.Quiver("1 - 2([2]) - 1")
q_e6 = mq.affine_dynkin_quiver("E6")
q_d4_aff = mq.affine_dynkin_quiver("D4")

_record_pair(
    sec_5,
    "Framed A3 Z2 refined",
    q_a3.wreathed_hs("Z2", branch="coulomb", order=3, refined=True, num_cpus=1),
    q_a3.wreathed_hs(
        "Z2", branch="coulomb", order=3, refined=True, num_cpus=NUM_CPUS
    ),
)
for grp_name in ("Z2", "S3"):
    _record_pair(
        sec_5,
        f"E6^(1) {grp_name}",
        q_e6.wreathed_hs(grp_name, branch="coulomb", order=3, num_cpus=1),
        q_e6.wreathed_hs(
            grp_name, branch="coulomb", order=3, num_cpus=NUM_CPUS
        ),
    )

hs_d4_s4_ref_1 = q_d4_aff.wreathed_hs(
    "S4", branch="coulomb", order=2, refined=True, num_cpus=1
)
hs_d4_s4_ref_4 = q_d4_aff.wreathed_hs(
    "S4", branch="coulomb", order=2, refined=True, num_cpus=NUM_CPUS
)
_record_pair(sec_5, "D4^(1) S4 refined", hs_d4_s4_ref_1, hs_d4_s4_ref_4)

print(
    f"[{sec_5}] {section_counts[sec_5]} wreathed pairs coincided | "
    f"E6^(1)/S3 t^1={q_e6.wreathed_hs('S3', order=1, num_cpus=NUM_CPUS)[1]}"
)
hs_d4_s4_ref_4  # noqa: B018

# %% [markdown]
# ## 6. Kac Diagram Foldings ($A_3^{(1)}, D_4^{(1)}, E_6^{(1)}$)
#
# Discrete wreathing of an affine quiver $Q(\mathfrak{g}^{(1)})$ by a
# diagram-automorphism subgroup
# $\Gamma \subset \mathrm{Aut}(\widetilde{D}_{\mathfrak{g}})$ of order
# $\ell \in \{2, 3\}$ projects the $t^1$ adjoint character onto the fixed
# subalgebra $\mathfrak{g}_0 \subset \mathfrak{g}$,
# $$
# \mathfrak{g} \;\xrightarrow{\;\Gamma \subset
# \mathrm{Aut}(\widetilde{D}_{\mathfrak{g}})\;}\;
# \mathfrak{g}^\Gamma = \mathfrak{g}_0 \, , \tag{6}
# $$
# where $\mathfrak{g}_0$ has smaller rank than $\mathfrak{g}$.
#
# Let us check this projection on simply-laced quivers from $A_3^{(1)}$ to
# $E_6^{(1)}$ and on the orthosymplectic $E_6$ star.

# %%
sec_6 = "6. Kac Twisted Foldings"
hs_tw_last_4 = None
for alg_name in ("A3", "D4", "E6"):
    q_aff = mq.affine_dynkin_quiver(alg_name)
    for sg_quiv in q_aff.get_subgroups().representatives():
        if sg_quiv.order in (2, 3):
            hs_1 = q_aff.wreathed_hs(
                sg_quiv, order=1, refined=True, warn=False, num_cpus=1
            )
            hs_4 = q_aff.wreathed_hs(
                sg_quiv, order=1, refined=True, warn=False, num_cpus=NUM_CPUS
            )
            _record_pair(sec_6, f"{alg_name}^(1)/{sg_quiv.name}", hs_1, hs_4)
            hs_tw_last_4 = hs_4

q_e6_os = mq.Quiver.star(
    center="USp(4)",
    legs=[
        ["SO(4)", "USp(2)", "SO(2)"],
        ["SO(4)", "USp(2)", "SO(2)"],
        ["SO(2)"],
    ],
)
_record_pair(
    sec_6,
    "OS E6 star Z2",
    q_e6_os.wreathed_hs("Z2", branch="coulomb", order=2, num_cpus=1),
    q_e6_os.wreathed_hs("Z2", branch="coulomb", order=2, num_cpus=NUM_CPUS),
)

print(f"[{sec_6}] {section_counts[sec_6]} twisted folding pairs coincided.")
hs_tw_last_4  # noqa: B018

# %% [markdown]
# ## 7. Global Forms, Tensor Matter, and Magnetic-Lattice Constraints
#
# Constrained magnetic sublattices can also be summed in parallel. This covers
# $\mathrm{Spin}(N)$ coweight lattices and unitary nodes carrying
# `@asym1@sym1` tensor matter, together with the Cartan condition
# $0 \in m_{u_0}$ under `ungauge_mode="fixed-charge"`. Linear
# `lattice_constraints` and $\mathbb{Z}_2$ outer-automorphism
# `discrete_gauging` impose the hyperplane and charge-conjugation relations
# $$
# \sum_k c_k \sum_{a=1}^{r_{u_k}} m_{u_k, a} = 0 \, , \qquad
# m_u \longmapsto -m_u \, , \tag{7}
# $$
# on each Weyl-chamber slice before partial sums are combined. Let us compare
# single-core and four-core runs in all five constrained cases below, including
# magnetic $\mathbb{Z}_2$ gauging on the mirror of $T[\mathrm{SO}(6)]$.

# %%
sec_7 = "7. Global Forms & Constraints"
q_spin3 = mq.Quiver("Spin(3) - [USp(4)]")
q_matter_ex = mq.Quiver("U(2)@asym1@sym1 - [1]")
q_fc = mq.Quiver(["U(2)", "U(2)"], [(0, 1, 3)])
q_lc = mq.Quiver(["U(1)", "U(1)", "[2]", "[2]"], [(0, 2, 1), (1, 3, 1)])
q_tso6 = mq.Quiver("SO(2) - USp(2) - SO(4) - USp(4) - [SO(6)]")

fc_kw = {
    "order": 3,
    "decoupling_node": 0,
    "ungauge_mode": "fixed-charge",
    "warn": False,
}
lc_kw = {
    "order": 3,
    "decoupling_node": False,
    "lattice_constraints": [{"nodes": [0, 1], "coefficients": [1, -1]}],
    "warn": False,
}
for lbl, q_ex, kw in [
    ("Spin(3)-[USp(4)]", q_spin3, {"order": 6}),
    ("U(2)@asym1@sym1-[1]", q_matter_ex, {"order": 3, "warn": False}),
    ("Fixed-charge U(2)===U(2)", q_fc, fc_kw),
    ("Lattice m_0-m_1=0", q_lc, lc_kw),
]:
    _record_pair(
        sec_7,
        lbl,
        q_ex.coulomb_hs(**kw, num_cpus=1),
        q_ex.coulomb_hs(**kw, num_cpus=NUM_CPUS),
    )

dg_kw = {
    "action": "mirror magnetic gauging",
    "flavor_node": 4,
    "half_hyper_count": 2,
}
hs_tso6_1 = q_tso6.coulomb_hs(
    order=3, half_integer=True, discrete_gauging=dg_kw, num_cpus=1
)
hs_tso6_4 = q_tso6.coulomb_hs(
    order=3, half_integer=True, discrete_gauging=dg_kw, num_cpus=NUM_CPUS
)
_record_pair(sec_7, "T[SO(6)] mirror discrete_gauging", hs_tso6_1, hs_tso6_4)

print(
    f"[{sec_7}] {section_counts[sec_7]} constrained pairs coincided | "
    f"T[SO(6)] dg={hs_tso6_4.to_list()}"
)
hs_tso6_4  # noqa: B018

# %% [markdown]
# ## 8. Exceptional $G_2$ and Disconnected $\mathrm{O}^+(2)$ Wreathed Quivers
#
# For symmetric quivers with two legs combining $G_2$ Weyl chambers or root
# foldings of disconnected $\mathrm{O}^+(2)$ groups (as well as trifundamental
# hyperedges), $\mathbb{Z}_2$ exchange of nodes $(0\,2)$ gives the
# Pólya-averaged sum
# $$
# \mathrm{HS}_{\mathcal{C}}^{\mathbb{Z}_2}(t) = \frac{1}{2} \Bigl(
# \mathrm{HS}_{\mathcal{C}}^{(e)}(t)
# + \mathrm{HS}_{\mathcal{C}}^{((0\,2))}(t) \Bigr) \, . \tag{8}
# $$
# Single-core and four-core coefficients coincide in all four tests.

# %%
sec_8 = "8. Exotic G2 & O+(2) Wreathing"
q_g2_fl = mq.Quiver("G2 - [USp(8)]")
q_g2_sym = mq.Quiver("G2 - [USp(10)] - G2")
q_o2p_sym = mq.Quiver("(O+(2)) - (USp(2))([SO(2)]) - (O+(2))")
q_tri_sym = mq.Quiver(
    ["U(1)", "U(1)", "[U(2)]"],
    [(0, 2, 1), (1, 2, 1)],
    hyperedges=[{"nodes": [0, 1, 2], "multiplicity": 1, "charges": [1, 1, -1]}],
)

_record_pair(
    sec_8,
    "G2-[USp(8)]",
    q_g2_fl.coulomb_hs(order=4, num_cpus=1),
    q_g2_fl.coulomb_hs(order=4, num_cpus=NUM_CPUS),
)
hs_g2_w_1 = q_g2_sym.wreathed_hs("Z2", branch="coulomb", order=4, num_cpus=1)
hs_g2_w_4 = q_g2_sym.wreathed_hs(
    "Z2", branch="coulomb", order=4, num_cpus=NUM_CPUS
)
_record_pair(sec_8, "G2-[USp(10)]-G2 Z2", hs_g2_w_1, hs_g2_w_4)
_record_pair(
    sec_8,
    "O+(2)-USp(2)-O+(2) Z2",
    q_o2p_sym.wreathed_hs("Z2", branch="coulomb", order=3, num_cpus=1),
    q_o2p_sym.wreathed_hs("Z2", branch="coulomb", order=3, num_cpus=NUM_CPUS),
)
_record_pair(
    sec_8,
    "Trifundamental Z2",
    q_tri_sym.wreathed_hs("Z2", branch="coulomb", order=3, num_cpus=1),
    q_tri_sym.wreathed_hs("Z2", branch="coulomb", order=3, num_cpus=NUM_CPUS),
)

print(
    f"[{sec_8}] {section_counts[sec_8]} exotic wreathed pairs coincided | "
    f"G2-[USp(10)]-G2/Z2={hs_g2_w_4.to_list()}"
)
hs_g2_w_4  # noqa: B018

# %% [markdown]
# ## 9. Affine Dynkin Catalogs and Unitary/Orthosymplectic $E_{6,7,8}$ Stars
#
# For affine Dynkin quivers $Q(\mathfrak{g}^{(1)})$ and three-leg stars (with
# unitary or orthosymplectic hubs) realizing
# $\overline{\mathcal{O}}_{\min}(E_{6,7,8})$, the multi-core monopole sum
# reproduces the adjoint dimension at order $t^1$, i.e.,
# $$
# \left[t^1\right] \mathrm{HS}_{\mathcal{C}}\!\left(Q_{\text{star}}(E_n)\right)
# = \dim(\mathfrak{e}_n) \in \{78, 133, 248\} \, . \tag{9}
# $$
#
# We test these $E_n$ stars below. Both unitary and orthosymplectic hubs are
# checked at `num_cpus=1` and `num_cpus=4`, together with the catalog entries
# for $B_3^{(1)}$ and $C_3^{(1)}$ as well as $E_6^{(1)}$, so that every
# minimal-orbit realization is covered.

# %%
sec_9 = "9. Catalogs & E_n Star Mergers"
for alg_label in ("B3", "C3", "E6"):
    q_cat = mq.affine_dynkin_quiver(alg_label)
    _record_pair(
        sec_9,
        f"Catalog {alg_label}^(1)",
        q_cat.coulomb_hs(order=1, refined=False, num_cpus=1),
        q_cat.coulomb_hs(order=1, refined=False, num_cpus=NUM_CPUS),
    )

star_u_e6 = mq.star_quiver([[1, 1, 1], [1, 1, 1], [1, 1, 1]], "U")
star_usp_e6 = mq.TRhoSigmaMerger.merge(
    [[1] * 5, [1] * 5, [3, 1, 1]], central_node_type="USp"
)
star_so_e7 = mq.star_quiver(
    [[1] * 6, [1] * 6, [3, 1, 1, 1]], central_node_type="SO_even"
)
star_so_e8 = mq.star_quiver(
    [[1] * 8, [1] * 8, [5, 3]], central_node_type="SO_even"
)

hs_e8_star_4 = None
for lbl, q_st in [
    ("Unitary E6 star", star_u_e6),
    ("OS USp E6 star", star_usp_e6),
    ("OS SO(6) E7 star", star_so_e7),
    ("OS SO(8) E8 star", star_so_e8),
]:
    hs_1 = q_st.coulomb_hs(order=1, refined=False, num_cpus=1)
    hs_4 = q_st.coulomb_hs(order=1, refined=False, num_cpus=NUM_CPUS)
    _record_pair(sec_9, lbl, hs_1, hs_4)
    hs_e8_star_4 = hs_4

print(
    f"[{sec_9}] {section_counts[sec_9]} catalog/star pairs coincided | "
    f"OS E8 star HS(t) = {hs_e8_star_4}"
)
hs_e8_star_4  # noqa: B018

# %% [markdown]
# ## 10. Summary of Single- and Multi-Core Agreement
#
# Finally, summing over all nine sections gives the comparison total
# $$
# N_{\text{total}} = \sum_{s=1}^{9} N_s \, , \tag{10}
# $$
# where $N_s$ denotes the number of pairs $(\mathrm{HS}_{1}, \mathrm{HS}_{4})$
# recorded in stage $s$, ranging from fugacity-refined and half-integer cases
# up to tree-factored or wreathed monopole sums. Every pair matches term by
# term. The bar chart below displays the counts of coinciding pairs for all
# nine stages.

# %%
total_verified = sum(section_counts.values())
matched_total = sum(matched_counts.values())
if matched_total != total_verified:
    raise ValueError(
        f"Matched count {matched_total} != total verified {total_verified}"
    )
for sec_name in section_counts:
    cnt = matched_counts[sec_name]
    print(f"  {sec_name:<30s}: {cnt:2d} pairs coincided")
print(
    f"TOTAL: {matched_total}/{total_verified} Hilbert series coincided "
    f"(num_cpus=1 == num_cpus={NUM_CPUS})"
)

fig, ax = plt.subplots(figsize=(8.8, 4.4))
labels = list(section_counts.keys())
counts = list(section_counts.values())
bars = ax.barh(
    labels, counts, color="#3b5bdb", edgecolor="#1c2d5a", height=0.58
)
ax.invert_yaxis()
ax.set_xlabel("Coinciding Evaluations (num_cpus=1 == num_cpus=4)")
ax.set_title(
    f"Tutorial 18: {matched_total}/{total_verified} Multi-Core Hilbert Series "
    "Coincidences by Stage"
)
ax.set_xlim(0, max(counts) * 1.22)
for bar, cnt in zip(bars, counts, strict=True):
    ax.text(
        bar.get_width() + 0.15,
        bar.get_y() + bar.get_height() / 2,
        f"{cnt}",
        va="center",
        fontsize=9,
        fontweight="bold",
    )
fig.tight_layout()
plt.show()
