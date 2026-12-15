"""Tutorial 16: Exotic gauge groups, global forms, and generalized matter."""

# %% [markdown]
# # Tutorial 16: Exotic Gauge Groups, Global Forms, and Generalized Matter
#
# In $3\mathrm{d}\ \mathcal{N}=4$ gauge theories, gauge groups sharing a Lie
# algebra $\mathfrak{g}$ can still differ in their center quotients (or
# disconnected outer-automorphism cosets), modifying both the magnetic coweight
# lattice and the Higgs-branch Haar measure. Let us examine how `mqtools`
# treats these theories. We extend quiver nodes beyond standard unitary and
# connected classical groups to simply connected $\mathrm{Spin}(N)$ covers and
# disconnected $\mathrm{O}^\pm(N)$ or $\mathrm{Pin}^\pm(N)$ forms, together
# with the exceptional algebras $\mathfrak{g}_2$ through $\mathfrak{e}_8$.
# Non-bifundamental matter enters on equal footing. Since $3\mathrm{d}$ gauge
# couplings are dimensionful in the UV, single-node rank-two tensors and
# $k$-leg hyperedges remain consistent without a $4\mathrm{d}$ conformal parent
# whenever monopole unitarity and $\mathbb{Z}_2$ parity-anomaly cancellation
# hold.
#
# We also test linear constraints on the magnetic flux lattice and discrete
# $\mathbb{Z}_2$ projections on both moduli-space branches.
#
# ## 1. Simply Connected `Spin(N)` and Disconnected Orthogonal/Pin Nodes
#
# Let us start with orthogonal global forms. An orthogonal node declared with
# `"Spin(N)"` (or `global_form="Spin"`) sums over magnetic coweights in the
# spinor sublattice
# $$
# \Gamma_{\mathrm{Spin}(N)} = \left\{ m \in \mathbb{Z}^r \;\middle|\;
# \sum_{a=1}^{r} m_a \in 2\mathbb{Z} \right\} \sqcup
# \left( \mathbb{Z} + \tfrac{1}{2} \right)^r \, , \tag{1}
# $$
# where $r = \lfloor N / 2 \rfloor$ is the Cartan rank, while the half-integer
# coset contributes whenever $N = 2r$ is even or spinor matter is absent.
# Disconnected orthogonal groups carry an extra $\mathbb{Z}_2$ label. The
# string parser, in particular, accepts $\mathrm{O}(N)$ as well as
# $\mathrm{O}^\pm(N)$ and $\mathrm{Pin}^\pm(N)$ nodes with `discrete_theta` in
# `{"+", "-"}`, including rank-zero $\mathrm{O}^\pm(1) \cong \mathbb{Z}_2$
# charge-conjugation nodes at $(r, N) = (0, 1)$.

# %%
import warnings

import mqtools as mq


q_spin7 = mq.Quiver("Spin(7)-[USp(12)]")
q_o3_minus = mq.Quiver("O-(3)-[USp(6)]")
q_pin4_plus = mq.Quiver("Pin+(4)-USp(2)-[SO(4)]")
q_o1_usp2 = mq.Quiver("O+(1)-USp(2)-O-(1)-[SO(6)]")

for q_ortho in (q_spin7, q_o3_minus, q_pin4_plus, q_o1_usp2):
    nd0 = q_ortho.nodes[0]
    print(
        f"{str(q_ortho):<28} | label={nd0.label:<7} "
        f"form={str(nd0.global_form):<4} theta={nd0.discrete_theta!s:<4} "
        f"latex={nd0.latex}"
    )

q_pin4_plus  # noqa: B018

# %% [markdown]
# ## 2. Exceptional Simple Gauge Algebras ($G_2, F_4, E_6, E_7, E_8$)
#
# All five exceptional simple Lie algebras appear as gauge or flavor nodes with
# Cartan ranks $r \in \{2, 4, 6, 7, 8\}$ and minimal dimensions
# $N \in \{7, 26, 27, 56, 248\}$, together with zero-weight multiplicities
# $\epsilon \in \{1, 2, 0, 0, 8\}$. For a gauge node $u$ of dual Coxeter number
# $h^\vee(\mathfrak{g}_u)$ coupled to $N_f$ fundamental multiplets with Dynkin
# index $T(\mathcal{R}_{\text{fund}})$, the balance excess satisfies
# $$
# e_u = N_f T(\mathcal{R}_{\text{fund}}) - 2 h^\vee(\mathfrak{g}_u) \ge 0 \, ,
# \tag{2}
# $$
# which fixes the good-theory thresholds $N_f^{\text{good}} = \{4, 3, 4, 3,
# 2\}$ from $\mathfrak{g}_2$ to $\mathfrak{e}_8$. Here, pseudoreal
# $\mathbf{56}$ edges of $\mathfrak{e}_7$ count as half-hypermultiplets.
# Symplectic framings of $\mathfrak{g}_2$ follow the same half-hypermultiplet
# rule. For $\mathfrak{e}_8$, the minimal representation $\mathbf{248}$ is the
# adjoint of Dynkin index $T(\mathbf{248}) = 30$, so $N_f = 2$ flavors already
# balance the node at $e_u = 0$. In the case of $\mathfrak{e}_6$ and
# $\mathfrak{e}_7$, the adjoint forms `"E6_Ad"` and `"E7_Ad"` (with
# `global_form="Ad"`) sum over the full coweight lattice
# $P^\vee(\mathfrak{g})$. Dirac quantization then forbids center-charged
# $\mathbf{27}$ or $\mathbf{56}$ fundamentals while admitting center-neutral
# `@adj` hypermultiplets.
#
# We inspect these node invariants below and plot representative orthogonal and
# exceptional quivers in a single grid.

# %%
exc_quivers = {
    "G2-[USp(8)]": mq.Quiver("G2-[USp(8)]"),
    "F4-[U(3)]": mq.Quiver("F4-[U(3)]"),
    "E6-[U(4)]": mq.Quiver("E6-[U(4)]"),
    "E7-[SO(6)]": mq.Quiver("E7-[SO(6)]"),
    "E8-[U(2)]": mq.Quiver("E8-[U(2)]"),
    "G2-[USp(10)]-G2": mq.Quiver("G2-[USp(10)]-G2"),
}
for name, q_exc in exc_quivers.items():
    nd0 = q_exc.nodes[0]
    print(
        f"{name:<16} | r={nd0.rank}, N={nd0.N:<3}, eps={nd0.epsilon} | "
        f"excess={nd0.excess_number:+d} ({q_exc.classification}) | "
        f"CB={q_exc.dim_cb}, HB={q_exc.dim_hb}"
    )
q_e6_ad = mq.Quiver.from_string("(E6_Ad)@2")
print(
    f"Adjoint global form: {q_e6_ad.nodes[0].label} "
    f"(form={q_e6_ad[0].global_form})"
)

mq.plot_quivers(
    {
        "Spin(7)-[USp(12)]": q_spin7,
        "O-(3)-[USp(6)]": q_o3_minus,
        "Pin+(4)-USp(2)-[SO(4)]": q_pin4_plus,
        "G2-[USp(8)]": exc_quivers["G2-[USp(8)]"],
        "F4-[U(3)]": exc_quivers["F4-[U(3)]"],
        "E6-[U(4)]": exc_quivers["E6-[U(4)]"],
    },
    cols=3,
    label="algebra",
    title="Spin(N), Disconnected Orthogonal/Pin, and Exceptional Quivers",
    node_size=360,
)
exc_quivers["E6-[U(4)]"]  # noqa: B018

# %% [markdown]
# ## 3. Generalized Single-Node Matter with `add_matter` and `@` Tokens
#
# Let us now consider single-node hypermultiplets in representations
# $\mathcal{R} \in \{\text{adjoint}, \Lambda^2, \mathrm{Sym}^2, \det\}$ paired
# with fundamental flavors. One can attach them using `q.add_matter(...)` or
# `@adj/@asym/@sym/@det` tokens. On a $\mathrm{U}(N)$ gauge node carrying
# $n_{\text{fund}}$ fundamentals and $n_{\text{asym}}$ rank-two antisymmetric
# multiplets (plus $n_{\det}$ charge-$q$ determinant multiplets), the balance
# excess is given by
# $$
# e_{\mathrm{U}(N)} = n_{\text{fund}} + n_{\text{asym}}(N - 2) - 2N \, , \tag{3}
# $$
# which is independent of $n_{\det}$ since $\det$ has vanishing
# $\mathfrak{su}(N)$ Dynkin index. The flag `traceless=True` removes the
# singlet trace mode from symmetric tensors on $\mathrm{SO}(N)$ and
# antisymmetric tensors on $\mathrm{USp}(2n)$ (as well as $\mathrm{U}(N)$
# adjoints), whereas $\mathrm{Sym}^2(\mathbf{N})$ on $\mathrm{SU}(N)$ is
# already irreducible.

# %%
q_matter = mq.Quiver("(2)")
q_matter.add_matter(0, rep="antisymmetric", count=1)
mq.add_matter(q_matter, 0, rep="determinant", count=1, charge=1)
q_matter.add_matter(0, rep="fundamental", count=4)

q_matter_str = mq.Quiver.from_string("(2)@asym@det-[4]")
cb_m1 = q_matter.coulomb_hs(order=3, decoupling_node=False)
cb_m2 = q_matter_str.coulomb_hs(order=3, decoupling_node=False)
hb_m1 = q_matter.higgs_hs(order=4, refined=False)
hb_m2 = q_matter_str.higgs_hs(order=4, refined=False)

q_so3_sym = mq.Quiver("(SO(3))-[USp(4)]").add_matter(
    0, rep="symmetric", count=1, traceless=False
)
q_so3_tr = mq.Quiver("(SO(3))-[USp(4)]").add_matter(
    0, rep="symmetric", count=1, traceless=True
)

print(f"DSL excess match : {q_matter.excess} == {q_matter_str.excess}")
print(f"CB/HB DSL parity : CB={cb_m1 == cb_m2}, HB={hb_m1 == hb_m2}")
print(
    f"SO(3) Sym^2 full vs traceless HB: dim={q_so3_sym.dim_hb} "
    f"({q_so3_sym.higgs_hs(order=2)}) vs dim={q_so3_tr.dim_hb} "
    f"({q_so3_tr.higgs_hs(order=2)})"
)
q_matter  # noqa: B018

# %% [markdown]
# ## 4. Parallel Signed Unitary Edges and Multi-Node Hyperedges
#
# Distinct charge triples $(m, q_u, q_v)$ between two unitary nodes $(u, v)$
# combine into a multi-channel signed bond on the same edge pair. Higher-point
# tensor-product multiplets generalize these two-node bonds. For $k$-leg matter
# $\bigotimes_{a=1}^k \mathcal{R}_a^{(q_a)}$ added through
# `q.add_hyperedge(...)` (trifundamental case $k = 3$: `arXiv:2610.37766`,
# Sections 4 and 8), each participating gauge node $u$ acquires the excess
# shift
# $$
# \Delta e_u = m_{\text{eff}} \, T(\mathcal{R}_u)
# \prod_{b \neq u} \dim(\mathcal{R}_b) \, , \tag{4}
# $$
# where $m_{\text{eff}} = m$ for full hypermultiplets (`matter="full"`) and
# $m_{\text{eff}} = m / 2$ for pseudoreal half-hypermultiplets
# (`matter="half"`).

# %%
q_par_signed = mq.Quiver(
    ["U(1)", "U(1)", "[U(2)]"],
    [(0, 1, (1, 1, 1)), (0, 1, (1, 1, -1)), (0, 2, 1), (1, 2, 1)],
)
q_u1_trifund = mq.Quiver(
    ["U(1)", "U(1)", "U(1)"],
    [],
    hyperedges=[{"nodes": [0, 1, 2], "multiplicity": 4, "charges": [1, 1, 1]}],
)
q_half_trifund = mq.Quiver(["SU(2)", "SU(2)", "[USp(4)]"], []).add_hyperedge(
    [0, 1, 2],
    multiplicity=1,
    matter="half",
    reps=["fundamental", "fundamental", "fundamental"],
)

print("Parallel signed edge :", q_par_signed.edges(data=True)[0])
print(
    f"U(1)^3 (4 trifunds)  : excess={[nd.excess_number for nd in q_u1_trifund]}"
    f" ({q_u1_trifund.classification})"
)
print(
    "Half-trifund excess  :",
    [q_half_trifund[i].excess_number for i in (0, 1)],
)
q_half_trifund  # noqa: B018

# %% [markdown]
# ## 5. `Spin(3)` Isomorphisms and Signed-Unitary vs. `SO(2)` Dualities
#
# Let us test these global forms against low-rank isomorphisms. Under
# $\mathrm{Spin}(3) \cong \mathrm{SU}(2)$, six vector half-hypermultiplets of
# $\mathrm{Spin}(3)$ rearrange into three fundamental hypermultiplets of
# $\mathrm{SU}(2)$ (`SU(2)-[SO(6)]`). Since the $\mathbb{Z}_2$ center acts
# trivially on the vector representation, the Higgs branch instead matches that
# of `SO(3)-[USp(6)]`, so that the two branch Hilbert series satisfy
# $$
# \mathrm{HS}_{\mathcal{C}}(\mathrm{Spin}(3)-[\mathrm{USp}(6)])
# = \mathrm{HS}_{\mathcal{C}}(\mathrm{SU}(2)-[\mathrm{SO}(6)]) \, , \quad
# \mathrm{HS}_{\mathcal{H}}(\mathrm{Spin}(3)-[\mathrm{USp}(6)])
# = \mathrm{HS}_{\mathcal{H}}(\mathrm{SO}(3)-[\mathrm{USp}(6)]) \, .
# \tag{5}
# $$
# Likewise, an opposite-charge pair $(1, 1) \oplus (1, -1)$ on
# $\mathrm{U}(1)-\mathrm{U}(1)$ reproduces the integer-flux
# $\mathrm{SO}(2)-\mathrm{SO}(2)$ bifundamental theory on both branches.

# %%
q_spin3 = mq.Quiver("Spin(3)-[USp(6)]")
q_su2_so6 = mq.Quiver("SU(2)-[SO(6)]")
q_so3_usp6 = mq.Quiver("SO(3)-[USp(6)]")

hs_cb_spin3 = q_spin3.coulomb_hs(order=6)
hs_cb_su2 = q_su2_so6.coulomb_hs(order=6)
hs_hb_spin3 = q_spin3.higgs_hs(order=4, refined=False)
hs_hb_so3 = q_so3_usp6.higgs_hs(order=4, refined=False)

q_so2_pair = mq.Quiver(
    ["SO(2)", "SO(2)", "[USp(2)]"], [(0, 1, 1), (0, 2, 1), (1, 2, 1)]
)
hs_cb_par = q_par_signed.coulomb_hs(order=6, decoupling_node=False)
hs_cb_so2 = q_so2_pair.coulomb_hs(
    order=6, decoupling_node=False, half_integer=False
)

print(
    f"Spin(3) == SU(2) (CB): {hs_cb_spin3 == hs_cb_su2} | "
    f"coeffs={hs_cb_spin3.to_list()}"
)
print(
    f"Spin(3) == SO(3) (HB): {hs_hb_spin3 == hs_hb_so3} | "
    f"coeffs={hs_hb_spin3.to_list()}"
)
print(f"Signed U(1)^2 == SO(2)^2 (CB): {hs_cb_par == hs_cb_so2}")
hs_cb_spin3  # noqa: B018

# %% [markdown]
# ## 6. Disconnected Orthogonal/Pin Global Forms and Discrete Theta Angles
#
# Charge-conjugation gauging $\mathbb{Z}_2^C$ on an orthogonal node
# (`arXiv:2505.03875`) folds the Coulomb-branch Casimir factor over connected
# and improper root components while weighting each monopole sector by
# $$
# \varepsilon_{\eta}(m) = (-1)^{\eta_{\text{eff}} \sum_{a=1}^{r} m_a} \, ,
# \qquad \eta_{\text{eff}} \in \{0, 1\} \, . \tag{6}
# $$
# The Higgs-branch integral, on the other hand, averages the Molien--Weyl
# integrand over the identity component $\mathrm{SO}(N)$ and the improper
# $\det = -1$ coset $\mathrm{O}_-(N)$.
#
# We compare all six rank-one orthogonal and Pin forms of $\mathfrak{so}(3)$
# coupled to $[\mathrm{USp}(6)]$ below.

# %%
ortho3_forms = ("SO(3)", "Spin(3)", "O+(3)", "O-(3)", "Pin+(3)", "Pin-(3)")
for gf in ortho3_forms:
    hs_gf = mq.Quiver(f"{gf}-[USp(6)]").coulomb_hs(order=6)
    print(f"{gf:<7}-[USp(6)] CB : {hs_gf.to_list()}")

hs_o1_plus = mq.Quiver("O+(1)-USp(2)-[SO(6)]").coulomb_hs(order=4, warn=False)
hs_o1_minus = mq.Quiver("O-(1)-USp(2)-[SO(6)]").coulomb_hs(order=4, warn=False)
hs_hb_so2_usp4 = mq.Quiver("SO(2)-[USp(4)]").higgs_hs(order=4, refined=False)
hs_hb_o2_usp4 = mq.Quiver("O(2)-[USp(4)]").higgs_hs(order=4, refined=False)

print(
    f"O+(1) vs O-(1) CB   : {hs_o1_plus.to_list()} vs {hs_o1_minus.to_list()}"
)
print(
    f"SO(2) vs O(2) HB    : {hs_hb_so2_usp4.to_list()} vs "
    f"{hs_hb_o2_usp4.to_list()}"
)
hs_hb_o2_usp4  # noqa: B018

# %% [markdown]
# ## 7. Exceptional Gauge Groups on the Coulomb and Higgs Branches
#
# We now turn to Hilbert series of exceptional gauge theories. For an
# exceptional gauge algebra $\mathfrak{g}$ from $\mathfrak{g}_2$ to
# $\mathfrak{e}_8$, the Coulomb-branch monopole sum over dominant coweights
# $m \in P^\vee_+(\mathfrak{g})$ reads (`arXiv:1309.2657`, Sections 2 and 5.5)
# $$
# \mathrm{HS}_{\mathcal{C}}(t) = \sum_{m \in P^\vee_+(\mathfrak{g})}
# P_{\mathfrak{g}}(t; m) \, t^{\Delta(m)} \, , \tag{7}
# $$
# where $P_{\mathfrak{g}}(t; m)$ denotes the residual Casimir factor of the
# unbroken Levi subgroup. The routine `higgs_hs`, by contrast, integrates the
# weight-space plethystic exponential against the positive-root Haar measure of
# $\mathfrak{g}$ on the Higgs branch.

# %%
exc_cb_benchmarks = [
    ("G2-[USp(8)]", 5),
    ("G2-[USp(10)]", 4),
    ("F4-[U(3)]", 4),
    ("E6-[U(4)]", 4),
    ("E7-[SO(6)]", 4),
    ("E8-[U(2)]", 4),
]
for q_str, ord_k in exc_cb_benchmarks:
    hs_exc_cb = mq.Quiver(q_str).coulomb_hs(order=ord_k)
    print(f"{q_str:<14} (order={ord_k}): {hs_exc_cb}")

q_g2_u3 = mq.Quiver("[U(3)]-G2")
hs_hb_g2_unr = q_g2_u3.higgs_hs(order=3, refined=False)
hs_hb_g2_ref = q_g2_u3.higgs_hs(order=2, refined=True)
unr_ok = hs_hb_g2_ref.unrefine() == q_g2_u3.higgs_hs(order=2, refined=False)
print(f"[U(3)]-G2 HB (ord=3): {hs_hb_g2_unr} | unrefine match={unr_ok}")
hs_hb_g2_ref  # noqa: B018

# %% [markdown]
# ## 8. Fixed-Charge $\mathrm{U}(1)$ Ungauging and Linear Lattice Constraints
#
# Overall $\mathrm{U}(1)$ factors admit a fixed-charge gauge slice. While
# `ungauge_mode="fixed-charge"` fixes $0 \in m_{u_0}$ in the Weyl chamber and
# strips $(1 - t)^{-1}$, choosing a cocharacter sublattice $X_*(G)$
# (`arXiv:2610.37766`, Section 4) defined by linear determinant relations
# restricts the magnetic fluxes to the hyperplane
# $$
# \sum_{k} c_k \sum_{a=1}^{r_{u_k}} m_{u_k, a} = 0 \, , \tag{8}
# $$
# which one imposes through `lattice_constraints`.

# %%
q_fc = mq.Quiver(["U(2)", "U(2)"], [(0, 1, 3)])
cb_fc_unr = q_fc.coulomb_hs(
    order=3, decoupling_node=0, ungauge_mode="fixed-charge", warn=False
)
hb_fc_unr = q_fc.higgs_hs(
    order=3, decoupling_node=0, ungauge_mode="fixed-charge"
)

q_lc = mq.Quiver(["U(2)", "U(2)"], [(0, 1, ((2, 1, 1), (1, 1, -1)))])
constraints = [{"nodes": [0, 1], "coefficients": [1, -1]}]
cb_lc_unr = q_lc.coulomb_hs(
    order=3,
    decoupling_node=False,
    lattice_constraints=constraints,
    warn=False,
)

print("Fixed-charge CB (U(2)===U(2)) :", cb_fc_unr.to_list(), "|", cb_fc_unr)
print("Fixed-charge HB (U(2)===U(2)) :", hb_fc_unr.to_list(), "|", hb_fc_unr)
print("Constraint m_0 - m_1 = 0 CB   :", cb_lc_unr.to_list(), "|", cb_lc_unr)
cb_fc_unr  # noqa: B018

# %% [markdown]
# ## 9. Discrete Wreathing of Exceptional and Disconnected Orthogonal Quivers
#
# Whenever a finite permutation group $\Gamma \subseteq \mathrm{Aut}(Q)$
# exchanges identical exceptional or disconnected orthogonal legs,
# `q.wreathed_hs(Gamma)` averages the Pólya-weighted monopole sum on the
# Coulomb branch and the cycle-index Molien--Weyl integral on the Higgs branch,
# giving
# $$
# \mathrm{HS}_{\mathcal{M}}^{\Gamma}(t) = \frac{1}{|\Gamma|}
# \sum_{\gamma \in \Gamma} \mathcal{Z}_{\mathcal{M}}^{(\gamma)}(t) \, . \tag{9}
# $$
#
# Let us compute the $\mathbb{Z}_2$-wreathed series for symmetric two-leg $G_2$
# and $\mathrm{O}^+(2)$ quivers.

# %%
q_g2_sym = mq.Quiver("G2 - [USp(10)] - G2")
hs_g2_z2 = q_g2_sym.wreathed_hs("Z2", branch="coulomb", order=4)

q_g2_hb_sym = mq.Quiver("G2 - [U(3)] - G2")
hb_g2_z2 = q_g2_hb_sym.wreathed_hs("Z2", branch="higgs", order=2)

q_o2p_sym = mq.Quiver("(O+(2)) - (USp(2))([SO(2)]) - (O+(2))")
cb_o2p_z2 = q_o2p_sym.wreathed_hs("Z2", branch="coulomb", order=3)

print("G2-[USp(10)]-G2 / Z2 (CB)   :", hs_g2_z2.to_list(), "|", hs_g2_z2)
print("G2-[U(3)]-G2 / Z2    (HB)   :", hb_g2_z2.to_list(), "|", hb_g2_z2)
print("O+(2)-USp(2)-O+(2) / Z2 (CB):", cb_o2p_z2.to_list(), "|", cb_o2p_z2)
hb_g2_z2  # noqa: B018

# %% [markdown]
# ## 10. Outer-Automorphism `discrete_gauging` and Wreathed Hyperedges
#
# Simultaneous outer automorphisms can also be gauged. Extending the
# $\mathrm{SU}(N) \rtimes \mathbb{Z}_2^{\mathcal{C}}$ construction
# (`arXiv:1804.01108`, `arXiv:1903.06662`, `arXiv:2105.08755`), the
# `discrete_gauging` option in `coulomb_hs` projects onto invariants of a
# $\mathbb{Z}_2$ acting either by charge conjugation $m_u \mapsto -m_u$ on
# unitary or $\mathrm{SO}(2)$ nodes, or by flavor reflection on
# $2k_{\text{half}}$ half-hypermultiplets (`arXiv:2505.03875`), so that
# $$
# \mathrm{HS}_{\mathcal{C}}^{\mathbb{Z}_2}(t) = \frac{1}{2} \Bigl(
# \mathrm{HS}_{\mathcal{C}}^{(e)}(t)
# + \mathrm{HS}_{\mathcal{C}}^{(\sigma)}(t) \Bigr) \, . \tag{10}
# $$
# Note that multi-node `hyperedges` compose with discrete $\Gamma$-wreathing on
# both the Coulomb and Higgs branches without altering the decoupling rules.

# %%
q_diag_c = mq.Quiver("(SO(2)) - (USp(2))([SO(2)]) - (SO(2))")
cb_diag_c = q_diag_c.coulomb_hs(order=3, discrete_gauging=[0, 2], warn=False)

q_tso6 = mq.Quiver("SO(2) - USp(2) - SO(4) - USp(4) - [SO(6)]")
cb_tso6_spin = q_tso6.coulomb_hs(
    order=3,
    half_integer=True,
    discrete_gauging={
        "action": "mirror magnetic gauging",
        "flavor_node": 4,
        "half_hyper_count": 2,
    },
)

q_tri_sym = mq.Quiver(
    ["U(1)", "U(1)", "[U(2)]"],
    [(0, 2, 1), (1, 2, 1)],
    hyperedges=[{"nodes": [0, 1, 2], "multiplicity": 1, "charges": [1, 1, -1]}],
)
cb_tri_w = q_tri_sym.wreathed_hs("Z2", branch="coulomb", order=3)
hb_tri_w = q_tri_sym.wreathed_hs("Z2", branch="higgs", order=3)

print("Diagonal Z2 on SO(2)xSO(2)  :", cb_diag_c.to_list())
print("T[SO(6)] mirror Spin gauging:", cb_tso6_spin.to_list())
print(f"Wreathed trifund CB / HB    : {cb_tri_w} | {hb_tri_w}")
cb_tso6_spin  # noqa: B018

# %% [markdown]
# ## 11. 3d Matter Content and Parity-Anomaly Checks
#
# In $4\mathrm{d}\ \mathcal{N}=2$ gauge theories (`arXiv:1309.5160`),
# marginality of the gauge coupling imposes the one-loop bound
# $\sum_{\text{full}} T_v(R_i) + \tfrac{1}{2}\sum_{\text{half}}
# T_v(\tilde{R}_j) \le 2h^\vee(G_v)$ and rules out charged $\mathrm{U}(1)$
# factors. Three-dimensional $\mathcal{N}=4$ dynamics is less restrictive.
# Since $[g_{3\text{d}}^2] = 1$, every Lagrangian theory is asymptotically free
# in the UV; in the IR, however, good quivers require the monopole unitarity
# bound $\Delta(\vec{m}) > 1/2$. At zero bare Chern--Simons level,
# half-hypermultiplets cancel the $3\mathrm{d}$ $\mathbb{Z}_2$ parity anomaly
# if and only if $I_{\text{half}}(v) = \sum_{j \in \text{half}}
# I_{\text{long}}(G_v, \mathcal{R}_j|_{G_v}) \in 2\mathbb{Z}$. Both
# `coulomb_hs` and `higgs_hs` therefore issue an `MqtoolsWarning` whenever
# $I_{\text{half}}(v)$ is odd. The exceptional index
# $I_{\text{long}}(E_7, \mathbf{56}) = 12$ is instead even, leaving
# `E7-[SO(6)]` free of parity warnings.

# %%
q_par_anom = mq.Quiver("USp(2)-[SO(7)]")
with warnings.catch_warnings(record=True) as raw_par_warns:
    warnings.simplefilter("always")
    hs_anom_cb = q_par_anom.coulomb_hs(order=3)
    hs_anom_hb = q_par_anom.higgs_hs(order=2, refined=False)
par_warns = [
    w for w in raw_par_warns if issubclass(w.category, mq.MqtoolsWarning)
]

q_o1_so5 = mq.Quiver("O+(1)-USp(2)-[SO(5)]")
with warnings.catch_warnings(record=True) as raw_clean_warns:
    warnings.simplefilter("always")
    hs_o1_so5 = q_o1_so5.coulomb_hs(order=4)
    hs_e7_so6 = mq.Quiver("E7-[SO(6)]").coulomb_hs(order=3)
clean_warns = [
    w for w in raw_clean_warns if issubclass(w.category, mq.MqtoolsWarning)
]

print(
    f"USp(2)-[SO(7)] warnings={len(par_warns)} | "
    f"CB={hs_anom_cb} | HB={hs_anom_hb}"
)
print(
    f"O+(1)-USp(2)-[SO(5)] & E7-[SO(6)] warnings={len(clean_warns)} | "
    f"CB={hs_o1_so5}"
)
hs_o1_so5  # noqa: B018

# %% [markdown]
# ## 12. Trifundamental Quivers With Trivial Higgs Branches and Beyond
#
# Let us now consider $3\mathrm{d}\ \mathcal{N}=4$ quivers whose hypermultiplets
# transform in a representation $\rho: G \to \mathrm{USp}(2n_H)$ with a
# nontrivial matter kernel $K = \ker\rho \cong \mathrm{U}(1)^k \times
# \mathbb{Z}_2^m$ (`arXiv:2612.00127`, Sections 2 and 4--5). Here, $K$ acts
# trivially on all matter fields. Whenever a framed or unframed unitary
# hyperedge quiver preserves a continuous central subgroup
# $K_0 \cong \mathrm{U}(1)^k$, `mqtools` solves the rational neutrality system
# and decouples $k$ unimodular pivot vertices automatically, lowering
# $\dim_{\mathbb{H}}\mathcal{M}_C$ by $k$ while restoring complete Higgsing at
# $\dim_{\mathbb{H}}\mathcal{M}_H = 0$ by quotienting out the cocharacter
# lattice $\Lambda_{K_0} \cong \mathbb{Z}^k$. On orthosymplectic hyperedges, the
# solver likewise determines the discrete quotient $\pi_0(K) = K / K_0 \cong
# \mathbb{Z}_2^m$ of Dirac-admissible half-integer shifts so that the faithful
# gauge group $G_f = G / K$ has the Coulomb-branch series
# $$
# \mathrm{HS}_{\mathcal{C}}^{G_f}(t) = (1 - t)^k \sum_{\boldsymbol{\delta} \in
# \pi_0(K)} \sum_{m \in \bigl((\Lambda_w^\vee + \frac{1}{2}\boldsymbol{\delta})
# / \Lambda_{K_0}\bigr) / \mathcal{W}_G} P_G(t; m) \, t^{\Delta(m)} \, ,
# \tag{11}
# $$
# where `double_charge=True` substitutes $t \mapsto t^2$ to match the integer
# $t^{2\Delta}$ grading. Notice
# that on pure unitary symmetric or antisymmetric tensor loops, leaving
# `half_integer=None` keeps the unquotiented group $G$, whereas setting
# `half_integer=True` sums the $\mathbb{Z}_2$-shifted coset of
# $G_f = G / \mathbb{Z}_2$.
#
# Below we test representative point-Higgs theories ($\mathrm{HS}_{\mathcal{H}}
# = 1$). We start with the symmetric loop $S_2$ and the unitary trifundamentals
# $\mathrm{Tri}_{222}$ and $\mathrm{Tri}_{233}$ ($K \cong \mathrm{U}(1)$),
# together with the $\mathrm{Tri}_{223}$ tail ($K \cong \mathrm{U}(1)^2$),
# before matching the orthosymplectic half-trifundamental $\mathrm{OOC}_{134}$
# against its four-leg presentation and the symplectic networks $K$ and
# $Q_{12}$.

# %%
t = mq.symbols("t", positive=True)
q_s2 = mq.Quiver("(1)-(2)@sym")
hs_s2_g = q_s2.coulomb_hs(order=3, double_charge=True)
hs_s2_gf = q_s2.coulomb_hs(order=3, double_charge=True, half_integer=True)

q_tri222 = mq.Quiver(
    [2, 2, 2, "[1]", "[1]"], [(0, 3, 1), (1, 4, 1)]
).add_hyperedge([0, 1, 2])
q_tri233 = mq.Quiver([2, 3, 3, "[1]"], [(1, 3, 1)]).add_hyperedge([0, 1, 2])
q_tri223 = mq.Quiver([1, 2, 3, 2, 2], [(0, 1, 1), (1, 2, 1)]).add_hyperedge(
    [2, 3, 4]
)
hs_222 = q_tri222.coulomb_hs(order=3, double_charge=True)
hs_233 = q_tri233.coulomb_hs(order=3, double_charge=True)
hs_223 = q_tri223.coulomb_hs(order=3, double_charge=True)

q_ooc = mq.Quiver(["USp(2)", "SO(3)", "SO(4)"], []).add_hyperedge(
    [0, 1, 2], matter="half"
)
q_quad = mq.Quiver(["USp(2)"] * 3 + ["SO(3)"], []).add_hyperedge(
    [0, 1, 2, 3], matter="half"
)
q_k = mq.Quiver(
    ["USp(2)", "USp(4)", "USp(4)", "SO(2)", "SO(4)", "USp(2)", "SO(2)"],
    [(1, 3, 1), (2, 4, 1), (4, 5, 1), (5, 6, 1)],
).add_hyperedge([0, 1, 2], matter="half")
q12_leg = ["USp(2)", "USp(2)", "SO(2)"]
q_q12 = (
    mq.Quiver(
        ["USp(4)", *q12_leg, *q12_leg, "SO(4)", "USp(2)", "SO(2)"],
        [(2, 3, 1), (5, 6, 1), (0, 7, 1), (7, 8, 1), (8, 9, 1)],
    )
    .add_hyperedge([0, 1, 2], matter="half")
    .add_hyperedge([0, 4, 5], matter="half")
)
hs_ooc = q_ooc.coulomb_hs(order=3, double_charge=True)
hs_quad = q_quad.coulomb_hs(order=3, double_charge=True)

print(
    f"S_2 G vs G_f : {hs_s2_g.to_list()} vs {hs_s2_gf.to_list()} "
    f"(HB={q_s2.higgs_hs(order=2)})"
)
print(f"Tri222 CB/HB : {hs_222.to_list()} (HB={q_tri222.higgs_hs(order=2)})")
print(
    f"Tri233 (7,0) : dims={(int(q_tri233.dim_cb), int(q_tri233.dim_hb))}, "
    f"HB={q_tri233.higgs_hs(order=2)}, (1-t)^2 H_f={hs_233 * (1 - t) ** 2}"
)
print(f"Tri223-tail  : {hs_223.to_list()}")
print(
    f"OOC134==Quad : {hs_ooc == hs_quad} {hs_ooc.to_list()} | "
    f"K={q_k.coulomb_hs(order=3, double_charge=True).to_list()} | "
    f"Q_12={q_q12.coulomb_hs(order=3, double_charge=True).to_list()}"
)
hs_ooc  # noqa: B018

# %% [markdown]
# We can push the analysis of $\mathrm{Tri}_{233}$ and $\mathrm{OOC}_{134}$ past
# the unrefined expansions in (`arXiv:2612.00127`, Sections 4.2 and 5.1).
# On $\mathrm{Tri}_{233}$, the six-dimensional interacting Coulomb cone remained
# unidentified after stripping $(1 - t)^2$ from the unrefined series. Refining
# topological fugacities and running `.identify_algebra()` finds
# $\mathfrak{g}_{\text{IR}} = B_2 \oplus \mathfrak{usp}(2)_{\text{free}}$
# ($\mathfrak{so}_5$ plus one free hypermultiplet), so removing the free doublet
# isolates the interacting series
# $$
# \mathrm{HS}_{\mathcal{C}}^{\text{int}}(t, \mathbf{z})
# = \mathrm{PE}\!\bigl[-t\,\chi_{\text{free}}(\mathbf{z})\bigr] \,
# \mathrm{HS}_{\mathcal{C}}(t, \mathbf{z}) \, , \tag{12}
# $$
# whose $B_2$ highest-weight generating function starts with $\mu_2^2 t^2 +
# \mu_2^3 t^3 + (1 + \mu_1 + \mu_1^2 + \mu_1^3 + \mu_2^4)t^4$.
#
# Let us examine $\mathrm{OOC}_{134}$ and its four-leg presentation next.
# Expanding $\mathrm{OOC}_{134}$ to $t^{28}$ (`order=14`) allows `.resum()` to
# recover the closed degree-$24$ palindromic rational function of
# (`arXiv:2612.00127`, (5.2)), while replacing $\mathrm{SO}(4)$ by
# $\mathrm{Spin}(4)$ or $\mathrm{O}^\pm(4)$ computes the global forms deferred
# in (`arXiv:2612.00127`, Section 1.1). On the unquotiented cover
# $G_s = \mathrm{USp}(2)^3 \times \mathrm{SO}(3)$ (`half_integer=False`), we
# also fold the three $\mathrm{USp}(2)$ legs under $S_3$ wreathing.

# %%
hs_233_ref = q_tri233.coulomb_hs(order=3, double_charge=True, refined=True)
m_233 = hs_233_ref.identify_algebra()
free_inv_233 = mq.pe(-t * m_233["free_hyper_character"], order=6).expr
hs_233_int = hs_233_ref * free_inv_233
hwg_233 = hs_233_int.to_hwg("B2")

rat_ooc = q_ooc.coulomb_hs(order=14, double_charge=True).resum()
ooc_forms = {
    gf: mq.Quiver(["USp(2)", "SO(3)", gf], [])
    .add_hyperedge([0, 1, 2], matter="half")
    .coulomb_hs(order=3, double_charge=True)
    for gf in ("Spin(4)", "O+(4)", "O-(4)")
}
wr_quad_s3 = q_quad.wreathed_hs(
    "S3", order=3, double_charge=True, half_integer=False
)

print(
    f"Tri233 algebra : {m_233['algebra']} + "
    f"{m_233['free_hyper_count']} free half-hypers "
    f"({m_233['free_hyper_character']})"
)
print(f"Tri233 B2 HWG  : {hwg_233}")
print(f"OOC134 resum   : {rat_ooc}")
for gf, hs_gf4 in ooc_forms.items():
    print(f"OOC134 {gf:<7} : {hs_gf4}")
print(f"Quad G_s / S3  : {wr_quad_s3}")
hwg_233  # noqa: B018
