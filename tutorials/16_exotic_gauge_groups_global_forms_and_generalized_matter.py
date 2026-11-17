"""Tutorial 16: Exotic gauge groups, global forms, and generalized matter."""

# %% [markdown]
# # Tutorial 16: Exotic Gauge Groups, Global Forms, and Generalized Matter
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
# >   tutorials/16_exotic_gauge_groups_global_forms_and_generalized_matter.py
# > ```
#
# Beyond unitary $\mathrm{U}(N)$, special unitary $\mathrm{SU}(N)$, and
# connected classical $\mathrm{SO}(N)$ / $\mathrm{USp}(2r)$ quivers with
# fundamental or bifundamental edges, `mqtools` supports four classes of
# non-standard $3\text{d}\;\mathcal{N}=4$ quiver theories across topology
# construction, excess diagnostics, and Coulomb/Higgs/wreathed Hilbert series:
#
# 1. **Block 1 (Exotic Gauge Groups & Disconnected Global Forms)**:
#    Simply-connected $\mathrm{Spin}(N)$, disconnected orthogonal and Pin
#    global forms ($\mathrm{O}(N)$, $\mathrm{O}^+(N)$, $\mathrm{O}^-(N)$,
#    $\mathrm{Pin}^+(N)$, $\mathrm{Pin}^-(N)$, and rank-$0$
#    $\mathrm{O}^\pm(1) \cong \mathbb{Z}_2$), and all five exceptional simple
#    Lie algebras ($\mathfrak{g}_2, \mathfrak{f}_4, \mathfrak{e}_6,
#    \mathfrak{e}_7, \mathfrak{e}_8$).
# 2. **Block 2 (Generalized Matter, `add_matter`, Signed Edges & Hyperedges)**:
#    Attaching rank-2 tensor (`"adjoint"`, `"antisymmetric"`, `"symmetric"`),
#    abelian (`"determinant"`), and fundamental hypermultiplets via
#    `q.add_matter(...)`, `mq.add_matter(q, ...)`, and `@adj`/`@asym`/`@sym`/
#    `@det` string tokens (including `traceless=True` and chained `@asym@det`),
#    parallel opposite-sign unitary edges, and $k$-leg `hyperedges`.
# 3. **Block 3 (Hilbert Series of Exotic & Disconnected Gauge Nodes)**:
#    Evaluating Coulomb- and Higgs-branch Hilbert series for
#    $\mathrm{Spin}(N)$, $\mathrm{O}^\pm(N)$, $\mathrm{Pin}^\pm(N)$,
#    $\mathrm{O}^\pm(1)$, and exceptional $\mathfrak{g}_2, \mathfrak{f}_4,
#    \mathfrak{e}_{6,7,8}$ gauge nodes.
# 4. **Block 4 (Fixed-Charge Ungauging, Lattice Constraints, Wreathing &
#    `discrete_gauging`)**:
#    Evaluating `ungauge_mode="fixed-charge"`, linear magnetic trace
#    `lattice_constraints`, multi-node `hyperedges`, wreathed exceptional and
#    disconnected orthogonal quivers, and Coulomb-branch charge-conjugation /
#    flavor-reflection `discrete_gauging`.

# %%
from mqtools import Quiver, add_matter, plot_quivers


# %% [markdown]
# ## Block 1: Exotic Gauge Groups & Disconnected Global Forms
#
# `QuiverNode` and `Quiver` represent:
# - **`Spin(N)` global form**: Specifying `algebra="Spin"` or parsing
#   `"Spin(N)"` creates an orthogonal node with `algebra="SO"` and
#   `global_form="Spin"`, restricting the Coulomb-branch coweight lattice to the
#   even-sum spinor sublattice $\sum_a m_a \in 2\mathbb{Z}$ (plus half-odd
#   sectors $\mathbb{Z} + \tfrac{1}{2}$).
# - **Disconnected orthogonal and Pin global forms (`O(N)`, `O+(N)`, `O-(N)`,
#   `Pin+(N)`, `Pin-(N)`, and rank-$0$ `O(1)`)**:
#   Parsed from string tokens (such as `"O-(3)-[USp(6)]"`,
#   `"Pin+(4)-USp(2)-[SO(4)]"`, or `"O+(1)-USp(2)-[SO(6)]"`) or via
#   `global_form` and `discrete_theta` (`"+"` or `"-"`). Rank-$0$ nodes
#   `O(1)`, `O+(1)`, `O-(1)`, `Pin+(1)`, and `Pin-(1)` represent pure
#   $\mathbb{Z}_2$ charge-conjugation gauge nodes ($r = 0$, $N = 1$).
# - **All five exceptional simple Lie algebras (`G2`, `F4`, `E6`, `E7`, `E8`)**:
#   With Cartan ranks $r \in \{2, 4, 6, 7, 8\}$, fundamental representation
#   dimensions $N \in \{7, 26, 27, 56, 248\}$, zero-weight multiplicities
#   $\epsilon \in \{1, 2, 0, 0, 8\}$, and good-theory thresholds
#   $N_f^{\text{good}} = \{4, 3, 4, 3, 2\}$. In `plot_quiver` / `plot_quivers`
#   and `to_tikz`, exceptional nodes are styled in green.

# %%
# 1. Spin(7), disconnected orthogonal/Pin, and rank-0 O(1) gauge nodes
q_spin7 = Quiver("Spin(7)-[USp(12)]")
q_o3_minus = Quiver("O-(3)-[USp(6)]")
q_pin4_plus = Quiver("Pin+(4)-USp(2)-[SO(4)]")
q_o1_usp2 = Quiver("O+(1)-USp(2)-O-(1)-[SO(6)]")

print("=== Spin, Disconnected Orthogonal & Pin Quivers ===")
for q_ortho in (q_spin7, q_o3_minus, q_pin4_plus, q_o1_usp2):
    nd0 = q_ortho.nodes[0]
    print(
        f"{str(q_ortho):<32} | node 0: label={nd0.label:<8} "
        f"global_form={str(nd0.global_form):<5} "
        f"theta={nd0.discrete_theta!s:<4} latex={nd0.latex}"
    )

# 2. All five exceptional gauge algebras (G2, F4, E6, E7, E8)
exc_quivers = {
    "G2-[USp(8)]": Quiver("G2-[USp(8)]"),
    "F4-[U(3)]": Quiver("F4-[U(3)]"),
    "E6-[U(4)]": Quiver("E6-[U(4)]"),
    "E7-[USp(6)]": Quiver("E7-[USp(6)]"),
    "E8-[U(2)]": Quiver("E8-[U(2)]"),
    "G2-[USp(10)]-G2": Quiver("G2-[USp(10)]-G2"),
}
print("\n=== Exceptional Gauge Quivers (G2, F4, E6, E7, E8) ===")
for name, q_exc in exc_quivers.items():
    nd0 = q_exc.nodes[0]
    print(
        f"{name:<18} | r={nd0.rank}, N={nd0.N:<3}, eps={nd0.epsilon} | "
        f"excess={nd0.excess_number:+d} ({q_exc.classification:<9}) | "
        f"dim_cb={q_exc.dim_cb:<2}, dim_hb={q_exc.dim_hb:<3}"
    )

plot_quivers(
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
    title="Block 1: Spin(N), Disconnected Orthogonal/Pin & Exceptional Quivers",
    node_size=360,
)


# %% [markdown]
# ## Block 2: Generalized Matter, `add_matter`, Signed Edges & Hyperedges
#
# Matter multiplets beyond standard unit-charge bifundamental edges can be
# attached through three complementary interfaces:
#
# 1. **`q.add_matter(node, rep=..., count=1, charge=1, traceless=False)` and
#    `mq.add_matter(q, ...)`**:
#    Attaches `count` hypermultiplets in representation `rep` (`"adjoint"`,
#    `"antisymmetric"`, `"symmetric"`, `"determinant"`, `"fundamental"`, or
#    `"antifundamental"`) to `node`, merging single-node channels into the
#    self-loop on `(node, node)` or appending a flavor node `[U(count)]` when
#    `rep="fundamental"` (and refreshing node excess numbers).
#    In string notation, self-loops also accept `@adj`, `@asym`, `@sym`, `@det`,
#    and chained qualifiers such as `"(2)@asym@det-[4]"`.
# 2. **Parallel signed unitary edges**:
#    Multiple `(u, v)` edges with distinct charge pairs `(mult, q_u, q_v)` (such
#    as `(1, 1, 1)` and `(1, 1, -1)`) are merged into a multi-channel tuple on
#    `(u, v)`.
# 3. **Multi-node hyperedges (`hyperedges=[...]` and `q.add_hyperedge(...)`)**:
#    Represent $k$-leg hypermultiplet tensor products
#    $\bigotimes_{a=1}^k \mathcal{R}_a^{(q_a)}$ coupling any collection of
#    gauge and flavor nodes (`arXiv:2610.37766`, Section 3.3), with excess
#    contribution $\Delta e_u = m_{\text{eff}}\, T(\mathcal{R}_u)\,
#    \prod_{b \neq u} \dim(\mathcal{R}_b)$.

# %%
# 1. Building a quiver with q.add_matter(...) and top-level mq.add_matter(...)
#    and verifying exact equivalence with chained string DSL "(2)@asym@det-[4]"
q_matter = Quiver("(2)")
q_matter.add_matter(0, rep="antisymmetric", count=1)
add_matter(q_matter, 0, rep="determinant", count=1, charge=1)
q_matter.add_matter(0, rep="fundamental", count=4)

q_matter_str = Quiver.from_string("(2)@asym@det-[4]")
assert q_matter.excess == q_matter_str.excess
assert q_matter.coulomb_hs(order=3, decoupling_node=False) == (
    q_matter_str.coulomb_hs(order=3, decoupling_node=False)
)
assert q_matter.higgs_hs(order=4, refined=False) == q_matter_str.higgs_hs(
    order=4, refined=False
)

# Traceless symmetric matter on SU(2) and symmetric loop on SO(3)
q_su2_tr_sym = Quiver("(SU(2))").add_matter(
    0, rep="symmetric", count=1, traceless=True
)
q_su2_tr_sym.add_matter(0, rep="fundamental", count=2)
q_so3_sym = Quiver("(SO(3))-[USp(4)]").add_matter(0, rep="symmetric", count=1)

print("1. Generalized Single-Node Matter via add_matter & String DSL:")
print(f"  q_matter ((2)@asym@det-[4]) edges : {q_matter.edges(data=True)}")
print(f"  q_matter excess == q_matter_str   : {q_matter.excess}")
print(f"  q_matter CB HS (order=3)          : {q_matter.coulomb_hs(order=3)}")
print(
    f"  SU(2) traceless sym loop weight   : "
    f"{q_su2_tr_sym.graph.edges[0, 0]['weight']}"
)
print(
    f"  SO(3) + sym loop + [USp(4)] excess: {q_so3_sym.nodes[0].excess_number}"
)

# 2. Parallel opposite-charge unitary edges ((1, 1, 1) and (1, 1, -1))
q_par_signed = Quiver(
    ["U(1)", "U(1)", "[U(2)]"],
    [(0, 1, (1, 1, 1)), (0, 1, (1, 1, -1)), (0, 2, 1), (1, 2, 1)],
)
print("\n2. Parallel Signed Unitary Edges ((1,1,1) + (1,1,-1)):")
print("  Merged edge (0, 1):", q_par_signed.edges(data=True))

# 3. Multi-node hyperedges via hyperedges=[...] and q.add_hyperedge(...)
q_u1_trifund = Quiver(
    ["U(1)", "U(1)", "U(1)"],
    [],
    hyperedges=[{"nodes": [0, 1, 2], "multiplicity": 4, "charges": [1, 1, 1]}],
)
q_half_trifund = Quiver(["SU(2)", "SU(2)", "[USp(4)]"], []).add_hyperedge(
    [0, 1, 2],
    multiplicity=1,
    matter="half",
    reps=["fundamental", "fundamental", "fundamental"],
)
print("\n3. Multi-Node Hyperedges:")
print(
    "  U(1)^3 (4 trifunds) excess:",
    [nd.excess_number for nd in q_u1_trifund],
    "| classification:",
    q_u1_trifund.classification,
)
print(
    "  SU(2)xSU(2)x[USp(4)] (half-trifund) excess:",
    [q_half_trifund[i].excess_number for i in (0, 1)],
)


# %% [markdown]
# ## Block 3: Hilbert Series of Exotic & Disconnected Gauge Nodes
#
# `mqtools` evaluates Coulomb- and Higgs-branch Hilbert series across all
# orthogonal/Pin global forms and exceptional simple gauge groups:
#
# - **`Spin(N)` and parallel signed unitary edges**:
#   `Spin(3)-[USp(6)]` matches `SU(2)-[SO(6)]` on the Coulomb branch and
#   `SO(3)-[USp(6)]` on the Higgs branch, while parallel signed edges
#   `((1, 1, 1), (1, 1, -1))` on `U(1)-U(1)` match the integer-flux
#   `SO(2)-SO(2)` orthosymplectic bifundamental.
# - **Disconnected `O(N)`, `O+(N)`, `O-(N)`, `Pin+(N)`, `Pin-(N)`, and `O(1)`**:
#   On the **Coulomb branch**, gauging $\mathbb{Z}_2^C$ averages the classical
#   dressing factor over the connected and folded $C_r$/$BC_r$/$B_{r-1}$ root
#   systems and weights each monopole flux by $(-1)^{\eta_{\text{eff}}\sum m}$
#   (`arXiv:2505.03875`). On the **Higgs branch**, `O(N)` averages the
#   Molien--Weyl integrand over the proper (`SO(N)`) and improper (`O_-(N)`)
#   components.
# - **Exceptional gauge groups (`G2`, `F4`, `E6`, `E7`, `E8`)**:
#   Summed over dominant coweights in the fundamental Weyl chamber with exact
#   Weyl orbit stabilizer indices $|\mathcal{W}_{\mathfrak{g}}| /
#   |\mathcal{W}_H(m)|$ on the Coulomb branch, and integrated against the exact
#   positive-root Haar measure and fundamental/adjoint weight systems on the
#   Higgs branch.

# %%
# 1. Spin(3)-[USp(6)] vs SU(2)-[SO(6)] (Coulomb) and SO(3)-[USp(6)] (Higgs)
q_spin3 = Quiver("Spin(3)-[USp(6)]")
q_su2_so6 = Quiver("SU(2)-[SO(6)]")
q_so3_usp6 = Quiver("SO(3)-[USp(6)]")

hs_cb_spin3 = q_spin3.coulomb_hs(order=6)
hs_cb_su2 = q_su2_so6.coulomb_hs(order=6)
hs_hb_spin3 = q_spin3.higgs_hs(order=4, refined=False)
hs_hb_so3 = q_so3_usp6.higgs_hs(order=4, refined=False)
assert hs_cb_spin3 == hs_cb_su2 and hs_hb_spin3 == hs_hb_so3

# Parallel signed unitary edges vs SO(2)-SO(2)
q_so2_pair = Quiver(
    ["SO(2)", "SO(2)", "[USp(2)]"],
    [(0, 1, 1), (0, 2, 1), (1, 2, 1)],
)
hs_cb_par = q_par_signed.coulomb_hs(order=6, decoupling_node=False)
hs_cb_so2 = q_so2_pair.coulomb_hs(
    order=6, decoupling_node=False, half_integer=False
)
hs_hb_par = q_par_signed.higgs_hs(order=2, refined=False, decoupling_node=False)
hs_hb_so2 = q_so2_pair.higgs_hs(order=2, refined=False, decoupling_node=False)
assert hs_cb_par == hs_cb_so2 and hs_hb_par == hs_hb_so2

print("1. Spin(3)-[USp(6)] & Parallel Signed Unitary Edges:")
print(f"  CB HS (Spin(3)-[USp(6)])   = {hs_cb_spin3}")
print(f"  HB HS (Spin(3)-[USp(6)])   = {hs_hb_spin3}")
print(f"  CB HS (parallel U(1)-U(1)) = {hs_cb_par}")

# 2. All six orthogonal/Pin global forms on [USp(6)] and rank-0 O+(1) vs O-(1)
ortho3_forms = ["SO(3)", "Spin(3)", "O+(3)", "O-(3)", "Pin+(3)", "Pin-(3)"]
print("\n2. Orthogonal & Pin Global Forms on [USp(6)] (Coulomb, order=6):")
for gf in ortho3_forms:
    hs_gf = Quiver(f"{gf}-[USp(6)]").coulomb_hs(order=6)
    print(f"  {gf:<8}-[USp(6)] : {hs_gf}")

hs_o1_plus = Quiver("O+(1)-USp(2)-[SO(6)]").coulomb_hs(order=4)
hs_o1_minus = Quiver("O-(1)-USp(2)-[SO(6)]").coulomb_hs(order=4)
hs_hb_so2_usp4 = Quiver("SO(2)-[USp(4)]").higgs_hs(order=4, refined=False)
hs_hb_o2_usp4 = Quiver("O(2)-[USp(4)]").higgs_hs(order=4, refined=False)
print(f"  O+(1)-USp(2)-[SO(6)] : {hs_o1_plus}")
print(f"  O-(1)-USp(2)-[SO(6)] : {hs_o1_minus}")
print(f"  HB HS (SO(2)-[USp(4)]) = {hs_hb_so2_usp4}")
print(f"  HB HS (O(2)-[USp(4)])  = {hs_hb_o2_usp4}")

# 3. Exceptional Gauge Groups (G2, F4, E6, E7, E8) on Coulomb and Higgs branches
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

q_g2_u2 = Quiver("[U(2)]-G2")
hs_hb_g2_unr = q_g2_u2.higgs_hs(order=3, refined=False)
hs_hb_g2_ref = q_g2_u2.higgs_hs(order=2, refined=True)
assert hs_hb_g2_ref.unrefine() == q_g2_u2.higgs_hs(order=2, refined=False)
print(f"  HB HS ([U(2)]-G2, unrefined, order=3) = {hs_hb_g2_unr}")
print(f"  HB HS ([U(2)]-G2, refined,   order=2) = {hs_hb_g2_ref}")


# %% [markdown]
# ## Block 4: Fixed-Charge Ungauging, Constraints & `discrete_gauging`
#
# Both `coulomb_hs` and `higgs_hs` (including `wreathed=True` and
# `refined=True`) support four moduli-space operations
# (`arXiv:2610.37766`, Section 3.3; `arXiv:2505.03875`):
#
# 1. **Fixed-charge $\mathrm{U}(1)$ ungauging (`ungauge_mode="fixed-charge"`)**:
#    Keeps all $r_{u_0}$ Cartan fluxes on the decoupling node $u_0$ free in the
#    Weyl chamber, restores the full $\mathrm{U}(r_{u_0})$ Casimir factor
#    multiplied by $(1 - t^2)$, and enforces $\sum_{a=1}^{r_{u_0}} m_{u_0,a}=0$.
# 2. **Linear determinant / magnetic trace constraints
#    (`lattice_constraints`)**:
#    Enforces $\sum_k c_k \sum_a m_{u_k, a} = 0$ on the magnetic flux lattice
#    (and drops one constrained baryonic $\mathrm{U}(1)$ torus integration on
#    the Higgs branch).
# 3. **Wreathed exceptional, disconnected orthogonal, and hyperedge quivers**:
#    Evaluates Pólya-augmented Coulomb and cycle-index Molien--Weyl Higgs
#    series on symmetric `G2`, `F4`, `O+(N)`, and multi-node `hyperedges`
#    quivers.
# 4. **Coulomb-branch `discrete_gauging`**:
#    Averages the monopole formula over a simultaneous $\mathbb{Z}_2$ outer
#    automorphism acting by charge conjugation $m_u \mapsto -m_u$ on unitary
#    gauge nodes and reflection on $k$ half-hypermultiplets at a flavor node.

# %%
# 1. Fixed-charge ungauging & linear lattice_constraints
q_fc = Quiver(["U(2)", "U(2)"], [(0, 1, 3)])
cb_fc_unr = q_fc.coulomb_hs(
    order=3, decoupling_node=0, ungauge_mode="fixed-charge", warn=False
)
hb_fc_unr = q_fc.higgs_hs(
    order=3, decoupling_node=0, ungauge_mode="fixed-charge"
)
assert cb_fc_unr.to_list() == [1, 2, 11, 25]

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
assert cb_lc_unr.to_list() == [1, 1, 6, 12]
print("1. Fixed-Charge Ungauging & Linear Lattice Constraints:")
print(f"  CB HS (U(2)===U(2), ungauge_mode='fixed-charge') = {cb_fc_unr}")
print(f"  HB HS (U(2)===U(2), ungauge_mode='fixed-charge') = {hb_fc_unr}")
print(f"  CB HS (signed U(2)-U(2), m_0 - m_1 = 0)          = {cb_lc_unr}")

# 2. Wreathing exceptional (G2, F4) and disconnected orthogonal (O+(2), O(2))
q_g2_sym = Quiver("G2 - [USp(10)] - G2")
hs_g2_z2 = q_g2_sym.wreathed_hs("Z2", branch="coulomb", order=4)
q_g2_hb_sym = Quiver("G2 - [U(2)] - G2")
hb_g2_z2 = q_g2_hb_sym.wreathed_hs("Z2", branch="higgs", order=2)
q_o2p_sym = Quiver("(O+(2)) - (USp(2))([SO(2)]) - (O+(2))")
cb_o2p_z2 = q_o2p_sym.wreathed_hs("Z2", branch="coulomb", order=3)
assert hs_g2_z2.to_list() == [1, 0, 1, 0, 3]
assert hb_g2_z2.to_list() == [1, 0, 10, 4, 105]
assert cb_o2p_z2.to_list() == [1, 2, 15, 41]
print("\n2. Wreathed Exceptional & Disconnected Orthogonal Quivers (Z2):")
print(f"  G2 - [USp(10)] - G2 (CB, Z2, order=4)             = {hs_g2_z2}")
print(f"  G2 - [U(2)] - G2    (HB, Z2, order=2)             = {hb_g2_z2}")
print(f"  (O+(2))-(USp(2))([SO(2)])-(O+(2)) (CB, Z2, ord=3) = {cb_o2p_z2}")

# 3. Coulomb-branch discrete_gauging & wreathed trifundamental hyperedges
q_diag_c = Quiver("(SO(2)) - (USp(2))([SO(2)]) - (SO(2))")
cb_diag_c = q_diag_c.coulomb_hs(order=3, discrete_gauging=[0, 2], warn=False)
assert cb_diag_c.to_list() == [1, 7, 44, 148]

q_tso6 = Quiver("SO(2) - USp(2) - SO(4) - USp(4) - [SO(6)]")
cb_tso6_spin = q_tso6.coulomb_hs(
    order=3,
    half_integer=True,
    discrete_gauging={
        "action": "mirror magnetic gauging",
        "flavour_node": 4,
        "half_hyper_count": 2,
    },
)
assert cb_tso6_spin.to_list() == [1, 0, 15, 4, 119, 56, 664]

q_tri_sym = Quiver(
    ["U(1)", "U(1)", "[U(2)]"],
    [],
    hyperedges=[{"nodes": [0, 1, 2], "multiplicity": 2, "charges": [1, 1, -1]}],
)
cb_tri_w = q_tri_sym.wreathed_hs(
    "Z2", branch="coulomb", order=3, decoupling_node=False, warn=False
)
hb_tri_w = q_tri_sym.wreathed_hs(
    "Z2", branch="higgs", order=3, decoupling_node=False, warn=False
)
print("\n3. Coulomb discrete_gauging & Wreathed Trifundamental Hyperedges:")
print(f"  SO(2)-USp(2)([SO(2)])-SO(2) (dg=[0, 2])      = {cb_diag_c}")
print(f"  TSO(6) mirror k=1 Spin (flavour_node=4)      = {cb_tso6_spin}")
print(f"  Wreathed Trifundamental CB (Z2, order=3)     = {cb_tri_w}")
print(f"  Wreathed Trifundamental HB (Z2, order=3)     = {hb_tri_w}")
