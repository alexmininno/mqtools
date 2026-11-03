"""Tutorial 04: Plethystic calculus and rational resummation."""

# %% [markdown]
# # Tutorial 04: Plethystic Calculus and Palindromic Rational Resummation
#
# > **Execution Setup (`uv` Virtual Environment)**: To run this notebook in
# > JupyterLab, classic Jupyter Notebook, or an IDE (VS Code, Cursor,
# > Antigravity, PyCharm), select the **"Python 3 (mqtools)"** kernel or point
# > the notebook interpreter to `./.venv/bin/python` (register the kernel once
# > via `uv run python -m ipykernel install --user --name mqtools`, or launch
# > `uv run --with jupyterlab jupyter lab`; see `00_configure_mqtools.ipynb`).
# > To execute the companion script from the terminal, run:
# > ```bash
# > uv run python tutorials/04_plethystic_calculus_and_rational_resummation.py
# > ```
#
# Given the multi-graded Hilbert series $\text{HS}(t; \mathbf{z})$ of a
# $3\text{d}\;\mathcal{N}=4$ Coulomb or Higgs branch (introduced in
# **Tutorial 03**), chiral ring generators, syzygy relations, and closed
# palindromic rational generating functions are extracted through two tools:
#
# 1. **Bosonic and Fermionic Plethystic Calculus (`pl`, `pe`, `pef`, `plf`)**:
#    Isolating single-trace generators and relations via Möbius inversion on
#    symmetric ($\text{Sym}^\bullet$) and exterior ($\Lambda^\bullet$)
#    algebras, and distinguishing complete intersections from non-complete
#    intersections.
# 2. **Palindromic Rational Resummation (`resum` & `resum_hilbert_series`)**:
#    Reconstructing closed rational generating functions
#    $P(t) / \prod_i (1 - t^{d_i})^{a_i}$ with palindromic numerators $P(t)$
#    for Gorenstein symplectic singularities, and extrapolating Taylor
#    coefficients beyond the initial truncation order.

# %%
# Copy-paste friendly top-level mqtools preamble (no submodule imports needed)
from mqtools import (
    Quiver,
    affine_dynkin_quiver,
    pe,
    pef,
    pl,
    plf,
    resum_hilbert_series,
    symbols,
)

# Benchmark quivers used across Blocks 1-3:
q_u1_nf3 = Quiver("1 - [3]")
q_tsu3 = Quiver("1 - 2 - [3]")
q_a2_aff = affine_dynkin_quiver("A2")
q_a1 = Quiver("1 - [2]")
hs_c2 = q_tsu3.coulomb_hs(order=2, refined=True)


# %% [markdown]
# ## Block 1: Bosonic Plethystic Logarithm (`pl`) and Exponential (`pe`)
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
# \tag{1}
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
# ## Block 2: Fermionic Plethystic Calculus (`pef`, `plf`) & Multi-Fugacity Dispatch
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
# \tag{2}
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
# ## Block 3: Palindromic Rational Resummation (`resum` & `resum_hilbert_series`)
#
# Conical $3\text{d}\;\mathcal{N}=4$ Coulomb and Higgs branches are symplectic
# singularities (and therefore Gorenstein), so their unrefined Hilbert series
# admit a closed rational generating function
# $$
# \text{HS}(t) = \frac{P(t)}{\prod_{i} (1 - t^{d_i})^{a_i}}\,,
# \qquad
# P(t) = t^{\deg P}\, P(t^{-1})\,,
# \tag{3}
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
