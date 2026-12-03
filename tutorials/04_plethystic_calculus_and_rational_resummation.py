"""Tutorial 04: Plethystic calculus and rational resummation."""

# %% [markdown]
# # Tutorial 04: Plethystic Calculus and Palindromic Rational Resummation
#
# Starting from the multi-graded Hilbert series $\mathrm{HS}(t; \mathbf{z})$ of
# a 3d $\mathcal{N}=4$ Coulomb or Higgs branch (introduced in Tutorial 03), we
# can extract chiral-ring generators, syzygy relations, and closed rational
# generating functions. In this tutorial, we apply plethystic Möbius inversion
# and palindromic denominator search to both complete and non-complete
# intersections.
#
# ## 1. Benchmark Quivers and Coulomb-Branch Dimensions
#
# Let us first introduce the four unitary quivers studied below, namely the
# abelian Kleinian quiver $\mathcal{Q}_{\mathbb{C}^2 / \mathbb{Z}_3} =
# \mathfrak{u}(1) - [3]$, the self-mirror tail $T[\mathrm{SU}(3)] =
# \mathfrak{u}(1) - \mathfrak{u}(2) - [3]$, the affine $A_2^{(1)}$ necklace
# quiver, and $T[\mathrm{SU}(2)] = \mathfrak{u}(1) - [2]$. Their quaternionic
# Coulomb-branch dimensions are given by
# $$
# \dim_{\mathbb{H}} \mathcal{C}\!\left(\mathfrak{u}(1) - [3]\right) = 1 \, ,
# \qquad
# \dim_{\mathbb{H}} \mathcal{C}\!\left(T[\mathrm{SU}(3)]\right) = 3 \, ,
# \qquad
# \dim_{\mathbb{H}} \mathcal{C}\!\left(A_2^{(1)}\right) = 2 \, . \tag{1}
# $$
# Here, $\mathcal{C}(\mathfrak{u}(1) - [3]) \cong \mathbb{C}^2 / \mathbb{Z}_3$
# and $\mathcal{C}(T[\mathrm{SU}(3)]) \cong
# \overline{\mathcal{O}}_{[3]}(\mathfrak{sl}_3)$ are complete intersections,
# whereas $\mathcal{C}(A_2^{(1)}) \cong
# \overline{\mathcal{O}}_{\min}(\mathfrak{sl}_3)$ is not a complete
# intersection.

# %%
from mqtools import (
    Quiver,
    affine_dynkin_quiver,
    mute_warnings,
    pe,
    pef,
    pl,
    plf,
    plot_quivers,
    resum_hilbert_series,
    symbols,
)


q_u1_nf3 = Quiver("1 - [3]")
q_tsu3 = Quiver("1 - 2 - [3]")
q_a2_aff = affine_dynkin_quiver("A2")
q_a1 = Quiver("1 - [2]")

for label, q_obj in [
    ("C^2 / Z_3 : 1 - [3]", q_u1_nf3),
    ("T[SU(3)]  : 1 - 2 - [3]", q_tsu3),
    ("Affine A2 : A2^(1)", q_a2_aff),
    ("T[SU(2)]  : 1 - [2]", q_a1),
]:
    print(f"{label:<24} | dim_cb={q_obj.dim_cb} | status={q_obj.status}")

plot_quivers(
    {
        "C^2/Z_3: 1 - [3]": q_u1_nf3,
        "T[SU(3)]: 1 - 2 - [3]": q_tsu3,
        "Affine A2^(1)": q_a2_aff,
        "T[SU(2)]: 1 - [2]": q_a1,
    },
    label="N",
    node_size=400,
    title="Section 1: Plethystic and Rational Resummation Benchmark Quivers",
)
q_tsu3  # noqa: B018

# %% [markdown]
# ## 2. Bosonic Plethystic Exponential and Complete Intersections
#
# For a graded series $f(t; \mathbf{z}) = \sum_{n \ge 1} c_n(\mathbf{z})\,
# t^n$ with $c_0 = 0$, the bosonic Plethystic Exponential $\mathrm{PE}[f]$
# computes the character of the symmetric algebra $\operatorname{Sym}^\bullet
# (V)$. Its inverse $\mathrm{PL}[g]$ extracts single-trace generators and
# relations from $g(t; \mathbf{z}) = 1 + \sum_{n \ge 1} a_n(\mathbf{z})\, t^n$
# by Möbius inversion,
# $$
# \mathrm{PE}\!\left[f(t; \mathbf{z})\right] =
# \exp\!\left(\sum_{k=1}^{\infty} \frac{f(t^k; \mathbf{z}^k)}{k}\right) \, ,
# \qquad
# \mathrm{PL}\!\left[g(t; \mathbf{z})\right] =
# \sum_{k=1}^{\infty} \frac{\mu(k)}{k} \log g(t^k; \mathbf{z}^k) \, , \tag{2}
# $$
# where $\mu(k)$ is the Möbius function and $\mathbf{z}^k = (z_1^k, \dots,
# z_r^k)$ is the $k$-th Adams operation.
#
# In $\mathrm{PL}[\mathrm{HS}(t)] = \sum_{m \ge 1} p_m\, t^m$, positive
# coefficients $p_m > 0$ count generators at degree $m$ and negative
# coefficients $p_m < 0$ count syzygies, while termination at finite degree
# characterizes a complete intersection. On $\mathbb{C}^2 / \mathbb{Z}_3 =
# \{u v = w^3\} \subset \mathbb{C}^3$ with `double_charge=True`, the generator
# $w$ appears at $t^2$, $(u, v)$ appear at $t^3$, and the relation
# $u v - w^3 = 0$ sits at $t^6$. On $T[\mathrm{SU}(3)]$, the $8$ traceless
# $\mathfrak{sl}_3$ moment-map generators at $t^1$ satisfy the quadratic and
# cubic Casimir relations $\operatorname{Tr}(M^2) = \operatorname{Tr}(M^3) = 0$
# at $t^2$ and $t^3$.

# %%
hs_c2z3 = q_u1_nf3.coulomb_hs(order=4, double_charge=True)
pl_c2z3 = hs_c2z3.pl()
pe_c2z3 = pl_c2z3.pe(order=8)

hs_tsu3_6 = q_tsu3.coulomb_hs(order=6)
pl_tsu3_meth = hs_tsu3_6.pl()
pl_tsu3_func = pl(hs_tsu3_6, order=6)
pe_tsu3 = pl_tsu3_meth.pe(order=6)
pe_tsu3_func = pe(pl_tsu3_meth, order=6)

print(f"C^2 / Z_3 HS (double_charge) : {hs_c2z3}")
print(f"C^2 / Z_3 PL[HS]             : {pl_c2z3}")
print(f"C^2 / Z_3 PE[PL[HS]] == HS   : {pe_c2z3 == hs_c2z3}")
print(f"T[SU(3)]  HS (order=6)       : {hs_tsu3_6}")
print(f"T[SU(3)]  PL[HS]             : {pl_tsu3_meth}")
print(
    f"T[SU(3)]  method/func parity : pl={pl_tsu3_meth == pl_tsu3_func}, "
    f"pe={pe_tsu3 == pe_tsu3_func == hs_tsu3_6}"
)
pl_c2z3  # noqa: B018

# %% [markdown]
# ## 3. Non-Complete Intersections and Syzygy Towers on Affine $A_2^{(1)}$
#
# Unlike $\overline{\mathcal{O}}_{[3]}(\mathfrak{sl}_3)$, the minimal nilpotent
# orbit closure $\overline{\mathcal{O}}_{\min}(\mathfrak{sl}_3) =
# \mathcal{C}(A_2^{(1)})$ of complex dimension $4$ is cut out inside
# $\mathfrak{sl}_3$ by rank-$1$ matrix relations that are not independent, so
# that
# $$
# \overline{\mathcal{O}}_{\min}(\mathfrak{sl}_3) =
# \left\{
#   M \in \mathfrak{sl}_3(\mathbb{C})
#   \;\middle|\;
#   M^2 = 0 \, , \;\; \operatorname{rk}(M) \le 1
# \right\} \, , \qquad
# \mathrm{PL}\!\left[\mathrm{HS}(t)\right] =
# 8 t - 9 t^2 + 16 t^3 - 45 t^4 + 144 t^5 - 456 t^6 + \mathcal{O}(t^7) \, .
# \tag{3}
# $$
# Since $\operatorname{Sym}^2(\mathbf{8}) = \mathbf{27} \oplus \mathbf{8}
# \oplus \mathbf{1}$ leaves only the $\mathbf{27}$ at $t^2$, one subtracts
# $8 + 1 = 9$ quadratic relations (`-9 t^2`). Their linear dependencies in
# $M \cdot M^2 = 0$ then require $+16 t^3$ first syzygies and an infinite
# alternating tail. With `hs.pl(as_list=True)`, we obtain coefficients on the
# half-integer $u = t^{1/2}$ grid of length $2\,\text{order} + 1$, whereas
# `pl(hs.to_list())` acts on the integer $t^k$ list.

# %%
hs_min_a2 = q_a2_aff.coulomb_hs(order=6)
pl_min_meth = hs_min_a2.pl()
pl_min_func = pl(hs_min_a2, order=6)
pl_min_list_u = hs_min_a2.pl(as_list=True)
pl_min_list_t = pl(hs_min_a2.to_list())
pe_min_list = pe(pl_min_list_t)

print(f"Affine A2^(1) HS             : {hs_min_a2}")
print(f"Affine A2^(1) PL[HS]         : {pl_min_meth}")
print(f"Integer t^k list pl(...)     : {pl_min_list_t}")
print(f"Half-integer t^(1/2) grid    : {pl_min_list_u}")
print(
    f"Grid & PE parity             : "
    f"even_slice={pl_min_list_u[::2] == pl_min_list_t}, "
    f"pe_roundtrip={pe_min_list == hs_min_a2.to_list()}"
)
pl_min_meth  # noqa: B018

# %% [markdown]
# ## 4. Fugacity-Refined Plethystics and Constant-Term Normalization
#
# Let us now consider a fugacity-refined Hilbert series $\mathrm{HS}(t; z_0,
# z_1)$. Applying `hs.pl()` performs the Adams substitution $(z_0, z_1) \mapsto
# (z_0^k, z_1^k)$ in (2), so that each coefficient $p_m(z_0, z_1)$ is a signed
# virtual character of the global symmetry algebra. For $T[\mathrm{SU}(3)]$,
# the refined plethystic logarithm reads
# $$
# \mathrm{PL}\!\left[\mathrm{HS}_{T[\mathrm{SU}(3)]}(t; z_0, z_1)\right] =
# \chi_{[1,1]}^{\mathfrak{su}(3)}(z_0, z_1)\, t - t^2 - t^3 \, . \tag{4}
# $$
# Here, the $t^1$ coefficient gives the $\mathfrak{su}(3)$ adjoint character,
# while $-t^2 - t^3$ gives the singlet Casimir relations. If `pl` or `plf`
# receives a series with constant term $c_0 \neq 1$, `mqtools` divides by $c_0$
# and issues an `MqtoolsWarning` unless `warn=False` or `with mute_warnings():`
# is used.

# %%
hs_c2 = q_tsu3.coulomb_hs(order=2, refined=True)
pl_tsu3_ref = hs_c2.pl(order=2)
pe_tsu3_ref = pl_tsu3_ref.pe(order=2)

scaled_hs = 2 * hs_tsu3_6
pl_scaled_quiet = pl(scaled_hs, order=4, warn=False)
with mute_warnings():
    pl_scaled_ctx = scaled_hs.pl(order=4)

print(f"Refined PL coeff at t^1 (+adj) : {pl_tsu3_ref[1]}")
print(f"Refined PL coeff at t^2 (-1)   : {pl_tsu3_ref[2]}")
print(f"Refined PE[PL[HS]] == HS       : {pe_tsu3_ref == hs_c2}")
print(
    f"Normalized c_0=2 PL parity     : "
    f"{pl_scaled_quiet == pl_scaled_ctx == hs_tsu3_6.pl(order=4)}"
)
pl_tsu3_ref  # noqa: B018

# %% [markdown]
# ## 5. Fermionic Plethystic Calculus and Exterior Algebras
#
# We now turn to anticommuting Grassmann generators $\psi_1, \dots, \psi_N$,
# which span an exterior algebra $\Lambda^\bullet(V)$ of total dimension $2^N$.
# Weighting the $k$-th Adams term by $(-1)^{k+1}$ defines the fermionic
# Plethystic Exponential $\mathrm{PEF}[f]$ and its inverse logarithm
# $\mathrm{PLF}[g]$, given by
# $$
# \mathrm{PEF}\!\left[f(t; \mathbf{z})\right] =
# \exp\!\left(
#   \sum_{k=1}^{\infty} \frac{(-1)^{k+1} f(t^k; \mathbf{z}^k)}{k}
# \right) \, , \qquad
# \mathrm{PLF}\!\left[g(t; \mathbf{z})\right] =
# \sum_{k=1}^{\infty} \frac{h(k)}{k} \log g(t^k; \mathbf{z}^k) \, , \tag{5}
# $$
# where $h(m) = \mu(m)$ for odd $m$ and $h(2^a m) = 2^{a-1} \mu(m)$ for $a \ge
# 1$. For an $\mathrm{SU}(3)$ triplet character $\chi_{\mathbf{3}}(y_1, y_2)\,
# t = (y_1 + y_2 / y_1 + y_2^{-1})\, t$, $\mathrm{PEF}$ produces $\mathbf{1} +
# \mathbf{3}\, t + \bar{\mathbf{3}}\, t^2 + \mathbf{1}\, t^3$ and vanishes
# above $t^3$.

# %%
t, y1, y2 = symbols("t y1 y2")
f_ferm = (y1 + y2 / y1 + 1 / y2) * t

ext_func = pef(f_ferm, order=4)
ext_unr = ext_func.unrefine()
inv_meth = ext_func.plf(order=4)
inv_func = plf(ext_func, order=4)

ferm_str = pef("3*t", order=4)
ferm_list = pef([0, 3, 0, 0, 0])
inv_list = plf(ferm_list)

print(f"Fermionic triplet input f_ferm  : {f_ferm}")
print(f"PEF[f_ferm] (up to t^4)         : {ext_func}")
print(f"Unrefined exterior polynomial   : {ext_unr}  (coeffs={ferm_list})")
print(
    f"Inversion PLF[PEF[f]] == f      : "
    f"series={inv_meth == inv_func == f_ferm}, "
    f"str={ferm_str == ext_unr}, list={inv_list == [0, 3, 0, 0, 0]}"
)
ext_func  # noqa: B018

# %% [markdown]
# ## 6. Multi-Fugacity Bosonic and Fermionic Round-Trips
#
# All four plethystic functions (`pe`, `pl`, `pef`, `plf`) accept SymPy
# expressions, strings, integer lists, or `SeriesResult` objects, using the
# sparse `PolySeries` engine whenever coefficients are integer Laurent
# polynomials. On an $\mathrm{SU}(2)_x \times \mathrm{SU}(2)_y$ bifundamental
# generator $g_{xy}(t; x, y) = (x + x^{-1})(y + y^{-1})\, t$, setting $x = y =
# 1$ gives
# $$
# \mathrm{PE}\!\left[g_{xy}\right]_{x=y=1} = \frac{1}{(1 - t)^4}
# = 1 + 4 t + 10 t^2 + 20 t^3 + 35 t^4 + \mathcal{O}(t^5) \, , \qquad
# \mathrm{PEF}\!\left[g_{xy}\right]_{x=y=1} = (1 + t)^4 \, , \tag{6}
# $$
# which count $\dim \operatorname{Sym}^k(\mathbb{C}^4) = \binom{k+3}{3}$ and
# $\dim \Lambda^k(\mathbb{C}^4) = \binom{4}{k}$, respectively.

# %%
x, y = symbols("x y")
gen_xy = (x + 1 / x) * (y + 1 / y) * t

bos_xy = pe(gen_xy, order=4)
bos_pl_back = bos_xy.pl(order=4)
ferm_xy = pef(gen_xy, order=4)
ferm_plf_back = ferm_xy.plf(order=4)

print(f"Bifundamental generator gen_xy  : {gen_xy}")
print(f"Unrefined Sym^k(C^4) via pe     : {bos_xy.unrefine()}")
print(f"Unrefined Lambda^k(C^4) via pef : {ferm_xy.unrefine()}")
print(
    f"Multi-fugacity round-trips      : "
    f"pl(pe)={bos_pl_back == pl(bos_xy, order=4) == gen_xy}, "
    f"plf(pef)={ferm_plf_back == plf(ferm_xy, order=4) == gen_xy}"
)
ferm_xy  # noqa: B018

# %% [markdown]
# ## 7. Palindromic Rational Resummation on Gorenstein Branches
#
# Conical 3d $\mathcal{N}=4$ Coulomb and Higgs branches are symplectic
# singularities and therefore Gorenstein, so their unrefined Hilbert series
# takes the rational Hilbert--Poincaré form
# $$
# \mathrm{HS}(t) = \frac{P(t)}{\prod_{i=1}^{s} (1 - t^{d_i})^{a_i}} \, ,
# \qquad
# P(t) = t^{\deg P}\, P(t^{-1}) \, , \tag{7}
# $$
# with a palindromic numerator $P(t)$ of non-negative degree. Both
# `hs.resum(...)` and `resum_hilbert_series(hs, ...)` read candidate pole
# degrees $d_i$ from the positive generator degrees of
# $\mathrm{PL}[\mathrm{HS}(t)]$. They then scan over exponent tuples
# $(a_1, \dots, a_s)$ until the truncated product $\mathrm{HS}(t) \prod_i
# (1 - t^{d_i})^{a_i}$ stabilizes to a palindromic polynomial.

# %%
hs_a1_6 = q_a1.coulomb_hs(order=6)
rat_a1 = hs_a1_6.resum()

hs_a2_8 = q_a2_aff.coulomb_hs(order=8)
rat_min_a2 = hs_min_a2.resum()

hs_tsu3_8 = q_tsu3.coulomb_hs(order=8)
rat_tsu3 = hs_tsu3_8.resum()

for label, hs_tr, rat_fn, ord_k in [
    ("T[SU(2)] [C^2/Z_2]", hs_a1_6, rat_a1, 6),
    ("Affine A2^(1) [min. A2]", hs_min_a2, rat_min_a2, 6),
    ("T[SU(3)] [reg. A2]", hs_tsu3_8, rat_tsu3, 8),
]:
    func_match = rat_fn == resum_hilbert_series(hs_tr, order=ord_k)
    reexp_match = rat_fn.expand(order=ord_k) == hs_tr
    print(
        f"{label:<24}: P(t)/Q(t) = {str(rat_fn):<38} | "
        f"func={func_match}, expand={reexp_match}"
    )

rat_tsu3  # noqa: B018

# %% [markdown]
# ## 8. Half-Integer Monopole Grading and Export Formats
#
# When monopole conformal dimensions $\Delta(\mathbf{m}) \in
# \frac{1}{2}\mathbb{Z}$ take half-integer values (as on $\mathfrak{u}(1) -
# [3]$, where $\Delta(m) = \frac{3}{2}|m|$), `double_charge=False` keeps odd
# powers of $t^{1/2}$, whereas `double_charge=True` rescales $t^{1/2} \mapsto
# t$ as follows:
# $$
# \mathrm{HS}_{\mathbb{C}^2 / \mathbb{Z}_3}(t) =
# \frac{1 - t^3}{(1 - t)\,(1 - t^{3/2})^2}
# = \frac{1 + t^{3/2}}{(1 - t)\,(1 - t^{3/2})} \, , \qquad
# \mathrm{HS}_{\mathbb{C}^2 / \mathbb{Z}_3}^{\text{double}}(t) =
# \frac{1 - t^3 + t^6}{(1 - t)^2\,(1 + t + t^2)} \, . \tag{8}
# $$
# In the half-integer case, `resum_hilbert_series` substitutes $u = t^{1/2}$
# before searching for a palindromic numerator, and `.to_latex()` or
# `.to_mathematica()` exports the resulting rational `SeriesResult`.

# %%
hs_u1_half = q_u1_nf3.coulomb_hs(order=6, double_charge=False)
rat_u1_half = hs_u1_half.resum(order=6)
rat_u1_dbl = hs_c2z3.resum(order=8)

print(f"Half-integer truncated (order=6) : {hs_u1_half}")
print(f"Half-integer resummed P/Q        : {rat_u1_half}")
print(
    f"Half-integer expand parity       : {rat_u1_half.expand(6) == hs_u1_half}"
)
print(f"Double-charge resummed P/Q       : {rat_u1_dbl}")
print(f"T[SU(3)] LaTeX export            : {rat_tsu3.to_latex()}")
print(f"T[SU(3)] Mathematica export      : {rat_tsu3.to_mathematica()}")
rat_u1_half  # noqa: B018

# %% [markdown]
# ## 9. Higher-Order Taylor Extrapolation from Closed Rational Forms
#
# Since `resum()` returns a closed rational `SeriesResult`, indexing `rat[k]`,
# using `rat.coeff(k)`, or computing `rat.pl(order=...)` expands the fraction
# to any degree $k$ above the lattice truncation order. For
# $\overline{\mathcal{O}}_{\min}(\mathfrak{sl}_3)$, expanding
# $(1 + 4 t + t^2)/(1 - t)^4$ reproduces the Weyl dimensions of the
# self-conjugate $\mathfrak{su}(3)$ representations $[k, k]$,
# $$
# \left[t^k\right] \frac{1 + 4 t + t^2}{(1 - t)^4}
# = \dim [k, k]_{\mathfrak{su}(3)} = (k + 1)^3 \, , \qquad
# \left[t^{10}\right]
# \mathrm{HS}_{\overline{\mathcal{O}}_{\min}(\mathfrak{sl}_3)}
# = 11^3 = 1331 \, , \tag{9}
# $$
# while on $T[\mathrm{SU}(3)]$ we obtain $\left[t^{10}\right]\mathrm{HS} =
# 10373$ without summing monopoles up to degree $10$.

# %%
extrap_tsu3_10 = rat_tsu3[10]
extrap_min_a2_10 = rat_min_a2[10]
pl_from_rat_tsu3 = rat_tsu3.pl(order=6)
pl_from_rat_a2 = rat_min_a2.pl(order=6)

print(f"rat_tsu3.to_list(order=8)        : {rat_tsu3.to_list(order=8)}")
print(
    f"Extrapolated t^10 on T[SU(3)]    : "
    f"rat[10]={extrap_tsu3_10}, coeff(10)={rat_tsu3.coeff(10)}"
)
print(
    f"Extrapolated t^10 on A2^(1)      : "
    f"rat[10]={extrap_min_a2_10} == (10 + 1)^3 = {(10 + 1) ** 3}"
)
print(
    f"PL parity on resummed fractions  : "
    f"T[SU(3)]={pl_from_rat_tsu3 == hs_tsu3_6.pl()}, "
    f"A2^(1)={pl_from_rat_a2 == pl_min_meth}"
)
rat_min_a2  # noqa: B018

# %% [markdown]
# ## 10. String-Input Plethystic Exponentials on $\mathbb{C}^2 / \mathbb{Z}_2$
#
# On the other hand, when the generator character and syzygy degrees of a
# complete intersection are known from the outset, passing a string expression
# to `pe(...)` builds the fugacity-refined Hilbert series without defining
# symbolic variables first. For $\mathbb{C}^2 / \mathbb{Z}_2 \cong
# \overline{\mathcal{O}}_{\min}(\mathfrak{sl}_2)$, taking the plethystic
# exponential of the $\mathfrak{su}(2)$ triplet minus its quadratic Casimir
# singlet gives
# $$
# \mathrm{HS}_{\mathbb{C}^2 / \mathbb{Z}_2}(t; z) =
# \mathrm{PE}\!\left[\left(z + 1 + z^{-1}\right) t - t^2\right]
# = \sum_{k=0}^{\infty} \chi_{[2k]}^{\mathfrak{su}(2)}(z)\, t^k \, , \qquad
# \mathrm{HS}_{\mathbb{C}^2 / \mathbb{Z}_2}(t; 1) = \frac{1 + t}{(1 - t)^2} \, ,
# \tag{10}
# $$
# which agrees with the Coulomb branch of `Quiver("1 - [2]")` after setting
# $z = 1$.

# %%
ref_c2z2 = pe("(1 + z + 1/z)*t - t^2", order=4)
unref_c2z2 = ref_c2z2.unrefine()
hs_a1_4 = q_a1.coulomb_hs(order=4)
rat_c2z2 = unref_c2z2.resum()

print(f"Refined C^2 / Z_2 via string pe  : {ref_c2z2}")
print(f"Matches Quiver('1 - [2]') CB     : {unref_c2z2 == hs_a1_4}")
print(f"Unrefined PL[ref_c2z2]           : {ref_c2z2.pl(order=4).unrefine()}")
print(f"Resummed rational form           : {rat_c2z2}")
ref_c2z2  # noqa: B018
