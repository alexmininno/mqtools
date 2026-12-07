"""Tutorial 04: Plethystic calculus and rational resummation."""

# %% [markdown]
# # Tutorial 04: Plethystic Calculus and Palindromic Rational Resummation
#
# In this tutorial, we extract chiral-ring generators and syzygy relations from
# 3d $\mathcal{N}=4$ Hilbert series by Möbius inversion and rational search.
#
# ## 1. Benchmark Quivers and Coulomb-Branch Dimensions
#
# Let us first introduce the four unitary quivers studied below. We consider
# the abelian Kleinian quiver $\mathcal{Q}_{\mathbb{C}^2 / \mathbb{Z}_3} =
# \mathfrak{u}(1) - [3]$ and the self-mirror linear tail $T[\mathrm{SU}(3)] =
# \mathfrak{u}(1) - \mathfrak{u}(2) - [3]$, which provide examples of conical
# moduli spaces with finite syzygy ideals that we contrast against the affine
# necklace $A_2^{(1)}$ and $T[\mathrm{SU}(2)] = \mathfrak{u}(1) - [2]$. Their
# quaternionic Coulomb-branch dimensions are given by
# $$
# \dim_{\mathbb{H}} \mathcal{C}\!\left(\mathfrak{u}(1) - [3]\right) = 1 \, ,
# \qquad
# \dim_{\mathbb{H}} \mathcal{C}\!\left(T[\mathrm{SU}(3)]\right) = 3 \, ,
# \qquad
# \dim_{\mathbb{H}} \mathcal{C}\!\left(A_2^{(1)}\right) = 2 \, . \tag{1}
# $$
# Here, both $\mathcal{C}(\mathfrak{u}(1) - [3]) \cong \mathbb{C}^2 /
# \mathbb{Z}_3$ and the regular orbit closure $\mathcal{C}(T[\mathrm{SU}(3)])
# \cong \overline{\mathcal{O}}_{[3]}(\mathfrak{sl}_3)$ are complete
# intersections in their ambient spaces, whereas the minimal nilpotent orbit
# closure $\mathcal{C}(A_2^{(1)}) \cong
# \overline{\mathcal{O}}_{\min}(\mathfrak{sl}_3)$ fails to be a complete
# intersection. The first code cell below checks their dimensions and balance
# classes.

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
# We start with the bosonic plethystic operators acting on multi-graded power
# series. From a graded input $f(t; \mathbf{z}) = \sum_{n \ge 1}
# c_n(\mathbf{z})\, t^n$ with $c_0 = 0$, the Plethystic Exponential
# $\mathrm{PE}[f]$ builds the symmetric-algebra character
# $\operatorname{Sym}^\bullet(V)$, while the Plethystic Logarithm
# $\mathrm{PL}[g]$ inverts it on $g(t; \mathbf{z}) = 1 + \sum_{n \ge 1}
# a_n(\mathbf{z})\, t^n$ by Möbius inversion,
# $$
# \mathrm{PE}\!\left[f(t; \mathbf{z})\right] =
# \exp\!\left(\sum_{k=1}^{\infty} \frac{f(t^k; \mathbf{z}^k)}{k}\right) \, ,
# \qquad
# \mathrm{PL}\!\left[g(t; \mathbf{z})\right] =
# \sum_{k=1}^{\infty} \frac{\mu(k)}{k} \log g(t^k; \mathbf{z}^k) \, , \tag{2}
# $$
# where $\mu(k)$ denotes the Möbius function and $\mathbf{z}^k = (z_1^k, \dots,
# z_r^k)$ is the $k$-th Adams operation.
#
# In the expansion $\mathrm{PL}[\mathrm{HS}(t)] = \sum_{m \ge 1} p_m\, t^m$,
# positive coefficients $p_m > 0$ count independent chiral-ring generators at
# degree $m$, whereas negative coefficients $p_m < 0$ count the polynomial
# relations and higher syzygies satisfied by those generators. This logarithmic
# series terminates only for complete intersections. On the Kleinian surface
# $\mathbb{C}^2 / \mathbb{Z}_3 = \{u v = w^3\} \subset \mathbb{C}^3$ (computed
# with `double_charge=True` so that half-integer monopole dimensions map to
# integer exponents), the neutral invariant $w$ enters at degree $t^2$ while
# the charged monopole pair $(u, v)$ enters at degree $t^3$, subject to a
# single hypersurface equation $u v - w^3 = 0$ at degree $t^6$. A parallel
# cancellation occurs on $T[\mathrm{SU}(3)]$. There, the $8$ traceless
# $\mathfrak{sl}_3$ moment-map components at degree $t^1$ generate the full
# coordinate ring modulo the quadratic and cubic Casimir conditions
# $\operatorname{Tr}(M^2) = 0$ and $\operatorname{Tr}(M^3) = 0$ at $t^2$ and
# $t^3$. Applying `pe` to either finite polynomial recovers the original
# Hilbert series up to the chosen cutoff.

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
# \mathcal{C}(A_2^{(1)})$ has complex dimension $4$ and is cut out inside
# $\mathfrak{sl}_3$ by dependent rank-$1$ matrix equations,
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
# Here, the plethystic logarithm never terminates. Since the symmetric square
# of the adjoint representation decomposes into irreducible $\mathfrak{sl}_3$
# multiplets while keeping only the highest-weight $\mathbf{27}$ component in
# the coordinate ring at degree $t^2$, one subtracts $8 + 1 = 9$ quadratic
# constraints, whose matrix identities in $M \cdot M^2 = 0$ force $+16 t^3$
# first syzygies and an infinite alternating tower. Note that
# `hs.pl(as_list=True)` returns coefficients on the half-integer $u = t^{1/2}$
# grid of length $2\,\text{order} + 1$, whereas `pl(hs.to_list())` acts on the
# integer $t^k$ list.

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
# Let us now include global symmetry fugacities $(z_0, z_1)$. The Adams map
# $(z_0, z_1) \mapsto (z_0^k, z_1^k)$ in (2) turns each coefficient $p_m(z_0,
# z_1)$ into a virtual character of the flavor algebra, so the refined
# plethystic logarithm of $T[\mathrm{SU}(3)]$ reads
# $$
# \mathrm{PL}\!\left[\mathrm{HS}_{T[\mathrm{SU}(3)]}(t; z_0, z_1)\right] =
# \chi_{[1,1]}^{\mathfrak{su}(3)}(z_0, z_1)\, t - t^2 - t^3 \, . \tag{4}
# $$
# The linear coefficient reproduces the $\mathfrak{su}(3)$ adjoint character,
# while $-t^2 - t^3$ records the two singlet Casimirs.
#
# Whenever a series starts with constant term $c_0 \neq 1$, `pl` divides by
# $c_0$ and issues an `MqtoolsWarning` (unless silenced with `mute_warnings()`).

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
# We next consider anticommuting Grassmann generators $\psi_1, \dots, \psi_N$
# spanning an exterior algebra $\Lambda^\bullet(V)$ of dimension $2^N$.
# Weighting the $k$-th Adams sum by $(-1)^{k+1}$ defines the fermionic
# exponential $\mathrm{PEF}[f]$ and its inverse logarithm $\mathrm{PLF}[g]$,
# $$
# \mathrm{PEF}\!\left[f(t; \mathbf{z})\right] =
# \exp\!\left(
#   \sum_{k=1}^{\infty} \frac{(-1)^{k+1} f(t^k; \mathbf{z}^k)}{k}
# \right) \, , \qquad
# \mathrm{PLF}\!\left[g(t; \mathbf{z})\right] =
# \sum_{k=1}^{\infty} \frac{h(k)}{k} \log g(t^k; \mathbf{z}^k) \, , \tag{5}
# $$
# where $h(m) = \mu(m)$ for odd $m$ and $h(2^a m) = 2^{a-1} \mu(m)$ for $a \ge
# 1$. $\mathrm{PEF}$ applied to an $\mathrm{SU}(3)$ triplet character
# $(y_1 + y_2 / y_1 + y_2^{-1})\, t$ gives $\mathbf{1} + \mathbf{3}\, t +
# \bar{\mathbf{3}}\, t^2 + \mathbf{1}\, t^3$ and vanishes above $t^3$.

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
# Both `pe` and `pef` accept multi-fugacity Laurent inputs. For an
# $\mathrm{SU}(2)_x \times \mathrm{SU}(2)_y$ bifundamental generator
# $g_{xy}(t; x, y) = (x + x^{-1})(y + y^{-1})\, t$, setting $x = y = 1$ in
# their expansions gives
# $$
# \mathrm{PE}\!\left[g_{xy}\right]_{x=y=1} = \frac{1}{(1 - t)^4}
# = 1 + 4 t + 10 t^2 + 20 t^3 + 35 t^4 + \mathcal{O}(t^5) \, , \qquad
# \mathrm{PEF}\!\left[g_{xy}\right]_{x=y=1} = (1 + t)^4 \, , \tag{6}
# $$
# whose coefficients count $\dim \operatorname{Sym}^k(\mathbb{C}^4) =
# \binom{k+3}{3}$ and $\dim \Lambda^k(\mathbb{C}^4) = \binom{4}{k}$.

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
# Since conical 3d $\mathcal{N}=4$ Coulomb and Higgs branches are Gorenstein
# symplectic singularities, their unrefined Hilbert series takes the rational
# Hilbert--Poincaré form
# $$
# \mathrm{HS}(t) = \frac{P(t)}{\prod_{i=1}^{s} (1 - t^{d_i})^{a_i}} \, ,
# \qquad
# P(t) = t^{\deg P}\, P(t^{-1}) \, , \tag{7}
# $$
# with a palindromic numerator polynomial $P(t)$ of non-negative degree whose
# coefficients satisfy $p_k = p_{\deg P - k}$ as a consequence of the
# holomorphic symplectic form on the smooth locus. We reconstruct this closed
# rational fraction from a finite power-series expansion. In `mqtools`,
# `resum_hilbert_series` (also available as the method `hs.resum()`) extracts
# candidate denominator pole degrees $d_i$, in particular, from the positive
# generator degrees of the plethystic logarithm $\mathrm{PL}[\mathrm{HS}(t)]$
# before testing integer exponent vectors $(a_1, \dots, a_s)$ bounded by the
# expected pole order at $t \to 1$. Each trial denominator multiplies the
# expanded series up to the working degree cutoff. The search stops as soon as
# the product $\mathrm{HS}(t) \prod_i (1 - t^{d_i})^{a_i}$ vanishes above a
# stable degree well below the series cutoff and passes the palindrome check.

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
# Monopole conformal dimensions $\Delta(\mathbf{m})$ often take half-integer
# values. On $\mathfrak{u}(1) - [3]$ (where $\Delta(m) = \frac{3}{2}|m|$),
# keeping `double_charge=False` preserves odd powers of $t^{1/2}$, whereas
# rescaling $t^{1/2} \mapsto t$ gives the rational forms
# $$
# \mathrm{HS}_{\mathbb{C}^2 / \mathbb{Z}_3}(t) =
# \frac{1 - t^3}{(1 - t)\,(1 - t^{3/2})^2}
# = \frac{1 + t^{3/2}}{(1 - t)\,(1 - t^{3/2})} \, , \qquad
# \mathrm{HS}_{\mathbb{C}^2 / \mathbb{Z}_3}^{\text{double}}(t) =
# \frac{1 - t^3 + t^6}{(1 - t)^2\,(1 + t + t^2)} \, . \tag{8}
# $$
#
# The rational solver substitutes $u = t^{1/2}$ on half-integer grids, and
# `.to_latex()` or `.to_mathematica()` formats the closed fraction.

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
# A resummed `SeriesResult` stores the closed rational function. Therefore,
# indexing `rat[k]` or `rat.coeff(k)` extracts Taylor coefficients at any
# degree $k$ above the lattice summation cutoff. For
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
# while on $T[\mathrm{SU}(3)]$ the same closed expression gives
# $\left[t^{10}\right]\mathrm{HS} = 10373$ without summing monopoles to degree
# $10$.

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
# We can also pass string formulas to `pe` without defining symbol variables
# first. For $\mathbb{C}^2 / \mathbb{Z}_2 \cong
# \overline{\mathcal{O}}_{\min}(\mathfrak{sl}_2)$, exponentiating the
# $\mathfrak{su}(2)$ triplet character minus its quadratic Casimir singlet
# gives
# $$
# \mathrm{HS}_{\mathbb{C}^2 / \mathbb{Z}_2}(t; z) =
# \mathrm{PE}\!\left[\left(z + 1 + z^{-1}\right) t - t^2\right]
# = \sum_{k=0}^{\infty} \chi_{[2k]}^{\mathfrak{su}(2)}(z)\, t^k \, , \qquad
# \mathrm{HS}_{\mathbb{C}^2 / \mathbb{Z}_2}(t; 1) = \frac{1 + t}{(1 - t)^2} \, ,
# \tag{10}
# $$
# which matches the Coulomb branch of `Quiver("1 - [2]")` after setting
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
