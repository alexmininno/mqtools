# 4. Plethystic Calculus & Rational Resummation

Plethystic operators connect the single-trace generators and syzygies of a chiral ring with the multi-trace Hilbert series of the vacuum moduli space. `mqtools` implements the bosonic and fermionic Plethystic Exponentials ([`pe`](../reference/hilbert_series.md#mqtools.pe), [`pef`](../reference/hilbert_series.md#mqtools.pef)), their Möbius-inverted logarithms ([`pl`](../reference/hilbert_series.md#mqtools.pl), [`plf`](../reference/hilbert_series.md#mqtools.plf)), and a palindromic rational resummation solver ([`resum_hilbert_series`](../reference/hilbert_series.md#mqtools.resum_hilbert_series) / [`SeriesResult.resum`](../reference/series_result.md#mqtools.SeriesResult)) that reconstructs closed-form rational generating functions from truncated Taylor expansions.

---

## 1. Bosonic & Fermionic Plethystic Operators

Let $f(t, z_1, \dots, z_r) = \sum_{n=1}^\infty \sum_{\mathbf{m} \in \mathbb{Z}^r} a_{n,\mathbf{m}}\, t^n \mathbf{z}^{\mathbf{m}}$ be a formal series with zero constant term ($f(0, \mathbf{z}) = 0$).

### 1.1 Bosonic Plethystic Exponential and Logarithm (`pe` and `pl`)

The bosonic Plethystic Exponential generates all symmetric tensor powers $\bigoplus_{k=0}^\infty \mathrm{Sym}^k(V)$ according to

$$
\mathrm{PE}\big[f(t, \mathbf{z})\big] = \exp\!\left( \sum_{k=1}^{\infty} \frac{f(t^k, \mathbf{z}^k)}{k} \right) = \prod_{n=1}^{\infty} \prod_{\mathbf{m} \in \mathbb{Z}^r} \frac{1}{\left(1 - t^n \mathbf{z}^{\mathbf{m}}\right)^{a_{n,\mathbf{m}}}} \, . \tag{1}
$$

Its inverse, the bosonic Plethystic Logarithm, applies the number-theoretic Möbius function $\mu(k)$ to isolate single-trace generators ($+a_{n,\mathbf{m}}$), first-order relations ($-b_{n,\mathbf{m}}$), and higher syzygies via

$$
\mathrm{PL}\big[g(t, \mathbf{z})\big] = \sum_{k=1}^{\infty} \frac{\mu(k)}{k} \log g(t^k, \mathbf{z}^k) \, . \tag{2}
$$

```python
import sympy as sp
import mqtools as mq

t = sp.Symbol("t")
f = 3 * t + 2 * t**2
hs_bos = mq.pe(f, order=6)
print("Bosonic PE[3t + 2t^2]:", hs_bos)
print("Bosonic PL[PE[f]]    :", mq.pl(hs_bos, order=6))
```

```text
Bosonic PE[3t + 2t^2]: 1 + 3*t + 8*t**2 + 16*t**3 + 30*t**4 + 50*t**5 + 80*t**6
Bosonic PL[PE[f]]    : 3*t + 2*t**2
```

### 1.2 Fermionic Plethystic Exponential and Logarithm (`pef` and `plf`)

The fermionic Plethystic Exponential generates all exterior powers $\bigoplus_{k=0}^\infty \Lambda^k(V)$ according to

$$
\mathrm{PEF}\big[f(t, \mathbf{z})\big] = \exp\!\left( \sum_{k=1}^{\infty} \frac{(-1)^{k-1}\, f(t^k, \mathbf{z}^k)}{k} \right) = \prod_{n=1}^{\infty} \prod_{\mathbf{m} \in \mathbb{Z}^r} \left(1 + t^n \mathbf{z}^{\mathbf{m}}\right)^{a_{n,\mathbf{m}}} \, , \tag{3}
$$

and its inverse $\mathrm{PLF}$ satisfies $\mathrm{PLF}[\mathrm{PEF}[f]] = f$ via the Dirichlet-inverse kernel

$$
\mathrm{PLF}\big[g(t, \mathbf{z})\big] = \sum_{k=1}^{\infty} \frac{h(k)}{k} \log g(t^k, \mathbf{z}^k) \, , \tag{4}
$$

where $h(m) = \mu(m)$ for odd $m$ and $h(2^a m) = 2^{a-1}\mu(m)$ for $a \ge 1$.

```python
import sympy as sp
import mqtools as mq

t = sp.Symbol("t")
f = 3 * t + 2 * t**2
hs_ferm = mq.pef(f, order=6)
print("Fermionic PEF[3t + 2t^2]:", hs_ferm)
print("Fermionic PLF[PEF[f]]   :", mq.plf(hs_ferm, order=6))
```

```text
Fermionic PEF[3t + 2t^2]: 1 + 3*t + 5*t**2 + 7*t**3 + 7*t**4 + 5*t**5 + 3*t**6
Fermionic PLF[PEF[f]]   : 3*t + 2*t**2
```

---

## 2. Chiral Ring Diagnostics via the Plethystic Logarithm

The truncation behavior of $\mathrm{PL}[\mathrm{HS}(t)]$ classifies the coordinate ring of a vacuum moduli space $\mathcal{M}$:

1. **Free Space ($\mathbb{C}^{2n}$)**: $\mathrm{PL}[\mathrm{HS}(t)]$ contains only positive terms (free generators with zero relations).
2. **Complete Intersection**: $\mathrm{PL}[\mathrm{HS}(t)]$ terminates as a finite polynomial, where positive coefficients count generators and negative coefficients count defining equations.
3. **Non-Complete Intersection**: $\mathrm{PL}[\mathrm{HS}(t)]$ forms an infinite alternating series reflecting an infinite Koszul syzygy resolution among the relations.

### 2.1 Complete Intersections ($\mathbb{C}^2 / \mathbb{Z}_3$ and $T[\mathrm{SU}(3)]$)

On the Kleinian surface $\mathbb{C}^2 / \mathbb{Z}_3$ (the Coulomb branch of $\mathrm{U}(1) - [3]$ in $2\Delta$ grading), $\mathrm{PL} = t^2 + 2t^3 - t^6$ captures three generators ($u$ at $2\Delta = 2$ and $v_+, v_-$ at $2\Delta = 3$) subject to the single hypersurface equation $v_+ v_- = u^3$ at $2\Delta = 6$. On $T[\mathrm{SU}(3)]$, $\mathrm{PL} = 8t - t^2 - t^3$ captures the $8$ generators of $\mathfrak{sl}_3$ subject to the two Casimir trace relations $\mathrm{Tr}(X^2) = 0$ and $\mathrm{Tr}(X^3) = 0$.

```python
import mqtools as mq

pl_a2 = mq.Quiver("1-[3]").coulomb_hs(order=10, double_charge=True).pl()
pl_tsu3 = mq.Quiver("1-2-[3]").coulomb_hs(order=6).pl()
print("PL[C^2 / Z_3] (2Delta)   :", pl_a2)
print("PL[T[SU(3)]] (maximal A2):", pl_tsu3)
```

```text
PL[C^2 / Z_3] (2Delta)   : t**2 + 2*t**3 - t**6
PL[T[SU(3)]] (maximal A2): 8*t - t**2 - t**3
```

### 2.2 Non-Complete Intersections and Syzygy Towers ($\overline{\mathcal{O}}_{\text{min}}(\mathfrak{sl}_3)$)

On the minimal nilpotent orbit closure $\overline{\mathcal{O}}_{\text{min}}(\mathfrak{sl}_3)$ (realized by the affine $A_2^{(1)}$ necklace quiver), the $8$ adjoint generators at $\mathcal{O}(t)$ satisfy $9$ Joseph-ideal relations ($\mathbf{8} \oplus \mathbf{1}$) at $\mathcal{O}(t^2)$ accompanied by an infinite alternating syzygy tower $+16t^3 - 45t^4 + 144t^5 - \dots$.

```python
import mqtools as mq

q_min_a2 = mq.affine_dynkin_quiver("A2", k=1)
pl_min_a2 = q_min_a2.coulomb_hs(order=6).pl()
print("PL[Affine A2^(1)] (min A2):", pl_min_a2)
```

```text
PL[Affine A2^(1)] (min A2): 8*t - 9*t**2 + 16*t**3 - 45*t**4 + 144*t**5 - 456*t**6
```

---

## 3. Multi-Fugacity Plethystics

### 3.1 Refined Plethystic Logarithms on $T[\mathrm{SU}(3)]$

Both [`pe`](../reference/hilbert_series.md#mqtools.pe) / [`pl`](../reference/hilbert_series.md#mqtools.pl) and the [`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult) methods `hs.pe()` / `hs.pl()` apply the Adams operations $z_i \mapsto z_i^k$ across all Laurent fugacities. On refined $T[\mathrm{SU}(3)]$, the $\mathcal{O}(t^2)$ and $\mathcal{O}(t^3)$ coefficients of $\mathrm{PL}$ both equal $-1$, confirming that the two defining relations are $\mathfrak{su}(3)$-invariant Casimir singlets.

```python
import mqtools as mq

pl_tsu3_ref = mq.Quiver("1-2-[3]").coulomb_hs(order=4, refined=True).pl()
print("Refined PL at O(t^1) [SU(3) adjoint]:", pl_tsu3_ref[1])
print("Refined PL at O(t^2) & O(t^3)       :", (pl_tsu3_ref[2], pl_tsu3_ref[3]))
```

```text
Refined PL at O(t^1) [SU(3) adjoint]: z0*z1 + z0 + z1 + 2 + 1/z1 + 1/z0 + 1/(z0*z1)
Refined PL at O(t^2) & O(t^3)       : (-1, -1)
```

### 3.2 Character-Degree Placement and Dense Coefficient Output

> [!TIP]
> When passing a pure character polynomial $\chi(\mathbf{z})$ without an explicit grading variable $t$, supply `degree=k` so `pe` evaluates $\mathrm{PE}[\chi(\mathbf{z})\, t^k]$ up to `order`, or pass `as_list=True` on univariate inputs to obtain dense $2\Delta$-indexed integer coefficients.

```python
import mqtools as mq

t, z = mq.symbols("t z")
print("PE[(z + 1/z)*t^2] up to t^4:", mq.pe(z + 1 / z, degree=2, order=4))
print("Dense PE[2*t^2] list       :", mq.pe(2 * t**2, order=4, as_list=True))
```

```text
PE[(z + 1/z)*t^2] up to t^4: 1 + (z + 1/z)*t**2 + (z**2 + 1 + z**(-2))*t**4
Dense PE[2*t^2] list       : [1, 0, 0, 0, 2, 0, 0, 0, 3]
```

### 3.3 Sparse `PolySeries` Kernel & Normalization Diagnostics ($c_0 \neq 1$)

High-multiplicity Laurent plethystics and Higgs-branch variable elimination run on [`PolySeries`](../reference/hilbert_series.md#mqtools.PolySeries), which stores degree-indexed exponent dictionaries and converts back to [`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult) via `.to_sympy()`. Calling `pl` or `plf` (on either `SeriesResult` or `PolySeries`) raises `ValueError` when the constant term vanishes ($c_0 = 0$) and emits an [`MqtoolsWarning`](../reference/core.md#mqtools.MqtoolsWarning) before normalizing $g(t, \mathbf{z}) / c_0$ whenever $c_0 \neq 1$; pass `warn=False` to silence that normalization notice in automated pipelines.

```python
import mqtools as mq

z = mq.symbols("z")
ps = mq.PolySeries.from_sympy(z + 1 / z, [z], t_power=1, order=2).pe()
sr = ps.to_sympy()
print("PolySeries -> SeriesResult:", sr)
print("Normalized PL (c_0 = 2)   :", (2 * sr).pl(warn=False))
```

```text
PolySeries -> SeriesResult: 1 + (z + 1/z)*t + (z**2 + 1 + z**(-2))*t**2
Normalized PL (c_0 = 2)   : (z + 1/z)*t
```

---

## 4. Palindromic Rational Resummation

Because $3\text{d}\ \mathcal{N}=4$ Coulomb and Higgs branches are symplectic singularities (and therefore Gorenstein and Calabi--Yau), their unrefined Hilbert series obey the Stanley palindromic theorem,

$$
\mathrm{HS}(t) = \frac{P(t)}{\prod_{a} (1 - t^{d_a})} \, , \qquad t^{\deg P} P(t^{-1}) = P(t) \, , \tag{5}
$$

where the pole order at $t = 1$ equals the complex dimension $\dim_{\mathbb{C}} \mathcal{M} = 2\dim_{\mathbb{H}} \mathcal{M}$, and the degree shift $\sum_a d_a - \deg P$ matches $\dim_{\mathbb{C}} \mathcal{M}$.

### 4.1 Reconstructing Palindromic Rational Generating Functions (`resum`)

Calling `hs.resum()` (or [`resum_hilbert_series(hs)`](../reference/hilbert_series.md#mqtools.resum_hilbert_series)) extracts candidate denominator factors $(1 - t^{d_a})$ from the positive generator weights in $\mathrm{PL}[\mathrm{HS}(t)]$ and solves for the minimal palindromic numerator $P(t)$.

```python
import mqtools as mq

rat_tsu3 = mq.Quiver("1-2-[3]").coulomb_hs(order=6).resum()
rat_min_a2 = mq.affine_dynkin_quiver("A2", k=1).coulomb_hs(order=6).resum()
print("T[SU(3)] Exact Rational HS :", rat_tsu3)
print("Affine A2^(1) Rational HS  :", rat_min_a2)
```

```text
T[SU(3)] Exact Rational HS : (1 + 2*t + 2*t**2 + t**3)/(1 - t)**6
Affine A2^(1) Rational HS  : (1 + 4*t + t**2)/(1 - t)**4
```

### 4.2 High-Order Taylor Extrapolation from Resummed Series (`expand`)

From a low-order monopole evaluation of $A_2^{(1)}$ up to $t^6$, `resum()` recovers the closed-form rational function

$$
\mathrm{HS}_{\overline{\mathcal{O}}_{\text{min}}(\mathfrak{sl}_3)}(t) = \frac{1 + 4t + t^2}{(1 - t)^4} = \sum_{k=0}^{\infty} (k + 1)^3\, t^k \, , \tag{6}
$$

which `rat_min_a2.expand(order=10)` expands to higher degree without summing higher-flux monopole shells.

```python
import mqtools as mq

rat_min_a2 = mq.affine_dynkin_quiver("A2", k=1).coulomb_hs(order=6).resum()
extrapolated = rat_min_a2.expand(order=10)
print("Extrapolated to O(t^10):", extrapolated.to_list())
```

```text
Extrapolated to O(t^10): [1, 8, 27, 64, 125, 216, 343, 512, 729, 1000, 1331]
```
