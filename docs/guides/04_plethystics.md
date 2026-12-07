# 4. Plethystic Calculus & Rational Resummation

A Hilbert series counts all multi-trace chiral-ring operators at each $R$-charge degree, yet the underlying coordinate ring of a moduli space is specified far more compactly by its single-trace generators and their polynomial relations. Plethystic operators connect these single-trace and multi-trace descriptions. Acting on a single-particle character, the bosonic Plethystic Exponential [`pe`](../reference/hilbert_series.md#mqtools.pe) builds all symmetric tensor products of commuting chiral fields, while its fermionic counterpart [`pef`](../reference/hilbert_series.md#mqtools.pef) builds exterior powers of anticommuting variables. Each exponential map admits an inverse in closed form. Using Möbius inversion on formal power series, [`pl`](../reference/hilbert_series.md#mqtools.pl) and [`plf`](../reference/hilbert_series.md#mqtools.plf) read off generator characters at positive signs and defining relations at negative signs from any truncated expansion. We use both pairs of operators throughout chiral-ring calculations. Let us write down their generating kernels in explicit form first.

For Gorenstein cones, [`resum_hilbert_series`](../reference/hilbert_series.md#mqtools.resum_hilbert_series) and [`SeriesResult.resum`](../reference/series_result.md#mqtools.SeriesResult) also recover closed-form rational generating functions. Their numerators satisfy the palindromic symmetry required by Stanley's theorem.

---

## 1. Bosonic & Fermionic Plethystic Operators

Let us consider a formal series $f(t, z_1, \dots, z_r) = \sum_{n=1}^\infty \sum_{\mathbf{m} \in \mathbb{Z}^r} a_{n,\mathbf{m}}\, t^n \mathbf{z}^{\mathbf{m}}$ with vanishing constant term, i.e., $f(0, \mathbf{z}) = 0$.

### 1.1 Bosonic Plethystic Exponential and Logarithm (`pe` and `pl`)

The bosonic Plethystic Exponential generates all symmetric tensor powers $\bigoplus_{k=0}^\infty \mathrm{Sym}^k(V)$ and is defined as

$$
\mathrm{PE}\big[f(t, \mathbf{z})\big] = \exp\!\left( \sum_{k=1}^{\infty} \frac{f(t^k, \mathbf{z}^k)}{k} \right) = \prod_{n=1}^{\infty} \prod_{\mathbf{m} \in \mathbb{Z}^r} \frac{1}{\left(1 - t^n \mathbf{z}^{\mathbf{m}}\right)^{a_{n,\mathbf{m}}}} \, . \tag{1}
$$

This infinite product admits a direct logarithmic inverse on formal series. Weighting the Adams powers by the number-theoretic Möbius function $\mu(k)$, the bosonic Plethystic Logarithm isolates single-trace generators ($+a_{n,\mathbf{m}}$) and defining relations ($-b_{n,\mathbf{m}}$) as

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

Similarly, the fermionic Plethystic Exponential generates all exterior powers $\bigoplus_{k=0}^\infty \Lambda^k(V)$ and reads

$$
\mathrm{PEF}\big[f(t, \mathbf{z})\big] = \exp\!\left( \sum_{k=1}^{\infty} \frac{(-1)^{k-1}\, f(t^k, \mathbf{z}^k)}{k} \right) = \prod_{n=1}^{\infty} \prod_{\mathbf{m} \in \mathbb{Z}^r} \left(1 + t^n \mathbf{z}^{\mathbf{m}}\right)^{a_{n,\mathbf{m}}} \, , \tag{3}
$$

while its inverse $\mathrm{PLF}$ satisfies $\mathrm{PLF}[\mathrm{PEF}[f]] = f$ with the Dirichlet-inverse kernel

$$
\mathrm{PLF}\big[g(t, \mathbf{z})\big] = \sum_{k=1}^{\infty} \frac{h(k)}{k} \log g(t^k, \mathbf{z}^k) \, , \tag{4}
$$

where $h(m) = \mu(m)$ for odd $m$, while $h(2^a m) = 2^{a-1}\mu(m)$ whenever $a \ge 1$. Notice that $h(k)$ agrees with $\mu(k)$ at odd integers and flips the alternating even-power signs of the fermionic logarithm.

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

## 2. Chiral Ring Structure from the Plethystic Logarithm

We can classify the coordinate ring $\mathbb{C}[\mathcal{M}]$ of a vacuum moduli space $\mathcal{M}$ from the truncation pattern of $\mathrm{PL}[\mathrm{HS}(t)]$. Three qualitatively distinct behaviors can occur. On a flat hyperkähler space $\mathbb{C}^{2n}$, the chiral ring is generated freely without relations, so $\mathrm{PL}[\mathrm{HS}(t)]$ reduces to a finite polynomial with positive integer coefficients alone. Singular vacuum cones, by contrast, introduce negative relation terms. Whenever the number of independent defining equations equals the codimension of $\mathcal{M}$ inside the affine space spanned by its minimal generators, $\mathcal{M}$ is a complete intersection and $\mathrm{PL}[\mathrm{HS}(t)]$ still terminates at finite degree. In that case, positive terms count minimal generators while negative terms count irreducible relations. Generic symplectic singularities, however, fail to be complete intersections. Because their defining equations satisfy linear dependencies among themselves, the Koszul complex does not stop at first order and $\mathrm{PL}[\mathrm{HS}(t)]$ continues as an infinite alternating series of higher-order relation corrections.

### 2.1 Complete Intersections ($\mathbb{C}^2 / \mathbb{Z}_3$ and $T[\mathrm{SU}(3)]$)

Let us check two standard complete intersections in code first. On the Kleinian surface $\mathbb{C}^2 / \mathbb{Z}_3$, realized as the Coulomb branch of $\mathrm{U}(1) - [3]$ in $2\Delta$ grading, we obtain $\mathrm{PL} = t^2 + 2t^3 - t^6$, which shows three generators ($u$ at $2\Delta = 2$ together with $v_\pm$ at $2\Delta = 3$) subject to the single hypersurface relation $v_+ v_- = u^3$ at $2\Delta = 6$. Moving to $T[\mathrm{SU}(3)]$, i.e., $\mathfrak{u}(1) - \mathfrak{u}(2) - [3]$, the logarithm terminates instead at $\mathrm{PL} = 8t - t^2 - t^3$. Those terms match the eight generators of $\mathfrak{sl}_3$ modulo the quadratic and cubic Casimir constraints $\mathrm{Tr}(X^2) = 0$ and $\mathrm{Tr}(X^3) = 0$.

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

We can contrast this finite polynomial with $\overline{\mathcal{O}}_{\text{min}}(\mathfrak{sl}_3)$ on the affine $A_2^{(1)}$ quiver. Its eight $\mathcal{O}(t)$ generators obey nine Joseph-ideal relations at $\mathcal{O}(t^2)$, producing an infinite alternating syzygy series.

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

Top-level [`pe`](../reference/hilbert_series.md#mqtools.pe) and [`pl`](../reference/hilbert_series.md#mqtools.pl), like their method counterparts on [`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult), apply the Adams power map $z_i \mapsto z_i^k$ to every active Laurent fugacity. Let us evaluate the refined logarithm on $T[\mathrm{SU}(3)]$. At $\mathcal{O}(t)$, we recover the eight-term $\mathfrak{su}(3)$ adjoint character, whereas the $\mathcal{O}(t^2)$ and $\mathcal{O}(t^3)$ coefficients both reduce to $-1$, confirming that the two Casimir constraints transform as flavor singlets.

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
> Character inputs $\chi(\mathbf{z})$ often omit $t$. Passing `degree=k` tells `pe` to evaluate $\mathrm{PE}[\chi(\mathbf{z})\, t^k]$ up to the requested truncation order, while setting `as_list=True` on univariate series returns the dense array of $2\Delta$-graded integer coefficients.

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

### 3.3 Sparse `PolySeries` Kernel & Normalization Checks ($c_0 \neq 1$)

Multi-fugacity Laurent plethystics and Higgs-branch contour eliminations run on [`PolySeries`](../reference/hilbert_series.md#mqtools.PolySeries) rather than general symbolic expression trees. Each instance stores a degree-indexed table of integer exponent tuples mapped to rational coefficients, avoiding intermediate expression swell during high-order Adams substitutions before `.to_sympy()` converts the expansion back into a [`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult). Logarithmic inversion requires a non-vanishing vacuum term at degree zero. If the constant coefficient vanishes ($c_0 = 0$), both logarithmic operators raise a ValueError exception. When $c_0$ is non-zero yet differs from unity, however, they issue an [`MqtoolsWarning`](../reference/core.md#mqtools.MqtoolsWarning) and divide out $c_0$ prior to Möbius inversion. Setting `warn=False` silences that normalization notice during batch calculations.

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

Every $3\text{d}\ \mathcal{N}=4$ symplectic singularity is Gorenstein and Calabi--Yau. By Stanley's theorem, the unrefined Hilbert series of a Coulomb or Higgs branch therefore resums into a rational function with a palindromic numerator,

$$
\mathrm{HS}(t) = \frac{P(t)}{\prod_{a} (1 - t^{d_a})} \, , \qquad t^{\deg P} P(t^{-1}) = P(t) \, , \tag{5}
$$

where the pole order at $t = 1$ matches the complex dimension $\dim_{\mathbb{C}} \mathcal{M} = 2\dim_{\mathbb{H}} \mathcal{M}$ of the cone. Furthermore, the degree difference $\sum_a d_a - \deg P$ equals $\dim_{\mathbb{C}} \mathcal{M}$ as well.

### 4.1 Reconstructing Palindromic Rational Generating Functions (`resum`)

We reconstruct `(5)` from a truncated series using `hs.resum()` or [`resum_hilbert_series(hs)`](../reference/hilbert_series.md#mqtools.resum_hilbert_series). Candidate denominator factors $(1 - t^{d_a})$ come from positive $\mathrm{PL}$ degrees before solving for palindromic $P(t)$.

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

From the first six monopole shells on affine $A_2^{(1)}$, `resum()` recovers the closed-form rational expression

$$
\mathrm{HS}_{\overline{\mathcal{O}}_{\text{min}}(\mathfrak{sl}_3)}(t) = \frac{1 + 4t + t^2}{(1 - t)^4} = \sum_{k=0}^{\infty} (k + 1)^3\, t^k \, , \tag{6}
$$

which `rat_min_a2.expand(order=10)` then expands to order ten in $t$. No higher-flux monopole shells need to be summed.

```python
import mqtools as mq

rat_min_a2 = mq.affine_dynkin_quiver("A2", k=1).coulomb_hs(order=6).resum()
extrapolated = rat_min_a2.expand(order=10)
print("Extrapolated to O(t^10):", extrapolated.to_list())
```

```text
Extrapolated to O(t^10): [1, 8, 27, 64, 125, 216, 343, 512, 729, 1000, 1331]
```
