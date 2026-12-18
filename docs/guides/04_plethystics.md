# 4. Plethystic Calculus & Rational Resummation

The Hilbert series of a Coulomb or Higgs branch counts $\tfrac{1}{2}$-BPS operators in the chiral ring weighted by their R-charge and global symmetry fugacities, whereas the coordinate ring itself is specified more compactly by its single-trace generators and relations ([arXiv:hep-th/0608050](https://arxiv.org/abs/hep-th/0608050); [arXiv:hep-th/0701063](https://arxiv.org/abs/hep-th/0701063)). We relate these two descriptions through plethystic functions. The bosonic Plethystic Exponential [`pe`](../reference/hilbert_series.md#mqtools.pe) generates all symmetric powers of commuting chiral fields from a single-particle character, while its fermionic counterpart [`pef`](../reference/hilbert_series.md#mqtools.pef) generates exterior powers of anticommuting variables. Using Möbius inversion on formal power series, the inverse maps [`pl`](../reference/hilbert_series.md#mqtools.pl) and [`plf`](../reference/hilbert_series.md#mqtools.plf) isolate generator characters with positive signs and defining relations with negative signs.

Whenever an unrefined series describes a Gorenstein cone, [`SeriesResult.resum`](../reference/series_result.md#mqtools.SeriesResult) (or [`resum_hilbert_series`](../reference/hilbert_series.md#mqtools.resum_hilbert_series)) reconstructs its rational form with the palindromic numerator required by Stanley's theorem.

---

## 1. Bosonic and Fermionic Plethystic Operators

Let us consider a formal series $f(t, z_1, \dots, z_r) = \sum_{n=1}^\infty \sum_{\mathbf{m} \in \mathbb{Z}^r} a_{n,\mathbf{m}}\, t^n \mathbf{z}^{\mathbf{m}}$ satisfying $f(0, \mathbf{z}) = 0$, together with a multi-trace series $g(t, \mathbf{z})$ normalized to $g(0, \mathbf{z}) = 1$.

### 1.1 Bosonic Plethystic Exponential and Logarithm (`pe` and `pl`)

The bosonic Plethystic Exponential generates all symmetric powers $\bigoplus_{k=0}^\infty \mathrm{Sym}^k(V)$ of a graded vector space $V$ and is defined as

$$
\mathrm{PE}\big[f(t, \mathbf{z})\big] = \exp\!\left( \sum_{k=1}^{\infty} \frac{f(t^k, \mathbf{z}^k)}{k} \right) = \prod_{n=1}^{\infty} \prod_{\mathbf{m} \in \mathbb{Z}^r} \frac{1}{\left(1 - t^n \mathbf{z}^{\mathbf{m}}\right)^{a_{n,\mathbf{m}}}} \, . \tag{1}
$$

Here, $\mathbf{z}^k = (z_1^k, \dots, z_r^k)$ raises each fugacity to its $k$-th power. We invert (1) with the Möbius function $\mu(k)$ to obtain the Plethystic Logarithm, which reads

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

Similarly, the fermionic Plethystic Exponential generates all exterior powers $\bigoplus_{k=0}^\infty \Lambda^k(V)$ according to

$$
\mathrm{PEF}\big[f(t, \mathbf{z})\big] = \exp\!\left( \sum_{k=1}^{\infty} \frac{(-1)^{k-1}\, f(t^k, \mathbf{z}^k)}{k} \right) = \prod_{n=1}^{\infty} \prod_{\mathbf{m} \in \mathbb{Z}^r} \left(1 + t^n \mathbf{z}^{\mathbf{m}}\right)^{a_{n,\mathbf{m}}} \, , \tag{3}
$$

while its inverse satisfies $\mathrm{PLF}[\mathrm{PEF}[f]] = f$ and takes the form

$$
\mathrm{PLF}\big[g(t, \mathbf{z})\big] = \sum_{k=1}^{\infty} \frac{h(k)}{k} \log g(t^k, \mathbf{z}^k) \, , \tag{4}
$$

where $h(k)$, the Dirichlet inverse of $(-1)^{k-1}$, is given by $h(m) = \mu(m)$ for odd $m$ and $h(2^a m) = 2^{a-1}\mu(m)$ for $a \ge 1$.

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

## 2. Chiral-Ring Structure from the Plethystic Logarithm

Positive coefficients in $\mathrm{PL}[\mathrm{HS}(t)]$ count minimal generators of the coordinate ring $\mathbb{C}[\mathcal{M}]$, whereas negative coefficients at lowest degree count first-order relations. Whether the series of $\mathrm{PL}[\mathrm{HS}(t)]$ terminates distinguishes three classes of moduli spaces ([arXiv:hep-th/0608050](https://arxiv.org/abs/hep-th/0608050)). On $\mathbb{C}^{2n}$, the chiral ring is free of relations, so $\mathrm{PL}[\mathrm{HS}(t)]$ reduces to a polynomial with positive coefficients. More generally, $\mathrm{PL}[\mathrm{HS}(t)]$ terminates at finite degree if and only if $\mathcal{M}$ is a complete intersection, meaning that the number of independent equations matches the codimension of $\mathcal{M}$ inside the affine space spanned by its generators. Whenever the defining equations satisfy linear syzygies among themselves, the Koszul resolution does not stop at first order and $\mathrm{PL}[\mathrm{HS}(t)]$ continues as an infinite alternating series.

### 2.1 Complete Intersections ($\mathbb{C}^2 / \mathbb{Z}_3$ and $T[\mathrm{SU}(3)]$)

Let us check two complete intersections first. On the Kleinian singularity $\mathbb{C}^2 / \mathbb{Z}_3$, realized as the Coulomb branch of $\mathrm{U}(1) - [\mathrm{U}(3)]$ with `double_charge=True`, we find $\mathrm{PL} = t^2 + 2t^3 - t^6$, corresponding to three generators ($u$ at $2\Delta = 2$ and $v_\pm$ at $2\Delta = 3$) subject to $v_+ v_- = u^3$ at $2\Delta = 6$. For $T[\mathrm{SU}(3)] = \mathrm{U}(1) - \mathrm{U}(2) - [\mathrm{U}(3)]$, the logarithm instead gives $\mathrm{PL} = 8t - t^2 - t^3$, isolating the eight generators of $\mathfrak{sl}_3$ modulo the Casimir constraints $\mathrm{Tr}(X^2) = 0$ and $\mathrm{Tr}(X^3) = 0$.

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

### 2.2 Non-Complete Intersections and Syzygies ($\overline{\mathcal{O}}_{\text{min}}(\mathfrak{sl}_3)$)

By contrast, the closure $\overline{\mathcal{O}}_{\text{min}}(\mathfrak{sl}_3)$ of the minimal nilpotent orbit on the Coulomb branch of $A_2^{(1)}$ has complex dimension $4$ and is not a complete intersection. Its eight generators at $\mathcal{O}(t)$ satisfy nine relations of the Joseph ideal at $\mathcal{O}(t^2)$, producing an alternating series of syzygies.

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

## 3. Multivariate Plethystic Series

### 3.1 Refined Plethystic Logarithms on $T[\mathrm{SU}(3)]$

Both [`pe`](../reference/hilbert_series.md#mqtools.pe) and [`pl`](../reference/hilbert_series.md#mqtools.pl) (together with `.pe()` and `.pl()` on [`SeriesResult`](../reference/series_result.md#mqtools.SeriesResult)) map every flavor or topological fugacity according to $z_i \mapsto z_i^k$. Let us compute the refined logarithm on $T[\mathrm{SU}(3)]$. We recover the adjoint character of $\mathfrak{su}(3)$ at $\mathcal{O}(t)$, while the coefficients at $\mathcal{O}(t^2)$ and $\mathcal{O}(t^3)$ both equal $-1$ since the two Casimir relations are flavor singlets.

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

### 3.2 Character-Degree Placement (`degree`)

When a flavor or gauge character $\chi(\mathbf{z})$ omits $t$, passing `degree=k` to [`pe`](../reference/hilbert_series.md#mqtools.pe) computes $\mathrm{PE}[\chi(\mathbf{z})\, t^k]$ up to the requested truncation order.

```python
import mqtools as mq

z = mq.symbols("z")
print("PE[(z + 1/z)*t^2] up to t^4:", mq.pe(z + 1 / z, degree=2, order=4))
```

```text
PE[(z + 1/z)*t^2] up to t^4: 1 + (z + 1/z)*t**2 + (z**2 + 1 + z**(-2))*t**4
```

---

## 4. Palindromic Rational Resummation

Since 3d $\mathcal{N}=4$ Coulomb and Higgs branches are symplectic singularities ([arXiv:math/9903070](https://arxiv.org/abs/math/9903070)) and hence Gorenstein cones, Stanley's theorem implies that every unrefined Hilbert series takes the rational form

$$
\mathrm{HS}(t) = \frac{P(t)}{\prod_{a} (1 - t^{d_a})} \, , \qquad t^{\deg P} P(t^{-1}) = P(t) \, , \tag{5}
$$

where the numerator $P(t)$ is palindromic and both the pole order at $t = 1$ and the degree difference $\sum_a d_a - \deg P$ match the complex dimension $\dim_{\mathbb{C}} \mathcal{M} = 2\dim_{\mathbb{H}} \mathcal{M}$.

### 4.1 Reconstructing Rational Series (`resum`)

Once the truncation order exceeds both degrees, `hs.resum()` (or [`resum_hilbert_series(hs)`](../reference/hilbert_series.md#mqtools.resum_hilbert_series)) extracts candidate weights $d_a$ from the positive terms of $\mathrm{PL}[\mathrm{HS}(t)]$ and solves a linear system for the palindromic numerator $P(t)$ in (5).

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

### 4.2 Taylor Expansion of Resummed Series (`expand`)

From the first six monopole shells on $A_2^{(1)}$, `resum()` recovers

$$
\mathrm{HS}_{\overline{\mathcal{O}}_{\text{min}}(\mathfrak{sl}_3)}(t) = \frac{1 + 4t + t^2}{(1 - t)^4} = \sum_{k=0}^{\infty} (k + 1)^3\, t^k \, , \tag{6}
$$

which `rat_min_a2.expand(order=10)` then expands to $\mathcal{O}(t^{10})$ without summing higher magnetic shells.

```python
import mqtools as mq

rat_min_a2 = mq.affine_dynkin_quiver("A2", k=1).coulomb_hs(order=6).resum()
extrapolated = rat_min_a2.expand(order=10)
print("Extrapolated to O(t^10):", extrapolated.to_list())
```

```text
Extrapolated to O(t^10): [1, 8, 27, 64, 125, 216, 343, 512, 729, 1000, 1331]
```
