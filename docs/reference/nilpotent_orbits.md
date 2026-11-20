# API Reference: Nilpotent Orbits & $T_\rho^\sigma[G]$

Exact API signatures and mathematical specifications for classical and Bala--Carter exceptional nilpotent orbits, partition combinatorics, Spaltenstein duality, and $T_\rho^\sigma[G]$ linear quiver gauge theories. See [Guide 11: Nilpotent Orbits & $T_\rho^\sigma[G]$ Theories](../guides/11_nilpotent_orbits.md) for worked examples.

---

## 1. Nilpotent Orbit Classes & Catalogs

<a id="mqtools.NilpotentOrbit"></a>
<a id="mqtools.NilpotentOrbitList"></a>
<a id="mqtools.NilpotentOrbitCatalog"></a>
<a id="mqtools.EXCEPTIONAL_ORBITS"></a>
<a id="mqtools.nilpotent_orbits"></a>
<a id="mqtools.get_nilpotent_orbit"></a>
<a id="mqtools.identify_nilpotent_orbit"></a>
<a id="mqtools.identify_classical"></a>
<a id="mqtools.classical_partition_to_weighted_dynkin"></a>
<a id="mqtools.dim_su"></a>
<a id="mqtools.dim_so"></a>
<a id="mqtools.dim_usp"></a>

```python
class mqtools.NilpotentOrbit(
    algebra: str,
    label: str,
    dim: int,
    weighted_dynkin: list[int],
    centralizer: str = "-",
    partition: list[int] | None = None,
    spinor: str | None = None,
)

class mqtools.NilpotentOrbitList(
    orbits: list[NilpotentOrbit] | None = None,
    algebra: str = "",
)

class mqtools.NilpotentOrbitCatalog()

mqtools.nilpotent_orbits(algebra: str | RootSpace) -> NilpotentOrbitList

mqtools.get_nilpotent_orbit(
    algebra: str | RootSpace,
    label_or_partition: str | list[int] | tuple[int, ...] | NilpotentOrbit,
    *,
    spinor: str | int | None = None,
) -> NilpotentOrbit

mqtools.identify_nilpotent_orbit(
    algebra: str | RootSpace,
    target_dim: int,
    *,
    n: int | None = None,
) -> NilpotentOrbitList

mqtools.identify_classical(
    algebra: str,
    n_or_target_dim: int,
    target_dim: int | None = None,
) -> NilpotentOrbitList

mqtools.classical_partition_to_weighted_dynkin(
    algebra: str,
    partition: list[int] | tuple[int, ...],
    slansky: bool = False,
    spinor: str | int = "I",
) -> list[int]

mqtools.dim_su(
    n_or_partition: int | list[int] | tuple[int, ...],
    partition: list[int] | tuple[int, ...] | None = None,
) -> int

mqtools.dim_so(
    n_or_partition: int | list[int] | tuple[int, ...],
    partition: list[int] | tuple[int, ...] | None = None,
) -> int

mqtools.dim_usp(
    n_or_partition: int | list[int] | tuple[int, ...],
    partition: list[int] | tuple[int, ...] | None = None,
) -> int
```

### Key Properties & Methods on `NilpotentOrbit` and `NilpotentOrbitList`

- **`NilpotentOrbit`**:
  - `.algebra`, `.label`, `.dim` ($\dim_{\mathbb{C}}\mathcal{O}$), `.quaternionic_dim` ($\dim_{\mathbb{H}}\overline{\mathcal{O}} = \frac{1}{2}\dim_{\mathbb{C}}\mathcal{O}$), `.weighted_dynkin`, `.centralizer`, `.centralizer_dim`, `.partition`, `.spinor`, `.is_even`, `.is_special`.
  - `.weighted_dynkin_diagram(slansky=False)`: Returns the weighted Dynkin diagram in Bourbaki or Slansky ordering.
  - `.sl2_projection_matrix()`, `.branch_sl2_irrep(w)`, `.branch_sl2_adjoint()`, `.dim_from_branching(slansky=False)`: Jacobson--Morozov $\mathfrak{sl}(2)$-triple embedding and branching.
  - `.spaltenstein_dual()`: Returns the Spaltenstein dual `NilpotentOrbit` in $\mathfrak{g}^\vee$.
  - `.dominates(other: NilpotentOrbit) -> bool`: Returns `True` if $\mathcal{O}_{\text{other}} \subset \overline{\mathcal{O}}_{\text{self}}$ in the nilpotent orbit closure order (including $D_{2m}$ very-even spinor parity and exceptional $G_2, F_4, E_6, E_7, E_8$ Lawther--Spaltenstein closure posets).
- **`NilpotentOrbitCatalog`**:
  - `.closure_hasse_diagram(algebra, *, root_orbit=None, min_dim=0) -> nx.DiGraph`: Constructs the transitive-reduced nilpotent orbit closure Hasse diagram for `algebra` (optionally restricted to $[\text{min\_dim}, \overline{\mathcal{O}}_{\text{root}}]$, and annotating every $A_r$ covering edge with its exact Kraft--Procesi `slice` label).
- **`NilpotentOrbitList`**:
  - `.labels`, `.zero`, `.minimal`, `.subregular`, `.principal`, indexing by integer, Bala--Carter label (`orbs["2A2"]`), or partition (`orbs[[2, 1, 1]]`).
- **`EXCEPTIONAL_ORBITS`**:
  - Dictionary mapping `"G2"`, `"F4"`, `"E6"`, `"E7"`, `"E8"` to their complete Bala--Carter nilpotent orbit tables.

---

## 2. Classical Partitions, Collapse & Spaltenstein Duality

<a id="mqtools.get_partitions"></a>
<a id="mqtools.is_partition"></a>
<a id="mqtools.dual_partition"></a>
<a id="mqtools.dominates_partition"></a>
<a id="mqtools.collapse_partition"></a>
<a id="mqtools.spaltenstein_dual"></a>
<a id="mqtools.r_o_even"></a>
<a id="mqtools.r_o_odd"></a>
<a id="mqtools.r_usp"></a>

```python
mqtools.get_partitions(n: int | str, algebra: str = "A") -> list[list[int]]

mqtools.is_partition(
    partition: list[int],
    algebra: str = "A",
    n: int | None = None,
    dual: bool = False,
) -> bool

mqtools.dual_partition(partition: list[int]) -> list[int]

mqtools.dominates_partition(
    partition_a: list[int] | tuple[int, ...],
    partition_b: list[int] | tuple[int, ...],
    *,
    strict: bool = False,
) -> bool

mqtools.collapse_partition(
    partition: list[int],
    algebra: str = "A",
) -> list[int]

mqtools.spaltenstein_dual(
    partition: list[int] | tuple[int, ...],
    algebra: str = "A",
) -> list[int]

mqtools.r_o_even(a: int) -> int

mqtools.r_o_odd(a: int) -> int

mqtools.r_usp(a: int) -> int
```

- `get_partitions(n, algebra)` enumerates all valid partitions of `n` (or algebra string such as `"B3"`) obeying the $A/B/C/D$ parity multiplicity constraints.
- `collapse_partition(partition, algebra)` performs the $B/C/D$-collapse to the largest dominated admissible partition.
- `spaltenstein_dual(partition, algebra)` computes the Barbasch--Vogan--Spaltenstein dual partition in the Langlands dual algebra.
- `r_o_even`, `r_o_odd`, and `r_usp` implement the exact floor/ceiling rank-rounding maps for orthosymplectic $T_\rho^\sigma[G]$ nodes.

---

## 3. $T_\rho^\sigma[G]$ Linear Quiver Builders

<a id="mqtools.t_rho_sigma"></a>
<a id="mqtools.t_su"></a>
<a id="mqtools.t_so_even"></a>
<a id="mqtools.t_so_odd"></a>
<a id="mqtools.t_usp"></a>
<a id="mqtools.t_usp_prime"></a>

```python
mqtools.t_rho_sigma(
    rho: list[int] | tuple[int, ...] | int | None = None,
    sigma: list[int] | tuple[int, ...] | None = None,
    algebra: str = "SU",
    n: int | None = None,
    framed: bool = True,
    *,
    ortho_global_form: OrthoGlobalFormSpec = None,
    flavor_global_form: OrthoGlobalFormSpec = None,
) -> Quiver

mqtools.t_su(
    rho: list[int] | tuple[int, ...] | int,
    sigma: list[int] | tuple[int, ...] | None = None,
    _sigma: list[int] | tuple[int, ...] | None = None,
    *,
    n: int | None = None,
) -> Quiver

mqtools.t_so_even(
    rho: list[int] | tuple[int, ...] | int,
    sigma: list[int] | tuple[int, ...] | None = None,
    _sigma: list[int] | tuple[int, ...] | None = None,
    *,
    n: int | None = None,
    ortho_global_form: OrthoGlobalFormSpec = None,
    flavor_global_form: OrthoGlobalFormSpec = None,
) -> Quiver

mqtools.t_so_odd(
    rho: list[int] | tuple[int, ...] | int,
    sigma: list[int] | tuple[int, ...] | None = None,
    _sigma: list[int] | tuple[int, ...] | None = None,
    *,
    n: int | None = None,
    ortho_global_form: OrthoGlobalFormSpec = None,
    flavor_global_form: OrthoGlobalFormSpec = None,
) -> Quiver

mqtools.t_usp(
    rho: list[int] | tuple[int, ...] | int,
    sigma: list[int] | tuple[int, ...] | None = None,
    _sigma: list[int] | tuple[int, ...] | None = None,
    *,
    n: int | None = None,
    ortho_global_form: OrthoGlobalFormSpec = None,
    flavor_global_form: OrthoGlobalFormSpec = None,
) -> Quiver

mqtools.t_usp_prime(
    rho: list[int] | tuple[int, ...] | int,
    sigma: list[int] | tuple[int, ...] | None = None,
    _sigma: list[int] | tuple[int, ...] | None = None,
    *,
    n: int | None = None,
    ortho_global_form: OrthoGlobalFormSpec = None,
    flavor_global_form: OrthoGlobalFormSpec = None,
) -> Quiver
```

For orthosymplectic families ($\mathrm{SO}(2N)$, $\mathrm{SO}(2N+1)$, $\mathrm{USp}(2N)$, and $\mathrm{USp}'(2N)$), `ortho_global_form` selects the global Lie group form on emitted orthogonal gauge nodes (`None` or `"SO"` by default for Variant (II); `"O+"` for Variant (I) whose Higgs branch realizes $\overline{\mathcal{O}}_{\rho^\vee} \cap \mathcal{S}_\sigma$; parity filters `"odd_O+"` / `"even_O+"`; or a tail-to-head sequence/mapping over orthogonal gauge nodes), while `flavor_global_form` configures orthogonal flavor nodes.
