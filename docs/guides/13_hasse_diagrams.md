# 13. Hasse Diagrams, Spines & Visualization

Recursive quiver subtraction and mass/FI deformation stratify $3\text{d}\ \mathcal{N}=4$ moduli spaces into directed acyclic graphs (DAGs) of symplectic leaves and RG flows:

- [`HasseDiagram`](../reference/diagrams.md#mqtools.HasseDiagram) (constructed via [`mqtools.hasse_diagram`](../reference/diagrams.md#mqtools.hasse_diagram) or `q.hasse_diagram()`): Recursively subtracts minimal affine/Kleinian slices (solid edges) and optional hyper-Kähler quotient templates (dashed edges via `quotients=...`) down to minimal leaf theories.
- [`DeformerDiagram`](../reference/diagrams.md#mqtools.DeformerDiagram) (constructed via [`mqtools.deformation_diagram`](../reference/diagrams.md#mqtools.deformation_diagram) or [`mqtools.deformer_diagram`](../reference/diagrams.md#mqtools.deformer_diagram)): Recursively applies admissible finite/affine mass and FI deformations while enforcing $\Delta \dim_{\mathbb{H}} \mathcal{M}_H = 0$ (unless `check_hb=False`).

---

## 1. Building Coulomb Branch Hasse Diagrams

Calling [`mqtools.hasse_diagram`](../reference/diagrams.md#mqtools.hasse_diagram) on $T[\mathrm{SU}(4)]$ stratifies its 6-quaternionic-dimensional Coulomb branch $\mathcal{N}_{\mathfrak{sl}_4}$ into five symplectic leaves `Q0` through `Q4` connected by elementary slice transitions:

```python
import mqtools

hd = mqtools.hasse_diagram(mqtools.t_su(4))
print(f"Hasse diagram theories: {len(hd)}, transitions: {len(hd.edges)}")
for tid, q_th in hd.theories.items():
    q_str = str(q_th).splitlines()[0]
    print(f"  Q{tid}: dim_CB={q_th.dim_cb}, quiver={q_str}")
for u, v, edata in hd.edges:
    slices = ", ".join(edata["types"])
    st = edata["style"]
    print(f"  Q{u} -> Q{v}: slice={slices} ({st})")
```

```text
Hasse diagram theories: 5, transitions: 4
  Q0: dim_CB=6, quiver=(1) - (2) - (3) =4= (1)
  Q1: dim_CB=5, quiver=0:U(1) - 1:U(2), 1:U(2) - 2:U(2), 1:U(2) - 3:U(1), 2:U(2) = 3:U(1)
  Q2: dim_CB=4, quiver=0:U(1) - 1:U(2), 1:U(2) - 2:U(1), 1:U(2) = 3:U(1)
  Q3: dim_CB=3, quiver=0:U(1) - 1:U(1), 0:U(1) - 3:U(1), 1:U(1) - 2:U(1), 2:U(1) - 3:U(1)
  Q4: dim_CB=0, quiver=(1)
  Q0 -> Q1: slice=A3 (solid)
  Q1 -> Q2: slice=A1^(1) (solid)
  Q2 -> Q3: slice=A1^(1) (solid)
  Q3 -> Q4: slice=A3^(1) (solid)
```

![Coulomb Branch Hasse Diagram of T[SU(3)]](../assets/images/hasse_and_deformation_diagrams.png)

---

## 2. Maximal Spines, Orbit Identification & Deformation Diagrams

[`HasseDiagram`](../reference/diagrams.md#mqtools.HasseDiagram) provides `.get_spines()` to extract maximal chains of slice transitions from the root quiver `Q0` to minimal sinks, and `.identify_nilpotent_orbit(algebra)` to match the complex Coulomb branch dimension $2\dim_{\mathbb{H}}\mathcal{M}_C(Q)$ against nilpotent orbits of a target Lie algebra (note that `.identify_nilpotent_orbit` compares only total Coulomb branch dimension against `NilpotentOrbitCatalog` without verifying Hasse graph isomorphism or slice sequences, emitting an `MqtoolsWarning` when equidimensional orbits match). For mass and FI deformations, [`mqtools.deformation_diagram`](../reference/diagrams.md#mqtools.deformation_diagram) builds the full [`DeformerDiagram`](../reference/diagrams.md#mqtools.DeformerDiagram) DAG:

```python
e6_k2 = mqtools.affine_dynkin_quiver("E6", k=2)
spines = hd.get_spines()
for name, seq in spines.items():
    print(f"  {name}: {seq}")
orbs = hd.identify_nilpotent_orbit("A3")
print(f"Matched A3 nilpotent orbits: {[o.label for o in orbs]}")

dd_e6 = mqtools.deformation_diagram(e6_k2)
print(f"E6^(1) k=2 DeformationDiagram: theories={len(dd_e6)}, transitions={len(dd_e6.edges)}")
```

```text
  Main KP Branch: ['A3', 'A1^(1)', 'A1^(1)', 'A3^(1)']
Matched A3 nilpotent orbits: ['[4]']
E6^(1) k=2 DeformationDiagram: theories=16, transitions=40
```

---

## 3. Quotient-Enriched Hasse Diagrams & Spine Visualization

Passing `quotients=...` to [`mqtools.hasse_diagram`](../reference/diagrams.md#mqtools.hasse_diagram) augments Kraft–Procesi stratifications with dashed hyper-Kähler quotient branches (`style="dashed"`). Both [`HasseDiagram`](../reference/diagrams.md#mqtools.HasseDiagram) and [`DeformerDiagram`](../reference/diagrams.md#mqtools.DeformerDiagram) expose `.plot(...)`, `.plot_theory_gallery(...)`, `.plot_spines(...)`, and [`mqtools.interactive_spine_plot`](../reference/diagrams.md#mqtools.interactive_spine_plot) for side-by-side comparison of KP trunks and quotient cascades:

```python
hd_e6_q = mqtools.hasse_diagram(
    mqtools.affine_dynkin_quiver("E6"),
    quotients="SU(2)",
)
print(f"E6^(1) + SU(2) quotient HasseDiagram: theories={len(hd_e6_q)}, edges={len(hd_e6_q.edges)}")
for u, v, edata in hd_e6_q.edges:
    slices = ", ".join(edata["types"])
    st = edata["style"]
    print(f"  Q{u} -> Q{v}: slices={slices} ({st})")
```

```text
E6^(1) + SU(2) quotient HasseDiagram: theories=4, edges=4
  Q0 -> Q1: slices=E6^(1) (solid)
  Q0 -> Q2: slices=SU(2) (dashed)
  Q2 -> Q3: slices=A3^(1) (solid)
  Q3 -> Q1: slices=A5^(1) (solid)
```
