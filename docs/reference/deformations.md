# API Reference: Quiver Subtractions, Deformations & Quotients

Exact API signatures and specifications for connected subquiver enumeration, Kraft--Procesi affine quiver subtraction, mass/Fayet--Iliopoulos (FI) deformations, and unitary, classical, and orthosymplectic hyperkähler quotient subtractions. See [Guide 12: Quiver Subtractions, FI Deformations & Quotients](../guides/12_quiver_subtractions.md) for usage patterns.

---

## 1. Subquiver Enumeration & Match Containers

<a id="mqtools.SubQuiver"></a>
<a id="mqtools.SubQuiverIterator"></a>
<a id="mqtools.subquivers"></a>
<a id="mqtools.SubtractionMatch"></a>
<a id="mqtools.SubtractionMatchList"></a>

```python
class mqtools.SubQuiver(
    quiver: Quiver,
    node_indices: list[int],
    graph: Graph | None = None,
    mapping: dict[int, int] | None = None,
) -> None

class mqtools.SubQuiverIterator(
    quiver: Quiver,
    min_nodes: int = 2,
    max_nodes: int | None = None,
)

mqtools.subquivers(
    quiver: Quiver | str,
    k: int | None = None,
    connected: bool = True,
    *,
    min_nodes: int = 1,
    max_nodes: int | None = None,
) -> list[SubQuiver]

class mqtools.SubtractionMatch(
    items: tuple | list,
    *,
    mode: str = "subtract",
    deformer: BaseDeformer | None = None,
    multiplicity: int | None = None,
    result: Quiver | None = None,
) -> SubtractionMatch

class mqtools.SubtractionMatchList(iterable=())
```

### Key Attributes & Methods

- **`SubQuiver`**: `.quiver`, `.node_indices`, `.mapping`, `.get_quiver(ranks=None)`.
- **`SubtractionMatch`**: `.transition` (slice or template name), `.multiplicity`, `.delta_cb`, `.delta_hb`, `.subquivers`, `.quiver`, `.apply()`, `.branches()`.
- **`SubtractionMatchList`**: `.transitions`, `.quivers`, `.delta_cb`, `.delta_hb`, `.filter(...)`, `.summary()`.

---

## 2. Deformer, Subtraction & Quotient Engine Classes

<a id="mqtools.BaseDeformer"></a>
<a id="mqtools.QuiverSubtraction"></a>
<a id="mqtools.QuiverDeformer"></a>
<a id="mqtools.BaseQuotientSubtraction"></a>
<a id="mqtools.UnitaryQuotientSubtraction"></a>
<a id="mqtools.ClassicalQuotientSubtraction"></a>
<a id="mqtools.OrthosymplecticQuotientSubtraction"></a>

```python
class mqtools.BaseDeformer(
    quiver: Quiver,
    rebalancing_mode: str = "unitary",
    *,
    warn: bool = True,
)

class mqtools.QuiverSubtraction(
    quiver: Quiver,
    rebalancing_mode: str = "unitary",
    *,
    warn: bool = True,
)

class mqtools.QuiverDeformer(
    quiver: Quiver,
    rebalancing_mode: str = "unitary",
    *,
    warn: bool = True,
)

class mqtools.BaseQuotientSubtraction(
    quiver: Quiver,
    rebalancing_mode: str = "unitary",
    *,
    warn: bool = True,
)

class mqtools.UnitaryQuotientSubtraction(
    quiver: Quiver,
    rebalancing_mode: str = "unitary",
    *,
    warn: bool = True,
)

class mqtools.ClassicalQuotientSubtraction(
    quiver: Quiver,
    target_graph_type: str | None = None,
    subtraction_type: str = "SO",
)

class mqtools.OrthosymplecticQuotientSubtraction(
    quiver: Quiver,
    rebalancing_mode: str = "unitary",
    *,
    warn: bool = True,
)
```

---

## 3. Top-Level Functional Dispatchers

<a id="mqtools.available_subtractions"></a>
<a id="mqtools.subtract_quiver"></a>
<a id="mqtools.available_deformations"></a>
<a id="mqtools.deform_quiver"></a>
<a id="mqtools.available_quotients"></a>
<a id="mqtools.quotient_subtract"></a>

```python
mqtools.available_subtractions(
    quiver: Quiver | str,
    rank_limit: int | None = None,
    algebra: str | list[str] | None = None,
    keep_connected: bool = False,
    *,
    templates: Any = None,
    include_kleinian: bool = False,
    allow_bad_quivers: bool = False,
) -> SubtractionMatchList

mqtools.subtract_quiver(
    quiver: Quiver | str,
    target: Any = None,
    rank_limit: int | None = None,
    algebra: str | list[str] | None = None,
    keep_connected: bool = False,
    *,
    template: Quiver | None = None,
    mapping: dict[int, int] | None = None,
    templates: Any = None,
    include_kleinian: bool = False,
    allow_bad_quivers: bool = False,
    warn: bool = True,
) -> Quiver | list[tuple[str, Quiver]]

mqtools.available_deformations(
    quiver: Quiver | str,
    multiplicity: int | None = None,
    rank_limit: int | None = None,
    algebra: str | list[str] | None = None,
    keep_connected: bool = False,
    include_affine: bool = True,
    check_hb: bool = True,
    *,
    templates: Any = None,
    fi_only: bool = False,
    freeze_rebalancing: bool = False,
    allow_bad_quivers: bool = False,
    allow_bad_leaves: bool = False,
    unit_ranks: bool | str = False,
) -> SubtractionMatchList

mqtools.deform_quiver(
    quiver: Quiver | str,
    target: Any = None,
    multiplicity: int | None = None,
    rank_limit: int | None = None,
    algebra: str | list[str] | None = None,
    keep_connected: bool = False,
    include_affine: bool = True,
    check_hb: bool = True,
    *,
    template: Quiver | None = None,
    mapping: dict[int, int] | None = None,
    templates: Any = None,
    fi_nodes: Sequence[int] | Mapping[int, int] | None = None,
    fi_only: bool = False,
    freeze_rebalancing: bool = False,
    allow_bad_quivers: bool = False,
    allow_bad_leaves: bool = False,
    unit_ranks: bool | str = False,
    return_all: bool = False,
    warn: bool = True,
) -> Quiver | list[Quiver] | None | list[tuple[str, int, Quiver]]

mqtools.available_quotients(
    quiver: Quiver | str,
    templates: Any = None,
    rank_limit: int = 10,
    keep_connected: bool = False,
    *,
    algebra: str | list[str] | None = None,
) -> SubtractionMatchList

mqtools.quotient_subtract(
    quiver: Quiver | str,
    templates: Any = None,
    rank_limit: int = 10,
    keep_connected: bool = False,
    *,
    target: Any = None,
    algebra: str | list[str] | None = None,
    mapping: dict[int, int] | None = None,
    return_all: bool = False,
    warn: bool = True,
) -> Quiver | list[Quiver] | list[tuple[str, Quiver]]
```
