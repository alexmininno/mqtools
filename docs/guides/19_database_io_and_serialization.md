# 19. Universal `.mqdb` Serialization & `QuiverDatabase` Workflows

This guide covers universal object serialization (`.mqdb`, `.json`, `.csv`, `.pkl`), multi-branch `Quiver.hs_kwargs` inheritance, and structured `QuiverDatabase` / `QuiverRecord` management in `mqtools`, corresponding to [`tutorials/19_database_io_and_serialization.py`](https://github.com/alexmininno/mqtools/blob/main/tutorials/19_database_io_and_serialization.py).

---

## 1. Universal `hs_kwargs` & the `.mqdb` Container Format

`mqtools` provides a native binary container format (`.mqdb`) and a JSON envelope format (`.json`) that serialize and reconstruct arbitrary `mqtools` objects without custom parsing scripts:

1. **Binary `.mqdb` Container (`b"MQDB\x01\n"`)**:
   - Begins with the 6-byte magic header `b"MQDB\x01\n"` followed by a gzip-compressed (level 6) UTF-8 JSON envelope recording `"format_version": "2.0"` and `"mqtools_version"`.
   - Achieves $5\times\text{--}12\times$ smaller file sizes than pretty-printed JSON while avoiding arbitrary code execution risks associated with Python `pickle` files.
2. **Universal `hs_kwargs` Inheritance Across Moduli Space Branches**:
   - Every [`Quiver`](../reference/core.md#mqtools.Quiver) (and [`CoreQuiver`](../reference/core.md#CoreQuiver)) carries a persistent `hs_kwargs` dictionary (`dict[str, Any]`) inherited by [`hilbert_series`](../reference/hilbert_series.md#mqtools.hilbert_series), [`hilbert_series_coulomb_branch`](../reference/hilbert_series.md#mqtools.hilbert_series_coulomb_branch), [`hilbert_series_coulomb_branch_wreathed`](../reference/hilbert_series.md#mqtools.hilbert_series_coulomb_branch_wreathed), [`hilbert_series_higgs_branch`](../reference/hilbert_series.md#mqtools.hilbert_series_higgs_branch), [`hilbert_series_higgs_branch_wreathed`](../reference/hilbert_series.md#mqtools.hilbert_series_higgs_branch_wreathed), `q.hilbert_series()`, `q.coulomb_hs()`, `q.higgs_hs()`, and `q.wreathed_hs()`.
   - Supported keys span all branches: `branch`, `refined`, `unrefine_nodes`, `fugacities`, `group`, `subgroup`, `generators`, `wreathed`, `max_flux`, `decoupling_node`, `double_charge`, `half_integer`, `ungauge_mode`, `lattice_constraints`, `discrete_gauging`, and `slansky`.
   - Explicit keyword arguments passed at call time (such as `refined=False`) override `quiver.hs_kwargs`.

```python
from pathlib import Path
import tempfile
import mqtools as mq

with tempfile.TemporaryDirectory() as tmp:
    tmp_dir = Path(tmp)

    # 1. Universal hs_kwargs inherited by both Coulomb and Higgs branches
    q_sqed = mq.Quiver(
        ["U(1)", "[U(2)]"],
        [(0, 1, 1)],
        hs_kwargs={"refined": True},
    )
    cb_ref, hb_ref = q_sqed.hilbert_series(branch="both", order=2)
    cb_unref = q_sqed.coulomb_hs(order=2, refined=False)

    print("Refined Coulomb HS:", cb_ref)
    print("Refined Higgs HS:  ", hb_ref)
    print("Unrefined override:", cb_unref)

    # 2. Wreathed hs_kwargs persisted across .mqdb save/load
    q_wr = mq.Quiver(
        ["U(1)", "[U(1)]", "[U(1)]"],
        [(0, 1, 1), (0, 2, 1)],
        hs_kwargs={"group": "S2"},
    )
    q_wr.save(tmp_dir / "q_wreathed.mqdb")
    q_wr_loaded = mq.load(tmp_dir / "q_wreathed.mqdb")
    print("Loaded hs_kwargs:  ", q_wr_loaded.hs_kwargs)
    print("Wreathed Higgs HS: ", q_wr_loaded.wreathed_hs(branch="higgs", order=3))
```

```text
Refined Coulomb HS: 1 + (z0 + 1 + 1/z0)*t + (z0**2 + z0 + 1 + 1/z0 + z0**(-2))*t**2
Refined Higgs HS:   1 + (yf1_1**2 + 1 + yf1_1**(-2))*t + (yf1_1**4 + yf1_1**2 + 1 + yf1_1**(-2) + yf1_1**(-4))*t**2
Unrefined override: 1 + 3*t + 5*t**2
Loaded hs_kwargs:   {'group': 'S2'}
Wreathed Higgs HS:  1 + t + 3*t**2 + 3*t**3
```

---

## 2. Exporting and Importing Arbitrary `mqtools` Objects

[`mqtools.save`](../reference/core.md#save--load) and [`mqtools.load`](../reference/core.md#save--load) (as well as `.save(path)` on primary result classes) encode and hydrate all `37` serializable `mqtools` object classes (`Quiver`, `CoreQuiver`, `SubQuiver`, `QuiverNode`, `EdgeList`, `SeriesResult`, `PolySeries`, `ResPoly`, `HasseDiagram`, `DeformerDiagram`, `DatabaseGraph`, `SubtractionMatch`, `SubtractionMatchList`, `SymmetryGroup`, `SubgroupList`, `RootSpace`, `HighestWeight`, `Representation`, `RepresentationList`, `RepSum`, `AlgebraMatch`, `NilpotentOrbit`, `NilpotentOrbitList`, `LieGroupCenter`, `GlobalLieGroup`, `KacAutomorphism`, `AffineDiagramHomomorphism`, `LiftingObstruction`, `DynkinDiagram`, `AffineDynkinQuivers`, `QuotientQuivers`, `ConnectedQuiverDatabase`, `StarQuiverDatabase`, `E7QuiverDatabase`, `E8QuiverDatabase`, `QuiverRecord`, and `QuiverDatabase`), along with `sympy.Matrix`, `sympy.Symbol`, `sympy.Expr`, `numpy.ndarray`, `tuple`, `set`, `frozenset`, and non-string-keyed dictionaries:

```python
import numpy as np
import sympy as sp

with tempfile.TemporaryDirectory() as tmp:
    tmp_dir = Path(tmp)

    q_tsu3 = mq.t_su(3)
    hs_ref = q_tsu3.coulomb_hs(order=2, refined=True)
    alg_match = mq.identify_algebra(hs_ref)
    hs_dec = hs_ref.decompose("A2", max_order=2)
    hd_tsu3 = mq.hasse_diagram(q_tsu3)

    rep_fund = mq.Representation("A2", [1, 0])
    rep_prod = rep_fund * rep_fund.conjugate
    orbits_a2 = mq.nilpotent_orbits("A2")
    glg_psu3 = mq.lie_group("PSU(3)")
    kac_a2 = mq.kac_automorphism("A2", [1, 1, 1])
    obst_psu3 = mq.lifting_obstruction(kac_a2, glg_psu3)
    conn_db = mq.connected_quiver_database(
        4, 2, 1, with_flavors=True, canonical_flavors=True
    )

    bundle = {
        "quiver": q_tsu3,
        "hs_decomposed": hs_dec,
        "algebra_match": alg_match,
        "hasse_diagram": hd_tsu3,
        "tensor_product": rep_prod,
        "nilpotent_orbits": orbits_a2,
        "global_group": glg_psu3,
        "kac_automorphism": kac_a2,
        "lifting_obstruction": obst_psu3,
        "connected_db": conn_db,
        "cartan_matrix": sp.Matrix(mq.RootSpace("A2").cartan_matrix.tolist()),
        "weights_array": np.array([[1, 0], [-1, 1], [0, -1]]),
    }

    mq.save(bundle, tmp_dir / "bundle.mqdb")
    loaded = mq.load(tmp_dir / "bundle.mqdb")
    for key, val in loaded.items():
        print(f"{key:<20s} -> {type(val).__name__}")
```

```text
quiver               -> Quiver
hs_decomposed        -> SeriesResult
algebra_match        -> AlgebraMatch
hasse_diagram        -> HasseDiagram
tensor_product       -> RepSum
nilpotent_orbits     -> NilpotentOrbitList
global_group         -> GlobalLieGroup
kac_automorphism     -> KacAutomorphism
lifting_obstruction  -> LiftingObstruction
connected_db         -> ConnectedQuiverDatabase
cartan_matrix        -> MutableDenseMatrix
weights_array        -> ndarray
```

---

## 3. Multi-Branch `QuiverRecord` & `QuiverDatabase` Workflows

[`QuiverRecord`](../reference/core.md#QuiverRecord) and [`QuiverDatabase`](../reference/core.md#QuiverDatabase) store quiver theories together with multi-branch algebraic invariants (`coulomb_hs`, `higgs_hs`, `wreathed_hs`, `hs_refined`, `pl`, `pl_refined`, `hwg`, `pl_hwg`, `hasse_diagram`, `algebra`, `manifest_algebra`) and citation metadata (`paper`, `arxiv`, `parameters`, `category`, `notes`). Databases can be filtered, deduplicated by isomorphism and `hs_kwargs`, and converted between `.mqdb`, `.json`, `.csv`, `.pkl`, and `pandas.DataFrame`:

```python
with tempfile.TemporaryDirectory() as tmp:
    tmp_dir = Path(tmp)

    db = mq.QuiverDatabase(
        metadata={"title": "3d N=4 Multi-Branch Reference Catalog"}
    )

    q_tsu3 = mq.t_su(3)
    db.add(
        q_tsu3,
        id="tsu3",
        label="T[SU(3)]",
        coulomb_hs=q_tsu3.coulomb_hs(order=3),
        higgs_hs=q_tsu3.higgs_hs(order=3),
        pl=mq.pl(q_tsu3.coulomb_hs(order=3), order=3),
        hasse_diagram=mq.hasse_diagram(q_tsu3),
        algebra="A2",
        manifest_algebra="A2",
        order=3,
        arxiv="1106.4030",
        category="nilpotent_orbit",
    )

    q_d4 = mq.affine_dynkin_quiver("D4")
    q_d4.hs_kwargs = {"group": "S3"}
    w_d4 = q_d4.wreathed_hs(order=3)
    db.add(
        q_d4,
        id="d4_aff_s3",
        label="D4^(1) / S3",
        hilbert_series=w_d4,
        wreathed_hs=w_d4,
        algebra="G2",
        order=3,
        arxiv="2007.0001",
        category="wreathed_affine",
    )

    q_os = mq.Quiver(
        ["SO(4)", "[USp(4)]"],
        [(0, 1, 1)],
        hs_kwargs={"half_integer": True},
    )
    with mq.mute_warnings():
        hs_os = q_os.coulomb_hs(order=2)
    db.add(
        q_os,
        id="so4_usp4",
        label="SO(4)-[USp(4)]",
        coulomb_hs=hs_os,
        order=2,
        arxiv="1309.2657",
        category="orthosymplectic",
    )

    print(db.summary())
    print("Recomputed T[SU(3)] Higgs HS:", db["tsu3"].compute_hs(order=2, branch="higgs"))
    print("Orthosymplectic filter count:", len(db.filter(algebra="SO")))

    db.save(tmp_dir / "catalog.mqdb")
    mq.convert_database(tmp_dir / "catalog.mqdb", tmp_dir / "catalog.json")
    mq.convert_database(tmp_dir / "catalog.json", tmp_dir / "catalog.csv")
```

```text
QuiverDatabase (3 records)
--------------------------------------------------------------------------------
   #  ID                                Label                       Order  Status
--------------------------------------------------------------------------------
   0  tsu3                              T[SU(3)]                        3  OK    
   1  d4_aff_s3                         D4^(1) / S3                     3  OK    
   2  so4_usp4                          SO(4)-[USp(4)]                  2  OK    
Recomputed T[SU(3)] Higgs HS: 1 + 8*t + 35*t**2
Orthosymplectic filter count: 1
```

---

## 4. Ingesting Batch Pipeline Schemas (`scripts/generate_*_db.py`)

`QuiverDatabase.from_dict` and `mqtools.load` recognize and hydrate record collections produced by batch generation pipelines (`scripts/generate_quiver_db.py`, `scripts/generate_{A,B,C,D}_star_wreathed_db.py`, and `scripts/generate_star_db.py`). When `scripts/generate_quiver_db.py` is run with `--refine` or `--refined_order` (allowing distinct `--unrefined_order` and `--refined_order` truncations alongside optional `--higgs` and `--flavors`), `QuiverRecord` hydrates both the Coulomb branch fields (`algebra`, `manifest_algebra`, `hs_refined`, `pl_refined`, `hwg`, `pl_hwg`) and the Higgs branch fields (`algebra_higgs`, `manifest_algebra_higgs`, `hs_higgs_refined`, `pl_higgs_refined`, `hwg_higgs`, `pl_hwg_higgs` in `record.metadata`):

```python
raw_quiver_db_list = [
    {
        "ranks": [[1, False], [3, True]],
        "adjacency_matrix": [[0, 1], [1, 0]],
        "classification": "Good",
        "dimCB": 1,
        "dimHB": 2,
        "HS_coulomb": [1, 0, 1, 2, 1],
        "HS_higgs": [1, 0, 8, 0, 27],
        "PL_coulomb": [0, 0, 1, 2, 0],
        "PL_higgs": [0, 0, 8, 0, -9],
        "algebra": "U1",
        "manifest_algebra": "U1",
        "hs_refined": "1 + t**2 + (z0 + 1/z0)*t**3 + t**4",
        "pl_refined": "t**2 + (z0 + 1/z0)*t**3",
        "hwg": "1 + t**2 + (q1 + 1/q1)*t**3 + t**4",
        "pl_hwg": "t**2 + (q1 + 1/q1)*t**3",
        "algebra_higgs": "A2",
        "manifest_algebra_higgs": "A2",
        "hwg_higgs": "1 + m1_1*m1_2*t**2 + m1_1**2*m1_2**2*t**4",
    }
]
db_gen1 = mq.QuiverDatabase.from_dict(raw_quiver_db_list)
rec0 = db_gen1[0]
print("Ingested generate_quiver_db entry:", rec0.quiver)
print("  Coulomb HS:", rec0.coulomb_hs, "| CB algebra:", rec0.algebra, "| CB HWG:", rec0.hwg)
print("  Higgs HS:  ", rec0.higgs_hs, "| HB algebra:", rec0.metadata["algebra_higgs"], "| HB HWG:", rec0.metadata["hwg_higgs"])

raw_star_wreathed_list = [
    {
        "partitions": [[1, 1], [1, 1], [1, 1]],
        "wreathing_group_order": 2,
        "wreathing_group": [[[1, 2]]],
        "dim_CB": 2,
        "dim_HB": 1,
        "hs": "1 + 4*t**2 + 15*t**4",
        "pl": "4*t**2 + 5*t**4",
        "algebra": "A1 + A1",
    }
]
db_gen2 = mq.QuiverDatabase.from_dict(raw_star_wreathed_list)
print("Ingested star wreathed entry:", db_gen2[0].quiver)
print("  Bound hs_kwargs:", db_gen2[0].quiver.hs_kwargs)
```

```text
Ingested generate_quiver_db entry: (1) - [U(3)]
dim_CB = 1 | dim_HB = 2 | balance = Good (excess: {0:1})
  Coulomb HS: 1 + t + 2*t**(3/2) + t**2 | CB algebra: U1 | CB HWG: 1 + t**2 + (q1 + 1/q1)*t**3 + t**4
  Higgs HS:   1 + 8*t + 27*t**2 | HB algebra: A2 | HB HWG: 1 + m1_1*m1_2*t**2 + m1_1**2*m1_2**2*t**4
Ingested star wreathed entry: 0:U(2) - 1:U(1), 0:U(2) - 2:U(1), 0:U(2) - 3:U(1)
dim_CB = 4 | dim_HB = 0 | balance = Ugly (excess: {0:-1, 1:0, 2:0, 3:0})
  Bound hs_kwargs: {'branch': 'wreathed_coulomb', 'wreathed': True, 'group': [[[1, 2]]], 'double_charge': True}
```
