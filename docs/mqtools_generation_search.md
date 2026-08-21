# Module: `mqtools.generation.search`

## Class `E7QuiverDatabase`


Specialized generator for E7-type star-shaped quivers.


### `__init__`

**Signature:** `__init__(self, N: int, min_hb: int = None, max_hb: int = None, min_cb: int = None, max_cb: int = None)`


Initialize the E7 Quiver Database for a central rank N.

E7 constraints:
- Exactly k = 3 tails.
- Tail 1: Partition length 1 (rho size 2).
- Tail 2: Partition length >= 3 (rho size >= 4).
- Tail 3: Partition length >= 3 (rho size >= 4).

Args:
    N (int): Rank of the central node.
    min_hb (int, optional): Minimum Higgs Branch dimension.
    max_hb (int, optional): Maximum Higgs Branch dimension.
    min_cb (int, optional): Minimum Coulomb Branch dimension.
    max_cb (int, optional): Maximum Coulomb Branch dimension.


#### Example
```python
instance = E7QuiverDatabase(N=2, min_hb=1, max_hb=1, min_cb=1, max_cb=1)
```
**Output:**
```
<mqtools.generation.search.E7QuiverDatabase object at 0x108319010>
```

### `count`

**Signature:** `count(self) -> int`

Returns the total number of Good quivers in this database.

#### Example
```python
# Assumes `instance` is an object of type `E7QuiverDatabase`
output = instance.count()
```
**Output:**
```
0
```

### `to_list`

**Signature:** `to_list(self) -> List[List[List[int]]]`

Materializes the database into a list of configurations.

#### Example
```python
# Assumes `instance` is an object of type `E7QuiverDatabase`
output = instance.to_list()
```
**Output:**
```
[]
```

## Class `E8QuiverDatabase`


Specialized generator for E8-type star-shaped quivers.


### `__init__`

**Signature:** `__init__(self, N: int, min_hb: int = None, max_hb: int = None, min_cb: int = None, max_cb: int = None)`


Initialize the E8 Quiver Database for a central rank N.

E8 constraints:
- Exactly k = 3 tails.
- Tail 1: Partition length 1 (rho size 2).
- Tail 2: Partition length 2 (rho size 3).
- Tail 3: Partition length >= 5 (rho size >= 6).

Args:
    N (int): Rank of the central node.
    min_hb (int, optional): Minimum Higgs Branch dimension.
    max_hb (int, optional): Maximum Higgs Branch dimension.
    min_cb (int, optional): Minimum Coulomb Branch dimension.
    max_cb (int, optional): Maximum Coulomb Branch dimension.


#### Example
```python
instance = E8QuiverDatabase(N=2, min_hb=1, max_hb=1, min_cb=1, max_cb=1)
```
**Output:**
```
<mqtools.generation.search.E8QuiverDatabase object at 0x108410440>
```

### `count`

**Signature:** `count(self) -> int`

Returns the total number of Good quivers in this database.

#### Example
```python
# Assumes `instance` is an object of type `E8QuiverDatabase`
output = instance.count()
```
**Output:**
```
0
```

### `to_list`

**Signature:** `to_list(self) -> List[List[List[int]]]`

Materializes the database into a list of configurations.

#### Example
```python
# Assumes `instance` is an object of type `E8QuiverDatabase`
output = instance.to_list()
```
**Output:**
```
[]
```

## Class `StarQuiverDatabase`


Generator for creating databases of star-shaped quivers.

A star-shaped quiver consists of a central U(N) gauge node with `k` 
T_rho(SU(N)) tails attached. This class generates configurations that satisfy 
given Coulomb Branch and Higgs Branch dimension constraints.


### `__init__`

**Signature:** `__init__(self, N: int, k: int, min_hb: int = None, max_hb: int = None, min_cb: int = None, max_cb: int = None)`


Initialize the database iterator for star-shaped quivers.

Args:
    N (int): Rank of the central node.
    k (int): Number of T[SU(N)] tails to attach.
    min_hb (int, optional): Minimum Higgs Branch dimension (inclusive).
    max_hb (int, optional): Maximum Higgs Branch dimension (inclusive).
    min_cb (int, optional): Minimum Coulomb Branch dimension (inclusive).
    max_cb (int, optional): Maximum Coulomb Branch dimension (inclusive).


#### Example
```python
instance = StarQuiverDatabase(N=2, k=1, min_hb=1, max_hb=1, min_cb=1, max_cb=1)
```
**Output:**
```
<mqtools.generation.search.StarQuiverDatabase object at 0x108319010>
```

### `count`

**Signature:** `count(self) -> int`

Returns the total number of Good quivers in this database.

#### Example
```python
# Assumes `instance` is an object of type `StarQuiverDatabase`
output = instance.count()
```
**Output:**
```
0
```

### `to_list`

**Signature:** `to_list(self) -> List[List[List[int]]]`

Materializes the database into a list of configurations.

#### Example
```python
# Assumes `instance` is an object of type `StarQuiverDatabase`
output = instance.to_list()
```
**Output:**
```
[]
```

## Function `get_partitions`

**Signature:** `get_partitions(n: int) -> List[List[int]]`


Generates all integer partitions of n.
Returns: List of partitions (each partition is a list of ints).


#### Example
```python
from mqtools.generation.search import get_partitions
output = get_partitions(n=2)
```
**Output:**
```
[[1, 1], [2]]
```
