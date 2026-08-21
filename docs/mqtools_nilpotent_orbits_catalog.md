# Module: `mqtools.nilpotent_orbits.catalog`

## Class `NilpotentOrbitCatalog`


Catalog of nilpotent orbits and their properties.

Provides methods to calculate dimensions of nilpotent orbits for classical 
and exceptional algebras, and to identify orbits from their Higgs Branch dimensions.


### `dim_so`

**Signature:** `dim_so(n: int, partition: List[int]) -> int`

Complex dimension of nilpotent orbit for so(N).

#### Example
```python
# Assumes `instance` is an object of type `NilpotentOrbitCatalog`
output = instance.dim_so(n=2, partition=[2, 1])
```
**Output:**
```
'Skipped because class instance could not be created.'
```

### `dim_su`

**Signature:** `dim_su(n: int, partition: List[int]) -> int`

Complex dimension of nilpotent orbit for su(N) given partition.

#### Example
```python
# Assumes `instance` is an object of type `NilpotentOrbitCatalog`
output = instance.dim_su(n=2, partition=[2, 1])
```
**Output:**
```
'Skipped because class instance could not be created.'
```

### `dim_usp`

**Signature:** `dim_usp(n_2: int, partition: List[int]) -> int`

Complex dimension of nilpotent orbit for usp(2N). n_2 is 2N.

#### Example
```python
# Assumes `instance` is an object of type `NilpotentOrbitCatalog`
output = instance.dim_usp(n_2=1, partition=[2, 1])
```
**Output:**
```
'Skipped because class instance could not be created.'
```

### `get_classical_partitions`

**Signature:** `get_classical_partitions(n: int) -> List[List[int]]`

Generates all integer partitions of n.

#### Example
```python
# Assumes `instance` is an object of type `NilpotentOrbitCatalog`
output = instance.get_classical_partitions(n=2)
```
**Output:**
```
'Skipped because class instance could not be created.'
```

### `get_exceptional_orbits`

**Signature:** `get_exceptional_orbits() -> Dict[str, Dict[str, int]]`


Returns a dictionary mapping exceptional algebra -> {Bala-Carter label: dimension}
Dimensions are complex dimensions.
(Only a partial list for F4, E6, E7, E8 based on common literature)


#### Example
```python
# Assumes `instance` is an object of type `NilpotentOrbitCatalog`
output = instance.get_exceptional_orbits()
```
**Output:**
```
'Skipped because class instance could not be created.'
```

### `identify_classical`

**Signature:** `identify_classical(algebra_type: str, n: int, target_dim: int) -> List[List[int]]`


Identifies classical nilpotent orbits by their dimension.

Args:
    algebra_type (str): The classical algebra family ('A', 'B', 'C', 'D').
    n (int): The parameter characterizing the rank/size.
        - For A: size is N+1 for su(N+1).
        - For B: size is 2N+1 for so(2N+1).
        - For C: size is 2N for usp(2N).
        - For D: size is 2N for so(2N).
    target_dim (int): The target complex dimension of the orbit.

Returns:
    List[List[int]]: A list of partitions corresponding to the matching orbits.


#### Example
```python
# Assumes `instance` is an object of type `NilpotentOrbitCatalog`
output = instance.identify_classical(algebra_type='A3', n=2, target_dim=1)
```
**Output:**
```
'Skipped because class instance could not be created.'
```

### `identify_exceptional`

**Signature:** `identify_exceptional(algebra: str, target_dim: int) -> List[str]`

#### Example
```python
# Assumes `instance` is an object of type `NilpotentOrbitCatalog`
output = instance.identify_exceptional(algebra='A3', target_dim=1)
```
**Output:**
```
'Skipped because class instance could not be created.'
```

### `identify_orbit`

**Signature:** `identify_orbit(algebra_str: str, target_dim: int) -> List[str]`


Main entry point for identifying nilpotent orbits.

Args:
    algebra_str (str): The algebra name (e.g., 'A2', 'B3', 'C4', 'D5', 'E6', 'F4').
    target_dim (int): The complex dimension of the orbit closure (often the Coulomb Branch dimension).

Returns:
    List[str]: A list of strings representing the candidate partitions or Bala-Carter labels.


#### Example
```python
# Assumes `instance` is an object of type `NilpotentOrbitCatalog`
output = instance.identify_orbit(algebra_str='A3', target_dim=1)
```
**Output:**
```
'Skipped because class instance could not be created.'
```

## Function `dual_partition`

**Signature:** `dual_partition(partition: List[int]) -> List[int]`

#### Example
```python
from mqtools.nilpotent_orbits.catalog import dual_partition
output = dual_partition(partition=[2, 1])
```
**Output:**
```
[2, 1]
```
