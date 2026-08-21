# Module: `mqtools.generation.t_rho_sigma`

## Function `TSO_even`

**Signature:** `TSO_even(rho: List[int], sig: Optional[List[int]] = None) -> mqtools.quiver.Quiver`


Generates the Quiver for the T^sigma_rho[SO(2N)] theory.

Args:
    rho (List[int]): Partition of 2N (even parts must have even multiplicity).
    sig (List[int], optional): Dual partition. Defaults to [1]*2N if None.
    
Returns:
    Quiver: The constructed orthosymplectic linear quiver.


#### Example
```python
from mqtools.generation.t_rho_sigma import TSO_even
output = TSO_even(rho=[2, 1], sig=None)
```
**Output:**
```
*Note: The automated mock generator could not provide the specific input required to execute this function (property 'N' of 'QuiverNode' object has no setter). It has been documented without execution output.*
```

## Function `TSO_odd`

**Signature:** `TSO_odd(rho: List[int], sig: Optional[List[int]] = None) -> mqtools.quiver.Quiver`


Generates the Quiver for the T^sigma_rho[SO(2N+1)] theory.

Args:
    rho (List[int]): Partition of 2N+1 (even parts must have even multiplicity).
    sig (List[int], optional): Partition of 2N. Defaults to [1]*2N if None.
    
Returns:
    Quiver: The constructed orthosymplectic linear quiver.


#### Example
```python
from mqtools.generation.t_rho_sigma import TSO_odd
output = TSO_odd(rho=[2, 1], sig=None)
```
**Output:**
```
*Note: The automated mock generator could not provide the specific input required to execute this function (property 'N' of 'QuiverNode' object has no setter). It has been documented without execution output.*
```

## Function `TSU`

**Signature:** `TSU(rho: List[int], sig: Optional[List[int]] = None) -> mqtools.quiver.Quiver`


Generates the Quiver for the T^sigma_rho[SU(N)] theory.

Args:
    rho (List[int]): Partition of N.
    sig (List[int], optional): Dual partition of N. Defaults to [1]*N if None.
    
Returns:
    Quiver: The constructed linear quiver for the T[SU(N)] family.


#### Example
```python
from mqtools.generation.t_rho_sigma import TSU
output = TSU(rho=[2, 1], sig=None)
```
**Output:**
```
<mqtools.quiver.Quiver object at 0x1085756d0>
```

## Function `TUSp`

**Signature:** `TUSp(rho: List[int], sig: Optional[List[int]] = None) -> mqtools.quiver.Quiver`


Generates the Quiver for the T^sigma_rho[USp(2N)] theory.

Args:
    rho (List[int]): Partition of 2N (odd parts must have even multiplicity).
    sig (List[int], optional): Dual partition. Defaults to [1]*2N if None.
    
Returns:
    Quiver: The constructed orthosymplectic linear quiver.


#### Example
```python
from mqtools.generation.t_rho_sigma import TUSp
output = TUSp(rho=[2, 1], sig=None)
```
**Output:**
```
*Note: The automated mock generator could not provide the specific input required to execute this function (property 'N' of 'QuiverNode' object has no setter). It has been documented without execution output.*
```

## Function `TUSp_prime`

**Signature:** `TUSp_prime(rho: List[int], sig: Optional[List[int]] = None) -> mqtools.quiver.Quiver`


Generates the Quiver for the T^sigma_rho[USp'(2N)] theory.

Args:
    rho (List[int]): Partition of 2N.
    sig (List[int], optional): Dual partition. Defaults to [1]*2N if None.
    
Returns:
    Quiver: The constructed orthosymplectic linear quiver.


#### Example
```python
from mqtools.generation.t_rho_sigma import TUSp_prime
output = TUSp_prime(rho=[2, 1], sig=None)
```
**Output:**
```
*Note: The automated mock generator could not provide the specific input required to execute this function (property 'N' of 'QuiverNode' object has no setter). It has been documented without execution output.*
```

## Function `dual_partition`

**Signature:** `dual_partition(partition: List[int]) -> List[int]`


Computes the dual (conjugate) partition (the transpose of the Young tableau).


#### Example
```python
from mqtools.generation.t_rho_sigma import dual_partition
output = dual_partition(partition=[2, 1])
```
**Output:**
```
[2, 1]
```

## Function `r_o_even`

**Signature:** `r_o_even(a: int) -> int`

#### Example
```python
from mqtools.generation.t_rho_sigma import r_o_even
output = r_o_even(a=1)
```
**Output:**
```
2
```

## Function `r_o_odd`

**Signature:** `r_o_odd(a: int) -> int`

#### Example
```python
from mqtools.generation.t_rho_sigma import r_o_odd
output = r_o_odd(a=1)
```
**Output:**
```
1
```

## Function `r_usp`

**Signature:** `r_usp(a: int) -> int`

#### Example
```python
from mqtools.generation.t_rho_sigma import r_usp
output = r_usp(a=1)
```
**Output:**
```
0
```

## Function `t_so_even_ranks`

**Signature:** `t_so_even_ranks(rho: List[int], sig: Optional[List[int]] = None) -> List[Tuple[Tuple[str, int], Tuple[str, int]]]`


Computes ranks for T^sigma_rho[SO(2N)].
Returns list of ((gauge_alg, gauge_N), (flavor_alg, flavor_N)).


#### Example
```python
from mqtools.generation.t_rho_sigma import t_so_even_ranks
output = t_so_even_ranks(rho=[2, 1], sig=None)
```
**Output:**
```
[(('USp', 0), ('SO', 3))]
```

## Function `t_so_odd_ranks`

**Signature:** `t_so_odd_ranks(rho: List[int], sig: Optional[List[int]] = None) -> List[Tuple[Tuple[str, int], Tuple[str, int]]]`


Computes ranks for T^sigma_rho[SO(2N+1)].


#### Example
```python
from mqtools.generation.t_rho_sigma import t_so_odd_ranks
output = t_so_odd_ranks(rho=[2, 1], sig=None)
```
**Output:**
```
[(('SO', 1), ('USp', 0)), (('USp', 2), ('SO', 2))]
```

## Function `t_su_ranks`

**Signature:** `t_su_ranks(rho: List[int], sig: Optional[List[int]] = None) -> List[Tuple[int, int]]`


Computes the gauge and flavor ranks for T^sigma_rho[SU(N)].


#### Example
```python
from mqtools.generation.t_rho_sigma import t_su_ranks
output = t_su_ranks(rho=[2, 1], sig=None)
```
**Output:**
```
[(1, 3)]
```

## Function `t_usp_prime_ranks`

**Signature:** `t_usp_prime_ranks(rho: List[int], sig: Optional[List[int]] = None) -> List[Tuple[Tuple[str, int], Tuple[str, int]]]`

#### Example
```python
from mqtools.generation.t_rho_sigma import t_usp_prime_ranks
output = t_usp_prime_ranks(rho=[2, 1], sig=None)
```
**Output:**
```
[(('SO', 3), ('USp', 3))]
```

## Function `t_usp_ranks`

**Signature:** `t_usp_ranks(rho: List[int], sig: Optional[List[int]] = None) -> List[Tuple[Tuple[str, int], Tuple[str, int]]]`


Computes ranks for T^sigma_rho[USp(2N)].


#### Example
```python
from mqtools.generation.t_rho_sigma import t_usp_ranks
output = t_usp_ranks(rho=[2, 1], sig=None)
```
**Output:**
```
[(('SO', 2), ('USp', 3))]
```
