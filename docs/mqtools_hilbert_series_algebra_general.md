# Module: `mqtools.hilbert_series.algebra.general`

## Function `casimir_degrees`

**Signature:** `casimir_degrees(algebra: str, n: int) -> list`

#### Example
```python
from mqtools.hilbert_series.algebra.general import casimir_degrees
output = casimir_degrees(algebra='A3', n=2)
```
**Output:**
```
[]
```

## Function `get_weights`

**Signature:** `get_weights(irrep)`


GetWeights[RepUN[n_Integer,type_String]]:=WeightsUN[n,type];
GetWeights[Irrep[U][q_]]:={{q}};
GetWeights[irrep_?IrrepQ]:=List@@@OrthogonalBasis[WeightSystem[irrep]];

In Python, irrep is described by a dict:
e.g. {"group": "U", "rank": 3, "type": "Fund"}
e.g. {"group": "U1", "charge": 2}


#### Example
```python
from mqtools.hilbert_series.algebra.general import get_weights
output = get_weights(irrep=None)
```
**Output:**
```
*Note: The automated mock generator could not provide the specific input required to execute this function ('NoneType' object has no attribute 'get'). It has been documented without execution output.*
```

## Function `get_weights_un`

**Signature:** `get_weights_un(n, rep_type)`


Mathematica mapping of UN weights.


#### Example
```python
from mqtools.hilbert_series.algebra.general import get_weights_un
output = get_weights_un(n=2, rep_type='fundamental')
```
**Output:**
```
*Note: The automated mock generator could not provide the specific input required to execute this function (Unknown U(N) representation type: fundamental). It has been documented without execution output.*
```

## Function `hyper_dim_product`

**Signature:** `hyper_dim_product(irreps, ms_lists)`


HyperDim[irreps_List,ms_List]:=Module[{weightLists},weightLists=GetWeights/@irreps;
Simplify[1/2*Total[Abs[Sum[#[[i]].ms[[i]],{i,1,Length[ms]}]]&/@Tuples[weightLists]]]];


#### Example
```python
from mqtools.hilbert_series.algebra.general import hyper_dim_product
output = hyper_dim_product(irreps=None, ms_lists=None)
```
**Output:**
```
*Note: The automated mock generator could not provide the specific input required to execute this function ('NoneType' object is not iterable). It has been documented without execution output.*
```

## Function `hyper_dim_single`

**Signature:** `hyper_dim_single(irrep, m_tuple)`


HyperDim[irrep_,m_List]:=Simplify[1/2*Total[Abs[#.m]&/@GetWeights[irrep]]];


#### Example
```python
from mqtools.hilbert_series.algebra.general import hyper_dim_single
output = hyper_dim_single(irrep=None, m_tuple=None)
```
**Output:**
```
*Note: The automated mock generator could not provide the specific input required to execute this function ('NoneType' object has no attribute 'get'). It has been documented without execution output.*
```

## Function `positive_roots_un`

**Signature:** `positive_roots_un(n)`


Returns positive roots of U(N) as list of tuples.
Mathematica: Flatten[Table[Normal[SparseArray[{{i}->1,{j}->-1},n]],{i,1,n-1},{j,i+1,n}],1]


#### Example
```python
from mqtools.hilbert_series.algebra.general import positive_roots_un
output = positive_roots_un(n=2)
```
**Output:**
```
[(1, -1)]
```

## Function `prefactor`

**Signature:** `prefactor(group, fluxes, t)`


Dispatcher assigning generic graph mappings over specific nodes
efficiently computing prefactors for U, A, B, C, D, E, F, G natively using
NetworkX components.


#### Example
```python
from mqtools.hilbert_series.algebra.general import prefactor
output = prefactor(group=None, fluxes=None, t=sympy.Symbol('t'))
```
**Output:**
```
*Note: The automated mock generator could not provide the specific input required to execute this function ('NoneType' object has no attribute 'upper'). It has been documented without execution output.*
```

## Function `prefactor_U`

**Signature:** `prefactor_U(fluxes, t)`


Backward-compatible wrapper mapping U(N) prefactor logic explicitly routing fluxes
evaluating differences mapping graph Casimir limits identically without complex
nested loops mapping algebraic bounds safely replacing old partitions.


#### Example
```python
from mqtools.hilbert_series.algebra.general import prefactor_U
output = prefactor_U(fluxes=None, t=sympy.Symbol('t'))
```
**Output:**
```
*Note: The automated mock generator could not provide the specific input required to execute this function (object of type 'NoneType' has no len()). It has been documented without execution output.*
```

## Function `prefactor_general`

**Signature:** `prefactor_general(group, fluxes, t)`

#### Example
```python
from mqtools.hilbert_series.algebra.general import prefactor_general
output = prefactor_general(group=None, fluxes=None, t=sympy.Symbol('t'))
```
**Output:**
```
*Note: The automated mock generator could not provide the specific input required to execute this function (object of type 'NoneType' has no len()). It has been documented without execution output.*
```

## Function `recognize_component`

**Signature:** `recognize_component(sub_adj) -> list`

#### Example
```python
from mqtools.hilbert_series.algebra.general import recognize_component
output = recognize_component(sub_adj=None)
```
**Output:**
```
*Note: The automated mock generator could not provide the specific input required to execute this function (object of type 'NoneType' has no len()). It has been documented without execution output.*
```

## Function `vector_dim`

**Signature:** `vector_dim(algebra_info, m_tuple)`


VectorDim[algebra_?LieAlgebraQ,m_List]:=Simplify[-Total[Abs[#.m]&/@(List@@@OrthogonalBasis[PositiveRoots[algebra]])]];
VectorDim[UN[n_Integer],m_List]:=Simplify[-Total[Abs[#.m]&/@PositiveRootsUN[n]]];
VectorDim[Algebra[U][1],m_List]:=0;

algebra_info: dict, e.g., {"group": "U", "rank": 3}
m_tuple: tuple of fluxes


#### Example
```python
from mqtools.hilbert_series.algebra.general import vector_dim
output = vector_dim(algebra_info=None, m_tuple=None)
```
**Output:**
```
*Note: The automated mock generator could not provide the specific input required to execute this function ('NoneType' object has no attribute 'get'). It has been documented without execution output.*
```
