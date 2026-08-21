# Module: `mqtools.analysis`

## Function `compute_connection`

**Signature:** `compute_connection(quiver: mqtools.core.Quiver) -> int`


Assigns string cluster IDs to all connected components of the quiver graph.

Nodes within the same connected component receive the same cluster ID.
The `cluster` attribute of each node is updated in place.

Args:
    quiver (Quiver): The quiver object.

Returns:
    int: The total number of connected components.


#### Example
```python
from mqtools.analysis import compute_connection
output = compute_connection(quiver=Quiver(node_list=[1,1,1,1,1], edges_list=[(0,1), (1,2), (2,3), (3,4), (4,0)]))
```
**Output:**
```
1
```

## Function `find_all_subgroups`

**Signature:** `find_all_subgroups(group_cycles: List[List[Tuple[int, ...]]], nodes: List[int]) -> List[List[List[Tuple[int, ...]]]]`


Computes all possible subgroups of a given symmetry group.

Given the full symmetry group (as a list of disjoint cycle tuples), this
function computes and returns all closed subgroups by finding the closure
of all combinations of cyclic subgroups.

Args:
    group_cycles (List[List[Tuple[int, ...]]]): The full group elements in cycle notation.
    nodes (List[int]): The list of node identifiers.

Returns:
    List[List[List[Tuple[int, ...]]]]: A list of subgroups, sorted by their order (size).


#### Example
```python
from mqtools.analysis import find_all_subgroups
output = find_all_subgroups(group_cycles=None, nodes=None)
```
**Output:**
```
*Note: The automated mock generator could not provide the specific input required to execute this function (object of type 'NoneType' has no len()). It has been documented without execution output.*
```

## Function `find_center_node`

**Signature:** `find_center_node(quiver: mqtools.core.Quiver) -> Optional[int]`


Identifies the central node of a star-shaped quiver.

Criteria for central node:
    1. A node with degree >= 3.
    2. If multiple nodes have degree >= 3, returns None (not a simple star).
    3. If the graph is linear (maximum degree <= 2), returns the node with the maximum rank.
       In case of a tie in rank, degree is used as a secondary tie-breaker.

Args:
    quiver (Quiver): The quiver object.

Returns:
    Optional[int]: The index of the center node, or None if the quiver does not meet the criteria.


#### Example
```python
from mqtools.analysis import find_center_node
output = find_center_node(quiver=Quiver(node_list=[2, 1, 1, 1, 1], edges_list=[(0,1), (0,2), (0,3), (0,4)]))
```
**Output:**
```
0
```

## Function `generate_subgroup`

**Signature:** `generate_subgroup(generators: List[List[Tuple[int, ...]]], nodes: List[int]) -> List[List[Tuple[int, ...]]]`


Generates the closed subgroup from a list of permutation generators.

This function iteratively applies group composition starting from the identity
permutation to find the complete subgroup closure.

Args:
    generators (List[List[Tuple[int, ...]]]): A list of generators, where each is a list of disjoint cycle tuples.
    nodes (List[int]): The list of node identifiers being permuted.

Returns:
    List[List[Tuple[int, ...]]]: The generated subgroup, formatted as disjoint cycle tuples.


#### Example
```python
from mqtools.analysis import generate_subgroup
output = generate_subgroup(generators=None, nodes=None)
```
**Output:**
```
*Note: The automated mock generator could not provide the specific input required to execute this function (object of type 'NoneType' has no len()). It has been documented without execution output.*
```

## Function `get_generating_partitions`

**Signature:** `get_generating_partitions(quiver: mqtools.core.Quiver) -> List[List[int]]`


Recovers the partitions rho that generate the tails (legs) of the quiver.

A partition is generated for each leg starting from the central node and 
moving outward, tracking the differences in rank.

Args:
    quiver (Quiver): The star-shaped quiver.

Returns:
    List[List[int]]: A list of partitions, where each partition represents a leg.


#### Example
```python
from mqtools.analysis import get_generating_partitions
output = get_generating_partitions(quiver=Quiver(node_list=[3, 2, 1, 2, 1, 2, 1], edges_list=[(0,1), (1,2), (0,3), (3,4), (0,5), (5,6)]))
```
**Output:**
```
[[1, 1, 1], [1, 1, 1], [1, 1, 1]]
```

## Function `get_legs_lengths`

**Signature:** `get_legs_lengths(quiver: mqtools.core.Quiver) -> List[int]`


Computes the lengths of the legs (branches) connected to the central node.

This function isolates the central node and counts the number of nodes in 
each resulting connected component.

Args:
    quiver (Quiver): The star-shaped quiver object.

Returns:
    List[int]: A sorted list of leg lengths in ascending order.


#### Example
```python
from mqtools.analysis import get_legs_lengths
output = get_legs_lengths(quiver=Quiver(node_list=[1, QuiverNode(4, is_flavor=True)], edges_list=[(0, 1)]))
```
**Output:**
```
[1]
```

## Function `get_symmetries`

**Signature:** `get_symmetries(quiver: mqtools.core.Quiver) -> List[List[Tuple[int, ...]]]`


Computes the structural automorphism group of the quiver.

The group is returned as a list of permutations, where each permutation
is represented by its disjoint cycle tuples. Nodes are matched based on
rank, algebra, and flavor status, while edges are matched by weight.

Args:
    quiver (Quiver): The quiver object.

Returns:
    List[List[Tuple[int, ...]]]: The automorphism group elements.


#### Example
```python
from mqtools.analysis import get_symmetries
output = get_symmetries(quiver=Quiver(node_list=[QuiverNode(1, algebra='SO'), QuiverNode(1, algebra='USp'), QuiverNode(2, is_flavor=True, algebra='SO')], edges_list=[(0, 1), (1, 2)]))
```
**Output:**
```
[[]]
```

## Function `is_e_shaped`

**Signature:** `is_e_shaped(quiver: mqtools.core.Quiver, series: str) -> bool`


Checks if the star-shaped quiver matches the leg-length structure of an E-series Dynkin diagram.

Args:
    quiver (Quiver): The star-shaped quiver.
    series (str): The E-series type to check against ("E6", "E7", or "E8").

Returns:
    bool: True if the leg lengths match the requested series, False otherwise.


#### Example
```python
from mqtools.analysis import is_e_shaped
output = is_e_shaped(quiver=Quiver(node_list=[QuiverNode(1), QuiverNode(2), QuiverNode(3), QuiverNode(2), QuiverNode(1), QuiverNode(2)], edges_list=[(0,1), (1,2), (2,3), (3,4), (2,5)]), series='E6')
```
**Output:**
```
True
```

## Function `is_scaled_affine`

**Signature:** `is_scaled_affine(quiver: mqtools.core.Quiver) -> bool`


Checks if the quiver is a non-trivially scaled version of *any* affine
Dynkin diagram (An, Bn, Cn, Dn, E6, E7, E8, F4, G2).

Strategy:
    1. Compute the Greatest Common Divisor (GCD) of all node ranks. If GCD <= 1, it is not scaled.
    2. Divide every rank by the GCD to obtain the normalised quiver.
    3. Check whether the normalised quiver is isomorphic (same graph topology,
       edge weights, and node ranks) to any affine Dynkin template with the
       same number of nodes, using a Weisfeiler-Lehman hash for efficiency.

Args:
    quiver (Quiver): The quiver object to check.

Returns:
    bool: True if the quiver is a non-trivially scaled affine Dynkin diagram, False otherwise.


#### Example
```python
from mqtools.analysis import is_scaled_affine
output = is_scaled_affine(quiver=Quiver(node_list=[1,1,1,1,1], edges_list=[(0,1), (1,2), (2,3), (3,4), (4,0)]))
```
**Output:**
```
False
```

## Function `is_star_shaped`

**Signature:** `is_star_shaped(quiver: mqtools.core.Quiver) -> bool`


Checks if the quiver graph topology forms a valid star shape.

A quiver is star-shaped if:
    1. The underlying graph is a tree (connected and acyclic).
    2. It is simply laced (all edge weights are exactly 1).
    3. It has at most one central branching node (degree >= 3).

Args:
    quiver (Quiver): The quiver object.

Returns:
    bool: True if the quiver is star-shaped, False otherwise.


#### Example
```python
from mqtools.analysis import is_star_shaped
output = is_star_shaped(quiver=Quiver(node_list=[2, 1, 1, 1, 1], edges_list=[(0,1), (0,2), (0,3), (0,4)]))
```
**Output:**
```
True
```
