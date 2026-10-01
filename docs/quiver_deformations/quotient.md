# Module `mqtools.deformation.quotient`

## Required Modules
**Required Modules:** `mqtools.deformation.quotient`, `mqtools.quiver`, `mqtools.core`, `mqtools.generation.quotients`

This module requires `mqtools.quiver` and `mqtools.deformation.subquiver` to provide the fundamental graph structures and mapping logic.

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

## Class `BaseQuotientSubtraction`
The `BaseQuotientSubtraction` class provides the foundational framework for evaluating quotient quiver subtractions on the moduli space. It implements topological matching algorithms---specifically the External Leg Rule and the Junction Rule---which govern how singular or negative-rank configurations intersect with the parent quiver topology.

### `_match_quotient_subgraph`
Subtracting a quotient quiver $\mathcal{Q}$ from a parent quiver $\mathcal{G}$ requires aligning $\mathcal{Q}$ along the external topological boundaries of $\mathcal{G}$. Assuming $\mathcal{Q}$ possesses a linear topology (e.g. $\text{SU}(n)$ or classical strings), we first extract the leaf nodes $n \in \mathcal{Q}$ satisfying $\text{deg}(n) \le 1$. We trace the external legs of $\mathcal{G}$ via depth-first search. Alignment demands mapping the leaf of $\mathcal{Q}$ to a corresponding leaf in $\mathcal{G}$. If the path intersects a junction $v \in \mathcal{G}$ with $\text{deg}(v) > 2$, the Junction Rule dictates that the mapped node $u \in \mathcal{Q}$ carries rank $\text{rank}(u) \le 2$. We yield valid mappings as dictionaries.

**Arguments:**
- `sub` (`SubQuiver`): Deprecated internal subgraph reference (passed as `None`).
- `template` (`Quiver`): The linear quotient quiver $\mathcal{Q}$ acting as the subtraction template.

**Yields:**
- `Generator[dict, None, None]`: An iterator producing valid index mappings from parent nodes to template nodes.

### `find_paths`
Executes a depth-first search tracing paths in the parent quiver matching the template length. This topological trace enforces two strict conditions. Edges traversed between parent nodes have unit weight, restricting paths to simply-laced connections. The trace also enforces the Junction Rule: if a parent node $q$ is a junction ($\text{deg}(q) > 2$), the corresponding template node $t$ must satisfy $\text{rank}(t) \le 2$.

**Arguments:**
- `current_q` (`int`): The current node index in the parent quiver.
- `path_idx` (`int`): The current index along the template path sequence.
- `current_mapping` (`dict`): The actively constructed dictionary mapping parent indices to template indices.
- `visited` (`set`): Set of parent nodes already visited to prevent cycles.

**Yields:**
- `Generator[dict, None, None]`: Completed mapping dictionaries once the sequence reaches full template length.

### `_rebalance`
Hook defining gauge node rebalancing post-subtraction. Subtracting a quotient subgraph leaves remaining nodes $\mathcal{N} \subset \mathcal{G}$ with an excess deficit. We rebalance the quiver to restore the original excess configuration $\mathcal{E}$ for non-flavor nodes. Subclasses override this method to inject appropriate gauge nodes (e.g. $\text{U}(1)$ or $C_1$) and add edges to absorb the deficit.

**Arguments:**
- `result` (`Quiver`): The intermediate quiver object post-rank subtraction.
- `remaining_nodes` (`List[int]`): List of integer indices corresponding to the surviving non-flavor gauge nodes.
- `original_excess` (`dict`): Mapping from gauge node index to its initial topological excess before subtraction.

### `find_subtractions`
The `find_subtractions` generator yields valid quotient quiver deformations. The mapping process aligns the quotient template $T$ onto an external leg of the parent quiver $Q$. Following the Union Rule, multiple valid branchings traversing a junction point produce a disjoint union of moduli spaces. The algorithm returns this union as a `List[SubQuiver]`.

**Arguments:**
- `templates` (`List[Tuple[str, Quiver]]`): A list of tuples containing the name and template of the quotient quiver.
- `keep_connected` (`bool`): If `True`, filters deformations that fragment the parent quiver. Defaults to `False`.

### `apply_subtraction`
The `apply_subtraction` method executes the subtraction of the quotient template and rebalances the system. The resulting deformed ranks $r_{q_i}'$ are determined by:
$$
r_{q_i}' = r_{q_i} - r_{t_i} \,. \tag{1}
$$
To rebalance the configuration, subclasses implement specific `_rebalance` engines targeting the excess configuration:
$$
e_{q_i}' = e_{q_i} - \Delta e_i \,. \tag{2}
$$

**Arguments:**
- `subs` (`List[SubQuiver]`): The matched subquivers retaining the mapping signatures.
- `template` (`Quiver`): The quotient template targeted for subtraction.

## Class `UnitaryQuotientSubtraction`
Implements $\text{SU}(n)$ quotient quiver subtraction. To rebalance the configuration, the algorithm connects a single $\text{U}(1)$ gauge node to restore the original excess configuration of the surviving junction nodes.

**Arguments:**
- `quiver` (`Quiver`): The parent quiver.

## Class `ClassicalQuotientSubtraction`
Implements quotient quiver subtractions for $\text{USp}(2n)$, $\text{SO}(2n)$, and $\text{SO}(2n+1)$ configurations. For $\text{USp}$ subtractions, the junction gauge node $\text{U}(j)$ splits into $\text{U}(\lceil j/2 \rceil)$ and $\text{U}(\lfloor j/2 \rfloor)$, preserving all incident edges. For $\text{SO}$ subtractions, the connecting edge weights $w_{ij}$ double, identifying the junction as a long root:
$$
w_{ij}' = 2 w_{ij} \,. \tag{3}
$$

**Arguments:**
- `quiver` (`Quiver`): The parent quiver.
- `target_graph_type` (`str`): The algebraic type of the resulting graph (e.g., "B", "C").
- `subtraction_type` (`str`, optional): The specific classical algebra subtraction operation to perform. Defaults to "SO".

## Class `OrthosymplecticQuotientSubtraction`
Implements quotient quiver subtraction for orthosymplectic theories. To rebalance the configuration and preserve the alternating algebra, the engine connects a $C_1$ (i.e., $\text{USp}(2)$) gauge node to the surviving junction nodes.

**Arguments:**
- `quiver` (`Quiver`): The parent quiver.

**Example Usage:**
```python
from mqtools.generation.quotients import QuotientQuivers
from mqtools.generation.merging import TRhoSigmaMerger
from mqtools.deformation.quotient import UnitaryQuotientSubtraction, OrthosymplecticQuotientSubtraction

# Test SU(2) quotient on min.E8-like star
q_e8 = TRhoSigmaMerger.merge([[1, 1, 1], [1, 1, 1], [2, 1]], central_node_type="U")
su2_template = QuotientQuivers.get_su_n(2)
subtractor = UnitaryQuotientSubtraction(q_e8)

subs = list(subtractor.find_subtractions([("SU(2)", su2_template)]))
if subs:
    name, mappings, template = subs[0]
    res = subtractor.apply_subtraction(mappings, template)
    print(f"Unitary Quotient: {name}")
    print(f"Result Nodes: {res.n}")

# Test SU(2)_OS quotient on Orthosymplectic E6
e6_os = TRhoSigmaMerger.merge([[1, 1, 1, 1], [1, 1, 1, 1], [2, 2]], central_node_type="USp")
e6_os.graph_type = "OS"
su2_os = QuotientQuivers.get_orthosymplectic("SU(2)")
os_subtractor = OrthosymplecticQuotientSubtraction(e6_os)

subs_os = list(os_subtractor.find_subtractions([("SU(2)_OS", su2_os)]))
if subs_os:
    name_os, mappings_os, template_os = subs_os[0]
    res_os = os_subtractor.apply_subtraction(mappings_os, template_os)
    print(f"Orthosymplectic Quotient: {name_os}")
    print(f"Result Nodes: {res_os.n}")
```
Output:
```
Unitary Quotient: SU(2)
Result Nodes: 5
Orthosymplectic Quotient: SU(2)_OS
Result Nodes: 7
```
