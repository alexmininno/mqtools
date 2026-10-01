# `mqtools.generation.quotients`

**Required Modules:** `mqtools.generation.quotients`

The `mqtools.generation.quotients` module constructs quotient quiver templates for hyper-Kähler quotient subtraction along the Coulomb branch. These structures encode localized moduli space singularities associated with exceptional transitions. They act as subtraction templates against physical quivers to enforce Kraft--Procesi rebalancing rules and derive degenerate phases.

### `QuotientQuivers.get_su_n`

Constructs the unframed $\text{SU}(n)$ quotient quiver. The quiver forms a one-dimensional chain of $2n-1$ nodes with ranks $[1, 2, \ldots, n, \ldots, 2, 1]$. The connecting edges represent bifundamental hypermultiplets carrying unit weight.

**Parameters:**
- `n` (`int`): The rank $n$ determining the $\text{SU}(n)$ algebra.

**Returns:**
- `Quiver`: The $\text{SU}(n)$ quotient quiver template.

```python
from mqtools.generation.quotients import QuotientQuivers

q_su = QuotientQuivers.get_su_n(3)
print(f"SU(3) Nodes: {[n.rank for n in q_su.nodes]}")
print(f"SU(3) Edges: {list(q_su.graph.edges(data=True))}")
```

**Output:**
```
SU(3) Nodes: [1, 2, 3, 2, 1]
SU(3) Edges: [(0, 1, {'weight': 1}), (1, 2, {'weight': 1}), (2, 3, {'weight': 1}), (3, 4, {'weight': 1})]
```

### `QuotientQuivers.get_usp_2n`

Constructs the unframed $\text{USp}(2n)$ quotient quiver. This linear chain comprises $2n$ unitary nodes. The node ranks follow the sequence $[1, 2, \ldots, 2n]$. It serves as the subtraction template associated with $C_n$ singularities in the moduli space.

**Parameters:**
- `n` (`int`): The Cartan rank $n$ of the $\text{USp}(2n)$ algebra.

**Returns:**
- `Quiver`: The $\text{USp}(2n)$ quotient quiver template.

### `QuotientQuivers.get_so_2n`

Constructs the unframed $\text{SO}(2n)$ quotient quiver. The topology is a linear chain of $2n-1$ unitary nodes. The ranks monotonically increase as $[1, 2, \ldots, 2n-1]$. This template dictates the localized subtraction mechanics for $D_n$ singularities.

**Parameters:**
- `n` (`int`): The Cartan rank $n$ of the $\text{SO}(2n)$ algebra.

**Returns:**
- `Quiver`: The $\text{SO}(2n)$ quotient quiver template.

### `QuotientQuivers.get_so_2n_plus_1`

Constructs the unframed $\text{SO}(2n+1)$ quotient quiver. The structure forms a linear array of $2n$ unitary nodes. The rank distribution follows $[1, 2, \ldots, 2n]$. It governs the subtraction rules for $B_n$ type singularities.

**Parameters:**
- `n` (`int`): The integer parameter $n$ defining the $\text{SO}(2n+1)$ algebra.

**Returns:**
- `Quiver`: The $\text{SO}(2n+1)$ quotient quiver template.

### `QuotientQuivers.get_orthosymplectic`

Constructs orthosymplectic quotient quivers corresponding to specific exceptional subgroups. Unlike standard classical quotients, orthosymplectic quivers mandate an alternating sequence of $\text{SO}$ and $\text{USp}$ gauge nodes. The generated structures instantiate the `graph_type="OS"` property, enforcing orthosymplectic rebalancing mechanisms during Kraft--Procesi transitions. Supported configurations restrict to $\text{SU}(2)$, $\text{SU}(3)$, $G_2$, and $\text{SO}(7)$.

**Parameters:**
- `group` (`str`): The identifier string specifying the exceptional subgroup (e.g., `'SU(2)'`, `'G2'`).

**Returns:**
- `Quiver`: The corresponding orthosymplectic quotient quiver template.

```python
q_os = QuotientQuivers.get_orthosymplectic("SU(2)")
print(f"OS SU(2) Nodes: {[(n.algebra, n.rank) for n in q_os.nodes]}")
print(f"OS SU(2) Graph Type: {q_os.graph_type}")
```

**Output:**
```
OS SU(2) Nodes: [('SO', 1), ('USp', 1), ('SO', 1), ('USp', 1)]
OS SU(2) Graph Type: OS
```
