# Module: `mqtools.hilbert_series.algebra.group_theory`


Group Theory utilities for Haar measures and group integration.

This module provides functions to construct the Haar measures for classical groups
used in Molien integration.


## Function `haar_measure`

**Signature:** `haar_measure(group_type: str, rank: int, vars_prefix: str = 'z')`


Returns the Haar measure and the variables for the specified group.
Implementation matches LieART positive roots mapping.

Args:
    group_type: "U", "SU", "Sp", "SO" (case insensitive).
    rank: Rank of the group (N).
    vars_prefix: Prefix for the fugacities (default 'z').

Returns:
    (measure_expr, variables_list)


#### Example
```python
from mqtools.hilbert_series.algebra.group_theory import haar_measure
output = haar_measure(group_type='SU', rank=2, vars_prefix='A3')
```
**Output:**
```
(1 - A3_1**2, [A3_1, A3_2])
```
