# Module: `mqtools.utils`

## Function `sort_algebra_labels`

**Signature:** `sort_algebra_labels(labels: List[str]) -> List[str]`


Sorts algebra labels (e.g., A1, D4, E6^(1)) based on standard priority.

The priority order is: A, D, E, C, B, F, G.

Sorting key criteria:
    1. Algebra Priority (A=1, D=2, E=3, C=4, B=5, F=6, G=7)
    2. Finite before Affine (Finite=0, Affine=1)
    3. Lexicographical string sorting for labels (e.g., A1, A2...)

Args:
    labels (List[str]): A list of algebra labels to sort.

Returns:
    List[str]: The sorted list of algebra labels.


#### Example
```python
from mqtools.utils import sort_algebra_labels
output = sort_algebra_labels(labels=None)
```
**Output:**
```
*Note: The automated mock generator could not provide the specific input required to execute this function ('NoneType' object is not iterable). It has been documented without execution output.*
```
