# Module: `mqtools.queue`

## Class `DiskQueue`


A disk-based queue implementation for large-scale BFS.
It manages two files:
1. 'current' file: read-only, contains items to process in the current layer.
2. 'next' file: write-only, accumulating items for the next layer.


### `__init__`

**Signature:** `__init__(self, directory: str, n_val: int, hb: int)`

#### Example
```python
instance = DiskQueue(directory='docs', n_val=2, hb=2)
```
**Output:**
```
<mqtools.queue.DiskQueue object at 0x10b30f4d0>
```

### `cleanup`

**Signature:** `cleanup(self)`

Remove all temporary queue files.

#### Example
```python
# Assumes `instance` is an object of type `DiskQueue`
output = instance.cleanup()
```
**Output:**
```
None
```

### `enqueue`

**Signature:** `enqueue(self, item: Any)`

Add an item to the 'next' layer queue.

#### Example
```python
# Assumes `instance` is an object of type `DiskQueue`
output = instance.enqueue(item=None)
```
**Output:**
```
Exception: write to closed file
```

### `fetch_batch`

**Signature:** `fetch_batch(self, batch_size: int) -> List[Any]`


Fetch a batch of items from the 'current' layer queue.
Returns fewer than batch_size if end of file is reached.


#### Example
```python
# Assumes `instance` is an object of type `DiskQueue`
output = instance.fetch_batch(batch_size=1)
```
**Output:**
```
[]
```

### `swap_layers`

**Signature:** `swap_layers(self) -> bool`


Rotate the queues:
- Close current and next files.
- Delete old current file.
- Rename next file to current file.
- Open new next file for writing.

Returns:
    True if the new current file has items, False otherwise (BFS complete).


#### Example
```python
# Assumes `instance` is an object of type `DiskQueue`
output = instance.swap_layers()
```
**Output:**
```
False
```
