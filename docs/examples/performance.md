# Performance Tips

## Choosing a Method

The methods below run all simulations in compiled code, so they are faster than a loop in Python that calls
`advance_until_completion` and can use several threads:

| Task | Use |
|---|---|
| Influence of a seed set | `model.compute_influence` |
| Gains of a known sequence of seeds, added one after another | `model.compute_marginal_gains` |
| Comparing candidates for the next seed | `model.compute_candidate_gains` |
| Greedy seed selection (Independent Cascade) | `IncrementalSimulator` |
| Greedy seed selection (Linear Threshold) | `model.compute_candidate_gains`, with several candidates in each call |
| Seeds that are active with many different probabilities (Independent Cascade) | `ReverseReachableSets` |

See the [influence maximization example](celf.md) for how to select seeds. A manual loop is still the right choice if
you need more than the influence, such as [which nodes were activated](activated.md) or the number of active nodes
after each step.

## Using Several Threads

These methods accept the argument `num_threads`. The number of threads does not affect which random numbers are used,
so the results are the same up to rounding.

Starting threads takes time, so they only help if there is enough work in each call. Prefer a few calls with many
simulations or candidates to many small calls. For example, use several threads to compute the first gains of all nodes
in a greedy algorithm, but measure whether they also help for updating single candidates.

## Reusing Models

Creating a model from a `NetworkX` graph takes much longer than a typical simulation. Create it once, and call
`set_seeds` or pass different seeds to the methods above. For reproducible results, `set_rng` sets a new random seed
without creating another model.

## Large Graphs

For graphs with millions of edges, creating the `NetworkX` graph can take longer than the simulations. Models can also
be created directly from arrays in
[compressed sparse row format](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format)).
The following creates a model from NumPy arrays with the start, end and activation probability of each directed edge.
Nodes need to be labeled from `0` to `n - 1`, and self-loops are not allowed:

```python
import array

import numpy as np

from cynetdiff.models import IndependentCascadeModel


def to_array(typecode: str, values: np.ndarray) -> array.array:
    dtype = {"I": np.uint32, "f": np.float32}[typecode]
    return array.array(typecode, values.astype(dtype).tobytes())


def create_model(
    n: int, sources: np.ndarray, targets: np.ndarray, probs: np.ndarray
) -> IndependentCascadeModel:
    # Edges have to be sorted by their start
    order = np.argsort(sources, kind="stable")
    degrees = np.bincount(sources, minlength=n)
    starts = np.cumsum(degrees) - degrees

    return IndependentCascadeModel(
        to_array("I", starts),
        to_array("I", targets[order]),
        activation_probs=to_array("f", probs[order]),
    )


n, m = 100_000, 1_000_000
rng = np.random.default_rng(42)
sources = rng.integers(n, size=m)
# Adding between 1 and n - 1 avoids self-loops
targets = (sources + rng.integers(1, n, size=m)) % n
large_model = create_model(n, sources, targets, np.full(m, 0.05))
large_influence = large_model.compute_influence([0, 1, 2], 1_000, num_threads=4)
```
