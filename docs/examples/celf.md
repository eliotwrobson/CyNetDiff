# Influence Maximization

## Motivation and Problem Definition

Suppose we are interested in computing the seed set which activates the largest number of nodes in expectation.
This problem is known as [influence maximization](https://snap-stanford.github.io/cs224w-notes/network-methods/influence-maximization).
Given a graph $G = (V,E)$ and a fixed budget $k$, we wish to choose a seed set $S \subseteq V$ such that $|S| = k$ and the influence
$\sigma(S)$ on the graph is maximized.

## Overview of CELF

A well-known algorithm for this problem is the [CELF](https://hautahi.com/im_greedycelf) algorithm, which is
an optimized version of the greedy algorithm. At a high level, this algorithm works by greedily adding the node to
the seed set which has the highest marginal gain. This is repeated until the budget is exhausted.

The best way to compute the marginal gains depends on the model:

- For the Independent Cascade model, use `IncrementalSimulator`, which is the fastest option.
- For the Linear Threshold model, use `compute_candidate_gains`.

## Avoiding Repeated Simulations

A simple implementation simulates the diffusion process of all previous seeds again whenever it updates a marginal
gain. The `IncrementalSimulator` class keeps the state of every simulation instead, so that each seed is only
simulated once. This makes the algorithm much faster, in particular for large budgets:

```python
import heapq
import typing as t

from cynetdiff.models import IncrementalSimulator, IndependentCascadeModel


def incremental_celf(
    model: IndependentCascadeModel,
    n: int,
    k: int,
    num_trials: int = 1_000,
    num_threads: int = 1,
) -> t.Tuple[t.List[int], t.List[float]]:
    """
    Input: model, number of nodes in the graph, number of seed nodes, number of simulations
    Output: selected seeds in order, estimated influence after adding each of them
    """

    simulator = IncrementalSimulator(model, num_trials)

    # Entries are the negated gain, the node, and the number of seeds when it was computed
    gains = simulator.compute_gains(range(n), num_threads=num_threads)
    marg_gain = [(-gain, node, 0) for node, gain in enumerate(gains)]
    heapq.heapify(marg_gain)
    spreads = []

    for num_seeds in range(k):
        # Gains can only decrease, so stop once the largest one is up to date
        while marg_gain[0][2] != num_seeds:
            _, node, _ = heapq.heappop(marg_gain)
            (gain,) = simulator.compute_gains([node], num_threads=num_threads)
            heapq.heappush(marg_gain, (-gain, node, num_seeds))

        _, node, _ = heapq.heappop(marg_gain)
        simulator.add_seed(node, num_threads=num_threads)
        spreads.append(simulator.influence)

    return simulator.seeds, spreads
```

## Running the Algorithm
To see this in action, we can create a model and run our algorithm.
We'll be using the [trivalency weighting scheme](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/msr-tr-2010-2_v2.pdf)
to set our activation probabilities:

```python
import networkx as nx
from cynetdiff.utils import networkx_to_ic_model, set_activation_random_sample

n = 5_000
# Randomly generate the graph
ic_graph = nx.random_regular_graph(7, n).to_directed()
# Set activation probabilities
set_activation_random_sample(ic_graph, {0.1, 0.01, 0.001})
# Create corresponding model
ic_model, _ = networkx_to_ic_model(ic_graph)

num_seeds = 20
# Get best seed set returned by the algorithm
ic_seeds, ic_spreads = incremental_celf(ic_model, n, num_seeds)
```

Models label the nodes from `0` to `n - 1`, in the order of `ic_graph.nodes`. To get the nodes of the original graph,
convert the seeds back:

```python
nodes = list(ic_graph.nodes)
seed_nodes = [nodes[seed] for seed in ic_seeds]
```

The simulator needs one bit of memory per node for each simulation. Since the simulations of previous seeds are
reused, estimate the influence of the final seeds using new simulations when comparing algorithms:

```python
influence = ic_model.compute_influence(ic_seeds, 10_000, num_threads=4)
```

## Linear Threshold Model

`IncrementalSimulator` only supports the Independent Cascade model. For the Linear Threshold model, use
`compute_candidate_gains`, which only simulates the current seeds once for all of the given candidates. The function
below therefore updates several candidates at once. Usually, only a few of them need to be updated, so it starts with
a single candidate and doubles their number every time:

```python
from cynetdiff.models import LinearThresholdModel


def celf(
    model: t.Union[IndependentCascadeModel, LinearThresholdModel],
    n: int,
    k: int,
    num_trials: int = 1_000,
    num_threads: int = 1,
) -> t.Tuple[t.List[int], t.List[float]]:
    """
    Input: model, number of nodes in the graph, number of seed nodes, number of simulations
    Output: selected seeds in order, estimated influence after adding each of them
    """

    # The first entry of the result is the influence of the current seeds
    gains = model.compute_candidate_gains([], list(range(n)), num_trials, num_threads=num_threads)[1:]

    # Entries are the negated gain, the node, and the number of seeds when it was computed
    marg_gain = [(-gain, node, 0) for node, gain in enumerate(gains)]
    heapq.heapify(marg_gain)
    seeds: t.List[int] = []
    spreads: t.List[float] = []
    spread = 0.0

    for num_seeds in range(k):
        batch_size = 1

        # Gains can only decrease, so stop once the largest one is up to date
        while marg_gain[0][2] != num_seeds:
            batch = []
            while marg_gain and len(batch) < batch_size and marg_gain[0][2] != num_seeds:
                batch.append(heapq.heappop(marg_gain)[1])

            gains = model.compute_candidate_gains(seeds, batch, num_trials, num_threads=num_threads)[1:]
            for gain, node in zip(gains, batch):
                heapq.heappush(marg_gain, (-gain, node, num_seeds))

            batch_size *= 2

        neg_gain, node, _ = heapq.heappop(marg_gain)
        seeds.append(node)
        spread -= neg_gain
        spreads.append(spread)

    return seeds, spreads
```

We can run it in the same way:

```python
from cynetdiff.utils import networkx_to_lt_model

n_lt = 500
# Randomly generate the graph
lt_graph = nx.random_regular_graph(7, n_lt).to_directed()

# Uses the inverse of the in-degree as the influence of each edge
lt_model, _ = networkx_to_lt_model(lt_graph)

# Get best seed set returned by the algorithm
lt_seeds, lt_spreads = celf(lt_model, n_lt, num_seeds, num_threads=4)
```

Avoid calling `compute_marginal_gains` once for each candidate, since this simulates the current seeds every time.
That function adds the given nodes on top of each other, so it is meant for the gains of a known sequence of seeds.

## Seeds With Activation Probabilities

In some problems, seeds are only active with a certain probability, for example because they are offered a discount.
The `ReverseReachableSets` class estimates the influence for any such probabilities. Its samples do not depend on
the seeds, so they only need to be generated once:

```python
import numpy as np

from cynetdiff.models import ReverseReachableSets

rr_sets = ReverseReachableSets(ic_model, 100_000, num_threads=4)

# Every node is active with probability 0.1
seed_probs = np.full(n, 0.1)
influence = rr_sets.compute_influence(seed_probs)

# The best node to activate with certainty, taking the other active nodes into account
gains = (1.0 - seed_probs) * rr_sets.compute_gains(seed_probs)
best_node = gains.argmax()
```

To evaluate seeds that were selected in this way, use a new collection or `compute_influence` of the model. The
estimate from the same collection is too large, since the seeds were chosen to maximize it.
