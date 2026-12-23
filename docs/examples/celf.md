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

```python
import typing as t
from cynetdiff.models import IndependentCascadeModel, LinearThresholdModel
from tqdm import trange
import heapq


def celf(
    model: t.Union[IndependentCascadeModel, LinearThresholdModel],
    n: int,
    k: int,
    num_trials: int = 1_000,
) -> t.Tuple[t.List[int], t.List[float]]:
    """
    Input: model, number of nodes in the graph, number of seed nodes, number of simulations
    Output: selected seeds in order, estimated influence after adding each of them
    Code adapted from this blog post:
    https://hautahi.com/im_greedycelf
    """

    print("Computing marginal gains.")
    # First, compute the marginal gains of all nodes at once
    gains = model.compute_candidate_gains([], list(range(n)), num_trials)[1:]
    marg_gain = [(-gain, node) for node, gain in enumerate(gains)]

    # Convert to heap
    heapq.heapify(marg_gain)

    max_mg, selected_node = heapq.heappop(marg_gain)
    seeds = [selected_node]
    spread = -max_mg
    spreads = [spread]

    print("Greedily selecting nodes.")
    # Greedily select remaining nodes
    for _ in trange(k - 1):
        while True:
            _, current_node = heapq.heappop(marg_gain)
            new_mg_neg = -model.compute_marginal_gains(seeds, [current_node], num_trials)[1]

            # Gains can only decrease, so no other node can be better than this
            if not marg_gain or new_mg_neg <= marg_gain[0][0]:
                break
            else:
                heapq.heappush(marg_gain, (new_mg_neg, current_node))

        spread += -new_mg_neg
        seeds.append(current_node)
        spreads.append(spread)

    # Return the selected seeds and the increasing spread values.
    return seeds, spreads
```

The first step uses `compute_candidate_gains`, which computes the marginal gain of each candidate
separately. In contrast, `compute_marginal_gains` adds the given nodes on top of each other. Both functions return
the influence of the current seed set as the first entry, and accept the argument `num_threads` to distribute the
simulations over multiple threads.

## Running the Algorithm
To see this in action, we can create a model as before and run our algorithm.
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
celf_ic_model, _ = networkx_to_ic_model(ic_graph)

num_seeds = 20
# Get best seed set returned by the algorithm
celf_ic_seeds, ic_spreads = celf(celf_ic_model, n, num_seeds)
```

## Avoiding Repeated Simulations

The function above simulates the diffusion process of all previous seeds again whenever it updates marginal gains.
For the Independent Cascade model, the `IncrementalSimulator` class keeps the state of every simulation instead, so
that each seed is only simulated once. This makes the algorithm much faster, in particular for large budgets:

```python
from cynetdiff.models import IncrementalSimulator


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


incremental_seeds, incremental_spreads = incremental_celf(celf_ic_model, n, num_seeds)
```

The simulator needs one bit of memory per node for each simulation. Since the simulations of previous seeds are
reused, estimate the influence of the final seeds using new simulations when comparing algorithms:

```python
influence = celf_ic_model.compute_marginal_gains(incremental_seeds, [], 10_000)[0]
```

## Trying Different Models
The `celf` function also works with the Linear Threshold diffusion model:

```python
from cynetdiff.utils import networkx_to_lt_model

n = 500
# Randomly generate the graph
lt_graph = nx.random_regular_graph(7, n).to_directed()

# Set weighting scheme
celf_lt_model, _ = networkx_to_lt_model(lt_graph)

num_seeds = 20
# Get best seed set returned by the algorithm
celf_lt_seeds, lt_spreads = celf(celf_lt_model, n, num_seeds)
```

## Seeds With Activation Probabilities

In some problems, seeds are only active with a certain probability, for example because they are offered a discount.
The `ReverseReachableSets` class estimates the influence for any such probabilities. Its samples do not depend on
the seeds, so they only need to be generated once:

```python
import numpy as np

from cynetdiff.models import ReverseReachableSets

rr_sets = ReverseReachableSets(celf_ic_model, 100_000, num_threads=4)

# Every node is active with probability 0.1
seed_probs = np.full(n, 0.1)
influence = rr_sets.compute_influence(seed_probs)

# The best node to activate with certainty, taking the other active nodes into account
gains = (1.0 - seed_probs) * rr_sets.compute_gains(seed_probs)
best_node = gains.argmax()
```

To evaluate seeds that were selected in this way, use a new collection or `compute_influence` of the model. The
estimate from the same collection is too large, since the seeds were chosen to maximize it.
