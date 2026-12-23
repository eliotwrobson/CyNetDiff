"""
Tests of the simulator that keeps the state of its trials.
"""

import array
import itertools
import math

import networkx as nx
import numpy as np
import pytest

from cynetdiff.models import IncrementalSimulator, IndependentCascadeModel, LinearThresholdModel
from cynetdiff.utils import networkx_to_ic_model, set_activation_uniformly_random


def make_model(*, payoffs: bool = False, fixed_edges: bool = False, seed: int = 1) -> IndependentCascadeModel:
    graph = nx.fast_gnp_random_graph(300, 0.02, seed=1, directed=True)
    set_activation_uniformly_random(graph, range_end=0.3, rng=1)
    if payoffs:
        nx.set_node_attributes(graph, {node: float(node % 9) for node in graph}, "payoff")
    if fixed_edges:
        # Edges succeed or fail in the same way in every trial, so results are exact.
        rng = np.random.default_rng(2)
        nx.set_edge_attributes(graph, {edge: rng.random() for edge in graph.edges}, "success_prob")
    return networkx_to_ic_model(graph, rng=seed, _include_succcess_prob=fixed_edges)[0]


@pytest.mark.parametrize("payoffs", [True, False])
@pytest.mark.parametrize("num_threads", [1, 2])
def test_matches_model_exactly(payoffs: bool, num_threads: int) -> None:
    model = make_model(payoffs=payoffs, fixed_edges=True)
    simulator = IncrementalSimulator(model, 3)
    seeds: list[int] = []

    for seed in (0, 17, 5, 123):
        candidates = [node for node in range(300) if node not in seeds]
        influence, *gains = model.compute_candidate_gains(seeds, candidates, 1)
        assert simulator.influence == influence
        assert simulator.compute_gains(candidates, num_threads=num_threads) == gains
        assert len(set(gains)) > 5

        assert simulator.add_seed(seed, num_threads=num_threads) == gains[candidates.index(seed)]
        seeds.append(seed)
        assert simulator.seeds == seeds


@pytest.mark.parametrize("payoffs", [True, False])
def test_distribution(payoffs: bool) -> None:
    model = make_model(payoffs=payoffs)
    simulator = IncrementalSimulator(model, 100_000)
    simulator.add_seed(0, num_threads=2)
    simulator.add_seed(1, num_threads=2)

    candidates = list(range(2, 12))
    influence, *gains = model.compute_candidate_gains([0, 1], candidates, 100_000, num_threads=2)
    assert simulator.influence == pytest.approx(influence, rel=0.03)
    assert simulator.compute_gains(candidates, num_threads=2) == pytest.approx(gains, rel=0.05)


def test_exact_probabilities() -> None:
    # The path 0 -> 1 -> 2, where edges are active with probability 1/2.
    model = IndependentCascadeModel(array.array("I", [0, 1, 2]), array.array("I", [1, 2]), activation_prob=0.5, rng=1)
    simulator = IncrementalSimulator(model, 200_000)
    assert simulator.compute_gains([0, 1, 2]) == pytest.approx([1.75, 1.5, 1.0], abs=0.01)
    assert simulator.add_seed(0) == pytest.approx(1.75, abs=0.01)
    # Node 1 is still inactive with probability 1/2, and node 2 with probability 3/4.
    assert simulator.compute_gains([1, 2]) == pytest.approx([0.75, 0.75], abs=0.01)
    # A failed attempt to activate node 1 must not be repeated.
    assert simulator.influence == pytest.approx(1.75, abs=0.01)


@pytest.mark.parametrize("graph_seed", range(4))
def test_exact_distribution(graph_seed: int) -> None:
    # Compare the active nodes to their exact distribution, from all outcomes of the edges.
    rng = np.random.default_rng(graph_seed)
    graph = nx.gnm_random_graph(7, 10, directed=True, seed=graph_seed)
    edges = sorted(graph.edges)
    probs = rng.choice([0.25, 0.5, 0.75], size=len(edges)).tolist()
    seeds = rng.permutation(7)[:3].tolist()

    expected = [0.0] * 2**7
    for outcome in itertools.product([True, False], repeat=len(edges)):
        live_graph = nx.empty_graph(7, create_using=nx.DiGraph)
        live_graph.add_edges_from(itertools.compress(edges, outcome))
        active = set(seeds).union(*(nx.descendants(live_graph, seed) for seed in seeds))
        expected[sum(2**node for node in active)] += math.prod(
            prob if success else 1 - prob for prob, success in zip(probs, outcome, strict=True)
        )

    # With these payoffs, the influence in a single trial encodes the set of active nodes.
    nx.set_edge_attributes(graph, dict(zip(edges, probs, strict=True)), "activation_prob")
    nx.set_node_attributes(graph, {node: 2.0**node for node in graph}, "payoff")
    model, _ = networkx_to_ic_model(graph, rng=graph_seed)

    num_samples = 20_000
    actual = [0.0] * 2**7
    for _ in range(num_samples):
        simulator = IncrementalSimulator(model, 1)
        for i, seed in enumerate(seeds):
            simulator.compute_gains(seeds[i:])  # Should not affect the result
            simulator.add_seed(seed)
        actual[int(simulator.influence)] += 1 / num_samples

    # Retrying failed edges when adding a seed would lead to a much larger difference.
    assert sum(abs(a - b) for a, b in zip(actual, expected, strict=True)) / 2 < 0.02


def test_threads_do_not_change_results() -> None:
    results = []
    for num_threads in (1, 4, 2_000):
        simulator = IncrementalSimulator(make_model(payoffs=True), 1_001)
        gain = simulator.add_seed(3, num_threads=num_threads)
        results.append([gain, *simulator.compute_gains(range(10, 20), num_threads=num_threads)])
    assert results[1] == pytest.approx(results[0], rel=1e-12)
    assert results[2] == pytest.approx(results[0], rel=1e-12)


def test_computing_gains_does_not_change_state() -> None:
    model = make_model(fixed_edges=True)
    simulator = IncrementalSimulator(model, 10)
    simulator.add_seed(0)
    influence = simulator.influence
    gains = simulator.compute_gains(range(1, 300))
    assert simulator.compute_gains(range(1, 300)) == gains
    # The same candidate can be repeated, as they are independent.
    assert simulator.compute_gains([5, 5]) == [gains[4], gains[4]]
    assert simulator.influence == influence
    assert simulator.seeds == [0]


def test_keeps_model_state() -> None:
    model = make_model()
    model.set_seeds([1, 2])
    simulator = IncrementalSimulator(model, 10)
    simulator.add_seed(0)
    assert set(model.get_activated_nodes()) == {1, 2}
    assert simulator.model is model
    assert simulator.num_trials == 10


@pytest.mark.parametrize("num_nodes", [1, 63, 64, 65, 128])
def test_number_of_nodes(num_nodes: int) -> None:
    # Active nodes are stored in blocks of 64.
    edges = array.array("I", range(1, num_nodes))
    starts = array.array("I", range(num_nodes))
    simulator = IncrementalSimulator(IndependentCascadeModel(starts, edges, activation_prob=1.0), 5)
    assert simulator.compute_gains(range(num_nodes)) == [num_nodes - node for node in range(num_nodes)]
    assert simulator.add_seed(num_nodes - 1) == 1.0
    if num_nodes > 1:
        assert simulator.add_seed(0) == num_nodes - 1
    assert simulator.influence == num_nodes


def test_invalid_arguments() -> None:
    model = make_model()
    with pytest.raises(ValueError, match="number of trials"):
        IncrementalSimulator(model, 0)
    lt_model = LinearThresholdModel(array.array("I", [0, 1]), array.array("I", [1]))
    with pytest.raises(TypeError):
        IncrementalSimulator(lt_model, 10)  # type: ignore[arg-type]

    simulator = IncrementalSimulator(model, 10)
    assert simulator.compute_gains([]) == []
    simulator.add_seed(0)
    for node in (-1, 300):
        with pytest.raises(ValueError, match="Invalid node"):
            simulator.compute_gains([node])
        with pytest.raises(ValueError, match="Invalid node"):
            simulator.add_seed(node)
    with pytest.raises(ValueError, match="already a seed"):
        simulator.compute_gains([0, 1])
    with pytest.raises(ValueError, match="already a seed"):
        simulator.add_seed(0)
    with pytest.raises(ValueError, match="number of threads"):
        simulator.compute_gains([1], num_threads=0)
    assert simulator.seeds == [0]
