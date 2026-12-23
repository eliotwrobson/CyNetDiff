"""
Tests of influence estimates using reverse reachable sets.
"""

import array
import itertools
import math

import networkx as nx
import numpy as np
import pytest

from cynetdiff.models import IndependentCascadeModel, LinearThresholdModel, ReverseReachableSets
from cynetdiff.utils import networkx_to_ic_model, set_activation_uniformly_random

NUM_NODES = 6


def make_model(*, payoffs: bool = False, seed: int = 1) -> IndependentCascadeModel:
    graph = nx.fast_gnp_random_graph(300, 0.02, seed=1, directed=True)
    set_activation_uniformly_random(graph, range_end=0.3, rng=1)
    if payoffs:
        nx.set_node_attributes(graph, {node: float(node % 9) for node in graph}, "payoff")
    return networkx_to_ic_model(graph, rng=seed)[0]


def exact_influence(graph: nx.DiGraph, seed_probs: np.ndarray) -> float:
    """Computes the influence from all outcomes of the edges."""
    edges = list(graph.edges(data="activation_prob"))
    result = 0.0
    for outcome in itertools.product([True, False], repeat=len(edges)):
        live_graph = nx.empty_graph(len(graph), create_using=nx.DiGraph)
        live_graph.add_edges_from((u, v) for (u, v, _), success in zip(edges, outcome, strict=True) if success)
        prob = math.prod(p if success else 1 - p for (_, _, p), success in zip(edges, outcome, strict=True))
        for node, payoff in graph.nodes(data="payoff", default=1.0):
            sources = [node, *nx.ancestors(live_graph, node)]
            result += prob * payoff * (1 - math.prod(1 - seed_probs[source] for source in sources))
    return result


@pytest.mark.parametrize("payoffs", [True, False])
@pytest.mark.parametrize("graph_seed", range(3))
def test_exact_influence_and_gains(graph_seed: int, payoffs: bool) -> None:
    rng = np.random.default_rng(graph_seed)
    graph = nx.gnm_random_graph(NUM_NODES, 8, directed=True, seed=graph_seed)
    for _, _, data in graph.edges(data=True):
        data["activation_prob"] = rng.choice([0.25, 0.5, 0.75])
    if payoffs:
        nx.set_node_attributes(graph, {node: float(node) for node in graph}, "payoff")

    model, _ = networkx_to_ic_model(graph, rng=graph_seed)
    rr_sets = ReverseReachableSets(model, 400_000, num_threads=2)

    # Nodes that are always active need to be handled separately.
    for num_certain in range(3):
        seed_probs = rng.choice([0.0, 0.2, 0.7], size=NUM_NODES)
        seed_probs[rng.permutation(NUM_NODES)[:num_certain]] = 1.0
        expected = exact_influence(graph, seed_probs)
        assert rr_sets.compute_influence(seed_probs) == pytest.approx(expected, abs=0.05)
        assert model.compute_influence(range(NUM_NODES), 400_000, seed_probs=seed_probs) == pytest.approx(
            expected, abs=0.05
        )

        gains = rr_sets.compute_gains(seed_probs)
        for node in range(NUM_NODES):
            always, never = seed_probs.copy(), seed_probs.copy()
            always[node], never[node] = 1.0, 0.0
            expected_gain = exact_influence(graph, always) - exact_influence(graph, never)
            assert gains[node] == pytest.approx(expected_gain, abs=0.05)
            # These use the same sets, so they are equal up to rounding.
            difference = rr_sets.compute_influence(always) - rr_sets.compute_influence(never)
            assert gains[node] == pytest.approx(difference, abs=1e-9)


@pytest.mark.parametrize("payoffs", [True, False])
def test_matches_simulations(payoffs: bool) -> None:
    model = make_model(payoffs=payoffs)
    seed_probs = np.random.default_rng(1).choice([0.0, 0.1, 1.0], p=[0.8, 0.15, 0.05], size=300)
    rr_sets = ReverseReachableSets(model, 200_000, num_threads=2)
    simulated = model.compute_influence(np.arange(300), 50_000, seed_probs=seed_probs, num_threads=2)
    assert rr_sets.compute_influence(seed_probs) == pytest.approx(simulated, rel=0.02)


@pytest.mark.parametrize("payoffs", [True, False])
def test_threads_do_not_change_results(payoffs: bool) -> None:
    seed_probs = np.random.default_rng(1).choice([0.0, 0.1, 1.0], size=300)
    results = []
    for num_threads in (1, 3, 2_000):
        rr_sets = ReverseReachableSets(make_model(payoffs=payoffs), 1_001, num_threads=num_threads)
        for other_num_threads in (1, 4):
            influence = rr_sets.compute_influence(seed_probs, num_threads=other_num_threads)
            gains = rr_sets.compute_gains(seed_probs, num_threads=other_num_threads)
            results.append([rr_sets.total_size, influence, *gains])
    for result in results[1:]:
        assert result == pytest.approx(results[0], rel=1e-9)


def test_work_is_split_into_few_tasks() -> None:
    # Every set must be used once, and starting a task for each of them would be very slow.
    for num_threads in (1, 3):
        rr_sets = ReverseReachableSets(make_model(), 1_001, num_threads=num_threads)
        for other_num_threads in (1, 2, 4):
            sizes = rr_sets._map_parts(lambda _, __, first, last: last - first, other_num_threads)  # type: ignore[attr-defined]
            assert sum(sizes) == 1_001
            assert len(sizes) <= num_threads + other_num_threads


def test_uniform_activation_probability() -> None:
    # The path 0 -> 1 -> 2, where edges are active with probability 1/2.
    model = IndependentCascadeModel(array.array("I", [0, 1, 2]), array.array("I", [1, 2]), activation_prob=0.5, rng=1)
    rr_sets = ReverseReachableSets(model, 200_000)
    assert rr_sets.compute_gains([0.0, 0.0, 0.0]) == pytest.approx([1.75, 1.5, 1.0], abs=0.02)
    assert rr_sets.compute_gains([1.0, 0.0, 0.0]) == pytest.approx([1.75, 0.75, 0.75], abs=0.02)
    assert rr_sets.compute_influence([0.0, 0.0, 0.0]) == 0.0
    assert rr_sets.compute_influence([1.0, 1.0, 1.0]) == pytest.approx(3.0)


def test_only_uses_nodes_with_payoffs() -> None:
    starts, edges = array.array("I", [0, 0, 0, 0]), array.array("I")
    payoffs = array.array("f", [0.0, 2.0, 0.0, 0.0])
    model = IndependentCascadeModel(starts, edges, payoffs=payoffs, rng=1)
    rr_sets = ReverseReachableSets(model, 100)
    assert rr_sets.compute_gains([0.0] * 4).tolist() == pytest.approx([0.0, 2.0, 0.0, 0.0])
    assert rr_sets.total_size == rr_sets.num_sets == 100


def test_invalid_arguments() -> None:
    model = make_model()
    with pytest.raises(ValueError, match="number of sets"):
        ReverseReachableSets(model, 0)
    with pytest.raises(ValueError, match="number of threads"):
        ReverseReachableSets(model, 10, num_threads=0)
    starts, edges = array.array("I", [0, 1]), array.array("I", [1])
    with pytest.raises(TypeError):
        ReverseReachableSets(LinearThresholdModel(starts, edges), 10)  # type: ignore[arg-type]
    for payoffs in ([-1.0, 2.0], [0.0, 0.0], [math.nan, 1.0]):
        with pytest.raises(ValueError, match="Payoffs"):
            ReverseReachableSets(IndependentCascadeModel(starts, edges, payoffs=array.array("f", payoffs)), 10)
    fixed_model = IndependentCascadeModel(starts, edges, _edge_probabilities=array.array("f", [0.5]))
    with pytest.raises(ValueError, match="fixed edge"):
        ReverseReachableSets(fixed_model, 10)

    rr_sets = ReverseReachableSets(model, 10)
    for function in (rr_sets.compute_influence, rr_sets.compute_gains):
        with pytest.raises(ValueError, match="each node"):
            function(np.zeros(299))
        with pytest.raises(ValueError, match="Invalid activation probability"):
            function(np.full(300, 1.5))
        with pytest.raises(ValueError, match="number of threads"):
            function(np.zeros(300), num_threads=0)
