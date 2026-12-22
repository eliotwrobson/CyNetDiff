"""
Tests of the simulations that are shared by all models.
"""

import array
import math
import typing as t
from concurrent.futures import ThreadPoolExecutor

import networkx as nx
import numpy as np
import pytest

from cynetdiff.models import IndependentCascadeModel, LinearThresholdModel
from cynetdiff.utils import (
    networkx_to_ic_model,
    networkx_to_lt_model,
    set_activation_uniformly_random,
)

Model = t.Union[IndependentCascadeModel, LinearThresholdModel]
MODELS = [IndependentCascadeModel, LinearThresholdModel]


def make_model(model_type: t.Type[Model], *, payoffs: bool = False, seed: int = 1) -> Model:
    graph = nx.fast_gnp_random_graph(300, 0.02, seed=1, directed=True)
    set_activation_uniformly_random(graph, range_end=0.3, rng=1)
    if payoffs:
        nx.set_node_attributes(graph, {node: node / 7 for node in graph}, "payoff")

    if model_type is IndependentCascadeModel:
        return networkx_to_ic_model(graph, rng=seed)[0]
    return networkx_to_lt_model(graph, rng=seed)[0]


def test_large_influence_is_exact() -> None:
    # The total over all trials is not representable in single precision.
    graph = nx.path_graph(20_000, create_using=nx.DiGraph)
    nx.set_edge_attributes(graph, 1.0, "activation_prob")
    model, _ = networkx_to_ic_model(graph)
    assert model.compute_marginal_gains([10_000], [0], 2_000) == [10_000.0, 10_000.0]


def test_ic_exact_probabilities() -> None:
    # Node 3 is reached directly, or through at least one of nodes 1 and 2.
    starts = array.array("I", [0, 3, 4, 5])
    edges = array.array("I", [1, 2, 3, 3, 3])
    probs = array.array("f", [0.5, 0.2, 0.1, 0.4, 0.9])
    model = IndependentCascadeModel(starts, edges, activation_probs=probs, rng=1)

    trials = 400_000
    reach_3 = 1 - 0.9 * (1 - 0.5 * 0.4) * (1 - 0.2 * 0.9)
    spread, gain_1, gain_2 = model.compute_marginal_gains([0], [1, 2], trials)

    # More than five standard deviations
    assert math.isclose(spread, 1 + 0.5 + 0.2 + reach_3, abs_tol=0.01)
    assert math.isclose(sum((spread, gain_1, gain_2)), 3 + 1 - 0.9 * 0.6 * 0.1, abs_tol=0.01)

    # The step by step simulation needs to follow the same distribution.
    model.set_seeds([0])
    total = 0
    for _ in range(100_000):
        model.reset_model()
        model.advance_until_completion()
        total += model.get_num_activated_nodes()
    assert math.isclose(total / 100_000, spread, abs_tol=0.02)


def test_lt_exact_probabilities() -> None:
    # Node 2 activates with a probability equal to the influence it receives.
    starts = array.array("I", [0, 2, 3])
    edges = array.array("I", [1, 2, 2])
    influence = array.array("f", [0.5, 0.3, 0.4])
    model = LinearThresholdModel(starts, edges, influence=influence, rng=1)

    spread, gain = model.compute_marginal_gains([0], [1], 400_000)
    assert math.isclose(spread, 1 + 0.5 + 0.5 * 0.7 + 0.5 * 0.3, abs_tol=0.01)
    assert math.isclose(gain, 0.5 + 0.5 * 0.4, abs_tol=0.01)


@pytest.mark.parametrize("activation_prob, expected", [(0.0, 1.0), (1.0, 5.0)])
def test_ic_certain_activation(activation_prob: float, expected: float) -> None:
    starts = array.array("I", [0, 1, 2, 3, 4])
    edges = array.array("I", [1, 2, 3, 4])
    model = IndependentCascadeModel(starts, edges, activation_prob=activation_prob)
    assert model.compute_marginal_gains([0], [], 10_000) == [expected]


@pytest.mark.parametrize("model_type", MODELS)
@pytest.mark.parametrize("payoffs", [True, False])
def test_threads_do_not_change_results(model_type: t.Type[Model], payoffs: bool) -> None:
    results = [
        make_model(model_type, payoffs=payoffs).compute_marginal_gains([0, 1], [2, 3], 1_001, num_threads=num_threads)
        for num_threads in (1, 2, 5)
    ]
    assert results[1] == pytest.approx(results[0], rel=1e-12)
    assert results[2] == pytest.approx(results[0], rel=1e-12)


@pytest.mark.parametrize("model_type", MODELS)
def test_repeated_calls_are_independent(model_type: t.Type[Model]) -> None:
    model = make_model(model_type)
    results = [model.compute_marginal_gains([0, 1], [], 100)[0] for _ in range(20)]
    assert len(set(results)) > 10

    # Setting the same seed should restart the sequence.
    model.set_rng(1)
    assert [model.compute_marginal_gains([0, 1], [], 100)[0] for _ in range(20)] == results


@pytest.mark.parametrize("model_type", MODELS)
def test_marginal_gains_keep_model_state(model_type: t.Type[Model]) -> None:
    model = make_model(model_type)
    model.set_seeds([4, 5])
    model.advance_model()
    activated = list(model.get_activated_nodes())
    model.compute_marginal_gains([0], [1], 100)
    assert list(model.get_activated_nodes()) == activated


@pytest.mark.parametrize("model_type", MODELS)
def test_model_shared_between_threads(model_type: t.Type[Model]) -> None:
    model = make_model(model_type)
    expected = model.compute_marginal_gains([0, 1], [], 50_000)[0]

    with ThreadPoolExecutor(4) as executor:
        results = list(executor.map(lambda _: model.compute_marginal_gains([0, 1], [], 5_000)[0], range(16)))

    assert np.mean(results) == pytest.approx(expected, rel=0.05)


@pytest.mark.parametrize("model_type", MODELS)
def test_newly_activated_nodes(model_type: t.Type[Model]) -> None:
    model = make_model(model_type)
    model.set_seeds([0, 1, 2])
    seen: t.Set[int] = set()

    while newly_activated := set(model.get_newly_activated_nodes()):
        assert not newly_activated & seen
        seen |= newly_activated
        assert seen == set(model.get_activated_nodes())
        assert len(seen) == model.get_num_activated_nodes()
        model.advance_model()


@pytest.mark.parametrize("model_type", MODELS)
def test_duplicate_seeds_count_once(model_type: t.Type[Model]) -> None:
    model = model_type(array.array("I", [0, 0]), array.array("I", []))
    assert model.compute_marginal_gains([0, 0], [1], 10) == [1.0, 1.0]


@pytest.mark.parametrize("model_type", MODELS)
def test_invalid_arguments(model_type: t.Type[Model]) -> None:
    model = make_model(model_type)
    with pytest.raises(ValueError, match="number of trials"):
        model.compute_marginal_gains([0], [], 0)
    with pytest.raises(ValueError, match="number of threads"):
        model.compute_marginal_gains([0], [], 10, num_threads=0)

    with pytest.raises(ValueError, match="Invalid node in edges"):
        model_type(array.array("I", [0, 1]), array.array("I", [1, 2]))
    with pytest.raises(ValueError, match="Invalid start index"):
        model_type(array.array("I", [0, 3]), array.array("I", [1, 0]))
    with pytest.raises(ValueError, match="Invalid start index"):
        model_type(array.array("I", [1, 0]), array.array("I", [1, 0]))


@pytest.mark.parametrize("payoffs", [True, False])
def test_ic_candidate_gains_match_separate_calls(payoffs: bool) -> None:
    # Edges succeed or fail in the same way in every trial, so results are exact.
    graph = nx.fast_gnp_random_graph(300, 0.02, seed=1, directed=True)
    set_activation_uniformly_random(graph, range_end=0.25, rng=1)
    rng = np.random.default_rng(2)
    nx.set_edge_attributes(graph, {edge: rng.random() for edge in graph.edges}, "success_prob")
    if payoffs:
        nx.set_node_attributes(graph, {node: float(node % 9) for node in graph}, "payoff")
    model, _ = networkx_to_ic_model(graph, _include_succcess_prob=True)

    candidates = list(range(2, 300))
    spread, *gains = model.compute_candidate_gains([0, 1], candidates, 3)
    assert spread == model.compute_marginal_gains([0, 1], [], 1)[0]
    assert gains == [model.compute_marginal_gains([0, 1], [node], 1)[1] for node in candidates]
    assert len(set(gains)) > 5


@pytest.mark.parametrize("payoffs", [True, False])
def test_lt_candidate_gains_match_separate_calls(payoffs: bool) -> None:
    model = make_model(LinearThresholdModel, payoffs=payoffs)
    assert isinstance(model, LinearThresholdModel)

    for seed in range(5):
        thresholds = array.array("f", np.random.default_rng(seed).uniform(0.1, 1.0, 300))
        candidates = list(range(2, 300))
        spread, *gains = model.compute_candidate_gains([0, 1], candidates, 3, _node_thresholds=thresholds)

        def separate(new_seeds: t.List[int], thresholds: array.array = thresholds) -> float:
            return model.compute_marginal_gains([0, 1], new_seeds, 1, _node_thresholds=thresholds)[-1]

        assert spread == pytest.approx(separate([]))
        assert gains == pytest.approx([separate([node]) for node in candidates])
        assert len(set(gains)) > 5


@pytest.mark.parametrize("model_type", MODELS)
def test_candidate_gains_distribution(model_type: t.Type[Model]) -> None:
    model = make_model(model_type)
    candidates = list(range(2, 12))
    spread, *gains = model.compute_candidate_gains([0, 1], candidates, 100_000, num_threads=2)
    assert spread == pytest.approx(model.compute_marginal_gains([0, 1], [], 100_000)[0], rel=0.03)

    for node, gain in zip(candidates, gains, strict=True):
        assert gain == pytest.approx(model.compute_marginal_gains([0, 1], [node], 100_000)[1], rel=0.05)


@pytest.mark.parametrize("model_type", MODELS)
def test_candidate_gains_threads_and_state(model_type: t.Type[Model]) -> None:
    results = [
        make_model(model_type, payoffs=True).compute_candidate_gains([0], [1, 2, 3], 1_001, num_threads=num_threads)
        for num_threads in (1, 4)
    ]
    assert results[1] == pytest.approx(results[0], rel=1e-12)

    # Later calls must not be affected by leftovers from undone changes.
    used, unused = make_model(model_type), make_model(model_type)
    used.compute_candidate_gains([0], list(range(1, 300)), 20)
    unused.compute_marginal_gains([0], [], 1)
    assert used.compute_marginal_gains([0], [5], 500) == unused.compute_marginal_gains([0], [5], 500)


@pytest.mark.parametrize("model_type", MODELS)
def test_candidate_gains_edge_cases(model_type: t.Type[Model]) -> None:
    model = make_model(model_type)
    assert len(model.compute_candidate_gains([0], [], 10)) == 1
    assert model.compute_candidate_gains([], [1], 10)[0] == 0.0
    with pytest.raises(ValueError, match="unique"):
        model.compute_candidate_gains([0], [1, 1], 10)
    with pytest.raises(ValueError, match="should not be contained"):
        model.compute_candidate_gains([0], [0], 10)
    with pytest.raises(ValueError, match="Invalid new seed"):
        model.compute_candidate_gains([0], [300], 10)
