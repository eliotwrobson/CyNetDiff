"""
Tests of influence estimates for seeds with activation probabilities, and of NumPy inputs.
"""

import typing as t

import networkx as nx
import numpy as np
import pytest

from cynetdiff.models import IndependentCascadeModel, LinearThresholdModel
from cynetdiff.utils import networkx_to_ic_model, networkx_to_lt_model, set_activation_uniformly_random

Model = t.Union[IndependentCascadeModel, LinearThresholdModel]
MODELS = [IndependentCascadeModel, LinearThresholdModel]


def make_model(model_type: t.Type[Model], *, payoffs: bool = False) -> Model:
    graph = nx.fast_gnp_random_graph(300, 0.02, seed=1, directed=True)
    set_activation_uniformly_random(graph, range_end=0.3, rng=1)
    if payoffs:
        nx.set_node_attributes(graph, {node: node / 7 for node in graph}, "payoff")
    if model_type is IndependentCascadeModel:
        return networkx_to_ic_model(graph, rng=1)[0]
    return networkx_to_lt_model(graph, rng=1)[0]


@pytest.mark.parametrize("model_type", MODELS)
@pytest.mark.parametrize("payoffs", [True, False])
def test_matches_advancing_the_model(model_type: t.Type[Model], payoffs: bool) -> None:
    model = make_model(model_type, payoffs=payoffs)
    seeds = [0, 5, 9, 100, 200]
    seed_probs = [0.1, 0.9, 0.5, 1.0, 0.0]
    influence = model.compute_influence(seeds, 40_000, seed_probs=seed_probs, num_threads=2)

    model.set_seeds(seeds, seed_probs)
    total = 0.0
    for _ in range(40_000):
        model.reset_model()
        model.advance_until_completion()
        total += model.compute_payoffs()
    assert influence == pytest.approx(total / 40_000, rel=0.03)


@pytest.mark.parametrize("model_type", MODELS)
def test_without_probabilities(model_type: t.Type[Model]) -> None:
    # Without probabilities, both functions use the same random numbers.
    seeds = [3, 1, 2]
    expected = make_model(model_type).compute_marginal_gains(seeds, [], 500)[0]
    assert make_model(model_type).compute_influence(seeds, 500) == expected
    assert make_model(model_type).compute_influence([], 10) == 0.0


@pytest.mark.parametrize("model_type", MODELS)
def test_threads_and_arrays_do_not_change_results(model_type: t.Type[Model]) -> None:
    seeds = list(range(0, 300, 3))
    seed_probs = [seed / 300 for seed in seeds]
    expected = make_model(model_type).compute_influence(seeds, 101, seed_probs=seed_probs)
    for num_threads in (1, 4, 200):
        for dtype in (np.int64, np.uint32):
            actual = make_model(model_type).compute_influence(
                np.array(seeds, dtype=dtype), 101, seed_probs=np.array(seed_probs), num_threads=num_threads
            )
            assert actual == pytest.approx(expected, rel=1e-12)


def test_does_not_change_model() -> None:
    model = make_model(IndependentCascadeModel)
    model.set_seeds([1, 2])
    model.compute_influence([3, 4], 10)
    assert set(model.get_activated_nodes()) == {1, 2}
    model.reset_model()
    assert set(model.get_activated_nodes()) == {1, 2}


def test_set_seeds_with_arrays() -> None:
    model = make_model(IndependentCascadeModel)
    # Reversed views are not contiguous.
    model.set_seeds(np.arange(4)[::-1])
    assert list(model.get_activated_nodes()) == [3, 2, 1, 0]
    model.set_seeds(np.arange(4), np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float32))
    assert set(model.get_activated_nodes()) == {0, 2}
    model.set_seeds(np.array([], dtype=np.int64))
    assert model.get_num_activated_nodes() == 0


def test_invalid_arguments() -> None:
    model = make_model(IndependentCascadeModel)
    model.set_seeds([7])

    invalid_seeds: list[t.Any] = [[300], [-1], np.array([300]), np.array([-1]), np.array([0.5]), np.array([[1]])]
    for seeds in invalid_seeds:
        with pytest.raises(ValueError, match="Invalid seed node"):
            model.set_seeds(seeds)
        with pytest.raises(ValueError, match="Invalid seed node"):
            model.compute_influence(seeds, 10)

    invalid_probs: list[t.Any] = [[1.5], np.array([1.5]), np.array([-0.1]), np.array([np.nan]), np.array([1])]
    for seed_probs in invalid_probs:
        with pytest.raises(ValueError, match="Invalid activation probabilit"):
            model.set_seeds([0], seed_probs)
        with pytest.raises(ValueError, match="Invalid activation probabilit"):
            model.compute_influence([0], 10, seed_probs=seed_probs)

    for seed_probs in ([], [0.5, 0.5]):
        with pytest.raises(ValueError, match="for each seed node"):
            model.compute_influence([0], 10, seed_probs=seed_probs)
    with pytest.raises(ValueError, match="number of trials"):
        model.compute_influence([0], 0)
    with pytest.raises(ValueError, match="number of threads"):
        model.compute_influence([0], 10, num_threads=0)

    # Failed calls keep the previous seeds.
    model.reset_model()
    assert set(model.get_activated_nodes()) == {7}
