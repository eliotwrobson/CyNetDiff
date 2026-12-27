import array
import typing as t
from collections.abc import Sequence

import numpy as np

SeedLike = t.Union[int, np.integer, Sequence[int], np.random.SeedSequence]
RNGLike = t.Union[np.random.Generator, np.random.BitGenerator]
RNGType = t.Union[SeedLike, RNGLike, None]

class DiffusionModel:
    """
    Base class for Diffusion Models. This class provides an interface for advancing,
    resetting, and retrieving newly activated nodes. Nodes for the graph of the diffusion
    process have labels in [0, n-1] and the graph is represented in compressed
    sparse row format.
    """

    def set_rng(self, rng: RNGType = None):
        """
        Sets the random number generator for the model. If not set, creates a new generator
        by default.

        Parameters
        ----------
        rng : SeedLike | RNGLike | None
            Random number generator to use for the model.

        Examples
        ----------
        >>> rng_seed = 42
        >>> model.set_rng(rng_seed)
        >>> model.reset_model()
        >>> model.advance_until_completion()
        >>> old_num = model.get_num_activated_nodes()
        >>> model.set_rng(rng_seed)
        >>> model.reset_model()
        >>> model.advance_until_completion()
        >>> old_num == model.get_num_activated_nodes()
        True
        """

    def advance_model(self) -> None:
        """
        Advances the diffusion model by one step. Since these diffusion models
        are progressive, the number of activated nodes cannot decrease.

        Examples
        ----------
        >>> old_num_active = model.get_num_activated_nodes()
        >>> model.advance_model()
        >>> model.get_num_activated_nodes() >= old_num_active
        True
        """

    def reset_model(self) -> None:
        """
        Resets the model to the original set of seed nodes. This is useful if
        running many simulations over the same original seed set. If randomized
        activation is enabled, resetting the model will perform the randomized
        activation step.

        Examples
        ----------
        >>> model.set_seeds([0, 1, 2])
        >>> model.advance_until_completion()
        >>> model.get_num_activated_nodes()
        10
        >>> model.reset_model()
        >>> model.get_num_activated_nodes()
        3
        """

    def advance_until_completion(self) -> None:
        """
        Continuously advances the model until the diffusion process is complete.

        Examples
        ----------
        >>> model.advance_until_completion()
        >>> activated_nodes = model.get_num_activated_nodes()
        >>> model.advance_model()
        >>> activated_nodes == model.get_num_activated_nodes()
        True
        """

    def get_newly_activated_nodes(self) -> t.Generator[int, None, None]:
        """
        A generator yielding the nodes that were newly activated in the last
        iteration of the model. If the model has not yet been run, this is
        just the current seed nodes.

        Yields
        ----------
        int
            The label of a node that was newly activated.

        Examples
        ----------
        >>> model.set_seeds([0, 1, 2])
        >>> set(model.get_newly_activated_nodes())
        {0, 1, 2}
        >>> model.advance_until_completion()
        >>> len(set(model.get_newly_activated_nodes()))
        0
        """

    def set_seeds(self, seeds: t.Iterable[int], seed_probs: t.Optional[t.Iterable[float]] = None) -> None:
        """
        Sets the initial active nodes (seeds) for the diffusion process. Must
        be valid nodes in the graph. If activation probabilities are set, they
        represent the probability of activation for each seed node. Must be
        in the range [0.0, 1.0].

        Parameters
        ----------
        seeds : Iterable[int]
            Seeds to set as initially active. NumPy arrays are much faster for many seeds.

        seed_probs : Optional[Iterable[float]]
            Activation probabilities for each seed node. Can also be a NumPy array.
            Entries must be in the range [0.0, 1.0]. Length must be equal to seeds.
            If not set, seeds are always active.

        Raises
        ------
        ValueError
            If a node in the seed set is invalid (not in the graph).

        Examples
        ----------
        >>> model.set_seeds([0, 1, 2])
        >>> set(model.get_activated_nodes())
        {0, 1, 2}
        """

    def compute_influence(
        self,
        seeds: t.Iterable[int],
        num_trials: int,
        *,
        seed_probs: t.Optional[t.Iterable[float]] = None,
        num_threads: int = 1,
    ) -> float:
        """
        Computes the average influence of the given seeds, which can be active with some
        probability only. This is much faster than a loop that advances the model, and does
        not change the seeds or activated nodes of the model. Uses payoffs if set, otherwise
        the number of activated nodes.

        Parameters
        ----------
        seeds : Iterable[int]
            The seeds. Can be empty. NumPy arrays are much faster for many seeds.
        num_trials : int
            Number of randomized trials to run. Must be at least 1.
        seed_probs : Optional[Iterable[float]]
            Activation probabilities for each seed node, which are independent of each other.
            Entries must be in the range [0.0, 1.0]. Length must be equal to seeds.
            If not set, seeds are always active.
        num_threads : int, optional
            Number of threads to distribute the trials over. Defaults to 1. This does not
            affect which random numbers are used, so results are the same up to rounding.

        Returns
        ----------
        float
            The average influence.

        Raises
        ------
        ValueError
            If a seed is not in the graph, or an activation probability is invalid.

        Examples
        ----------
        >>> model.compute_influence([0, 1, 2], 100)
        3.0
        >>> model.compute_influence([0, 1, 2], 100, seed_probs=[1.0, 1.0, 0.0])
        2.0
        """

    def get_num_activated_nodes(self) -> int:
        """
        Returns the total number of activated nodes in the model.

        Returns
        ----------
        int
            Total number of activated nodes.

        Examples
        ----------
        >>> model.set_seeds([0, 1, 2])
        >>> model.get_num_activated_nodes()
        3
        """

    def get_activated_nodes(self) -> t.Generator[int, None, None]:
        """
        Yields all activated nodes.

        Yields
        ----------
        int
            All of the currently activated nodes.

        Examples
        ----------
        >>> model.set_seeds([0, 1, 2])
        >>> for node in model.get_activated_nodes():
        ...     print(node)
        0
        1
        2
        """

    def compute_payoffs(self) -> float:
        """
        Computes the payoffs of each active node.
        Payoffs are defaulted to 1.0 if not set.

        Returns
        ----------
        float
            Sum of payoffs for all activated nodes.

        Examples
        ----------
        >>> model.set_seeds([0, 1, 2])
        >>> model.compute_payoffs()
        3.0
        """

class IndependentCascadeModel(DiffusionModel):
    """
    A Diffusion Model representing the Independent Cascade process. This class is a
    subclass of the DiffusionModel and provides specific implementations for the
    Independent Cascade diffusion process.

    Parameters
    ----------
    starts : array.array
        An array of start indices for each node's edges in the edge array. Type
        of array elements must be `unsigned int`.
    edges : array.array
        An array of edges represented as integer indices of nodes. Type
        of array elements must be `unsigned int`.
    payoffs : array.array
        An array of payoffs for each node if activated. Type of array elements must be `float`.
    activation_prob : float, optional
        Uniform activation probability for the Independent Cascade model.
        Defaults to `0.1`. Should not be set if `activation_probs` is set.
        Must be in [`0.0`,`1.0`].
    activation_probs : array.array, optional
        Set individual activation probabilities for the Independent Cascade model.
        Overrides `activation_prob`. Array elements must be `float`s in [`0.0`,`1.0`].
    rng : np.random.Generator | np.random.BitGenerator | None, optional
        Random number generator to use for the model.
        If not set, creates a new generator by default.
    _edge_probabilities : array.array, optional
        An array of success probabilities for each edge, default is None.
    """

    def __init__(
        self,
        starts: array.array,
        edges: array.array,
        *,
        activation_prob: float = 0.1,
        activation_probs: t.Optional[array.array] = None,
        payoffs: t.Optional[array.array] = None,
        rng: RNGType = None,
        _edge_probabilities: t.Optional[array.array] = None,
    ) -> None: ...
    def compute_marginal_gains(
        self, seed_set: t.Iterable[int], new_seeds: t.List[int], num_trials: int, *, num_threads: int = 1
    ) -> t.List[float]:
        """
        Computes the marginal gain of adding each seed in new_seeds on top of the original seed_set.
        Averages over num_trials number of randomized activations. Scores are computed using payoffs
        if set, otherwise the number of activated nodes is used.

        To compare candidates for the next seed, use `compute_candidate_gains` instead of calling this
        once for each candidate, which simulates seed_set again every time. For greedy algorithms,
        `IncrementalSimulator` is even faster.

        Parameters
        ----------
        seed_set : Iterable[int]
            An iterable representing the current seed set. Can be empty.
        new_seeds : List[int]
            New seeds to compute marginal gains on. Can be empty.
        num_trials : int
            Number of randomized trials to run. Must be at least 1.
        num_threads : int, optional
            Number of threads to distribute the trials over. Defaults to 1. This does not
            affect which random numbers are used, so results are the same up to rounding.

        Returns
        ----------
        List[float]
            List containing computed marginal gains. First entry is average influence of the
            starting seed set. Following entries are marginal gains with the addition of vertices
            from new_seeds in order. Has length len(new_seeds)+1.

        Examples
        ----------
        >>> model.compute_marginal_gains([0, 1, 2], [3, 4], 100)
        [3.0, 1.0, 1.0]
        """

    def compute_candidate_gains(
        self,
        seed_set: t.Iterable[int],
        candidates: t.List[int],
        num_trials: int,
        *,
        num_threads: int = 1,
    ) -> t.List[float]:
        """
        Computes the marginal gain of adding each candidate to the original seed_set. Unlike
        `compute_marginal_gains`, candidates are not added on top of each other. This is much
        faster than a separate call for each candidate, since the diffusion process starting
        at seed_set is only simulated once per trial.

        Every gain is estimated from all trials, but the estimates of different candidates are
        not independent of each other, as they share these simulations.

        If the seed set grows over time, as in greedy algorithms, use `IncrementalSimulator`, which
        does not simulate previous seeds again.

        Parameters
        ----------
        seed_set : Iterable[int]
            An iterable representing the current seed set. Can be empty.
        candidates : List[int]
            Nodes to compute marginal gains for. Can be empty.
        num_trials : int
            Number of randomized trials to run. Must be at least 1.
        num_threads : int, optional
            Number of threads to distribute the trials over. Defaults to 1. This does not
            affect which random numbers are used, so results are the same up to rounding.

        Returns
        ----------
        List[float]
            List containing computed marginal gains. First entry is average influence of the
            seed set. Following entries are the marginal gains of each candidate in order.
            Has length len(candidates)+1.

        Examples
        ----------
        >>> model.compute_candidate_gains([0, 1, 2], [3, 4], 100)
        [3.0, 1.0, 1.0]
        """

class LinearThresholdModel(DiffusionModel):
    """
    A Diffusion Model representing the Linear Threshold process. This class is a
    subclass of the DiffusionModel and provides specific implementations for the
    Linear Threshold diffusion process.

    Parameters
    ----------
    starts : array.array
        An array of start indices for each node's edges in the edge array. Type
        of array elements must be `unsigned int`.
    edges : array.array
        An array of edges represented as integer indices of nodes. Type
        of array elements must be `unsigned int`.
    payoffs : array.array
        An array of payoffs for each node if activated. Type of array elements must be `float`.
    influence : array.array, optional
        An array of influence values for each edge. Array elements must be
        `float`s in [`0.0`,`1.0`]. If not set, the inverse of the in-degree of a node
        is used for the influence.
    rng : np.random.Generator | np.random.BitGenerator | None, optional
        Random number generator to use for the model. If not set, creates a new generator by default.
    """

    def __init__(
        self,
        starts: array.array,
        edges: array.array,
        *,
        payoffs: t.Optional[array.array] = None,
        influence: t.Optional[array.array] = None,
        rng: RNGType = None,
    ) -> None: ...
    def _assign_thresholds(self, node_thresholds: array.array) -> None:
        """
        Assigns activation thresholds from the given array. Should mainly be used for
        testing.
        """
        ...

    def compute_marginal_gains(
        self,
        seed_set: t.Iterable[int],
        new_seeds: t.List[int],
        num_trials: int,
        *,
        num_threads: int = 1,
        _node_thresholds: t.Optional[array.array] = None,
    ) -> t.List[float]:
        """
        Computes the marginal gain of adding each seed in new_seeds on top of the original seed_set.
        Averages over num_trials number of randomized activations. Scores are computed using payoffs
        if set, otherwise the number of activated nodes is used.

        To compare candidates for the next seed, use `compute_candidate_gains` instead of calling this
        once for each candidate, which simulates seed_set again every time.

        Parameters
        ----------
        seed_set : Iterable[int]
            An iterable representing the current seed set. Can be empty.
        new_seeds : List[int]
            New seeds to compute marginal gains on. Can be empty.
        num_trials : int
            Number of randomized trials to run. Must be at least 1.
        num_threads : int, optional
            Number of threads to distribute the trials over. Defaults to 1. This does not
            affect which random numbers are used, so results are the same up to rounding.

        Returns
        ----------
        List[float]
            List containing computed marginal gains. First entry is average influence of the
            starting seed set. Following entries are marginal gains with the addition of vertices
            from new_seeds in order. Has length len(new_seeds)+1.

        Examples
        ----------
        >>> model.compute_marginal_gains([0, 1, 2], [3, 4], 100)
        [3.0, 1.0, 1.0]
        """

    def compute_candidate_gains(
        self,
        seed_set: t.Iterable[int],
        candidates: t.List[int],
        num_trials: int,
        *,
        num_threads: int = 1,
        _node_thresholds: t.Optional[array.array] = None,
    ) -> t.List[float]:
        """
        Computes the marginal gain of adding each candidate to the original seed_set. Unlike
        `compute_marginal_gains`, candidates are not added on top of each other. This is much
        faster than a separate call for each candidate, since the diffusion process starting
        at seed_set is only simulated once per trial.

        Every gain is estimated from all trials, but the estimates of different candidates are
        not independent of each other, as they share these simulations.

        Parameters
        ----------
        seed_set : Iterable[int]
            An iterable representing the current seed set. Can be empty.
        candidates : List[int]
            Nodes to compute marginal gains for. Can be empty.
        num_trials : int
            Number of randomized trials to run. Must be at least 1.
        num_threads : int, optional
            Number of threads to distribute the trials over. Defaults to 1. This does not
            affect which random numbers are used, so results are the same up to rounding.

        Returns
        ----------
        List[float]
            List containing computed marginal gains. First entry is average influence of the
            seed set. Following entries are the marginal gains of each candidate in order.
            Has length len(candidates)+1.

        Examples
        ----------
        >>> model.compute_candidate_gains([0, 1, 2], [3, 4], 100)
        [3.0, 1.0, 1.0]
        """

class IncrementalSimulator:
    """
    Computes marginal gains for a set of seeds that grows over time, as in greedy algorithms
    for influence maximization. The state of every simulation is kept, so the diffusion
    process of each seed is only simulated once. This can be much faster than
    `compute_candidate_gains` of the model, which simulates it again in every call.

    Only supports the Independent Cascade model. Uses the random number generator of the model,
    but does not change its seeds or activated nodes. All gains are estimated using the same
    simulations of the seeds, so their errors are not independent of each other.

    Needs one bit of memory per node for each trial, e.g. 125 MB for 1,000,000 nodes and 1,000
    trials. An instance must not be used by several threads at once. Use the `num_threads`
    arguments instead.

    Parameters
    ----------
    model : IndependentCascadeModel
        The model to simulate.
    num_trials : int
        Number of randomized trials to run. Must be at least 1.

    Examples
    ----------
    >>> simulator = IncrementalSimulator(model, 1_000)
    >>> gains = simulator.compute_gains([0, 1, 2])
    >>> simulator.add_seed(gains.index(max(gains)))
    4.21
    >>> simulator.compute_gains([3, 4])
    [1.35, 2.08]
    """

    def __init__(self, model: IndependentCascadeModel, num_trials: int) -> None: ...
    @property
    def model(self) -> IndependentCascadeModel:
        """The model that is simulated."""

    @property
    def num_trials(self) -> int:
        """The number of randomized trials."""

    @property
    def seeds(self) -> t.List[int]:
        """The seeds in the order in which they were added."""

    @property
    def influence(self) -> float:
        """
        The average influence of the current seeds. Computed using payoffs if set, otherwise
        the number of activated nodes is used.
        """

    def compute_gains(self, candidates: t.Iterable[int], *, num_threads: int = 1) -> t.List[float]:
        """
        Computes the marginal gain of adding each candidate to the current seeds. Candidates
        are not added on top of each other, and the seeds do not change.

        Parameters
        ----------
        candidates : Iterable[int]
            Nodes to compute marginal gains for. Must not contain current seeds. Can be empty.
        num_threads : int, optional
            Number of threads to distribute the trials over. Defaults to 1. This does not
            affect which random numbers are used, so results are the same up to rounding.

        Returns
        ----------
        List[float]
            The marginal gain of each candidate in order. Unlike the result of
            `compute_candidate_gains`, this does not start with the influence of the seeds.

        Raises
        ------
        ValueError
            If a candidate is not in the graph, or is already a seed.

        Examples
        ----------
        >>> simulator.compute_gains([3, 4])
        [1.35, 2.08]
        """

    def add_seed(self, seed: int, *, num_threads: int = 1) -> float:
        """
        Adds a node to the seeds, and simulates its diffusion process in every trial.

        Parameters
        ----------
        seed : int
            The node to add. Must not be a seed already.
        num_threads : int, optional
            Number of threads to distribute the trials over. Defaults to 1. This does not
            affect which random numbers are used, so results are the same up to rounding.

        Returns
        ----------
        float
            The marginal gain of the seed. This is a new estimate, so it can differ from the
            result of `compute_gains`.

        Raises
        ------
        ValueError
            If the node is not in the graph, or is already a seed.

        Examples
        ----------
        >>> gain = simulator.add_seed(3)
        >>> simulator.seeds
        [3]
        """

class ReverseReachableSets:
    """
    Estimates the influence of seeds that are active with given probabilities, using a fixed
    collection of random reverse reachable sets. Each of them contains the nodes that would
    activate a random node.

    The sets do not depend on the seeds, so the same collection can be used for any number of
    different seed probabilities. This is much faster than separate simulations. Differences
    between these estimates are also more accurate, as they share the same random numbers.
    Seeds that were chosen using a collection should be evaluated using a different one, since
    the estimate of their influence is too large otherwise.

    Only supports the Independent Cascade model. Uses the random number generator of the model.
    Needs four bytes of memory for each node in each set.

    Parameters
    ----------
    model : IndependentCascadeModel
        The model to use. If payoffs are set, they must not be negative.
    num_sets : int
        Number of sets to sample. Must be at least 1.
    num_threads : int, optional
        Number of threads used to sample the sets. Defaults to 1. Does not affect the sets.

    Examples
    ----------
    >>> rr_sets = ReverseReachableSets(model, 100_000)
    >>> seed_probs = np.full(num_nodes, 0.1)
    >>> rr_sets.compute_influence(seed_probs)
    25.31
    >>> best_node = rr_sets.compute_gains(seed_probs).argmax()
    """

    def __init__(self, model: IndependentCascadeModel, num_sets: int, *, num_threads: int = 1) -> None: ...
    @property
    def num_sets(self) -> int:
        """The number of sets."""

    @property
    def total_size(self) -> int:
        """The total number of nodes in all sets."""

    def compute_influence(self, seed_probs: t.Iterable[float], *, num_threads: int = 1) -> float:
        """
        Estimates the influence if every node is a seed with the given probability,
        independently of each other. Computed using payoffs if set, otherwise the number of
        activated nodes is used.

        Parameters
        ----------
        seed_probs : Iterable[float]
            The probability of each node in the graph, in order. NumPy arrays are much faster.
        num_threads : int, optional
            Number of threads to use. Defaults to 1. Results are the same up to rounding.

        Returns
        ----------
        float
            The estimated influence.

        Raises
        ------
        ValueError
            If a probability is invalid, or their number is not the number of nodes.
        """

    def compute_gains(self, seed_probs: t.Iterable[float], *, num_threads: int = 1) -> np.ndarray:
        """
        Estimates the difference in influence between each node always being a seed, and never
        being a seed. All other nodes are seeds with the given probabilities.

        The influence is linear in the probability of a single node, so this is also the
        partial derivative of the influence with respect to that probability.

        Parameters
        ----------
        seed_probs : Iterable[float]
            The probability of each node in the graph, in order. NumPy arrays are much faster.
        num_threads : int, optional
            Number of threads to use. Defaults to 1. Results are the same up to rounding.

        Returns
        ----------
        np.ndarray
            The estimated gain of each node, in order.

        Raises
        ------
        ValueError
            If a probability is invalid, or their number is not the number of nodes.
        """
