# cython: boundscheck=False, wraparound=False, initializedcheck=False

# Start with imports
from concurrent.futures import ThreadPoolExecutor

from cpython cimport array
from libc.stdint cimport uint64_t
from libcpp.algorithm cimport fill
from libcpp.vector cimport vector as cvector

cimport cython

import numpy as np


# Random number generation. The simulations spend much of their time on this, so use a
# small generator that the compiler can inline. The seed always comes from numpy.
cdef inline uint64_t splitmix64(uint64_t* state) noexcept nogil:
    cdef uint64_t z

    state[0] += 0x9E3779B97F4A7C15ULL
    z = state[0]
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL
    return z ^ (z >> 31)


cdef inline RandomState make_random_state(uint64_t seed, uint64_t stream) noexcept nogil:
    # Hash the stream first, so that the states of different streams are unrelated.
    cdef RandomState result
    cdef uint64_t state = seed ^ splitmix64(&stream)

    for i in range(4):
        result.s[i] = splitmix64(&state)

    return result


cdef inline uint64_t rotate_left(uint64_t x, int k) noexcept nogil:
    return (x << k) | (x >> (64 - k))


cdef inline uint64_t next_random(RandomState* state) noexcept nogil:
    # xoshiro256++ by David Blackman and Sebastiano Vigna, https://prng.di.unimi.it
    cdef uint64_t* s = state.s
    cdef uint64_t result = rotate_left(s[0] + s[3], 23) + s[0]
    cdef uint64_t t = s[1] << 17

    s[2] ^= s[0]
    s[3] ^= s[1]
    s[1] ^= s[2]
    s[0] ^= s[3]
    s[2] ^= t
    s[3] = rotate_left(s[3], 45)

    return result


cdef inline double random_uniform(RandomState* state) noexcept nogil:
    # Uniformly distributed over [0, 1), with 53 random bits
    return <double>(next_random(state) >> 11) * (1.0 / 9007199254740992.0)


# Sets of nodes, stored using one bit per node.
cdef inline bint get_bit(const uint64_t* bits, unsigned int i) noexcept nogil:
    return (bits[i >> 6] >> (i & 63)) & 1


cdef inline void set_bit(uint64_t* bits, unsigned int i) noexcept nogil:
    bits[i >> 6] |= <uint64_t>1 << (i & 63)


cdef inline void clear_bit(uint64_t* bits, unsigned int i) noexcept nogil:
    bits[i >> 6] &= ~(<uint64_t>1 << (i & 63))


@cython.final
cdef class Cascade:
    def __cinit__(self, size_t num_nodes, bint has_thresholds):
        self.last_active.resize(num_nodes, 0)
        self.active.resize(num_nodes)
        self.epoch = 0

        if has_thresholds:
            self.thresholds.resize(num_nodes)

        self.start()

    cdef void start(self) noexcept nogil:
        self.epoch += 1

        # The epoch overflowed, so entries from old processes could look current.
        if self.epoch == 0:
            fill(self.last_active.begin(), self.last_active.end(), 0)
            for i in range(self.thresholds.size()):
                self.thresholds[i].last_used = 0
            self.epoch = 1

        self.num_active = 0
        self.newly_active = 0
        self.record_changes = False
        self.changes.clear()

    cdef inline void activate(self, unsigned int node) noexcept nogil:
        if self.last_active[node] != self.epoch:
            self.last_active[node] = self.epoch
            self.active[self.num_active] = node
            self.num_active += 1

    cdef void undo(self, size_t num_active) noexcept nogil:
        # Deactivates all but the first num_active nodes, which must be the ones that were
        # active when record_changes was set. Thresholds that were drawn since then are
        # kept, as they do not depend on which nodes are active.
        cdef ReceivedInfluence change
        cdef size_t i

        for i in range(num_active, self.num_active):
            # The epoch is never zero.
            self.last_active[self.active[i]] = 0

        self.num_active = num_active
        self.newly_active = num_active

        while self.changes.size() > 0:
            change = self.changes.back()
            self.changes.pop_back()
            self.thresholds[change.node].received = change.received


def _parse_nodes(nodes, size_t n, str name):
    # Returns an array of nodes, after checking that all of them are in the graph.
    if isinstance(nodes, np.ndarray):
        if nodes.ndim != 1 or not np.issubdtype(nodes.dtype, np.integer):
            raise ValueError(f"Invalid {name}s. Arrays must be one-dimensional and contain integers.")
        # Checking the smallest and largest value is much faster than a loop.
        invalid = [node for node in (nodes.min(), nodes.max()) if not 0 <= node < n] if nodes.size else []
    else:
        nodes = list(nodes)
        invalid = [node for node in nodes if not (isinstance(node, int) and 0 <= node < n)]

    if invalid:
        raise ValueError(f"Invalid {name}: {invalid[0]}. Must be in the range [0, {n-1}]")

    return np.array(nodes, dtype=np.uintc)


def _parse_probs(probs):
    # Returns an array of probabilities, after checking that all of them are valid.
    if isinstance(probs, np.ndarray):
        if probs.ndim != 1 or not np.issubdtype(probs.dtype, np.floating):
            raise ValueError("Invalid activation probabilities. Arrays must be one-dimensional and contain floats.")
        # The condition is written such that NaN is invalid.
        invalid = probs[~((probs >= 0.0) & (probs <= 1.0))]
    else:
        probs = list(probs)
        invalid = [prob for prob in probs if not (isinstance(prob, float) and 0.0 <= prob <= 1.0)]

    if len(invalid) > 0:
        raise ValueError(f"Invalid activation probability: {invalid[0]}. Must be in the range [0.0, 1.0]")

    return np.array(probs, dtype=np.float64)


def _parse_seeds(seeds, seed_probs, size_t n):
    seeds = _parse_nodes(seeds, n, "seed node")

    if seed_probs is not None:
        seed_probs = _parse_probs(seed_probs)
        if len(seeds) != len(seed_probs):
            raise ValueError("Activation probabilities must be provided for each seed node.")

    return seeds, seed_probs


def _run_in_threads(function, size_t num_items, num_threads):
    # Calls function(first, last) for ranges that cover all items, and returns the results.
    if num_threads < 1:
        raise ValueError(f"Invalid number of threads: {num_threads}. Must be at least 1.")

    num_threads = min(num_threads, num_items)
    if num_threads <= 1:
        return [function(0, num_items)]

    bounds = [num_items * i // num_threads for i in range(num_threads + 1)]
    with ThreadPoolExecutor(num_threads) as executor:
        return list(executor.map(function, bounds[:-1], bounds[1:]))


# First, the DiffusionModel base class
cdef class DiffusionModel:
    def set_rng(self, rng = None):
        generator = np.random.default_rng(rng)
        self.random_state = make_random_state(
            generator.integers(2**64, dtype=np.uint64), 0
        )

    def get_newly_activated_nodes(self):
        cdef size_t i
        for i in range(self.cascade.newly_active, self.cascade.num_active):
            yield self.cascade.active[i]

    def get_activated_nodes(self):
        cdef size_t i
        for i in range(self.cascade.num_active):
            yield self.cascade.active[i]

    def get_num_activated_nodes(self):
        return self.cascade.num_active

    def compute_payoffs(self):
        return self._sum_payoffs(self.cascade, 0)

    cdef Cascade _make_cascade(self):
        raise NotImplementedError

    cdef void _advance(self, Cascade cascade, RandomState* random_state) noexcept nogil:
        # Function used to advance a process by one time step.
        pass

    cdef void _set_thresholds(self, Cascade cascade, const float[:] node_thresholds) noexcept nogil:
        pass

    def _init_graph(self):
        # The simulations use nodes as indices without any further checks.
        cdef unsigned int n = len(self.starts)
        cdef unsigned int m = len(self.edges)
        cdef unsigned int previous = 0

        for start in self.starts:
            if not previous <= start <= m:
                raise ValueError(
                    f"Invalid start index: {start}. Must be non-decreasing and at most {m}."
                )
            previous = start

        cdef unsigned int i
        for i in range(m):
            if self.edges[i] >= n:
                raise ValueError(
                    f"Invalid node in edges: {self.edges[i]}. Must be in the range [0, {n-1}]"
                )

        self._spare_cascades = []
        self.cascade = self._make_cascade()

    def set_seeds(self, seeds, seed_probs=None):
        cdef const unsigned int[::1] seeds_view
        cdef const double[::1] probs_view
        cdef size_t i

        seeds, seed_probs = _parse_seeds(seeds, seed_probs, len(self.starts))
        seeds_view = seeds

        self.original_seeds.clear()
        self.seed_probs.clear()

        for i in range(seeds_view.shape[0]):
            self.original_seeds.push_back(seeds_view[i])

        if seed_probs is not None:
            probs_view = seed_probs
            for i in range(probs_view.shape[0]):
                self.seed_probs.push_back(probs_view[i])

        self.reset_model()

    def compute_influence(self, seeds, num_trials, *, seed_probs=None, num_threads=1):
        if num_trials < 1:
            raise ValueError(f"Invalid number of trials: {num_trials}. Must be at least 1.")

        seeds, seed_probs = _parse_seeds(seeds, seed_probs, len(self.starts))
        random_seed = next_random(&self.random_state)

        def compute_total(first_trial, last_trial):
            return self._compute_influence_total(seeds, seed_probs, random_seed, first_trial, last_trial)

        return sum(_run_in_threads(compute_total, num_trials, num_threads)) / num_trials

    def _compute_influence_total(self, seeds, seed_probs, random_seed, first_trial, last_trial):
        cdef const unsigned int[::1] seeds_view = seeds
        cdef const double[::1] probs_view = seed_probs
        cdef uint64_t seed = random_seed
        cdef uint64_t first = first_trial
        cdef uint64_t last = last_trial
        cdef Cascade cascade
        cdef double total

        # Several threads can use the same model, so each needs its own cascade.
        try:
            cascade = self._spare_cascades.pop()
        except IndexError:
            cascade = self._make_cascade()

        with nogil:
            total = self._run_influence_trials(cascade, seeds_view, probs_view, seed, first, last)

        self._spare_cascades.append(cascade)

        return total

    cdef double _run_influence_trials(
        self,
        Cascade cascade,
        const unsigned int[::1] seeds,
        const double[::1] seed_probs,
        uint64_t random_seed,
        uint64_t first_trial,
        uint64_t last_trial,
    ) noexcept nogil:
        cdef RandomState random_state
        cdef double total = 0.0
        cdef uint64_t trial
        cdef size_t i

        for trial in range(first_trial, last_trial):
            # The results do not depend on how the trials are distributed over threads.
            random_state = make_random_state(random_seed, trial)
            cascade.start()

            for i in range(<size_t>seeds.shape[0]):
                if seed_probs is None or random_uniform(&random_state) < seed_probs[i]:
                    cascade.activate(seeds[i])

            while cascade.newly_active < cascade.num_active:
                self._advance(cascade, &random_state)

            total += self._sum_payoffs(cascade, 0)

        return total

    cpdef void reset_model(self):
        cdef size_t i

        self.cascade.start()

        for i in range(self.original_seeds.size()):
            if (
                self.seed_probs.size() == 0
                or random_uniform(&self.random_state) < self.seed_probs[i]
            ):
                self.cascade.activate(self.original_seeds[i])

    cpdef void advance_model(self):
        self._advance(self.cascade, &self.random_state)

    cpdef void advance_until_completion(self):
        while self.cascade.newly_active < self.cascade.num_active:
            self._advance(self.cascade, &self.random_state)

    cdef double _sum_payoffs(self, Cascade cascade, size_t first) noexcept nogil:
        # Total payoff of all active nodes, except for the ones activated before first.
        cdef double result = 0.0
        cdef size_t i

        if self.payoffs is None:
            return <double>(cascade.num_active - first)

        for i in range(first, cascade.num_active):
            result += self.payoffs[cascade.active[i]]

        return result

    cdef void _run_trials(
        self,
        Cascade cascade,
        const cvector[unsigned int]& seeds,
        const cvector[unsigned int]& new_seeds,
        uint64_t random_seed,
        uint64_t first_trial,
        uint64_t last_trial,
        const float[:] node_thresholds,
        bint cumulative,
        cvector[double]& totals,
    ) noexcept nogil:
        # If cumulative is set, new seeds are added on top of the previous ones. Otherwise,
        # each of them is added to the original seeds only.
        cdef RandomState random_state
        cdef uint64_t trial
        cdef size_t num_before
        cdef size_t i

        for trial in range(first_trial, last_trial):
            # Every trial has its own random numbers, so the results do not depend on
            # how the trials are distributed over threads.
            random_state = make_random_state(random_seed, trial)
            cascade.start()

            if node_thresholds is not None:
                self._set_thresholds(cascade, node_thresholds)

            for i in range(seeds.size()):
                cascade.activate(seeds[i])

            for i in range(new_seeds.size() + 1):
                num_before = cascade.num_active

                # There is no marginal gain if the new seed is already active.
                if i > 0:
                    cascade.activate(new_seeds[i - 1])
                else:
                    num_before = 0

                while cascade.newly_active < cascade.num_active:
                    self._advance(cascade, &random_state)

                totals[i] += self._sum_payoffs(cascade, num_before)

                if not cumulative:
                    if i > 0:
                        cascade.undo(num_before)
                    cascade.record_changes = True

    def _compute_totals(self, seed_set, new_seeds, random_seed, first_trial, last_trial, node_thresholds, cumulative):
        cdef cvector[unsigned int] seeds = seed_set
        cdef cvector[unsigned int] new_seeds_vec = new_seeds
        cdef cvector[double] totals = cvector[double](new_seeds_vec.size() + 1, 0.0)
        cdef uint64_t seed = random_seed
        cdef uint64_t first = first_trial
        cdef uint64_t last = last_trial
        cdef const float[:] thresholds = node_thresholds
        cdef bint is_cumulative = cumulative
        cdef Cascade cascade

        # Several threads can use the same model, so each needs its own cascade.
        try:
            cascade = self._spare_cascades.pop()
        except IndexError:
            cascade = self._make_cascade()

        with nogil:
            self._run_trials(
                cascade, seeds, new_seeds_vec, seed, first, last, thresholds, is_cumulative, totals
            )

        self._spare_cascades.append(cascade)

        return totals

    def _compute_gains(self, seed_set, new_seeds, num_trials, num_threads, node_thresholds, cumulative):
        n = len(self.starts)

        seed_set = list(seed_set)
        new_seeds = list(new_seeds)
        new_seeds_set = set(new_seeds)

        if len(new_seeds) != len(new_seeds_set):
            raise ValueError(
                "New seeds set must have all unique elements."
            )

        for seed in seed_set:
            if not (isinstance(seed, int) and 0 <= seed < n):
                raise ValueError(
                    f"Invalid seed node: {seed}. Must be in the range [0, {n-1}]"
                )
            elif seed in new_seeds_set:
                raise ValueError(
                    f"New seed {seed} should not be contained within the seed set."
                )

        for new_seed in new_seeds:
            if not (isinstance(new_seed, int) and 0 <= new_seed < n):
                raise ValueError(
                    f"Invalid new seed {new_seed}. "
                    f"Must be integer in the range [0, {n-1}]"
                )

        if num_trials < 1:
            raise ValueError(f"Invalid number of trials: {num_trials}. Must be at least 1.")

        if num_threads < 1:
            raise ValueError(f"Invalid number of threads: {num_threads}. Must be at least 1.")

        if node_thresholds is not None:
            assert n == len(node_thresholds)

        random_seed = next_random(&self.random_state)
        num_threads = min(num_threads, num_trials)

        if num_threads == 1:
            totals = self._compute_totals(
                seed_set, new_seeds, random_seed, 0, num_trials, node_thresholds, cumulative
            )
        else:
            bounds = [num_trials * i // num_threads for i in range(num_threads + 1)]

            with ThreadPoolExecutor(num_threads) as executor:
                futures = [
                    executor.submit(
                        self._compute_totals,
                        seed_set,
                        new_seeds,
                        random_seed,
                        bounds[i],
                        bounds[i + 1],
                        node_thresholds,
                        cumulative,
                    )
                    for i in range(num_threads)
                ]
                results = [future.result() for future in futures]

            totals = [sum(values) for values in zip(*results, strict=True)]

        return [total / num_trials for total in totals]


# IC Model
cdef class IndependentCascadeModel(DiffusionModel):
    # Functions that interface with the Python side of things
    def __cinit__(
        self,
        unsigned int[:] starts not None,
        unsigned int[:] edges not None,
        *,
        double activation_prob = 0.1,
        float[:] activation_probs = None,
        float[:] payoffs = None,
        float[:] _edge_probabilities = None,
        rng = None,
    ):

        self.starts = starts
        self.edges = edges
        self.activation_prob = activation_prob
        self.activation_probs = activation_probs
        self.payoffs = payoffs

        self.set_rng(rng)

        self._edge_probabilities = _edge_probabilities

        if self._edge_probabilities is not None:
            assert len(self.edges) == len(self._edge_probabilities)

        if self.activation_probs is not None:
            assert len(self.edges) == len(self.activation_probs)

        if self.payoffs is not None:
            assert len(self.starts) == len(self.payoffs)

        self._init_graph()

    cdef Cascade _make_cascade(self):
        return Cascade(len(self.starts), False)

    def compute_marginal_gains(self, seed_set, new_seeds, num_trials, *, num_threads=1):
        return self._compute_gains(seed_set, new_seeds, num_trials, num_threads, None, True)

    def compute_candidate_gains(self, seed_set, candidates, num_trials, *, num_threads=1):
        return self._compute_gains(seed_set, candidates, num_trials, num_threads, None, False)

    cdef void _advance(self, Cascade cascade, RandomState* random_state) noexcept nogil:
        # Copy everything used in the loop, so that the compiler does not need to assume
        # that writing to the arrays below could change it.
        cdef const unsigned int* starts = &self.starts[0]
        cdef const unsigned int* edges = &self.edges[0]
        cdef const float* activation_probs = NULL
        cdef const float* edge_probabilities = NULL
        cdef float activation_prob = self.activation_prob
        cdef size_t last_node = self.starts.shape[0] - 1
        cdef size_t num_edges = self.edges.shape[0]

        cdef unsigned int* last_active = cascade.last_active.data()
        cdef unsigned int* active = cascade.active.data()
        cdef unsigned int epoch = cascade.epoch
        cdef size_t num_active = cascade.num_active
        cdef RandomState rng = random_state[0]

        # Working variables
        cdef double value
        cdef unsigned int node
        cdef unsigned int child
        cdef size_t range_end
        cdef size_t i
        cdef size_t j

        if self.activation_probs is not None:
            activation_probs = &self.activation_probs[0]
        if self._edge_probabilities is not None:
            edge_probabilities = &self._edge_probabilities[0]

        for i in range(cascade.newly_active, cascade.num_active):
            node = active[i]
            range_end = starts[node + 1] if node < last_node else num_edges

            for j in range(starts[node], range_end):
                if activation_probs != NULL:
                    activation_prob = activation_probs[j]

                # NOTE don't need to store random number since only one is drawn for each edge.
                if edge_probabilities == NULL:
                    value = random_uniform(&rng)
                    if value >= activation_prob:
                        continue
                elif edge_probabilities[j] > activation_prob:
                    continue

                child = edges[j]
                if last_active[child] != epoch:
                    last_active[child] = epoch
                    active[num_active] = child
                    num_active += 1

        cascade.newly_active = cascade.num_active
        cascade.num_active = num_active
        random_state[0] = rng


# LT Model
cdef class LinearThresholdModel(DiffusionModel):
    # Functions that interface with the Python side of things
    def __cinit__(
        self,
        unsigned int[:] starts not None,
        unsigned int[:] edges not None,
        *,
        float[:] influence = None,
        float[:] payoffs = None,
        rng = None,
    ):
        self.starts = starts
        self.edges = edges
        self.payoffs = payoffs

        self.set_rng(rng)
        self._init_graph()

        cdef unsigned int n = len(self.starts)
        cdef unsigned int m = len(self.edges)
        cdef cvector[unsigned int] in_degrees
        cdef unsigned int i

        # Setting the influence sent across each edge
        if influence is not None:
            # If provided, copy from user code
            assert m == len(influence)
            self.influence = influence
        else:
            # Otherwise, default to 1/in_degree
            in_degrees.resize(n)
            fill(in_degrees.begin(), in_degrees.end(), 0)

            for i in range(m):
                in_degrees[self.edges[i]] += 1

            self.influence = array.clone(array.array("f"), m, zero=False)

            for i in range(m):
                self.influence[i] = 1.0 / in_degrees[self.edges[i]]

        # Verify payoffs
        if self.payoffs is not None:
            assert len(self.starts) == len(self.payoffs)

    cdef Cascade _make_cascade(self):
        return Cascade(len(self.starts), True)

    cpdef void _assign_thresholds(self, float[:] _node_thresholds):
        assert len(self.starts) == len(_node_thresholds)
        self._set_thresholds(self.cascade, _node_thresholds)

    cdef void _set_thresholds(self, Cascade cascade, const float[:] node_thresholds) noexcept nogil:
        cdef NodeThreshold* state
        cdef size_t i

        for i in range(cascade.thresholds.size()):
            state = &cascade.thresholds[i]
            if state.last_used != cascade.epoch:
                state.last_used = cascade.epoch
                state.received = 0.0
            state.threshold = node_thresholds[i]

    def compute_marginal_gains(
        self,
        seed_set,
        new_seeds,
        num_trials,
        *,
        num_threads=1,
        _node_thresholds=None
    ):
        return self._compute_gains(
            seed_set, new_seeds, num_trials, num_threads, _node_thresholds, True
        )

    def compute_candidate_gains(
        self,
        seed_set,
        candidates,
        num_trials,
        *,
        num_threads=1,
        _node_thresholds=None
    ):
        return self._compute_gains(
            seed_set, candidates, num_trials, num_threads, _node_thresholds, False
        )

    cdef void _advance(self, Cascade cascade, RandomState* random_state) noexcept nogil:
        # Copy everything used in the loop, so that the compiler does not need to assume
        # that writing to the arrays below could change it.
        cdef const unsigned int* starts = &self.starts[0]
        cdef const unsigned int* edges = &self.edges[0]
        cdef const float* influence = &self.influence[0]
        cdef size_t last_node = self.starts.shape[0] - 1
        cdef size_t num_edges = self.edges.shape[0]

        cdef unsigned int* last_active = cascade.last_active.data()
        cdef unsigned int* active = cascade.active.data()
        cdef NodeThreshold* thresholds = cascade.thresholds.data()
        cdef unsigned int epoch = cascade.epoch
        cdef size_t num_active = cascade.num_active
        cdef RandomState rng = random_state[0]

        cdef bint record_changes = cascade.record_changes

        # Working variables
        cdef ReceivedInfluence change
        cdef NodeThreshold* state
        cdef unsigned int node
        cdef unsigned int child
        cdef size_t range_end
        cdef size_t i
        cdef size_t j

        for i in range(cascade.newly_active, cascade.num_active):
            node = active[i]
            range_end = starts[node + 1] if node < last_node else num_edges

            # Each edge is traversed only _once_
            for j in range(starts[node], range_end):
                child = edges[j]

                if last_active[child] == epoch:
                    continue

                # Lazy evaluation of thresholds
                state = &thresholds[child]
                if state.last_used != epoch:
                    state.last_used = epoch
                    state.received = 0.0
                    # Nodes without any influence can't activate, so exclude zero.
                    state.threshold = 1.0 - random_uniform(&rng)

                if record_changes:
                    change.node = child
                    change.received = state.received
                    cascade.changes.push_back(change)

                state.received += influence[j]

                # Skip if we don't have enough influence yet.
                if state.received < state.threshold:
                    continue

                last_active[child] = epoch
                active[num_active] = child
                num_active += 1

        cascade.newly_active = cascade.num_active
        cascade.num_active = num_active
        random_state[0] = rng


cdef class IncrementalSimulator:
    def __cinit__(self, IndependentCascadeModel model not None, num_trials):
        if num_trials < 1:
            raise ValueError(f"Invalid number of trials: {num_trials}. Must be at least 1.")

        self.model = model
        self.num_trials = num_trials
        self._seeds = []
        self._influence = 0.0
        self.words_per_trial = (len(model.starts) + 63) // 64
        self.active.resize(self.words_per_trial * self.num_trials, 0)

    @property
    def seeds(self):
        return list(self._seeds)

    @property
    def influence(self):
        return self._influence

    def compute_gains(self, candidates, *, num_threads=1):
        return self._compute(list(candidates), num_threads, False)

    def add_seed(self, seed, *, num_threads=1):
        gain, = self._compute([seed], num_threads, True)
        self._seeds.append(seed)
        self._influence += gain
        return gain

    def _compute(self, nodes, num_threads, keep):
        n = len(self.model.starts)

        for node in nodes:
            if not (isinstance(node, int) and 0 <= node < n):
                raise ValueError(
                    f"Invalid node: {node}. Must be in the range [0, {n-1}]"
                )

        for seed in set(nodes).intersection(self._seeds):
            raise ValueError(f"Node {seed} is already a seed.")

        if num_threads < 1:
            raise ValueError(f"Invalid number of threads: {num_threads}. Must be at least 1.")

        random_seed = next_random(&self.model.random_state)
        num_threads = min(num_threads, self.num_trials)

        if num_threads == 1:
            totals = self._compute_totals(nodes, random_seed, 0, self.num_trials, keep)
        else:
            bounds = [self.num_trials * i // num_threads for i in range(num_threads + 1)]

            # Every trial is only used by one thread, so they never write to the same memory.
            with ThreadPoolExecutor(num_threads) as executor:
                futures = [
                    executor.submit(
                        self._compute_totals, nodes, random_seed, bounds[i], bounds[i + 1], keep
                    )
                    for i in range(num_threads)
                ]
                results = [future.result() for future in futures]

            totals = [sum(values) for values in zip(*results, strict=True)]

        return [total / self.num_trials for total in totals]

    def _compute_totals(self, nodes, random_seed, first_trial, last_trial, keep):
        cdef cvector[unsigned int] nodes_vec = nodes
        cdef cvector[double] totals = cvector[double](nodes_vec.size(), 0.0)
        cdef uint64_t seed = random_seed
        cdef uint64_t first = first_trial
        cdef uint64_t last = last_trial
        cdef bint keep_active = keep

        with nogil:
            self._run_trials(nodes_vec, seed, first, last, keep_active, totals)

        return totals

    cdef void _run_trials(
        self,
        const cvector[unsigned int]& nodes,
        uint64_t random_seed,
        uint64_t first_trial,
        uint64_t last_trial,
        bint keep,
        cvector[double]& totals,
    ) noexcept nogil:
        # Adds the payoffs of the nodes activated by each of the given nodes to totals. If
        # keep is not set, they are deactivated again before continuing with the next one.
        cdef const unsigned int* starts = &self.model.starts[0]
        cdef const unsigned int* edges = &self.model.edges[0]
        cdef const float* activation_probs = NULL
        cdef const float* edge_probabilities = NULL
        cdef const float* payoffs = NULL
        cdef float activation_prob = self.model.activation_prob
        cdef size_t last_node = self.model.starts.shape[0] - 1
        cdef size_t num_edges = self.model.edges.shape[0]

        # Working variables
        cdef RandomState random_state
        cdef cvector[unsigned int] queue
        cdef uint64_t* active
        cdef uint64_t trial
        cdef double total
        cdef unsigned int node
        cdef unsigned int child
        cdef size_t next_index
        cdef size_t range_end
        cdef size_t i
        cdef size_t j

        if self.model.activation_probs is not None:
            activation_probs = &self.model.activation_probs[0]
        if self.model._edge_probabilities is not None:
            edge_probabilities = &self.model._edge_probabilities[0]
        if self.model.payoffs is not None:
            payoffs = &self.model.payoffs[0]

        for trial in range(first_trial, last_trial):
            # Same as above, the results do not depend on the number of threads.
            random_state = make_random_state(random_seed, trial)
            active = self.active.data() + trial * self.words_per_trial

            for i in range(nodes.size()):
                node = nodes[i]

                # There is no gain if the node is already active.
                if get_bit(active, node):
                    continue

                set_bit(active, node)
                queue.clear()
                queue.push_back(node)
                total = 0.0
                next_index = 0

                while next_index < queue.size():
                    node = queue[next_index]
                    next_index += 1
                    total += payoffs[node] if payoffs != NULL else 1.0
                    range_end = starts[node + 1] if node < last_node else num_edges

                    for j in range(starts[node], range_end):
                        if activation_probs != NULL:
                            activation_prob = activation_probs[j]

                        if edge_probabilities == NULL:
                            if random_uniform(&random_state) >= activation_prob:
                                continue
                        elif edge_probabilities[j] > activation_prob:
                            continue

                        child = edges[j]
                        if not get_bit(active, child):
                            set_bit(active, child)
                            queue.push_back(child)

                totals[i] += total

                if not keep:
                    for j in range(queue.size()):
                        clear_bit(active, queue[j])


cdef class ReverseReachableSets:
    def __cinit__(self, IndependentCascadeModel model not None, num_sets, *, num_threads=1):
        if num_sets < 1:
            raise ValueError(f"Invalid number of sets: {num_sets}. Must be at least 1.")
        if model._edge_probabilities is not None:
            raise ValueError("Models with fixed edge success probabilities are not supported.")
        if len(model.starts) == 0:
            raise ValueError("The graph must have at least one node.")

        self.num_nodes = len(model.starts)
        self.num_sets = num_sets
        self.mean_payoff = 1.0 if model.payoffs is None else np.mean(model.payoffs, dtype=np.float64)

        # Sort the edges by the node they lead to, since they are followed in reverse.
        starts = np.append(np.asarray(model.starts), np.uintc(len(model.edges))).astype(np.int64)
        targets = np.asarray(model.edges)
        order = np.argsort(targets, kind="stable")
        sources = np.repeat(np.arange(self.num_nodes, dtype=np.uintc), np.diff(starts))[order]
        in_starts = np.zeros(self.num_nodes + 1, dtype=np.uint64)
        np.cumsum(np.bincount(targets, minlength=self.num_nodes), out=in_starts[1:], dtype=np.uint64)

        if model.activation_probs is None:
            probs = np.full(len(sources), model.activation_prob, dtype=np.float32)
        else:
            probs = np.asarray(model.activation_probs)[order]

        # Choose the first node of every set with probability proportional to its payoff, so
        # that all sets have the same weight.
        cumulative_payoffs = None
        if model.payoffs is not None:
            payoffs = np.asarray(model.payoffs, dtype=np.float64)
            if not (np.all(payoffs >= 0.0) and 0.0 < self.mean_payoff < np.inf):
                raise ValueError("Payoffs must be finite, not negative, and not all zero.")
            cumulative_payoffs = np.cumsum(payoffs)

        random_seed = next_random(&model.random_state)

        def sample(first_set, last_set):
            return self._sample(in_starts, sources, probs, cumulative_payoffs, random_seed, first_set, last_set)

        self._parts = _run_in_threads(sample, num_sets, num_threads)

    @property
    def total_size(self):
        return sum(len(nodes) for _, nodes in self._parts)

    def _sample(self, in_starts, sources, probs, cumulative_payoffs, random_seed, first_set, last_set):
        cdef const uint64_t[::1] starts_view = in_starts
        cdef const unsigned int[::1] sources_view = sources
        cdef const float[::1] probs_view = probs
        cdef const double[::1] payoffs_view = cumulative_payoffs
        cdef uint64_t seed = random_seed
        cdef uint64_t first = first_set
        cdef uint64_t last = last_set

        offsets = np.zeros(last_set - first_set + 1, dtype=np.uint64)
        cdef uint64_t[::1] offsets_view = offsets

        # Working variables
        cdef cvector[unsigned int] nodes
        cdef cvector[uint64_t] last_seen
        cdef RandomState random_state
        cdef double value
        cdef uint64_t i
        cdef uint64_t j
        cdef size_t next_index = 0
        cdef size_t low
        cdef size_t high
        cdef size_t middle
        cdef unsigned int node
        cdef unsigned int source

        with nogil:
            last_seen.resize(self.num_nodes, 0)

            for i in range(first, last):
                # The sets do not depend on the number of threads.
                random_state = make_random_state(seed, i)
                value = random_uniform(&random_state)

                if payoffs_view is None:
                    node = <unsigned int>(value * self.num_nodes)
                else:
                    # Find the first node whose cumulative payoff is larger than the value.
                    value *= payoffs_view[self.num_nodes - 1]
                    low = 0
                    high = self.num_nodes - 1
                    while low < high:
                        middle = (low + high) // 2
                        if payoffs_view[middle] > value:
                            high = middle
                        else:
                            low = middle + 1
                    node = <unsigned int>low

                nodes.push_back(node)
                last_seen[node] = i + 1

                while next_index < nodes.size():
                    node = nodes[next_index]
                    next_index += 1

                    for j in range(starts_view[node], starts_view[node + 1]):
                        source = sources_view[j]
                        if last_seen[source] == i + 1:
                            continue
                        if random_uniform(&random_state) < probs_view[j]:
                            last_seen[source] = i + 1
                            nodes.push_back(source)

                offsets_view[i - first + 1] = nodes.size()

        result = np.empty(nodes.size(), dtype=np.uintc)
        cdef unsigned int[::1] result_view = result
        with nogil:
            for next_index in range(nodes.size()):
                result_view[next_index] = nodes[next_index]

        return offsets, result

    def _parse_all_probs(self, seed_probs):
        seed_probs = _parse_probs(seed_probs)
        if len(seed_probs) != self.num_nodes:
            raise ValueError("Activation probabilities must be provided for each node.")
        return seed_probs

    def _map_parts(self, function, num_threads):
        # Calls function(offsets, nodes, first, last) for ranges that cover all sets.
        if num_threads < 1:
            raise ValueError(f"Invalid number of threads: {num_threads}. Must be at least 1.")
        if num_threads == 1:
            return [function(*part, 0, len(part[0]) - 1) for part in self._parts]

        # The sets may have been sampled using a different number of threads.
        tasks = []
        block = (self.num_sets - 1) // num_threads + 1
        for part in self._parts:
            size = len(part[0]) - 1
            tasks.extend((*part, first, min(first + block, size)) for first in range(0, size, block))

        with ThreadPoolExecutor(num_threads) as executor:
            return list(executor.map(function, *zip(*tasks, strict=True)))

    def compute_influence(self, seed_probs, *, num_threads=1):
        seed_probs = self._parse_all_probs(seed_probs)

        def compute_total(offsets, nodes, first, last):
            return self._compute_influence_total(offsets, nodes, seed_probs, first, last)

        total = sum(self._map_parts(compute_total, num_threads))
        return total / self.num_sets * self.num_nodes * self.mean_payoff

    def _compute_influence_total(self, offsets, nodes, seed_probs, first_set, last_set):
        cdef const uint64_t[::1] offsets_view = offsets
        cdef const unsigned int[::1] nodes_view = nodes
        cdef const double[::1] probs_view = seed_probs
        cdef size_t first = first_set
        cdef size_t last = last_set
        cdef double total = 0.0
        cdef double none_active
        cdef size_t i
        cdef size_t j

        with nogil:
            for i in range(first, last):
                none_active = 1.0
                for j in range(offsets_view[i], offsets_view[i + 1]):
                    none_active *= 1.0 - probs_view[nodes_view[j]]
                total += 1.0 - none_active

        return total

    def compute_gains(self, seed_probs, *, num_threads=1):
        seed_probs = self._parse_all_probs(seed_probs)

        def compute_totals(offsets, nodes, first, last):
            return self._compute_gain_totals(offsets, nodes, seed_probs, first, last)

        totals = sum(self._map_parts(compute_totals, num_threads))
        return totals * (self.num_nodes * self.mean_payoff / self.num_sets)

    def _compute_gain_totals(self, offsets, nodes, seed_probs, first_set, last_set):
        cdef const uint64_t[::1] offsets_view = offsets
        cdef const unsigned int[::1] nodes_view = nodes
        cdef const double[::1] probs_view = seed_probs
        cdef size_t first = first_set
        cdef size_t last = last_set

        totals = np.zeros(self.num_nodes, dtype=np.float64)
        cdef double[::1] totals_view = totals

        # Working variables
        cdef double none_active
        cdef double prob
        cdef size_t num_certain
        cdef unsigned int certain_node = 0
        cdef unsigned int node
        cdef size_t i
        cdef size_t j

        with nogil:
            for i in range(first, last):
                # Probability that no node of the set is active, except for the certain ones
                none_active = 1.0
                num_certain = 0

                for j in range(offsets_view[i], offsets_view[i + 1]):
                    node = nodes_view[j]
                    prob = probs_view[node]
                    if prob >= 1.0:
                        num_certain += 1
                        certain_node = node
                        if num_certain > 1:
                            break
                    else:
                        none_active *= 1.0 - prob

                # A node only matters if none of the other nodes in the set are active.
                if num_certain == 1:
                    totals_view[certain_node] += none_active
                elif num_certain == 0:
                    for j in range(offsets_view[i], offsets_view[i + 1]):
                        node = nodes_view[j]
                        totals_view[node] += none_active / (1.0 - probs_view[node])

        return totals
