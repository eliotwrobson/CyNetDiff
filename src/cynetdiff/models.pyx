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
        self.original_seeds.clear()
        self.seed_probs.clear()

        n = len(self.starts)

        for seed in seeds:
            if not (isinstance(seed, int) and 0 <= seed < n):
                raise ValueError(
                    f"Invalid seed node: {seed}. Must be in the range [0, {n-1}]"
                )
            self.original_seeds.push_back(seed)

        if seed_probs is not None:
            for prob in seed_probs:
                if not (isinstance(prob, float) and 0.0 <= prob <= 1.0):
                    raise ValueError(
                        f"Invalid activation probability: {prob}. "
                        "Must be in the range [0.0, 1.0]"
                    )
                self.seed_probs.push_back(prob)

        if self.seed_probs.size() > 0 and self.seed_probs.size() != self.original_seeds.size():
            raise ValueError(
                "Activation probabilities must be provided for each seed node."
            )

        self.reset_model()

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

        # Setting the influence sent across each edge
        if influence is not None:
            # If provided, copy from user code
            assert m == len(influence)
            self.influence = influence
        else:
            # Otherwise, default to 1/in_degree
            in_degrees.resize(n)
            fill(in_degrees.begin(), in_degrees.end(), 0)

            for out_node in self.edges:
                in_degrees[out_node] += 1

            influence_arr = array.array("f")
            influence_arr.extend(
                1.0 / in_degrees[out_node]
                for out_node in self.edges
            )

            self.influence = influence_arr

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
