from libc.stdint cimport uint64_t
from libcpp.vector cimport vector as cvector


cdef struct RandomState:
    # State of the xoshiro256++ generator
    uint64_t[4] s


cdef struct NodeThreshold:
    # Only valid if last_used is the current epoch of the cascade
    unsigned int last_used
    float threshold
    float received


cdef struct ReceivedInfluence:
    unsigned int node
    float received


cdef class Cascade:
    # State of a single diffusion process. This is reused between processes, since
    # starting a new one only requires incrementing the epoch.

    # A node is active if its entry is equal to the current epoch.
    cdef cvector[unsigned int] last_active
    cdef unsigned int epoch

    # Active nodes in the order they were activated. The nodes that were activated
    # in the last step are the ones starting at the index newly_active.
    cdef cvector[unsigned int] active
    cdef size_t num_active
    cdef size_t newly_active

    # Only used by the linear threshold model
    cdef cvector[NodeThreshold] thresholds

    # Old values of the received influence, if changes need to be undone
    cdef bint record_changes
    cdef cvector[ReceivedInfluence] changes

    cdef void start(self) noexcept nogil
    cdef void activate(self, unsigned int node) noexcept nogil
    cdef void undo(self, size_t num_active) noexcept nogil


cdef class DiffusionModel:
    # Core model parameters
    cdef readonly unsigned int[:] starts
    cdef readonly unsigned int[:] edges
    cdef readonly float[:] payoffs

    # Seed data structures
    cdef cvector[unsigned int] original_seeds
    cdef cvector[float] seed_probs

    cdef RandomState random_state

    # State of the process that is advanced by the user
    cdef Cascade cascade

    # Unused cascades, kept to avoid allocating memory in every function call
    cdef list _spare_cascades

    cpdef void advance_model(self)
    cpdef void reset_model(self)
    cpdef void advance_until_completion(self)

    cdef Cascade _make_cascade(self)

    cdef void _advance(self, Cascade cascade, RandomState* random_state) noexcept nogil

    cdef void _set_thresholds(self, Cascade cascade, const float[:] node_thresholds) noexcept nogil

    cdef double _sum_payoffs(self, Cascade cascade, size_t first) noexcept nogil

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
    ) noexcept nogil

    cdef double _run_influence_trials(
        self,
        Cascade cascade,
        const unsigned int[::1] seeds,
        const double[::1] seed_probs,
        uint64_t random_seed,
        uint64_t first_trial,
        uint64_t last_trial,
    ) noexcept nogil


cdef class IndependentCascadeModel(DiffusionModel):
    # Setting the activation threshold uniformly or non-uniformly
    cdef float activation_prob
    cdef readonly float[:] activation_probs

    # Mostly for testing
    cdef readonly float[:] _edge_probabilities


cdef class LinearThresholdModel(DiffusionModel):
    cdef readonly float[:] influence

    # Mostly for testing
    cpdef void _assign_thresholds(self, float[:] _node_thresholds)


cdef class IncrementalSimulator:
    cdef readonly IndependentCascadeModel model
    cdef readonly size_t num_trials
    cdef list _seeds
    cdef double _influence

    # One bit per node for every trial, which is set if the node is active. This takes less
    # memory than a list of active nodes, and fits in the cache for larger graphs.
    cdef cvector[uint64_t] active
    cdef size_t words_per_trial

    cdef void _run_trials(
        self,
        const cvector[unsigned int]& nodes,
        uint64_t random_seed,
        uint64_t first_trial,
        uint64_t last_trial,
        bint keep,
        cvector[double]& totals,
    ) noexcept nogil


cdef class ReverseReachableSets:
    cdef readonly size_t num_sets
    cdef size_t num_nodes

    # The nodes of set i are at positions offsets[i] to offsets[i + 1]. Every array in the
    # list has the sets of one thread, which are numbered starting from zero.
    cdef list _parts

    # Average payoff of all nodes, or one if there are no payoffs
    cdef double mean_payoff
