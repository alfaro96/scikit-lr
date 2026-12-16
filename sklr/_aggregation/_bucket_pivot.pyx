"""Consensus bucket order of possibly incomplete rankings."""

import numpy as np

cimport cython
from cython.parallel cimport prange, threadid
from libc.math cimport fabs

# The threshold of [aledo_utopia_2017] that decides whether an item precedes, is
# tied with or follows the pivots
cdef float64_t _BETA = 0.25

# The entries of the pair order matrix are ratios of sums of weights, so values
# that are equal in exact arithmetic, such as the DANI indices of two labels that
# are only uncertain about each other, or an entry of 3/4, may differ in the last
# bits. Differences below this tolerance are taken as ties, which are then decided
# as the rules say instead of by rounding
cdef float64_t _TOLERANCE = 1e-9

cdef enum:
    _LEFT
    _CENTRAL
    _RIGHT


# The indices of the loops are within the bounds of the arrays, which the callers
# create with the right sizes, so checking them would only slow down the loops, and
# the only division is by a positive total
@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
cdef void _pair_order_matrix(
    const float64_t[:, ::1] precedence_weight,
    const float64_t[:, ::1] tie_weight,
    float64_t[:, ::1] matrix,
) noexcept nogil:
    """Compute the pair order matrix of the precedences and ties of some rankings.

    ``precedence_weight[i, j]`` is the weight of the rankings that put the label of
    index ``i`` ahead of that of index ``j``, and ``tie_weight[i, j]`` that of the
    rankings that tie them. Each entry of `matrix` is the weighted fraction of the
    rankings ranking both labels that put the first one ahead, with ties counting
    one half, that is, :math:`C(y_i, y_j)` in equation (3) of [alfaro_learning_2021]
    for the labels :math:`y_i` and :math:`y_j`, and ``0.5`` when no ranking ranks
    both.
    """
    cdef intp_t n_labels = matrix.shape[0]
    cdef intp_t label, other
    cdef float64_t total

    for label in range(n_labels):
        matrix[label, label] = 0.5
        for other in range(label + 1, n_labels):
            total = (
                precedence_weight[label, other]
                + tie_weight[label, other]
                + precedence_weight[other, label]
            )
            if total > 0:
                matrix[label, other] = (
                    precedence_weight[label, other] + 0.5 * tie_weight[label, other]
                ) / total
                matrix[other, label] = (
                    precedence_weight[other, label] + 0.5 * tie_weight[label, other]
                ) / total
            else:
                matrix[label, other] = 0.5
                matrix[other, label] = 0.5


cdef inline float64_t _utopian(float64_t value) noexcept nogil:
    """Round an entry of a pair order matrix to that of its utopian matrix.

    The entry of the labels :math:`y_i` and :math:`y_j` is rounded from
    :math:`C(y_i, y_j)`, as in Example 1 of [aledo_utopia_2017], and not from
    :math:`C(y_j, y_i)` as its Definition 1 writes.
    """
    if value > 0.75 + _TOLERANCE:
        return 1.0
    if value < 0.25 - _TOLERANCE:
        return 0.0
    return 0.5


cdef intp_t _place(float64_t total, intp_t n_pivots) noexcept nogil:
    """Place an item from the sum of the entries of the pivots in its column."""
    # The mean is compared through the sum, and the bounds of the central bucket
    # are closed
    if total < (0.5 - _BETA) * n_pivots - _TOLERANCE:
        return _LEFT
    if total > (0.5 + _BETA) * n_pivots + _TOLERANCE:
        return _RIGHT
    return _CENTRAL


# From here on the arrays are not only indexed by the loops: dani, totals, side and
# consensus are indexed by the labels in items, which the callers keep below the size
# of those arrays, and sorted_items within the segment of items being split
@cython.boundscheck(False)
@cython.wraparound(False)
cdef void _split(
    const float64_t[:, ::1] matrix,
    const float64_t[::1] dani,
    intp_t[::1] items,
    intp_t start,
    intp_t end,
    intp_t* n_left,
    intp_t* n_central,
    float64_t[::1] totals,
    intp_t[::1] side,
    intp_t[::1] sorted_items,
) noexcept nogil:
    """Split some items into those ahead of, tied with and behind the pivots.

    The items are ``items[start:end]``. This is one call of the Bucket Pivot
    Algorithm with the least indecision assumption, global DANI indices and
    two-stage multiple pivots, :math:`\\mathrm{LIA}_G^{\\mathrm{MP2}}` in
    [aledo_utopia_2017]. The pivot is the item with the smallest index among those
    with the least DANI, and the items, sorted by index, are placed in that order.
    They are rearranged in the three parts, each still sorted by index, whose sizes
    go to ``n_left[0]`` and ``n_central[0]``.
    """
    cdef intp_t pivot, item, other, i, j, n_pivots, part
    cdef float64_t least

    # The least DANI is found first, so that the ties within the tolerance go to
    # the smallest index whatever the order of the comparisons
    least = dani[items[start]]
    for i in range(start + 1, end):
        if dani[items[i]] < least:
            least = dani[items[i]]
    pivot = items[start]
    for i in range(start, end):
        if dani[items[i]] <= least + _TOLERANCE:
            pivot = items[i]
            break

    # The first stage adds each item tied with the pivots to them, and keeps the
    # sum of the entries of the pivots for every item
    for i in range(start, end):
        item = items[i]
        totals[item] = matrix[pivot, item]
    side[pivot] = _CENTRAL
    n_pivots = 1
    for i in range(start, end):
        item = items[i]
        if item == pivot:
            continue
        side[item] = _place(totals[item], n_pivots)
        if side[item] == _CENTRAL:
            n_pivots += 1
            for j in range(start, end):
                other = items[j]
                totals[other] += matrix[item, other]

    # The second stage places again the items left out against the pivots of the
    # first one, which do not change as items join them
    for i in range(start, end):
        item = items[i]
        if side[item] != _CENTRAL:
            side[item] = _place(totals[item], n_pivots)

    n_left[0] = 0
    n_central[0] = 0
    j = start
    # The values of the sides follow the order of the parts
    for part in range(_RIGHT + 1):
        for i in range(start, end):
            item = items[i]
            if side[item] == part:
                sorted_items[j] = item
                j += 1
        if part == _LEFT:
            n_left[0] = j - start
        elif part == _CENTRAL:
            n_central[0] = j - start - n_left[0]
    for i in range(start, end):
        items[i] = sorted_items[i]


@cython.boundscheck(False)
@cython.wraparound(False)
cdef intp_t _bucket_order(
    const float64_t[:, ::1] matrix,
    intp_t[::1] items,
    intp_t[::1] consensus,
    float64_t[:, ::1] work,
    intp_t[:, ::1] index_work,
) noexcept nogil:
    """Find a consensus bucket order of some labels from their pair order matrix.

    The labels `items`, distinct and sorted by index, are ordered by the Bucket
    Pivot Algorithm with the least indecision assumption, global DANI indices and
    two-stage multiple pivots, :math:`\\mathrm{LIA}_G^{\\mathrm{MP2}}` in
    [aledo_utopia_2017], with the DANI indices computed once among them. Their
    positions, dense from one, go to `consensus`, whose other entries are left
    unchanged, and `items` is reordered. Returns the number of buckets. The labels
    must be below ``n_labels``, the number of rows and columns of `matrix` and the
    length of `consensus`. `work` has shape ``(2, n_labels)`` and `index_work` shape
    ``(4, n_labels)``, and `items` must not share memory with them.
    """
    cdef intp_t n_items = items.shape[0]
    cdef float64_t[::1] dani = work[0], totals = work[1]
    cdef intp_t[::1] side = index_work[0], sorted_items = index_work[1]
    cdef intp_t[::1] stack_start = index_work[2], stack_end = index_work[3]
    cdef intp_t i, j, item, other, start, end, n_left, n_central
    cdef intp_t n_segments = 0, n_buckets = 0

    # Every DANI is divided by the same number of other items, so the sums are
    # compared instead
    for i in range(n_items):
        item = items[i]
        dani[item] = 0.0
        for j in range(n_items):
            other = items[j]
            if other != item:
                dani[item] += fabs(
                    matrix[item, other] - _utopian(matrix[item, other])
                )

    # The recursion of the algorithm on the items ahead of and behind the pivots
    # can be as deep as the number of items, which could overflow the stack of
    # the threads, so the segments still to split are kept in an explicit stack.
    # It holds disjoint segments that are not empty, at most n_items of them. Each
    # split leaves its tied items in their final place within items, so the
    # buckets follow the order of items once all the segments are split, and the
    # first item of each bucket is marked in consensus meanwhile
    if n_items > 0:
        stack_start[0] = 0
        stack_end[0] = n_items
        n_segments = 1
    while n_segments > 0:
        n_segments -= 1
        start = stack_start[n_segments]
        end = stack_end[n_segments]
        _split(
            matrix,
            dani,
            items,
            start,
            end,
            &n_left,
            &n_central,
            totals,
            side,
            sorted_items,
        )
        consensus[items[start + n_left]] = 1
        for i in range(start + n_left + 1, start + n_left + n_central):
            consensus[items[i]] = 0
        if n_left > 0:
            stack_start[n_segments] = start
            stack_end[n_segments] = start + n_left
            n_segments += 1
        if start + n_left + n_central < end:
            stack_start[n_segments] = start + n_left + n_central
            stack_end[n_segments] = end
            n_segments += 1
    for i in range(n_items):
        n_buckets += consensus[items[i]]
        consensus[items[i]] = n_buckets
    return n_buckets


@cython.boundscheck(False)
@cython.wraparound(False)
cdef void _aggregate_matrix(
    const float64_t[:, ::1] matrix,
    intp_t[::1] items,
    intp_t[::1] consensus,
    float64_t[:, ::1] work,
    intp_t[:, ::1] index_work,
) noexcept nogil:
    """Find a consensus bucket order of some labels from their pair order matrix.

    The labels `items` are ordered by ``_bucket_order``, and the others go together
    to a last bucket. `consensus` has length ``n_labels``, `work` shape
    ``(2, n_labels)`` and `index_work` shape ``(4, n_labels)``, and `items` must not
    share memory with them.
    """
    cdef intp_t n_labels = matrix.shape[0]
    cdef intp_t label, n_buckets

    # The labels that are not items keep this mark
    for label in range(n_labels):
        consensus[label] = 0
    n_buckets = _bucket_order(matrix, items, consensus, work, index_work)
    if items.shape[0] < n_labels:
        for label in range(n_labels):
            if consensus[label] == 0:
                consensus[label] = n_buckets + 1


@cython.boundscheck(False)
@cython.wraparound(False)
cdef void aggregate_pairs(
    const float64_t[:, ::1] precedence_weight,
    const float64_t[:, ::1] tie_weight,
    intp_t[::1] consensus,
    float64_t[:, ::1] matrix,
    float64_t[:, ::1] work,
    intp_t[:, ::1] index_work,
) noexcept nogil:
    """Find a consensus bucket order of rankings from their pairs of labels.

    `precedence_weight` and `tie_weight` are as in ``_pair_order_matrix``. The labels
    that some ranking of positive weight ranks together with another label are
    ordered, and the others go together to a last bucket. `consensus` has length
    ``n_labels``, `matrix` shape ``(n_labels, n_labels)``, `work` shape
    ``(2, n_labels)`` and `index_work` shape ``(5, n_labels)``.
    """
    cdef intp_t n_labels = matrix.shape[0]
    cdef intp_t[::1] items = index_work[0]
    cdef intp_t label, other, n_items = 0

    _pair_order_matrix(precedence_weight, tie_weight, matrix)
    for label in range(n_labels):
        for other in range(n_labels):
            if (
                precedence_weight[label, other] > 0
                or precedence_weight[other, label] > 0
                or tie_weight[label, other] > 0
            ):
                items[n_items] = label
                n_items += 1
                break
    _aggregate_matrix(matrix, items[:n_items], consensus, work, index_work[1:])


@cython.boundscheck(False)
@cython.wraparound(False)
cdef void _aggregate_rankings(
    const float64_t[:, ::1] y,
    const float64_t[::1] sample_weight,
    intp_t[::1] consensus,
    float64_t[:, :, ::1] matrices,
    float64_t[:, ::1] work,
    intp_t[:, ::1] index_work,
) noexcept nogil:
    """Find a consensus bucket order of possibly incomplete rankings.

    The weights of the pairs of labels of the rankings are aggregated by
    ``aggregate_pairs``. `matrices` has shape ``(3, n_labels, n_labels)``, `work`
    shape ``(2, n_labels)`` and `index_work` shape ``(5, n_labels)``.
    """
    cdef intp_t n_samples = y.shape[0], n_labels = y.shape[1]
    cdef float64_t[:, ::1] precedence_weight = matrices[0], tie_weight = matrices[1]
    cdef intp_t sample, label, other
    cdef float64_t weight, position, other_position

    for label in range(n_labels):
        for other in range(n_labels):
            precedence_weight[label, other] = 0.0
            tie_weight[label, other] = 0.0
    for sample in range(n_samples):
        weight = sample_weight[sample]
        if weight == 0:
            continue
        # The comparisons with nan are false, so the pairs with an unranked label
        # are left out
        for label in range(n_labels):
            position = y[sample, label]
            for other in range(label + 1, n_labels):
                other_position = y[sample, other]
                if position < other_position:
                    precedence_weight[label, other] += weight
                elif position > other_position:
                    precedence_weight[other, label] += weight
                elif position == other_position:
                    tie_weight[label, other] += weight
                    tie_weight[other, label] += weight
    aggregate_pairs(
        precedence_weight, tie_weight, consensus, matrices[2], work, index_work
    )


# The callers pass inputs of matching shapes and at least one thread, and the other
# arrays are created with those shapes
@cython.boundscheck(False)
@cython.wraparound(False)
def aggregate_rankings_batch(
    const float64_t[:, :, ::1] y,
    const float64_t[:, ::1] sample_weight,
    int n_threads,
):
    """Find a consensus bucket order of each group of rankings."""
    cdef intp_t n_groups = y.shape[0], n_labels = y.shape[2]
    cdef intp_t group
    cdef int thread

    consensus = np.empty((n_groups, n_labels), dtype=np.intp)
    cdef intp_t[:, ::1] consensus_view = consensus

    # threadid() is below n_threads, so each thread works on its own row of the
    # buffers, which are created once per thread instead of once per group
    cdef float64_t[:, :, :, ::1] matrices = np.empty(
        (n_threads, 3, n_labels, n_labels), dtype=np.float64
    )
    cdef float64_t[:, :, ::1] work = np.empty(
        (n_threads, 2, n_labels), dtype=np.float64
    )
    cdef intp_t[:, :, ::1] index_work = np.empty(
        (n_threads, 5, n_labels), dtype=np.intp
    )

    for group in prange(n_groups, nogil=True, schedule="static", num_threads=n_threads):
        thread = threadid()
        _aggregate_rankings(
            y[group],
            sample_weight[group],
            consensus_view[group],
            matrices[thread],
            work[thread],
            index_work[thread],
        )
    return consensus


# The items are also distinct, sorted and below n_labels
@cython.boundscheck(False)
@cython.wraparound(False)
def aggregate_matrices_batch(
    const float64_t[:, ::1] upper,
    const intp_t[::1] items,
    intp_t n_labels,
    int n_threads,
):
    """Find a consensus bucket order of some labels from each pair order matrix.

    Each row of `upper` holds the entries :math:`C(y_i, y_j)`, with :math:`i < j`,
    of a pair order matrix, in the order of :func:`numpy.triu_indices`, which is
    completed with :math:`C(y_j, y_i) = 1 - C(y_i, y_j)` and a diagonal of one half.
    The labels `items` are ordered by ``_bucket_order``, and the others go together
    to a last bucket.
    """
    cdef intp_t n_rows = upper.shape[0], n_items = items.shape[0]
    cdef intp_t row, label, other, pair
    cdef int thread

    consensus = np.empty((n_rows, n_labels), dtype=np.intp)
    cdef intp_t[:, ::1] consensus_view = consensus

    cdef float64_t[:, :, ::1] matrices = np.empty(
        (n_threads, n_labels, n_labels), dtype=np.float64
    )
    cdef float64_t[:, :, ::1] work = np.empty(
        (n_threads, 2, n_labels), dtype=np.float64
    )
    # The first row of each thread holds a copy of the items, which _bucket_order
    # reorders, as aggregate_pairs does
    cdef intp_t[:, :, ::1] index_work = np.empty(
        (n_threads, 5, n_labels), dtype=np.intp
    )

    for row in prange(n_rows, nogil=True, schedule="static", num_threads=n_threads):
        thread = threadid()
        pair = 0
        for label in range(n_labels):
            matrices[thread, label, label] = 0.5
            for other in range(label + 1, n_labels):
                matrices[thread, label, other] = upper[row, pair]
                matrices[thread, other, label] = 1.0 - upper[row, pair]
                # An in-place addition would make pair a reduction of the threads
                # instead of a private variable of each row
                pair = pair + 1
        for label in range(n_items):
            index_work[thread, 0, label] = items[label]
        _aggregate_matrix(
            matrices[thread],
            index_work[thread, 0, :n_items],
            consensus_view[row],
            work[thread],
            index_work[thread, 1:],
        )
    return consensus
