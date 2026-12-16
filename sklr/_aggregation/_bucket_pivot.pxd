from sklearn.utils._typedefs cimport float64_t, intp_t


cdef void aggregate_pairs(
    const float64_t[:, ::1] precedence_weight,
    const float64_t[:, ::1] tie_weight,
    intp_t[::1] consensus,
    float64_t[:, ::1] matrix,
    float64_t[:, ::1] work,
    intp_t[:, ::1] index_work,
) noexcept nogil
