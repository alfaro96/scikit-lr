"""Number of threads of the parallel loops of the Cython extensions."""


def effective_n_threads(n_threads, n_tasks):
    """Limit the threads that run `n_tasks` tasks to that number, and to one or more."""
    return max(1, min(n_threads, n_tasks))
