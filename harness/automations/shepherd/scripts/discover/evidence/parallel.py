"""One process a trace: a trace takes a minute to read, and the traces of a sample do not depend on each other."""

import concurrent.futures
import multiprocessing

# as many as the traces of one sample: four ranks and their graph captures
MOST = 8


def each(function, items):
    """[function(item)] in the items' order, each in a process of its own. ``function`` is a module-level one, or a
    partial of one; what it raises is raised here, for the first item that raised it."""
    items = list(items)
    if len(items) < 2:
        return [function(item) for item in items]
    context = multiprocessing.get_context("fork")
    with concurrent.futures.ProcessPoolExecutor(min(len(items), MOST), mp_context=context) as pool:
        return list(pool.map(function, items))
