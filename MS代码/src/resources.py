"""Process-tree resource estimates for run and benchmark receipts."""
from contextlib import contextmanager
from threading import Event, Thread
from time import perf_counter_ns

import psutil

THREAD_LIMITS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


@contextmanager
def monitor(enabled):
    result = dict(enabled=enabled)
    if not enabled:
        yield result
        return
    root = psutil.Process()
    started = perf_counter_ns()
    cpu = {}
    peak_rss = peak_processes = peak_threads = observations = 0
    stop = Event()

    def sample():
        nonlocal peak_rss, peak_processes, peak_threads, observations
        while not stop.is_set():
            rss = threads = processes = 0
            try:
                tree = [root, *root.children(recursive=True)]
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                tree = [root]
            for process in tree:
                try:
                    with process.oneshot():
                        rss += process.memory_info().rss
                        threads += process.num_threads()
                        times = process.cpu_times()
                        key = (process.pid, process.create_time())
                        total_cpu = times.user + times.system
                        initial_cpu = total_cpu if process.pid == root.pid else 0
                        _, first = cpu.get(key, (0, initial_cpu))
                        cpu[key] = (total_cpu, first)
                        processes += 1
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            observations += 1
            peak_rss = max(peak_rss, rss)
            peak_processes = max(peak_processes, processes)
            peak_threads = max(peak_threads, threads)
            stop.wait(.25)

    thread = Thread(target=sample, name="resource-monitor", daemon=True)
    thread.start()
    try:
        yield result
    finally:
        stop.set()
        thread.join()
        wall = (perf_counter_ns()-started)/1e9
        seconds = sum(last-first for last, first in cpu.values())
        result.update(samples=observations, peak_tree_rss_bytes=peak_rss,
                      peak_processes=peak_processes, peak_os_threads=peak_threads,
                      tree_cpu_seconds=seconds, mean_active_cpu_cores=seconds/wall)
