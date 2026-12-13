"""Memory measurement in MiB (2**20 bytes); runtime uses perf_counter_ns."""
import sys
import psutil

MIB = 1024 ** 2


def baseline_rss():
    return psutil.Process().memory_info().rss / MIB


def peak_rss():
    # Đọc high-water mark của hệ điều hành, bao gồm cấp phát native C/C++.
    # Linux ru_maxrss là KiB; macOS là bytes; Windows peak_wset là bytes.
    if sys.platform.startswith('linux'):
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 'linux_ru_maxrss'
    if sys.platform == 'darwin':
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / MIB, 'macos_ru_maxrss'
    if sys.platform == 'win32':
        return psutil.Process().memory_info().peak_wset / MIB, 'windows_peak_working_set'
    return None, 'unsupported_os'


def sample_tree(pid):
    """Sample simultaneous RSS, not the sum of lifetime peaks."""
    try:
        root = psutil.Process(pid)
        processes = [root, *root.children(recursive=True)]
    except psutil.Error:
        return None, None, False
    rss = []
    for p in processes:
        try:
            rss.append(p.memory_info().rss / MIB)
        except psutil.Error:
            rss.append(None)
    return rss[0], sum(v for v in rss if v is not None), len(processes) > 1
