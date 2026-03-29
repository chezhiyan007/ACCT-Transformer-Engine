import time
import tracemalloc
from functools import wraps

def track_resources(func):
    """
    Decorator to track execution time and peak memory usage of a function.
    Returns:
        (result, execution_time_seconds, peak_memory_mb)
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        # Start tracing memory allocations
        tracemalloc.start()
        start_time = time.time()
        
        try:
            result = func(*args, **kwargs)
        finally:
            end_time = time.time()
            current, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            
            exec_time = end_time - start_time
            peak_memory_mb = peak / (1024 * 1024)
            
        return {
            "result": result,
            "time_sec": round(exec_time, 4),
            "memory_mb": round(peak_memory_mb, 4)
        }
    return wrapper
