"""
Cache Management Utility for GenAI Prompt Intelligence & Analytics System.
"""
from utils.state import AppState
from utils.logger import get_logger

logger = get_logger()

def get_cached_result(key, compute_func, *args, **kwargs):
    """
    Checks the global AppState cache for a key. If not present, calls compute_func 
    with args and kwargs, saves it in cache, and returns it.
    
    Args:
        key (str): Unique cache lookup key.
        compute_func (callable): Function to run if cache miss.
        *args, **kwargs: Arguments to pass to compute_func.
        
    Returns:
        any: Cached or newly computed result.
    """
    state = AppState()
    if key in state.cache:
        logger.debug(f"Cache hit for key: {key}")
        return state.cache[key]
        
    logger.debug(f"Cache miss for key: {key}. Running computation...")
    result = compute_func(*args, **kwargs)
    state.cache[key] = result
    return result

def set_cached_result(key, value):
    """Explicitly updates or adds a value in the global cache."""
    state = AppState()
    state.cache[key] = value

def clear_cache():
    """Clears the global cache."""
    state = AppState()
    state.clear_cache()
    logger.info("Application cache cleared.")
