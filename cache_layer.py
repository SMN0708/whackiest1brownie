from functools import lru_cache
@lru_cache(maxsize=256)
def optimize_query(q): return batch(q)
