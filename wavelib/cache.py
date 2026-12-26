"""A disk cache for the slow computations of the entries (the finite element models).

A cached result is stored in _cache/ (next to _quarto.yml) under a name built from the function and
its arguments. The name also contains a hash of the source file of the function, so the result is
computed again whenever that file changes. Deleting the folder forces every computation to run again.
"""
import functools
import hashlib
import inspect
import pickle
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "_cache"


def disk_cache(fn):
    """Stores the result of fn for each set of arguments, and reuses it while the code is unchanged."""
    source_hash = hashlib.sha256(Path(inspect.getsourcefile(fn)).read_bytes()).hexdigest()

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        key = repr((source_hash, fn.__module__, fn.__qualname__, args, sorted(kwargs.items())))
        name = hashlib.sha256(key.encode()).hexdigest()[:24]
        path = ROOT / f"{fn.__qualname__}-{name}.pkl"
        if path.exists():
            return pickle.loads(path.read_bytes())
        result = fn(*args, **kwargs)
        ROOT.mkdir(exist_ok=True)
        path.write_bytes(pickle.dumps(result))
        return result

    return wrapper
