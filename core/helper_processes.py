"""The helper processes a library starts of its own to share out a piece of work, and what each is given first.

PRISM's window runs with no console, and so with no standard streams, and a process it starts has none either. joblib's
helpers turn their crash reporter on as they start, which needs an error stream: without one each ends at once, and the
work it was to do fails with "A worker process managed by the executor was unexpectedly terminated". So a library that
shares its work out by joblib is called inside ``with_streams()``.

A helper imports this module by its name before it does anything else: it imports nothing but the standard library until
``with_streams`` is called."""
import os
import sys


def give_streams() -> None:
    """Run in a helper as it starts: a standard stream it does not have is one that writes to nowhere; one it has stays."""
    for name in ("stdout", "stderr"):
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))


def with_streams():
    """The context in which joblib's helpers are given their streams first. Which work goes to how many of them, and what
    comes back, is as it is outside it."""
    import joblib
    return joblib.parallel_config(backend="loky", initializer=give_streams)
