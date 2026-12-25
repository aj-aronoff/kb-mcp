"""Timing and retry decorators for ordinary and async functions."""

import asyncio

import functools
import inspect
import sys
import time

def timed(label=None):
    """Print how long a call took. Goes to stderr: stdout belongs to MCP."""

    def decorate(fn):
        name = label or fn.__name__

        def report(start):
            ms = (time.perf_counter() - start) * 1000
            print(f"{name}: {ms:.1f} ms", file=sys.stderr, flush=True)

        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def wrapper(*args, **kwargs):
                start = time.perf_counter()
                try:
                    return await fn(*args, **kwargs)
                finally:
                    report(start)

        else:

            @functools.wraps(fn)
            def wrapper(*args, **kwargs):
                start = time.perf_counter()
                try:
                    return fn(*args, **kwargs)
                finally:
                    report(start)

        return wrapper

    return decorate


def retry(times, delay=0.1, on=(ConnectionError, TimeoutError)):
    """Try up to `times` times in total, but only for errors worth retrying."""
    if times < 1:
        raise ValueError("times must be at least 1")

    def decorate(fn):
        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def wrapper(*args, **kwargs):
                for attempt in range(1, times + 1):
                    try:
                        return await fn(*args, **kwargs)
                    except on:
                        if attempt == times:
                            raise
                        await asyncio.sleep(delay)

        else:

            @functools.wraps(fn)
            def wrapper(*args, **kwargs):
                for attempt in range(1, times + 1):
                    try:
                        return fn(*args, **kwargs)
                    except on:
                        if attempt == times:
                            raise
                        time.sleep(delay)

        return wrapper

    return decorate 

