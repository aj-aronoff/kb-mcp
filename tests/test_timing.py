import asyncio

import pytest

from kb_mcp.timing import retry, timed


def test_timed_sync_uses_stderr_not_stdout(capsys):
    @timed("add")
    def add(a, b):
        """Add."""
        return a + b

    assert add(2, 3) == 5
    assert (add.__name__, add.__doc__) == ("add", "Add.")
    out, err = capsys.readouterr()
    assert out == "" and err.startswith("add: ")


def test_timed_async_measures_the_wait(capsys):
    @timed("slow")
    async def slow():
        await asyncio.sleep(0.05)
        return "done"

    assert asyncio.run(slow()) == "done"
    out, err = capsys.readouterr()
    assert out == "" and float(err.split()[1]) >= 45


def test_retry_async_tries_again():
    calls = []

    @retry(times=3, delay=0)
    async def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise ConnectionError
        return "ok"

    assert asyncio.run(flaky()) == "ok" and len(calls) == 3


def test_retry_sync_gives_up_and_raises():
    calls = []

    @retry(times=2, delay=0)
    def broken():
        calls.append(1)
        raise ConnectionError

    with pytest.raises(ConnectionError):
        broken()
    assert len(calls) == 2


def test_retry_leaves_other_errors_alone():
    calls = []

    @retry(times=3, delay=0)
    def bug():
        calls.append(1)
        raise ValueError

    with pytest.raises(ValueError):
        bug()
    assert len(calls) == 1
