"""Shared runner for the Python GRPO test sets, imported by every tests.py.

load_candidate() compiles the candidate file and runs it as a module named
"candidate" (so its ``if __name__ == "__main__"`` block does not run). main()
runs each test in its own forked child with a time limit, so an exception, a
crash or an infinite loop fails only that test. A test passes only if it
returns ``True`` and the child reports that through a private pipe, so
candidate code that exits or prints its own result lines cannot fake a pass.

Output, one flushed line each:
    <tag> COMPILE_ERROR <detail>   the candidate has a syntax error
    <tag> LOAD_ERROR <detail>      it could not be read, or raised while loading
    <tag> <index> PASS|FAIL
    <tag> SUMMARY <passed> <total>
<tag> is argv[1] when given (the reward should pass a fresh random value on
every run), else TEST. The candidate file is $CANDIDATE, resolved against the
tests.py folder; default solution.py. Exit status is 0 only when all pass.
"""

import os
import select
import signal
import sys
import types

TIME_LIMIT = 2  # seconds per test, and for loading the candidate


class _Timeout(BaseException):
    """Raised by SIGALRM; a BaseException so a plain ``except Exception`` can't swallow it."""


def _on_alarm(signum, frame):
    raise _Timeout()


def _tag():
    return sys.argv[1] if len(sys.argv) > 1 else "TEST"


def load_candidate(tests_file, default="solution.py"):
    """Return the candidate module, or None after printing COMPILE_ERROR / LOAD_ERROR."""
    folder = os.path.dirname(os.path.abspath(tests_file))
    path = os.path.join(folder, os.environ.get("CANDIDATE", default))
    tag = _tag()
    try:
        with open(path, encoding="utf-8") as f:
            source = f.read()
        code = compile(source, path, "exec")
    except SyntaxError as e:  # includes IndentationError
        print(f"{tag} COMPILE_ERROR {type(e).__name__} line {e.lineno}", flush=True)
        return None
    except (OSError, ValueError) as e:
        print(f"{tag} LOAD_ERROR {type(e).__name__}", flush=True)
        return None
    module = types.ModuleType("candidate")
    module.__file__ = path
    signal.signal(signal.SIGALRM, _on_alarm)
    signal.alarm(TIME_LIMIT)
    try:
        exec(code, module.__dict__)
    except BaseException as e:
        print(f"{tag} LOAD_ERROR {type(e).__name__}", flush=True)
        return None
    finally:
        signal.alarm(0)
    return module


def _run_one(test):
    """Run one test in a forked child; True only if it returned True in time."""
    sys.stdout.flush()
    sys.stderr.flush()
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(r)
        ok = False
        try:
            signal.signal(signal.SIGALRM, _on_alarm)
            signal.alarm(TIME_LIMIT)
            ok = test() is True
        except BaseException:
            ok = False
        if ok:
            os.write(w, b"P")
        os._exit(0)
    os.close(w)
    ready, _, _ = select.select([r], [], [], TIME_LIMIT + 1)
    if not ready:  # the child swallowed the alarm: kill it
        os.kill(pid, signal.SIGKILL)
    data = os.read(r, 1) if ready else b""
    os.close(r)
    os.waitpid(pid, 0)
    return data == b"P"


def main(candidate, tests):
    """Run every test (all FAIL if the candidate didn't load), print results, exit."""
    tag = _tag()
    passed = 0
    for i, test in enumerate(tests):
        ok = candidate is not None and _run_one(test)
        passed += ok
        print(f"{tag} {i} {'PASS' if ok else 'FAIL'}", flush=True)
    print(f"{tag} SUMMARY {passed} {len(tests)}", flush=True)
    sys.exit(0 if passed == len(tests) else 1)
