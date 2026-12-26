"""Tests for longest_common_prefix.

Against the reference fix:  python3 tests.py
Against another file:       CANDIDATE=buggy.py python3 tests.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import harness  # noqa: E402

c = harness.load_candidate(__file__)


def t0(): return c.longest_common_prefix(["flower", "flow", "flight"]) == "fl"
def t1(): return c.longest_common_prefix(["dog", "racecar", "car"]) == ""
def t2(): return c.longest_common_prefix(["alone"]) == "alone"
def t3(): return c.longest_common_prefix([]) == ""
def t4(): return c.longest_common_prefix(["", "b"]) == ""
def t5(): return c.longest_common_prefix(["interspecies", "interstellar", "interstate"]) == "inters"
def t6(): return c.longest_common_prefix(["ab", "a"]) == "a"


if __name__ == "__main__":
    harness.main(c, [t0, t1, t2, t3, t4, t5, t6])
