"""Tests for merge.

Against the reference fix:  python3 tests.py
Against another file:       CANDIDATE=buggy.py python3 tests.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import harness  # noqa: E402

c = harness.load_candidate(__file__)


def t0(): return c.merge([1, 3, 5], [2, 4, 6]) == [1, 2, 3, 4, 5, 6]
def t1(): return c.merge([1, 2, 3], []) == [1, 2, 3]
def t2(): return c.merge([], [4, 5]) == [4, 5]
def t3(): return c.merge([5, 6], [1, 2]) == [1, 2, 5, 6]
def t4(): return c.merge([1, 1, 2], [1, 3]) == [1, 1, 1, 2, 3]
def t5(): return c.merge([-3, 0], [-2, 10, 11]) == [-3, -2, 0, 10, 11]
def t6(): return c.merge([7, 8, 9], [1]) == [1, 7, 8, 9]


if __name__ == "__main__":
    harness.main(c, [t0, t1, t2, t3, t4, t5, t6])
