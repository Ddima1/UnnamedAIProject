"""Tests for transpose.

Against the reference fix:  python3 tests.py
Against another file:       CANDIDATE=buggy.py python3 tests.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import harness  # noqa: E402

c = harness.load_candidate(__file__)


def t0(): return c.transpose([[1, 2], [3, 4]]) == [[1, 3], [2, 4]]
def t1(): return c.transpose([[1, 2, 3], [4, 5, 6], [7, 8, 9]]) == [[1, 4, 7], [2, 5, 8], [3, 6, 9]]
def t2(): return c.transpose([[1, 2, 3], [4, 5, 6]]) == [[1, 4], [2, 5], [3, 6]]
def t3(): return c.transpose([[1, 2], [3, 4], [5, 6]]) == [[1, 3, 5], [2, 4, 6]]
def t4(): return c.transpose([[1, 2, 3, 4]]) == [[1], [2], [3], [4]]
def t5(): return c.transpose([[1], [2], [3], [4]]) == [[1, 2, 3, 4]]
def t6(): return c.transpose([[42]]) == [[42]]


if __name__ == "__main__":
    harness.main(c, [t0, t1, t2, t3, t4, t5, t6])
