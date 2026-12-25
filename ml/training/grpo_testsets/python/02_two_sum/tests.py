"""Tests for two_sum.

Against the reference fix:  python3 tests.py
Against another file:       CANDIDATE=buggy.py python3 tests.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import harness  # noqa: E402

c = harness.load_candidate(__file__)


def check(nums, target, expected):
    got = c.two_sum(nums, target)
    return isinstance(got, (list, tuple)) and list(got) == expected


def t0(): return check([2, 7, 11, 15], 9, [0, 1])
def t1(): return check([3, 2, 4], 6, [1, 2])
def t2(): return check([3, 3], 6, [0, 1])
def t3(): return check([1, 5, 9, -2], 7, [2, 3])
def t4(): return check([1, 2, 3], 100, [-1, -1])
def t5(): return check([4, 1, 4], 8, [0, 2])
def t6(): return check([0, 4, 3, 0], 0, [0, 3])


if __name__ == "__main__":
    harness.main(c, [t0, t1, t2, t3, t4, t5, t6])
