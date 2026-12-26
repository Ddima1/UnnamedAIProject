"""Tests for remove_duplicates.

Against the reference fix:  python3 tests.py
Against another file:       CANDIDATE=buggy.py python3 tests.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import harness  # noqa: E402

c = harness.load_candidate(__file__)


def check(nums, expected):
    k = c.remove_duplicates(nums)
    return k == len(expected) and nums[:k] == expected


def t0(): return check([1, 1, 2], [1, 2])
def t1(): return check([0, 0, 1, 1, 1, 2, 2, 3, 3, 4], [0, 1, 2, 3, 4])
def t2(): return check([1, 2, 3], [1, 2, 3])
def t3(): return check([], [])
def t4(): return check([1, 1, 1], [1])
def t5(): return check([-3, -3, 0, 5, 5], [-3, 0, 5])
def t6(): return check([7], [7])


if __name__ == "__main__":
    harness.main(c, [t0, t1, t2, t3, t4, t5, t6])
