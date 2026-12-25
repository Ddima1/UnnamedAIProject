"""Tests for rotate.

Against the reference fix:  python3 tests.py
Against another file:       CANDIDATE=buggy.py python3 tests.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import harness  # noqa: E402

c = harness.load_candidate(__file__)


def check(nums, k, expected):
    c.rotate(nums, k)
    return nums == expected


def t0(): return check([1, 2, 3, 4, 5, 6, 7], 3, [5, 6, 7, 1, 2, 3, 4])
def t1(): return check([-1, -100, 3, 99], 2, [3, 99, -1, -100])
def t2(): return check([1, 2], 0, [1, 2])
def t3(): return check([1, 2, 3], 4, [3, 1, 2])
def t4(): return check([1, 2], 5, [2, 1])
def t5(): return check([1, 2, 3, 4, 5, 6], 6, [1, 2, 3, 4, 5, 6])
def t6(): return check([9], 3, [9])


if __name__ == "__main__":
    harness.main(c, [t0, t1, t2, t3, t4, t5, t6])
