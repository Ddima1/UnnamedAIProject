"""Tests for max_sub_array.

Against the reference fix:  python3 tests.py
Against another file:       CANDIDATE=buggy.py python3 tests.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import harness  # noqa: E402

c = harness.load_candidate(__file__)


def t0(): return c.max_sub_array([-2, 1, -3, 4, -1, 2, 1, -5, 4]) == 6
def t1(): return c.max_sub_array([1]) == 1
def t2(): return c.max_sub_array([5, 4, -1, 7, 8]) == 23
def t3(): return c.max_sub_array([-3, -1, -2]) == -1
def t4(): return c.max_sub_array([-5]) == -5
def t5(): return c.max_sub_array([0, -1, 0]) == 0
def t6(): return c.max_sub_array([2, -1, 2, -1, 2]) == 4
def t7(): return c.max_sub_array([-2, -3, 4, -1, -2, 1, 5, -3]) == 7


if __name__ == "__main__":
    harness.main(c, [t0, t1, t2, t3, t4, t5, t6, t7])
