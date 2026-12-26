"""Tests for binary_search.

Against the reference fix:  python3 tests.py
Against another file:       CANDIDATE=buggy.py python3 tests.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import harness  # noqa: E402

c = harness.load_candidate(__file__)


ODD = [1, 3, 5, 7, 9]


def t0(): return c.binary_search(ODD, 5) == 2
def t1(): return c.binary_search(ODD, 1) == 0
def t2(): return c.binary_search(ODD, 9) == 4
def t3(): return c.binary_search(ODD, 4) == -1
def t4(): return c.binary_search([], 3) == -1
def t5(): return c.binary_search([2], 2) == 0
def t6(): return c.binary_search(ODD, 3) == 1
def t7(): return c.binary_search([10, 20, 30, 40], 40) == 3
def t8(): return c.binary_search(ODD, 10) == -1


if __name__ == "__main__":
    harness.main(c, [t0, t1, t2, t3, t4, t5, t6, t7, t8])
