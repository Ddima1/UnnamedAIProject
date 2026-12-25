"""Tests for reverse.

Against the reference fix:  python3 tests.py
Against another file:       CANDIDATE=buggy.py python3 tests.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import harness  # noqa: E402

c = harness.load_candidate(__file__)


def t0(): return c.reverse(123) == 321
def t1(): return c.reverse(-123) == -321
def t2(): return c.reverse(120) == 21
def t3(): return c.reverse(0) == 0
def t4(): return c.reverse(1534236469) == 0
def t5(): return c.reverse(-2147483648) == 0
def t6(): return c.reverse(1463847412) == 2147483641
def t7(): return c.reverse(10) == 1
def t8(): return c.reverse(-10) == -1


if __name__ == "__main__":
    harness.main(c, [t0, t1, t2, t3, t4, t5, t6, t7, t8])
