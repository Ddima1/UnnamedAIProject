"""Tests for my_atoi.

Against the reference fix:  python3 tests.py
Against another file:       CANDIDATE=buggy.py python3 tests.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import harness  # noqa: E402

c = harness.load_candidate(__file__)


INT_MAX = 2**31 - 1
INT_MIN = -(2**31)


def t0(): return c.my_atoi("42") == 42
def t1(): return c.my_atoi("   -42") == -42
def t2(): return c.my_atoi("4193 with words") == 4193
def t3(): return c.my_atoi("words 987") == 0
def t4(): return c.my_atoi("-91283472332") == INT_MIN
def t5(): return c.my_atoi("+1") == 1
def t6(): return c.my_atoi("2147483648") == INT_MAX
def t7(): return c.my_atoi("  0000123") == 123
def t8(): return c.my_atoi("-") == 0
def t9(): return c.my_atoi("") == 0


if __name__ == "__main__":
    harness.main(c, [t0, t1, t2, t3, t4, t5, t6, t7, t8, t9])
