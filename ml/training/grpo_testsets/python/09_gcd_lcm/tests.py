"""Tests for gcd and lcm.

Against the reference fix:  python3 tests.py
Against another file:       CANDIDATE=buggy.py python3 tests.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import harness  # noqa: E402

c = harness.load_candidate(__file__)


def t0(): return c.gcd(12, 18) == 6
def t1(): return c.gcd(17, 5) == 1
def t2(): return c.gcd(0, 7) == 7
def t3(): return c.lcm(4, 6) == 12
def t4(): return c.lcm(21, 6) == 42
def t5(): return c.lcm(123456789012, 98765432109) == 4064421037853274395436
def t6(): return c.lcm(0, 5) == 0
def t7(): return c.lcm(0, 0) == 0


if __name__ == "__main__":
    harness.main(c, [t0, t1, t2, t3, t4, t5, t6, t7])
