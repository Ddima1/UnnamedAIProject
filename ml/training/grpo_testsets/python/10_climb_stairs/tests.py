"""Tests for climb_stairs.

Against the reference fix:  python3 tests.py
Against another file:       CANDIDATE=buggy.py python3 tests.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import harness  # noqa: E402

c = harness.load_candidate(__file__)


def t0(): return c.climb_stairs(1) == 1
def t1(): return c.climb_stairs(2) == 2
def t2(): return c.climb_stairs(3) == 3
def t3(): return c.climb_stairs(5) == 8
def t4(): return c.climb_stairs(10) == 89
def t5(): return c.climb_stairs(45) == 1836311903
def t6(): return c.climb_stairs(50) == 20365011074
def t7(): return c.climb_stairs(90) == 4660046610375530309


if __name__ == "__main__":
    harness.main(c, [t0, t1, t2, t3, t4, t5, t6, t7])
