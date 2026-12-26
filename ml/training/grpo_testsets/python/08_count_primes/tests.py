"""Tests for count_primes.

Against the reference fix:  python3 tests.py
Against another file:       CANDIDATE=buggy.py python3 tests.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import harness  # noqa: E402

c = harness.load_candidate(__file__)


def t0(): return c.count_primes(10) == 4
def t1(): return c.count_primes(0) == 0
def t2(): return c.count_primes(1) == 0
def t3(): return c.count_primes(2) == 0
def t4(): return c.count_primes(3) == 1
def t5(): return c.count_primes(11) == 4
def t6(): return c.count_primes(100) == 25
def t7(): return c.count_primes(13) == 5
def t8(): return c.count_primes(100000) == 9592


if __name__ == "__main__":
    harness.main(c, [t0, t1, t2, t3, t4, t5, t6, t7, t8])
