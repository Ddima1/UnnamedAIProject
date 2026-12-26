"""Tests for run_length_encode.

Against the reference fix:  python3 tests.py
Against another file:       CANDIDATE=buggy.py python3 tests.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import harness  # noqa: E402

c = harness.load_candidate(__file__)


def t0(): return c.run_length_encode("aaab") == "a3b1"
def t1(): return c.run_length_encode("") == ""
def t2(): return c.run_length_encode("abc") == "a1b1c1"
def t3(): return c.run_length_encode("aaaaaaaaaaaa") == "a12"
def t4(): return c.run_length_encode("aabbbcccc") == "a2b3c4"
def t5(): return c.run_length_encode("z") == "z1"
def t6(): return c.run_length_encode("abba") == "a1b2a1"


if __name__ == "__main__":
    harness.main(c, [t0, t1, t2, t3, t4, t5, t6])
