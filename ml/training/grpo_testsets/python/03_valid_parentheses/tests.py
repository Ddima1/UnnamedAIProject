"""Tests for is_valid.

Against the reference fix:  python3 tests.py
Against another file:       CANDIDATE=buggy.py python3 tests.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import harness  # noqa: E402

c = harness.load_candidate(__file__)


def t0(): return c.is_valid("()") is True
def t1(): return c.is_valid("()[]{}") is True
def t2(): return c.is_valid("(]") is False
def t3(): return c.is_valid("([)]") is False
def t4(): return c.is_valid("{[]}") is True
def t5(): return c.is_valid("((") is False
def t6(): return c.is_valid("){") is False
def t7(): return c.is_valid("") is True
def t8(): return c.is_valid("((()))[") is False


if __name__ == "__main__":
    harness.main(c, [t0, t1, t2, t3, t4, t5, t6, t7, t8])
