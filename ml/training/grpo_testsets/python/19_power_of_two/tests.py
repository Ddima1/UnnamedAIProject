"""Tests for is_power_of_two.

Against the reference fix:  python3 tests.py
Against another file:       CANDIDATE=buggy.py python3 tests.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import harness  # noqa: E402

c = harness.load_candidate(__file__)


# == rather than "is", so an answer returning 0/1 instead of a bool still counts.
def t0(): return c.is_power_of_two(1) == True  # noqa: E712
def t1(): return c.is_power_of_two(16) == True  # noqa: E712
def t2(): return c.is_power_of_two(3) == False  # noqa: E712
def t3(): return c.is_power_of_two(0) == False  # noqa: E712
def t4(): return c.is_power_of_two(1073741824) == True  # noqa: E712
def t5(): return c.is_power_of_two(6) == False  # noqa: E712
def t6(): return c.is_power_of_two(-16) == False  # noqa: E712
def t7(): return c.is_power_of_two(2) == True  # noqa: E712
def t8(): return c.is_power_of_two(-2147483648) == False  # noqa: E712


if __name__ == "__main__":
    harness.main(c, [t0, t1, t2, t3, t4, t5, t6, t7, t8])
