"""Tests for roman_to_int.

Against the reference fix:  python3 tests.py
Against another file:       CANDIDATE=buggy.py python3 tests.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import harness  # noqa: E402

c = harness.load_candidate(__file__)


def t0(): return c.roman_to_int("III") == 3
def t1(): return c.roman_to_int("IV") == 4
def t2(): return c.roman_to_int("IX") == 9
def t3(): return c.roman_to_int("LVIII") == 58
def t4(): return c.roman_to_int("MCMXCIV") == 1994
def t5(): return c.roman_to_int("XL") == 40
def t6(): return c.roman_to_int("MMXXVI") == 2026
def t7(): return c.roman_to_int("CDXLIV") == 444


if __name__ == "__main__":
    harness.main(c, [t0, t1, t2, t3, t4, t5, t6, t7])
