"""Tests for is_palindrome.

Against the reference fix:  python3 tests.py
Against another file:       CANDIDATE=buggy.py python3 tests.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import harness  # noqa: E402

c = harness.load_candidate(__file__)


def t0(): return c.is_palindrome("A man, a plan, a canal: Panama") is True
def t1(): return c.is_palindrome("race a car") is False
def t2(): return c.is_palindrome(" ") is True
def t3(): return c.is_palindrome("") is True
def t4(): return c.is_palindrome("No 'x' in Nixon") is True
def t5(): return c.is_palindrome("abcba") is True
def t6(): return c.is_palindrome("ab") is False
def t7(): return c.is_palindrome("0P") is False
def t8(): return c.is_palindrome("Was it a car or a cat I saw?") is True


if __name__ == "__main__":
    harness.main(c, [t0, t1, t2, t3, t4, t5, t6, t7, t8])
