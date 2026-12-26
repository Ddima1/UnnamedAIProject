"""Tests for find_median_sorted_arrays (same cases as debug_samples.TEST_CASES).

Against the reference fix:  python3 tests.py
Against another file:       CANDIDATE=buggy.py python3 tests.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import harness  # noqa: E402

c = harness.load_candidate(__file__)


def near(got, expected):
    return isinstance(got, (int, float)) and abs(got - expected) < 1e-6


def t0(): return near(c.find_median_sorted_arrays([1, 3], [2]), 2.0)
def t1(): return near(c.find_median_sorted_arrays([1, 2], [3, 4]), 2.5)
def t2(): return near(c.find_median_sorted_arrays([], [1]), 1.0)
def t3(): return near(c.find_median_sorted_arrays([0, 0], [0, 0]), 0.0)
def t4(): return near(c.find_median_sorted_arrays([1, 3], [2, 7]), 2.5)
def t5(): return near(c.find_median_sorted_arrays([2], [1, 3, 4]), 2.5)
def t6(): return near(c.find_median_sorted_arrays([1, 2, 3, 4, 5], [6, 7, 8]), 4.5)


if __name__ == "__main__":
    harness.main(c, [t0, t1, t2, t3, t4, t5, t6])
