def is_power_of_two(n):
    """True if n is 2**k for some k >= 0: positive, with exactly one bit set (so n & (n - 1) clears it to 0)."""
    return n > 0 and n & (n - 1) == 0  # in Python & binds tighter than ==, unlike C
