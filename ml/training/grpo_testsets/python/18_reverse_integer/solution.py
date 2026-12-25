INT_MAX = 2**31 - 1
INT_MIN = -(2**31)


def reverse(x):
    """Reverse the decimal digits of x (keeping its sign); 0 if the result is outside 32-bit range."""
    sign = -1 if x < 0 else 1
    x = abs(x)  # Python's % and // round toward -infinity, so work on the magnitude
    rev = 0
    while x != 0:
        rev = rev * 10 + x % 10
        x //= 10
    rev *= sign
    return rev if INT_MIN <= rev <= INT_MAX else 0
