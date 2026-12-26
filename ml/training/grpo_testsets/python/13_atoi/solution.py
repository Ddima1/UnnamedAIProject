INT_MAX = 2**31 - 1
INT_MIN = -(2**31)


def my_atoi(s):
    """Parse an int like C's atoi: skip leading spaces, one optional sign, then
    digits until the first non-digit; clamp to 32-bit range; 0 if no digits."""
    i = 0
    while i < len(s) and s[i] == " ":  # whitespace comes before the sign
        i += 1
    sign = 1
    if i < len(s) and s[i] in "+-":
        if s[i] == "-":
            sign = -1
        i += 1
    result = 0
    while i < len(s) and s[i].isdigit():
        result = result * 10 + int(s[i])
        i += 1
    return max(INT_MIN, min(INT_MAX, sign * result))
