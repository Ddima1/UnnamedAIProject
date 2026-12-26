def gcd(a, b):
    """Greatest common divisor of a, b >= 0 (Euclid); gcd(0, 0) == 0."""
    while b != 0:
        a, b = b, a % b
    return a


def lcm(a, b):
    """Least common multiple of a, b >= 0; 0 if either is 0. Uses // so big values stay exact."""
    if a == 0 or b == 0:
        return 0
    return a // gcd(a, b) * b
