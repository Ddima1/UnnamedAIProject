/* Greatest common divisor of a, b >= 0 (Euclid); gcd(0, 0) = 0. */
int gcd(int a, int b) {
    while (b != 0) {
        int t = a % b;
        a = b;
        b = t;
    }
    return a;
}

/* Least common multiple of a, b >= 0; 0 if either is 0. Divides before
 * multiplying, so it doesn't overflow when the result fits in an int. */
int lcm(int a, int b) {
    if (a == 0 || b == 0) return 0;
    return a / gcd(a, b) * b;
}
