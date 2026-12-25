/* Ways to climb n >= 1 stairs taking 1 or 2 at a time. Grows like Fibonacci,
 * so it needs long long: n = 90 is about 4.7e18. */
long long climbStairs(int n) {
    if (n <= 1) return 1;
    long long prev = 1, cur = 1;
    for (int i = 2; i <= n; i++) {
        long long next = prev + cur;
        prev = cur;
        cur = next;
    }
    return cur;
}
