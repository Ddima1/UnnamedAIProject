#include <stdbool.h>

/* True if n is 2^k for some k >= 0. A power of two has exactly one bit set, so
 * n & (n - 1) clears it to 0. The parentheses matter: == binds tighter than &. */
bool isPowerOfTwo(int n) {
    return n > 0 && (n & (n - 1)) == 0;   /* n > 0 first: also avoids INT_MIN - 1 overflowing */
}
