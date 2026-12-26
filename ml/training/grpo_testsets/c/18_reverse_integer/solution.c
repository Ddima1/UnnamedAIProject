#include <limits.h>

/* Reverse the decimal digits of x (keeping its sign); 0 if the result doesn't fit in an int. */
int reverse(int x) {
    long long rev = 0;   /* wide enough that the overflow check itself can't overflow */
    while (x != 0) {
        rev = rev * 10 + x % 10;   /* C's % keeps the sign, so negatives work */
        x /= 10;
    }
    if (rev > INT_MAX || rev < INT_MIN) return 0;
    return (int)rev;
}
