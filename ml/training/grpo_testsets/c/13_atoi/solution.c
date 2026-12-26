#include <ctype.h>
#include <limits.h>

/* Parse an int like C's atoi: skip leading spaces, one optional sign, then
 * digits until the first non-digit; clamp to [INT_MIN, INT_MAX]; 0 if no digits. */
int myAtoi(const char* s) {
    int i = 0;
    while (s[i] == ' ') i++;   /* whitespace comes before the sign */
    int sign = 1;
    if (s[i] == '+' || s[i] == '-') {
        if (s[i] == '-') sign = -1;
        i++;
    }
    long long result = 0;
    while (isdigit((unsigned char)s[i])) {
        result = result * 10 + (s[i] - '0');
        if (sign * result > INT_MAX) return INT_MAX;   /* clamp before it can overflow */
        if (sign * result < INT_MIN) return INT_MIN;
        i++;
    }
    return (int)(sign * result);
}
