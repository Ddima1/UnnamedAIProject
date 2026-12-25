#include <ctype.h>
#include <limits.h>

int myAtoi(const char* s) {
    int i = 0;
    int sign = 1;
    if (s[i] == '-') {
        sign = -1;
        i++;
    }
    while (s[i] == ' ') i++;
    int result = 0;
    while (isdigit(s[i])) {
        result = result * 10 + (s[i] - '0');
        i++;
    }
    return sign * result;
}
