#include <ctype.h>
#include <stdbool.h>
#include <string.h>

bool isPalindrome(const char* s {
    int i = 0;
    int j = strlen(s) - 1;
    while (i < j) {
        if (s[i] == ' ') { i++; continue; }
        if (s[j] == ' ') { j--; continue; }
        if (s[i] != s[j]) return false;
        i++;
        j--;
    }
    return true;
}
