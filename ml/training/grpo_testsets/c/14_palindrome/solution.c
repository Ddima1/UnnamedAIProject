#include <ctype.h>
#include <stdbool.h>
#include <string.h>

/* True if s reads the same both ways, looking only at letters and digits and
 * ignoring case ("A man, a plan, a canal: Panama" is one). */
bool isPalindrome(const char* s) {
    int i = 0;
    int j = (int)strlen(s) - 1;
    while (i < j) {
        if (!isalnum((unsigned char)s[i])) { i++; continue; }
        if (!isalnum((unsigned char)s[j])) { j--; continue; }
        if (tolower((unsigned char)s[i]) != tolower((unsigned char)s[j])) return false;
        i++;
        j--;
    }
    return true;
}
