#include <stdbool.h>

/* True if t uses exactly the same letters as s (lowercase a-z only), in any order. */
bool isAnagram(const char* s, const char* t) {
    int counts[26] = {0};
    for (int i = 0; s[i] != '\0'; i++) counts[s[i] - 'a']++;
    for (int i = 0; t[i] != '\0'; i++) counts[t[i] - 'a']--;
    for (int i = 0; i < 26; i++) {
        if (counts[i] != 0) return false;   /* extra letters in either string */
    }
    return true;
}
