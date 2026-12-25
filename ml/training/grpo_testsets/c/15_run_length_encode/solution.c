#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Run-length encode s ("aaab" -> "a3b1") into a new malloc'd string the caller frees. */
char* runLengthEncode(const char* s) {
    size_t n = strlen(s);
    char* out = malloc(2 * n + 1);   /* worst case: every run is 1 long -> 2 chars each */
    size_t k = 0;
    size_t i = 0;
    while (i < n) {
        size_t j = i;
        while (j < n && s[j] == s[i]) j++;
        k += sprintf(out + k, "%c%zu", s[i], j - i);
        i = j;
    }
    out[k] = '\0';   /* also covers the empty string */
    return out;
}
