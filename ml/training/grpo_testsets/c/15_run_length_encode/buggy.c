#include <stdio.h>
#include <stdlib.h>
#include <string.h>

char* runLengthEncode(const char* s) {
    int n = strlen(s);
    char* out = malloc(n);
    int k = 0;
    int count = 1;
    for (int i = 1; i < n; i++) {
        if (s[i] == s[i - 1]) {
            count++;
        } else {
            k += sprintf(out + k, "%c%d", s[i - 1], count);
            count = 1;
        }
    }
    return out;
}
