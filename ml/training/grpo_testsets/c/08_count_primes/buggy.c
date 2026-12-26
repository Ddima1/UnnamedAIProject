#include <stdlib.h>

int countPrimes(int n) {
    char* composite = calloc(n, 1);
    int count = 0;
    for (int i = 2; i <= n; i++) {
        if (composite[i]) continue;
        count++;
        for (int j = i * 2; j <= n; j += i) composite[j] = 1;
    }
    free(composite);
    return count;
}
