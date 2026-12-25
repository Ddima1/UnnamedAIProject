#include <stdlib.h>

/* Number of primes strictly less than n (sieve of Eratosthenes). */
int countPrimes(int n) {
    if (n < 3) return 0;
    char* composite = calloc(n, 1);
    int count = 0;
    for (int i = 2; i < n; i++) {
        if (composite[i]) continue;
        count++;
        for (long long j = (long long)i * i; j < n; j += i) composite[j] = 1;   /* i*i can overflow int */
    }
    free(composite);
    return count;
}
