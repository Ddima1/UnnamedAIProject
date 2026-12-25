/* Tests for removeDuplicates.
 * Against the reference fix:  gcc -std=c11 -w tests.c -o tests && ./tests
 * Against another file:       add -DCANDIDATE='"buggy.c"' */
#include "../harness.h"
#ifndef CANDIDATE
#define CANDIDATE "solution.c"
#endif
#define main camilla_candidate_main   /* a main() in the candidate can't clash */
#include CANDIDATE
#undef main

/* Checks the returned k and the first k elements; the array sits in a guarded buffer. */
static int camilla_check(const int *in, int n, const int *expected, int ek) {
    int buf[32];
    for (int i = 0; i < 32; i++) buf[i] = -999;
    int *a = buf + 8;
    for (int i = 0; i < n; i++) a[i] = in[i];
    int k = removeDuplicates(a, n);
    if (k != ek) return 0;
    for (int i = 0; i < k; i++) if (a[i] != expected[i]) return 0;
    for (int i = 0; i < 8; i++) if (buf[i] != -999) return 0;
    for (int i = 8 + n; i < 32; i++) if (buf[i] != -999) return 0;
    return 1;
}

static int camilla_t0(void) { int a[] = {1, 1, 2}, e[] = {1, 2}; return camilla_check(a, 3, e, 2); }
static int camilla_t1(void) { int a[] = {0, 0, 1, 1, 1, 2, 2, 3, 3, 4}, e[] = {0, 1, 2, 3, 4}; return camilla_check(a, 10, e, 5); }
static int camilla_t2(void) { int a[] = {1, 2, 3}, e[] = {1, 2, 3}; return camilla_check(a, 3, e, 3); }
static int camilla_t3(void) { int a[] = {0}, e[] = {0}; return camilla_check(a, 0, e, 0); }
static int camilla_t4(void) { int a[] = {1, 1, 1}, e[] = {1}; return camilla_check(a, 3, e, 1); }
static int camilla_t5(void) { int a[] = {-3, -3, 0, 5, 5}, e[] = {-3, 0, 5}; return camilla_check(a, 5, e, 3); }
static int camilla_t6(void) { int a[] = {7}, e[] = {7}; return camilla_check(a, 1, e, 1); }

CAMILLA_MAIN(camilla_t0, camilla_t1, camilla_t2, camilla_t3, camilla_t4, camilla_t5, camilla_t6)
