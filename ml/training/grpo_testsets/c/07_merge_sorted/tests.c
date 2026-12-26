/* Tests for merge.
 * Against the reference fix:  gcc -std=c11 -w tests.c -o tests && ./tests
 * Against another file:       add -DCANDIDATE='"buggy.c"' */
#include "../harness.h"
#ifndef CANDIDATE
#define CANDIDATE "solution.c"
#endif
#define main camilla_candidate_main   /* a main() in the candidate can't clash */
#include CANDIDATE
#undef main

/* out has room for 16 ints, pre-filled with -999, so missing elements and
 * writes past the end (into out[n + m]) are both caught. */
static int camilla_check(const int *a, int n, const int *b, int m, const int *expected) {
    int out[16];
    for (int i = 0; i < 16; i++) out[i] = -999;
    merge(a, n, b, m, out);
    for (int i = 0; i < n + m; i++) if (out[i] != expected[i]) return 0;
    return out[n + m] == -999;
}

static int camilla_t0(void) { int a[] = {1, 3, 5}, b[] = {2, 4, 6}, e[] = {1, 2, 3, 4, 5, 6}; return camilla_check(a, 3, b, 3, e); }
static int camilla_t1(void) { int a[] = {1, 2, 3}, b[] = {0}, e[] = {1, 2, 3}; return camilla_check(a, 3, b, 0, e); }
static int camilla_t2(void) { int a[] = {0}, b[] = {4, 5}, e[] = {4, 5}; return camilla_check(a, 0, b, 2, e); }
static int camilla_t3(void) { int a[] = {5, 6}, b[] = {1, 2}, e[] = {1, 2, 5, 6}; return camilla_check(a, 2, b, 2, e); }
static int camilla_t4(void) { int a[] = {1, 1, 2}, b[] = {1, 3}, e[] = {1, 1, 1, 2, 3}; return camilla_check(a, 3, b, 2, e); }
static int camilla_t5(void) { int a[] = {-3, 0}, b[] = {-2, 10, 11}, e[] = {-3, -2, 0, 10, 11}; return camilla_check(a, 2, b, 3, e); }
static int camilla_t6(void) { int a[] = {7, 8, 9}, b[] = {1}, e[] = {1, 7, 8, 9}; return camilla_check(a, 3, b, 1, e); }

CAMILLA_MAIN(camilla_t0, camilla_t1, camilla_t2, camilla_t3, camilla_t4, camilla_t5, camilla_t6)
