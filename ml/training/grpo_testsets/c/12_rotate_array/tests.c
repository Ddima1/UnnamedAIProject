/* Tests for rotate.
 * Against the reference fix:  gcc -std=c11 -w tests.c -o tests && ./tests
 * Against another file:       add -DCANDIDATE='"buggy.c"' */
#include "../harness.h"
#ifndef CANDIDATE
#define CANDIDATE "solution.c"
#endif
#define main camilla_candidate_main   /* a main() in the candidate can't clash */
#include CANDIDATE
#undef main

/* The array sits in the middle of a guarded buffer, so out-of-bounds writes are caught. */
static int camilla_check(const int *in, int n, int k, const int *expected) {
    int buf[24];
    for (int i = 0; i < 24; i++) buf[i] = -999;
    int *a = buf + 8;
    for (int i = 0; i < n; i++) a[i] = in[i];
    rotate(a, n, k);
    for (int i = 0; i < n; i++) if (a[i] != expected[i]) return 0;
    for (int i = 0; i < 8; i++) if (buf[i] != -999) return 0;
    for (int i = 8 + n; i < 24; i++) if (buf[i] != -999) return 0;
    return 1;
}

static int camilla_t0(void) { int a[] = {1, 2, 3, 4, 5, 6, 7}, e[] = {5, 6, 7, 1, 2, 3, 4}; return camilla_check(a, 7, 3, e); }
static int camilla_t1(void) { int a[] = {-1, -100, 3, 99}, e[] = {3, 99, -1, -100}; return camilla_check(a, 4, 2, e); }
static int camilla_t2(void) { int a[] = {1, 2}, e[] = {1, 2}; return camilla_check(a, 2, 0, e); }
static int camilla_t3(void) { int a[] = {1, 2, 3}, e[] = {3, 1, 2}; return camilla_check(a, 3, 4, e); }
static int camilla_t4(void) { int a[] = {1, 2}, e[] = {2, 1}; return camilla_check(a, 2, 5, e); }
static int camilla_t5(void) { int a[] = {1, 2, 3, 4, 5, 6}, e[] = {1, 2, 3, 4, 5, 6}; return camilla_check(a, 6, 6, e); }
static int camilla_t6(void) { int a[] = {9}, e[] = {9}; return camilla_check(a, 1, 3, e); }

CAMILLA_MAIN(camilla_t0, camilla_t1, camilla_t2, camilla_t3, camilla_t4, camilla_t5, camilla_t6)
