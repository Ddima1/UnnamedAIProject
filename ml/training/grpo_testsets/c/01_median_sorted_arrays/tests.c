/* Tests for findMedianSortedArrays (same cases as debug_samples.TEST_CASES).
 * Against the reference fix:  gcc -std=c11 -w tests.c -o tests && ./tests
 * Against another file:       add -DCANDIDATE='"buggy.c"' */
#include "../harness.h"
#ifndef CANDIDATE
#define CANDIDATE "solution.c"
#endif
#define main camilla_candidate_main   /* a main() in the candidate can't clash */
#include CANDIDATE
#undef main

static int camilla_check(int *a, int n, int *b, int m, double expected) {
    double got = findMedianSortedArrays(a, n, b, m);
    double diff = got - expected;
    return diff < 1e-6 && diff > -1e-6;
}

static int camilla_t0(void) { int a[] = {1, 3}, b[] = {2}; return camilla_check(a, 2, b, 1, 2.0); }
static int camilla_t1(void) { int a[] = {1, 2}, b[] = {3, 4}; return camilla_check(a, 2, b, 2, 2.5); }
static int camilla_t2(void) { int b[] = {1}; return camilla_check(NULL, 0, b, 1, 1.0); }
static int camilla_t3(void) { int a[] = {0, 0}, b[] = {0, 0}; return camilla_check(a, 2, b, 2, 0.0); }
static int camilla_t4(void) { int a[] = {1, 3}, b[] = {2, 7}; return camilla_check(a, 2, b, 2, 2.5); }
static int camilla_t5(void) { int a[] = {2}, b[] = {1, 3, 4}; return camilla_check(a, 1, b, 3, 2.5); }
static int camilla_t6(void) { int a[] = {1, 2, 3, 4, 5}, b[] = {6, 7, 8}; return camilla_check(a, 5, b, 3, 4.5); }

CAMILLA_MAIN(camilla_t0, camilla_t1, camilla_t2, camilla_t3, camilla_t4, camilla_t5, camilla_t6)
