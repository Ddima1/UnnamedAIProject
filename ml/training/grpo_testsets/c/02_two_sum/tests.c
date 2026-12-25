/* Tests for twoSum.
 * Against the reference fix:  gcc -std=c11 -w tests.c -o tests && ./tests
 * Against another file:       add -DCANDIDATE='"buggy.c"' */
#include "../harness.h"
#ifndef CANDIDATE
#define CANDIDATE "solution.c"
#endif
#define main camilla_candidate_main   /* a main() in the candidate can't clash */
#include CANDIDATE
#undef main

static int camilla_check(int *nums, int n, int target, int ei, int ej) {
    int out[2] = {-7, -7};
    twoSum(nums, n, target, out);
    return out[0] == ei && out[1] == ej;
}

static int camilla_t0(void) { int a[] = {2, 7, 11, 15}; return camilla_check(a, 4, 9, 0, 1); }
static int camilla_t1(void) { int a[] = {3, 2, 4}; return camilla_check(a, 3, 6, 1, 2); }
static int camilla_t2(void) { int a[] = {3, 3}; return camilla_check(a, 2, 6, 0, 1); }
static int camilla_t3(void) { int a[] = {1, 5, 9, -2}; return camilla_check(a, 4, 7, 2, 3); }
static int camilla_t4(void) { int a[] = {1, 2, 3}; return camilla_check(a, 3, 100, -1, -1); }
static int camilla_t5(void) { int a[] = {4, 1, 4}; return camilla_check(a, 3, 8, 0, 2); }
static int camilla_t6(void) { int a[] = {0, 4, 3, 0}; return camilla_check(a, 4, 0, 0, 3); }

CAMILLA_MAIN(camilla_t0, camilla_t1, camilla_t2, camilla_t3, camilla_t4, camilla_t5, camilla_t6)
