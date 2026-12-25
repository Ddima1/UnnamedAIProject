/* Tests for maxSubArray.
 * Against the reference fix:  gcc -std=c11 -w tests.c -o tests && ./tests
 * Against another file:       add -DCANDIDATE='"buggy.c"' */
#include "../harness.h"
#ifndef CANDIDATE
#define CANDIDATE "solution.c"
#endif
#define main camilla_candidate_main   /* a main() in the candidate can't clash */
#include CANDIDATE
#undef main

static int camilla_t0(void) { int a[] = {-2, 1, -3, 4, -1, 2, 1, -5, 4}; return maxSubArray(a, 9) == 6; }
static int camilla_t1(void) { int a[] = {1}; return maxSubArray(a, 1) == 1; }
static int camilla_t2(void) { int a[] = {5, 4, -1, 7, 8}; return maxSubArray(a, 5) == 23; }
static int camilla_t3(void) { int a[] = {-3, -1, -2}; return maxSubArray(a, 3) == -1; }
static int camilla_t4(void) { int a[] = {-5}; return maxSubArray(a, 1) == -5; }
static int camilla_t5(void) { int a[] = {0, -1, 0}; return maxSubArray(a, 3) == 0; }
static int camilla_t6(void) { int a[] = {2, -1, 2, -1, 2}; return maxSubArray(a, 5) == 4; }
static int camilla_t7(void) { int a[] = {-2, -3, 4, -1, -2, 1, 5, -3}; return maxSubArray(a, 8) == 7; }

CAMILLA_MAIN(camilla_t0, camilla_t1, camilla_t2, camilla_t3, camilla_t4, camilla_t5, camilla_t6, camilla_t7)
