/* Tests for binarySearch.
 * Against the reference fix:  gcc -std=c11 -w tests.c -o tests && ./tests
 * Against another file:       add -DCANDIDATE='"buggy.c"' */
#include "../harness.h"
#ifndef CANDIDATE
#define CANDIDATE "solution.c"
#endif
#define main camilla_candidate_main   /* a main() in the candidate can't clash */
#include CANDIDATE
#undef main

static int camilla_odd[] = {1, 3, 5, 7, 9};

static int camilla_t0(void) { return binarySearch(camilla_odd, 5, 5) == 2; }
static int camilla_t1(void) { return binarySearch(camilla_odd, 5, 1) == 0; }
static int camilla_t2(void) { return binarySearch(camilla_odd, 5, 9) == 4; }
static int camilla_t3(void) { return binarySearch(camilla_odd, 5, 4) == -1; }
static int camilla_t4(void) { int a[] = {0}; return binarySearch(a, 0, 3) == -1; }
static int camilla_t5(void) { int a[] = {2}; return binarySearch(a, 1, 2) == 0; }
static int camilla_t6(void) { return binarySearch(camilla_odd, 5, 3) == 1; }
static int camilla_t7(void) { int a[] = {10, 20, 30, 40}; return binarySearch(a, 4, 40) == 3; }
static int camilla_t8(void) { return binarySearch(camilla_odd, 5, 10) == -1; }

CAMILLA_MAIN(camilla_t0, camilla_t1, camilla_t2, camilla_t3, camilla_t4, camilla_t5, camilla_t6, camilla_t7, camilla_t8)
