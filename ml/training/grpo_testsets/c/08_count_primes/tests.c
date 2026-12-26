/* Tests for countPrimes.
 * Against the reference fix:  gcc -std=c11 -w tests.c -o tests && ./tests
 * Against another file:       add -DCANDIDATE='"buggy.c"' */
#include "../harness.h"
#ifndef CANDIDATE
#define CANDIDATE "solution.c"
#endif
#define main camilla_candidate_main   /* a main() in the candidate can't clash */
#include CANDIDATE
#undef main

static int camilla_t0(void) { return countPrimes(10) == 4; }
static int camilla_t1(void) { return countPrimes(0) == 0; }
static int camilla_t2(void) { return countPrimes(1) == 0; }
static int camilla_t3(void) { return countPrimes(2) == 0; }
static int camilla_t4(void) { return countPrimes(3) == 1; }
static int camilla_t5(void) { return countPrimes(11) == 4; }
static int camilla_t6(void) { return countPrimes(100) == 25; }
static int camilla_t7(void) { return countPrimes(13) == 5; }
static int camilla_t8(void) { return countPrimes(1000000) == 78498; }

CAMILLA_MAIN(camilla_t0, camilla_t1, camilla_t2, camilla_t3, camilla_t4, camilla_t5, camilla_t6, camilla_t7, camilla_t8)
