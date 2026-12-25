/* Tests for gcd and lcm.
 * Against the reference fix:  gcc -std=c11 -w tests.c -o tests && ./tests
 * Against another file:       add -DCANDIDATE='"buggy.c"' */
#include "../harness.h"
#ifndef CANDIDATE
#define CANDIDATE "solution.c"
#endif
#define main camilla_candidate_main   /* a main() in the candidate can't clash */
#include CANDIDATE
#undef main

static int camilla_t0(void) { return gcd(12, 18) == 6; }
static int camilla_t1(void) { return gcd(17, 5) == 1; }
static int camilla_t2(void) { return gcd(0, 7) == 7; }
static int camilla_t3(void) { return lcm(4, 6) == 12; }
static int camilla_t4(void) { return lcm(21, 6) == 42; }
static int camilla_t5(void) { return lcm(50000, 60000) == 300000; }
static int camilla_t6(void) { return lcm(0, 5) == 0; }
static int camilla_t7(void) { return lcm(0, 0) == 0; }

CAMILLA_MAIN(camilla_t0, camilla_t1, camilla_t2, camilla_t3, camilla_t4, camilla_t5, camilla_t6, camilla_t7)
