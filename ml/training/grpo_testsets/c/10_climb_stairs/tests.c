/* Tests for climbStairs.
 * Against the reference fix:  gcc -std=c11 -w tests.c -o tests && ./tests
 * Against another file:       add -DCANDIDATE='"buggy.c"' */
#include "../harness.h"
#ifndef CANDIDATE
#define CANDIDATE "solution.c"
#endif
#define main camilla_candidate_main   /* a main() in the candidate can't clash */
#include CANDIDATE
#undef main

static int camilla_t0(void) { return climbStairs(1) == 1LL; }
static int camilla_t1(void) { return climbStairs(2) == 2LL; }
static int camilla_t2(void) { return climbStairs(3) == 3LL; }
static int camilla_t3(void) { return climbStairs(5) == 8LL; }
static int camilla_t4(void) { return climbStairs(10) == 89LL; }
static int camilla_t5(void) { return climbStairs(45) == 1836311903LL; }
static int camilla_t6(void) { return climbStairs(50) == 20365011074LL; }
static int camilla_t7(void) { return climbStairs(90) == 4660046610375530309LL; }

CAMILLA_MAIN(camilla_t0, camilla_t1, camilla_t2, camilla_t3, camilla_t4, camilla_t5, camilla_t6, camilla_t7)
