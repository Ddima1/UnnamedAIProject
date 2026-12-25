/* Tests for myAtoi.
 * Against the reference fix:  gcc -std=c11 -w tests.c -o tests && ./tests
 * Against another file:       add -DCANDIDATE='"buggy.c"' */
#include "../harness.h"
#ifndef CANDIDATE
#define CANDIDATE "solution.c"
#endif
#define main camilla_candidate_main   /* a main() in the candidate can't clash */
#include CANDIDATE
#undef main

static int camilla_t0(void) { return myAtoi("42") == 42; }
static int camilla_t1(void) { return myAtoi("   -42") == -42; }
static int camilla_t2(void) { return myAtoi("4193 with words") == 4193; }
static int camilla_t3(void) { return myAtoi("words 987") == 0; }
static int camilla_t4(void) { return myAtoi("-91283472332") == INT_MIN; }
static int camilla_t5(void) { return myAtoi("+1") == 1; }
static int camilla_t6(void) { return myAtoi("2147483648") == INT_MAX; }
static int camilla_t7(void) { return myAtoi("  0000123") == 123; }
static int camilla_t8(void) { return myAtoi("-") == 0; }
static int camilla_t9(void) { return myAtoi("") == 0; }

CAMILLA_MAIN(camilla_t0, camilla_t1, camilla_t2, camilla_t3, camilla_t4, camilla_t5, camilla_t6, camilla_t7, camilla_t8, camilla_t9)
