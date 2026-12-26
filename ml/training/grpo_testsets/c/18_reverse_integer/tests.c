/* Tests for reverse.
 * Against the reference fix:  gcc -std=c11 -w tests.c -o tests && ./tests
 * Against another file:       add -DCANDIDATE='"buggy.c"' */
#include "../harness.h"
#ifndef CANDIDATE
#define CANDIDATE "solution.c"
#endif
#define main camilla_candidate_main   /* a main() in the candidate can't clash */
#include CANDIDATE
#undef main

static int camilla_t0(void) { return reverse(123) == 321; }
static int camilla_t1(void) { return reverse(-123) == -321; }
static int camilla_t2(void) { return reverse(120) == 21; }
static int camilla_t3(void) { return reverse(0) == 0; }
static int camilla_t4(void) { return reverse(1534236469) == 0; }
static int camilla_t5(void) { return reverse(-2147483648) == 0; }
static int camilla_t6(void) { return reverse(1463847412) == 2147483641; }
static int camilla_t7(void) { return reverse(10) == 1; }
static int camilla_t8(void) { return reverse(-10) == -1; }

CAMILLA_MAIN(camilla_t0, camilla_t1, camilla_t2, camilla_t3, camilla_t4, camilla_t5, camilla_t6, camilla_t7, camilla_t8)
