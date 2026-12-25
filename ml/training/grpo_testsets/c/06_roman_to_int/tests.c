/* Tests for romanToInt.
 * Against the reference fix:  gcc -std=c11 -w tests.c -o tests && ./tests
 * Against another file:       add -DCANDIDATE='"buggy.c"' */
#include "../harness.h"
#ifndef CANDIDATE
#define CANDIDATE "solution.c"
#endif
#define main camilla_candidate_main   /* a main() in the candidate can't clash */
#include CANDIDATE
#undef main

static int camilla_t0(void) { return romanToInt("III") == 3; }
static int camilla_t1(void) { return romanToInt("IV") == 4; }
static int camilla_t2(void) { return romanToInt("IX") == 9; }
static int camilla_t3(void) { return romanToInt("LVIII") == 58; }
static int camilla_t4(void) { return romanToInt("MCMXCIV") == 1994; }
static int camilla_t5(void) { return romanToInt("XL") == 40; }
static int camilla_t6(void) { return romanToInt("MMXXVI") == 2026; }
static int camilla_t7(void) { return romanToInt("CDXLIV") == 444; }

CAMILLA_MAIN(camilla_t0, camilla_t1, camilla_t2, camilla_t3, camilla_t4, camilla_t5, camilla_t6, camilla_t7)
