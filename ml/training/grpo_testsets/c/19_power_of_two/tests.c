/* Tests for isPowerOfTwo.
 * Against the reference fix:  gcc -std=c11 -w tests.c -o tests && ./tests
 * Against another file:       add -DCANDIDATE='"buggy.c"' */
#include "../harness.h"
#ifndef CANDIDATE
#define CANDIDATE "solution.c"
#endif
#define main camilla_candidate_main   /* a main() in the candidate can't clash */
#include CANDIDATE
#undef main

static int camilla_t0(void) { return isPowerOfTwo(1) == true; }
static int camilla_t1(void) { return isPowerOfTwo(16) == true; }
static int camilla_t2(void) { return isPowerOfTwo(3) == false; }
static int camilla_t3(void) { return isPowerOfTwo(0) == false; }
static int camilla_t4(void) { return isPowerOfTwo(1073741824) == true; }
static int camilla_t5(void) { return isPowerOfTwo(6) == false; }
static int camilla_t6(void) { return isPowerOfTwo(-16) == false; }
static int camilla_t7(void) { return isPowerOfTwo(2) == true; }
static int camilla_t8(void) { return isPowerOfTwo(-2147483647 - 1) == false; }

CAMILLA_MAIN(camilla_t0, camilla_t1, camilla_t2, camilla_t3, camilla_t4, camilla_t5, camilla_t6, camilla_t7, camilla_t8)
