/* Tests for isAnagram.
 * Against the reference fix:  gcc -std=c11 -w tests.c -o tests && ./tests
 * Against another file:       add -DCANDIDATE='"buggy.c"' */
#include "../harness.h"
#ifndef CANDIDATE
#define CANDIDATE "solution.c"
#endif
#define main camilla_candidate_main   /* a main() in the candidate can't clash */
#include CANDIDATE
#undef main

static int camilla_t0(void) { return isAnagram("anagram", "nagaram") == true; }
static int camilla_t1(void) { return isAnagram("rat", "car") == false; }
static int camilla_t2(void) { return isAnagram("ab", "abc") == false; }
static int camilla_t3(void) { return isAnagram("", "") == true; }
static int camilla_t4(void) { return isAnagram("a", "a") == true; }
static int camilla_t5(void) { return isAnagram("listen", "silent") == true; }
static int camilla_t6(void) { return isAnagram("aab", "abb") == false; }
static int camilla_t7(void) { return isAnagram("abc", "abcc") == false; }
static int camilla_t8(void) { return isAnagram("xx", "x") == false; }

CAMILLA_MAIN(camilla_t0, camilla_t1, camilla_t2, camilla_t3, camilla_t4, camilla_t5, camilla_t6, camilla_t7, camilla_t8)
