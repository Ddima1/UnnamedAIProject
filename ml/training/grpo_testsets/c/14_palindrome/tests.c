/* Tests for isPalindrome.
 * Against the reference fix:  gcc -std=c11 -w tests.c -o tests && ./tests
 * Against another file:       add -DCANDIDATE='"buggy.c"' */
#include "../harness.h"
#ifndef CANDIDATE
#define CANDIDATE "solution.c"
#endif
#define main camilla_candidate_main   /* a main() in the candidate can't clash */
#include CANDIDATE
#undef main

static int camilla_t0(void) { return isPalindrome("A man, a plan, a canal: Panama") == true; }
static int camilla_t1(void) { return isPalindrome("race a car") == false; }
static int camilla_t2(void) { return isPalindrome(" ") == true; }
static int camilla_t3(void) { return isPalindrome("") == true; }
static int camilla_t4(void) { return isPalindrome("No 'x' in Nixon") == true; }
static int camilla_t5(void) { return isPalindrome("abcba") == true; }
static int camilla_t6(void) { return isPalindrome("ab") == false; }
static int camilla_t7(void) { return isPalindrome("0P") == false; }
static int camilla_t8(void) { return isPalindrome("Was it a car or a cat I saw?") == true; }

CAMILLA_MAIN(camilla_t0, camilla_t1, camilla_t2, camilla_t3, camilla_t4, camilla_t5, camilla_t6, camilla_t7, camilla_t8)
