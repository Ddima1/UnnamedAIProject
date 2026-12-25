/* Tests for longestCommonPrefix.
 * Against the reference fix:  gcc -std=c11 -w tests.c -o tests && ./tests
 * Against another file:       add -DCANDIDATE='"buggy.c"' */
#include "../harness.h"
#ifndef CANDIDATE
#define CANDIDATE "solution.c"
#endif
#define main camilla_candidate_main   /* a main() in the candidate can't clash */
#include CANDIDATE
#undef main

/* out is pre-filled with 'X' so a missing terminator is caught. */
static int camilla_check(char **strs, int n, const char *expected) {
    char out[64];
    memset(out, 'X', sizeof out);
    out[63] = '\0';
    longestCommonPrefix(strs, n, out);
    return strcmp(out, expected) == 0;
}

static int camilla_t0(void) { char *s[] = {"flower", "flow", "flight"}; return camilla_check(s, 3, "fl"); }
static int camilla_t1(void) { char *s[] = {"dog", "racecar", "car"}; return camilla_check(s, 3, ""); }
static int camilla_t2(void) { char *s[] = {"alone"}; return camilla_check(s, 1, "alone"); }
static int camilla_t3(void) { return camilla_check(NULL, 0, ""); }
static int camilla_t4(void) { char *s[] = {"", "b"}; return camilla_check(s, 2, ""); }
static int camilla_t5(void) { char *s[] = {"interspecies", "interstellar", "interstate"}; return camilla_check(s, 3, "inters"); }
static int camilla_t6(void) { char *s[] = {"ab", "a"}; return camilla_check(s, 2, "a"); }

CAMILLA_MAIN(camilla_t0, camilla_t1, camilla_t2, camilla_t3, camilla_t4, camilla_t5, camilla_t6)
