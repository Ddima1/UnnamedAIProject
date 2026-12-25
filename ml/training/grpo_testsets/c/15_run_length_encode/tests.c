/* Tests for runLengthEncode.
 * Against the reference fix:  gcc -std=c11 -w tests.c -o tests && ./tests
 * Against another file:       add -DCANDIDATE='"buggy.c"' */
#include "../harness.h"
#ifndef CANDIDATE
#define CANDIDATE "solution.c"
#endif
#define main camilla_candidate_main   /* a main() in the candidate can't clash */
#include CANDIDATE
#undef main

static int camilla_check(const char *s, const char *expected) {
    char *got = runLengthEncode(s);
    int ok = got != NULL && strcmp(got, expected) == 0;
    free(got);
    return ok;
}

static int camilla_t0(void) { return camilla_check("aaab", "a3b1"); }
static int camilla_t1(void) { return camilla_check("", ""); }
static int camilla_t2(void) { return camilla_check("abc", "a1b1c1"); }
static int camilla_t3(void) { return camilla_check("aaaaaaaaaaaa", "a12"); }
static int camilla_t4(void) { return camilla_check("aabbbcccc", "a2b3c4"); }
static int camilla_t5(void) { return camilla_check("z", "z1"); }
static int camilla_t6(void) { return camilla_check("abba", "a1b2a1"); }

CAMILLA_MAIN(camilla_t0, camilla_t1, camilla_t2, camilla_t3, camilla_t4, camilla_t5, camilla_t6)
