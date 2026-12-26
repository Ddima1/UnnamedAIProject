/* Tests for transpose.
 * Against the reference fix:  gcc -std=c11 -w tests.c -o tests && ./tests
 * Against another file:       add -DCANDIDATE='"buggy.c"' */
#include "../harness.h"
#ifndef CANDIDATE
#define CANDIDATE "solution.c"
#endif
#define main camilla_candidate_main   /* a main() in the candidate can't clash */
#include CANDIDATE
#undef main

/* out sits in a guarded buffer pre-filled with -999, so stray writes are caught. */
static int camilla_check(const int *m, int rows, int cols, const int *expected) {
    int buf[48];
    for (int i = 0; i < 48; i++) buf[i] = -999;
    int *out = buf + 8;
    transpose(m, rows, cols, out);
    for (int i = 0; i < rows * cols; i++) if (out[i] != expected[i]) return 0;
    for (int i = 0; i < 8; i++) if (buf[i] != -999) return 0;
    for (int i = 8 + rows * cols; i < 48; i++) if (buf[i] != -999) return 0;
    return 1;
}

static int camilla_t0(void) { int m[] = {1, 2, 3, 4}, e[] = {1, 3, 2, 4}; return camilla_check(m, 2, 2, e); }
static int camilla_t1(void) { int m[] = {1, 2, 3, 4, 5, 6, 7, 8, 9}, e[] = {1, 4, 7, 2, 5, 8, 3, 6, 9}; return camilla_check(m, 3, 3, e); }
static int camilla_t2(void) { int m[] = {1, 2, 3, 4, 5, 6}, e[] = {1, 4, 2, 5, 3, 6}; return camilla_check(m, 2, 3, e); }
static int camilla_t3(void) { int m[] = {1, 2, 3, 4, 5, 6}, e[] = {1, 3, 5, 2, 4, 6}; return camilla_check(m, 3, 2, e); }
static int camilla_t4(void) { int m[] = {1, 2, 3, 4}, e[] = {1, 2, 3, 4}; return camilla_check(m, 1, 4, e); }
static int camilla_t5(void) { int m[] = {1, 2, 3, 4}, e[] = {1, 2, 3, 4}; return camilla_check(m, 4, 1, e); }
static int camilla_t6(void) { int m[] = {42}, e[] = {42}; return camilla_check(m, 1, 1, e); }

CAMILLA_MAIN(camilla_t0, camilla_t1, camilla_t2, camilla_t3, camilla_t4, camilla_t5, camilla_t6)
