/*
 * Shared runner for the C GRPO test sets, included first by every tests.c.
 *
 * Each test runs in its own forked child with a time limit, so a crash, an
 * abort or an infinite loop fails only that test. A test passes only if the
 * child reports success through a private pipe, so candidate code that calls
 * exit() or prints its own result lines cannot fake a pass.
 *
 * Output, one unbuffered line per test, then a summary:
 *     <tag> <index> PASS|FAIL
 *     <tag> SUMMARY <passed> <total>
 * <tag> is argv[1] when given (the reward should pass a fresh random value on
 * every run), else "TEST". Exit status is 0 only when every test passes.
 */
#ifndef CAMILLA_HARNESS_H
#define CAMILLA_HARNESS_H

#define _POSIX_C_SOURCE 200809L   /* fork/pipe/alarm under -std=c11 */

#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#define CAMILLA_TIME_LIMIT 2   /* seconds per test; SIGALRM kills the child */

typedef int (*camilla_test_fn)(void);

/* Run one test in a child; true only if the child wrote 'P' to the pipe. */
static bool camilla_run_one(camilla_test_fn test) {
    int fd[2];
    if (pipe(fd) != 0) return false;
    pid_t pid = fork();
    if (pid < 0) { close(fd[0]); close(fd[1]); return false; }
    if (pid == 0) {
        close(fd[0]);
        alarm(CAMILLA_TIME_LIMIT);
        if (test()) {
            ssize_t ignored = write(fd[1], "P", 1);
            (void)ignored;
        }
        _exit(0);
    }
    close(fd[1]);
    char c = 0;
    bool ok = read(fd[0], &c, 1) == 1 && c == 'P';
    close(fd[0]);
    waitpid(pid, NULL, 0);
    return ok;
}

static int camilla_run(camilla_test_fn *tests, int n, int argc, char **argv) {
    const char *tag = argc > 1 ? argv[1] : "TEST";
    int passed = 0;
    setvbuf(stdout, NULL, _IONBF, 0);   /* a later crash can't lose earlier lines */
    for (int i = 0; i < n; i++) {
        bool ok = camilla_run_one(tests[i]);
        passed += ok;
        printf("%s %d %s\n", tag, i, ok ? "PASS" : "FAIL");
    }
    printf("%s SUMMARY %d %d\n", tag, passed, n);
    return passed == n ? 0 : 1;
}

/* Defines main(): CAMILLA_MAIN(camilla_t0, camilla_t1, ...) */
#define CAMILLA_MAIN(...)                                                     \
    static camilla_test_fn camilla_tests[] = { __VA_ARGS__ };                 \
    int main(int argc, char **argv) {                                         \
        return camilla_run(camilla_tests,                                     \
                           (int)(sizeof camilla_tests / sizeof *camilla_tests), \
                           argc, argv);                                       \
    }

#endif /* CAMILLA_HARNESS_H */
