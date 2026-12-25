# GRPO test sets

Buggy programs with hidden tests, for a GRPO reward that scores a model's fix by
how many tests it passes. **Not wired into `train_grpo.py` yet**: training still
uses the single `BAD_CODE` problem in `debug_samples.py` (copied here as
`c/01_median_sorted_arrays`).

## Layout

The same 15 problems in each language:

```
c/harness.h                 shared runner (fork + time limit per test)
c/NN_name/buggy.c           the prompt: broken code, no comments that hint at the bugs
c/NN_name/solution.c        reference fix (passes every test)
c/NN_name/tests.c           hidden tests; #includes the candidate file
python/harness.py           shared runner (same design)
python/NN_name/buggy.py, solution.py, tests.py
```

| # | Problem | Bugs planted | Buggy score (C / Py) |
|---|---|---|---|
| 01 | median of two sorted arrays | syntax + logic + memory | compile error / compile error |
| 02 | two sum | inner loop reuses the same element | 3/7 / 3/7 |
| 03 | valid parentheses | no empty-stack check, leftovers ignored | 7/9 / 6/9 |
| 04 | binary search | half-open bounds mixed up, `lo = mid` loops forever | 6/9 / 6/9 |
| 05 | maximum subarray | best starts at 0, all-negative input wrong | 6/8 / 6/8 |
| 06 | Roman numeral to int | syntax; subtractive rule backwards | compile error / compile error |
| 07 | merge two sorted arrays | second array's tail never copied | 3/7 / 3/7 |
| 08 | count primes below n | counts n itself | 5/9 / 5/9 |
| 09 | gcd and lcm | `a*b` before dividing (C overflow, Python float), lcm(0, 0) | 6/8 / 6/8 |
| 10 | climbing stairs | C: int overflow; Python: exponential recursion times out | 6/8 / 5/8 |
| 11 | longest common prefix | syntax; no empty-list case, missing terminator | compile error / compile error |
| 12 | rotate array right by k | no `k % n`; Python also rebinds instead of mutating | 4/7 / 3/7 |
| 13 | string to int (atoi) | sign before spaces, no `+`, no clamping | 6/10 / 6/10 |
| 14 | palindrome (letters and digits only) | syntax; no case folding, punctuation not skipped | compile error / compile error |
| 15 | run-length encode | last run dropped; C buffer too small | 1/7 / 1/7 |

## Running

```bash
cd c/02_two_sum
gcc -std=c11 -w tests.c -o tests && ./tests                          # tests solution.c
gcc -std=c11 -w -DCANDIDATE='"buggy.c"' tests.c -o tests && ./tests  # any other file

cd python/02_two_sum
python3 tests.py                       # tests solution.py
CANDIDATE=buggy.py python3 tests.py    # any other file
```

Output is one line per test, then a summary; the exit status is 0 only if all pass:

```
<tag> 0 PASS
<tag> 1 FAIL
<tag> SUMMARY <passed> <total>
```

Python can also print `<tag> COMPILE_ERROR ...` (syntax error) or `<tag> LOAD_ERROR ...`
(raised while loading) before the test lines. In C a compile error is gcc failing.

## Notes for the reward integration

- Pass a fresh random `<tag>` as the first argument on every run and only count
  lines that start with it, so the candidate can't print fake results.
- A test passes only when the forked child reports success through a private
  pipe, so `exit(0)` in candidate code doesn't count as a pass. Each test has a
  2-second limit; a crash or a hang fails only that test.
- Run it in the same locked-down container as `debug_samples._run_docker`
  (gcc:13 for C; Python needs an image such as `python:3.12-slim`). The C sets
  are checked in gcc:13 with those limits.
- Keep the buggy files free of comments (and of 🟢 markers): they are the prompt.
