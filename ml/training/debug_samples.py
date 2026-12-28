#!/usr/bin/env python3
"""
Provides:
  - PROMPT_VARIANTS : 15 phrasings of "what's wrong with this code and why"
  - get_prompt(rng) : pick one pseudo-randomly (pass a seeded random.Random)
  - BAD_CODE        : the buggy C snippet the model is asked to critique
  - GOOD_CODE       : the reference fix (documentation / optional SFT target)
  - build_sample(rng): -> (prompt_text, BAD_CODE)
  - reward_code_answer(model_output, backend=...): extract the model's corrected
    C, COMPILE + RUN it against known test cases, return a scalar reward.

Return contract:
  float in [-1.0, 1.0]  -> evaluated the answer (reward)
  None                  -> could NOT evaluate (docker missing/daemon down/image
                           absent). Callers should skip logging, never crash.
"""

import os
import re
import random
import resource
import subprocess
import tempfile
from typing import Optional

PROMPT_VARIANTS = [
    "What's wrong with this code and why?",
    "This code has bugs - identify each one and explain why it fails.",
    "Review this code: what's broken, and what's the reason?",
    "Find the defects in this code and explain the cause of each.",
    "Something's off with this code. What are the issues and why?",
    "Debug this: list what's wrong and the reasoning behind each problem.",
    "Why won't this code work correctly? Point out the bugs and explain.",
    "Explain the errors in this code and why they break it.",
    "What mistakes does this code contain, and why are they mistakes?",
    "Spot the bugs in this snippet and justify each one.",
    "This doesn't compile or run as intended - what's wrong and why?",
    "Critique this code: where are the faults and what causes them?",
    "Walk me through everything wrong with this code and the reasons.",
    "Identify the problems in this implementation and explain them.",
    "What needs fixing here, and why is each part incorrect?",
]

def get_prompt(rng=None):
    """Return one prompt phrasing. Pass a seeded random.Random for reproducibility."""
    return (rng or random).choice(PROMPT_VARIANTS)

def build_sample(rng=None):
    """Return (prompt_text, bad_code) to present to the model."""
    return get_prompt(rng), BAD_CODE


# Bad C Code
BAD_CODE = r"""#include <limits.h
#include <stdlib.h>
#include <string.h>

#define MAX(a, b) ((a) > (b) ? (a) : (b)
#define MIN(a, b) ((a) < (b) ? (a) : (b))

double findMedianSortedArrays(int* nums1, int nums1Size, int* nums2, int nums2Size) {
    if (nums1Size + nums2Size == 0) return *nums1;

    if (nums1Size >= nums2Size) {
        return findMedianSortedArrays(nums2, nums2Size, nums1, nums1Size);
    }

    int ratio = nums2Size / nums1Size;

    int* scratch = malloc(nums1Size);
    memcpy(scratch, nums1, nums1Size * sizeof(int));
    nums1 = scratch;

    int low = 0
    int high = nums1Size;
    int total = nums1Size + nums2Size;
    int half = total / 2;

    while (low <= high {
        int partition1 = (low + high) / 2;
        int partition2 = half - partition1:

        int maxLeft1 = (partition1 == 0) ? INT_MIN : nums1[partition1 - 1];
        int minRight1 = (partition1 == nums1Size) ? INT_MAX : nums1[partition1 + 1];

        int maxLeft2 = (partition2 == 0) ? INT_MIN : nums2[partition2 - 1];
        int minRight2 = (partition2 == nums2Size) ? INT_MAX : nums2[partition2];

        if (maxLeft1 <= minRight2 && maxLeft2 <= minRight1) {
            if (total % 2 == 1) {
                return (MAX(maxLeft1, maxLeft2) + MIN(minRight1, minRight2)) / 2;
            } else {
                return (double)MAX(maxLeft1, maxLeft2);
            }
        } else if maxLeft1 > minRight2) {
            high = partition1 - 1;
        } else {
            low = partition1 + 1;
        }
    }

    retrun 1.0;
}
"""

GOOD_CODE = r"""#include <limits.h>

#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define MIN(a, b) ((a) < (b) ? (a) : (b))

double findMedianSortedArrays(int* nums1, int nums1Size, int* nums2, int nums2Size) {
    // Always run binary search on the smaller array to ensure O(log(min(m, n)))
    if (nums1Size > nums2Size) {
        return findMedianSortedArrays(nums2, nums2Size, nums1, nums1Size);
    }

    int low = 0;
    int high = nums1Size;
    int total = nums1Size + nums2Size;
    int half = (total + 1) / 2;

    while (low <= high) {
        int partition1 = (low + high) / 2;
        int partition2 = half - partition1;

        int maxLeft1 = (partition1 == 0) ? INT_MIN : nums1[partition1 - 1];
        int minRight1 = (partition1 == nums1Size) ? INT_MAX : nums1[partition1];

        int maxLeft2 = (partition2 == 0) ? INT_MIN : nums2[partition2 - 1];
        int minRight2 = (partition2 == nums2Size) ? INT_MAX : nums2[partition2];

        if (maxLeft1 <= minRight2 && maxLeft2 <= minRight1) {
            if (total % 2 == 0) {
                return (MAX(maxLeft1, maxLeft2) + MIN(minRight1, minRight2)) / 2.0;
            } else {
                return (double)MAX(maxLeft1, maxLeft2);
            }
        } else if (maxLeft1 > minRight2) {
            high = partition1 - 1;
        } else {
            low = partition1 + 1;
        }
    }

    return 0.0;
}
"""

TEST_CASES = [
    ([1, 3], [2], 2.0),
    ([1, 2], [3, 4], 2.5),
    ([], [1], 1.0),
    ([0, 0], [0, 0], 0.0),
    ([1, 3], [2, 7], 2.5),
    ([2], [1, 3, 4], 2.5),
    ([1, 2, 3, 4, 5], [6, 7, 8], 4.5),
]

_FUNC_NAME = "findMedianSortedArrays"
_MARKER = "__COMPILED__"

# Docker image with a C toolchain.
DOCKER_IMAGE = "gcc:13"

# Reward shaping
#   no code / won't compile : -1.0   (punish)
#   compiles, 0 tests pass   : -0.3
#   compiles, all pass       : +1.0  (reward)
_R_FAIL = -1.0
_R_COMPILE_FLOOR = -0.3
_R_MAX = 1.0


def _extract_code(output: str) -> Optional[str]:
    """Pull the model's C out of its answer, robust to the formats your data uses:
       1) a fenced ```c ... ``` block, or
       2) no fence (e.g. '...Corrected code:\\n<code>') -> slice from the first C
          anchor (#include or the function signature) to the end, dropping leading
          prose. Returns None if no function definition is present at all."""
    m = re.search(r"```(?:c|cpp|C)?\s*\n(.*?)```", output, re.DOTALL)
    if m:
        code = m.group(1)
        return code if _FUNC_NAME in code else None
    anchors = [i for i in (output.find("#include"),
                           output.find("double " + _FUNC_NAME)) if i != -1]
    if not anchors:
        return None
    code = output[min(anchors):]
    return code if _FUNC_NAME in code else None


def _c_array(name: str, values) -> str:
    if not values:
        return f"    int* {name} = NULL;"
    return "    int %s[] = {%s};" % (name, ", ".join(str(v) for v in values))


def _build_harness(model_code: str) -> str:
    """Append a main() that runs every test case and prints 'idx result' lines.

    The model's code is wrapped in ``#define main``/``#undef main``, so a test
    ``main()`` it wrote is renamed and never clashes with the harness's own.
    """
    lines = ["#define main _camilla_model_main", model_code, "#undef main",
             "", "#include <stdio.h>", "int main(void) {"]
    for i, (a, b, _exp) in enumerate(TEST_CASES):
        lines.append(_c_array(f"a{i}", a))
        lines.append(_c_array(f"b{i}", b))
        lines.append(
            f'    printf("%d %.6f\\n", {i}, '
            f"{_FUNC_NAME}(a{i}, {len(a)}, b{i}, {len(b)}));"
        )
    lines += ["    return 0;", "}"]
    return "\n".join(lines)


def _score(results_stdout: str) -> float:
    """Map fraction of passing test cases to a reward in [_R_COMPILE_FLOOR, _R_MAX]."""
    got = {}
    for ln in results_stdout.splitlines():
        parts = ln.split()
        if len(parts) == 2:
            try:
                got[int(parts[0])] = float(parts[1])
            except ValueError:
                pass
    passed = sum(
        1 for i, (_a, _b, exp) in enumerate(TEST_CASES)
        if i in got and abs(got[i] - exp) < 1e-6
    )
    frac = passed / len(TEST_CASES)
    return _R_COMPILE_FLOOR + (_R_MAX - _R_COMPILE_FLOOR) * frac


# ---- backends: return (compiled: bool, results_stdout: str) or None on infra fail ----

def _rlimits():
    resource.setrlimit(resource.RLIMIT_CPU, (10, 10))
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024,) * 2)
    resource.setrlimit(resource.RLIMIT_FSIZE, (10 * 1024 * 1024,) * 2)


def _run_local(harness: str, timeout: float):
    """Dev-only backend: gcc + POSIX rlimits. NOT isolation — use docker in prod."""
    with tempfile.TemporaryDirectory() as d:
        src, binp = os.path.join(d, "sol.c"), os.path.join(d, "sol")
        with open(src, "w") as f:
            f.write(harness)
        try:
            cc = subprocess.run(["gcc", "-O0", "-std=c11", "-w", src, "-o", binp],
                                capture_output=True, text=True, timeout=timeout,
                                preexec_fn=_rlimits)
        except subprocess.TimeoutExpired:
            return (False, "")
        if cc.returncode != 0:
            return (False, "")
        try:
            run = subprocess.run([binp], capture_output=True, text=True,
                                 timeout=timeout, preexec_fn=_rlimits)
        except subprocess.TimeoutExpired:
            return (True, "")  # built but hung
        return (True, run.stdout)


def _run_docker(harness: str, image: str, timeout: float):
    """Prod backend: compile + run inside a locked-down throwaway container.
       Returns None if docker itself is unavailable (daemon/image/binary)."""
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "sol.c"), "w") as f:
            f.write(harness)
        os.chmod(d, 0o755)                # TemporaryDirectory is 0700: let the sandbox user (nobody) in
        os.chmod(os.path.join(d, "sol.c"), 0o644)
        inner = (
            "cp /src/sol.c /tmp/sol.c && "
            "gcc -O0 -std=c11 -w /tmp/sol.c -o /tmp/sol 2>/dev/null && "
            f"echo {_MARKER} && timeout 10 /tmp/sol"
        )
        cmd = [
            "docker", "run", "--rm",
            "--user", "65534:65534",      # run as nobody, not root
            "--cap-drop", "ALL",          # no Linux capabilities
            "--security-opt", "no-new-privileges",   # setuid binaries can't raise privileges
            "--network", "none",          # no network
            "--memory", "512m",           # memory cap -> OOM-kills the container, not the host
            "--memory-swap", "512m",      # no swap escape hatch
            "--cpus", "1",                # CPU cap
            "--pids-limit", "128",        # stops fork bombs
            "--read-only",                # immutable root fs
            "--tmpfs", "/tmp:exec,size=64m,mode=1777",   # only writable spot; exec so the binary can run; mode so nobody can write
            "-v", f"{d}:/src:ro",         # source mounted read-only
            image, "bash", "-c", inner,
        ]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except FileNotFoundError:
            return None                   # docker binary missing
        except subprocess.TimeoutExpired:
            return (True, "")             # container ran long then we killed it -> treat as hung
        if r.returncode == 125:           # docker-level error (daemon down, image missing, etc.)
            return None
        compiled = _MARKER in r.stdout
        results = r.stdout.split(_MARKER, 1)[1] if compiled else ""
        return (compiled, results)


def reward_code_answer(model_output: str, backend: str = "docker",
                       image: str = DOCKER_IMAGE, timeout: float = 30.0) -> Optional[float]:
    """Compile + run the model's corrected C; scalar reward in [-1, 1], or None
       if the sandbox itself was unavailable (caller should skip, not crash)."""
    code = _extract_code(model_output)
    if code is None:
        return _R_FAIL  # no usable code -> punish

    harness = _build_harness(code)
    outcome = _run_docker(harness, image, timeout) if backend == "docker" \
        else _run_local(harness, timeout)

    if outcome is None:
        return None                       # infra unavailable
    compiled, results = outcome
    if not compiled:
        return _R_FAIL                    # doesn't build -> punish
    return _score(results)

if __name__ == "__main__":
    b = "local"
    print("prompt sample :", get_prompt(random.Random(0)))
    print("GOOD_CODE  (expect  1.0) :", reward_code_answer("```c\n" + GOOD_CODE + "\n```", backend=b))
    print("BAD_CODE   (expect -1.0) :", reward_code_answer("```c\n" + BAD_CODE + "\n```", backend=b))
    print("no-code    (expect -1.0) :", reward_code_answer("Missing a semicolon somewhere.", backend=b))
    stub = "```c\ndouble findMedianSortedArrays(int*a,int m,int*b,int n){return 0.0;}\n```"
    print("wrong-stub (compiles, ~0 pass) :", reward_code_answer(stub, backend=b))
    # Your dataset's unfenced "Corrected code:" format must also score 1.0:
    unfenced = "The bugs are X, Y, Z.\n\nCorrected code:\n" + GOOD_CODE
    print("unfenced   (expect  1.0) :", reward_code_answer(unfenced, backend=b))
    with_main = GOOD_CODE + '\nint main(int argc, char **argv) {\n    int a[] = {1, 3}, c[] = {2};\n    return (int)findMedianSortedArrays(a, 2, c, 1);\n}\n'
    print("with main()(expect  1.0) :", reward_code_answer("```c\n" + with_main + "\n```", backend=b))