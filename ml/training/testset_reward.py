"""GRPO reward for the grpo_testsets/ problems: run a model's fix against that problem's hidden tests."""  # 🟢 new file: test-set reward used by train_grpo.py

import os
import re
import secrets
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

from debug_samples import _R_FAIL, _R_COMPILE_FLOOR, _R_MAX

TESTSETS_DIR = Path(__file__).resolve().parent / "grpo_testsets"
C_IMAGE = "gcc:13"  # same image as debug_samples.DOCKER_IMAGE
PY_IMAGE = "python:3.12-slim"  # Python sandbox image
IMAGES = (C_IMAGE, PY_IMAGE)
# Model-written code runs as nobody, with no capabilities and no way to gain privileges (setuid),
# on top of the resource limits; shared with debug_samples._run_docker.
SANDBOX_USER = ["--user", "65534:65534", "--cap-drop", "ALL", "--security-opt", "no-new-privileges"]


def make_readable(root):
    """Let the sandbox user (nobody) read a host work dir: TemporaryDirectory creates it 0700."""
    for dirpath, dirnames, filenames in os.walk(root):
        os.chmod(dirpath, 0o755)
        for name in filenames:
            os.chmod(os.path.join(dirpath, name), 0o644)

# per language: buggy file (the prompt), solution file (entry names), harness, candidate file name, code-fence tags
LANGS = {
    "c": {"buggy": "buggy.c", "solution": "solution.c", "harness": "harness.h",
          "candidate": "candidate.c", "fences": {"", "c", "h", "cpp", "c++"}},
    "python": {"buggy": "buggy.py", "solution": "solution.py", "harness": "harness.py",
               "candidate": "candidate.py", "fences": {"", "python", "py", "python3"}},
}

_C_DEF = re.compile(r"^[A-Za-z_][\w \t*]*?\b([A-Za-z_]\w*)\s*\([^;{)]*\)\s*\{", re.M)
_PY_DEF = re.compile(r"^def ([A-Za-z_]\w*)", re.M)
_FENCE = re.compile(r"```([\w+#-]*)[ \t]*\n(.*?)```", re.S)
_C_START = re.compile(r"^#include", re.M)
_PY_START = re.compile(r"^(?:def |import |from )", re.M)


# Problems GRPO never trains on, in both languages: train_grpo.py scores them every eval_steps to tell
# learning to debug apart from memorising the training fixes (see grpo_testsets/README.md).
HELDOUT = {"16_anagram", "17_remove_duplicates", "18_reverse_integer", "19_power_of_two", "20_matrix_transpose"}


def list_problems(split="train"):
    """Return [(language, problem_dir_name, buggy_source)], sorted; split is "train", "heldout" or "all"."""
    if split not in ("train", "heldout", "all"):
        raise ValueError(f"split must be train, heldout or all, not {split!r}")
    problems = []
    for lang, spec in LANGS.items():
        for d in sorted((TESTSETS_DIR / lang).iterdir()):
            if not (d.is_dir() and (d / spec["buggy"]).exists()):
                continue
            if split != "all" and (d.name in HELDOUT) != (split == "heldout"):
                continue
            problems.append((lang, d.name, (d / spec["buggy"]).read_text(encoding="utf-8")))
    return problems


def entry_names(language, problem):
    """Names of the functions the problem's solution defines; the model's code must contain one."""
    src = (TESTSETS_DIR / language / problem / LANGS[language]["solution"]).read_text(encoding="utf-8")
    return (_C_DEF if language == "c" else _PY_DEF).findall(src)


def extract_code(output, language, problem):
    """Pull the model's fixed code out of its answer, or None."""
    # order: the last fenced block that defines an entry function, else everything after the last
    # 'Corrected code:', else from the first #include / def / import line to the end
    names = entry_names(language, problem)
    has_entry = lambda code: any(re.search(rf"\b{re.escape(n)}\s*\(", code) for n in names)
    blocks = [body for tag, body in _FENCE.findall(output)
              if tag.lower() in LANGS[language]["fences"] and has_entry(body)]
    if blocks:
        return blocks[-1]
    if "```" in output:
        return None
    if "Corrected code:" in output:  # syntax-dataset answer format
        code = output.rsplit("Corrected code:", 1)[1]
        return code if has_entry(code) else None
    m = (_C_START if language == "c" else _PY_START).search(output)
    if m is None:
        return None
    code = output[m.start():]
    return code if has_entry(code) else None


def run_tests(code, language, problem, timeout=60.0): # Co-Authored by Claude-Code, needed help implementing its tests
    """Run the problem's tests on code in a locked-down container: (compiled, passed, total), or None if docker is unavailable."""
    spec = LANGS[language]
    tag = "T" + secrets.token_hex(8)  # fresh per run: lines the candidate prints can't match it
    name = "camilla-reward-" + tag.lower()  # container name, so a hung run can be killed
    with tempfile.TemporaryDirectory() as d:
        work = Path(d) / language  # mirrors grpo_testsets/<lang>/ so "../harness" still resolves
        work.mkdir()
        shutil.copy(TESTSETS_DIR / language / spec["harness"], work / spec["harness"])
        shutil.copytree(TESTSETS_DIR / language / problem, work / problem)
        (work / problem / spec["candidate"]).write_text(code, encoding="utf-8")
        make_readable(d)
        if language == "c":
            inner = (f"cp -r /src /tmp/w && cd /tmp/w/{problem} && "  
                     f"gcc -std=c11 -w -DCANDIDATE='\"{spec['candidate']}\"' tests.c -o /tmp/t 2>/dev/null && "
                     f"echo {tag} COMPILED && /tmp/t {tag}")
            image = C_IMAGE
        else:
            inner = (f"cp -r /src /tmp/w && cd /tmp/w/{problem} && "
                     f"CANDIDATE={spec['candidate']} PYTHONDONTWRITEBYTECODE=1 python3 tests.py {tag}")
            image = PY_IMAGE
        cmd = ["docker", "run", "--rm", "--name", name,  # same limits as debug_samples._run_docker
               *SANDBOX_USER,
               "--network", "none", "--memory", "512m", "--memory-swap", "512m",
               "--cpus", "1", "--pids-limit", "128", "--read-only",
               "--tmpfs", "/tmp:exec,size=64m,mode=1777", "-v", f"{work}:/src:ro",
               image, "bash", "-c", inner]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except FileNotFoundError:
            return None  # docker binary missing
        except subprocess.TimeoutExpired:
            subprocess.run(["docker", "kill", name], capture_output=True)  # killing the client leaves the container running
            return (True, 0, 1)
    if r.returncode == 125:  # docker-level error (eg. daemon down, image missing, ...)
        print("DOCKER RETURN CODE 125") # console view error to indicate if this error is thrown
        return None
    lines = [ln.split() for ln in r.stdout.splitlines() if ln.startswith(tag + " ")]
    if any(len(p) > 1 and p[1] in ("COMPILE_ERROR", "LOAD_ERROR") for p in lines):  # Python didn't compile or load
        return (False, 0, 1)
    if language == "c" and not any(p[1:] == ["COMPILED"] for p in lines):  # gcc failed
        return (False, 0, 1)
    results = [p for p in lines if len(p) == 3 and p[1].isdigit() and p[2] in ("PASS", "FAIL")]
    passed = sum(p[2] == "PASS" for p in results)
    summary = [p for p in lines if len(p) == 4 and p[1] == "SUMMARY" and p[3].isdigit()]
    total = int(summary[-1][3]) if summary else max(len(results), 1)  # no summary: the harness itself died
    return (True, passed, max(total, 1))


def reward_testset(output, language, problem, timeout=60.0) -> Optional[float]:
    """Reward in [-1, 1] for a model answer to one test-set problem, or None if the sandbox is unavailable."""
    code = extract_code(output, language, problem)
    if code is None:
        return _R_FAIL
    outcome = run_tests(code, language, problem, timeout)
    if outcome is None:
        return None
    compiled, passed, total = outcome
    if not compiled:
        return _R_FAIL  # doesn't compile / load
    return _R_COMPILE_FLOOR + (_R_MAX - _R_COMPILE_FLOOR) * passed / total  # -0.3 .. 1.0 by fraction passed
