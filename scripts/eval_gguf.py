#!/usr/bin/env python3
"""Score a Camilla GGUF on the GRPO test sets, so the model users actually run gets evaluated.

The held-out score that picks ``grpo_adapter`` is measured on the fp16 adapter during training,
never on the Q4_K_M GGUF that ships. Quantization can cost accuracy, so this script runs the
shipped file itself on the 40 problems in ``ml/training/grpo_testsets/`` (30 training problems and
the 10 held-out ones GRPO never trains on), with the real inference settings, and scores every
answer with the same sandboxed tests as the GRPO reward (``testset_reward.reward_testset``).

Prompt and settings:
    The prompt is the one ``train_grpo.py`` uses for its held-out eval
    (``### Code: / ### Question: / ### Answer:`` with ``PROMPT_VARIANTS[0]``); the model never
    sees ``solution.*`` or the tests. Sampling matches the ``Modelfile`` and ``chat.py``:
    temperature 0, repeat_penalty 1.3, stop string ``### ``, plus a 512-token answer limit
    (GRPO's ``MAX_COMPLETION_LEN``) so a looping answer ends.

Backends:
    llama-server (default): starts ``scripts/llama.cpp/build/bin/llama-server`` on the GGUF, on
        the CPU by default (``--gpu-layers 0``) so a training run keeps the GPU, and stops it at
        the end. ``auto-export.sh`` already builds llama.cpp on GPUServer.
    --server-url URL: use a llama-server that is already running.
    --ollama MODEL: use an Ollama model instead (e.g. ``camilla``, built from ``./Modelfile``),
        through ``--ollama-url`` (default http://localhost:11434), with ``raw`` prompts.

Scoring, per answer: -1.0 no code or it doesn't compile; -0.3 to 1.0 by the share of tests
passed; 1.0 = fixed. Answers the sandbox couldn't score (Docker unavailable) are counted as
unscored, not as failures. Needs Docker with the ``gcc:13`` and ``python:3.12-slim`` images.

Output:
    One line per problem, then a summary per split. Results are appended to
    ``artifacts/logs/gguf_eval.csv`` (one row per run) and ``gguf_eval_details.csv`` (one row
    per problem), so exports can be compared over time.

Exit status: 0 done; 1 the model backend failed; 2 nothing could be scored (no sandbox).

Usage:
    python3 scripts/eval_gguf.py                                 # artifacts/camilla-q4.gguf, all 40
    python3 scripts/eval_gguf.py --gguf PATH --label checkpoint-500 --threads 4
    python3 scripts/eval_gguf.py --split heldout                 # the 10 never-trained problems only
    python3 scripts/eval_gguf.py --ollama camilla                # through Ollama instead

Authors:
    Anthropic Claude Opus 5.5
    Monica D.
"""

import argparse
import csv
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "ml" / "training"))   # testset_reward and debug_samples live there

from debug_samples import PROMPT_VARIANTS   # noqa: E402  (needs the sys.path line above)
from testset_reward import IMAGES, HELDOUT, list_problems, reward_testset   # noqa: E402

LLAMA_SERVER = PROJECT / "scripts" / "llama.cpp" / "build" / "bin" / "llama-server"
STOP = ["### "]           # the prompt format's section marker, as in the Modelfile / chat.py / ask()
TEMPERATURE = 0.0          # greedy, as in the Modelfile
FIXED = 1.0                # reward_testset's score when every test passes


def build_prompt(code):
    """The prompt train_grpo.py's held-out eval uses: the buggy file and the first phrasing."""
    return f"### Code:\n{code}\n\n### Question:\n{PROMPT_VARIANTS[0]}\n\n### Answer:\n"


def post_json(url, payload, timeout):
    """POST ``payload`` as JSON and return the decoded JSON reply."""
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


class LlamaServer:
    """A llama-server backend: either one we start on a GGUF, or one already running at a URL."""

    def __init__(self, args):
        self.args = args
        self.proc = None
        self.url = args.server_url.rstrip("/") if args.server_url else None

    def start(self):
        """Start llama-server on a free localhost port (unless --server-url) and wait until it's ready."""
        if self.url is None:
            if not LLAMA_SERVER.exists():
                raise RuntimeError(f"{LLAMA_SERVER} not found: build llama.cpp (auto-export.sh's), "
                                   "or pass --server-url or --ollama")
            if not Path(self.args.gguf).exists():
                raise RuntimeError(f"GGUF not found: {self.args.gguf}")
            with socket.socket() as s:   # let the OS pick a free port
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            cmd = [str(LLAMA_SERVER), "-m", str(self.args.gguf), "--host", "127.0.0.1", "--port", str(port),
                   "-c", str(self.args.ctx), "-ngl", str(self.args.gpu_layers)]
            if self.args.threads:
                cmd += ["-t", str(self.args.threads)]
            self.proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self.url = f"http://127.0.0.1:{port}"
        deadline = time.time() + self.args.load_timeout   # loading a 7B can take minutes on a slow disk
        while time.time() < deadline:
            if self.proc is not None and self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited with code {self.proc.returncode} while loading")
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=5) as r:
                    if r.status == 200:
                        return
            except (urllib.error.URLError, OSError):
                pass   # still loading (503) or not listening yet
            time.sleep(2)
        raise RuntimeError(f"llama-server at {self.url} not ready after {self.args.load_timeout}s")

    def generate(self, prompt):
        """Complete ``prompt`` with the inference settings and return the answer text."""
        reply = post_json(self.url + "/completion", {
            "prompt": prompt, "n_predict": self.args.n_predict, "temperature": TEMPERATURE,
            "repeat_penalty": self.args.repeat_penalty, "stop": STOP, "cache_prompt": False,
        }, timeout=self.args.answer_timeout)
        return reply.get("content", "")

    def stop(self):
        """Stop the llama-server we started (a --server-url one is left running)."""
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()


class Ollama:
    """An Ollama backend: a raw prompt (no chat template), like serve-rs's ask()."""

    def __init__(self, args):
        self.args = args
        self.url = args.ollama_url.rstrip("/")

    def start(self):
        """Check Ollama answers and has the model."""
        with urllib.request.urlopen(self.url + "/api/tags", timeout=10) as r:
            names = {m.get("name", "").split(":")[0] for m in json.loads(r.read().decode()).get("models", [])}
        if self.args.ollama.split(":")[0] not in names:
            raise RuntimeError(f"Ollama has no model {self.args.ollama!r} (have: {sorted(names) or 'none'}); "
                               "e.g. ollama create camilla -f Modelfile")

    def generate(self, prompt):
        """Complete ``prompt`` with the inference settings and return the answer text."""
        reply = post_json(self.url + "/api/generate", {
            "model": self.args.ollama, "prompt": prompt, "raw": True, "stream": False,
            "options": {"temperature": TEMPERATURE, "repeat_penalty": self.args.repeat_penalty,
                        "stop": STOP, "num_predict": self.args.n_predict, "num_ctx": self.args.ctx},
        }, timeout=self.args.answer_timeout)
        return reply.get("response", "")

    def stop(self):
        """Nothing to stop: Ollama keeps running."""


def docker_ready():
    """True if Docker answers and both sandbox images are present (else nothing can be scored)."""
    if shutil.which("docker") is None:
        return False
    for image in IMAGES:
        if subprocess.run(["docker", "image", "inspect", image], capture_output=True).returncode != 0:
            return False
    return True


def append_csv(path, header, row):
    """Append ``row`` to the CSV at ``path``, writing ``header`` first if the file is new."""
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="") as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(header)
        writer.writerow(row)


def summarise(results, split):
    """(n, fixed, scored, mean reward over the scored ones) for one split's results."""
    rows = [r for r in results if r["split"] == split]
    scored = [r["reward"] for r in rows if r["reward"] is not None]
    mean = sum(scored) / len(scored) if scored else float("nan")
    return len(rows), sum(1 for v in scored if v >= FIXED), len(scored), mean


def main():
    """Run every selected problem through the model, score it, print and record the results."""
    parser = argparse.ArgumentParser(description="Score a Camilla GGUF on the GRPO test sets.")
    parser.add_argument("--gguf", default=str(PROJECT / "artifacts" / "camilla-q4.gguf"),
                        help="GGUF to evaluate with llama-server (default: artifacts/camilla-q4.gguf)")
    parser.add_argument("--server-url", help="use this running llama-server instead of starting one")
    parser.add_argument("--ollama", metavar="MODEL", help="use this Ollama model instead of llama-server")
    parser.add_argument("--ollama-url", default=os.environ.get("OLLAMA_HOST", "http://localhost:11434"))
    parser.add_argument("--split", choices=["all", "train", "heldout"], default="all")
    parser.add_argument("--limit", type=int, default=0, help="only the first N problems (quick check)")
    parser.add_argument("--label", default="", help="what this GGUF is (e.g. the checkpoint), for the CSV")
    parser.add_argument("--threads", type=int, default=0, help="llama-server CPU threads (default: its own)")
    parser.add_argument("--gpu-layers", type=int, default=0, help="layers on the GPU (default 0: leave it to training)")
    parser.add_argument("--ctx", type=int, default=4096, help="context size, as in the Modelfile")
    parser.add_argument("--n-predict", type=int, default=512, help="answer token limit")
    parser.add_argument("--repeat-penalty", type=float, default=1.3, help="as in the Modelfile")
    parser.add_argument("--load-timeout", type=int, default=600, help="seconds to wait for the model to load")
    parser.add_argument("--answer-timeout", type=int, default=900, help="seconds per answer")
    parser.add_argument("--out-dir", default=str(PROJECT / "artifacts" / "logs"), help="where the CSVs go")
    args = parser.parse_args()

    if not docker_ready():
        print("[eval] Docker or a sandbox image (gcc:13, python:3.12-slim) is missing: nothing can be scored")
        return 2
    problems = list_problems("all" if args.split == "all" else args.split)
    if args.limit:
        problems = problems[:args.limit]

    backend = Ollama(args) if args.ollama else LlamaServer(args)
    model_name = f"ollama:{args.ollama}" if args.ollama else (args.server_url or args.gguf)
    # Stop a llama-server we started even if we're killed (auto-export may be stopped mid-eval).
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(130))
    results, started = [], time.time()
    try:
        print(f"[eval] {model_name}: loading")
        backend.start()
        print(f"[eval] {len(problems)} problems, temperature {TEMPERATURE}, repeat_penalty {args.repeat_penalty}, "
              f"max {args.n_predict} tokens")
        for lang, problem, code in problems:
            split = "heldout" if problem in HELDOUT else "train"
            t0 = time.time()
            try:
                answer = backend.generate(build_prompt(code))
            except (urllib.error.URLError, OSError, ValueError) as e:
                print(f"[eval] model backend failed on {lang}/{problem}: {e}")
                return 1
            reward = reward_testset(answer, lang, problem)
            seconds = time.time() - t0
            results.append({"lang": lang, "problem": problem, "split": split, "reward": reward, "seconds": seconds})
            shown = "unscored (sandbox unavailable)" if reward is None else f"{reward:+.2f}" + (" fixed" if reward >= FIXED else "")
            print(f"  {split:7} {lang:6} {problem:28} {shown:12} {seconds:6.1f}s")
    except RuntimeError as e:
        print(f"[eval] {e}")
        return 1
    finally:
        backend.stop()

    total = time.time() - started
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    gguf_mtime = ""
    if not args.ollama and not args.server_url and Path(args.gguf).exists():
        gguf_mtime = datetime.fromtimestamp(Path(args.gguf).stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
    print()
    row = [stamp, model_name, gguf_mtime, args.label]
    for split in ("train", "heldout"):
        n, fixed, scored, mean = summarise(results, split)
        row += [n, fixed, scored, f"{mean:.3f}"]
        if n:
            print(f"[eval] {split:7}: fixed {fixed}/{n}, mean reward {mean:+.3f}"
                  + (f" ({n - scored} unscored)" if scored < n else ""))
    row.append(f"{total:.0f}")
    print(f"[eval] {total / 60:.1f} min ({total / max(len(results), 1):.0f} s per problem)")

    out = Path(args.out_dir)
    append_csv(out / "gguf_eval.csv",
               ["time", "model", "gguf_mtime", "label", "train_n", "train_fixed", "train_scored", "train_mean",
                "heldout_n", "heldout_fixed", "heldout_scored", "heldout_mean", "seconds"], row)
    for r in results:
        append_csv(out / "gguf_eval_details.csv",
                   ["time", "model", "label", "split", "language", "problem", "reward", "seconds"],
                   [stamp, model_name, args.label, r["split"], r["lang"], r["problem"],
                    "" if r["reward"] is None else f"{r['reward']:.3f}", f"{r['seconds']:.1f}"])
    print(f"[eval] results appended to {out / 'gguf_eval.csv'} and gguf_eval_details.csv")
    if not any(r["reward"] is not None for r in results):
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
