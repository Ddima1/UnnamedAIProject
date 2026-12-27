#!/usr/bin/env python3
"""Check that the running training's metrics are in a healthy range.

``watchdog.sh`` runs this on every poll. It reads ``trainer_state.json`` from the
newest checkpoint under ``artifacts/checkpoints`` (SFT) or
``artifacts/grpo_checkpoints`` (GRPO); its ``log_history`` holds every logged
metric, so no MLflow or network access is needed. The file is rewritten at
every checkpoint save (every 250 steps for SFT, 10 for GRPO).

Checks:
    nan_loss        SFT + GRPO  a recent ``loss`` / ``grad_norm`` is NaN or infinite
    loss_rising     SFT         mean loss of the last window is LOSS_RISE_PCT % above the window before
    overfitting     SFT         eval_loss rose at each of the last OVERFIT_EVALS evals, or the gap between
                                eval_loss and the training loss widened at each of them while eval_loss
                                is above its best
    no_signal       GRPO        ``frac_reward_zero_std`` > ZERO_STD_FRAC over the last window, so most
                                groups gave all their answers the same reward and GRPO can't learn
    below_baseline  GRPO        the last BELOW_BASELINE_EVALS held-out ``eval_reward`` scores are all
                                below the first one (the SFT baseline from ``eval_on_start``)
    memorising      GRPO        training ``reward`` minus held-out ``eval_reward`` is over MEMO_GAP and
                                has grown across the last BELOW_BASELINE_EVALS evals
    plateau         GRPO        the best ``eval_reward`` hasn't improved in PLATEAU_EVALS evals
    clipped         GRPO        over CLIPPED_FRAC of the last window's answers hit the completion length
                                limit (``completions/clipped_ratio``), so their fixes are cut off
    sandbox_failing GRPO        over SANDBOX_NAN_FRAC of the last window's steps have a NaN ``reward``:
                                every answer's sandbox run failed (Docker down or erroring)

Thresholds come from environment variables, so they can be set when starting
the watchdog (e.g. ``MEMO_GAP=0.4 bash scripts/watchdog.sh``):
    METRIC_WINDOW (20), LOSS_RISE_PCT (25), ZERO_STD_FRAC (0.9),
    BELOW_BASELINE_EVALS (3), MEMO_GAP (0.5), PLATEAU_EVALS (5),
    OVERFIT_EVALS (3), CLIPPED_FRAC (0.5), SANDBOX_NAN_FRAC (0.1)

Output is two lines: the comma-separated keys of the failed checks (``ok`` if
none, ``nodata`` if there is nothing to check yet), then a one-line human summary.
Exit status: 0 healthy, 1 at least one check failed, 2 no data.

Usage:
    python3 scripts/check_metrics.py [--project REPO_ROOT]

Authors:
    Anthropic Claude Opus 5.5
    Monica D.
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path


def _env_float(name, default):
    """Read a numeric threshold from the environment, falling back to ``default`` if unset or invalid."""
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return float(default)


WINDOW = int(_env_float("METRIC_WINDOW", 20))              # logged entries per window (SFT logs every 10 steps, GRPO every step)
LOSS_RISE_PCT = _env_float("LOSS_RISE_PCT", 25)            # % rise of windowed mean loss that counts as diverging
ZERO_STD_FRAC = _env_float("ZERO_STD_FRAC", 0.9)           # frac_reward_zero_std above this = no learning signal
BELOW_BASELINE_EVALS = int(_env_float("BELOW_BASELINE_EVALS", 3))  # consecutive evals for below_baseline / memorizing
MEMO_GAP = _env_float("MEMO_GAP", 0.5)                     # train reward - held-out reward that counts as memorizing
PLATEAU_EVALS = int(_env_float("PLATEAU_EVALS", 5))        # evals without a new best held-out score
OVERFIT_EVALS = int(_env_float("OVERFIT_EVALS", 3))        # SFT evals in a row (250 steps apart) that count as a trend
CLIPPED_FRAC = _env_float("CLIPPED_FRAC", 0.5)             # share of GRPO answers cut off at MAX_COMPLETION_LEN that counts as too many
SANDBOX_NAN_FRAC = _env_float("SANDBOX_NAN_FRAC", 0.1)     # share of GRPO steps with no scorable answer that counts as a failing sandbox

def newest_state(project):
    """Return ``(stage, path)`` of the newest checkpoint's trainer_state.json, or ``(None, None)`` if there is none.

    ``stage`` is ``"sft"`` or ``"grpo"``, from the folder the checkpoint is in. During GRPO the old
    SFT checkpoints are still on disk, so the newest by modification time is the running stage.
    """
    best = (None, None, -1.0)
    for stage, folder in (("sft", "checkpoints"), ("grpo", "grpo_checkpoints")):
        for state in (project / "artifacts" / folder).glob("checkpoint-*/trainer_state.json"):
            mtime = state.stat().st_mtime
            if mtime > best[2]:
                best = (stage, state, mtime)
    return best[0], best[1]


def series(history, key):
    """Return ``[(step, value)]`` for every log entry that has ``key``, in logged order."""
    return [(e.get("step", 0), e[key]) for e in history if key in e and isinstance(e[key], (int, float))]


def mean(values):
    """Arithmetic mean of a non-empty list."""
    return sum(values) / len(values)


def check_nan(history):
    """nan_loss: any loss or grad_norm in the last window is NaN or infinite."""
    recent = [v for key in ("loss", "grad_norm") for _, v in series(history, key)[-WINDOW:]]
    bad = [v for v in recent if not math.isfinite(v)]
    return f"loss/grad_norm is {bad[0]}" if bad else None


def check_loss_rising(history):
    """loss_rising (SFT): mean loss over the last window is LOSS_RISE_PCT % above the window before it."""
    losses = [v for _, v in series(history, "loss") if math.isfinite(v)]
    if len(losses) < 2 * WINDOW:
        return None   # not enough history to compare two windows
    before, last = mean(losses[-2 * WINDOW:-WINDOW]), mean(losses[-WINDOW:])
    if before > 0 and last > before * (1 + LOSS_RISE_PCT / 100):
        return f"mean loss rose {before:.3f} -> {last:.3f} over the last {WINDOW} logs"
    return None


def check_overfitting(history):
    """overfitting (SFT): eval_loss is getting worse while training goes on.

    SFT evaluates every 250 steps, so eval_loss can show overfitting

    Fails when eval_loss rose at each of the last OVERFIT_EVALS evals, or when the gap between
    eval_loss and the mean training loss logged since the previous eval widened at each of them
    while eval_loss is above its best so far. train.py keeps the lowest-eval_loss checkpoint as
    final_adapter either way, so this means further SFT steps are wasted time, not a worse model.
    """
    evals = [(s, v) for s, v in series(history, "eval_loss") if math.isfinite(v)]
    if len(evals) < OVERFIT_EVALS + 1:
        return None   # need OVERFIT_EVALS changes, so one eval more than that
    recent = evals[-(OVERFIT_EVALS + 1):]
    if all(later[1] > earlier[1] for earlier, later in zip(recent, recent[1:])):  # rose every time
        return (f"eval_loss rose for {OVERFIT_EVALS} evals in a row: "  
                f"{recent[0][1]:.4f} -> {recent[-1][1]:.4f}")

    losses = [(s, v) for s, v in series(history, "loss") if math.isfinite(v)]  # eval rows have eval_loss, not loss
    gaps, prev_step = [], 0
    for step, eval_loss in evals:  # gap = eval_loss - mean training loss since the previous eval
        window = [v for s, v in losses if prev_step < s <= step]
        gaps.append(eval_loss - mean(window) if window else None)
        prev_step = step
    recent_gaps = gaps[-(OVERFIT_EVALS + 1):]
    best = min(v for _, v in evals)
    if (None not in recent_gaps
            and all(later > earlier for earlier, later in zip(recent_gaps, recent_gaps[1:]))  # widened every time
            and evals[-1][1] > best):  # and the latest eval isn't the best one
        return (f"eval-train loss gap widened for {OVERFIT_EVALS} evals "  
                f"({recent_gaps[0]:.4f} -> {recent_gaps[-1]:.4f}); eval_loss {evals[-1][1]:.4f}, best {best:.4f}")
    return None


def check_no_signal(history):
    """no_signal (GRPO): the mean frac_reward_zero_std over the last window is above ZERO_STD_FRAC."""
    zero_std = [v for _, v in series(history, "frac_reward_zero_std")[-WINDOW:]]
    if len(zero_std) < WINDOW:
        return None
    frac = mean(zero_std)
    if frac > ZERO_STD_FRAC:
        return f"{frac:.0%} of groups had identical rewards over the last {WINDOW} steps"
    return None


def check_below_baseline(evals):
    """below_baseline (GRPO): the last BELOW_BASELINE_EVALS held-out scores are all below the SFT baseline."""
    if len(evals) < BELOW_BASELINE_EVALS + 1:
        return None   # need the baseline plus enough evals after it
    baseline = evals[0][1]
    recent = [v for _, v in evals[-BELOW_BASELINE_EVALS:]]
    if all(v < baseline for v in recent):
        return f"held-out reward {recent[-1]:.3f} below the SFT baseline {baseline:.3f} for {BELOW_BASELINE_EVALS} evals"
    return None


def check_memorising(history, evals):
    """memorising (GRPO): train reward - held-out reward is over MEMO_GAP and grew over the last evals.

    The train reward for an eval is the mean ``reward`` logged since the previous eval, so both
    numbers describe the same stretch of training.
    """
    rewards = series(history, "reward")
    gaps = []
    for (prev_step, _), (step, eval_reward) in zip(evals, evals[1:]):
        window = [v for s, v in rewards if prev_step < s <= step]
        if window:
            gaps.append((mean(window), eval_reward, mean(window) - eval_reward))
    if len(gaps) < BELOW_BASELINE_EVALS:
        return None
    recent = gaps[-BELOW_BASELINE_EVALS:]
    train, held_out, gap = recent[-1]
    if gap > MEMO_GAP and gap > recent[0][2]:
        return f"train reward {train:.3f} vs held-out {held_out:.3f} (gap {gap:.3f}, growing)"
    return None


def check_plateau(evals):
    """plateau (GRPO): the best held-out score is at least PLATEAU_EVALS evals old."""
    if len(evals) < PLATEAU_EVALS + 1:
        return None
    best_index = max(range(len(evals)), key=lambda i: evals[i][1])
    if len(evals) - 1 - best_index >= PLATEAU_EVALS:
        step, best = evals[best_index]
        return f"best held-out reward {best:.3f} (step {step}) not beaten in {PLATEAU_EVALS} evals"
    return None


def check_clipped(history):
    """clipped (GRPO): the mean ``completions/clipped_ratio`` over the last window is above CLIPPED_FRAC.

    ``clipped_ratio`` is the share of a step's answers that hit ``MAX_COMPLETION_LEN`` before
    finishing. Their corrected code is cut off, so the reward punishes length, not the fix.
    """
    ratios = [v for _, v in series(history, "completions/clipped_ratio")[-WINDOW:] if math.isfinite(v)] # equiv to training steps
    if len(ratios) < WINDOW:
        return None
    frac = mean(ratios)
    if frac > CLIPPED_FRAC:
        return f"{frac:.0%} of answers hit the completion length limit over the last {WINDOW} steps"
    return None


def check_sandbox(history):
    """sandbox_failing (GRPO): over SANDBOX_NAN_FRAC of the last window's steps have a NaN ``reward``.

    a dead sandbox means every reward is None and GRPO learns nothing

    TRL averages rewards with nanmean, so a step's ``reward`` is NaN only when every answer's
    sandbox run returned None (Docker down, or every container erroring). Answers that fail one
    at a time are just left out of the average, so they don't show here; they appear in the log
    as "[grpo][warn] reward sandbox returned None" lines, which watchdog.sh's log scan alerts on.
    """
    rewards = [v for _, v in series(history, "reward")[-WINDOW:]]
    if len(rewards) < min(WINDOW, 5):
        return None
    frac = sum(not math.isfinite(v) for v in rewards) / len(rewards)
    if frac > SANDBOX_NAN_FRAC:
        return f"{frac:.0%} of the last {len(rewards)} steps had no scorable answer (reward NaN): check Docker"
    return None


def run_checks(stage, history):
    """Run every check for ``stage`` and return ``[(key, message)]`` for the ones that failed."""
    failed = []
    checks = [("nan_loss", lambda: check_nan(history))]
    if stage == "sft":
        checks.append(("loss_rising", lambda: check_loss_rising(history)))
        checks.append(("overfitting", lambda: check_overfitting(history)))
    else:
        evals = series(history, "eval_reward")
        checks += [
            ("no_signal", lambda: check_no_signal(history)),
            ("below_baseline", lambda: check_below_baseline(evals)),
            ("memorising", lambda: check_memorising(history, evals)),
            ("plateau", lambda: check_plateau(evals)),
            ("clipped", lambda: check_clipped(history)),
            ("sandbox_failing", lambda: check_sandbox(history)),
        ]
    for key, check in checks:
        message = check()
        if message:
            failed.append((key, message))
    return failed


def main():
    """Print the two-line result for the newest checkpoint and exit 0 (ok), 1 (alert) or 2 (no data)."""
    parser = argparse.ArgumentParser(description="Check training metrics from the newest checkpoint.")
    parser.add_argument("--project", default=str(Path(__file__).resolve().parents[1]),
                        help="repo root (default: the folder above scripts/)")
    project = Path(parser.parse_args().project)

    stage, state_path = newest_state(project)
    if state_path is None:
        print("nodata\nno checkpoint with a trainer_state.json yet")
        return 2
    try:
        state = json.loads(state_path.read_text())
    except (OSError, ValueError) as e:   # e.g. caught mid-write; the next poll will retry
        print(f"nodata\ncould not read {state_path}: {e}")
        return 2
    history = state.get("log_history", [])
    step = state.get("global_step", 0)
    where = f"{stage} step {step} ({state_path.parent.name})"

    failed = run_checks(stage, history)
    if failed:
        print(",".join(key for key, _ in failed))
        print(f"{where}: " + "; ".join(f"{key}: {message}" for key, message in failed))
        return 1
    evals = series(history, "eval_reward")
    latest = f", held-out reward {evals[-1][1]:.3f}" if evals else ""
    losses = series(history, "loss")
    loss = f", loss {losses[-1][1]:.4f}" if losses else ""
    print(f"ok\n{where}: metrics in range{loss}{latest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
