"""Keep training output small: Colab tabs crash when a cell prints too much.

quiet() turns off library progress bars and INFO logs. Call it at the top of a script, before
vLLM is imported (vLLM reads its log level at import).

CompactLog replaces the Trainer's per-step printing: it prints one short line per logging step
with only the keys asked for, and appends every logged value to a JSONL file on Drive, so the
full curves are still there for plots. Use it with TrainingArguments(disable_tqdm=True) and
attach it with attach_compact_log(), which also removes the Trainer's own printer.
"""

import collections
import json
import os
import re
import subprocess

# Lines worth showing in a notebook cell: the compact step lines and the scripts' status lines.
_SHOW = re.compile(r"^(step \d|saved |resuming |wrote |reusing |\w+: (done|saved|training|already))"
                   r"|Error|Traceback|nothing to do")


def run(cmd, log, show=_SHOW, tail=15):
    """Run a shell command from a notebook without flooding the cell.

    Everything the command prints goes to the file at `log` (put it on Drive). The cell shows
    only lines matching `show`, so progress is visible live. On failure it shows the last
    `tail` lines and raises, so a loop over values or splits stops at the first error.
    """
    os.makedirs(os.path.dirname(log) or ".", exist_ok=True)
    print(f"log: {log}", flush=True)
    last = collections.deque(maxlen=tail)
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    # text=True splits on \r too, so a progress bar becomes many short lines in the log file
    # rather than one huge line; none of them match `show`.
    with open(log, "a") as f, subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                               text=True, bufsize=1, env=env) as p:
        for line in p.stdout:
            f.write(line)
            last.append(line)
            if show.search(line):
                print(line, end="", flush=True)
    if p.returncode:
        print(f"FAILED (exit {p.returncode}); last lines of the log:\n" + "".join(last), flush=True)
        raise RuntimeError(f"command failed, see {log}")


def quiet():
    os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARNING")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "warning")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    try:
        import datasets
        datasets.disable_progress_bars()
        datasets.logging.set_verbosity_warning()
    except ImportError:
        pass


def attach_compact_log(trainer, path, keys):
    """Print `keys` once per logging step and append all logs to the JSONL file at `path`."""
    from transformers.trainer_callback import PrinterCallback, ProgressCallback, TrainerCallback

    class CompactLog(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if not state.is_world_process_zero or not logs:
                return
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            with open(path, "a") as f:
                f.write(json.dumps({"step": state.global_step, **logs}, default=float) + "\n")
            shown = [f"{k.split('/')[-1] if k.startswith('rewards/') else k} {logs[k]:.4g}"
                     for k in keys if isinstance(logs.get(k), (int, float))]
            if shown:
                print(f"step {state.global_step}/{state.max_steps}  " + "  ".join(shown), flush=True)

    trainer.remove_callback(PrinterCallback)
    trainer.remove_callback(ProgressCallback)
    trainer.add_callback(CompactLog())
