"""Evaluate generated code by RUNNING it against tests (not by comparing text).

Run from the folder that contains src/:

    python3 -m src.transformers.evaluate_code --model src/models/code_bpe --eval src/data/code_eval_unseen.jsonl

For each prompt (a signature + docstring) the model writes a function body.
The prompt and body are joined and executed in a separate Python process
together with the prompt's test cases. Every generated program ends up in one
of these categories:

  pass              all test cases returned the right value (and the right type)
  wrong             ran, but at least one result was wrong
  syntax            the text is not valid Python (usually a truncated or garbled body)
  runtime           raised an exception while defining or calling the function
  missing_function  ran, but the function name from the prompt is not defined
  timeout / crash   ran too long (more than --timeout seconds) or died (memory limit)
  too_long          the prompt has more tokens than the model's max_len, so the model
                    cannot read it at all; counted as a failure, never silently dropped

Reported for greedy decoding and for sampling (--samples programs per prompt):
  pass@1 greedy   share of prompts whose greedy program passes
  pass@1 sampled  average share of sampled programs that pass
  pass@n sampled  share of prompts where at least one of the n samples passes

SAFETY: model output is executed. The subprocess runs in Python isolated mode
with CPU-time, memory and file-size limits and an empty temporary working
folder, which is enough for a small model trained on tame data, but it is NOT
a security sandbox. Run it in a container or VM before using it on a model
trained on untrusted code.
"""
import argparse
import json
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .evaluate_generation import generate_for, load_eval
from .preprocessing import Vocab
from .transformer import Transformer

# Runs inside the subprocess. Reads {"code", "name", "cases"} from stdin, prints one word.
HARNESS = r"""
import copy, json, os, resource, sys
spec = json.load(sys.stdin)
for limit, value in ((resource.RLIMIT_CPU, spec["cpu"]), (resource.RLIMIT_AS, 1 << 30), (resource.RLIMIT_FSIZE, 1 << 20)):
    resource.setrlimit(limit, (value, value))
real_out = sys.stdout
sys.stdout = open(os.devnull, "w")          # generated code must not talk to our result channel

def finish(word):
    real_out.write(word + "\n")
    real_out.flush()
    os._exit(0)

try:
    code = compile(spec["code"], "<generated>", "exec")
except (SyntaxError, ValueError, RecursionError, MemoryError):
    finish("syntax")
ns = {"__name__": "generated"}
try:
    exec(code, ns)
except BaseException:
    finish("runtime")
f = ns.get(spec["name"])
if not callable(f):
    finish("missing_function")
for args, expected in spec["cases"]:
    try:
        out = f(*copy.deepcopy(args))
    except BaseException:
        finish("runtime")
    if out != expected or type(out) is not type(expected):
        finish("wrong")
finish("pass")
"""

CATEGORIES = ("pass", "wrong", "syntax", "runtime", "missing_function", "timeout", "crash", "too_long")


def run_tests(code: str, tests: dict, timeout: float = 5.0) -> str:
    """Run `code` against tests = {"name": ..., "cases": [[args, expected], ...]}; returns a category."""
    payload = json.dumps({"code": code, "name": tests["name"], "cases": tests["cases"],
                          "cpu": max(1, int(timeout))})  # the child limits itself (see HARNESS)
    with tempfile.TemporaryDirectory() as workdir:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", HARNESS], input=payload, capture_output=True, text=True,
                timeout=timeout, cwd=workdir, env={},
            )
        except subprocess.TimeoutExpired:
            return "timeout"
    word = proc.stdout.strip().split("\n")[-1] if proc.stdout.strip() else ""
    return word if word in CATEGORIES else "crash"


def run_many(jobs: list, timeout: float, workers: int) -> list:
    """jobs: list of (code, tests). Returns the category of each, in order."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda job: run_tests(job[0], job[1], timeout), jobs))


def summarize(records: list, generated: list, timeout: float, workers: int):
    """Returns (categories per prompt per sample, distinct programs per prompt)."""
    jobs, index = [], []
    per_prompt = [["too_long"] * len(outs) for outs in generated]
    for i, (rec, outs) in enumerate(zip(records, generated)):
        for j, body in enumerate(outs):
            if body is not None:  # None marks a prompt the model could not read
                jobs.append((rec["src"] + body, rec["tests"]))
                index.append((i, j))
    for (i, j), cat in zip(index, run_many(jobs, timeout, workers)):
        per_prompt[i][j] = cat
    return per_prompt


def generate_programs(model, src_vocab, tgt_vocab, prompts, samples, temperature, top_k, rng):
    """Like generate_for, but a prompt longer than the model's max_len yields None instead of an error."""
    readable = [i for i, p in enumerate(prompts) if len(src_vocab.encode(p)) <= model.config.max_len]
    done = generate_for(model, src_vocab, tgt_vocab, [prompts[i] for i in readable], samples, temperature, top_k, rng)
    out = [[None] * samples for _ in prompts]
    for i, texts in zip(readable, done):
        out[i] = texts
    return out


def report(label: str, records: list, generated: list, per_prompt: list, by_task: bool):
    n_samples = sum(len(c) for c in per_prompt)
    counts = Counter(cat for cats in per_prompt for cat in cats)
    pass_at_1 = np.mean([np.mean([c == "pass" for c in cats]) for cats in per_prompt])
    pass_at_n = np.mean([any(c == "pass" for c in cats) for cats in per_prompt])
    distinct = np.mean([len(set(o for o in outs if o is not None)) for outs in generated])
    print(f"\n{label}: pass@1 {pass_at_1:.1%}" +
          (f" | pass@{len(per_prompt[0])} {pass_at_n:.1%} | distinct programs per prompt {distinct:.1f}"
           if len(per_prompt[0]) > 1 else ""))
    print("  " + ", ".join(f"{c} {counts[c] / n_samples:.1%}" for c in CATEGORIES if counts[c]))

    if by_task:
        scores = defaultdict(list)
        for rec, cats in zip(records, per_prompt):
            scores[rec["task"]].append(np.mean([c == "pass" for c in cats]))
        print("  by task (share of samples passing):")
        for task, vals in sorted(scores.items(), key=lambda kv: np.mean(kv[1])):
            print(f"    {task:15s} {np.mean(vals):6.1%}  ({len(vals)} prompts)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="prefix used by train.py --out")
    ap.add_argument("--eval", required=True, help="a code_eval_*.jsonl file")
    ap.add_argument("--limit", type=int, default=None, help="only the first N prompts")
    ap.add_argument("--samples", type=int, default=8, help="programs sampled per prompt")
    ap.add_argument("--temperature", type=float, default=1.0, help="temperature for the sampling run")
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--timeout", type=float, default=5.0, help="seconds allowed per program")
    ap.add_argument("--workers", type=int, default=8, help="programs run in parallel")
    ap.add_argument("--by-task", action="store_true", help="also print the pass rate of every task family")
    ap.add_argument("--show-failures", type=int, default=0, help="print N failing greedy programs")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    model = Transformer.load(args.model + ".npz")
    src_vocab = Vocab.load(args.model + "_src_vocab.json")
    tgt_vocab = Vocab.load(args.model + "_tgt_vocab.json")
    records = load_eval(args.eval, args.limit)
    prompts = [r["src"] for r in records]
    rng = np.random.default_rng(args.seed)
    print(f"{len(records)} prompts from {args.eval}")
    too_long = sum(len(src_vocab.encode(p)) > model.config.max_len for p in prompts)
    print(f"prompts longer than the model's max_len ({model.config.max_len} tokens): {too_long}")

    greedy = generate_programs(model, src_vocab, tgt_vocab, prompts, 1, 0.0, None, rng)
    greedy_cats = summarize(records, greedy, args.timeout, args.workers)
    report("greedy", records, greedy, greedy_cats, args.by_task)

    sampled = generate_programs(model, src_vocab, tgt_vocab, prompts, args.samples, args.temperature, args.top_k, rng)
    sampled_cats = summarize(records, sampled, args.timeout, args.workers)
    report(f"sampling (T={args.temperature}, {args.samples} per prompt)", records, sampled, sampled_cats, args.by_task)

    shown = 0
    for rec, outs, cats in zip(records, greedy, greedy_cats):
        if shown >= args.show_failures:
            break
        if cats[0] != "pass":
            print(f"\n--- greedy {cats[0]} ---\n{rec['src']}{outs[0] or ''}")
            shown += 1


if __name__ == "__main__":
    main()
