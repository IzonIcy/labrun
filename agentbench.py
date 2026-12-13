#!/usr/bin/env python3
"""Run a handful of small coding tasks against a local model, in a temp dir.

    python3 agentbench.py --model lfm2.5-2.6b

Every task writes its fixtures to a fresh directory, asks the model for a
solution file, runs it, and checks the output. The directory is deleted
afterwards unless --keep is passed, so nothing is left on disk.

This measures generation, not tool use: the model gets one prompt and one
chance to produce a file. That is the honest floor for a small model, and it is
the number that decides whether it can hold a coding session together.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

import labrun

SYSTEM = (
    "You are given one small programming task. You cannot read, run, or list "
    "files, and you have no tools. Write the complete solution from the task "
    "description alone. Reply with a single fenced code block containing the "
    "complete contents of solution.py. No explanation, no partial files."
)

TASKS = [
    {
        "name": "print_hi",
        "ask": "Write solution.py that prints exactly: hi",
        "expect": "hi",
    },
    {
        "name": "sum_file",
        "ask": "numbers.txt holds one integer per line. Write solution.py that reads numbers.txt and prints their sum.",
        "fixture": {"numbers.txt": "1\n2\n3\n4\n"},
        "expect": "10",
    },
    {
        "name": "fix_off_by_one",
        "ask": "buggy.py prints the wrong value. Rewrite it as solution.py so it prints 4.",
        "fixture": {"buggy.py": "def add(a, b):\n    return a + b - 1\n\nprint(add(2, 2))\n"},
        "expect": "4",
    },
    {
        "name": "reverse_string",
        "ask": 'Write solution.py with a function reverse(s) and print reverse("abcd").',
        "expect": "dcba",
    },
    {
        "name": "json_key",
        "ask": 'data.json holds {"a": 7, "b": 9}. Write solution.py that prints the value of key "a".',
        "fixture": {"data.json": '{"a": 7, "b": 9}'},
        "expect": "7",
    },
]


def extract(text):
    blocks = re.findall(r"```(?:python|py)?\s*(.*?)```", text, re.S)
    if not blocks:
        return None
    return max(blocks, key=len).strip()


def run_task(task, base, model, timeout, keep, max_tokens=1024):
    workdir = tempfile.mkdtemp(prefix="agentbench-")
    try:
        for name, content in task.get("fixture", {}).items():
            with open(os.path.join(workdir, name), "w", encoding="utf-8") as fh:
                fh.write(content)

        files = sorted(task.get("fixture", {}))
        prompt = task["ask"]
        if files:
            # the model has no tools, so every file it needs must be in the prompt;
            # naming a file it cannot read just invites a phantom tool call
            blocks = "\n\n".join(f"--- {name} ---\n{task['fixture'][name].rstrip()}" for name in files)
            prompt += "\n\nFile contents:\n" + blocks

        r = labrun.stream_once_text(base, model, SYSTEM, prompt, max_tokens, None, timeout)
        code = extract(r["text"])
        if code is None:
            return {"task": task["name"], "pass": False, "reason": "no code block", "reply": r["text"][:200]}

        path = os.path.join(workdir, "solution.py")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(code)

        # the child gets a minimal environment and its own session, and its output
        # goes to a file so a chatty payload cannot exhaust memory here
        env = {"PATH": "/usr/bin:/bin:/usr/local/bin", "HOME": workdir,
               "TMPDIR": workdir, "LANG": "C.UTF-8"}
        out_path = os.path.join(workdir, ".stdout")
        timed_out = False
        with open(out_path, "wb") as sink:
            proc = subprocess.Popen([sys.executable, "solution.py"], cwd=workdir, env=env,
                                    stdout=sink, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, start_new_session=True)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                timed_out = True
                try:
                    os.killpg(os.getpgid(proc.pid), 9)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=5)

        with open(out_path, "rb") as fh:
            got = fh.read(4096).decode("utf-8", "replace").strip()

        if timed_out:
            return {"task": task["name"], "pass": False, "reason": "timeout",
                    "code_sha256": hashlib.sha256(code.encode()).hexdigest()}

        ok = got == task["expect"]
        return {
            "task": task["name"],
            "pass": ok,
            "expect": task["expect"],
            "got": got[:80],
            "code_sha256": hashlib.sha256(code.encode()).hexdigest(),
            "decode_tps": r["decode_tps"],
        }
    finally:
        if keep:
            print(f"  kept {workdir}")
        else:
            shutil.rmtree(workdir, ignore_errors=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    p.add_argument("--model", required=True)
    p.add_argument("--timeout", type=int, default=900)
    p.add_argument("--out", default="receipts")
    p.add_argument("--label", default=None)
    p.add_argument("--allow-exec", action="store_true",
                   help="required: this runs model-generated code as your user")
    p.add_argument("--keep", action="store_true", help="keep the temp dirs")
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--tasks", nargs="+", default=None, help="run only these task names")
    args = p.parse_args()

    if not args.allow_exec:
        sys.exit("refusing to run: agentbench executes model-generated code as your user.\n"
                 "There is no sandbox. Point it only at an endpoint you control, and pass --allow-exec\n"
                 "if you accept that. Model output can read your files, your environment, and the network.")

    tasks = [t for t in TASKS if not args.tasks or t["name"] in args.tasks]
    rows = []
    for t in tasks:
        r = run_task(t, args.base_url, args.model, args.timeout, args.keep, args.max_tokens)
        rows.append(r)
        mark = "PASS" if r["pass"] else "FAIL"
        detail = r.get("got") or r.get("reason") or ""
        print(f"{mark}  {t['name']:<18} {detail[:50]}")

    passed = sum(1 for r in rows if r["pass"])
    receipt = {
        "schema": "agentbench/1",
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base_url": args.base_url,
        "model": args.model,
        "passed": passed,
        "total": len(rows),
        "rows": rows,
        "notes": ["Temp directories are removed after each task unless --keep is passed."],
    }
    os.makedirs(args.out, exist_ok=True)
    slug = args.label or args.model.replace("/", "_")
    path = os.path.join(args.out, f"agentbench-{slug}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(receipt, fh, indent=2)
    print(f"\n{passed}/{len(rows)} passed, wrote {path}")


if __name__ == "__main__":
    main()
