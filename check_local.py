#!/usr/bin/env python3
"""Offline sanity check for the code release. No GPU, no data, no weights.

Run from the extracted root:   python check_local.py

Checks:
  1. every .py compiles
  2. no repo-internal import points at a module missing from this drop
     (the external InternVL repo is an expected, documented exception)
  3. the action-head registry round-trips and every emitted flag exists in the trainer's argparse
  4. the VLM backbone registry is lazily imported (no transformers / backend import at module load)
"""
import ast
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
REPO_TOPS = {"sft", "models", "datasets", "rl", "data_process", "release", "sim2real"}
EXTERNAL_OK = {"internvl", "robotwin_env_wrapper_vec"}  # documented, not bundled
fails = []


def hdr(t):
    print(f"\n=== {t} ===")


# ---------------------------------------------------------------- 1. compile
hdr("1. compile every module")
n = bad = 0
for dp, _, fns in os.walk(ROOT):
    if "__pycache__" in dp:
        continue
    for fn in fns:
        if not fn.endswith(".py"):
            continue
        p = os.path.join(dp, fn)
        n += 1
        try:
            compile(open(p, encoding="utf-8").read(), p, "exec")
        except SyntaxError as e:
            bad += 1
            print(f"  FAIL {os.path.relpath(p, ROOT)}: {e}")
print(f"  {n - bad}/{n} compile")
if bad:
    fails.append(f"{bad} file(s) failed to compile")

# ------------------------------------------------------- 2. import closure
hdr("2. internal import closure")
missing = {}
for dp, _, fns in os.walk(ROOT):
    if "__pycache__" in dp:
        continue
    for fn in fns:
        if not fn.endswith(".py"):
            continue
        p = os.path.join(dp, fn)
        try:
            tree = ast.parse(open(p, encoding="utf-8").read())
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                mods = [node.module]
            else:
                continue
            for m in mods:
                top = m.split(".")[0]
                if top in EXTERNAL_OK or top not in REPO_TOPS:
                    continue
                cand = os.path.join(ROOT, *m.split("."))
                if not (os.path.isdir(cand) or os.path.exists(cand + ".py")):
                    missing.setdefault(m, set()).add(os.path.relpath(p, ROOT))
if missing:
    for m, users in sorted(missing.items()):
        print(f"  MISSING {m} <- {sorted(users)[:3]}")
    fails.append(f"{len(missing)} internal import(s) unresolved")
else:
    print("  all internal imports resolve (external InternVL repo excepted, by design)")

# ------------------------------------------------- 3. head registry + flags
hdr("3. action-head registry vs trainer argparse")
heads_sh = os.path.join(ROOT, "release/adaptm_libero_repro/configs/heads.sh")
train_py = os.path.join(ROOT, "sft/train_sft.py")
if os.path.exists(heads_sh) and os.path.exists(train_py):
    declared = set(re.findall(r'add_argument\(\s*["\'](--[A-Za-z0-9_]+)["\']', open(train_py).read()))
    try:
        keys = subprocess.run(["bash", "-c", f'source "{heads_sh}"; head_keys'],
                              capture_output=True, text=True, timeout=30).stdout.split()
        for k in keys:
            r = subprocess.run(["bash", "-c", f'source "{heads_sh}"; head_flags {k}'],
                               capture_output=True, text=True, timeout=30)
            flags = r.stdout.split()
            unknown = [f for f in flags if f.startswith("--") and f not in declared]
            mark = "OK " if r.returncode == 0 and not unknown else "FAIL"
            if mark == "FAIL":
                fails.append(f"head '{k}': unknown flags {unknown}")
            print(f"  {mark} {k:22s} {r.stdout.strip()}")
            if unknown:
                print(f"       unknown flags: {unknown}")
    except Exception as e:  # noqa: BLE001
        print(f"  could not evaluate registry: {e}")
        fails.append("head registry not evaluable")
else:
    print("  (registry or trainer not found)")
    fails.append("registry/trainer missing")

# --------------------------------------------------- 4. lazy backbone registry
hdr("4. backbone registry is lazy")
for rel in ["models/backbones/registry.py", "models/backbones/__init__.py"]:
    p = os.path.join(ROOT, rel)
    if not os.path.exists(p):
        print(f"  missing {rel}")
        fails.append(f"{rel} missing")
        continue
    tree = ast.parse(open(p, encoding="utf-8").read())
    eager = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)) and getattr(node, "col_offset", 0) == 0:
            blob = (getattr(node, "module", "") or "") + " " + " ".join(a.name for a in node.names)
            if any(k in blob for k in ("transformers", "internvl", "qwen3vl", "Qwen3VL")):
                eager.append(blob.strip())
    print(f"  {'OK  ' if not eager else 'FAIL'} {rel}" + (f"  eager: {eager}" if eager else ""))
    if eager:
        fails.append(f"{rel} imports a backend eagerly")

# ----------------------------------------------------------------- verdict
print("\n" + "=" * 60)
if fails:
    print("VERDICT: FAIL")
    for f in fails:
        print("  -", f)
    sys.exit(1)
print("VERDICT: PASS - drop is self-consistent (a real run still needs data + GPU)")
