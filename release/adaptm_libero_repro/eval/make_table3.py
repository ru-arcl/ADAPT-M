#!/usr/bin/env python3
"""Aggregate LIBERO-Spatial eval JSONs into Table 3.

Table 3 = "Apple-to-apple comparison of action heads on LIBERO-Spatial":
identical frozen backbone / data / schedule, only the action head differs.
Rows = heads, columns = per-task success rate (T0..T9) + overall SR
(+ optional best val L1).

Input JSONs are exactly what `python -m sft.eval_libero_spatial --output_json`
writes (see sft/eval_libero_spatial.py::main):

    {
      "ckpt": str, "ckpt_step": int,
      "head_type": "cvae"|"diffusion"|"flowmatch"|"nf", "use_task_prior": 0|1,
      "n_episodes_per_task": int, "max_steps": int, "chunk_horizon": int,
      "elapsed_sec": float,
      "overall_success_rate": float,          # pooled: total_success/total_episodes
      "total_success": int, "total_episodes": int,
      "per_task": {
         "task_<tid>_<task_name>": {"task_id": int, "n_success": int,
                                    "n_episodes": int, "success_rate": float},
         ...
      }
    }

Usage
-----
  python eval/make_table3.py \
      --results cvae_no_prior=results/cvae_no_prior.json \
      --results cvae_prior=results/cvae_prior.json \
      --results diffusion=results/diffusion.json \
      --results flowmatch=results/flowmatch.json \
      --results normalizing_flow=results/normalizing_flow.json \
      --order cvae_no_prior,cvae_prior,diffusion,flowmatch,normalizing_flow \
      --out_tex results/table3.tex --out_md results/table3.md

Head keys are the registry keys of configs/heads.sh (canonical:
cvae_no_prior / cvae_prior / diffusion / flowmatch / normalizing_flow).

Missing / unfinished heads degrade gracefully to a dash row, so you can build
the table incrementally while evals are still running. Every head is treated
identically: a row shows numbers iff a usable --results JSON was supplied for
it, and dashes otherwise.

The "Normalizing Flow" row (Table 3 row 6) is produced from a --results JSON
like any other head: the head exists (models/heads/flowloss.py, selected with
`--head_type nf` in sft/train_sft.py and sft/eval_libero_spatial.py).
The published 49.4 remains the AUTHORS' number; whatever this script renders is
regenerated locally from your own eval JSON. The shipped nf_* defaults are the
author-confirmed published configuration, so row 6 is on the same footing as
every other row: regenerated, not quoted.

Optional best-val-L1 column:
  --val_l1 cvae_prior=0.0123                       (literal value)
  --val_l1 diffusion=/path/to/ckpt_best.meta.json  (read {"val_l1": ...})
  --val_l1 flowmatch=/path/to/run_dir              (reads ckpt_best.meta.json)
Val L1 is NOT comparable across heads with different training objectives --
it is printed for bookkeeping only (see eval/README.md).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Optional

# Pretty row labels for the known registry keys (kept in sync with configs/heads.sh).
DEFAULT_LABELS = {
    # Fig. 1 panel 1 -- fixed N(0,I) prior (ACT-style)
    "cvae_noprior": "CVAE (no prior)",
    "cvae_no_prior": "CVAE (no prior)",
    "cvae": "CVAE (no prior)",
    # Fig. 1 panel 2 -- per-task prior p(z|task)
    "cvae_task_prior": "CVAE (w/ task prior)",
    "cvae_prior": "CVAE (w/ task prior)",
    "cvae_with_prior": "CVAE (w/ task prior)",
    "cvae_taskprior": "CVAE (w/ task prior)",
    # Fig. 1 panel 3 -- ADAPT-M's adaptive, observation-conditioned prior p(z|o)
    "cvae_adaptive_prior": "CVAE (w/ adaptive prior)",
    "cvae_adaptive": "CVAE (w/ adaptive prior)",
    "cvae_obs_prior": "CVAE (w/ adaptive prior)",
    "cvae_state_cond": "CVAE (w/ adaptive prior)",
    "adaptm": "CVAE (w/ adaptive prior)",
    # optional extra, not a Table 3 row
    "cvae_mog": "CVAE (w/ MoG prior)",
    "diffusion": "Diffusion",
    "ddpm": "Diffusion",
    "flowmatch": "Flow Matching",
    "flow_matching": "Flow Matching",
    "fm": "Flow Matching",
    "nflow": "Normalizing Flow",
    "normflow": "Normalizing Flow",
    "nf": "Normalizing Flow",
    "normalizing_flow": "Normalizing Flow",
}

# Canonical registry keys, same spelling and order as HEAD_ORDER in configs/heads.sh
# (the six Table 3 rows; normalizing_flow is row 6).
# The alias spellings above are still accepted on the command line.
DEFAULT_ORDER = ["cvae_no_prior", "cvae_task_prior", "cvae_adaptive_prior",
                 "diffusion", "flowmatch", "normalizing_flow"]
N_TASKS = 10


# --------------------------------------------------------------------------- io
def parse_kv(pairs: List[str], what: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for p in pairs or []:
        if "=" not in p:
            sys.exit(f"[error] --{what} expects head=value, got: {p!r}")
        k, v = p.split("=", 1)
        k, v = k.strip(), v.strip()
        if not k:
            sys.exit(f"[error] --{what} has empty head key: {p!r}")
        out[k] = v
    return out


def load_eval_json(path: str) -> Optional[dict]:
    """Return the parsed eval JSON, or None if unusable (missing/corrupt)."""
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, "r") as f:
            blob = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        print(f"[warn] cannot read {path}: {e}", file=sys.stderr)
        return None
    if not isinstance(blob, dict) or "per_task" not in blob:
        print(f"[warn] {path} is not an eval_libero_spatial output "
              f"(no 'per_task' key) -- treating head as missing", file=sys.stderr)
        return None
    return blob


def per_task_sr(blob: dict) -> Dict[int, float]:
    """task_id -> success_rate (fraction). Keys of 'per_task' are
    'task_<tid>_<name>', but each value also carries an explicit 'task_id',
    which is what we trust."""
    out: Dict[int, float] = {}
    for key, rec in (blob.get("per_task") or {}).items():
        if not isinstance(rec, dict):
            continue
        tid = rec.get("task_id")
        if tid is None:  # fall back to the key encoding
            try:
                tid = int(key.split("_")[1])
            except (IndexError, ValueError):
                continue
        sr = rec.get("success_rate")
        if sr is None:
            n_e = rec.get("n_episodes") or 0
            sr = (rec.get("n_success", 0) / n_e) if n_e else None
        if sr is not None:
            out[int(tid)] = float(sr)
    return out


def per_task_eps(blob: dict) -> Dict[int, int]:
    out: Dict[int, int] = {}
    for key, rec in (blob.get("per_task") or {}).items():
        if isinstance(rec, dict) and rec.get("task_id") is not None:
            out[int(rec["task_id"])] = int(rec.get("n_episodes", 0))
    return out


def read_val_l1(spec: str) -> Optional[float]:
    """Accept a literal float, a ckpt_best.meta.json path, or a run dir."""
    try:
        return float(spec)
    except ValueError:
        pass
    path = spec
    if os.path.isdir(path):
        path = os.path.join(path, "ckpt_best.meta.json")
    if os.path.isfile(path):
        try:
            with open(path, "r") as f:
                blob = json.load(f)
            v = blob.get("val_l1")
            return float(v) if v is not None else None
        except (json.JSONDecodeError, OSError, TypeError, ValueError) as e:
            print(f"[warn] cannot read val_l1 from {path}: {e}", file=sys.stderr)
            return None
    print(f"[warn] --val_l1 value {spec!r} is neither a float nor an existing "
          f"file/dir -- skipping", file=sys.stderr)
    return None


# ------------------------------------------------------------------- table core
class Row:
    def __init__(self, key: str, label: str):
        self.key = key
        self.label = label
        self.present = False
        self.sr: Dict[int, float] = {}
        self.overall: Optional[float] = None      # mean over evaluated tasks
        self.overall_pooled: Optional[float] = None
        self.val_l1: Optional[float] = None
        self.n_eps: Optional[int] = None
        self.ckpt_step: Optional[int] = None
        self.head_type: Optional[str] = None
        self.use_task_prior: Optional[int] = None
        self.source: Optional[str] = None

    def cell(self, tid: int, pct: bool = True) -> str:
        if tid not in self.sr:
            return "--"
        return f"{self.sr[tid] * 100:.1f}" if pct else f"{self.sr[tid]:.3f}"

    def overall_cell(self) -> str:
        return "--" if self.overall is None else f"{self.overall * 100:.1f}"

    def val_cell(self) -> str:
        return "--" if self.val_l1 is None else f"{self.val_l1:.4f}"


def build_rows(order: List[str], results: Dict[str, str],
               val_specs: Dict[str, str], labels: Dict[str, str],
               task_ids: List[int]) -> List[Row]:
    rows: List[Row] = []
    for key in order:
        row = Row(key, labels.get(key, DEFAULT_LABELS.get(key, key)))
        blob = load_eval_json(results.get(key, ""))
        if key in results and blob is None:
            print(f"[warn] head '{key}': no usable eval JSON at "
                  f"{results[key]!r} -- emitting dash row", file=sys.stderr)
        if key not in results:
            print(f"[warn] head '{key}': no --results entry -- emitting dash row",
                  file=sys.stderr)
        if blob is not None:
            row.present = True
            row.source = results[key]
            row.sr = per_task_sr(blob)
            evaluated = [row.sr[t] for t in task_ids if t in row.sr]
            if evaluated:
                # Overall SR = unweighted mean over the tasks actually evaluated.
                row.overall = sum(evaluated) / len(evaluated)
            ov = blob.get("overall_success_rate")
            row.overall_pooled = float(ov) if ov is not None else None
            row.ckpt_step = blob.get("ckpt_step")
            row.head_type = blob.get("head_type")
            row.use_task_prior = blob.get("use_task_prior")
            eps = per_task_eps(blob)
            uniq = sorted({v for v in eps.values() if v})
            if len(uniq) == 1:
                row.n_eps = uniq[0]
            elif uniq:
                row.n_eps = -1  # ragged; reported in the caption as "varies"
            if row.n_eps is None:
                row.n_eps = blob.get("n_episodes_per_task")
        if key in val_specs:
            row.val_l1 = read_val_l1(val_specs[key])
        rows.append(row)
    return rows


def caption_bits(rows: List[Row], task_ids: List[int]) -> str:
    eps = sorted({r.n_eps for r in rows if r.present and r.n_eps})
    if not eps:
        n_desc = "N/A"
    elif eps == [-1] or -1 in eps:
        n_desc = "varies per task (see JSONs)"
    elif len(eps) == 1:
        n_desc = f"{eps[0]} episodes/task"
    else:
        n_desc = "inconsistent across heads: " + ", ".join(str(e) for e in eps) + " episodes/task"
    return (f"LIBERO-Spatial closed-loop success rate (%), {len(task_ids)} tasks "
            f"(T{task_ids[0]}..T{task_ids[-1]}), {n_desc}. Overall = unweighted mean "
            f"over the evaluated tasks. Identical frozen backbone "
            f"(Qwen3-VL-2B + DINOv2-small), data, and training schedule; only the "
            f"action head differs.")


# ------------------------------------------------------------------- renderers
def render_text(rows: List[Row], task_ids: List[int], show_val: bool) -> str:
    head = ["Head"] + [f"T{t}" for t in task_ids] + ["Overall"]
    if show_val:
        head.append("val L1")
    table = [head]
    for r in rows:
        cells = [r.label] + [r.cell(t) for t in task_ids] + [r.overall_cell()]
        if show_val:
            cells.append(r.val_cell())
        table.append(cells)
    widths = [max(len(row[i]) for row in table) for i in range(len(head))]
    lines = []

    def fmt(cells):
        out = [cells[0].ljust(widths[0])]
        out += [c.rjust(widths[i]) for i, c in enumerate(cells) if i > 0]
        return "  ".join(out)

    lines.append(fmt(table[0]))
    lines.append("-" * len(lines[0]))
    for row in table[1:]:
        lines.append(fmt(row))
    return "\n".join(lines)


def render_markdown(rows: List[Row], task_ids: List[int], show_val: bool,
                    caption: str) -> str:
    head = ["Head"] + [f"T{t}" for t in task_ids] + ["Overall"]
    if show_val:
        head.append("val L1")
    out = ["# Table 3 — Action-head comparison on LIBERO-Spatial", "",
           caption, "",
           "| " + " | ".join(head) + " |",
           "|" + "|".join(["---"] * len(head)) + "|"]
    for r in rows:
        cells = [r.label] + [r.cell(t) for t in task_ids] + [f"**{r.overall_cell()}**"]
        if show_val:
            cells.append(r.val_cell())
        out.append("| " + " | ".join(cells) + " |")
    out += ["", "Sources:"]
    for r in rows:
        if r.present:
            extra = f"step={r.ckpt_step}" if r.ckpt_step is not None else ""
            pooled = ("" if r.overall_pooled is None
                      else f", pooled overall={r.overall_pooled * 100:.1f}%")
            out.append(f"- `{r.key}`: `{r.source}` ({extra}{pooled})")
        else:
            out.append(f"- `{r.key}`: (no results)")
    out += ["",
            "> These numbers are regenerated from the eval JSONs listed above. They are "
            "not the published Table-3 values; head sampling is stochastic and unseeded, "
            "so exact bit-level agreement with the paper is not expected. The published "
            "values are reproduced for reference in the release README.",
            "> The *Normalizing Flow* row is regenerated from a local `--head_type nf` "
            "eval JSON like every other row, at the author-confirmed published "
            "configuration. The 49.4 in the release README is the authors' own number."]
    return "\n".join(out) + "\n"


def render_latex(rows: List[Row], task_ids: List[int], show_val: bool,
                 caption: str) -> str:
    ncol = 1 + len(task_ids) + 1 + (1 if show_val else 0)
    colspec = "l" + "c" * (ncol - 1)
    hdr = ["Action head"] + [f"T{t}" for t in task_ids] + ["\\textbf{Overall}"]
    if show_val:
        hdr.append("val L1")
    lines = [
        "% Auto-generated by release/adaptm_libero_repro/eval/make_table3.py -- do not edit by hand.",
        "% Regenerated from local eval JSONs; NOT the published Table-3 values (unseeded head",
        "% sampling => a few points of run-to-run drift). This includes the Normalizing-Flow",
        "% row: the published 49.4 is the authors' number, not anything produced here.",
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{4pt}",
        f"\\begin{{tabular}}{{{colspec}}}",
        "\\toprule",
        " & ".join(hdr) + " \\\\",
        "\\midrule",
    ]
    for r in rows:
        cells = [r.label] + [r.cell(t) for t in task_ids] + [f"\\textbf{{{r.overall_cell()}}}"]
        if show_val:
            cells.append(r.val_cell())
        lines.append(" & ".join(cells) + " \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        f"\\caption{{{caption}}}",
        "\\label{tab:libero_spatial_heads}",
        "\\end{table}",
    ]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(
        description="Aggregate eval_libero_spatial JSONs into Table 3.")
    ap.add_argument("--results", action="append", default=[], metavar="HEAD=PATH",
                    help="repeatable: registry key = eval JSON path")
    ap.add_argument("--val_l1", action="append", default=[], metavar="HEAD=VALUE",
                    help="repeatable: best val L1 as a float, or a ckpt_best.meta.json / run dir")
    ap.add_argument("--label", action="append", default=[], metavar="HEAD=TEXT",
                    help="repeatable: override the printed row label")
    ap.add_argument("--order", default=None,
                    help="comma list of head keys fixing row order "
                         f"(default: {','.join(DEFAULT_ORDER)}, then any extras)")
    ap.add_argument("--task_ids", default=",".join(str(i) for i in range(N_TASKS)),
                    help="comma list of task ids to show as columns (default 0..9)")
    ap.add_argument("--out_tex", default=None, help="write the LaTeX tabular here")
    ap.add_argument("--out_md", default=None, help="write a Markdown table here")
    ap.add_argument("--out_json", default=None, help="also dump the aggregated numbers as JSON")
    args = ap.parse_args()

    results = parse_kv(args.results, "results")
    val_specs = parse_kv(args.val_l1, "val_l1")
    labels = parse_kv(args.label, "label")
    task_ids = [int(t) for t in args.task_ids.split(",") if t.strip() != ""]

    if args.order:
        order = [k.strip() for k in args.order.split(",") if k.strip()]
    else:
        order = [k for k in DEFAULT_ORDER if k in results]
        order += [k for k in results if k not in order]
        if not order:
            order = list(DEFAULT_ORDER)

    rows = build_rows(order, results, val_specs, labels, task_ids)
    show_val = any(r.val_l1 is not None for r in rows)
    caption = caption_bits(rows, task_ids)

    print()
    print("Table 3 — Apple-to-apple comparison of action heads on LIBERO-Spatial")
    print(caption)
    print()
    print(render_text(rows, task_ids, show_val))
    print()
    for r in rows:
        if not r.present:
            print(f"[note] '{r.key}' missing -> dash row")
        elif r.overall_pooled is not None and r.overall is not None \
                and abs(r.overall_pooled - r.overall) > 1e-9:
            print(f"[note] '{r.key}': mean-over-tasks {r.overall * 100:.2f}% differs from "
                  f"pooled total_success/total_episodes {r.overall_pooled * 100:.2f}% "
                  f"(unequal episodes per task)")

    if args.out_tex:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_tex)), exist_ok=True)
        with open(args.out_tex, "w") as f:
            f.write(render_latex(rows, task_ids, show_val, caption))
        print(f"[write] {args.out_tex}")
    if args.out_md:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_md)), exist_ok=True)
        with open(args.out_md, "w") as f:
            f.write(render_markdown(rows, task_ids, show_val, caption))
        print(f"[write] {args.out_md}")
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        payload = {
            "caption": caption,
            "task_ids": task_ids,
            "rows": [{
                "key": r.key, "label": r.label, "present": r.present,
                "source": r.source, "head_type": r.head_type,
                "use_task_prior": r.use_task_prior, "ckpt_step": r.ckpt_step,
                "n_episodes_per_task": r.n_eps,
                "per_task_success_rate": {str(t): r.sr.get(t) for t in task_ids},
                "overall_success_rate_mean_over_tasks": r.overall,
                "overall_success_rate_pooled": r.overall_pooled,
                "best_val_l1": r.val_l1,
            } for r in rows],
        }
        with open(args.out_json, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"[write] {args.out_json}")


if __name__ == "__main__":
    main()
