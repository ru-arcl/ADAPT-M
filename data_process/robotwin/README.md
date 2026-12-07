# RoboTwin data preprocessing — VLM finetune + action-head finetune

This is the pipeline that produced the RoboTwin D405 corpus used for (a) InternVL **VLM**
finetuning and (b) **action-head** finetuning. Scripts are numbered in execution order.

> Provenance: taken verbatim from
> `VLA_RL_litao_0327_RL_LOOP/vla_sft/data_process/robotwin_data_process/`
> plus the shared helpers in `data_process/common/`. The stage scripts under `pipeline/` were
> not rewritten.

**Nothing in the LIBERO Table-3 reproduction needs this directory.** The two paths use
different, non-interchangeable normalization files:

| | LIBERO (Table 3) | RoboTwin |
|---|---|---|
| stats file | `libero_spatial_stats.pkl` | `dataset_stats_all_task.pkl` |
| dims | `action_mean(7,)`, `qjoint_mean(7,)` | `action_mean(14,)`, `qjoint_mean(14,)` |
| built by | `data_process/libero/regenerate_libero_spatial.py` (automatic) | `compute_robotwin_stats.py` (here) |
| read by | `datasets/dataset_libero_spatial.py`, `sft/{train,eval}_*`, `release/**` | `datasets/dataset_multitask.py`, `sim2real/*` |

---

## Pipeline

```
RoboTwin sim rollouts (.hdf5)
        |
  [0] pipeline/0.filter_hdf5_by_joint_action.py   -> drops idle / degenerate episodes
        |                                            (this is the "_filterd" in the dataset name)
        v
  [1] pipeline/1.robotwin_data_process_D405_internvl_v0306.py
        |   renders/crops frames    ->  <task>/images/
        |   builds the master record ->  <task>/v2_query_response_value_action_reward_images448.json
        v
  [2] pipeline/2.robotwin_data_process_3_view_D405_v0306.py
        |   -> <task>/vlm_v0306_..._no0act.jsonl          (VLM finetune input)
        |   -> <task>/vlm_v0306_..._no0act_ex_act.pkl     (action-head dataset)
        |   -> <task>/action_chunk_files_10/*.pkl         (per-frame 10-step action chunks)
        v
  [3] pipeline/3.RoboTwin_process_RFT_data_for_single_task_051226.py
            -> <task>/robotwin_transition/                (RFT / RL transitions)
        |
  [4] compute_robotwin_stats.py                   -> dataset_stats_all_task.pkl
```

Stage **[2] is the one that feeds both training paths**: the same pass emits the VLM `.jsonl`
(prompt/response pairs) and the action-head `_ex_act.pkl` + `action_chunk_files_10/`.

Stage **[4] is not optional** for anything that trains or deploys an action head — see §Stats.

### Which file variant?

The output filename encodes the recipe, and the recipe lives in `pipeline/robotwin_vlm_data_version.py`
as `versions["<key>"]`. Example — the dataset's

```
vlm_v0306_robotwin_tasks_10len_1s1p_3view_shuffle_change_gripper_intupvalue_action_900_step50_view0-1-2_imagenum3_smoothlen10_positionprompt_no0act.jsonl
```

comes from `versions["0306_robotwin_tasks_10len_1s1p_3view_shuffle_change_gripper"]`, whose fields
are exactly the knobs in the name:

| field | value | meaning |
|---|---|---|
| `view_select` / `multi_view` | `[0,1,2]` / True | 3 cameras (`view0-1-2`, `imagenum3`) |
| `smooth_len` | 10 | action smoothing window (`smoothlen10`) |
| `max_score` | 900 | rating scale in the prompt (`action_900`) |
| `position_prompt_flag` | True | append the arm/gripper state sentence (`positionprompt`) |
| `del_all_zero_action` | True | drop all-zero-action frames (`no0act`) |
| `shuffle_flag` | True | shuffle rows (`shuffle`) |
| `scale_flag`, `predict_value` | True | integer scaling + value prediction head |

These names are the ones `datasets/dataset_multitask.py` hard-codes as `PKL_NAME_1VIEW` /
`PKL_NAME_3VIEW`, so changing the recipe means changing those constants too.

---

## Running it

```bash
pip install numpy tqdm pillow opencv-python h5py filterpy loguru matplotlib ipython
# stage [1] additionally imports tensorflow. In the two v0306/v0501 variants the import is
# guarded by try/except; in the older _020526/_021826 variants it is a hard top-level import.

cd data_process/robotwin/pipeline
python 0.filter_hdf5_by_joint_action.py                       # see --help for paths
python 1.robotwin_data_process_D405_internvl_v0306.py --process_task task_0
python 2.robotwin_data_process_3_view_D405_v0306.py \
    --process_task task_0 \
    --task-info-path ./robotwin_task_infos.json \
    --source-json    <task_dir>/v2_query_response_value_action_reward_images448.json \
    --output-dir-override <dst>
python 3.RoboTwin_process_RFT_data_for_single_task_051226.py --process_task task_0   # optional, RL only
```

`robotwin_task_infos.json` maps `task_0 … task_9` to directory names, instructions and horizons.
Older dated variants (`_020526`, `_021826`, `_v0501`) are kept for provenance; `_v0306` is the one
matching the released dataset.

> **Duplicated on purpose.** `pipeline/robotwin_vlm_data_version.py` and
> `pipeline/robotwin_task_infos.json` are byte-identical copies of the same files in
> `data_process/common/`. The stage scripts do a bare `import robotwin_vlm_data_version`, so the
> sibling copy is what makes the documented `cd pipeline && python ...` invocation work without
> editing the scripts. **`data_process/common/` is the canonical copy** — if you change a recipe,
> change it there and re-copy, or the two silently diverge.

---

## Stats — `compute_robotwin_stats.py`

The pipeline above does **not** produce normalization statistics; this script does, from the
converted episode pickles:

```bash
python -m data_process.robotwin.compute_robotwin_stats \
    --data_root <robotwin_data_root> \
    --out       <dst>/dataset_stats_all_task.pkl \
    --view_mode 3view                     # or 1view
    [--task_dirs task_0_beat_block_hammer,task_3_handover_mic]   # default: the 5-task TASK_SPEC
    [--all_tasks]                         # every ALL_D405_TASK_DIRS entry found under --data_root
    [--compare_to /path/to/existing_stats.pkl]
```

It reuses `TASK_SPEC` / `PKL_NAME_*` / `ALL_D405_TASK_DIRS` from `datasets/dataset_multitask.py`,
so it cannot drift from the loader, and emits the released file's full 13-key schema with
matching dtypes (`action_{mean,std,max,min}`, `qjoint_{mean,std,max,min}`,
`action_norm_{min,max}`, `qjoint_norm_{min,max}`, `task_embeddings_dict`) — verified against the
released `dataset_stats_all_task.pkl`: same key set, same shapes, same dtypes.

**Why it matters beyond training:** `sim2real/` de-normalizes the policy's output with
`action_std` / `action_mean`, so a stats file that does not match the training data drives a real
arm confidently to the wrong place, and there is **no runtime check** that they match. Whatever
you train with must be the exact file you deploy with.

**On reproducing the released file exactly:** you generally will not, and that is expected.
Regenerating from the public 5-task `*_filterd` release and diffing against the shipped file gives
`max|Δ| ≈ 0.15` on the means/stds, because the shipped file was pooled over the **full 9-task D405
set** whereas the filtered release keeps only 5 task directories. What matters is
self-consistency: normalize with statistics computed over the data you actually train on. Use
`--compare_to` as a schema/magnitude sanity check, not as an equality test.

---

## What consumes the output

| consumer | eats |
|---|---|
| InternVL-8B **VLM** finetune — `training_launchers/train_internvl8b_vlm_task.sh` | `vlm_*.jsonl` |
| InternVL-8B **action head** finetune — `training_launchers/train_internvl8b_vla_task.sh` | `*_ex_act.pkl` + `action_chunk_files_10/` |
| Qwen3-VL + action head (`sft/train_sft.py`, `datasets/dataset_multitask.py`) | `*_ex_act.pkl` + `dataset_stats_all_task.pkl` |
| Real-robot deployment (`sim2real/`) | `dataset_stats_all_task.pkl` |

> The two `training_launchers/` scripts drive the **InternVL-8B** corpus-building path they were
> written for. They are included for provenance and are *not* part of the Qwen3-VL reproduction:
> this drop's `sft/train_sft.py` raises `NotImplementedError` for `--vlm_backbone internvl8b`
> (its collate builds Qwen `AutoProcessor` batches — see `release/adaptm_libero_repro/BACKBONES.md` §2).

---

## Caveats

* The stage scripts contain **absolute paths from the original cluster** in their defaults
  (`/path/to/...`). Override via the CLI flags, or edit the constants at the top of
  each file — they will not run unmodified elsewhere.
* Raw RoboTwin `.hdf5` rollouts are the input and are **not** included; generate them with the
  RoboTwin simulator (`collect_data.sh`) or use your own.
* The stage scripts were run on the original corpus but have **not** been re-executed during
  packaging, so treat the first run as a smoke test on a single task.
  `compute_robotwin_stats.py` *was* exercised during packaging on a synthetic corpus matching the
  loader contract, which is what the 13-key schema check above refers to; it has not been re-run
  on the real corpus.
