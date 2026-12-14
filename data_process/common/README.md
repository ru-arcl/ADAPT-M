# data_process/common

Shared helpers and metadata used across the platform-specific scripts:
- `vlm_data_version.py` / `robotwin_vlm_data_version.py` — VLM data schema/versioning
  (imported by the LIBERO stage-2 scripts and the RoboTwin stage-2 script)
- `robotwin_task_infos.json` — RoboTwin task metadata (paths, names)
- `TEXT_EMBEDDINGS.json` — cached task-instruction embeddings (read by
  `libero/rl/1.1129_q_chunking_in_libero_2_single_data_w_mc_return.py`)
