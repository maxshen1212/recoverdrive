# Results provenance

Which commit produced each reported result. `outputs/` is not tracked (the local `REPORT.md` was deleted on 2026-11-24); the result archives are on Google Drive
in the folder `experiment_result` (listed below).
Each result commit also has an annotated tag `results/*` (last column of the first table; listed below each later table).

- The main experiments ran on 2026-11-03 and the Step 1 runs on 2026-11-15 (server-local time) on the shared lab server
  (4 x RTX 6000 Ada). The course-requirement and VLM-variant runs ran on 2026-11-20 and 2026-11-21; their GPU parts ran
  on a second lab server (gvl2, 8 x RTX 6000 Ada), as did the PRAM-R-style baseline.
- Results on Google Drive (`experiment_result/`): `recoverdrive_outputs_2026-11-04.zip` holds everything up to 2026-11-04,
  and `recoverdrive_outputs_step1_2026-11-15.zip` adds the Step 1 results below. Unzip both at the repository root, the
  2026-11-04 archive first. The eight `recoverdrive_results_2026-11-21_*.zip` files add the course-requirement and
  VLM-variant results: two summary archives, one per round (summaries, trial lists, triage and replays), and six
  archives with the per-frame logs of the variant runs. The per-trial step logs of the falsification (about 105 MB) stay
  on the lab server.

## Which commit produced which result

"Recorded" = the commit is written in the run's `meta.json`. For the test split, `scripts/run_eval.py` refuses to
start unless the config is frozen and the git tree has no uncommitted changes to tracked files, so these runs match
the commit exactly. "Inferred" = the script does not record a commit; the commit is matched from file timestamps
and the git log, and the note says how sure that is.

| Experiment | Result path (under `outputs/`) | Commit | Source | Tag |
|---|---|---|---|---|
| **E1/E2 main table** (test, B0-B3, Ours-detect, Ours-full, 10 faults, 3 seeds, 120 runs) | `eval/test_final/` | `5d5283cc86aa3c66c67c7bd95ab669517cfa4c68` | Recorded. The frozen commit (thresholds and prompt calibrated on dev, then frozen). | `results/e1e2-test` |
| E5 offline recovery ablations (replay of the `test_final` logs: no vote / no re-observe / no isolate, VLM gate) | `eval/test_final/ablation_replay.{json,md}` | `5ea57bbf06019807a6352376438e737b82964621` | Inferred. Written 17:08; the replay script was committed in `5ea57bb` at 17:09. Replay only re-reads the frozen `test_final` logs. | `results/e5-replay` |
| E5 no consistency checks (test) | `eval/test_abl_no_checks/` | `b0c0eb0900ef2b9df150b692790011f75066b18e` | Recorded. | `results/e5-no-checks` |
| E5 SAM 3 -> Qwen grounding (test) | `eval/test_abl_qwen_grounding/` | `2b86d9071a76b00f9e8615b2d26a661379f41f19` | Recorded. | `results/e5-qwen-grounding-4b` |
| E5 Qwen3-VL-4B-Instruct (test) | `eval/test_abl_4b/` | `2b86d9071a76b00f9e8615b2d26a661379f41f19` | Recorded. | `results/e5-qwen-grounding-4b` |
| E5 Qwen3-VL-8B-Thinking (test, seed 0 only) | `eval/test_abl_thinking/` | `d0cabf39fbb837d98b16c9996a1da244d8a285fb` | Recorded. | `results/e5-thinking` |
| **E3 CARLA closed loop** (4 routes x clean/C1 x 3 seeds x B0/B1/Ours-full, 72 runs) | `e3/e3_final/` | `dd1f5266a3ba5609f21f53557d47535667b70cdf` | Inferred. The run started at 08:15 on HEAD `6069963`; its results were committed in `dd1f526` (11:40). Between the two commits only `scripts/run_e3.py` changed (world cleanup, per-process ports, `--summarize`, error handling); `src/` and `configs/` are identical, so the method code is the same in both. `run_e3.py` does not record a commit or check for a clean tree. | `results/e3-carla` |
| **E4 latency** | `e4/latency.{json,md}`, built from the dev runs `eval/e4_ours/` and `eval/e4_baselines/` | runs: `4d32c3613c4d314491857e9dcd7b1e4bc386b07e`; report: `b0c0eb0900ef2b9df150b692790011f75066b18e` | Inferred. Dev runs record `commit: null` by design. They ran 17:44-17:50 on HEAD `4d32c36`; `latency.json` was written 18:09 on HEAD `b0c0eb0` (the E4 checkpoint). | `results/e4-latency` |
| Dev tuning, Phases 1-3 (prompt versions, calibration, smoke runs) | `eval/p1`, `p2`, `p3_dev`, `prompt_*`, `t5_check`, `t6_check`, `smoke_*`; `calib/`; `e0/` | before `5d5283c` | Dev runs record `commit: null`. Not used for any reported test number. | - |
| Report figures and tables | `report_figures/` (repo root, not tracked) | `make_figures.py` as of `2b86d90` | Inferred. First written 23:27; rewritten on 2026-11-24 from the same `outputs/` (`tables.md` unchanged byte for byte). Later commits changed only a docstring in `make_figures.py`. | - |
| `REPORT.md` | (deleted on 2026-11-24) | text written at the P5-T6 checkpoint `528b367afbcf6133ad69e912e6cc2ea2cb59468a` | Superseded by the report Google Doc; its reproduce commands are in "Reproduce" below. | - |
| CARLA demo GIFs | `e3/demo/` (copies tracked in `docs/media/`) | `529fcf6` | From the git log. | - |

Later commits (`528b367..14d3024`) changed only documentation, comments, the model download script, the CARLA
launcher, and demo recording in `run_e3.py`. No change affects any number above.

### Step 1 results (2026-11-15, branch `step1-report-completeness`)

Every run below records its commit in its own `meta.json` / output JSON (`git_state`), with `dirty: false` except the
bootstrap intervals (see that row).

| Result | Path (under `outputs/` unless noted) | Commit | Source |
|---|---|---|---|
| Checks-only on dev (seeds 0–2, all faults; Step 2 classifier training data) | `eval/dev_checks_only/` | `8f49275` | Recorded. Flags identical to `p3_dev` on 2430/2430 frames. |
| **Checks-only on the test split** (3 seeds, all faults) | `eval/test_checks_only/` | `3483460` | Recorded. Flags identical to `test_final` on 4830/4830 frames. |
| 4B + VLM gate (offline replay of the 4B test run) | `eval/test_abl_4b/ablation_replay.{md,json}` | `ca7a200` | Recorded (replay reproduces 4830/4830). |
| E4 re-timed, 8B and 4B (dev scene-0061) | `eval/e4_ours_8b_v2/`, `eval/e4_ours_4b/`; `e4_8b_v2/`, `e4_4b/` | `3483460` | Recorded. |
| Bootstrap intervals (`test_final`, `test_checks_only`, `test_pramr`) | `report_figures/bootstrap.{md,json}` (repo root, not tracked) | `aaef26f` (dirty) | Recorded in the JSON. Rewritten on 2026-11-21 (22:23) with `test_pramr` added. The bootstrap code (`scripts/bootstrap_ci.py`, `src/recoverdrive/bootstrap.py`) is unchanged since `50d0da3` (2026-11-15), an ancestor of `aaef26f`, so the uncommitted files were elsewhere, most likely the docs and `scripts/make_figures.py` committed 5 min later in `ace0dba`. A rerun from the committed code on 2026-12-07 reproduces all 65 rows. The older `bootstrap_test_final.{md,json}` (`test_final` only) records `aada349`; it was written 10 s before `50d0da3` committed the then-untracked bootstrap code. |
| Step 1 tables S1–S5 | `report_figures/tables.md`, key `step1` of `summary.json` | branch head | `scripts/make_figures.py`; old keys unchanged. |

Tag: `results/checks-only-test` (`3483460`).

### Course requirements, Phase A (2026-11-20, branch `worktree-course-requirements`)

Specs, proofs and CPU-only falsification (plan `docs/superpowers/plans/2026-11-20-course-requirements.md`). Each output
records its commit in its JSON or `meta.json`.

| Result | Path | Commit | Source |
|---|---|---|---|
| R1–R6 on the logged runs (test split, E3) and Clopper–Pearson bounds | `report_figures/requirements.{md,json}` (repo root, not tracked) | `38707da` | Recorded. Reads `eval/test_final`, `eval/test_checks_only`, `e3/e3_final`. |
| Shield and controller verification (SH1–SH7, RC1–RC6; named S1–S7, C1–C6 before 2026-11-24) | `report_figures/formal.{md,json}` | `dae580a` (first run `3c3f707`) | Recorded; same results, new labels. |
| nuScenes falsification, CPU faults (C1, C4, L1, L2, L4; 2,400 trials, checks-only, dev) | `falsify/nuscenes_cpu_v1/` | `fbd56ff` | Recorded (`meta.json`, `summary.md`). |
| Falsification triage | `falsify/nuscenes_cpu_v1/triage.{md,json}` | `20ebeb8` | Recorded. |
| Assurance case figure | `docs/media/assurance_case.png` (tracked) | `20ebeb8`; redrawn on 2026-12-07 with the corrected claims (G0, Sn2, Sn4, Sn5) | `scripts/make_assurance_figure.py` from the files above; since 2026-12-07 also `report_figures/summary.json` (A1–A3 unnecessary fallback). |

Tags: `results/requirements-logs` (`38707da`), `results/formal-proofs` (`3c3f707`), `results/falsification-nuscenes-cpu` (`fbd56ff`).

### Course requirements, Phase B, and VLM-centric variants (2026-11-21, server gvl2)

Run log `docs/superpowers/runs/2026-11-21-finish-and-vlm-variants.md`. Server gvl2 (8 x RTX 6000 Ada, driver 565):
CUDA 12 builds of the same package versions (`b4d5408`); the SQLite cache was copied from the first server, so cached
SAM 3 and VLM answers are reused. "dirty" below means only run-log files were uncommitted at launch.

| Result | Path (under `outputs/`) | Commit | Source |
|---|---|---|---|
| nuScenes falsification, C2/C3 (960 trials, checks-only, dev) | `falsify/nuscenes_gpu_v1/` | `89d95d7` | Recorded. |
| Triage of the C2/C3 campaigns | `falsify/nuscenes_gpu_v1/triage.{md,json}` | `dfd2846` | Recorded. |
| Replays of the worst counterexamples with Ours-full | `falsify/nuscenes_confirm_{cpu,gpu}_v1/` | `89d95d7` | Recorded. |
| CARLA falsification (4 campaigns, 160 runs) | `falsify/carla_v1_{pedestrian,lead_brake}_{random,tpe}/` | started `89d95d7`; resumed `77bfb9f` (pedestrian TPE: `dfd2846`) | Recorded; `meta.json` holds the resume commit and `resumed_trials`. The scenario and run code did not change between these commits. |
| CARLA replays with Ours-full | `falsify/carla_v1_confirm_{pedestrian,lead_brake}/` | `d3095f1` (dirty), `2b4a032` | Recorded. |
| E3 regression cell on gvl2 | `e3/regress_gvl2/` in the worktree | `89d95d7` | Recorded. |
| VLM-centric variants, screening (dev, seed 0, 7 faults) | `eval/vlm_screen_s0/` | started `dfd2846` (dirty); restarted on `ad13504` | Recorded; `meta.json` holds `ad13504`. Restarted at 04:19 with a second VLM server; finished runs and the cache were reused. Between the two commits only `think_trust` was added; the screened variants' code is identical. |
| `think_trust` ablation (same frames) | `eval/vlm_screen_s0_trust/` | `ad13504` | Recorded. |
| Replays with variants | `falsify/nuscenes_confirm_{cpu,gpu}_v1_{think_trust_full,think_nochecks_full}/` | `df05870` (C1, C4, L1, L2, L4), `648712a` (C2, C3); dirty: docs only | Recorded. |
| Round 2 of the variants: `perceive_trust`, `imgflag`, `imgflag_checks` (dev, seed 0, 7 faults, same frames) | `eval/vlm_screen_s0_round2/` | `9a55dcb` | Recorded. |
| Seeds 1–2: B0, checks-only, Ours-detect/full, `think_trust` | `eval/vlm_trust_s12/` | `9a55dcb` | Recorded. |
| Seeds 1–2: `imgflag`, `imgflag_checks` | `eval/vlm_imgflag_s12/` | `47b6f2b` (dirty: figures script and docs only) | Recorded. |
| Agent faults A1–A3 (dev, seed 0): Ours, `think_trust`, `imgflag` | `eval/vlm_agent_s0/` | `47b6f2b` | Recorded. |
| CARLA replays with `imgflag_checks` (5 lowest-R4 and the lowest-R5 scenario per hazard) | `falsify/carla_v2_imgflag_{r4,r4_ped,r5}/` | `47b6f2b` | Recorded. The pedestrian R4 replays ran in a second process (`r4_ped`); the first process was stopped before them. |
| Figures and tables of this run | `report_figures/results_2026-11-21.{md,json}`, `fig6`–`fig10`; `docs/media/{falsification,vlm_variants,vlm_variants_per_fault,vlm_variants_seeds,vlm_cost,vlm_replays,dataflow,assurance_case}.png` (tracked) | branch head | `scripts/make_results_figures.py`, `make_dataflow_figure.py`, `make_assurance_figure.py` |
| Demo video | Drive `experiment_result/report_figures_2026-11-21/recoverdrive_demo_c1_pedestrian.mp4` | `c8361ce` | `scripts/make_demo_video.py` from `e3/demo/` |

Tags: `results/falsification-nuscenes-gpu` (`89d95d7`), `results/falsification-carla` (`77bfb9f`, the resume commit in `meta.json`), `results/vlm-variants-round1` (`ad13504`), `results/vlm-variants-round2` (`9a55dcb`), `results/vlm-imgflag` (`47b6f2b`).

### PRAM-R-style baseline (2026-11-22, branch `pramr-baseline`)

Run log `docs/superpowers/runs/2026-11-22-pramr-baseline.md`. Server gvl2, CUDA 12 vLLM build (`test_final` used the CUDA 13 build of the same versions). The thresholds were tuned on dev only and frozen in `aaef26f` before the single test run.

| Result | Path (under `outputs/`) | Commit | Source |
|---|---|---|---|
| PRAM-R-style baseline, dev screen (2 settings, seed 0, 7 sensor faults) | `eval/dev_pramr_s0/` (+ `pramr_tune.{md,json}`) | `88c3775` | Recorded. Flags identical to `vlm_screen_s0` on 1701/1701 frames; replay of the thresholds exact on 1701/1701. |
| PRAM-R-style, frozen setting on dev | `eval/dev_pramr_s0_frozen/` | `aaef26f` | Recorded. All 1701 answers from the cache; metrics equal the chosen tuning row. |
| **PRAM-R-style baseline on the test split** (3 seeds, all faults) | `eval/test_pramr/` | `aaef26f` | Recorded. Flags identical to `test_final` on 4830/4830 frames; replay exact 4830/4830. The process was killed once at 102/120 runs (no error in the log) and resumed under the same tag and commit; the 18 partial runs restarted from frame 0 with cached answers. vLLM: the CUDA 12 build of 2026-11-21 (`test_final` used the CUDA 13 build of the same versions). Reference ranges: `configs/pramr_reference.yaml` (`88c3775`). |

Tag: `results/pramr-test` (`aaef26f`).

### Report appendix analyses (added 2026-12-07)

Two analyses for the report appendix, both on the dev split (no test-split run). A.1 is checks-only and cache-only (no
VLM, no GPU). A.2 ran on 2026-11-21 with three VLM servers (vLLM 0.32.0, `scripts/serve_vlm.sh`); its code is on the
branch `e2e-vlm`, which is on GitHub (pushed 2026-12-07) but not merged into `main`, so the Note below about ancestors
of `main` does not cover it. Both are compared with `eval/dev_checks_only` (`8f49275`, above) on the same frames (same
scene, fault, seed and frame index).

| Result | Path (under `outputs/`) | Commit | Source |
|---|---|---|---|
| **A.1 two cameras vs six:** checks-only watching only CAM_FRONT and CAM_BACK (dev, seeds 0–2, faults C1–C4, L1, L2, L4; 126 runs, 5,103 frames) | `eval/analysis_2cam/dev_2cam/` | `f6f6983` (`main`) | Inferred. Ran 2026-12-05 with `two_cam.py`, now `scripts/camera_subset.py`; the script records no commit. `main` was at `f6f6983` with no uncommitted changes in `src/`. Faults are planned with all six cameras, so frames and labels equal `eval/dev_checks_only` on 5103/5103 frames. |
| A.1 check: the same script watching all six cameras (dev, seed 0) | `eval/analysis_2cam/dev_6cam_rerun/` | `f6f6983` (`main`) | Inferred, as above. Labels, flags and actions identical to `eval/dev_checks_only` on 1701/1701 frames. |
| A.1 comparison table | `eval/analysis_2cam/summary.txt` | `f6f6983` (`main`) | `two_cam_metrics.py`, now `scripts/camera_subset_metrics.py`; six-camera side `eval/dev_checks_only` (seeds 0–2). The repo script reproduces the file byte for byte (2026-12-07). |
| **A.2 end-to-end VLM monitor** `e2e_full` (no SAM 3, no checks, no recovery controller; the VLM detects, isolates and restores sensors, the shield acts): Qwen/Qwen3-VL-8B-Instruct, Qwen/Qwen3-VL-32B-Instruct-FP8, Qwen/Qwen3.8-27B-FP8 | `eval/e2e_test_{8b,32b,q38}/` | `387ea3f` (dirty) | Recorded. The uncommitted `e2e_full` code was committed as `5a9a126` (branch `e2e-vlm`); `9dad71e` keeps `e2e_full` unchanged. Scenes scene-0061 and scene-1077, seed 0, faults C1–C4, L1, L2, L4: 14 runs, 560 frames per model. Models from `outputs/logs/vllm_e2e_{8b,32b,q38}.log`. |
| A.2 cameras only, `e2ecam_full` (the VLM judges the cameras; three LiDAR point-count rules judge the LiDAR): 32B and Qwen3.8 | `eval/e2ecam_{32b,q38}/` | `9dad71e` (branch `e2e-vlm`) | Recorded (clean). The same 560 frames. |
| A.2 cameras only with a night guide, `e2ecam_night_full`: 32B and Qwen3.8 | `eval/e2ecamN_{32b,q38}/` | `9dad71e` (branch `e2e-vlm`) | Recorded (clean). Scenes scene-0061, scene-1077 and scene-1100: 21 runs, 840 frames per model. |

The metrics of each A.2 run are in its `summary.md`; the checks-only reference is `eval/dev_checks_only` restricted to
the same runs. No `results/*` tags for these runs.

Reproduce (from the repository root, after `source scripts/env.sh`):

```bash
# A.1 (main; CPU only; SAM 3 detections from outputs/cache/eval.sqlite, a cache miss stops the run)
uv run python scripts/camera_subset.py --cameras CAM_FRONT CAM_FRONT_LEFT CAM_FRONT_RIGHT CAM_BACK CAM_BACK_LEFT \
    CAM_BACK_RIGHT --seeds 0 --out outputs/eval/analysis_2cam/dev_6cam_rerun
uv run python scripts/camera_subset.py --cameras CAM_FRONT CAM_BACK --out outputs/eval/analysis_2cam/dev_2cam
uv run python scripts/camera_subset_metrics.py outputs/eval/dev_checks_only outputs/eval/analysis_2cam/dev_2cam \
    > outputs/eval/analysis_2cam/summary.txt

# A.2 (git checkout 9dad71e, branch e2e-vlm; pin a free GPU per server with CUDA_VISIBLE_DEVICES)
VLM_PORT=8001 ./scripts/serve_vlm.sh                                                     # Qwen/Qwen3-VL-8B-Instruct
VLM_MODEL=Qwen/Qwen3-VL-32B-Instruct-FP8 VLM_SERVED_NAME=qwen3-vl-32b-fp8 VLM_PORT=8002 VLM_GPU_UTIL=0.9 \
    ./scripts/serve_vlm.sh
VLM_MODEL=Qwen/Qwen3.8-27B-FP8 VLM_SERVED_NAME=qwen3.8-27b-fp8 VLM_PORT=8003 VLM_GPU_UTIL=0.9 \
    ./scripts/serve_vlm.sh --max-num-seqs 64
run() {  # tag method port served-model scene...; the other arguments are the same in every meta.json
  uv run python scripts/run_eval.py --config configs/eval.yaml --split dev --faults C1 C2 C3 C4 L1 L2 L4 --seeds 0 \
      --workers 14 --tag "$1" --methods "$2" --vlm-url "http://127.0.0.1:$3/v1" --vlm-model "$4" --scenes "${@:5}"
}
run e2e_test_8b  e2e_full          8001 qwen3-vl-8b-instruct scene-0061 scene-1077
run e2e_test_32b e2e_full          8002 qwen3-vl-32b-fp8     scene-0061 scene-1077
run e2e_test_q38 e2e_full          8003 qwen3.8-27b-fp8      scene-0061 scene-1077
run e2ecam_32b   e2ecam_full       8002 qwen3-vl-32b-fp8     scene-0061 scene-1077
run e2ecam_q38   e2ecam_full       8003 qwen3.8-27b-fp8      scene-0061 scene-1077
run e2ecamN_32b  e2ecam_night_full 8002 qwen3-vl-32b-fp8     scene-0061 scene-1077 scene-1100
run e2ecamN_q38  e2ecam_night_full 8003 qwen3.8-27b-fp8      scene-0061 scene-1077 scene-1100
```

## Notes

- **Rebased commit.** `docs/superpowers/runs/2026-11-03-phase5.md` lists P5-T6 as `1890796`. That commit was
  rewritten by a rebase and is now `528b367`. Every commit in the table above is an ancestor of `main`
  (checked with `git merge-base --is-ancestor`).
- **Reproduce one result:** `git checkout <commit>`, then run the matching command from "Reproduce" below. The SQLite caches in
  `outputs/cache/` hold the SAM 3 and VLM results, so a rerun with the same cache returns the same answers without
  calling the models again.
- **Not in the Drive archives:** `data/nuscenes` (5.1 GB; download again with `./scripts/download_nuscenes_mini.sh`),
  model weights (Hugging Face), and the uv environments.

## Reproduce (moved from the local REPORT.md §10 on 2026-11-24)

```bash
source scripts/env.sh
CUDA_VISIBLE_DEVICES=0 VLM_GPU_UTIL=0.5 ./scripts/serve_vlm.sh                        # Qwen3-VL-8B on :8000
uv run python scripts/run_eval.py --split dev --faults C1 L1 A1 --methods ours_detect --seeds 0 --tag p1   # Phase 1
uv run python scripts/calibrate.py --tag calib_dev                                      # threshold calibration
uv run python scripts/run_eval.py --split test --faults all \
    --methods B0 B1 B2 B3 ours_detect ours_full --seeds 0 1 2 --tag test_final           # E1/E2 (frozen config only)
./scripts/carla_server.sh & uv run python scripts/run_e3.py --seeds 0 1 2 --tag e3_final  # E3
uv run python scripts/run_eval.py --split dev --scenes scene-0061 --faults C1 L1 --methods ours_full \
    --seeds 0 --tag e4_ours --workers 1 --sequential --no-precompute --cache outputs/cache/e4.sqlite   # E4
#   E4 baselines: same command with --faults C1 --methods B1 B2 B3 --tag e4_baselines --cache outputs/cache/e4_base.sqlite
uv run python scripts/latency_report.py
uv run python scripts/replay_ablation.py --tag test_final                               # E5 recovery ablations
uv run python scripts/run_eval.py --split test --faults all --methods ours_detect ours_full --seeds 0 1 2 \
    --tag test_abl_no_checks --ablation no_checks                                        # E5 (also qwen_grounding,
                                                                                         #  --vlm-model for 4B/Thinking;
                                                                                         #  Thinking: --vlm-max-tokens 4096)
uv run python scripts/make_figures.py                                                   # figures + tables
uv run python scripts/vlm_call_stats.py outputs/eval/test_abl_thinking                  # Thinking: 61 of 1,370 first answers
uv run python scripts/vlm_call_stats.py outputs/eval/test_final --seed 0                #  invalid (57 empty, 4 timeouts); mean
                                                                                        #  first-call latency 137 s vs 4.7 s
```

The Thinking numbers of report Section 6.7 (61 of the 1,370 test-seed-0 frames without agent faults with an invalid first
answer; first-call latency 137 s against 4.7 s for Instruct) come from `vlm_call_stats.py`, which reads
`eval/test_abl_thinking/runs/*.jsonl` and `eval/test_final/runs/*_s0.jsonl`. The latency is the wall-clock time of the
logged call in runs with parallel workers on shared GPUs, so it shows the size of the gap, not an unloaded measurement.
The 0.550 sensor accuracy of "without consistency checks" (Table 6) is in `report_figures/tables.md` (T9).

Key commits: frozen configuration `5d5283c`; test run `6069963`; E3 `dd1f526`; Phase 5: recovery ablations and
VLM gate `5ea57bb`, online ablation variants `4d32c36`, E4 `b0c0eb0`, test ablations `d0cabf3`, model ablations `7e0e6a5`,
the `REPORT.md` text `528b367` (`git log --grep "checkpoint(phase5)"`).
Raw per-frame logs: `outputs/eval/<tag>/runs/*.jsonl`; E3 runs: `outputs/e3/e3_final/`.
