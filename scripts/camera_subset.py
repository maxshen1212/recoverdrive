"""Does the nuScenes monitor need all six cameras? Re-run the checks-only monitor (no VLM, no GPU) on the dev split
with the same fault episodes, once watching all six cameras and once watching only CAM_FRONT and CAM_BACK.

Faults are planned with all six cameras (so the episodes are identical); only the cameras the monitor checks change.
SAM 3 detections come from the existing cache (cache-only: a miss stops the run). Report appendix A.1; compare the
runs with scripts/camera_subset_metrics.py:

    uv run python scripts/camera_subset.py --cameras CAM_FRONT CAM_FRONT_LEFT CAM_FRONT_RIGHT CAM_BACK \
        CAM_BACK_LEFT CAM_BACK_RIGHT --seeds 0 --out outputs/eval/analysis_2cam/dev_6cam_rerun
    uv run python scripts/camera_subset.py --cameras CAM_FRONT CAM_BACK --out outputs/eval/analysis_2cam/dev_2cam
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from recoverdrive.adapters.nuscenes import NuScenesAdapter
from recoverdrive.cache import KVCache
from recoverdrive.detectors.sam3 import CachedDetector
from recoverdrive.faults import plan_faults
from recoverdrive.runner import EvalEnv, RunSpec, run_one, run_rng

REPO = Path(__file__).resolve().parents[1]
SENSOR_FAULTS = ["C1", "C2", "C3", "C4", "L1", "L2", "L4"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--cameras", nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", default="dev")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()

    cfg = yaml.safe_load((REPO / "configs/eval.yaml").read_text())
    all_cams = list(cfg["data"]["cameras"])
    scenes = yaml.safe_load((REPO / "configs/splits.yaml").read_text())[args.split]
    mon_cfg = copy.deepcopy(cfg)
    mon_cfg["data"]["cameras"] = args.cameras
    adapter = NuScenesAdapter(os.environ.get("NUSCENES_ROOT", str(REPO / "data/nuscenes")), cfg["data"]["version"],
                              all_cams, cfg["categories"])
    s = cfg["sam3"]
    detector = CachedDetector(KVCache(str(REPO / cfg["cache"])), s["prompts"], s["score_threshold"], s["model_id"],
                              allow_miss=False)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "meta.json").write_text(json.dumps({"monitored_cameras": args.cameras, "fault_cameras": all_cams,
                                                    "split": args.split, "seeds": args.seeds,
                                                    "faults": SENSOR_FAULTS}, indent=2))
    env = EvalEnv(mon_cfg, adapter, detector, None, args.out, ["checks_only"])
    specs = [RunSpec(args.split, sc, f, seed) for seed in args.seeds for f in SENSOR_FAULTS for sc in scenes]

    def one(spec):
        n = len(adapter.scene_sample_tokens(spec.scene))
        plan = plan_faults(spec.fault_id, n, run_rng(spec), cfg["faults"], all_cams)  # same episodes as the 6-cam run
        return run_one(spec, env, plan=plan)

    with ThreadPoolExecutor(args.workers) as pool:
        res = list(pool.map(one, specs))
    print(f"runs {len(res)}, frames {sum(r['frames'] for r in res)}, errors {sum(r['errors'] for r in res)}")


if __name__ == "__main__":
    main()
