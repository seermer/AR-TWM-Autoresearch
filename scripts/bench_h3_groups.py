"""Time MiniMax H3 with the GPUs split into groups, through the same bridge and settings as rollout_h3.

    .envs/autoresearcher/bin/python scripts/bench_h3_groups.py --config configs/h100.yaml

Renders the same clips once per group size in --sizes (default 8, then 2: one 8-GPU group, then four 2-GPU
groups at once), and prints load time, seconds per clip, and clips per hour for each. About 20-25 min on
8 x H100 with the defaults. Run it on an otherwise idle machine; results go to runs/bench-h3-<time>/."""
from __future__ import annotations

import argparse
import json
import subprocess
import threading
import time
from pathlib import Path

from ar_kernel.config import KernelConfig
from ar_kernel.subproc import run_in_env
from ar_kernel.tools.h3 import H3_BRIDGE, build_prompt, clip_frames, turn_starts
from ar_kernel.tools.rollouts import SIZE, checked_repo

SCENES = ["Live-action, a quiet forest trail at midday, tall pines and soft dappled light.",
          "Live-action, a city sidewalk on an overcast morning, parked cars and shop fronts.",
          "Live-action, a sandy beach at low tide, driftwood and gentle waves, warm light.",
          "Live-action, a stone courtyard of an old castle at dusk, torches on the walls."]
ANIMALS = ["A red fox", "A brown dog", "A grey cat", "A roe deer"]


def item(i: int) -> dict:
    return {"index": i, "seed": i, "scene_prompt": SCENES[i % 4], "character_prompt": "",
            "turns": [{"action": "W", "perspective": "first_person"},
                      {"action": "W", "perspective": "first_person",
                       "event": f"{ANIMALS[i % 4]} walks into view from the left."},
                      {"action": "stop", "perspective": "first_person"}]}


def gpu_sampler(stop: threading.Event, peak: dict) -> None:
    while not stop.is_set():
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout
        for line in out.strip().splitlines():
            g, mib = (int(x) for x in line.split(","))
            peak[g] = max(peak.get(g, 0), mib)
        stop.wait(5)


def run_layout(cfg: KernelConfig, root: Path, gpus: list[int], size: int, clips: int) -> dict:
    block = cfg.get("generators.h3")
    groups = [gpus[k:k + size] for k in range(0, len(gpus), size)]
    config = json.loads((cfg.repo_root / block["config"]).read_text())
    config["adaln_cache_dir"] = str(cfg.repo_root / config["adaln_cache_dir"])
    config["attn_type"] = block["attn_type"]
    config["parallel"]["seq_p_size"] = size
    frames = clip_frames(None, *block["frames"])
    works, threads, codes = [], [], {}
    for g, group in enumerate(groups):
        work = root / f"size{size}" / f"group{g}"
        (work / "out").mkdir(parents=True)
        mine = [item(i) for i in range(g, clips, len(groups))]
        requests = {str(it["index"]): {"prompt": build_prompt(it, turn_starts(frames, len(it["turns"]))),
                                       "frames": frames} for it in mine}
        (work / "requests.json").write_text(json.dumps(requests))
        (work / "lightx2v.json").write_text(json.dumps(config))
        job = {"tool": "rollout_h3", "items": mine, "gpus": group, "work": str(work), "out": str(work / "out"),
               "paths": {"weights": str(cfg.repo_root / block["weights"]), "requests": str(work / "requests.json"),
                         "config": str(work / "lightx2v.json"), "size": [SIZE[1], SIZE[0]]}}
        (work / "job.json").write_text(json.dumps(job))
        env = {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "DTYPE": "BF16",
               "TOKENIZERS_PARALLELISM": "false", "HF_HUB_OFFLINE": "1",
               "CUDA_VISIBLE_DEVICES": ",".join(map(str, group)), "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}

        def launch(g=g, work=work, env=env):
            codes[g] = run_in_env(block["env"], ["python", str(H3_BRIDGE), "--job", str(work / "job.json")],
                                  cwd=work, extra_env=env, log_path=work / "bridge.log").returncode
        works.append(work)
        threads.append(threading.Thread(target=launch))
    peak, stop = {}, threading.Event()
    sampler = threading.Thread(target=gpu_sampler, args=(stop, peak), daemon=True)
    sampler.start()
    started = time.time()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    stop.set()
    wall = time.time() - started
    loads, per_clip, ends, failed = [], [], [], []
    for g, work in enumerate(works):
        msgs = [json.loads(line) for line in (work / "messages.jsonl").read_text().splitlines()] \
            if (work / "messages.jsonl").exists() else []
        loads += [m["info"]["load_s"] for m in msgs if m["type"] == "ready"]
        done = [m for m in msgs if m["type"] == "item"]
        failed += [f"group {g} item {m['index']}: {m['error']}" for m in done if not m["ok"]]
        ok = [m for m in done if m["ok"]]
        per_clip += [m["info"]["seconds"] for m in ok[1:]]          # each group's first clip may warm up
        ends += [m["ended"] for m in ok]
        if codes.get(g):
            failed.append(f"group {g} exited {codes[g]}: see {work / 'bridge.log'} and {work / 'logs'}")
    rendered = len(ends)
    s = sum(per_clip) / len(per_clip) if per_clip else None
    return {"gpus_per_group": size, "groups": len(groups), "clips": rendered, "wall_s": round(wall),
            "load_s": max(loads) if loads else None, "s_per_clip_per_group": round(s, 1) if s else None,
            "clips_per_hour": round(len(groups) * 3600 / s, 1) if s else None,
            "peak_gpu_mib": max(peak.values()) if peak else None, "failed": failed}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", default=[], metavar="FILE", help="kernel.yaml overlays, as for `ar run`")
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--sizes", type=int, nargs="+", default=[8, 2], help="GPUs per group, one layout each")
    ap.add_argument("--clips", type=int, default=8, help="clips per layout, spread over its groups")
    args = ap.parse_args()
    cfg = KernelConfig.load(overlays=args.config)
    checked_repo(cfg, "generators.h3", "LightX2V")
    gpus = [int(g) for g in args.gpus.split(",")]
    root = cfg.repo_root / "runs" / f"bench-h3-{time.strftime('%Y%m%d-%H%M%S')}"
    rows = []
    for size in args.sizes:
        if len(gpus) % size:
            raise SystemExit(f"{len(gpus)} GPUs do not split into groups of {size}")
        print(f"rendering {args.clips} clips with {len(gpus) // size} group(s) of {size} GPUs ...", flush=True)
        rows.append(run_layout(cfg, root, gpus, size, args.clips))
        print(json.dumps(rows[-1]), flush=True)
    (root / "summary.json").write_text(json.dumps(rows, indent=1))
    print(f"\n{'GPUs/group':>10} {'groups':>6} {'clips':>5} {'load s':>7} {'s/clip':>7} {'clips/h':>8} {'peak MiB':>9}")
    for r in rows:
        print(f"{r['gpus_per_group']:>10} {r['groups']:>6} {r['clips']:>5} {r['load_s'] or '-':>7} "
              f"{r['s_per_clip_per_group'] or '-':>7} {r['clips_per_hour'] or '-':>8} {r['peak_gpu_mib'] or '-':>9}")
        for f in r["failed"]:
            print("   FAILED", f)
    print(f"\nsummary: {root / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
