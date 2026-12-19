"""Pure-V3 NFE Solver Pareto & Batch-Inference Timing Audit (Zero Retraining).

Evaluates ONLY current V3 VibraFM (SF-DiT) checkpoints under identical hardware
(NVIDIA H100 80GB HBM3), bfloat16 autocast precision, batch size (256), test splits,
warmup, and CUDA-synced timing across:
  - direct_1step: native t=0 single-step endpoint prediction (`model.predict`)
  - euler_1, euler_2, euler_4, euler_8, euler_16: uniform Euler ODE integration of the
    same checkpoint's learned conditional velocity field (`model.forward_velocity`) over t in [0, 1].

Supports `--bench` to run one benchmark per 1xH100 shard (ensuring every solver point
for a benchmark comes from the exact same GPU run), then merge into
`analysis/V3_NFE_PARETO_AUDIT.json`.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

V3_CAMP = Path(__file__).resolve().parent.parent
V2_CAMP = V3_CAMP.parent / "vibratrans_v2_experimental_20261210"
sys.path.insert(0, str(V3_CAMP / "code"))
sys.path.insert(0, str(V2_CAMP / "code"))

from metrics_v2 import norm01_np, per_sample_spectral_metrics, summarize_metrics
from retrieve_v3 import load_v3_checkpoint
from train_v2 import load_dataset_spec


@torch.no_grad()
def run_benchmark(bench_name: str, device: str = "cuda", batch_size: int = 256):
    t_all = time.time()
    if device == "cuda":
        torch.backends.cudnn.enabled = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" and torch.cuda.is_available() else "cpu"
    print(f"=== Pure-V3 NFE Audit [{bench_name}] | device={device} ({gpu_name}) | bs={batch_size} ===", flush=True)

    if bench_name.startswith("vibench"):
        spec = load_dataset_spec("vibench_full")
        te = np.load(spec["split_file"])["test"]
        X = norm01_np(np.load(spec["data_dir"] / "ir.npy", mmap_mode="r")[te])
        Y = norm01_np(np.load(spec["data_dir"] / "raman.npy", mmap_mode="r")[te])
        ds_name, tmode = "vibench_full", 2
        ckpt_p = V3_CAMP / ("runs/vt3_vb_bidir_s0/best.pt" if "bidir" in bench_name else "runs/vt3_vb_phys_ir_s0/best.pt")
    elif bench_name == "qm9s_ir2ra_dir":
        spec = load_dataset_spec("qm9s")
        te = np.load(spec["split_file"])["test"]
        X = norm01_np(np.load(spec["data_dir"] / "ir.npy", mmap_mode="r")[te])
        Y = norm01_np(np.load(spec["data_dir"] / "raman.npy", mmap_mode="r")[te])
        ds_name, tmode = "qm9s", 2
        ckpt_p = V3_CAMP / "runs/vt3_qm9s_phys_ir_s0/best.pt"
    else:
        raise ValueError(f"Unknown bench_name: {bench_name}")

    model, _ = load_v3_checkpoint(str(ckpt_p), device)
    model.eval()
    n_params = int(sum(p.numel() for p in model.parameters()))
    print(f"--- ckpt={ckpt_p.relative_to(V3_CAMP)} | params={n_params:,} | n={len(X)} ---", flush=True)

    # Warmup both predict and velocity paths
    xw = torch.from_numpy(X[:batch_size]).to(device)
    dom_w = torch.zeros(len(xw), dtype=torch.long, device=device)
    t_w = torch.zeros(len(xw), dtype=torch.float32, device=device)
    for _ in range(3):
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
            _ = model.predict(xw, target_mode=tmode, domain_id=dom_w, clamp_output=True)
            _ = model.forward_velocity(xw, t_w, xw, target_mode=tmode, domain_id=dom_w)
    if device == "cuda":
        torch.cuda.synchronize()

    entry = {
        "meta": {
            "model_version": "VibraFM_V3_SFDiT",
            "gpu_name": gpu_name,
            "precision": "bfloat16_autocast",
            "batch_size": batch_size,
            "runtime_mode": "cudnn_tf32_off",
            "timing_definition": "mean per-spectrum time during batched inference (total wall-clock seconds / n_test, bs=256)",
        },
        "bench_name": bench_name,
        "checkpoint": str(ckpt_p.relative_to(V3_CAMP)),
        "dataset": ds_name,
        "n_test": int(len(X)),
        "params": n_params,
        "target_mode": int(tmode),
        "solvers": {},
    }

    def eval_solver(solver_name: str, nfe: int, fn):
        preds = []
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for st in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[st : st + batch_size]).to(device)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
                pb = fn(xb)
            preds.append(pb.float().clamp(0.0, 1.0).cpu().numpy())
        if device == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        p = np.concatenate(preds, axis=0)
        m = summarize_metrics(per_sample_spectral_metrics(p, Y), p, Y)
        m["nfe"] = int(nfe)
        m["seconds"] = float(dt)
        m["spectra_per_sec"] = float(len(X) / dt)
        m["ms_per_spectrum"] = float(dt / len(X) * 1000.0)
        entry["solvers"][solver_name] = m
        print(
            f"  [{solver_name:12s} NFE={nfe:2d}] R2={m['r2']:.4f} peakR2={m['peak_region_r2']:.4f} "
            f"MAE={m['mae']:.5f} | {m['spectra_per_sec']:,.1f} spec/s ({m['ms_per_spectrum']:.4f} ms/spec)",
            flush=True,
        )

    eval_solver(
        "direct_1step",
        1,
        lambda xb: model.predict(
            xb,
            target_mode=tmode,
            domain_id=torch.zeros(len(xb), dtype=torch.long, device=device),
            clamp_output=True,
        ),
    )

    for steps in [1, 2, 4, 8, 16]:
        def make_euler(K):
            def run(xb):
                x = xb
                dt = 1.0 / K
                dom = torch.zeros(len(xb), dtype=torch.long, device=device)
                for k in range(K):
                    tk = torch.full((len(xb),), k * dt, device=device, dtype=torch.float32)
                    vel, _ = model.forward_velocity(x, tk, xb, target_mode=tmode, domain_id=dom)
                    x = x + dt * vel.float()
                return x
            return run
        eval_solver(f"euler_{steps}", steps, make_euler(steps))

    ms_1 = entry["solvers"]["direct_1step"]["ms_per_spectrum"]
    ms_16 = entry["solvers"]["euler_16"]["ms_per_spectrum"]
    entry["speedup_euler16_over_direct1step"] = float(ms_16 / ms_1)
    entry["total_seconds"] = float(time.time() - t_all)
    out_p = V3_CAMP / f"analysis/V3_NFE_SHARD_{bench_name}.json"
    out_p.write_text(json.dumps(entry, indent=2))
    print(f"[DONE] {bench_name} speedup={entry['speedup_euler16_over_direct1step']:.2f}x | saved {out_p} in {entry['total_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True, choices=["vibench_ir2ra_dir", "vibench_ir2ra_bidir", "qm9s_ir2ra_dir"])
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()
    run_benchmark(args.bench, "cuda" if torch.cuda.is_available() else "cpu", batch_size=args.batch_size)
