"""Train fair parameter-matched Public SOTA baselines (Spectral FNO-1D + PhysAug & 1D U-Net + PhysAug)
on 3,501-bin QM9S, QM9S Unseen Bemis-Murcko Scaffolds, and 3,500-bin QMe14S under the exact same
PhysAug + composite_spectral_loss_v3 + 100-epoch protocol as VibraFM (SF-DiT).
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

V3_CODE = Path(__file__).resolve().parent
V3_CAMP = V3_CODE.parent
ROOT = V3_CAMP.parent.parent
V2_CAMP = ROOT / "campaigns/vibratrans_v2_experimental_20261210"
sys.path.insert(0, str(V3_CODE))
sys.path.insert(0, str(V2_CAMP / "code"))

from baselines_extra import SpectralFNO1D, SpectralUNet1D
from metrics_v2 import norm01_np, per_sample_spectral_metrics, summarize_metrics
from model_v3 import composite_spectral_loss_v3, count_parameters
from physics_aug import apply_phys_aug_gpu
from train_v2 import PairedSpectralDataset, configure_runtime, load_dataset_spec, update_ema


def build_qm_baseline(arch: str, length: int, device: str):
    if arch == "fno1d_phys":
        return SpectralFNO1D(length, length, width=192, modes=36, depth=8, dropout=0.05).to(device)
    if arch == "unet1d_phys":
        return SpectralUNet1D(length, length, base_c=128, dropout=0.0).to(device)
    raise ValueError(f"Unsupported arch: {arch}")


@torch.no_grad()
def predict_plain(model, arr: np.ndarray, device: str, batch_size: int = 192) -> np.ndarray:
    model.eval()
    preds = []
    for st in range(0, len(arr), batch_size):
        xb = torch.from_numpy(arr[st:st + batch_size]).to(device, non_blocking=True)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
            p = model(xb)
        preds.append(p.float().clamp(0.0, 1.0).cpu().numpy())
    return np.concatenate(preds, axis=0)


def run_one(dataset: str, arch: str, source: str, seed: int, epochs: int, batch_size: int, device: str):
    out_dir = V3_CAMP / "runs" / f"pub_{arch}_{dataset}_{source}_s{seed}"
    sum_path = out_dir / "summary.json"
    if sum_path.exists():
        print(f"[SKIP] Already completed: {sum_path}", flush=True)
        return json.loads(sum_path.read_text())

    out_dir.mkdir(parents=True, exist_ok=True)
    configure_runtime()
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)

    spec = load_dataset_spec(dataset)
    length = int(spec["length"])
    ep_tot = epochs if epochs is not None else int(spec["epochs"])
    bs = batch_size if batch_size is not None else int(spec["batch_size"])

    target = "raman" if source == "ir" else "ir"
    src_raw = np.load(spec["data_dir"] / f"{source}.npy", mmap_mode="r")
    tgt_raw = np.load(spec["data_dir"] / f"{target}.npy", mmap_mode="r")
    parts = np.load(spec["split_file"])
    tr_idx, va_idx, te_idx = parts["train"], parts["val"], parts["test"]

    train_ds = PairedSpectralDataset(src_raw, tgt_raw, tr_idx)
    val_src, val_tgt = norm01_np(src_raw[va_idx]), norm01_np(tgt_raw[va_idx])
    test_src, test_tgt = norm01_np(src_raw[te_idx]), norm01_np(tgt_raw[te_idx])
    loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=4, pin_memory=(device == "cuda"), drop_last=True)

    model = build_qm_baseline(arch, length, device)
    n_params, _ = count_parameters(model)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    lr = 3e-4
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ep_tot, eta_min=lr * 0.05)

    l1_f = 0.60 if source == "ir" else 0.65
    best_r2, best_ep, best_kind, best_st = -1e9, 0, "ema", None
    t0 = time.time()
    print(f"[START] {arch} | {dataset} ({length} bins) {source}->{target} s={seed} | params={n_params/1e6:.2f}M | ep={ep_tot} bs={bs}", flush=True)

    for ep in range(1, ep_tot + 1):
        model.train()
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            half = len(xb) // 2
            xb_in = xb.clone()
            xb_in[half:] = apply_phys_aug_gpu(xb[half:], modality=source, strength=1.0)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
                p = model(xb_in)
                loss = composite_spectral_loss_v3(
                    p, yb, l1_frac=l1_f, r2_weight=0.005, shape_weight=0.02,
                    corr_weight=0.02, ms_weight=0.04, fft_weight=0.025,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            update_ema(ema, model, 0.999)
        sched.step()

        if ep % 10 == 0 or ep == ep_tot:
            for kind, me in (("raw", model), ("ema", ema)):
                vp = predict_plain(me, val_src, device, batch_size=bs)
                vr2 = summarize_metrics(per_sample_spectral_metrics(vp, val_tgt), vp, val_tgt)["r2"]
                if vr2 > best_r2:
                    best_r2 = vr2
                    best_ep = ep
                    best_kind = kind
                    best_st = {k: v.detach().cpu().clone() for k, v in me.state_dict().items()}
            print(f"  [{arch} {dataset} {source} s={seed}] ep={ep:3d}/{ep_tot} best_val_R2={best_r2:.4f} ({best_kind}@{best_ep}) elapsed={time.time()-t0:.0f}s", flush=True)

    model.load_state_dict({k: v.to(device) for k, v in best_st.items()})
    model.eval()
    tp = predict_plain(model, test_src, device, batch_size=bs)
    ts = summarize_metrics(per_sample_spectral_metrics(tp, test_tgt), tp, test_tgt)
    np.save(out_dir / "test_predictions.npy", tp.astype(np.float32))
    torch.save(best_st, out_dir / "best.pt")

    summary = {
        "arch": arch,
        "dataset": dataset,
        "source": source,
        "target": target,
        "seed": seed,
        "length": length,
        "epochs": ep_tot,
        "batch_size": bs,
        "params": int(n_params),
        "best_selection": {"epoch": best_ep, "kind": best_kind, "val_r2": float(best_r2)},
        "test": ts,
        "total_seconds": float(time.time() - t0),
    }
    sum_path.write_text(json.dumps(summary, indent=2))
    print(f"[DONE] {arch} {dataset} {source} s={seed} | TEST R2={ts['r2']:.4f} peakR2={ts['peak_region_r2']:.4f} MAE={ts['mae']*1e3:.3f}e-3 r={ts['pearson']:.4f} ({summary['total_seconds']:.0f}s)", flush=True)
    del model, ema
    if device == "cuda":
        torch.cuda.empty_cache()
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=["qm9s", "qm9s_scaffold", "qme14s"])
    p.add_argument("--arch", required=True, choices=["fno1d_phys", "unet1d_phys"])
    p.add_argument("--source", required=True, choices=["ir", "raman"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=192)
    p.add_argument("--smoke-test", action="store_true")
    args = p.parse_args()

    if args.smoke_test:
        for L in (3501, 3500):
            for arch in ("fno1d_phys", "unet1d_phys"):
                m = build_qm_baseline(arch, L, "cpu")
                n_p, _ = count_parameters(m)
                x = torch.randn(2, L)
                y = m(x)
                assert y.shape == (2, L), f"Bad shape {y.shape}"
                print(f"[SMOKE OK] {arch} L={L} params={n_p/1e6:.2f}M out={tuple(y.shape)}")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    for s in args.seeds:
        run_one(args.dataset, args.arch, args.source, s, args.epochs, args.batch_size, device)


if __name__ == "__main__":
    main()
