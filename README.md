# VibraFM

**A Physics-Guided Spectral-Fourier Model for Sim-to-Real Vibrational Spectroscopy and Reliable Cross-Modal Inference**

[![CI](https://github.com/jiaqingxie/VibraFM/actions/workflows/ci.yml/badge.svg)](https://github.com/jiaqingxie/VibraFM/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**VibraFM** ($22.41\text{M}$ parameters) is a compact, physics-guided Spectral-Fourier Transformer for cross-modal infrared (IR) and Raman vibrational spectroscopy. It combines continuous physical-wavenumber rotary attention ($\tilde{\nu}$-RoPE), a parallel full-precision 1D Spectral-Fourier operator under low-rank shared `adaLN-Zero` conditioning, an asymmetric Cross-Grid Physical Wavenumber Decoder, differentiable forward spectrometer augmentation (`PhysAug`), lightweight Beer–Lambert/LoRA laboratory adaptation (`SpecAdapt`, $2.2\%$ parameters), label-free test-time physics ensembling (`TTPE`), target-manifold fixed-point uncertainty ($u_{\mathrm{FP}}$) with distribution-free split-conformal calibration, and confidence-gated dual-view molecular retrieval.

[![VibraFM Overview](figures/Figure1.png)](figures/Figure1.pdf)

---

## Install and Run in Minutes (CPU-Safe)

Python 3.10+ and PyTorch 2.4+ are required. The core package depends only on PyTorch, NumPy, and SciPy.

```bash
git clone https://github.com/jiaqingxie/VibraFM.git
cd VibraFM
python -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
pytest -q
vibrafm demo --output-dir outputs/synthetic-demo
```

The offline `vibrafm demo` command verifies `VibraFM` single-step prediction, `PhysAug` forward spectrometer simulation, asymmetric Cross-Grid decoding, target-manifold fixed-point uncertainty ($u_{\mathrm{FP}}$), spectrum-level split-conformal MAE calibration, wavenumber-resolved pointwise envelopes, and `peak_region_r2` ($y \ge 0.05$) on synthetic spectra in a few seconds on CPU.

---

## Key Paper Results & Weight Lineage

The core pretrained `VibraFM` checkpoint ($22.41\text{M}$) is trained on **64,582 ViBench-Full DFT pairs** ($1{,}024$ bins) and transferred across zero-shot real FT-IR translation (`NIST-481` + label-free `TTPE`), paired experimental organic adaptation (`SDBS-Strict`, $2.2\%$ `SpecAdapt`), frozen-representation linear probing (`OpenSpecy` polymers, `NIST`/`SDBS` physicochemical descriptors), and closed-loop molecular retrieval. High-resolution `QM9S` ($3{,}501$ bins), `QMe14S` ($3{,}500$ bins), and asymmetric mineral `RRUFF` ($7.83\text{M}$) train the identical Spectral-Fourier architecture natively on their physical grids.

| Domain / Benchmark | Regime | VibraFM Result | Key Comparison / Note |
| :--- | :--- | :--- | :--- |
| **ViBench-Full** ($n=13{,}846$) | IR $\to$ Raman / Raman $\to$ IR | **0.837 / 0.758** (Ens **0.859 / 0.788**) | #1 across 7 parameter-matched $+\text{PhysAug}$ paradigms |
| **Bidir-VibraFM** ($22.4\text{M}$ total) | Single unified checkpoint (both dirs) | **0.840 / 0.751** | Matches directional models at $-50\%$ total parameters |
| **QM9S / QMe14S** ($3{,}501$ / $3{,}500$ bins) | IR $\to$ Ra / Ra $\to$ IR (4-seed Ens) | **0.967 / 0.909** and **0.911 / 0.859** | Unseen Bemis–Murcko scaffolds: **0.954 / 0.838** |
| **NIST-481** (Real FT-IR $\to$ DFT Raman) | Zero-shot + label-free `TTPE` (19 views) | **$R^2 = +0.300$** ($r = 0.573$) | Rescues clean-DFT collapse ($R^2 = -2.69$ to $-0.63$) |
| **SDBS-Strict** (Paired Real IR & Real Raman) | $2.2\%$ `SpecAdapt` ($0.50\text{M}$) | **0.415** (2-model) / **0.414–0.435** (4-model, $r=0.71\text{--}0.72$) | Matches 2-seed $100\%$-FT PatchTST ($0.416$, $21.4\text{M}$); CV-178 **0.446** ($r=0.729$) |
| **RRUFF Minerals** (Asymmetric grids) | Cross-Grid Spectral-Fourier (4-task mean) | **0.409** (Unseen Ra$\to$IR **+0.535**) | SpectroGen-RRUFF ($n=319$): $r = \mathbf{0.856}$ |
| **OpenSpecy Polymers** (9 classes) | Frozen-representation 5-fold linear probe | **91.0%** FTIR / **89.3%** Raman F1 | Zero backbone fine-tuning (Raw: $88.2\%$ / $82.3\%$) |
| **Conformal Calibration** ($95\%$ nominal) | Single-model $u_{\mathrm{FP}}$ (3) / 4-seed $\sigma_{\mathrm{ens}}$ (9) | **$94.8\%\text{--}97.3\%$** spectrum MAE cov. | Single-model $u_{\mathrm{FP}}$ lifts error $\rho$ **$2.6\text{--}3.1\times$** over input cycle |
| **Closed-Loop Retrieval** (`ViBench-8085`) | IR-only / Raman-only (Gated Dual, $75.0\text{M}$) | **76.9% / 73.2%** Top-1 (+4.1 pp Raman) | Beats matched `Vib2Mol+` ($82.8\text{M}$: $70.5\%/67.5\%$); NIST-481 iso Top-1 **74.0%** |

---

## Manuscript Figures

All six main figures and three supplementary figures (PDF + PNG) together with SHA256 checksums are included in [`figures/`](figures/).

| Figure | Preview | Description |
| :--- | :--- | :--- |
| **Figure 1** | [`Figure1.pdf`](figures/Figure1.pdf) | VibraFM pretraining, parallel Spectral-Fourier block, Cross-Grid decoding, and 8-benchmark overview |
| **Figure 2** | [`Figure2.pdf`](figures/Figure2.pdf) | Calculated benchmarks, chemical generalization, ablations, scaling, and compute efficiency |
| **Figure 3** | [`Figure3.pdf`](figures/Figure3.pdf) | Dual-branch division of labor, causal band-masking perturbations, and descriptor probing |
| **Figure 4** | [`Figure4.pdf`](figures/Figure4.pdf) | Sim-to-real transfer across NIST-481, SDBS-Strict, asymmetric RRUFF minerals, and OpenSpecy |
| **Figure 5** | [`Figure5.pdf`](figures/Figure5.pdf) | Closed-loop confidence-gated dual-view retrieval and OOD negative-transfer suppression |
| **Figure 6** | [`Figure6.pdf`](figures/Figure6.pdf) | Fixed-point idempotence ($u_{\mathrm{FP}}$), split-conformal calibration, conformal bound sharpness, and `Bidir-VibraFM` deployment |

<details>
<summary><b>Click to preview Figures 2–6</b></summary>

![Figure 2](figures/Figure2.png)
![Figure 3](figures/Figure3.png)
![Figure 4](figures/Figure4.png)
![Figure 5](figures/Figure5.png)
![Figure 6](figures/Figure6.png)

</details>

---

## Repository Layout

```text
src/vibrafm/          Core VibraFM (Spectral-Fourier Transformer), PhysAug, metrics (y >= 0.05 peak R²), u_FP & conformal calibration, CLI
scripts/              Full training, bidirectional, ablation, baseline, retrieval, and NFE evaluation scripts
scripts/figures/      Reproducible plotting scripts for Figures 1–6 and Supplementary Figures S1–S3
figures/              Final publication PDFs, PNGs, and SHA256 manifest
results/              Audited numerical JSON source data for all main and supplementary tables
docs/                 Dataset split provenance (docs/datasets.md) and reproduction guide (docs/reproduction.md)
tests/                CPU unit test suite covering architecture, PhysAug, metrics, u_FP, conformal calibration, and CLI
```

The class alias `VibraTransV3 = VibraFM` is preserved in `vibrafm.model` for direct checkpoint compatibility. Earlier public releases are preserved under git tags [`archive/vibratrans-20261027`](https://github.com/jiaqingxie/VibraFM/tree/archive/vibratrans-20261027) and [`archive/vibradit-20261021`](https://github.com/jiaqingxie/VibraFM/tree/archive/vibradit-20261021).

---

## Citation

```bibtex
@article{xie2026vibrafm,
  title={VibraFM: A Physics-Guided Spectral-Fourier Model for Sim-to-Real Vibrational Spectroscopy and Reliable Cross-Modal Inference},
  author={Xie, Jiaqing and Yang, Zhuo and Gao, Ben and Shen, Shuaike and Fu, Tianfan and Li, Yuqiang},
  year={2026},
  url={https://github.com/jiaqingxie/VibraFM}
}
```
