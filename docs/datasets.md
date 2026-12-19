# Datasets and Split Provenance

All seven underlying spectral collections are publicly available through their original releases and audited for molecular-identity zero overlap using canonical RDKit SMILES and InChIKey connectivity.

| Dataset | Domain / Type | Resolution & Span | Partition (`train / val / [cal] / test`) | Total | Weight Lineage |
| :--- | :--- | :--- | :--- | ---: | :--- |
| **ViBench-Full** | Calculated DFT IR & Raman | 1,024 bins ($400\text{--}4{,}000\text{ cm}^{-1}$) | `64,582 / 8,863 / 4,658 / 13,846` | 91,949 | Core pretrained backbone ($22.41\text{M}$) |
| **QM9S** | Calculated DFT CHONF | 3,501 bins ($500\text{--}4{,}000\text{ cm}^{-1}$) | `90,762 / 19,513 / 19,459` | 129,734 | Native-grid Spectral-Fourier ($22.61\text{M}$) |
| **QM9S-Scaffold** | Zero-overlap Bemis–Murcko | 3,501 bins ($500\text{--}4{,}000\text{ cm}^{-1}$) | `92,523 / 10,812 / 19,038` | 122,373 | Native-grid Spectral-Fourier ($22.61\text{M}$) |
| **QMe14S** | Calculated DFT (14 elements) | 3,500 bins ($500\text{--}3{,}999\text{ cm}^{-1}$) | `128,804 / 27,627 / 27,693` | 184,124 | Native-grid Spectral-Fourier ($22.61\text{M}$) |
| **NIST-ExpIR** | Real FT-IR $\to$ Calculated Raman | 1,024 bins | `246` val / `481` zero-shot unseen test | 2,490 | Transferred from ViBench-Full backbone |
| **SDBS-Strict** | Paired Real FT-IR & Real Raman | 1,024 bins | `89 / 35 / 54` (+ 5-fold CV `178`) | 178 | Transferred + 2.2% `SpecAdapt` ($0.50\text{M}$) |
| **RRUFF-Processed** | Real Inorganic Minerals | Raman 226 bins ($150\text{--}1{,}500$) / IR 600 bins ($402\text{--}3{,}996$) | Spec. `322/68/73`, Species `342/52/69` | 463 | Native asymmetric Cross-Grid Spectral-Fourier ($7.83\text{M}$) |
| **OpenSpecy** | Multi-lab Industrial Polymers | 1,024 bins (9 classes) | 5-fold stratified CV (`1,311` FTIR / `267` Raman) | 1,578 | Frozen ViBench-Full backbone + linear probe |

## Evaluation Metrics

All spectra are independently min–max normalized to $[0, 1]$ per sample. For **peak-region $R^2$**, we retain wavenumber bins with normalized target intensity $y \ge 0.05$, compute $1 - \mathrm{RSS}_{\mathrm{pooled}} / \mathrm{TSS}_{\mathrm{pooled}}$ centring each target spectrum on its mean over retained bins, and exclude spectra with fewer than two retained bins or $\mathrm{TSS} \le 10^{-12}$ (see `src/vibrafm/metrics.py`).
