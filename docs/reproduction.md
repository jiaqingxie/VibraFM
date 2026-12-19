# Reproduction Guide

## 1. Environment Setup

```bash
git clone https://github.com/jiaqingxie/VibraFM.git
cd VibraFM
python -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128  # or /cpu for CPU verification
pip install -e ".[analysis,dev]"
```

## 2. Offline CPU Verification (< 15 seconds)

```bash
pytest -q
vibrafm demo --output-dir outputs/synthetic-demo
```

## 3. Core Training and Benchmark Scripts (`scripts/`)

All experiment scripts reside in `scripts/` and match the exact hyperparameters reported in the manuscript Methods:

- **Pretrain directional VibraFM (`SF-DiT`, 22.41M) on ViBench-Full (64,582 train pairs)**:
  `python scripts/train_v3.py --dataset vibench_full --source ir --seed 0 --phys-aug --eval-exp`
- **Train unified bidirectional `Bidir-VibraFM` (22.41M serving both directions)**:
  `python scripts/train_v3_bidir.py --seed 0`
- **Controlled public translation baselines ($\le 22.8\text{M}$, identical `PhysAug` + `L_MSSpec`)**:
  `python scripts/run_public_baselines_v3.py` and `python scripts/run_qm_public_baselines_v3.py`
- **Asymmetric mineral Cross-Grid `SF-DiT` (RRUFF-Processed & SpectroGen-RRUFF)**:
  `python scripts/rruff_v3_4seed.py`
- **Controlled ablations & training-fraction scaling**:
  `python scripts/ablate_v3.py` and `python scripts/run_scaling_and_fewshot_v3.py`
- **Closed-loop retrieval & matched-recipe `Vib2Mol+` / `VibraCLIP+PA` controls**:
  `python scripts/retrieve_v3.py`, `python scripts/run_matched_vib2mol_v3.py`, `python scripts/run_vibraclip_fixed_v3.py`, `python scripts/eval_matched_retrieval_baselines_v3.py`, `python scripts/eval_full8085_crowding_v3.py`
- **Pure-V3 NFE solver Pareto & batched inference timing audit**:
  `python scripts/eval_v3_nfe_pareto.py --bench vibench_ir2ra_dir --batch-size 256`
- **Mechanistic division-of-labor & causal band-masking audit**:
  `python scripts/analyze_mechanism_and_efficiency_v3.py`
- **Regenerate manuscript figures (`Figure1`–`Figure6`, `FigureS1`–`FigureS3`)**:
  `python scripts/figures/plot_fig1.py` ... `python scripts/figures/plot_fig6.py`

Audited JSON source files for all main and supplementary tables are provided directly in `results/`.
