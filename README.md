# ADCD: Asymmetric Dual-stream Continual Detector

This is the reference implementation for the undergraduate thesis **"Continual Learning Frameworks for Fake Image Detection"** (BITS F421T).

ADCD is a continual learning framework for detecting AI-generated images. A single detector is updated each time a new generator (a GAN, a diffusion model, …) appears, without being retrained from scratch and without forgetting the generators it already knows.

![ADCD architecture](docs/architecture.png)

> **Status:** this repository supports a *framework proposal*. The code is complete and tested (unit tests plus an end-to-end smoke test), but the full benchmark experiments on CDDB and GenImage have **not** been run yet, so no benchmark results are reported. See [Evaluation plan](#evaluation-plan).

## Key ideas

| Component | What it does | Builds on |
|---|---|---|
| **Dual-stream encoder** | A spatial stream reads RGB pixels. A forensic stream reads three *fixed* maps: the log-FFT spectrum, the SRM noise residual and a blur residual. The fixed maps have no parameters, so they cannot be forgotten. | Frank et al. 2020; Fridrich & Kodovský 2012; Zhou et al. 2018 |
| **Source-aware multi-task head** | A binary real/fake head plus a source head that gains one output per new generator | CDDB (Li et al., WACV 2023) |
| **Output replay** | Stores a few images *together with the model's logits* and asks the model to reproduce both later | DER++ (Buzzega et al., 2020) |
| **Class-balanced reservoir** | A fixed total memory, split evenly over (task, real/fake) groups and filled by reservoir sampling | Vitter 1985; Kim et al. 2020 |
| **Adaptive asymmetric regularisation** | MAS-style parameter importance; the protection given to each stream is *measured* after every task by gradient × activation attribution, not assumed in advance | Aljundi et al. 2018 (MAS); Kirkpatrick et al. 2017 (EWC) |
| **Soft decorrelation** | Penalises cross-correlation between the two stream embeddings, a stable replacement for mutual-information minimisation | Zbontar et al. 2021 |
| **Robustness augmentation** | JPEG, blur, crop-resize and noise, applied before the forensic operators | Wang et al. 2020 |

The total loss for task *t* is:

```
L = L_bin + β·L_src + λ_r·L_replay + λ_Ω·Σ_k α_k Σ_i Ω_i (θ_i − θ*_i)² + λ_d·‖corr(z_s, z_f)‖²
```

## Repository layout

```
adcd/
  transforms.py    fixed forensic operators + robustness augmentation
  model.py         dual-stream network, growing source head
  buffer.py        class-balanced reservoir memory (images + logits)
  regularizers.py  importance estimation, stream weights α, decorrelation
  trainer.py       continual training loop, evaluation, joint-training baseline
  metrics.py       AA, AF, BWT, ROC-AUC, AP
  data.py          folder datasets (CDDB layout) + synthetic test data
configs/           CDDB-EASY and CDDB-EASY + GenImage streams
scripts/train.py   run a stream from a YAML config
scripts/smoke_test.py  CPU end-to-end check on synthetic data
tests/             pytest unit tests
docs/DATA.md       dataset preparation
```

## Installation

```bash
git clone https://github.com/nachiketgarg/continual-fake-image-detection.git
cd continual-fake-image-detection
pip install -r requirements.txt
```

## Quick check (CPU, about 1 minute)

```bash
pytest -q tests            # 10 unit tests
python scripts/smoke_test.py
```

The smoke test uses procedurally generated textures only to exercise the code path. **Its numbers are meaningless as detection results.**

## Running experiments

1. Prepare the data as described in [docs/DATA.md](docs/DATA.md): CDDB from <https://github.com/Coral79/CDDB>, and optionally GenImage.
2. Set `data.root` in the config, then run:

```bash
# full ADCD on CDDB-EASY
python scripts/train.py --config configs/cddb_easy.yaml

# Objective 2: CDDB-EASY followed by diffusion tasks from GenImage
python scripts/train.py --config configs/cddb_easy_genimage.yaml

# lower / upper bounds
python scripts/train.py --config configs/cddb_easy.yaml --set train.use_replay=false train.use_reg=false out_dir=runs/finetune
python scripts/train.py --config configs/cddb_easy.yaml --set joint=true out_dir=runs/joint
```

Each run writes `runs/<name>/results.json`, which contains the accuracy, AUC and AP matrices, AA/AF/BWT, and the stream weights α recorded after every task.

## Evaluation plan

| ID | Ablation | Override |
|---|---|---|
| A1 | Single stream | `model.streams=spatial` / `model.streams=forensic` |
| A2 | No replay | `train.use_replay=false` |
| A3 | Symmetric regularisation | `train.adaptive_asymmetry=false` |
| A4 | No regularisation | `train.use_reg=false` |
| A5 | No source head | `train.beta_source=0` |
| A6 | No decorrelation | `train.use_decor=false` |
| A7 | Memory budget sweep | `train.memory_size=100\|500\|1000\|1500` |

Baselines: fine-tuning, joint training, EWC, LwF/KD, iCaRL, LUCIR-MT and DyTox (using the CDDB code), and single-stream DER++. Hyperparameters are chosen using only the first two tasks of the stream. Generators that never appear in the stream are evaluated zero-shot and reported separately. See Section 3.7 of the thesis for the full protocol.

## References

- C. Li et al. *A Continual Deepfake Detection Benchmark: Dataset, Methods, and Essentials.* WACV 2023.
- F. Tassone, L. Maiano, I. Amerini. *Continuous fake media detection: Adapting deepfake detectors to new generative techniques.* CVIU 249, 2024.
- L. Wang, X. Zhang, H. Su, J. Zhu. *A Comprehensive Survey of Continual Learning: Theory, Method and Application.* IEEE TPAMI, 2024.
- P. Buzzega et al. *Dark Experience for General Continual Learning: a Strong, Simple Baseline.* NeurIPS 2020.
- R. Aljundi et al. *Memory Aware Synapses: Learning What (not) to Forget.* ECCV 2018.
- M. Zhu et al. *GenImage: A Million-Scale Benchmark for Detecting AI-Generated Image.* NeurIPS 2023 (Datasets & Benchmarks).

The full bibliography is in the thesis.

## License

MIT. See [LICENSE](LICENSE).

## Author

- **Nachiket Garg** (2022B4A71282P)
- Undergraduate Thesis (BITS F421T), BITS Pilani, Pilani Campus
- Supervisor: Dr. Jagat Sesh Challa, Department of CSIS
