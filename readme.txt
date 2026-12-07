#ACRE:

<!-- Yeh comment public ko nahi dikhega
# ACRE: Edit Where Unsure, Grounded in Anatomy

Official implementation of **"ACRE: Edit Where Unsure, Grounded in Anatomy — Confidence-Guided Report Refinement for Chest X-ray Report Generation"**.

ACRE is an anatomy-aware and confidence-guided framework for chest X-ray report generation. A compact base generator writes a draft report, marks which draft sentences it is unsure about, and a lightweight LLM revises the draft with discrete sentence-level operations instead of rewriting it. The principle is: **edit where unsure, grounded in anatomy**.

---

## Overview

ACRE rests on two pillars that meet in the revision step.

- **Anatomical evidence (AAPR).** Region tokens built from fixed soft anatomical priors, without segmentation labels.
- **Confidence-guided refinement.** Sentence-level base confidence decides *where* the LLM may edit; the LLM decides *what* to write; a validation-calibrated gate decides *which* operations are applied.

```
Chest X-ray
  → ResNet-101 (RVFE: SE + ECSA)                          visual patch tokens
  → AAPR (7 anatomy-anchored region prototypes)           refined tokens + region tokens Z
  → BaseCMN (relational-memory Transformer)               DRAFT report + sentence confidence
  → tags: [high] / [mid] / [low]                          (quantile cuts, 0.3 / 0.7)
  → LLM editor (Qwen2.5-1.5B + LoRA)                      edit script: keep / edit / delete / add
  → Confidence gate (per-operation thresholds, val set)   accepted operations
  → FINAL report
```

| Component | Role |
|---|---|
| **AAPR** (Anatomy-Anchored Prototype Routing) | Each of the R = 7 region prototypes is tied to a fixed soft Gaussian prior (right lung, left lung, cardiac silhouette, mediastinum + hila, pleural / costophrenic, chest wall + bones, upper thoracic). It refines the visual tokens of the base generator and produces the region tokens given to the LLM. The priors are not segmentation labels; all region features stay learnable. |
| **BaseCMN** (base generator) | Transformer encoder-decoder with cross-modal memory. Writes the draft by beam search. The mean token probability of each draft sentence is its confidence. |
| **Confidence tags** | Quantile cuts (not absolute thresholds) turn sentence confidence into `high` / `mid` / `low`. Training uses recent training sentences, evaluation uses validation-set quantiles. |
| **LLM editor** | Qwen2.5-1.5B with LoRA. Reads the region tokens (visual prefix) and the numbered, tagged draft, and writes a one-line edit script. `edit` and `delete` are allowed only on `low` sentences; `add` is unrestricted. |
| **Confidence gate** | Each operation gets the mean token log-probability as confidence. One threshold per operation type (`edit`, `delete`, `add`) is chosen on the **validation set only**, by coordinate descent on `BLEU_4 + λ·CIDEr` with a floor: validation CIDEr must not fall below the draft's. |
| **LLM decoder** (alternative pathway) | Same frozen base model, LLM and region tokens, but writes the whole report directly with no draft, tags, script or gate. Used for a controlled comparison with refinement. |

`--decoder llm_editor` (ACRE) and `--decoder llm_decoder` are mutually exclusive.

### Edit script format

```
keep 1 ; edit 2 : the heart is mildly enlarged ; delete 3 ; add 2 : mild degenerative changes of the thoracic spine
```

| Operation | Meaning |
|---|---|
| `keep i` | sentence i stays as it is |
| `edit i : text` | sentence i is replaced by `text` |
| `delete i` | sentence i is removed |
| `add i : text` | `text` is inserted after draft sentence i (i = 0: at the start) |

Sentences not mentioned are kept. Unparsable operations, operations on non-existent sentences and text containing the `xxxx` anonymisation token are discarded. If nothing is accepted, the final report is the draft.

---

## Repository Structure

```
acre/
├── configs/
│   └── anatomy_regions.json      # soft anatomical priors read by AAPR
├── data/
│   ├── iu_xray/
│   ├── mimic_cxr/
│   └── embedding/embeddings.txt  # pretrained word embeddings
├── models/
│   └── r2lm.py                   # full model (base + AAPR + LLM editor / decoder)
├── modules/
│   ├── aapr.py                   # Anatomy-Anchored Prototype Routing
│   ├── anatomical_guided.py      # AGM: free-prototype baseline (--use_aapr false)
│   ├── base_cmn.py               # BaseCMN base generator
│   ├── visual_extractor.py       # RVFE (ResNet-101 + SE + ECSA)
│   ├── llm_editor.py             # Qwen2.5 + LoRA editor / decoder
│   ├── edit_ops.py               # edit scripts: build, parse, apply, prune, gate
│   ├── edit_gate.py              # CIDEr-aware calibration and add cap
│   ├── findings.py               # finding lexicon and keyword CE labels
│   ├── trainer.py  loss.py  metrics.py  optimizers.py
│   ├── tokenizers.py  my_datasets.py  my_dataloaders.py
│   └── att_model.py  caption_model.py  utils.py
├── main_train_iu.py              # training / evaluation entry point
└── README.md
```

---

## Requirements

- Python 3.9+
- PyTorch and torchvision (CUDA recommended)
- `transformers`, `peft` (LoRA)
- `pycocoevalcap`, `scikit-learn`, `pandas`, `numpy`, `Pillow`
- Java (required by the METEOR scorer)

```bash
git clone https://github.com/Usmannooh/<repo-name>.git
cd <repo-name>
pip install -r requirements.txt
```

The LLM (`Qwen/Qwen2.5-1.5B`) is downloaded from Hugging Face on first use. Use `--llm_local_only true` with a local folder in `--llm_name` to work offline.

---

## Data Preparation

ACRE follows the standard R2Gen data protocol and splits (IU X-Ray: 70% / 10% / 20%; MIMIC-CXR: official patient-level split).

**IU X-Ray**
- Download images and reports from [Open-i](https://openi.nlm.nih.gov/)
- Pass the image folder with `--image_dir` and the annotation file with `--ann_path` (default `./data/iu_xray/annotation.json`)

**MIMIC-CXR**
- Requires credentialed access on [PhysioNet](https://physionet.org/content/mimic-cxr/2.0.0/)
- Use `--dataset_name mimic_cxr` and point `--image_dir` / `--ann_path` to your copy

Annotation files follow the R2Gen format. Pretrained word embeddings are expected at `--embedding_path` (default `./data/embedding/embeddings.txt`).

**Anatomical priors.** `configs/anatomy_regions.json` defines the 7 soft Gaussian regions for the `frontal` and `lateral` views. For IU X-Ray, view 0 / 1 are assumed to be frontal / lateral (the annotation has no view metadata), so please verify this on a few studies. The priors are coarse and were not tuned on any dataset.

> **Note.** The priors assume the standard PA/AP convention (patient's right on the image left), so horizontal flip augmentation is switched **off automatically** when `--use_aapr` is on.

---

## Training

ACRE is trained in two stages. Run `python main_train_iu.py -h` for the full list of arguments. Every run saves its arguments to `<record_dir>/config.json`.

### Stage 1: base model (visual extractor + AAPR + BaseCMN)

```bash
python main_train_iu.py \
  --dataset_name iu_xray \
  --decoder base \
  --use_aapr true \
  --save_dir <path/to/save_stage1> \
  --record_dir <path/to/records_stage1>
```

### Stage 2: LLM editor (base model frozen)

Only the LoRA adapters and the region-token projection are trained. The first epoch (`--warmup_epochs 1`) is a warm-up where the LLM writes the ground-truth report; the edit script is learned afterwards.

```bash
python main_train_iu.py \
  --dataset_name iu_xray \
  --decoder llm_editor \
  --base_ckpt <path/to/stage1/model_best.pth> \
  --freeze_base true \
  --save_dir <path/to/save_editor> \
  --record_dir <path/to/records_editor>
```

Stage 2 must use the same `--use_aapr` / `--d_model` / vocabulary settings as Stage 1, otherwise the base checkpoint is rejected.

### Alternative: LLM decoder (no draft)

```bash
python main_train_iu.py \
  --dataset_name iu_xray \
  --decoder llm_decoder \
  --base_ckpt <path/to/stage1/model_best.pth> \
  --freeze_base true \
  --save_dir <path/to/save_llm_decoder> \
  --record_dir <path/to/records_llm_decoder>
```

### Ablations

Change one thing per run, each with its own `--save_dir` / `--record_dir`.

| Variant | Flags |
|---|---|
| Base model only (no LLM) | `--decoder base` |
| LLM only (no draft) | `--decoder llm_decoder` |
| Base + LLM editor (full ACRE) | `--decoder llm_editor` |
| No region module (Base) | `--no_anatomical_guided --editor_region_tokens false --no_hflip` |
| AGM instead of AAPR (free prototypes) | `--use_aapr false --editor_region_tokens false` |
| Text-only editor | `--editor_region_tokens false` |
| No confidence tags | `--base_conf false --edit_only_low false` |
| Tags as a hint only | `--base_conf true --edit_only_low false` |
| Shuffled tags (control) | `--conf_control shuffle` |
| Region tokens of another patient (control) | `--region_control shuffle` |
| Noisy training drafts | `--draft_source noisy` |
| No finding protection in targets | `--edit_keep_findings false` |

### Outputs

Written to `--record_dir` (and `--save_dir` for checkpoints):

| File | Content |
|---|---|
| `config.json` | All arguments and the command line of the run |
| `sman.csv` | Per-epoch `train_loss`, `val_*` and `test_*` metrics, edit statistics, gate thresholds |
| `iu_xray.csv` | Best validation / test results of the run |
| `training_log_Sman.txt` | Text log |
| `captions/captions_epoch_*_{val,test}.txt` | Ground truth, draft, edit script and final report of every sample |
| `captions/conf_epoch_*_{val,test}.csv` | One row per draft sentence (confidence, tag, applied operation, gain) |
| `final_gts.csv`, `final_res.csv`, `final_draft.csv` | Test set of the best epoch: ground truth, final report, base-model draft |
| `model_best.pth`, `current_checkpoint.pth` | Checkpoints (the frozen Qwen weights are not stored; only LoRA and the projection) |

---

## Evaluation

NLG metrics (BLEU-1 to BLEU-4, METEOR, ROUGE-L, CIDEr via `pycocoevalcap`) are computed on the validation and test set after every epoch. The best epoch is chosen by validation `BLEU_4` (`--monitor_metric`). Gate thresholds are selected on the validation set only and reused unchanged on the test set.

Clinical efficacy (CheXbert precision, recall, F1) is run offline on `final_gts.csv` and `final_res.csv`; download the official CheXbert checkpoint separately. The keyword-based labels in `modules/findings.py` are only a cheap early signal and are not a replacement for CheXbert.

To resume a run, pass `--resume <path/to/current_checkpoint.pth>`.

---

## Implementation Details

| Setting | Value |
|---|---|
| Visual extractor | ResNet-101 (ImageNet pretrained), SE + ECSA, d_vf = 2048 |
| AAPR | 7 regions, hidden size 128, 4 heads |
| BaseCMN | 3 layers, d_model = 512, d_ff = 512, 8 heads, memory 2048 x 512, top-k = 32, dropout 0.3 |
| Optimizer | Adam (β = 0.9, 0.98; ε = 1e-9; weight decay 5e-5; AMSGrad) |
| Learning rates | 5e-5 (visual extractor), 7e-4 (rest), 5e-5 (LLM editor); StepLR (step 20, γ = 0.5) |
| Batch size / epochs | 8 / 35 (early stop patience 15) |
| Stage 1 decoding | beam size 5 |
| LLM | Qwen2.5-1.5B (bfloat16, frozen) with LoRA: r = 16, α = 32, dropout 0.05 on q, k, v, o, gate, up, down |
| Editor decoding | beam size 3, at most 120 new tokens |
| Training drafts | clean (BaseCMN beam search, beam 3) |
| Edit-script targets | keep similarity 0.9, min alignment similarity 0.4, gain threshold δ = 0.003 |
| Confidence tags | quantiles 0.3 (low) / 0.7 (high) |
| Gate | per-operation thresholds, 2 coordinate-descent passes, λ = 0.5, CIDEr floor = draft CIDEr, at most 30% of draft sentences deleted |

---

## Results

Test-set results of ACRE will be added here once the final experiments are complete.

| Dataset | BLEU-1 | BLEU-4 |  CIDEr |
|---|---|---|---|---|---|---|---|
| IU X-Ray | 0.527 |  0.197 |   0.432 |
| MIMIC-CXR | 0.437 | 0.150 |   0.166 |

See the paper for the full comparison, ablations and limitations.

---

## Citation

```bibtex
@article{usman_acre,
  title   = {ACRE: Edit Where Unsure, Grounded in Anatomy - Confidence-Guided Report Refinement for Chest X-ray Report Generation},
  author  = {Usman, Muhammad and Chen, Chengbin and Zhang, Yijia},
  note    = {Manuscript under preparation}
}
```

 -->
---

## Acknowledgements

This work was supported by the National Natural Science Foundation of China under Grant 62572089. The base generator builds on R2Gen and R2GenCMN.
