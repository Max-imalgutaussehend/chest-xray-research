# Follow-up Study: LoRA on an Image Decision Model

**Question:** Can a small image decision model with LoRA on its vision path reach a
fully fine-tuned DenseNet-121 on the 14 findings of ChestX-ray14, and how well
calibrated are its probabilities?

**Result:** negative. Mean AUROC 0.770 on the official test split after two epochs
on all training images, below DenseNet-121 (about 0.83). Details in
[results.md](results.md). The project is finished.

## Model

[iapp/OpenThai-SystemOne-Vision](https://huggingface.co/iapp/OpenThai-SystemOne-Vision)
(Apache 2.0, about 0.86B parameters, based on Qwen3.5-0.8B). It reads an image and
typed questions and returns a probability per option. Here every finding is one
yes/no question, all answered in one forward pass. It has no documented medical
pretraining; the pretraining data of the underlying Qwen model is not listed.

The model ships its own Python code. One revision was read before first use and is
pinned in `src/follow_up_study/pinned_model.json`; loading fails if a file differs.

## Setup

Run all commands in this folder.

```bash
uv sync
uv run follow-up-study download-model
uv run follow-up-study check            # gradients, frozen weights, reload, speed
uv run pytest
```

## Test on artificial data

```bash
uv run follow-up-study make-synthetic ../data/synthetic --train-count 480 --test-count 150
S="--data-dir ../data/synthetic --image-size 224 --accumulation 4 --output-dir outputs/synthetic"
uv run follow-up-study evaluate vision $=S --untrained
uv run follow-up-study train vision $=S
uv run follow-up-study evaluate vision $=S
```

(`$=S` is zsh; in bash write `$S`.)

## ChestX-ray14

```bash
uv run follow-up-study train vision-4k --train-limit 4000 --val-limit 500 --epochs 3
uv run follow-up-study evaluate vision-4k --test-limit 2000 --untrained
uv run follow-up-study evaluate vision-4k --test-limit 2000
```

Add `--resume` to `train` to continue an interrupted run. Results are written to
`outputs/<run>/`. Without limits the full official split is used.

| Option | Values |
|---|---|
| `--strategy` | `head` (answer head only), `vision` (LoRA on the vision tower), `vision_text` (plus upper text MLPs) |
| `--image-size` | default 320 |
| `--train-limit` | number of training images; smaller samples are contained in larger ones |

## Method

- Official NIH test list; the NIH train/val list is split by patient (87.5/12.5).
- Unweighted cross entropy over the 14 yes/no questions, random horizontal flip.
- One image per step with gradient accumulation (16 GB of unified memory).
- AUROC, AUPRC, Brier score and calibration error per finding; 95 % interval of the
  mean AUROC from a bootstrap over patients.

## Limits

- Results on a subset are not comparable with published full-data numbers.
- A comparison with DenseNet-121 needs the reproduction trained on the same official
  split, training images and test images.
- Choose settings on the validation split only.
- `--resume` continues from the last saved state (every 25 optimizer updates).

Literature notes: [related-work.md](related-work.md).

## Kaggle GPU

One-time: create a Kaggle account, verify it for GPU and internet access, and log in
with `kaggle auth login` (CLI: `uv tool install kaggle`).

```bash
uv run follow-up-study kaggle-bundle <kaggle-username> --job smoke --images-per-batch 4
kaggle kernels push -p outputs/kaggle/xray-lora-smoke --accelerator NvidiaTeslaT4 --timeout 3600
kaggle kernels status <kaggle-username>/xray-lora-smoke
kaggle kernels output <kaggle-username>/xray-lora-smoke -p outputs/kaggle/smoke-result
```

| Job | Content |
|---|---|
| `check` | does it run, seconds per image |
| `bench` | seconds per image for several batch sizes (8 does not fit on a T4 at 320 px) |
| `smoke` | small real run |
| `stage1` | 4,000 images, `vision` against `head`, one GPU each |
| `full` | all training images, 2 epochs, stops after 10.5 h and saves its state |
| `finish` | continues `full` and then evaluates on the official test split |
| `full-eval` | only the test evaluation |

A session is limited in time. Continue a stopped run with
`--name 2 --previous <kaggle-username>/xray-lora-full`; the saved state of the
earlier kernel is restored automatically. The kernel is private, contains the code of
this project, uses the dataset `nih-chest-xrays/data` and downloads the pinned model.
Measured on a T4: about 0.45 s per training image, 21 GPU hours for two epochs.
A queued kernel that does not start for over an hour can be stopped under
"View Active Events" and pushed again.
