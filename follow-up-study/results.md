# Results

Negative result: LoRA on the vision tower of OpenThai-SystemOne-Vision reaches a
mean AUROC of **0.770** on the official ChestX-ray14 test split, well below a fully
fine-tuned DenseNet-121 (about 0.83 on the same split, see
[related-work.md](related-work.md)). The target of 0.84 was not reached.

## Final run

`vision` strategy (LoRA rank 8 on the vision tower plus the answer head, 1.5 M
trainable parameters), 320 px, float32, 2 epochs on all 75,484 training images
(Kaggle T4, about 21 GPU hours), checkpoint chosen by validation loss (epoch 2).
Evaluated once on all 25,596 official test images.

| Epoch | Train loss | Validation loss (3,000 images) |
|---|---|---|
| 1 | 0.1476 | 0.1421 |
| 2 | 0.1421 | 0.1374 |

Mean AUROC 0.770, 95 % interval 0.762 to 0.778 (bootstrap over patients).

| Finding | AUROC | Finding | AUROC |
|---|---|---|---|
| Emphysema | 0.883 | Mass | 0.779 |
| Cardiomegaly | 0.867 | Fibrosis | 0.765 |
| Pneumothorax | 0.847 | Atelectasis | 0.754 |
| Edema | 0.820 | Hernia | 0.733 |
| Effusion | 0.810 | Pleural_Thickening | 0.730 |
| Consolidation | 0.728 | Nodule | 0.702 |
| Infiltration | 0.682 | Pneumonia | 0.677 |

Calibration is good for most findings (expected calibration error below 0.03 for
11 of 14). The weakest are Atelectasis (0.103) and Effusion (0.067). All numbers per
finding, including AUPRC and Brier score: `results/metrics_trained_test.csv`.

## Earlier stages

| Run | Training data | Metric | Mean AUROC |
|---|---|---|---|
| smoke (Kaggle) | 400 images, 1 epoch | 400 test images, functional check only | 0.621 |
| stage1 `head` (answer head only) | 4,000 images, 3 epochs | 2,000 validation images | 0.638 |
| stage1 `vision` (LoRA) | 4,000 images, 3 epochs | 2,000 validation images | 0.668 |
| full, after epoch 1 | 75,484 images | 1,000 validation images (local) | 0.783 |

LoRA on the vision path helped by about 0.03 over the answer head alone (intervals
overlap). The 0.783 after epoch 1 is on a different, small validation sample and is
not comparable with the test number; 13 findings had positives in it.

## Limits of this result

- One seed, one configuration, two epochs. The validation loss was still falling.
- Not tried: a third epoch, LoRA on the text MLPs (`vision_text`), higher
  resolution, class weighting.
- The DenseNet-121 comparison number is taken from the literature, not from our own
  reproduction on the identical split.
- `results/` holds the small result files; the adapter (6 MB) and the predictions
  stay in the git-ignored `outputs/full/`.
