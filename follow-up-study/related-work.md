# Related Work after CheXNet

First scan on 2026-12-05, not a systematic review. Verify every number in the source before citing it.
"Abstract" means only the abstract was read.

| Paper (arXiv) | Read | Result on ChestX-ray14 |
|---|---|---|
| Baltruschat et al., 1803.02315 | full text, summarised | Official split mean AUROC about 0.75 to 0.81; metadata adds almost nothing; split choice matters |
| Wollek et al., 2306.06051 | full text | DenseNet-121, official split: 0.827 at 256 px, 0.842 at 1024 px |
| Strick et al., 2505.06646 | full text | CheXNet replication 0.793, improved DACNet 0.853, own patient-level split |
| Zech et al., 1912.03606 | abstract | Large per-image prediction variability across seeds; ensembling reduces it |
| Ensemble vs foundation model, 2611.13014 | abstract | Official split: EVA-X-S 0.828, five-model ImageNet ensemble 0.814 |
| Label quality, 1907.12720 | abstract | Positive predictive values of labels clearly below documentation |
| Localization protocol, 2610.23902 | abstract | CAM localization results depend strongly on thresholds and box rules |
| Saliency validation, 2611.05011 | abstract | Grad-CAM hit rate well below radiologists |
| Asymmetric loss, 2009.14119 | full text/abstract | No chest X-ray experiments |
| Deep AUC maximization, 2012.03173 | full text | CheXpert, not ChestX-ray14 |

## Open questions to check before fixing the topic
- Is there a multi-seed comparison of loss functions on the official split? None found in this scan.
- Search beyond arXiv (MICCAI, MIDL, Medical Image Analysis).
