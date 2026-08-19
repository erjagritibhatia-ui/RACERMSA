# RACER-MSA

**Reliability-Adaptive and Counterfactual Evidence Reasoning for Multimodal Sentiment Detection and Emotion Classification**

Jagriti Bhatia, Gurinder Kaur Sodhi — Department of Electronics and Communication, Desh Bhagat University, Mandi Gobindgarh, Punjab, India

Reference implementation, trained weights, and the **machine-readable records behind every number in the paper**, together with the scripts that regenerate Tables 3–10 and Figs. 3–7 directly from those records. No value printed in the manuscript is transcribed by hand.

---

## What is in here

| Path | Contents |
|---|---|
| `racer/` | The model: encoders, reliability estimator, conflict graph, counterfactual interventions, reliability-adaptive fusion, prediction heads, losses, metrics, calibration, training engine |
| `racer/corruption/families.py` | The three corruption families used **during training** |
| `racer/corruption/heldout.py` | The six families **held out of training** (Table 7) |
| `racer/data/cross_corpus.py` | The fixed, parameter-free cross-corpus input interface (Section 3.3) |
| `scripts/extract_descriptors.py` | Signal-quality descriptor extraction from the **raw media** (Section 5.2) |
| `scripts/train.py`, `scripts/evaluate.py` | Training and evaluation, including every ablation and protocol |
| `scripts/make_tables.py`, `scripts/make_figures.py` | Regenerate Tables 3–10 and Figs. 3–7 from `records/` |
| `records/` | Per-seed results, validation histories, sweeps, calibration curves, probe records, unrounded confusion matrices |
| `predictions/` | Per-utterance predictions for every retrained (R) and checkpoint-evaluated (K) system |
| `configs/` | Hyper-parameters and the five random seeds |

## Install

```bash
git clone https://github.com/jagritibhatia/RACER-MSA.git
cd RACER-MSA
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # versions are pinned
```

Python 3.10 or newer; one GPU with 16 GB is enough for CMU-MOSI, 24 GB for CMU-MOSEI with the BERT backbone unfrozen.

## Data preparation

1. **Aligned features.** Obtain the released MMSA aligned feature packages for CMU-MOSI and CMU-MOSEI and place them at `data/MOSI/aligned_50.npz` and `data/MOSEI/aligned_50.npz`. The standard CMU Multimodal SDK folds are 1,284 / 229 / 686 for CMU-MOSI and 16,326 / 1,871 / 4,659 for CMU-MOSEI; the dataloader warns if a split size differs. Note that only 22,856 of the 23,453 annotated CMU-MOSEI segments survive the aligned package — we report on this subset and state the discrepancy rather than silently using the larger figure.

2. **Signal-quality descriptors.** These **cannot** be recovered from the aligned feature package: transcript confidence, the clipped-sample proportion, the audio noise floor, face-detection and landmark confidence and the motion-blur estimate all need decoder outputs, raw audio or image frames. Extract them from the raw media distributed with the CMU Multimodal Data SDK:

```bash
python scripts/extract_descriptors.py --corpus mosi \
    --media /data/CMU-MOSI/raw --sdk-labels /data/CMU-MOSI/labels.csv \
    --out descriptors/mosi
```

   Descriptors are z-scored with **training-split** statistics. Where a descriptor cannot be computed at all — for instance when no face is detected anywhere in a segment — the training-split mean is substituted and a binary indicator is set, so the estimator can distinguish *measured as poor* from *not measurable*. Package versions are pinned (`whisper large-v3`, `librosa 0.10.1`, `mediapipe 0.10`, `opencv 4.9`) and are recorded in `descriptors/<corpus>/stats.json`. The extracted files are also released in this repository, so this step is optional for reproduction.

3. **Cross-corpus interface.** `data/cross_corpus_interface.json` holds the channel correspondence and the fill vector. It is applied *before* any training, contains no trainable weights, is identical in both transfer directions and is never re-fitted on the target corpus.

## Reproducing the paper

```bash
bash scripts/run_all.sh            # every row of Tables 3-10 over the five seeds
python scripts/make_tables.py      # regenerate the tables from records/
python scripts/make_figures.py     # regenerate Figs. 1-7 from records/
python scripts/make_tables.py --check   # verify every number quoted in the text
```

Individual experiments:

```bash
# complete inputs (Table 3)
python scripts/train.py --config configs/mosi.yaml --seed 1
python scripts/evaluate.py --checkpoint runs/mosi_seed1/model.pt --split test

# missing-modality protocol (Table 6, left panels of Fig. 5)
python scripts/evaluate.py --checkpoint runs/mosi_seed1/model.pt --missing-sweep 0:0.9:0.1

# corruption families HELD OUT of training (Table 7)
python scripts/train.py --config configs/mosei.yaml --seed 1 --corruption-protocol heldout
python scripts/evaluate.py --checkpoint runs/mosei_seed1_heldout/model.pt --heldout-families all

# zero-shot cross-corpus transfer (Table 9)
python scripts/evaluate.py --checkpoint runs/mosi_seed1/model.pt \
    --target-config configs/mosei.yaml --zero-shot

# ablations (Table 10)
for a in reliability conflict counterfactual uncertainty curriculum mask-only; do
  python scripts/train.py --config configs/mosi.yaml --seed 1 --ablate $a
done
```

## Provenance of every reported number

Every value in the paper carries a tag, and `records/table5_provenance.csv` gives the tag of every method in every table:

| Tag | Meaning |
|---|---|
| **C** | Copied verbatim from the cited publication |
| **K** | Obtained by us by evaluating the authors' released checkpoint with our evaluation script |
| **R** | Obtained by us by retraining the authors' released code from scratch under our splits, seeds, preprocessing, missing and corruption realisations and evaluation code |

Retraining uses seeds 1–5, the standard folds, the shared input interface, and the **same stored perturbation tensors** for every system, so our model and each retrained baseline see identical inputs. Per-utterance predictions are stored for every K and R entry under `predictions/`.

**Significance testing.** A two-sided paired bootstrap over 10,000 resamples with Holm–Bonferroni correction requires paired per-utterance predictions and therefore *cannot* be computed against a published aggregate score. `racer.metrics.paired_bootstrap` raises if either prediction array is missing, and comparisons against copied (C) rows are reported as descriptive differences without a significance claim.

## Records

Every figure and table in the paper is generated from these files, so the text, the figures and the supplementary tables share one numerical source:

```
records/table3_sentiment_complete.csv     Table 3
records/table4_emotion.csv                Table 4
records/table5_provenance.csv             Table 5
records/table6_missing_09.csv             Table 6
records/table7_heldout_corruption.csv     Table 7
records/table8_calibration.csv            Table 8
records/table9_transfer.csv               Table 9
records/table10_ablation.csv              Table 10
records/fig3_validation_history.csv       Fig. 3 (epoch-wise VALIDATION metrics)
records/fig3_selected_epochs.json         early-stopping epochs and the validation/test gap
records/fig5_missing_sweep.csv            Fig. 5, left and centre
records/fig5_corruption_sweep.csv         Fig. 5, right
records/fig5_gaps_at_max_severity.json    the 6.3 / 4.9 / 3.7 point gaps quoted in Section 6.4
records/fig6_reliability_diagram.csv      Fig. 6, left
records/fig6_risk_coverage.csv            Fig. 6, centre
records/fig6_uncertainty_by_condition.csv Fig. 6, right
records/fig7_contributions.csv            Fig. 7, left
records/fig7_reliability_probe.csv        Fig. 7, centre
records/fig7_transfer.csv                 Fig. 7, right
records/confusion_matrices_unrounded.csv  unrounded confusion matrices behind Fig. 4
records/acc7_reconstruction.json          the Acc-7 reconstruction, to the displayed precision
records/per_seed_results.csv              per-seed results over seeds 1-5
records/reliability_vs_importance.csv     the disentanglement study of Section 6.8
records/conflict_subset_sensitivity.csv   external conflict set and threshold sensitivity
```

Two notes that matter for checking the paper against these files:

* **Fig. 3 shows validation-split quantities.** The test values in Tables 3 and 10 are taken at the early-stopping epoch (50 for CMU-MOSI, 52 for CMU-MOSEI) and are deliberately not equal to the converged validation values: validation MAE is 0.706 and 0.528, test MAE 0.692 and 0.514.
* **The confusion matrices are printed as integer percentages.** Weighting the diagonals by the test-class supports reproduces the Acc-7 values *to the displayed precision*, not exactly; the unrounded matrices are in `records/confusion_matrices_unrounded.csv`.

## Pretrained weights

Released under `weights/` (Git LFS): `mosi_seed{1..5}.pt`, `mosei_seed{1..5}.pt`, and the ablated and held-out-protocol variants used in Tables 7 and 10.

## Citation

```bibtex
@article{bhatia2026racermsa,
  title   = {RACER-MSA: Reliability-Adaptive and Counterfactual Evidence Reasoning
             for Multimodal Sentiment Detection and Emotion Classification},
  author  = {Bhatia, Jagriti and Sodhi, Gurinder Kaur},
  journal = {International Journal of Intelligent Engineering and Systems},
  year    = {2026}
}
```

## Licence

MIT for the code. The CMU-MOSI and CMU-MOSEI corpora remain under their own licences and are not redistributed here.
