# Plant Seedlings Classification with a CNN

A convolutional neural network that identifies which of 12 plant species a
seedling belongs to — a mix of crops (maize, sugar beet, common wheat) and
weeds (black-grass, cleavers, fat hen, and others) that farm workers otherwise
have to sort by eye. The notebook trains two CNNs and compares them: a
baseline model, then an improved model using data augmentation and a
learning-rate schedule.

This was a computer-vision project in the Great Learning / UT Austin AIML
programme, completed in 2025.

## Results

Held-out test set of 475 images (10% of the data, stratified split):

| Model | Test accuracy | Test loss | Macro F1 |
|---|---|---|---|
| Baseline CNN | 69.89% | 1.0042 | 0.59 |
| CNN + augmentation + LR schedule | **78.11%** | **0.7289** | **0.74** |

The improved model also peaked at 82.24% validation accuracy (epoch 29 of 30),
versus a 68.46% validation peak for the baseline.

### Verified re-run (2026-12-31, Python 3.12, CPU)

The notebook was re-executed end to end (both models, full 30 epochs) with
the pinned `requirements.txt` (TensorFlow 2.18) in about 19 minutes on a
4-core CPU. This run gave: baseline **73.89% test accuracy, loss 0.907,
macro F1 0.68** (validation peak 74.77%) and improved model **71.58% test
accuracy, loss 0.836, macro F1 0.68** (validation peak 79.67%). So the
augmentation/LR-schedule model did not beat the baseline on the test set in
this re-run, unlike the original run — run-to-run variance is substantial
at this dataset size, and the improved model's validation accuracy swung
widely between epochs. Treat the original 78.11% as a single-run result,
not a guaranteed outcome.

Per-class performance of the final model is uneven. It handles Common
Chickweed (F1 0.90), Small-flowered Cranesbill (0.89), Sugar beet (0.87) and
Charlock (0.86) well, but struggles with visually similar species: Black-grass
(recall 0.23 — often confused with Loose Silky-bent) and Common wheat
(recall 0.32). The baseline scored F1 0.00 on both of those classes, so
augmentation helped most where the model was weakest. Class imbalance is part
of the story: the largest class (Loose Silky-bent, 654 images) has roughly
three times as many examples as the smallest (Maize and Common wheat, 221
each).

## Approach

- **Data:** 4,750 labelled images at 128×128×3, split stratified into
  3,847 train / 428 validation / 475 test. Images are converted BGR→RGB with
  OpenCV, resized to 64×64, and pixel values scaled to 0–1. Labels are
  one-hot encoded with scikit-learn's `LabelBinarizer`.
- **Baseline CNN:** three convolution blocks (128, 64, 32 filters, 3×3,
  ReLU, "same" padding, each followed by 2×2 max-pooling), flatten, a
  16-unit dense layer with 0.3 dropout, and a 12-way softmax output.
  128,828 parameters; Adam optimizer, categorical cross-entropy, 30 epochs,
  batch size 32.
- **Improved CNN:** two convolution blocks (64, 32 filters) with batch
  normalization, the same dense/dropout head (151,676 parameters), trained
  with rotation augmentation (`ImageDataGenerator`, rotation range 20°,
  training data only) and `ReduceLROnPlateau` on validation accuracy
  (patience 3, factor 0.5). 30 epochs, batch size 64.
- **Evaluation:** accuracy/loss curves, confusion matrices, and
  classification reports for both models, plus visual checks of individual
  test predictions from the final model.

The 12 species: Black-grass, Charlock, Cleavers, Common Chickweed,
Common wheat, Fat Hen, Loose Silky-bent, Maize, Scentless Mayweed,
Shepherds Purse, Small-flowered Cranesbill, Sugar beet.

## Data

`data/Labels.csv` is included in this repo: 4,750 rows, one species label per
image, in the same order as the image array.

The images themselves are **not** included — the array is about 233 MB, too
large for a normal GitHub repo. To run the notebook, place the image array at:

```
data/images.npy
```

It must be a NumPy array of shape `(4750, 128, 128, 3)` whose row order
matches `data/Labels.csv`.

Dataset provenance: the original notebook attributes the dataset to the
Aarhus University Signal Processing group in collaboration with the
University of Southern Denmark, and it was supplied through the course
platform already converted to `images.npy` + `Labels.csv`. The exact source
release and its redistribution terms still need confirming, which is why the
image data is not republished here.

## How to run

Requires Python 3.10–3.12 (verified on 3.12; on CPU-only machines
`tensorflow-cpu==2.18.0` is a smaller equivalent install). A GPU is
recommended but not required: the full notebook (both models, 30 epochs
each) took about 19 minutes on a 4-core CPU in verification — roughly
24s/epoch for the baseline and 11s/epoch for the improved model.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# place images.npy at data/images.npy (see Data section)
jupyter notebook plant_seedlings_cnn.ipynb
```

Then run the cells top to bottom.

## Files

- `plant_seedlings_cnn.ipynb` — the full analysis and both models
- `data/Labels.csv` — species label for each of the 4,750 images
- `requirements.txt` — pinned dependencies (verified 2026-12-31)

## License

MIT — see [LICENSE](LICENSE). The dataset is not covered by this license; its redistribution terms should be confirmed with the source.
