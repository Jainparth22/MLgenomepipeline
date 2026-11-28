# Variant pathogenicity classifier (synthetic data)

A learning project: train a classifier to label genetic variants as pathogenic or benign, evaluate it properly, and compare it with simple baselines.

> **Not for clinical or research use.** All variant data is randomly generated, and the labels come from a formula in [`src/dataset.py`](src/dataset.py). The results show how well models recover that formula. They say nothing about real variants.

## What is real and what is simulated

| Part | Status |
|---|---|
| Train / validation / test split, scaling, training, metrics, plots | Implemented |
| N50, L50 and GC content calculations | Implemented, with tests |
| Read filtering by length and quality | Implemented for reads held in memory; no FASTQ parsing |
| Genome assembly | **Simulated:** returns three fixed example contigs |
| Variant calling and annotation | **Simulated:** returns five fixed example rows |
| Variant dataset | **Synthetic** |

The simulated stages are not connected to the classifier.

## Results

10,000 synthetic variants, 604 pathogenic (6%). Test set: 2,000 variants, 121 pathogenic. Seed 42, decision threshold 0.5.

| Model | Accuracy | ROC AUC | Average precision | Recall | Precision |
|---|---|---|---|---|---|
| Always "benign" | 0.940 | 0.500 | 0.060 | 0.000 | 0.000 |
| Neural network (dense + Conv/LSTM) | 0.951 | 0.926 | 0.585 | 0.264 | 0.762 |
| Logistic regression | 0.955 | 0.930 | 0.601 | 0.380 | 0.742 |

What these show:

- **Accuracy says little here.** Calling everything benign already scores 94%.
- **The neural network does not beat logistic regression.** That is expected: the labels come from a logistic formula over four of the features.
- **Most pathogenic variants are missed** at the 0.5 threshold. The threshold has not been tuned.

Exact network figures can differ slightly between machines and TensorFlow versions.

| ROC curve | Confusion matrix |
|:---:|:---:|
| ![ROC curve on the synthetic test set](assets/roc_curve.png) | ![Confusion matrix on the synthetic test set](assets/confusion_matrix.png) |

![Training and validation loss and accuracy per epoch](assets/training_history.png)

![Predicted score distribution on the synthetic test set](assets/predictions_distribution.png)

## Model

Six inputs: `AF`, `DP`, `QUAL`, `CADD_PHRED`, `SIFT_score`, `PolyPhen_score`.

- **Dense branch:** Dense(64), Dropout(0.3), Dense(32).
- **Conv/LSTM branch:** Conv1D(32), Conv1D(64), LSTM(32). It reads the **same six numbers** as a sequence of length six. Their order has no biological meaning and no DNA sequence is involved.
- The two are concatenated into one sigmoid output (21,345 parameters). Adam, binary cross-entropy, early stopping on the validation set.

Without TensorFlow the code uses scikit-learn gradient boosting instead, and draws no training curve because there are no epochs.

The synthetic labels depend on `CADD_PHRED`, `SIFT_score`, `PolyPhen_score` and `AF`. `DP` and `QUAL` are noise.

## Run it

Python 3.9 to 3.12 installs TensorFlow. On 3.13 and later `requirements.txt` skips it and the scikit-learn model is used.

```bash
git clone https://github.com/Jainparth22/MLgenomepipeline.git
cd MLgenomepipeline
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py --no-plot
```

Plots and `metrics.json` are written to `outputs/`. Drop `--no-plot` to open the plot windows. Other options: `--samples`, `--epochs`, `--batch-size`, `--output-dir`.

The figures above were produced with `python main.py --no-plot --output-dir assets`; their numbers are in [`assets/metrics.json`](assets/metrics.json).

## Tests

```bash
python -m unittest discover -s tests
```

They cover the N50, L50 and GC calculations, read filtering, that the three splits do not overlap, that scaling uses training rows only and is applied once, and that no training history is invented.

## Corrections to earlier versions

Earlier versions of this repository were wrong in these ways:

- The ROC curve and confusion matrix scaled the test data twice, which made the model look no better than chance.
- Without TensorFlow, the training curve was generated from a formula, not recorded from training.
- The test set also decided when training stopped, and the scaler was fitted on all rows.
- The text described the simulated stages as if they were working tools.

## Layout

```
main.py              command-line entry point
src/dataset.py       synthetic data
src/predictor.py     splits, models, baselines, metrics
src/visualizer.py    plots
src/assembler.py     N50/L50/GC (real) and placeholder assembler
src/preprocessor.py  read filtering demo
src/variant_caller.py placeholder variant table
tests/               unit tests
docs/                original project specification
```

## Not built

[The specification](docs/Project_Specification_and_Architecture.pdf) is the original plan, not a description of this code. These parts of it are not implemented:

- FASTQ/BAM parsing (Biopython, pysam)
- Real assembly and assembly quality tools (SPAdes, QUAST)
- Real variant calling and VCF parsing
- Training on real labels such as ClinVar
- A web interface

## License

MIT. See [LICENSE](LICENSE).
