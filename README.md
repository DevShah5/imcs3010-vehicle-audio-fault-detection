# Vehicle Fault Detection from Audio

**IMCS 3010U — Final Project | Dev Shah | Fall 2026**

A reproducible research demonstrator that converts short vehicle WAV recordings into spectral/temporal features and classifies audio as **NORMAL-LIKE**, **FAULT-LIKE**, or **UNFAMILIAR** (a heuristic warning). Three saved state-specific models are provided for **engine idle**, **startup**, and **braking**.

> **Research prototype only.** A prediction is not a mechanic-verified diagnosis. Clip-level and external results do not prove performance on independent unseen vehicles.

For repository creation and instructor sharing, see [GITHUB_UPLOAD_STEPS.md](GITHUB_UPLOAD_STEPS.md).

## Quick start: professor / grader

**Windows 10/11 with Python 3.11–3.13 recommended** (Tkinter is typically included with the official Python Windows installer).

1. Download this repository as a ZIP or clone it and open the extracted repository folder in Command Prompt / VS Code terminal.
2. Install dependencies once:

   ```bat
   py -m pip install -r requirements.txt
   ```

3. Launch the desktop GUI:

   ```bat
   py clean_demo_gui.py
   ```

   Or double-click **`run_demo_windows.bat`**. Select **Engine idle**, **Startup**, or **Braking**; choose **Sample clips** (or **Browse WAV**); click **ANALYZE RECORDING**. The **Prediction details** and **Test evidence** buttons provide the score, threshold, and saved evaluation summary.

**A training dataset is NOT required to run the GUI:** the models, demonstration audio and external holdout are included.

### Command-line demo (without opening the GUI)

```bat
py smoke_test.py
py final_vehicle_demo.py predict --models final_models --state idle --wav demo_examples/idle_normal_1.wav
py final_vehicle_demo.py predict --models final_models --state startup --wav demo_examples/startup_faulty_1.wav
py final_vehicle_demo.py predict --models final_models --state brakes --wav demo_examples/brakes_normal_1.wav
```

**Verify outputs without retraining:**

```bat
py verify_results.py
py final_vehicle_demo.py external --models final_models --state idle --test-dir external_holdout --out outputs/external_review
```

The latter reevaluates the 18 bundled holdout WAV files and writes `outputs/external_review/external_predictions.csv` (ignored by Git). It is not an independent test on unseen recording *sources*, and the GUI's unfamiliar-audio warning does not change the threshold-based metrics reported in the paper.

## Experiment results included

| Test / setting | Model | Clips | Accuracy | ROC-AUC |
| --- | --- | ---: | ---: | ---: |
| Kaggle idle, held-out same-source clips | ExtraTrees | 154 | 96.1% | 0.997 |
| Kaggle startup, held-out same-source clips | ExtraTrees | 45 | 91.1% | 0.964 |
| Kaggle braking, held-out same-source clips | GradientBoosting | 39 | 76.9% | 0.887 |
| Adapted KweriMoto idle, held-out clips | ExtraTrees | 18 | 66.7% | 0.846 |

These are different test sets; **do not interpret 96.1% vs 66.7% as a paired model comparison**. The KweriMoto external test contained 13 labelled-normal and 5 labelled-faulty recordings: TN=8, FP=5, FN=1, TP=4. Fault recall=80.0%, false-positive rate=38.5%. Other KweriMoto development clips were used to adapt the idle model; class/source confounding is a major limitation.

Exact supplied evaluation artifacts:

* `metrics.json` — adapted external holdout statistics and training/development counts.
* `external_holdout_predictions.csv` — per-clip external evaluation results.
* `split_manifest.csv` — list of development/holdout split IDs.
* `final_models/holdout_summary.csv` — original Kaggle state-specific results and selected algorithms.
* `final_models/{idle,startup,brakes}_confusion_test.png` — original held-out confusion matrices.
* `research/week5_evidence/audit/` — prior exploratory cross-source diagnostics.

## Repository structure

```text
Vehicle_Audio_Fault_Detection/
  README.md                    <-- start here
  requirements.txt             <-- Python packages
  run_demo_windows.bat         <-- double-click on Windows
  clean_demo_gui.py            <-- main Tkinter demonstration
  final_vehicle_demo.py        <-- train / predict / external / gui CLI
  week2_pipeline.py            <-- STFT and 75-feature extraction + baseline scorers
  week3_autoencoders.py        <-- original autoencoder experiments
  smoke_test.py                <-- quick prediction check
  verify_results.py            <-- validates external metric summary
  final_models/                <-- three bundled trained models + figures/results
  demo_examples/               <-- 12 short WAV examples
  external_holdout/            <-- 18 KweriMoto held-out clips
  research/                    <-- Week 4 robustness, Week 5 experiments and diagnostics
  data/                        <-- raw dataset setup and manifest (large WAV data NOT included)
  prepare_datasets.py          <-- selectively extract the user-supplied data ZIP
  DATASETS.md                  <-- exact dataset directory layout
  REPRODUCIBILITY.md           <-- detailed training and experiment commands
  .gitignore                   <-- excludes local datasets, caches and generated files
```

## How it works

1. Read WAV and validate signal length and amplitude.
2. Convert to mono and 16 kHz, limit to ten seconds, remove DC offset / low rumble.
3. Use STFT to extract a **75-dimensional** feature vector: spectral-band energies (32), shape statistics (6), peaks (5), temporal statistics (6), and MFCC statistics (26).
4. Apply the saved median imputer and robust feature scaler.
5. Apply the selected state-specific supervised model and compare the fault-like score with a validation-selected threshold.
6. Optionally display an unfamiliar-audio warning if the feature-neighbour distance exceeds a heuristic cutoff.

The historical Week 2–4 experiments also evaluated Mahalanobis distance, PCA reconstruction, nearest-neighbour methods, Isolation Forest, and autoencoders under increasing white noise; see `research/` and the report.

## Adding the supplied datasets (optional)

The original user dataset ZIP is **not committed** because it contains hundreds of MB of third-party audio and generated cache/duplicate folders. The cleaned repository retains small licensed-for-demonstration samples and final model artifacts, while keeping full raw datasets local. With your own authorized copy of `data.zip`, run:

```bat
py prepare_datasets.py "C:\path\to\data.zip"
```

This extracts the Kaggle classes, Hugging Face engine folders and unlabeled PetrolClean WAVs to `data/`, skipping duplicate `combined/` and `.cache/` content. Confirmed source archive inventory (not benchmark split counts) is stored in `data/dataset_manifest.json`. The data stays ignored by Git. **The professor can run and verify all included saved-model results without obtaining this larger ZIP.**

## Retraining and raw datasets

The **included models are already trained**, so the grader does not need the full original datasets to use the application. To retrain the original same-source classifiers, put properly licensed Kaggle WAVs in `data/car_diagnostics/` and run:

```bat
py final_vehicle_demo.py train --data-root data/car_diagnostics --out outputs/new_models
```

That command trains original same-source models, **not** the specific adapted idle model, which used additional KweriMoto development recordings. For deeper reproduction of experimental plots, see [REPRODUCIBILITY.md](REPRODUCIBILITY.md) and [DATASETS.md](DATASETS.md).

## Source notes and acknowledgments

Original data sources referenced by the research: Kaggle Car Diagnostics, Hugging Face `RashmiKarunarathne/MyDataSet`, Hugging Face `rayyyyy007/kwerimoto-engine-sounds`, and Zenodo vehicle combustion-engine recordings (unverified health labels). Python dependencies include NumPy, SciPy, scikit-learn, pandas, Matplotlib, SoundFile, Joblib, and Tkinter. Audio/model files packaged in this repository were copied from the supplied final application archive. If licensing for any WAV files does not permit redistribution, keep the repository private and arrange authorized grading access; do not publish them openly.

**Project code should be reviewed alongside the report's explicit limitations.** See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for data leakage, calibration, and source-confounding cautions.
