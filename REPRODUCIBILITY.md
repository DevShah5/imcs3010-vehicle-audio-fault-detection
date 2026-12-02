# Reproduction guide and evaluation caveats

## A. Immediately reproducible without datasets

From the project root after `pip install -r requirements.txt`:

```
python smoke_test.py
python verify_results.py
python final_vehicle_demo.py external --models final_models --state idle --test-dir external_holdout --out outputs/external_review
python clean_demo_gui.py
```

`python smoke_test.py` loads existing serialized classifiers and predicts one WAV per state. `verify_results.py` checks the packaged summary values. `external` recalculates external-clip predictions and prints metrics from the included 18 WAVs. **Note:** The unfamiliar-audio warning can override a user-facing label; stored accuracy figures use the raw decision threshold, without abstention.

## B. Original same-source supervised training (requires Kaggle data)

```
python final_vehicle_demo.py train --data-root data/car_diagnostics --out outputs/new_models
```

This recreates the *original* clip-level train/validation/test workflow. It does **not** necessarily reproduce the supplied adapted idle model, which was trained with additional KweriMoto development clips. Do **not** overwrite `final_models/` if you want to preserve the supplied final trained model.

## C. Week 2 / Week 3 / Week 4 studies (requires datasets)

```
python week2_pipeline.py
python week3_autoencoders.py --fast
python research/week4_robustness_tests.py --quick --no-ae --out outputs/week4_quick
python research/week4_robustness_tests.py --out outputs/week4_full
```

For full noise experiments, `week4_robustness_tests.py` trains clean models and applies 20/10/5/0 dB Gaussian noise with fixed clean-derived thresholds. `--quick` reduces the experiment and results should not be presented as the published full-run metrics. Some scripts may require significant RAM/CPU and the raw datasets.

## D. Week 5 research studies

The `research/` directory contains the Week 5 exploratory source-generalization audit and optional calibration tools. These are **not** a retraining procedure for the included final adapted ExtraTrees classifier. `research/week5_evidence/audit/` contains source-shift diagnostic graphics and summary files. See `DATASETS.md` and inspect the corresponding script help to supply the missing raw source data and intermediate model bundles.

## Evaluation protocol and caveats

* Kaggle validation/test splits are **clip-level**, not verified new-vehicle splits.
* The 18 KweriMoto holdout clips were excluded from final fitting but other KweriMoto clips were used during development.
* KweriMoto normal clips originate from Revix and faulty clips from AudioSet: **recording source is confounded with fault label**.
* The supplied `.joblib` files should only be loaded from this trusted project source; loading unknown joblib/pickle files can execute code.
* Models are research audio-screening tools, not mechanical diagnoses.
* To exactly retrain the final adapted idle model from scratch, the exact original development data, manifests, and training code are required; these are not fully present in the supplied archives.
