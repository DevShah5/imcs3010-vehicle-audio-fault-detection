# Dataset setup and provenance

Training datasets are **not** included in this upload. Add files only if redistribution is permitted; the professor can run the bundled demo and inspect saved results without the training corpus.

## Kaggle Car Diagnostics
Place WAV clips in the following directories exactly (folder names are interpreted as labels by `week2_pipeline.py` and `final_vehicle_demo.py`):

```
data/car_diagnostics/
  normal_engine_idle/
  low_oil/
  power_steering/
  serpentine_belt/
  normal_engine_startup/
  bad_ignition/
  dead_battery/
  normal_brakes/
  worn_out_brakes/
```

Dataset labels are derived from folder names; they are not independently mechanic-verified. Keep the original download attribution/license notice with your private data copy. The `train` command requires these exact nine folders; if only a subset is available use `--states`.

## Hugging Face engine clips
Optional for original Week 2 and Week 4 experiments:
```
data/hf_engine/normal/*.wav
data/hf_engine/<fault_name>/*.wav
```
`week2_pipeline.py` treats a non-normal immediate parent folder as a fault label. The original project referenced `RashmiKarunarathne/MyDataSet`; reproduce the subset and conversion carefully rather than treating a fresh download as identical by default.

## Zenodo Petrol engine recordings
Optional exploratory source-shift reference, placed as `data/PetrolClean/*.wav`. These files lack verified healthy/faulty labels; do NOT use them as independently verified healthy benchmark labels.

## KweriMoto
The 18 final selected holdout files are included at `external_holdout/normal/` and `external_holdout/faulty/` for immediate verification. The external normal/ faulty categories were drawn from different original sources (Revix vs AudioSet), so this is a confounded source-labelled test, not proof of new-vehicle reliability. The model was adapted with *other* KweriMoto examples that are not included in this minimal repo.

## Future data ZIP integration
When adding a ZIP containing audio, inspect its root and match this folder layout. Avoid uploading entire raw archives or copyrighted datasets to a public repository unless licensing allows. Raw data is ignored by `.gitignore`; share dataset acquisition instructions instead. If the professor requires training-data access, provide a legal private download separately.

## Exact submitted archive integration

The supplied `data.zip` includes `data/car_diagnostics/`, `data/hf_engine/`, and `data/PetrolClean/`. It also includes a `combined/` duplication folder and Hugging Face `.cache/` metadata; the helper `python prepare_datasets.py path/to/data.zip` extracts useful audio only. The complete dataset archive is intentionally not bundled inside the GitHub-ready repository. `data/dataset_manifest.json` records the categories and WAV counts inspected from the archive. Do not commit third-party audio to a public repo without checking redistribution licenses.
