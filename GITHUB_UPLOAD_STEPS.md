# Publish and share the final project with the instructor

This folder is a ready-to-upload repository. **No GitHub repository has been created automatically**; replace `YOUR_USERNAME` and choose the URL yourself.

## Web interface method (no Git needed)
1. Log in to [GitHub](https://github.com/), choose **+** → **New repository**.
2. Repository name: `vehicle-audio-fault-detection-imcs3010`. Choose **Private**, unless you have reviewed all bundled audio model and data redistribution permissions. Create an empty repository without initializing a README or `.gitignore` (this folder already has both).
3. Unzip `Vehicle_Audio_Fault_Detection_GitHub_Ready.zip` locally and open the folder.
4. On the empty repository page, click **uploading an existing file**, drag **the contents of the extracted project folder** (not the ZIP itself), and commit. If GitHub web upload fails due to too many files, use Git below.
5. Open the GitHub repository and confirm `README.md`, `clean_demo_gui.py`, `final_models/`, and `demo_examples/` are visible.
6. Click **Settings → Collaborators / Collaborators and teams → Add people**. Invite your professor's GitHub account to the private repository and ensure the invitation is accepted.
7. Copy the exact URL, e.g. `https://github.com/YOUR_USERNAME/vehicle-audio-fault-detection-imcs3010`, and put it into the clickable GitHub field on page one of the Overleaf report. Export PDF and **click the link** to verify it opens.

## Command Prompt / VS Code with Git

From inside the unzipped project directory:

```bat
git init
git add .
git commit -m "Final IMCS3010 vehicle audio detection project"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/vehicle-audio-fault-detection-imcs3010.git
git push -u origin main
```

Create the empty GitHub repository first. GitHub may prompt you to sign in using your browser or Git Credential Manager. **Do not add `data.zip`, `IMCS3010Project(1).zip`, or raw datasets to the repository**; the root `.gitignore` ignores the extracted `data/` audio. Saved models, 12 demos and 18 holdout clips are included for immediate assessment.

## Professor test commands

```bat
py -m pip install -r requirements.txt
py smoke_test.py
py verify_results.py
py final_vehicle_demo.py external --models final_models --state idle --test-dir external_holdout --out outputs/external_review
py clean_demo_gui.py
```

Use `py prepare_datasets.py "C:\path\to\data.zip"` only if the full third-party datasets are already available and permitted to be used. The complete adapted model cannot be recreated exactly from the minimal packaged training scripts alone; use the bundled saved model for the reported 18-clip evaluation. See `REPRODUCIBILITY.md`.
