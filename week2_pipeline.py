"""
Week 2 pipeline: NORMAL vs ABNORMAL VEHICLE sounds (IMCS 3010U / MATH 4070U)
===========================================================================

What this script does
---------------------
1. Builds a manifest of audio clips from up to three sources:
     garage  - your Zenodo "Petrol Motor Sounds" (idle engines, NO fault labels -> treated as normal)
     kaggle  - Car Diagnostics Dataset (class folders, normal + faulty)
     hf      - Hugging Face engine sounds you export to folders (normal / faulty)
2. Turns every clip into frequency-domain features (spectrum bands, peaks, noise floor, ...).
3. Scores how far a clip is from "normal" with several distance measures
   (Euclidean, Mahalanobis, kNN, spectrum distances) and three baselines
   (PCA reconstruction error, Isolation Forest, One-Class SVM).
4. Trains ONLY on normal clips, calibrates a threshold on held-out normal clips,
   tests on held-out normal + faulty clips, and reports ROC-AUC and partial AUC.
5. Ranks which characteristics separate normal from faulty (the professor's question).

Only needs: numpy, scipy, scikit-learn, pandas, matplotlib
(soundfile / librosa are used automatically if installed, e.g. for 24-bit or non-WAV files).

Expected folder layout (edit CFG below or use command-line flags)
-----------------------------------------------------------------
data/PetrolClean/*.wav                       <- from Petrol_Motor_Sounds.zip
data/car_diagnostics/<class_name>/*.wav      <- Kaggle: normal_engine_idle, low_oil, ...
data/hf_engine/normal/*.wav, data/hf_engine/faulty/*.wav   <- see export_hf() at the bottom

Run
---
python week2_pipeline.py                 # uses whatever data folders exist
python week2_pipeline.py --demo          # garage clips + SYNTHETIC faults (pipeline sanity check only)

In Colab / Jupyter you can run it cell by cell ("# %%" markers) after editing CFG.
"""

# %% Imports 
import argparse
import pickle
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal, stats
from scipy.io import wavfile
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

warnings.filterwarnings("ignore")

# %% Configuration 
CFG = dict(
    garage_dir="data/PetrolClean",
    kaggle_dir="data/car_diagnostics",
    hf_dir="data/hf_engine",
    out_dir="week2_out",
    sr=16000,              # all clips are resampled to this rate
    max_seconds=10.0,      # clips longer than this are cut
    f_lo=40.0,             # analysis band (Hz)
    f_hi=8000.0,
    n_bands=32,            # log-spaced spectrum bands
    split=(0.6, 0.2, 0.2), # train / calibration / test share of NORMAL clips (split by recording group)
    n_repeats=20,          # random re-splits (datasets are small, so average over many)
    target_fpr=0.05,       # false-alarm rate the threshold is calibrated for
    use_garage_in_train=False,  # add garage idle clips to the training normals of the Kaggle idle unit
    min_normals=12,        # skip a unit with fewer normal clips
    min_anoms=5,           # skip a unit with fewer faulty clips
    seed=0,
    demo=False,
    recompute=False,
)

# Kaggle class name -> (vehicle state, label)   label 0 = normal, 1 = faulty
KAGGLE_CLASSES = {
    "normal_brakes": ("brakes", 0), "worn_out_brakes": ("brakes", 1),
    "normal_engine_idle": ("idle", 0), "low_oil": ("idle", 1),
    "power_steering": ("idle", 1), "serpentine_belt": ("idle", 1),
    "normal_engine_startup": ("startup", 0), "dead_battery": ("startup", 1),
    "bad_ignition": ("startup", 1),
}
NORMAL_WORDS = {"normal", "healthy", "good", "ok"}

AUDIO_EXT = {".wav", ".flac", ".ogg", ".mp3", ".m4a"}


# %% 1. Manifest 
def _norm_name(s):
    return re.sub(r"[\s\-]+", "_", s.strip().lower())


def _group_id(stem):
    """Heuristic recording-group id: strip trailing chunk numbers so chunks of one recording stay together."""
    return re.sub(r"[_\-\s]*(chunk|part|seg)?[_\-\s]*\d+$", "", stem.lower()) or stem.lower()


def _list_audio(folder):
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in AUDIO_EXT)


def build_manifest(cfg):
    rows = []
    # garage: idle engines, no labels -> normal (assumption: cars were driven in, not diagnosed)
    for p in _list_audio(cfg["garage_dir"]) if Path(cfg["garage_dir"]).exists() else []:
        rows.append(dict(path=str(p), source="garage", state="idle", label=0, fault="normal",
                         group=f"garage_{p.stem}", synth=""))
    # kaggle: class folders
    if Path(cfg["kaggle_dir"]).exists():
        for p in _list_audio(cfg["kaggle_dir"]):
            cls = _norm_name(p.parent.name)
            if cls not in KAGGLE_CLASSES:
                continue
            state, label = KAGGLE_CLASSES[cls]
            rows.append(dict(path=str(p), source="kaggle", state=state, label=label, fault=cls,
                             group=f"kaggle_{cls}_{_group_id(p.stem)}", synth=""))
    # hf: folder name = label ("normal"/"healthy" -> normal, anything else -> faulty type)
    if Path(cfg["hf_dir"]).exists():
        for p in _list_audio(cfg["hf_dir"]):
            cls = _norm_name(p.parent.name)
            label = 0 if cls in NORMAL_WORDS else 1
            rows.append(dict(path=str(p), source="hf", state="all", label=label,
                             fault="normal" if label == 0 else cls,
                             group=f"hf_{_group_id(p.stem)}", synth=""))
    man = pd.DataFrame(rows)
    if cfg["demo"] or man.empty or not ((man.source != "garage") & (man.label == 1)).any():
        man = make_demo_manifest(man[man.source == "garage"] if not man.empty else man, cfg)
    return man.reset_index(drop=True)


def make_demo_manifest(garage, cfg):
    """Garage clips + SYNTHETIC faults. Only for testing that the pipeline runs. NOT science."""
    if garage is None or len(garage) == 0:
        raise SystemExit("No audio found. Put clips in the folders listed at the top of this file.")
    print("\n*** DEMO MODE: no labeled faulty data found -> adding SYNTHETIC faults to garage clips. "
          "Results below only prove the pipeline works. ***\n")
    rng = np.random.default_rng(cfg["seed"])
    g = garage.sample(frac=1.0, random_state=cfg["seed"]).reset_index(drop=True)
    n_fault = int(0.35 * len(g))
    kinds = ["belt_squeal", "knock", "rough"]
    rows = []
    for i, r in g.iterrows():
        r = r.to_dict()
        r["source"], r["state"] = "demo", "idle"
        if i < n_fault:
            kind = kinds[i % 3]
            r.update(label=1, fault=f"synthetic_{kind}", synth=f"{kind}:{rng.integers(1e9)}")
        rows.append(r)
    return pd.DataFrame(rows)


# %% 2. Audio loading + preprocessing 
def read_audio(path):
    """Return (mono float array, sample rate). Tries soundfile, then scipy, then librosa."""
    try:
        import soundfile as sf
        y, sr = sf.read(path, always_2d=False)
        return np.asarray(y, dtype=np.float64), sr
    except Exception:
        pass
    try:
        sr, y = wavfile.read(path)
        if y.dtype == np.uint8:
            y = (y.astype(np.float64) - 128) / 128
        elif np.issubdtype(y.dtype, np.integer):
            y = y.astype(np.float64) / np.iinfo(y.dtype).max
        return y.astype(np.float64), sr
    except Exception:
        import librosa
        y, sr = librosa.load(path, sr=None, mono=False)
        return (y.T if y.ndim > 1 else y).astype(np.float64), sr


def preprocess(y, sr_in, cfg):
    if y.ndim > 1:
        y = y.mean(axis=1)
    sr = cfg["sr"]
    if sr_in != sr:
        g = np.gcd(int(sr_in), int(sr))
        y = signal.resample_poly(y, sr // g, int(sr_in) // g)
    y = y[: int(cfg["max_seconds"] * sr)]
    y = y - np.mean(y)
    y = signal.sosfilt(signal.butter(2, 20, "hp", fs=sr, output="sos"), y)  # remove DC / rumble
    return y


def synth_fault(y, sr, spec):
    """SYNTHETIC faults for demo mode only."""
    kind, seed = spec.split(":")
    rng = np.random.default_rng(int(seed))
    n = len(y)
    t = np.arange(n) / sr
    rms = np.sqrt(np.mean(y ** 2)) + 1e-12
    if kind == "belt_squeal":      # warbling high-pitched tone
        f = rng.uniform(1800, 3200)
        phase = 2 * np.pi * f * np.cumsum(1 + 0.02 * np.sin(2 * np.pi * rng.uniform(3, 8) * t)) / sr
        env = 0.5 * (1 + np.sin(2 * np.pi * rng.uniform(1, 3) * t))
        return y + rms * np.sin(phase) * env
    if kind == "knock":            # periodic metallic clicks
        out = y.copy()
        bt = np.arange(int(0.01 * sr)) / sr
        burst = np.exp(-bt * 400) * np.sin(2 * np.pi * rng.uniform(1200, 2500) * bt)
        period = int(sr * rng.uniform(0.05, 0.12))
        for s in range(int(rng.integers(0, period)), n - len(burst), period):
            out[s:s + len(burst)] += 3 * rms * burst
        return out
    noise = signal.sosfilt(signal.butter(2, 1500, "hp", fs=sr, output="sos"), rng.standard_normal(n))
    return y + 0.8 * rms * noise / (np.std(noise) + 1e-12)   # "rough": raised high-frequency noise floor


def load_clip(row, cfg):
    y, sr_in = read_audio(row["path"])
    y = preprocess(y, sr_in, cfg)
    if row.get("synth"):
        y = synth_fault(y, cfg["sr"], row["synth"])
    return y


# %% 3. Features (frequency domain)
def mel_filterbank(sr, n_fft, n_mels=40, fmin=40.0, fmax=8000.0):
    h2m = lambda f: 2595 * np.log10(1 + f / 700)
    m2h = lambda m: 700 * (10 ** (m / 2595) - 1)
    hz = m2h(np.linspace(h2m(fmin), h2m(fmax), n_mels + 2))
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1))
    for m in range(1, n_mels + 1):
        l, c, r = bins[m - 1], bins[m], bins[m + 1]
        for k in range(l, c):
            fb[m - 1, k] = (k - l) / max(c - l, 1)
        for k in range(c, r):
            fb[m - 1, k] = (r - k) / max(r - c, 1)
    return fb


NFFT, HOP = 2048, 512


def extract(y, cfg):
    """Return (features dict, fine average spectrum in dB over the analysis band, band energy fractions)."""
    sr, lo, hi = cfg["sr"], cfg["f_lo"], cfg["f_hi"]
    y = y / (np.sqrt(np.mean(y ** 2)) + 1e-12)                 # unit RMS: removes microphone gain
    f, _, Z = signal.stft(y, fs=sr, nperseg=NFFT, noverlap=NFFT - HOP, window="hann")
    S = np.abs(Z) ** 2                                         # power spectrogram (freq x time)
    m = (f >= lo) & (f <= hi)
    fm, Sm = f[m], S[m]
    P = Sm.mean(axis=1) + 1e-12                                # average power spectrum
    Pdb = 10 * np.log10(P)
    feats = {}

    # (a) log-spaced band energies as a fraction of total -> spectrum "shape"
    edges = np.geomspace(lo, hi, cfg["n_bands"] + 1)
    bp = np.array([P[(fm >= a) & (fm < b)].sum() for a, b in zip(edges[:-1], edges[1:])])
    bp = bp / bp.sum()
    for i, v in enumerate(10 * np.log10(bp + 1e-12)):
        feats[f"band_{i:02d}"] = v

    # (b) spectral shape / noise floor
    c = (fm * P).sum() / P.sum()
    feats["shape_centroid"] = c
    feats["shape_bandwidth"] = np.sqrt(((fm - c) ** 2 * P).sum() / P.sum())
    feats["shape_rolloff85"] = fm[np.searchsorted(np.cumsum(P) / P.sum(), 0.85)]
    feats["shape_flatness"] = np.exp(np.mean(np.log(P))) / P.mean()
    feats["shape_noisefloor_db"] = np.percentile(Pdb, 10) - 10 * np.log10(P.sum())
    feats["shape_highband_ratio"] = P[fm > 2000].sum() / P.sum()

    # (c) peaks in the spectrum (new peaks / stronger peaks often mean a fault)
    pm = (fm >= lo) & (fm <= 4000)
    sm = signal.medfilt(Pdb[pm], 5)
    pk, props = signal.find_peaks(sm, prominence=6, distance=3)
    prom = props["prominences"]
    feats["peak_count"] = len(pk)
    feats["peak_max_prominence_db"] = prom.max() if len(pk) else 0.0
    feats["peak_mean_prominence_db"] = prom.mean() if len(pk) else 0.0
    feats["peak_top_freq_hz"] = fm[pm][pk[np.argmax(prom)]] if len(pk) else 0.0
    feats["peak_to_median_db"] = sm.max() - np.median(sm)

    # (d) time behaviour (needs more than a single Fourier spectrum)
    feats["temp_crest"] = np.max(np.abs(y))
    feats["temp_kurtosis"] = stats.kurtosis(y)
    feats["temp_zcr"] = np.mean(np.abs(np.diff(np.sign(y)))) / 2
    Sn = Sm / (Sm.sum(axis=0, keepdims=True) + 1e-12)
    flux = np.sqrt((np.diff(Sn, axis=1) ** 2).sum(axis=0)) if Sn.shape[1] > 1 else np.zeros(1)
    feats["temp_flux_mean"], feats["temp_flux_std"] = flux.mean(), flux.std()
    if len(y) > 512:
        env = np.sqrt(np.mean(np.lib.stride_tricks.sliding_window_view(y, 256)[::128] ** 2, axis=1))
        env = env - env.mean()
        ac = np.correlate(env, env, "full")[len(env) - 1:]
        ac = ac / (ac[0] + 1e-12)
        feats["temp_rhythm"] = ac[3:41].max() if len(ac) > 41 else 0.0   # regularity of engine pulses
    else:
        feats["temp_rhythm"] = 0.0

    # (e) MFCC mean/std (compact spectrum summary)
    fb = mel_filterbank(sr, NFFT, 40, lo, hi)
    logmel = np.log(fb @ S + 1e-10)
    n = logmel.shape[0]
    dct = np.cos(np.pi / n * (np.arange(n) + 0.5)[None, :] * np.arange(13)[:, None]) * np.sqrt(2 / n)
    mf = dct @ logmel
    for i in range(13):
        feats[f"mfcc_m{i:02d}"] = mf[i].mean()
        feats[f"mfcc_s{i:02d}"] = mf[i].std()
    return feats, Pdb.astype(np.float32), bp


def compute_features(man, cfg):
    cache = Path(cfg["out_dir"]) / "features_cache.pkl"
    key = [(r.path, r.synth) for r in man.itertuples()]
    if cache.exists() and not cfg["recompute"]:
        d = pickle.load(open(cache, "rb"))
        if d["key"] == key:
            return d["F"], d["SPEC"], d["BP"], d["freqs"]
    rows, spec, bp = [], [], []
    for i, r in man.iterrows():
        try:
            f, s, b = extract(load_clip(r, cfg), cfg)
        except Exception as e:
            print(f"  ! skipped {r['path']}: {e}")
            f, s, b = None, None, None
        rows.append(f); spec.append(s); bp.append(b)
        if (i + 1) % 50 == 0:
            print(f"  features {i + 1}/{len(man)}")
    ok = [i for i, f in enumerate(rows) if f is not None]
    if len(ok) < len(man):
        raise SystemExit(f"{len(man) - len(ok)} clips could not be read; fix or remove them and re-run.")
    F = pd.DataFrame(rows)
    freqs = np.fft.rfftfreq(NFFT, 1 / cfg["sr"])
    freqs = freqs[(freqs >= cfg["f_lo"]) & (freqs <= cfg["f_hi"])]
    d = dict(key=key, F=F, SPEC=np.vstack(spec), BP=np.vstack(bp), freqs=freqs)
    Path(cfg["out_dir"]).mkdir(parents=True, exist_ok=True)
    pickle.dump(d, open(cache, "wb"))
    return d["F"], d["SPEC"], d["BP"], d["freqs"]


# %% 4. Scoring: distance from "normal" + baselines 
METHODS = {
    # prof question: how do we measure distance / proximity from normal?
    "euclid": "Euclidean distance to normal mean (z-scored features)",
    "maha": "Mahalanobis distance (accounts for feature variance + correlation)",
    "knn": "mean distance to 5 nearest normal clips",
    "logspec_dist": "log-spectral distance to mean normal spectrum (dB)",
    "spec_emd": "Wasserstein (earth mover's) distance between spectra",
    "spec_kl": "symmetric KL divergence between spectra",
    # baselines required by the plan
    "pca_recon": "PCA reconstruction error (baseline)",
    "iforest": "Isolation Forest (baseline)",
    "ocsvm": "One-Class SVM (baseline)",
}
SPECTRUM_METHODS = {"logspec_dist", "spec_emd", "spec_kl"}


def _spec_dist(kind, p, ref, support):
    if kind == "logspec_dist":
        return np.sqrt(np.mean((10 * np.log10(p + 1e-12) - 10 * np.log10(ref + 1e-12)) ** 2))
    if kind == "spec_emd":
        return stats.wasserstein_distance(support, support, p, ref)
    e = 1e-12
    return np.sum(p * np.log((p + e) / (ref + e))) + np.sum(ref * np.log((ref + e) / (p + e)))


def score_method(name, tr, targets, X, BP, support, seed):
    """Fit on normal training clips `tr` (indices) and score each index array in `targets`."""
    if name in SPECTRUM_METHODS:
        ref = BP[tr].mean(axis=0)
        ref = ref / ref.sum()
        return [np.array([_spec_dist(name, BP[i], ref, support) for i in t]) for t in targets]
    sc = StandardScaler().fit(X[tr])
    Ztr = np.nan_to_num(sc.transform(X[tr]))
    Zs = [np.nan_to_num(sc.transform(X[t])) for t in targets]
    if name == "euclid":
        mu = Ztr.mean(axis=0)
        return [np.linalg.norm(Z - mu, axis=1) for Z in Zs]
    if name == "maha":
        lw = LedoitWolf().fit(Ztr)
        return [lw.mahalanobis(Z) for Z in Zs]
    if name == "knn":
        k = max(1, min(5, len(Ztr) - 1))
        nn = NearestNeighbors(n_neighbors=k).fit(Ztr)
        return [nn.kneighbors(Z)[0].mean(axis=1) for Z in Zs]
    if name == "pca_recon":
        pca = PCA(n_components=0.90, svd_solver="full").fit(Ztr)
        return [((Z - pca.inverse_transform(pca.transform(Z))) ** 2).sum(axis=1) for Z in Zs]
    if name == "iforest":
        m = IsolationForest(n_estimators=300, random_state=seed).fit(Ztr)
        return [-m.score_samples(Z) for Z in Zs]
    if name == "ocsvm":
        m = OneClassSVM(kernel="rbf", gamma="scale", nu=0.05).fit(Ztr)
        return [-m.decision_function(Z) for Z in Zs]
    raise ValueError(name)


# %% 5. Experiment for one unit (source + vehicle state) 
def split_groups(groups, rng, fr):
    ug = np.array(sorted(set(groups)))
    rng.shuffle(ug)
    a, b = int(fr[0] * len(ug)), int((fr[0] + fr[1]) * len(ug))
    return set(ug[:a]), set(ug[a:b]), set(ug[b:])


def pauc(y, s, max_fpr=0.1):
    return roc_auc_score(y, s, max_fpr=max_fpr)    # McClish-standardised partial AUC


def run_unit(unit, man, F, SPEC, BP, freqs, cfg, garage_idx):
    out = Path(cfg["out_dir"]) / unit
    out.mkdir(parents=True, exist_ok=True)
    X = np.nan_to_num(F.values.astype(float))
    support = np.log2(np.sqrt(np.geomspace(cfg["f_lo"], cfg["f_hi"], cfg["n_bands"] + 1)[:-1]
                              * np.geomspace(cfg["f_lo"], cfg["f_hi"], cfg["n_bands"] + 1)[1:]))
    idx = man.index[man.unit == unit].values
    norm_idx = idx[man.label.values[idx] == 0]
    anom_idx = idx[man.label.values[idx] == 1]
    faults = man.fault.values
    print(f"\n=== {unit}: {len(norm_idx)} normal clips, {len(anom_idx)} faulty clips "
          f"({', '.join(sorted(set(faults[anom_idx])))}) ===")

    rows, rep0, dom_rows = [], {}, []
    for r in range(cfg["n_repeats"]):
        rng = np.random.default_rng(cfg["seed"] + r)

        # Split normal clips into train / calibration / test.
        normal_groups = np.unique(man.group.values[norm_idx])

        if len(normal_groups) >= 3:
            # Preferred: keep recordings from the same group together.
            tr_g, ca_g, te_g = split_groups(
                man.group.values[norm_idx], rng, cfg["split"]
            )

            g = man.group.values
            tr = np.array([i for i in norm_idx if g[i] in tr_g])
            ca = np.array([i for i in norm_idx if g[i] in ca_g])
            te = np.array([i for i in norm_idx if g[i] in te_g])

        else:
            # Fallback: dataset does not provide enough distinct groups,
            # so split the individual normal recordings instead.
            shuffled = rng.permutation(norm_idx)

            n = len(shuffled)
            n_tr = int(cfg["split"][0] * n)
            n_ca = int(cfg["split"][1] * n)

            tr = shuffled[:n_tr]
            ca = shuffled[n_tr:n_tr + n_ca]
            te = shuffled[n_tr + n_ca:]

        if min(len(tr), len(ca), len(te)) < 2:
            continue
        tr_fit = np.concatenate([tr, garage_idx]) if (cfg["use_garage_in_train"] and len(garage_idx)) else tr
        targets = [ca, te, anom_idx] + ([garage_idx] if len(garage_idx) else [])
        for name in METHODS:
            sc = score_method(name, tr_fit, targets, X, BP, support, cfg["seed"] + r)
            s_ca, s_te, s_an = sc[0], sc[1], sc[2]
            y = np.r_[np.zeros(len(s_te)), np.ones(len(s_an))]
            s = np.r_[s_te, s_an]
            thr = np.quantile(s_ca, 1 - cfg["target_fpr"])
            row = dict(unit=unit, repeat=r, method=name, auc=roc_auc_score(y, s), pauc=pauc(y, s),
                       fpr=np.mean(s_te > thr), tpr=np.mean(s_an > thr))
            for ft in sorted(set(faults[anom_idx])):
                m = faults[anom_idx] == ft
                yy = np.r_[np.zeros(len(s_te)), np.ones(m.sum())]
                row[f"auc[{ft}]"] = roc_auc_score(yy, np.r_[s_te, s_an[m]])
            rows.append(row)
            if r == 0:
                rep0[name] = (s_ca, s_te, s_an, thr)
            if len(garage_idx) and not cfg["use_garage_in_train"]:
                s_ga = sc[3]
                yy = np.r_[np.zeros(len(s_te)), np.ones(len(s_ga))]
                dom_rows.append(dict(method=name, repeat=r,
                                     auc_garage_vs_labeled_normal=roc_auc_score(yy, np.r_[s_te, s_ga]),
                                     garage_flag_rate=np.mean(s_ga > thr), labeled_normal_flag_rate=np.mean(s_te > thr)))
    res = pd.DataFrame(rows)
    res.to_csv(out / "results_per_repeat.csv", index=False)

    # summary tables 

    print("\nDEBUG res columns:", res.columns.tolist())
    print("DEBUG res shape:", res.shape)
    print("DEBUG res:")
    print(res.head())

    summ = res.groupby("method").agg(auc=("auc", "mean"), auc_sd=("auc", "std"), pauc=("pauc", "mean"),
                                     fpr=("fpr", "mean"), tpr=("tpr", "mean")).reindex(list(METHODS)).round(3)
    summ.insert(0, "what_it_is", pd.Series(METHODS))
    summ.to_csv(out / "results_overall.csv")
    fcols = [c for c in res.columns if c.startswith("auc[")]
    if fcols:
        res.groupby("method")[fcols].mean().reindex(list(METHODS)).round(3).to_csv(out / "results_by_fault.csv")
    print(f"\nBaseline results for {unit} (mean over {res.repeat.nunique()} random splits; "
          f"threshold calibrated for {cfg['target_fpr']:.0%} false alarms):")
    print(summ.drop(columns="what_it_is").to_string())
    if dom_rows:
        dom = pd.DataFrame(dom_rows).groupby("method").mean(numeric_only=True).drop(columns="repeat").round(3)
        dom.to_csv(out / "domain_gap_check.csv")
        print("\nDomain-gap check (garage clips scored by a model trained on this dataset's normals).\n"
              "AUC near 0.5 and similar flag rates = garage looks like normal here; "
              "AUC near 1 = the model mostly detects the recording setup, not faults:")
        print(dom.to_string())

    # which characteristics separate normal from faulty?  
    feat_rows = []
    for j, col in enumerate(F.columns):
        a, b = X[norm_idx, j], X[anom_idx, j]
        auc = roc_auc_score(np.r_[np.zeros(len(a)), np.ones(len(b))], np.r_[a, b])
        feat_rows.append(dict(feature=col, group=col.split("_")[0], auc=round(auc, 3),
                              separation=round(abs(auc - 0.5) * 2, 3),
                              faulty_vs_normal="higher" if np.median(b) > np.median(a) else "lower"))
    fr = pd.DataFrame(feat_rows).sort_values("separation", ascending=False)
    fr.to_csv(out / "feature_ranking.csv", index=False)
    print("\nTop characteristics separating normal from faulty (separation: 0 = none, 1 = perfect):")
    print(fr.head(12).to_string(index=False))

    # feature-group ablation with Mahalanobis distance
    grp_rows = []
    for gname in ["band", "shape", "peak", "temp", "mfcc"]:
        cols = [j for j, c in enumerate(F.columns) if c.startswith(gname + "_")]
        aucs = []
        for r in range(min(cfg["n_repeats"], 10)):
            rng = np.random.default_rng(cfg["seed"] + r)
            tr_g, _, te_g = split_groups(man.group.values[norm_idx], rng, cfg["split"])
            tr = np.array([i for i in norm_idx if man.group.values[i] in tr_g])
            te = np.array([i for i in norm_idx if man.group.values[i] in te_g])
            if min(len(tr), len(te)) < 2:
                continue
            sc = StandardScaler().fit(X[tr][:, cols])
            lw = LedoitWolf().fit(np.nan_to_num(sc.transform(X[tr][:, cols])))
            s_te = lw.mahalanobis(np.nan_to_num(sc.transform(X[te][:, cols])))
            s_an = lw.mahalanobis(np.nan_to_num(sc.transform(X[anom_idx][:, cols])))
            aucs.append(roc_auc_score(np.r_[np.zeros(len(s_te)), np.ones(len(s_an))], np.r_[s_te, s_an]))
        grp_rows.append(dict(feature_group=gname, n_features=len(cols), mahalanobis_auc=round(np.mean(aucs), 3)))
    grp = pd.DataFrame(grp_rows)
    grp.to_csv(out / "feature_group_ablation.csv", index=False)
    print("\nFeature-group ablation (Mahalanobis AUC using only that group):")
    print(grp.to_string(index=False))

    make_plots(unit, man, F, SPEC, freqs, X, norm_idx, anom_idx, rep0, summ, fr, cfg, out)
    return summ


# %% 6. Plots 
def make_plots(unit, man, F, SPEC, freqs, X, norm_idx, anom_idx, rep0, summ, fr, cfg, out):
    # (1) average spectra: normal vs each fault type
    fig, ax = plt.subplots(figsize=(9, 4.5))
    lo, hi = np.percentile(SPEC[norm_idx], [10, 90], axis=0)
    ax.fill_between(freqs, lo, hi, color="tab:blue", alpha=0.2, label="normal (10-90%)")
    ax.plot(freqs, SPEC[norm_idx].mean(axis=0), color="tab:blue", lw=2, label="normal (mean)")
    for k, ft in enumerate(sorted(set(man.fault.values[anom_idx]))):
        m = anom_idx[man.fault.values[anom_idx] == ft]
        ax.plot(freqs, SPEC[m].mean(axis=0), lw=1.3, label=f"{ft} (mean)", color=f"C{k + 1}")
    ax.set_xscale("log"); ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("Power (dB, RMS-normalised clips)")
    ax.set_title(f"{unit}: average spectrum, normal vs faulty"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "fig1_average_spectra.png", dpi=130); plt.close(fig)

    # (2) example spectrograms
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, i, ttl in [(axs[0], norm_idx[0], "normal"), (axs[1], anom_idx[0], man.fault.values[anom_idx[0]])]:
        y = load_clip(man.iloc[i], cfg)
        f, t, Sxx = signal.spectrogram(y / (np.std(y) + 1e-12), cfg["sr"], nperseg=NFFT, noverlap=NFFT - HOP)
        ax.pcolormesh(t, f, 10 * np.log10(Sxx + 1e-12), shading="auto", vmin=-60, vmax=20)
        ax.set_ylim(0, 8000); ax.set_title(ttl); ax.set_xlabel("Time (s)")
    axs[0].set_ylabel("Frequency (Hz)")
    fig.suptitle(f"{unit}: example spectrograms"); fig.tight_layout()
    fig.savefig(out / "fig2_spectrograms.png", dpi=130); plt.close(fig)

    # (3) ROC curves (first random split)
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    for name, (s_ca, s_te, s_an, thr) in rep0.items():
        yy = np.r_[np.zeros(len(s_te)), np.ones(len(s_an))]
        fp, tp, _ = roc_curve(yy, np.r_[s_te, s_an])
        ax.plot(fp, tp, label=f"{name} ({summ.loc[name, 'auc']:.2f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8); ax.set_xlabel("False alarm rate"); ax.set_ylabel("Fault detection rate")
    ax.set_title(f"{unit}: ROC (legend = mean AUC)"); ax.legend(fontsize=7); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "fig3_roc.png", dpi=130); plt.close(fig)

    # (4) score histogram + threshold for the best method
    best = summ["auc"].idxmax()
    s_ca, s_te, s_an, thr = rep0[best]
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.histogram_bin_edges(np.r_[s_te, s_an], bins=30)
    ax.hist(s_te, bins, alpha=0.6, label="normal (test)"); ax.hist(s_an, bins, alpha=0.6, label="faulty (test)")
    ax.axvline(thr, color="k", ls="--", label=f"threshold ({cfg['target_fpr']:.0%} false alarms)")
    ax.set_xlabel(f"anomaly score ({best})"); ax.set_ylabel("clips"); ax.legend()
    ax.set_title(f"{unit}: binary decision with {best}")
    fig.tight_layout(); fig.savefig(out / "fig4_score_histogram.png", dpi=130); plt.close(fig)

    # (5) top separating characteristics
    top = fr.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top.feature, top.separation, color=["tab:red" if d == "higher" else "tab:blue" for d in top.faulty_vs_normal])
    ax.set_xlabel("separation (0 = none, 1 = perfect)  red: higher when faulty, blue: lower when faulty")
    ax.set_title(f"{unit}: which characteristics separate faulty from normal")
    fig.tight_layout(); fig.savefig(out / "fig5_top_characteristics.png", dpi=130); plt.close(fig)


# %% 7. Main 
def main(cfg):
    Path(cfg["out_dir"]).mkdir(parents=True, exist_ok=True)
    man = build_manifest(cfg)
    man["unit"] = np.where(man.source == "kaggle", "kaggle_" + man.state,
                           np.where(man.source == "garage", "garage", man.source))
    print("Clips found:")
    print(man.groupby(["unit", "fault"]).size().to_string())
    man.to_csv(Path(cfg["out_dir"]) / "manifest.csv", index=False)

    print("\nExtracting features (cached after the first run)...")
    F, SPEC, BP, freqs = compute_features(man, cfg)
    garage_idx = man.index[man.source == "garage"].values

    all_summ = {}
    for unit in [u for u in man.unit.unique() if u != "garage"]:
        sub = man[man.unit == unit]
        n0, n1 = (sub.label == 0).sum(), (sub.label == 1).sum()
        if n0 < cfg["min_normals"] or n1 < cfg["min_anoms"]:
            print(f"\n(skipping {unit}: {n0} normal / {n1} faulty clips is too few)")
            continue
        gi = garage_idx if (unit == "kaggle_idle" or unit == "hf") else np.array([], dtype=int)
        all_summ[unit] = run_unit(unit, man, F, SPEC, BP, freqs, cfg, gi)
    if not all_summ:
        print("\nNothing to evaluate yet: add labeled faulty data (Kaggle / Hugging Face) or run with --demo.")
    print(f"\nAll tables and figures are in: {cfg['out_dir']}/<unit>/")


# %% 8. Optional: export the Hugging Face dataset into folders 
def export_hf(out_dir="data/hf_engine", repo="RashmiKarunarathne/MyDataSet"):
    """Download the HF engine-sound set and write clips into normal/ and <fault>/ folders.
    The viewer only shows an 'audio' column, so labels may live in the FILE PATHS. This prints samples
    so you can check and, if needed, edit `infer_label` below. Needs: pip install datasets"""
    from datasets import Audio, load_dataset
    ds = load_dataset(repo, split="train").cast_column("audio", Audio(decode=False))
    print(ds); print("columns:", ds.column_names)
    print("sample paths:", [ds[i]["audio"]["path"] for i in range(min(8, len(ds)))])

    def infer_label(ex, path):
        for c in ds.column_names:                      # use a label column if one exists
            if c != "audio" and isinstance(ex[c], str):
                return _norm_name(ex[c])
        p = path.lower()
        if any(w in p for w in ["faulty", "defect", "fault"]):
            for ft in ["misfire", "tappet", "belt"]:
                if ft in p:
                    return ft
            return "faulty"
        if any(w in p for w in ["normal", "healthy"]):
            return "normal"
        return "unlabeled"

    counts = {}
    for i, ex in enumerate(ds):
        a = ex["audio"]
        name = Path(a["path"] or f"clip_{i}.wav").name
        lab = infer_label(ex, a["path"] or "")
        d = Path(out_dir) / lab
        d.mkdir(parents=True, exist_ok=True)
        (d / name).write_bytes(a["bytes"])
        counts[lab] = counts.get(lab, 0) + 1
    print("exported:", counts, "-> if you see 'unlabeled', open the dataset page and adjust infer_label().")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--garage"); ap.add_argument("--kaggle"); ap.add_argument("--hf"); ap.add_argument("--out")
    ap.add_argument("--demo", action="store_true", help="add SYNTHETIC faults to garage clips (pipeline test only)")
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--repeats", type=int)
    a, _ = ap.parse_known_args()
    for k_cfg, v in [("garage_dir", a.garage), ("kaggle_dir", a.kaggle), ("hf_dir", a.hf), ("out_dir", a.out),
                     ("n_repeats", a.repeats)]:
        if v is not None:
            CFG[k_cfg] = v
    CFG["demo"] = a.demo
    CFG["recompute"] = a.recompute
    main(CFG)
