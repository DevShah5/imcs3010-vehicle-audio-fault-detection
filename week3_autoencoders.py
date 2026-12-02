"""
Week 3: autoencoders, PCA equivalence, wavelets (NORMAL vs ABNORMAL VEHICLE sounds)
===================================================================================
Put this file in the SAME folder as week2_pipeline.py (it re-uses its manifest, features and splits).

What it does
------------
1. Cuts every clip into windows of log-mel spectrogram (64 mel bands x 32 frames ~ 1 s), split by
   recording group BEFORE windowing so windows of one clip never sit on both sides of a split.
   Uses the SAME random splits as Week 2 (same seeds), so the tables are directly comparable.
2. Math core: trains a LINEAR autoencoder and checks it matches PCA (Principal Component Analysis)
     - reconstruction error  vs  sum of the discarded eigenvalues (Eckart-Young)
     - learned subspace vs PCA subspace (principal angles)
3. Scores windows with: PCA residual Q, Hotelling T^2, T^2+Q combined, linear AE, dense AE
   (bottleneck sweep r), optional conv AE (needs PyTorch), plus the Week 2 baselines
   (Euclidean, Mahalanobis, kNN, PCA, Isolation Forest, One-Class SVM) and wavelet features.
4. A clip's score = mean of its window scores. Threshold = 95th percentile of held-out NORMAL clips.
5. Reports ROC-AUC, partial AUC, TPR at the calibrated threshold, effect size d' = sqrt(2)*Phi^-1(AUC),
   per-fault AUC, the AUC-vs-bottleneck curve, and reconstruction-error heatmaps (which frequencies look wrong).

Run
---
python week3_autoencoders.py --demo --fast     # 1-2 minutes, SYNTHETIC faults, checks that everything runs
python week3_autoencoders.py                   # real data (same folders as Week 2); roughly 30-40 min PER DATASET on a CPU
                                               # (one split takes ~6-7 min; lower n_seeds / n_repeats in C3 to shorten)
python week3_autoencoders.py --conv            # also train the conv AE (needs: pip install torch)

Only needs numpy, scipy, scikit-learn, pandas, matplotlib. PyTorch is optional (conv AE only).
Never tune anything on the faulty clips: r_main below is fixed in advance; the sweep is for analysis.
"""

# %% Imports ---------------------------------------------------------------------
import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal, stats
from scipy.linalg import subspace_angles
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPRegressor

import week2_pipeline as w2

# %% Configuration -----------------------------------------------------------------
C3 = dict(
    n_mels=64, frames=32, stride=16,    # window = 64 mel bands x 32 frames (~1 s), 50% overlap
    r_main=16,                          # bottleneck used in the main table (fixed in advance!)
    r_list=(2, 4, 8, 16, 32, 64),       # bottleneck sweep
    lin_r=(4, 16),                      # bottlenecks for the linear-AE / PCA equivalence check
    lin_steps=2500, lin_lr=3e-3,
    pca_var=0.90,                       # PCA keeps components explaining 90% of variance
    dense_hidden=256, dense_iter=300, n_seeds=3,
    n_repeats=5,                        # random re-splits (same seeds as Week 2)
    use_conv=False, conv_epochs=60,
    n_wavelet_scales=24,
)


def fast_mode(c3):
    c3.update(r_list=(4, 16), lin_r=(4, 16), lin_steps=1200, dense_iter=80, n_seeds=1, n_repeats=2)


# %% 1. Windows -----------------------------------------------------------------------
def clip_windows(y, cfg):
    """Log-mel windows of one clip -> array (n_windows, n_mels * frames)."""
    sr = cfg["sr"]
    y = y / (np.sqrt(np.mean(y ** 2)) + 1e-12)                          # unit RMS (removes mic gain)
    _, _, Z = signal.stft(y, fs=sr, nperseg=w2.NFFT, noverlap=w2.NFFT - w2.HOP, window="hann")
    S = np.abs(Z) ** 2
    fb = w2.mel_filterbank(sr, w2.NFFT, C3["n_mels"], cfg["f_lo"], cfg["f_hi"])
    L = np.log(fb @ S + 1e-10)                                           # (n_mels, T)
    W = C3["frames"]
    if L.shape[1] < W:
        L = np.pad(L, ((0, 0), (0, W - L.shape[1])), mode="wrap")
    return np.stack([L[:, s:s + W].ravel() for s in range(0, L.shape[1] - W + 1, C3["stride"])])


def wavelet_features(y, cfg):
    """Complex-Morlet scalogram summary: per centre frequency, log mean power and peakiness over time.
    Peakiness (max/mean of |W|^2) is high for short bursts such as knocks."""
    sr, n = cfg["sr"], len(y)
    y = y / (np.sqrt(np.mean(y ** 2)) + 1e-12)
    Y = np.fft.fft(y)
    omega = 2 * np.pi * np.fft.fftfreq(n, 1 / sr)
    w0 = 6.0
    feats = []
    for f in np.geomspace(cfg["f_lo"], cfg["f_hi"] * 0.75, C3["n_wavelet_scales"]):
        s = w0 / (2 * np.pi * f)                                          # scale for centre frequency f
        psi_hat = np.exp(-0.5 * (s * omega - w0) ** 2) * (omega > 0)
        P = np.abs(np.fft.ifft(Y * psi_hat)) ** 2
        P = P[len(P) // 20: -len(P) // 20] if len(P) > 40 else P         # drop edge effects
        feats += [np.log10(P.mean() + 1e-12), np.log10(P.max() / (P.mean() + 1e-12))]
    return np.array(feats)


def compute_windows(man, cfg):
    cache = Path(cfg["out_dir"]) / "windows_cache.pkl"
    key = (tuple((r.path, r.synth) for r in man.itertuples()), C3["n_mels"], C3["frames"], C3["stride"],
           C3["n_wavelet_scales"])
    if cache.exists() and not cfg["recompute"]:
        d = pickle.load(open(cache, "rb"))
        if d["key"] == key:
            return d["WIN"], d["WF"]
    WIN, WF = [], []
    for i, r in man.iterrows():
        y = w2.load_clip(r, cfg)
        WIN.append(clip_windows(y, cfg).astype(np.float32))
        WF.append(wavelet_features(y, cfg))
        if (i + 1) % 50 == 0:
            print(f"  windows {i + 1}/{len(man)}")
    d = dict(key=key, WIN=WIN, WF=np.vstack(WF)) 
    pickle.dump(d, open(cache, "wb"))
    return d["WIN"], d["WF"]


# %% 2. PCA, T^2, Q and the linear autoencoder (the math core) --------------------------
class PCAModel:
    """PCA on standardised windows. lam = eigenvalues of the covariance (1/n normalisation)."""

    def __init__(self, X):
        self.mu = X.mean(axis=0)
        Xc = X - self.mu
        U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
        self.V = Vt.T                                   # (D, k) principal directions
        self.lam = s ** 2 / len(X)                      # variance along each direction
        self.n = len(X)

    def r_for_variance(self, frac):
        return int(min(np.searchsorted(np.cumsum(self.lam) / self.lam.sum(), frac) + 1, len(self.lam)))

    def Q(self, X, r):                                  # squared residual outside the r-dim subspace
        Xc = X - self.mu
        Z = Xc @ self.V[:, :r]
        return (Xc ** 2).sum(axis=1) - (Z ** 2).sum(axis=1)

    def T2(self, X, r):                                 # Hotelling T^2 inside the subspace
        Z = (X - self.mu) @ self.V[:, :r]
        return (Z ** 2 / np.maximum(self.lam[:r], 1e-8)).sum(axis=1)

    def theory_mse(self, r):                            # Eckart-Young: mean residual = sum of discarded eigenvalues
        return float(self.lam[r:].sum())


def train_linear_ae(X, r, steps, lr, seed):
    """Full-batch Adam on  mean ||X We Wd - X||^2  (no bias, no nonlinearity)."""
    rng = np.random.default_rng(seed)
    n, D = X.shape
    X = X.astype(np.float32)
    We = (rng.standard_normal((D, r)) / np.sqrt(D)).astype(np.float32)
    Wd = (rng.standard_normal((r, D)) / np.sqrt(D)).astype(np.float32)
    m = [np.zeros_like(We), np.zeros_like(Wd)]
    v = [np.zeros_like(We), np.zeros_like(Wd)]
    b1, b2, eps = 0.9, 0.999, 1e-8
    for t in range(1, steps + 1):
        Z = X @ We
        R = Z @ Wd - X
        g = [(2 / n) * (X.T @ (R @ Wd.T)), (2 / n) * (Z.T @ R)]
        for k, P in enumerate((We, Wd)):
            m[k] = b1 * m[k] + (1 - b1) * g[k]
            v[k] = b2 * v[k] + (1 - b2) * g[k] ** 2
            P -= lr * (m[k] / (1 - b1 ** t)) / (np.sqrt(v[k] / (1 - b2 ** t)) + eps)
    return We, Wd


# %% 3. Dense and conv autoencoders -------------------------------------------------------
def train_dense_ae(X, r, seed):
    h = C3["dense_hidden"]
    mlp = MLPRegressor(hidden_layer_sizes=(h, r, h), activation="relu", solver="adam", learning_rate_init=1e-3,
                       alpha=1e-4, max_iter=C3["dense_iter"], early_stopping=True, validation_fraction=0.1,
                       n_iter_no_change=15, batch_size=min(128, len(X)), random_state=seed)
    mlp.fit(X, X)
    return mlp


def train_conv_ae(X, r, seed):
    """Optional conv autoencoder (PyTorch). NOTE: written for 64x32 windows; not run in the sandbox this
    script was prepared in (no PyTorch there), so check it on a small run first."""
    import torch 
    from torch import nn
    assert C3["n_mels"] == 64 and C3["frames"] == 32, "conv AE is written for 64x32 windows"
    torch.manual_seed(seed)

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            s.enc = nn.Sequential(nn.Conv2d(1, 16, 3, 2, 1), nn.ReLU(), nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(),
                                  nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(), nn.Flatten(), nn.Linear(64 * 8 * 4, r))
            s.dec_fc = nn.Linear(r, 64 * 8 * 4)
            s.dec = nn.Sequential(nn.ReLU(), nn.ConvTranspose2d(64, 32, 3, 2, 1, output_padding=1), nn.ReLU(),
                                  nn.ConvTranspose2d(32, 16, 3, 2, 1, output_padding=1), nn.ReLU(),
                                  nn.ConvTranspose2d(16, 1, 3, 2, 1, output_padding=1))

        def forward(s, x):
            return s.dec(s.dec_fc(s.enc(x)).view(-1, 64, 8, 4))

    X4 = torch.tensor(X.reshape(-1, 1, C3["n_mels"], C3["frames"]), dtype=torch.float32)
    perm = torch.randperm(len(X4))
    nv = max(1, len(X4) // 10)
    val, trn = X4[perm[:nv]], X4[perm[nv:]]
    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5) 
    best, best_state = 1e9, None
    for ep in range(C3["conv_epochs"]):
        net.train()
        for b in torch.randperm(len(trn)).split(64):
            opt.zero_grad()
            loss = ((net(trn[b]) - trn[b]) ** 2).mean()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = ((net(val) - val) ** 2).mean().item()
        if vl < best:
            best, best_state = vl, {k: t.clone() for k, t in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.eval()

    def predict(W):
        with torch.no_grad():
            t = torch.tensor(W.reshape(-1, 1, C3["n_mels"], C3["frames"]), dtype=torch.float32)
            return net(t).numpy().reshape(len(W), -1)

    return predict


# %% 4. Evaluation helpers ---------------------------------------------------------------------
def dprime(auc):
    return float(np.sqrt(2) * stats.norm.ppf(np.clip(auc, 1e-3, 1 - 1e-3)))


def evaluate(s_ca, s_te, s_an, fault_of_anom, target_fpr):
    y = np.r_[np.zeros(len(s_te)), np.ones(len(s_an))]
    s = np.r_[s_te, s_an]
    thr = np.quantile(s_ca, 1 - target_fpr)
    row = dict(auc=roc_auc_score(y, s), pauc=w2.pauc(y, s), fpr=float(np.mean(s_te > thr)),
               tpr=float(np.mean(s_an > thr)))
    row["dprime"] = dprime(row["auc"])
    for ft in sorted(set(fault_of_anom)):
        m = np.asarray(fault_of_anom) == ft
        row[f"auc[{ft}]"] = roc_auc_score(np.r_[np.zeros(len(s_te)), np.ones(m.sum())], np.r_[s_te, s_an[m]])
    return row


# %% 5. One unit (dataset or vehicle state) ---------------------------------------------------------
def run_unit(unit, man, F, WIN, WF, cfg):
    out = Path(cfg["out_dir"]) / unit
    out.mkdir(parents=True, exist_ok=True)
    Xall = np.nan_to_num(F.values.astype(float))
    # score_cols = [j for j, c in enumerate(F.columns) if c.split("_")[0] in cfg["score_groups"]]
    score_cols = list(range(F.shape[1]))
    Xc = Xall[:, score_cols]
    idx = man.index[man.unit == unit].values
    norm_idx = idx[man.label.values[idx] == 0]
    anom_idx = idx[man.label.values[idx] == 1]
    fault_of_anom = man.fault.values[anom_idx]
    print(f"\n=== {unit}: {len(norm_idx)} normal clips, {len(anom_idx)} faulty clips "
          f"({', '.join(sorted(set(fault_of_anom)))}) ===")
    n_win = sum(len(WIN[i]) for i in idx)
    print(f"    {n_win} windows of {C3['n_mels']}x{C3['frames']} in this unit")

    rows, equiv = [], []
    keep = {}
    for rep in range(C3["n_repeats"]):
        rng = np.random.default_rng(cfg["seed"] + rep)                  # same seeds/splits as Week 2
        if len(np.unique(man.group.values[norm_idx])) >= 3:
            tr_g, ca_g, te_g = w2.split_groups(man.group.values[norm_idx], rng, cfg["split"])
            g = man.group.values
            tr = np.array([i for i in norm_idx if g[i] in tr_g])
            ca = np.array([i for i in norm_idx if g[i] in ca_g])
            te = np.array([i for i in norm_idx if g[i] in te_g])
        else:                                   # too few recording groups: split individual clips (as in Week 2)
            shuffled = rng.permutation(norm_idx)
            n_tr = int(cfg["split"][0] * len(shuffled))
            n_ca = int(cfg["split"][1] * len(shuffled))
            tr, ca, te = shuffled[:n_tr], shuffled[n_tr:n_tr + n_ca], shuffled[n_tr + n_ca:]
        if min(len(tr), len(ca), len(te)) < 2:
            continue
        print(f"  split {rep + 1}/{C3['n_repeats']}: train {len(tr)}  calib {len(ca)}  test {len(te)} normal clips")

        # --- window data, standardised with TRAINING statistics only ---
        Wtr_raw = np.vstack([WIN[i] for i in tr]).astype(np.float64)
        mu, sd = Wtr_raw.mean(axis=0), Wtr_raw.std(axis=0) + 1e-6
        std = lambda W: (np.asarray(W, dtype=np.float64) - mu) / sd
        Wtr = std(Wtr_raw)

        def clip_scores(window_scorer, clips):
            return np.array([window_scorer(std(WIN[i])).mean() for i in clips])

        def record(method, scorer, r=None, seed=None):
            row = evaluate(clip_scores(scorer, ca), clip_scores(scorer, te), clip_scores(scorer, anom_idx),
                           fault_of_anom, cfg["target_fpr"])
            rows.append(dict(unit=unit, repeat=rep, method=method, r=r, seed=seed, **row))

        # --- Week 2 baselines on clip-level features (same train clips) ---
        for name in ["euclid", "maha", "knn", "pca_recon", "iforest", "ocsvm"]:
            s_ca, s_te, s_an = w2.score_method(name, tr, [ca, te, anom_idx], Xc, None, None, cfg["seed"] + rep)
            rows.append(dict(unit=unit, repeat=rep, method=name, r=None, seed=None,
                             **evaluate(s_ca, s_te, s_an, fault_of_anom, cfg["target_fpr"])))
        # --- wavelet features, same detectors ---
        for name in ["maha", "iforest"]:
            s_ca, s_te, s_an = w2.score_method(name, tr, [ca, te, anom_idx], WF, None, None, cfg["seed"] + rep)
            rows.append(dict(unit=unit, repeat=rep, method=f"{name}_wavelet", r=None, seed=None,
                             **evaluate(s_ca, s_te, s_an, fault_of_anom, cfg["target_fpr"]))) 

        # --- PCA family on windows: Q (residual), T^2, combined ---
        pm = PCAModel(Wtr)
        r90 = pm.r_for_variance(C3["pca_var"])
        q_tr, t_tr = pm.Q(Wtr, r90), pm.T2(Wtr, r90)
        qn, tn = np.quantile(q_tr, 0.95) + 1e-9, np.quantile(t_tr, 0.95) + 1e-9
        record("pca_Q", lambda W: pm.Q(W, r90), r90)
        record("pca_T2", lambda W: pm.T2(W, r90), r90)
        record("pca_T2+Q", lambda W: pm.T2(W, r90) / tn + pm.Q(W, r90) / qn, r90)
        for r in C3["r_list"]:
            if r < min(Wtr.shape):
                record("pca_Q@r", lambda W, r=r: pm.Q(W, r), r)

        # --- linear AE vs PCA (equivalence) ---
        for r in C3["lin_r"]:
            if r >= min(Wtr.shape):
                continue
            We, Wd = train_linear_ae(Wtr - pm.mu, r, C3["lin_steps"], C3["lin_lr"], cfg["seed"] + rep)
            lin = lambda W, We=We, Wd=Wd: (((W - pm.mu) - (W - pm.mu) @ We @ Wd) ** 2).sum(axis=1)
            ae_mse = float(lin(Wtr).mean())
            pca_mse = float(pm.Q(Wtr, r).mean())
            equiv.append(dict(unit=unit, repeat=rep, r=r, pca_mse=pca_mse, theory_sum_discarded_eigs=pm.theory_mse(r),
                              linear_ae_mse=ae_mse, ratio_ae_over_pca=ae_mse / pca_mse,
                              max_principal_angle_deg=float(np.degrees(subspace_angles(pm.V[:, :r], Wd.T).max()))))
            record("linear_ae", lin, r)

        # --- dense AE sweep ---
        for r in C3["r_list"]:
            for sd_i in range(C3["n_seeds"]):
                mlp = train_dense_ae(Wtr, r, cfg["seed"] + 100 * rep + sd_i)
                record("dense_ae", lambda W, m=mlp: ((W - m.predict(W)) ** 2).mean(axis=1), r, sd_i)
                if rep == 0 and sd_i == 0 and r == C3["r_main"]:
                    keep["dense"] = (mlp, std, tr, te) 
        # --- optional conv AE at r_main ---
        if C3["use_conv"]:
            try:
                pred = train_conv_ae(Wtr, C3["r_main"], cfg["seed"] + rep)
                record("conv_ae", lambda W: ((W - pred(W)) ** 2).mean(axis=1), C3["r_main"], 0)
            except Exception as e:
                print(f"  ! conv AE skipped: {e}")
                C3["use_conv"] = False

    res = pd.DataFrame(rows)
    res.to_csv(out / "week3_results_per_run.csv", index=False)
    pd.DataFrame(equiv).to_csv(out / "week3_pca_equivalence.csv", index=False)

    # ---- main table: pre-specified r_main for the r-dependent methods ----
    main_rows = res[(res.r.isna()) | (res.method.isin(["pca_Q", "pca_T2", "pca_T2+Q"])) |
                    ((res.r == C3["r_main"]) & res.method.isin(["linear_ae", "dense_ae", "conv_ae"]))]
    per_rep = main_rows.groupby(["method", "repeat"]).mean(numeric_only=True).reset_index()   # average seeds first
    table = per_rep.groupby("method").agg(auc=("auc", "mean"), auc_sd=("auc", "std"), pauc=("pauc", "mean"),
                                          tpr_at_cal_thr=("tpr", "mean"), fpr=("fpr", "mean"),
                                          dprime=("dprime", "mean")).round(3)
    order = ["euclid", "maha", "knn", "pca_recon", "iforest", "ocsvm", "maha_wavelet", "iforest_wavelet",
             "pca_Q", "pca_T2", "pca_T2+Q", "linear_ae", "dense_ae", "conv_ae"]
    table = table.reindex([m for m in order if m in table.index])
    table.to_csv(out / "week3_main_table.csv")
    print(f"\nMain comparison for {unit} (mean over {res.repeat.nunique()} splits; threshold = 95th pct of normal "
          f"calibration clips; AE/linear methods at r={C3['r_main']}):")
    print(table.to_string())

    fcols = [c for c in res.columns if c.startswith("auc[")]
    if fcols:
        bf = per_rep.groupby("method")[fcols].mean().reindex(table.index).round(3)
        bf.to_csv(out / "week3_by_fault.csv")
        print("\nAUC by fault type:")
        print(bf.to_string())

    # ---- bottleneck sweep ----
    sweep = res[res.method.isin(["pca_Q@r", "linear_ae", "dense_ae"]) & res.r.notna()]
    sw = sweep.groupby(["method", "repeat", "r"]).mean(numeric_only=True).reset_index() \
        .groupby(["method", "r"]).agg(auc=("auc", "mean"), sd=("auc", "std")).reset_index()
    sw.to_csv(out / "week3_bottleneck_sweep.csv", index=False)
    print("\nBottleneck sweep (AUC):")
    print(sw.pivot(index="r", columns="method", values="auc").round(3).to_string())

    eq = pd.DataFrame(equiv)
    if len(eq):
        e = eq.groupby("r").mean(numeric_only=True).drop(columns="repeat").round(4)
        print("\nLinear AE vs PCA (training windows). Theory: ratio -> 1, angle -> 0, "
              "PCA error = sum of discarded eigenvalues:")
        print(e.to_string())

    make_plots(unit, man, WIN, sw, keep, anom_idx, te if "dense" in keep else None, cfg, out)
    return table


# %% 6. Plots --------------------------------------------------------------------------------------
def make_plots(unit, man, WIN, sw, keep, anom_idx, _, cfg, out):
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for m, lab in [("pca_Q@r", "PCA residual"), ("linear_ae", "linear AE"), ("dense_ae", "dense AE")]:
        d = sw[sw.method == m]
        if len(d):
            ax.errorbar(d.r, d.auc, yerr=d["sd"].fillna(0), marker="o", capsize=3, label=lab)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("bottleneck size r")
    ax.set_ylabel("ROC-AUC")
    ax.axhline(0.5, color="k", ls=":", lw=0.8)
    ax.set_title(f"{unit}: detection vs bottleneck size")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "fig6_bottleneck_curve.png", dpi=130)
    plt.close(fig)

    if "dense" in keep:                         # where in frequency/time does the model see something wrong?
        mlp, std, tr, te = keep["dense"]
        pairs = [("normal (test clip)", te[0]), (str(man.fault.values[anom_idx[0]]), anom_idx[0])]
        fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        vmax = 0
        maps = []
        for _, i in pairs:
            Wc = std(WIN[i])
            err = ((Wc - mlp.predict(Wc)) ** 2).reshape(len(Wc), C3["n_mels"], C3["frames"]).mean(axis=0)
            maps.append(err)
            vmax = max(vmax, np.percentile(err, 99))
        for ax, (ttl, _), err in zip(axs, pairs, maps):
            im = ax.imshow(err, origin="lower", aspect="auto", vmin=0, vmax=vmax, cmap="magma")
            ax.set_title(ttl)
            ax.set_xlabel("frame in window")
        axs[0].set_ylabel("mel band (low -> high frequency)")
        fig.colorbar(im, ax=axs, label="squared reconstruction error")
        fig.suptitle(f"{unit}: dense AE reconstruction error (bright = looks abnormal)")
        fig.savefig(out / "fig7_reconstruction_error.png", dpi=130, bbox_inches="tight")
        plt.close(fig)


# %% 7. Main --------------------------------------------------------------------------------------------
def main(cfg):
    Path(cfg["out_dir"]).mkdir(parents=True, exist_ok=True)
    man = w2.build_manifest(cfg)
    man["unit"] = np.where(man.source == "kaggle", "kaggle_" + man.state,
                           np.where(man.source == "garage", "garage", man.source)) 
    print("Clips found:")
    print(man.groupby(["unit", "fault"]).size().to_string())
    print("\nWeek 2 features (cached)...")
    F, _, _, _ = w2.compute_features(man, cfg)
    print("Windows + wavelet features (cached after the first run)...")
    WIN, WF = compute_windows(man, cfg)
    done = False
    for unit in [u for u in man.unit.unique() if u != "garage"]:
        sub = man[man.unit == unit]
        n0, n1 = (sub.label == 0).sum(), (sub.label == 1).sum()
        if n0 < cfg["min_normals"] or n1 < cfg["min_anoms"]:
            print(f"\n(skipping {unit}: {n0} normal / {n1} faulty clips is too few)")
            continue
        run_unit(unit, man, F, WIN, WF, cfg)
        done = True
    if not done:
        print("\nNothing to evaluate: add labeled faulty data (see Week 2) or run with --demo.")
    print(f"\nTables and figures are in: {cfg['out_dir']}/<unit>/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--garage"); ap.add_argument("--kaggle"); ap.add_argument("--hf"); ap.add_argument("--out")
    ap.add_argument("--demo", action="store_true", help="SYNTHETIC faults on garage clips (pipeline test only)")
    ap.add_argument("--fast", action="store_true", help="small sweep for a quick check")
    ap.add_argument("--conv", action="store_true", help="also train the conv AE (needs PyTorch)")
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--repeats", type=int)
    a, _ = ap.parse_known_args()
    for k, v in [("garage_dir", a.garage), ("kaggle_dir", a.kaggle), ("hf_dir", a.hf), ("out_dir", a.out)]:
        if v is not None:
            w2.CFG[k] = v
    w2.CFG["demo"], w2.CFG["recompute"] = a.demo, a.recompute
    if a.fast:
        fast_mode(C3)
    if a.repeats:
        C3["n_repeats"] = a.repeats
    C3["use_conv"] = a.conv
    main(w2.CFG)
