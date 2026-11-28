"""
Hi!ckathon #7 - Valence et arousal par ponderation STATISTIQUE des outils
==========================================================================

Aucune etiquette (ni humaine, ni LLM) n'est utilisee pour choisir les poids.
Les poids viennent uniquement de la structure statistique des features sur un
echantillon NON etiquete du train.

Etapes
------
1. Outils candidats (symbolic/tools.py) : regroupes par famille, avec un sens
   attendu (+/-) tire de la definition du dictionnaire des features.
2. Normalisation : chaque outil est transforme en score normal par ses rangs
   (robuste aux valeurs extremes et aux distributions tres asymetriques).
3. Retrait de la longueur : chaque outil est "residualise" sur la longueur du
   discours. Sinon, les outils rares (fractions souvent nulles) mesurent
   surtout "le discours est long" au lieu de l'emotion.
4. Ponderation par consensus (deux niveaux) :
   - dans chaque famille, un outil pese d'autant plus qu'il est correle au
     consensus des AUTRES outils de la famille (correlation item-reste),
     avec un poids de type score factoriel r / (1 - r^2) ;
   - un outil dont la correlation contredit le sens attendu recoit 0 ;
   - meme regle entre familles (chaque famille contre le consensus des autres).
5. Fiabilite : les discours avec peu de mots reconnus par le lexique sont
   rapproches du centre, avec k estime par Bayes empirique
   (variance intra-discours / variance inter-discours du lexique NRC).
6. Calibration : le score est remis sur l'echelle du lexique NRC (moyenne et
   ecart-type du score NRC par source). Option manuelle possible.

Utilisation
-----------
  # 1) Apprendre les poids (une fois) sur l'echantillon non etiquete
  python symbolic/emotion_statistical.py fit --ref ref_train_sample.parquet --params symbolic/params.json

  # 2) Predire
  python symbolic/emotion_statistical.py predict --params symbolic/params.json \
      --test x_test_final.csv --out submission.csv [--nrows 10000]

  # 3) (Diagnostic seulement) mesurer sur un jeu annote, sans rien ajuster
  python symbolic/emotion_statistical.py predict ... --verif validation/validation_300_features.csv
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tools import AROUSAL_TOOLS, VALENCE_TOOLS  # noqa: E402

AXES = {
    "valence": {"tools": VALENCE_TOOLS, "anchor": "nrc_V_mean", "std": "nrc_V_std"},
    "arousal": {"tools": AROUSAL_TOOLS, "anchor": "nrc_A_mean", "std": "nrc_A_std"},
}
OUT_COLS = {"valence": "valence_chunks_weighted_mean",
            "arousal": "arousal_chunks_weighted_mean"}
N_QUANTILES = 2001
MIN_ZERO_FREE = 0.02   # outil ignore s'il est non nul dans moins de 2 % des discours


# ---------------------------------------------------------------------------
# Outils statistiques
# ---------------------------------------------------------------------------

def n_hits(df):
    return np.expm1(pd.to_numeric(df["nrc_hit_count_log"], errors="coerce").fillna(0))


def gaussianize(x, quantiles):
    """Score normal a partir du rang de x dans la distribution de reference
    (rang moyen en cas d'egalite, utile pour les outils souvent nuls)."""
    q = np.asarray(quantiles)
    lo = np.searchsorted(q, x, side="left")
    hi = np.searchsorted(q, x, side="right")
    p = ((lo + hi) / 2) / len(q)
    p = np.clip(p, 0.5 / len(q), 1 - 0.5 / len(q))
    return norm.ppf(p)


def length_design(df):
    L = pd.to_numeric(df["log_n_words"], errors="coerce").fillna(0).to_numpy()
    return np.column_stack([np.ones_like(L), L, L ** 2])


def prepare(df, spec):
    """Outils signes -> normalises -> sans effet de longueur."""
    X = length_design(df)
    out = {}
    for col, p in spec.items():
        x = pd.to_numeric(df[col], errors="coerce").fillna(p["median"]).to_numpy()
        z = p["sign"] * gaussianize(x, p["quantiles"])
        out[col] = z - X @ np.asarray(p["beta"])
    return pd.DataFrame(out, index=df.index)


def consensus_weights(Z, n_iter=50):
    """Poids par consensus : chaque colonne contre la moyenne ponderee des
    autres. Poids = r / (1 - r^2) si r > 0, sinon 0. Retourne poids et r."""
    cols = list(Z.columns)
    if len(cols) == 1:
        return {cols[0]: 1.0}, {cols[0]: 1.0}
    V = (Z - Z.mean()) / Z.std()
    w = pd.Series(1.0, index=cols)
    r = pd.Series(0.0, index=cols)
    for _ in range(n_iter):
        total = V.values @ w.values
        for i, c in enumerate(cols):
            rest = total - w[c] * V[c].values
            r[c] = np.corrcoef(V[c].values, rest)[0, 1] if np.std(rest) > 0 else 0.0
        new_w = r.clip(lower=0) / (1 - r.clip(lower=0, upper=0.95) ** 2)
        if new_w.sum() == 0:
            break
        new_w = new_w / new_w.sum() * len(cols)
        if np.allclose(new_w, w, atol=1e-6):
            w = new_w
            break
        w = new_w
    return w.to_dict(), r.to_dict()


def combine(Z, weights):
    cols = [c for c, w in weights.items() if w > 0]
    if not cols:
        return pd.Series(0.0, index=Z.index)
    w = np.array([weights[c] for c in cols])
    return pd.Series(Z[cols].values @ w / w.sum(), index=Z.index)


def eb_shrink_k(ref, anchor, std_col):
    """k = variance intra-discours des mots / variance vraie entre discours."""
    n = n_hits(ref)
    ok = n >= 2
    sig2 = (ref[std_col] ** 2)[ok].mean()
    tau2 = ref[anchor][ok].var() - (ref[std_col] ** 2 / n)[ok].mean()
    return float(sig2 / tau2) if tau2 > 0 else 20.0


def shrink(score, df, k):
    n = n_hits(df).to_numpy()
    return score * (n / (n + k))   # le score est centre (0 = discours moyen)


# ---------------------------------------------------------------------------
# Apprentissage (sans etiquette)
# ---------------------------------------------------------------------------

def fit(ref):
    params = {}
    X = length_design(ref)
    for axis, cfg in AXES.items():
        ax = {"families": {}, "family_weights": {}}
        fam_scores = {}
        for fam, items in cfg["tools"].items():
            spec = {}
            for col, sign in items.items():
                x = pd.to_numeric(ref[col], errors="coerce")
                if (x.fillna(0) != 0).mean() < MIN_ZERO_FREE:
                    print(f"  [{axis}] {col} ignore (quasi toujours nul)")
                    continue
                med = float(x.median())
                x = x.fillna(med).to_numpy()
                qs = np.quantile(x, np.linspace(0, 1, N_QUANTILES))
                z = sign * gaussianize(x, qs)
                beta, *_ = np.linalg.lstsq(X, z, rcond=None)
                spec[col] = {"sign": sign, "median": med, "quantiles": qs.tolist(),
                             "beta": beta.tolist()}
            if not spec:
                continue
            Z = prepare(ref, spec)
            w, r = consensus_weights(Z)
            for col in spec:
                spec[col]["weight"] = float(w[col])
                spec[col]["item_rest_r"] = float(r[col])
            s = combine(Z, w)
            ax["families"][fam] = {"tools": spec, "mean": float(s.mean()), "std": float(s.std())}
            fam_scores[fam] = (s - s.mean()) / s.std()
        F = pd.DataFrame(fam_scores)
        fw, fr = consensus_weights(F)
        ax["family_weights"] = {f: float(fw[f]) for f in F}
        ax["family_r"] = {f: float(fr[f]) for f in F}
        score = combine(F, fw)
        ax["k"] = eb_shrink_k(ref, cfg["anchor"], cfg["std"])
        score = shrink(score - score.mean(), ref, ax["k"])
        # Statistiques de reference par source (pour la calibration)
        ax["calib"] = {}
        groups = list(ref.groupby("source")) + [("__all__", ref)]
        for src, g in groups:
            idx = g.index
            ax["calib"][src] = {
                "score_mean": float(score.loc[idx].mean()),
                "score_std": float(score.loc[idx].std()),
                "anchor_mean": float(g[cfg["anchor"]].mean()),
                "anchor_std": float(g[cfg["anchor"]].std()),
            }
        params[axis] = ax
    return params


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

def raw_score(df, ax):
    fam_scores = {}
    for fam, f in ax["families"].items():
        Z = prepare(df, f["tools"])
        s = combine(Z, {c: t["weight"] for c, t in f["tools"].items()})
        fam_scores[fam] = (s - f["mean"]) / f["std"]
    F = pd.DataFrame(fam_scores)
    s = combine(F, ax["family_weights"])
    return shrink(s, df, ax["k"])


def calibrate(score, df, ax, manual=None):
    out = pd.Series(np.nan, index=df.index)
    src = df["source"] if "source" in df.columns else pd.Series("__all__", index=df.index)
    for s in src.unique():
        m = (src == s).to_numpy()
        c = ax["calib"].get(s, ax["calib"]["__all__"])
        z = (score[m] - c["score_mean"]) / c["score_std"]
        mean, std = (manual if manual else (c["anchor_mean"], c["anchor_std"]))
        out[m] = mean + std * z
    return out.clip(0, 1)


def predict(df, params, manual=None):
    res = {}
    for axis in AXES:
        ax = params[axis]
        man = manual.get(axis) if manual else None
        res[OUT_COLS[axis]] = calibrate(raw_score(df, ax), df, ax, man)
    return pd.DataFrame(res, index=df.index)


def ccc(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return 2 * np.cov(y, p, bias=True)[0, 1] / (y.var() + p.var() + (y.mean() - p.mean()) ** 2)


def read_table(path, nrows=None):
    if path.endswith(".parquet"):
        df = pd.read_parquet(path)
        return df.head(nrows) if nrows else df
    return pd.read_csv(path, nrows=nrows)


def print_weights(params):
    for axis, ax in params.items():
        print(f"\n=== {axis}  (k Bayes empirique = {ax['k']:.1f})")
        for fam, f in ax["families"].items():
            print(f"  famille {fam:24s} poids {ax['family_weights'][fam]:.2f}"
                  f"  (r avec les autres familles {ax['family_r'][fam]:+.2f})")
            for col, t in f["tools"].items():
                flag = "" if t["weight"] > 0 else "   <- ecarte (contredit le consensus)"
                print(f"      {col:40s} poids {t['weight']:.2f}  r {t['item_rest_r']:+.2f}{flag}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--ref", required=True, help="Features NON etiquetees (parquet/csv)")
    f.add_argument("--params", default="symbolic/params.json")
    pr = sub.add_parser("predict")
    pr.add_argument("--params", default="symbolic/params.json")
    pr.add_argument("--test", required=True)
    pr.add_argument("--id-col", default="id")
    pr.add_argument("--out", default="submission.csv")
    pr.add_argument("--nrows", type=int, default=None)
    pr.add_argument("--target", nargs=4, type=float, default=None,
                    metavar=("V_MEAN", "V_STD", "A_MEAN", "A_STD"),
                    help="Calibration manuelle au lieu de l'echelle NRC")
    pr.add_argument("--verif", default=None, help="Diagnostic : features + colonnes valence/arousal")
    a = p.parse_args()

    if a.cmd == "fit":
        params = fit(read_table(a.ref).reset_index(drop=True))
        with open(a.params, "w") as fh:
            json.dump(params, fh)
        print_weights(params)
        print(f"\nParametres ecrits dans {a.params}")
        return

    with open(a.params) as fh:
        params = json.load(fh)
    manual = None
    if a.target:
        manual = {"valence": (a.target[0], a.target[1]), "arousal": (a.target[2], a.target[3])}
    test = read_table(a.test, a.nrows)
    preds = predict(test, params, manual)
    out = pd.concat([test[[a.id_col]], preds], axis=1)
    out.to_csv(a.out, index=False)
    print(f"Predictions ecrites dans {a.out} ({len(out)} lignes)")

    if a.verif:
        v = read_table(a.verif)
        vp = predict(v, params, manual)
        for axis in AXES:
            y, yp = v[axis], vp[OUT_COLS[axis]]
            print(f"[diagnostic] {axis:8s} Pearson {np.corrcoef(y, yp)[0, 1]:.3f}"
                  f"  CCC {ccc(y, yp):.3f}  (moyenne/ecart-type predits "
                  f"{yp.mean():.3f}/{yp.std():.3f})")


if __name__ == "__main__":
    main()
