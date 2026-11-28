"""
Hi!ckathon #7 - Valence et arousal par ponderation STATISTIQUE des outils
==========================================================================

PRINCIPE
--------
On ne dispose d'aucune vraie note d'emotion. On ne veut pas non plus apprendre
des notes produites par un LLM. On construit donc un score a partir des
colonnes du jeu de features ("outils"), et on decide du poids de chaque outil
uniquement grace a la STATISTIQUE des donnees, sans aucune etiquette.

La regle centrale est le CONSENSUS : si plusieurs outils censes mesurer la
meme chose (ex. le ton positif) varient ensemble d'un discours a l'autre, ils
mesurent probablement bien cette chose. Un outil qui va dans le meme sens que
les autres recoit un gros poids ; un outil qui ne suit pas recoit un petit
poids ; un outil qui va a contre-sens est ecarte.
C'est la logique classique des questionnaires en psychologie : on ne connait
pas le "vrai" niveau d'anxiete d'une personne, mais on fait confiance aux
questions qui sont coherentes entre elles (analyse factorielle, alpha de
Cronbach).

CE QUI EST UTILISE
------------------
- Les colonnes listees dans symbolic/tools.py (regle logique et poids de
  chaque colonne expliques dans ce fichier).
- 130 484 discours du train tires au hasard (15 %), SANS leur note.
- Le sens attendu (+/-) de chaque colonne, deduit de sa definition dans
  Features_dictionary_EN_FR.xlsx.

CE QUI N'EST PAS UTILISE
------------------------
- Aucune etiquette du train.
- Les 300 notes du LLM : seulement affichees a la fin en "diagnostic"
  (option --verif), jamais pour choisir quoi que ce soit.

LES 6 ETAPES (chacune expliquee plus bas dans le code)
------------------------------------------------------
1. Choix des outils et de leur sens (tools.py)
2. Mise a la meme echelle par les rangs                  -> gaussianize()
3. Retrait de l'effet de la longueur du discours         -> prepare()
4. Ponderation par consensus, a deux niveaux             -> consensus_weights()
5. Prudence sur les discours avec peu de mots reconnus  -> eb_shrink_k(), shrink()
6. Mise a l'echelle finale (calibration)                 -> calibrate()

UTILISATION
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

# Pour chaque dimension : la liste d'outils, et "l'ancre" = la colonne du
# lexique NRC (notes humaines de ~20 000 mots) qui sert d'echelle de reference
# a l'etape 6 et a l'estimation de k a l'etape 5.
AXES = {
    "valence": {"tools": VALENCE_TOOLS, "anchor": "nrc_V_mean", "std": "nrc_V_std"},
    "arousal": {"tools": AROUSAL_TOOLS, "anchor": "nrc_A_mean", "std": "nrc_A_std"},
}

# Noms de colonnes exiges par le fichier de soumission (cf. y_test_zero.csv).
OUT_COLS = {"valence": "valence_chunks_weighted_mean",
            "arousal": "arousal_chunks_weighted_mean"}

# Precision de la table des rangs (etape 2) : 2001 points = rang au 0.05 % pres.
N_QUANTILES = 2001

# Un outil non nul dans moins de 2 % des discours est IGNORE : il vaut 0 pour
# presque tout le monde, donc il ne permet pas de distinguer les discours et
# ses rares valeurs non nulles rendraient le score instable.
MIN_ZERO_FREE = 0.02


# ---------------------------------------------------------------------------
# Outils statistiques
# ---------------------------------------------------------------------------

def n_hits(df):
    """Nombre de mots du discours reconnus par le lexique NRC (la colonne est
    stockee en log(1 + n), on revient au nombre)."""
    return np.expm1(pd.to_numeric(df["nrc_hit_count_log"], errors="coerce").fillna(0))


# --- ETAPE 2 : meme echelle pour tous les outils ----------------------------
# POURQUOI : les outils ont des unites tres differentes (une moyenne entre 0 et
# 1, une densite "pour 100 mots", une fraction souvent nulle...). Pour pouvoir
# les additionner, il faut les mettre sur la meme echelle.
# POURQUOI LES RANGS plutot que (x - moyenne) / ecart-type : beaucoup d'outils
# sont tres asymetriques (90 % de zeros puis quelques grandes valeurs). Avec
# les rangs, une valeur extreme ne peut pas ecraser tout le score : seule
# compte la position du discours par rapport aux autres.
def gaussianize(x, quantiles):
    """Rang de x dans la distribution de reference (train) -> score d'une loi
    normale (0 = discours median, +1 = mieux que 84 % des discours...).
    En cas d'egalite (ex. tous les discours a 0), on donne le rang moyen."""
    q = np.asarray(quantiles)
    lo = np.searchsorted(q, x, side="left")
    hi = np.searchsorted(q, x, side="right")
    p = ((lo + hi) / 2) / len(q)
    p = np.clip(p, 0.5 / len(q), 1 - 0.5 / len(q))
    return norm.ppf(p)


# --- ETAPE 3 : retirer l'effet de la longueur -------------------------------
# POURQUOI : un discours long a mecaniquement plus de chances de contenir au
# moins un mot "extreme" ou un "!". Sans correction, beaucoup d'outils
# mesuraient surtout "le discours est long" (correlation jusqu'a 0.57 avec la
# longueur) et le consensus de l'etape 4 aurait trouve... la longueur, pas
# l'emotion. On retire donc de chaque outil la part expliquee par la longueur
# (regression sur log(nb de mots) et son carre, apprise sur le train).
def length_design(df):
    L = pd.to_numeric(df["log_n_words"], errors="coerce").fillna(0).to_numpy()
    return np.column_stack([np.ones_like(L), L, L ** 2])


def prepare(df, spec):
    """Pour chaque outil : valeur -> rang normal (etape 2) -> x sens attendu
    (+1/-1, tools.py) -> moins la part due a la longueur (etape 3).
    Apres ca, pour tous les outils, "plus grand" = "plus positif" (valence)
    ou "plus active" (arousal)."""
    X = length_design(df)
    out = {}
    for col, p in spec.items():
        x = pd.to_numeric(df[col], errors="coerce").fillna(p["median"]).to_numpy()
        z = p["sign"] * gaussianize(x, p["quantiles"])
        out[col] = z - X @ np.asarray(p["beta"])
    return pd.DataFrame(out, index=df.index)


# --- ETAPE 4 : ponderation par consensus ------------------------------------
# REGLE : pour chaque outil, on calcule r = sa correlation avec la somme
# ponderee des AUTRES outils (correlation "item-reste").
#   - r grand  -> l'outil dit la meme chose que les autres -> gros poids
#   - r faible -> l'outil est surtout du bruit             -> petit poids
#   - r <= 0   -> l'outil contredit les autres             -> poids 0 (ECARTE)
# FORMULE DU POIDS : r / (1 - r^2). C'est le poids d'un "score factoriel" :
# r^2 est la part fiable de l'outil, (1 - r^2) sa part de bruit. On donne donc
# plus de poids aux outils qui ont beaucoup de signal et peu de bruit.
# Comme les poids changent le consensus, on recommence jusqu'a stabilite.
# DEUX NIVEAUX : on applique la regle (a) entre les outils d'une meme famille,
# puis (b) entre les scores des familles. Ainsi, 6 colonnes qui repetent la
# meme idee ne pesent pas 6 fois plus qu'une idee differente.
def consensus_weights(Z, n_iter=50):
    """Retourne (poids, r) pour chaque colonne de Z."""
    cols = list(Z.columns)
    if len(cols) == 1:
        return {cols[0]: 1.0}, {cols[0]: 1.0}
    V = (Z - Z.mean()) / Z.std()
    w = pd.Series(1.0, index=cols)            # depart : tous les outils a egalite
    r = pd.Series(0.0, index=cols)
    for _ in range(n_iter):
        total = V.values @ w.values
        for i, c in enumerate(cols):
            rest = total - w[c] * V[c].values  # consensus SANS l'outil lui-meme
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
    """Moyenne ponderee des colonnes (les poids nuls sont exclus)."""
    cols = [c for c, w in weights.items() if w > 0]
    if not cols:
        return pd.Series(0.0, index=Z.index)
    w = np.array([weights[c] for c in cols])
    return pd.Series(Z[cols].values @ w / w.sum(), index=Z.index)


# --- ETAPE 5 : prudence sur les discours courts (Bayes empirique) -----------
# POURQUOI : un discours de 3 mots reconnus a un score lexical tres incertain
# (un seul mot change tout). On le rapproche donc du discours moyen :
#     score_final = score x n / (n + k),   n = nb de mots reconnus.
# COMMENT CHOISIR k SANS ETIQUETTE : la theorie bayesienne donne
#     k = (variabilite des mots DANS un discours) / (vraie variabilite ENTRE discours)
# On mesure les deux sur le train grace a nrc_V_std / nrc_V_mean :
#   valence : k = 13.3  -> un discours de 13 mots reconnus garde 50 % de son score
#   arousal : k = 20.1
def eb_shrink_k(ref, anchor, std_col):
    """k = variance intra-discours des mots / variance vraie entre discours."""
    n = n_hits(ref)
    ok = n >= 2
    sig2 = (ref[std_col] ** 2)[ok].mean()                          # intra
    tau2 = ref[anchor][ok].var() - (ref[std_col] ** 2 / n)[ok].mean()  # entre
    return float(sig2 / tau2) if tau2 > 0 else 20.0


def shrink(score, df, k):
    n = n_hits(df).to_numpy()
    return score * (n / (n + k))   # le score est centre (0 = discours moyen)


# ---------------------------------------------------------------------------
# Apprentissage des poids (sans etiquette)
# ---------------------------------------------------------------------------

def fit(ref):
    """Apprend tout ce qui est stocke dans params.json, a partir de features
    NON etiquetees : rangs, correction de longueur, poids, k, calibration."""
    params = {}
    X = length_design(ref)
    for axis, cfg in AXES.items():
        ax = {"families": {}, "family_weights": {}}
        fam_scores = {}
        for fam, items in cfg["tools"].items():
            spec = {}
            for col, sign in items.items():
                x = pd.to_numeric(ref[col], errors="coerce")
                # Regle "IGNORE" : outil quasi toujours nul (voir MIN_ZERO_FREE)
                if (x.fillna(0) != 0).mean() < MIN_ZERO_FREE:
                    print(f"  [{axis}] {col} ignore (quasi toujours nul)")
                    continue
                med = float(x.median())
                x = x.fillna(med).to_numpy()
                qs = np.quantile(x, np.linspace(0, 1, N_QUANTILES))   # table des rangs (etape 2)
                z = sign * gaussianize(x, qs)
                beta, *_ = np.linalg.lstsq(X, z, rcond=None)         # effet longueur (etape 3)
                spec[col] = {"sign": sign, "median": med, "quantiles": qs.tolist(),
                             "beta": beta.tolist()}
            if not spec:
                continue
            # Etape 4a : poids des outils DANS la famille
            Z = prepare(ref, spec)
            w, r = consensus_weights(Z)
            for col in spec:
                spec[col]["weight"] = float(w[col])
                spec[col]["item_rest_r"] = float(r[col])
            s = combine(Z, w)
            ax["families"][fam] = {"tools": spec, "mean": float(s.mean()), "std": float(s.std())}
            fam_scores[fam] = (s - s.mean()) / s.std()
        # Etape 4b : poids des FAMILLES entre elles
        F = pd.DataFrame(fam_scores)
        fw, fr = consensus_weights(F)
        ax["family_weights"] = {f: float(fw[f]) for f in F}
        ax["family_r"] = {f: float(fr[f]) for f in F}
        score = combine(F, fw)
        # Etape 5 : k par Bayes empirique
        ax["k"] = eb_shrink_k(ref, cfg["anchor"], cfg["std"])
        score = shrink(score - score.mean(), ref, ax["k"])
        # Etape 6 (preparation) : moyenne / ecart-type du score et de l'ancre
        # NRC, par chambre, pour la calibration.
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
    """Applique les etapes 2 a 5 avec les parametres appris."""
    fam_scores = {}
    for fam, f in ax["families"].items():
        Z = prepare(df, f["tools"])
        s = combine(Z, {c: t["weight"] for c, t in f["tools"].items()})
        fam_scores[fam] = (s - f["mean"]) / f["std"]
    F = pd.DataFrame(fam_scores)
    s = combine(F, ax["family_weights"])
    return shrink(s, df, ax["k"])


# --- ETAPE 6 : calibration --------------------------------------------------
# POURQUOI : la metrique (CCC) penalise une mauvaise moyenne ou une mauvaise
# dispersion, pas seulement un mauvais classement. Il faut donc choisir sur
# quelle echelle rendre le score.
# CHOIX PAR DEFAUT : l'echelle du lexique NRC (notes humaines, 0 a 1), chambre
# par chambre : le score de chaque discours est place dans la distribution
# de nrc_V_mean (ou nrc_A_mean) de sa chambre. C'est le seul choix possible
# sans etiquette, mais l'echelle NRC est tres resserree (ecart-type ~0.06),
# ce qui coute en CCC si les vraies notes sont plus dispersees.
# OPTION --target : imposer une moyenne / un ecart-type choisis a priori.
def calibrate(score, df, ax, manual=None):
    out = pd.Series(np.nan, index=df.index)
    src = df["source"] if "source" in df.columns else pd.Series("__all__", index=df.index)
    for s in src.unique():
        m = (src == s).to_numpy()
        c = ax["calib"].get(s, ax["calib"]["__all__"])   # chambre inconnue -> stats globales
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
    """Concordance Correlation Coefficient (metrique du hackathon)."""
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

    # Diagnostic uniquement : rien n'est ajuste ici.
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
