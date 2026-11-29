import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==============================================================================
# CONFIGURATION
# ==============================================================================
# Tu peux mettre "ml/resultats_multilingue/predictions_x_test_pour_parseur.csv"
# pour avoir en plus la couleur FR vs EN, ou ton fichier final submission_parseur_2.csv
INPUT_CSV = "ml/resultats_multilingue/predictions_x_test_pour_parseur.csv"
OUTPUT_PNG = "ml/resultats_multilingue/distribution_2d_test.png"

SAMPLE_SCATTER = 35_000
RANDOM_STATE = 42


def detect_va_columns(df: pd.DataFrame):
    v_candidates = ["valence_chunks_weighted_mean", "est_valence", "valence"]
    a_candidates = ["arousal_chunks_weighted_mean", "est_arousal", "arousal"]

    v_col = next((c for c in v_candidates if c in df.columns), None)
    a_col = next((c for c in a_candidates if c in df.columns), None)

    if v_col is None or a_col is None:
        raise KeyError(f"Colonnes V/A introuvables dans {df.columns.tolist()}")
    return v_col, a_col


def main():
    if not os.path.exists(INPUT_CSV):
        raise FileNotFoundError(f"Fichier introuvable : {INPUT_CSV}")

    # Chargement léger des colonnes utiles uniquement
    header = pd.read_csv(INPUT_CSV, nrows=0).columns.tolist()
    usecols = [c for c in header if c in {
        "valence_chunks_weighted_mean", "arousal_chunks_weighted_mean",
        "est_valence", "est_arousal", "valence", "arousal", "lang", "source"
    }]
    df = pd.read_csv(INPUT_CSV, usecols=usecols)
    v_col, a_col = detect_va_columns(df)

    v = pd.to_numeric(df[v_col], errors="coerce").dropna()
    a = pd.to_numeric(df[a_col], errors="coerce").dropna()
    valid_idx = v.index.intersection(a.index)
    df = df.loc[valid_idx].reset_index(drop=True)

    v_vals = df[v_col].to_numpy(dtype=np.float64)
    a_vals = df[a_col].to_numpy(dtype=np.float64)
    corr_va = float(np.corrcoef(v_vals, a_vals)[0, 1])

    print(f"Lignes chargées : {len(df)}")
    print(f"Valence -> mean={v_vals.mean():.4f}, std={v_vals.std():.4f}, min={v_vals.min():.4f}, max={v_vals.max():.4f}")
    print(f"Arousal -> mean={a_vals.mean():.4f}, std={a_vals.std():.4f}, min={a_vals.min():.4f}, max={a_vals.max():.4f}")
    print(f"Corrélation r(Valence, Arousal) = {corr_va:.4f}")

    # Échantillon pour le scatter lisible
    n_samp = min(SAMPLE_SCATTER, len(df))
    df_samp = df.sample(n=n_samp, random_state=RANDOM_STATE)

    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle(
        f"Distribution Valence × Arousal sur x_test (n={len(df):,} | r(V, A)={corr_va:.3f})",
        fontsize=14,
        fontweight="bold",
    )

    # 1) Histogramme 1D Valence
    axes[0, 0].hist(v_vals, bins=70, density=True, color="steelblue", alpha=0.75, edgecolor="white", linewidth=0.4)
    axes[0, 0].axvline(v_vals.mean(), color="crimson", linestyle="--", linewidth=1.8, label=f"μ = {v_vals.mean():.3f}")
    axes[0, 0].axvline(np.median(v_vals), color="black", linestyle=":", linewidth=1.5, label=f"médiane = {np.median(v_vals):.3f}")
    axes[0, 0].set_xlim(0, 1)
    axes[0, 0].set_title(f"Distribution Valence (σ = {v_vals.std():.3f})")
    axes[0, 0].set_xlabel("Valence")
    axes[0, 0].set_ylabel("Densité")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.25)

    # 2) Histogramme 1D Arousal
    axes[0, 1].hist(a_vals, bins=70, density=True, color="darkorange", alpha=0.75, edgecolor="white", linewidth=0.4)
    axes[0, 1].axvline(a_vals.mean(), color="crimson", linestyle="--", linewidth=1.8, label=f"μ = {a_vals.mean():.3f}")
    axes[0, 1].axvline(np.median(a_vals), color="black", linestyle=":", linewidth=1.5, label=f"médiane = {np.median(a_vals):.3f}")
    axes[0, 1].set_xlim(0, 1)
    axes[0, 1].set_title(f"Distribution Arousal (σ = {a_vals.std():.3f})")
    axes[0, 1].set_xlabel("Arousal")
    axes[0, 1].set_ylabel("Densité")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.25)

    # 3) Nuage de points 2D échantillonné
    if "lang" in df_samp.columns:
        for lang, color in [("fr", "royalblue"), ("en", "darkorange")]:
            sub = df_samp[df_samp["lang"] == lang]
            if len(sub) > 0:
                axes[1, 0].scatter(
                    sub[v_col], sub[a_col],
                    s=6, alpha=0.18, color=color, edgecolors="none",
                    label=f"{lang.upper()} (n={len(sub):,})",
                )
        axes[1, 0].legend(markerscale=3)
    else:
        axes[1, 0].scatter(df_samp[v_col], df_samp[a_col], s=6, alpha=0.18, color="teal", edgecolors="none")

    axes[1, 0].axvline(v_vals.mean(), color="gray", linestyle="--", alpha=0.6)
    axes[1, 0].axhline(a_vals.mean(), color="gray", linestyle="--", alpha=0.6)
    axes[1, 0].set_xlim(0, 1)
    axes[1, 0].set_ylim(0, 1)
    axes[1, 0].set_title(f"Nuage de points 2D (échantillon de {n_samp:,} points)")
    axes[1, 0].set_xlabel("Valence")
    axes[1, 0].set_ylabel("Arousal")
    axes[1, 0].grid(True, alpha=0.25)

    # 4) Carte de densité Hexbin sur 100% du dataset
    hb = axes[1, 1].hexbin(
        v_vals, a_vals,
        gridsize=65,
        extent=(0, 1, 0, 1),
        bins="log",
        mincnt=1,
        cmap="inferno",
    )
    cb = fig.colorbar(hb, ax=axes[1, 1])
    cb.set_label("log10(nombre de textes)")
    axes[1, 1].axvline(v_vals.mean(), color="cyan", linestyle="--", alpha=0.7, linewidth=1.2)
    axes[1, 1].axhline(a_vals.mean(), color="cyan", linestyle="--", alpha=0.7, linewidth=1.2)
    axes[1, 1].set_xlim(0, 1)
    axes[1, 1].set_ylim(0, 1)
    axes[1, 1].set_title(f"Densité réelle 2D (100% des {len(df):,} points)")
    axes[1, 1].set_xlabel("Valence")
    axes[1, 1].set_ylabel("Arousal")
    axes[1, 1].grid(True, alpha=0.2)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs(os.path.dirname(OUTPUT_PNG) or ".", exist_ok=True)
    plt.savefig(OUTPUT_PNG, dpi=160)
    print(f"[OK] Graphique sauvegardé -> {OUTPUT_PNG}")
    plt.show()


if __name__ == "__main__":
    main()