import os
import numpy as np
import pandas as pd


# ==============================================================================
# CONFIGURATION
# ==============================================================================
INPUT_CSV = "ml/resultats_multilingue/predictions_x_test_pour_parseur.csv"
OUTPUT_CSV = "ml/resultats_multilingue/submission_parseur_2.csv"

# Échelle attendue par le parseur : "0_1" (défaut), "-1_1", "1_5", ou "1_9"
TARGET_SCALE = "0_1"

# Si un même 'id' apparaît sur plusieurs chunks, agrège par moyenne pondérée (nb de mots)
AGGREGATE_DUPLICATE_IDS = True


def rescale_values(series: pd.Series, target_scale: str) -> pd.Series:
    """Convertit depuis [0, 1] vers l'échelle cible souhaitée."""
    s = pd.to_numeric(series, errors="coerce").clip(0.0, 1.0)
    if target_scale == "0_1":
        return s
    elif target_scale == "-1_1":
        return 2.0 * s - 1.0
    elif target_scale == "1_5":
        return 1.0 + 4.0 * s
    elif target_scale == "1_9":
        return 1.0 + 8.0 * s
    else:
        raise ValueError(f"Échelle inconnue : {target_scale}")


def main():
    if not os.path.exists(INPUT_CSV):
        raise FileNotFoundError(f"Fichier introuvable : {INPUT_CSV}")

    df = pd.read_csv(INPUT_CSV)

    required_cols = {"id", "est_valence", "est_arousal"}
    if not required_cols.issubset(df.columns):
        raise KeyError(f"Colonnes manquantes dans {INPUT_CSV} : {required_cols - set(df.columns)}")

    # Nettoyage de sécurité sur les valeurs numériques
    df["est_valence"] = pd.to_numeric(df["est_valence"], errors="coerce").replace([np.inf, -np.inf], np.nan)
    df["est_arousal"] = pd.to_numeric(df["est_arousal"], errors="coerce").replace([np.inf, -np.inf], np.nan)

    if df[["est_valence", "est_arousal"]].isna().any().any():
        n_nan = int(df[["est_valence", "est_arousal"]].isna().any(axis=1).sum())
        print(f"[Warn] {n_nan} ligne(s) contenaient des NaN -> remplissage par la médiane.")
        df["est_valence"] = df["est_valence"].fillna(df["est_valence"].median())
        df["est_arousal"] = df["est_arousal"].fillna(df["est_arousal"].median())

    # Gestion des éventuels chunks partageant le même 'id'
    if AGGREGATE_DUPLICATE_IDS and df["id"].duplicated().any():
        print("[Info] Doublons d'id détectés : agrégation pondérée par le nombre de mots...")
        if "clean_text" in df.columns:
            weights = df["clean_text"].fillna("").astype(str).str.split().str.len().clip(lower=1).astype(float)
        else:
            weights = pd.Series(1.0, index=df.index)

        df["_w"] = weights
        df["_wv"] = df["est_valence"] * df["_w"]
        df["_wa"] = df["est_arousal"] * df["_w"]

        # sort=False conserve l'ordre d'apparition initial des 'id'
        agg = df.groupby("id", sort=False, as_index=False)[["_w", "_wv", "_wa"]].sum()
        out = pd.DataFrame({
            "id": agg["id"],
            "valence_chunks_weighted_mean": agg["_wv"] / agg["_w"],
            "arousal_chunks_weighted_mean": agg["_wa"] / agg["_w"],
        })
    else:
        out = pd.DataFrame({
            "id": df["id"],
            "valence_chunks_weighted_mean": df["est_valence"],
            "arousal_chunks_weighted_mean": df["est_arousal"],
        })

    # Mise à l'échelle finale
    out["valence_chunks_weighted_mean"] = rescale_values(out["valence_chunks_weighted_mean"], TARGET_SCALE)
    out["arousal_chunks_weighted_mean"] = rescale_values(out["arousal_chunks_weighted_mean"], TARGET_SCALE)

    # Contrôles finaux avant export
    assert list(out.columns) == ["id", "valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]
    assert not out.isna().any().any(), "Des NaN subsistent dans le fichier final !"

    out.to_csv(OUTPUT_CSV, index=False)

    print(f"[OK] Fichier prêt pour le parseur : {OUTPUT_CSV} ({len(out)} lignes)")
    print("\n=== STATISTIQUES FINALES ===")
    print(out[["valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]].describe().round(4).to_string())
    print("\n=== APERÇU (5 premières lignes) ===")
    print(out.head().to_string(index=False))


if __name__ == "__main__":
    main()