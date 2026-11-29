import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==============================================================================
# CONFIGURATION
# ==============================================================================
PRED_CSV = "ml/resultats_multilingue/predictions_x_test_pour_parseur.csv"
META_CSV = "data/x_test_final.csv"   # Utilisé pour récupérer 'date' (et 'source')
OUTPUT_PNG = "ml/resultats_multilingue/evolution_temporelle_va.png"

# Fréquence d'agrégation : "Q" (trimestre - recommandé), "M" (mois), ou "Y" (année)
AGG_FREQ = "Q"
ROLLING_PERIODS = 4          # Lissage (ex: 4 trimestres = moyenne glissante sur 1 an)
MIN_DOCS_PER_BUCKET = 30     # Ignore les périodes quasi vides (vacances parlementaires)


def detect_va_columns(cols):
    v_col = next((c for c in ["valence_chunks_weighted_mean", "est_valence", "valence"] if c in cols), None)
    a_col = next((c for c in ["arousal_chunks_weighted_mean", "est_arousal", "arousal"] if c in cols), None)
    if v_col is None or a_col is None:
        raise KeyError(f"Colonnes V/A introuvables dans : {cols}")
    return v_col, a_col


def parse_dates_robust(series: pd.Series) -> pd.Series:
    # Gère le cas où la colonne contient uniquement des années entières (ex: 2012)
    num = pd.to_numeric(series, errors="coerce")
    if num.notna().mean() > 0.8 and num.dropna().between(1800, 2100).all():
        return pd.to_datetime(num.round().astype("Int64").astype(str) + "-01-01", errors="coerce")
    return pd.to_datetime(series, errors="coerce", utc=False)


def main():
    if not os.path.exists(PRED_CSV):
        raise FileNotFoundError(f"Introuvable : {PRED_CSV}")

    pred_header = pd.read_csv(PRED_CSV, nrows=0).columns.tolist()
    v_col, a_col = detect_va_columns(pred_header)
    pred_usecols = [c for c in ["id", v_col, a_col, "date", "source", "lang"] if c in pred_header]
    df = pd.read_csv(PRED_CSV, usecols=pred_usecols)

    # Récupère date / source depuis META_CSV si absentes de PRED_CSV
    need_date = "date" not in df.columns
    need_source = "source" not in df.columns
    if need_date or need_source:
        if not os.path.exists(META_CSV):
            raise FileNotFoundError(f"Colonne 'date' absente de {PRED_CSV} et {META_CSV} introuvable.")
        meta_header = pd.read_csv(META_CSV, nrows=0).columns.tolist()
        date_col_meta = next((c for c in ["date", "Date", "year", "Year", "session_date"] if c in meta_header), None)
        if need_date and date_col_meta is None:
            raise KeyError(f"Aucune colonne date trouvée dans {META_CSV} ({meta_header})")

        meta_cols = ["id"]
        if need_date:
            meta_cols.append(date_col_meta)
        if need_source and "source" in meta_header:
            meta_cols.append("source")

        meta = pd.read_csv(META_CSV, usecols=meta_cols).drop_duplicates(subset=["id"])
        if need_date and date_col_meta != "date":
            meta = meta.rename(columns={date_col_meta: "date"})
        df = df.merge(meta, on="id", how="left")

    df["dt"] = parse_dates_robust(df["date"])
    df[v_col] = pd.to_numeric(df[v_col], errors="coerce")
    df[a_col] = pd.to_numeric(df[a_col], errors="coerce")
    df = df.dropna(subset=["dt", v_col, a_col]).copy()

    if "source" not in df.columns:
        df["source"] = "global"

    df["period"] = df["dt"].dt.to_period(AGG_FREQ).dt.to_timestamp()
    df["year"] = df["dt"].dt.year

    # Résumé annuel console
    yearly = df.groupby("year")[[v_col, a_col]].agg(["count", "mean", "std"]).round(4)
    print("\n=== RÉSUMÉ ANNUEL (TEST) ===")
    print(yearly.to_string())

    # Agrégation par source et période
    grp = df.groupby(["source", "period"]).agg(
        n=(v_col, "size"),
        v_mean=(v_col, "mean"),
        v_std=(v_col, "std"),
        a_mean=(a_col, "mean"),
    ).reset_index()
    grp = grp[grp["n"] >= MIN_DOCS_PER_BUCKET].sort_values(["source", "period"])

    # Agrégation globale
    glob = df.groupby("period").agg(
        n=(v_col, "size"),
        v_mean=(v_col, "mean"),
        v_std=(v_col, "std"),
        a_mean=(a_col, "mean"),
    ).reset_index()
    glob = glob[glob["n"] >= MIN_DOCS_PER_BUCKET].sort_values("period")

    colors = {
        "assemblee": "#1f77b4",
        "senat": "#17becf",
        "uk_commons": "#d62728",
        "us_congress": "#ff7f0e",
        "global": "black",
    }

    fig, axes = plt.subplots(2, 2, figsize=(16, 11), sharex=True)
    fig.suptitle(
        f"Évolution temporelle sur x_test (agrégation '{AGG_FREQ}', lissage={ROLLING_PERIODS} périodes)",
        fontsize=14,
        fontweight="bold",
    )

    # 1) Valence moyenne par parlement
    for src, sub in grp.groupby("source"):
        sub = sub.sort_values("period")
        y_smooth = sub["v_mean"].rolling(ROLLING_PERIODS, min_periods=1, center=True).mean()
        axes[0, 0].plot(sub["period"], y_smooth, label=src, color=colors.get(src), linewidth=2.0)
    axes[0, 0].plot(
        glob["period"],
        glob["v_mean"].rolling(ROLLING_PERIODS, min_periods=1, center=True).mean(),
        label="Global", color="black", linestyle="--", linewidth=1.8, alpha=0.8,
    )
    axes[0, 0].set_title("Valence moyenne dans le temps")
    axes[0, 0].set_ylabel("Valence moyenne")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # 2) Arousal moyen par parlement
    for src, sub in grp.groupby("source"):
        sub = sub.sort_values("period")
        y_smooth = sub["a_mean"].rolling(ROLLING_PERIODS, min_periods=1, center=True).mean()
        axes[0, 1].plot(sub["period"], y_smooth, label=src, color=colors.get(src), linewidth=2.0)
    axes[0, 1].plot(
        glob["period"],
        glob["a_mean"].rolling(ROLLING_PERIODS, min_periods=1, center=True).mean(),
        label="Global", color="black", linestyle="--", linewidth=1.8, alpha=0.8,
    )
    axes[0, 1].set_title("Arousal moyen dans le temps")
    axes[0, 1].set_ylabel("Arousal moyen")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # 3) Dispersion de Valence (écart-type = indicateur direct de polarisation)
    for src, sub in grp.groupby("source"):
        sub = sub.sort_values("period")
        y_smooth = sub["v_std"].rolling(ROLLING_PERIODS, min_periods=1, center=True).mean()
        axes[1, 0].plot(sub["period"], y_smooth, label=src, color=colors.get(src), linewidth=2.0)
    axes[1, 0].set_title("Polarisation (Écart-type de la Valence dans le temps)")
    axes[1, 0].set_ylabel("Std(Valence)")
    axes[1, 0].set_xlabel("Date")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # 4) Volume d'interventions par parlement (contrôle de couverture temporelle)
    for src, sub in grp.groupby("source"):
        sub = sub.sort_values("period")
        axes[1, 1].plot(sub["period"], sub["n"], label=src, color=colors.get(src), linewidth=1.6, alpha=0.85)
    axes[1, 1].set_title("Nombre d'interventions par période (contrôle de couverture)")
    axes[1, 1].set_ylabel("Nombre de textes")
    axes[1, 1].set_xlabel("Date")
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs(os.path.dirname(OUTPUT_PNG) or ".", exist_ok=True)
    plt.savefig(OUTPUT_PNG, dpi=160)
    print(f"\n[OK] Graphique temporel sauvegardé -> {OUTPUT_PNG}")
    plt.show()


if __name__ == "__main__":
    main()