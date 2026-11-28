import os
import re
import json
import joblib
from dataclasses import dataclass, asdict
from typing import Optional, Tuple, List, Union

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import simplemma

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import silhouette_score, mean_squared_error, pairwise_distances_argmin
from sklearn.model_selection import KFold
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster


# ==============================================================================
# 0. CONFIGURATION CENTRALISÉE
# ==============================================================================
@dataclass
class PipelineConfig:
    # --- Entrées / Sorties ---
    csv_path: str = "x_train.csv"
    nrc_vad_fr_path: str = "data/French-NRC-VAD-Lexicon.txt"
    output_dir: str = "resultats_pipeline_fr"
    model_filename: str = "modele_emotions_fr.joblib"
    gold_labels_csv: Optional[str] = None

    # --- Filtrage & Nettoyage ---
    source_filter: Optional[List[str]] = None
    text_col: str = "clean_text"
    drop_en_features_lvl1: bool = False
    include_dominance: bool = True
    include_en_pragmatic: bool = True
    standardize_per_source: bool = False
    random_state: int = 42

    # --- Niveau 1 ---
    log1p_punct_lvl1: bool = True
    use_pca_lvl1: bool = True
    pca_components_lvl1: float = 0.90
    n_micro_lvl1: int = 800
    k_range_lvl1: Tuple[int, int] = (2, 18)
    force_k_lvl1: Optional[int] = 10

    # --- Niveau 2 ---
    enable_lvl2: bool = True
    lvl2_min_pct_to_split: float = 0.25
    lvl2_min_mean_log_words: float = 2.30
    winsorize_lvl2: Tuple[float, float] = (0.005, 0.995)
    use_pca_lvl2: bool = True
    pca_components_lvl2: float = 0.90
    n_micro_lvl2: int = 600
    k_range_lvl2: Tuple[int, int] = (3, 13)
    force_k_lvl2: Optional[int] = 4

    # --- Niveau 3 ---
    enable_lvl3: bool = True
    lvl3_min_pct_to_split: float = 0.15
    lvl3_min_mean_log_words: float = 2.50
    winsorize_lvl3: Tuple[float, float] = (0.005, 0.995)
    n_micro_lvl3: int = 500
    k_range_lvl3: Tuple[int, int] = (3, 10)
    force_k_lvl3: Optional[int] = 4

    # --- Paramètres techniques ---
    direct_cah_threshold: int = 2000
    min_docs_to_split: int = 100
    mbk_batch_size: int = 4096
    mbk_n_init: int = 5
    mbk_max_iter: int = 200
    silhouette_sample_size: int = 12000
    dendrogram_p: int = 30

    # --- Calibration ---
    stage3_valence_offset: float = -0.06
    stage3_arousal_offset: float = 0.00
    valence_affine_a: float = 1.0
    valence_affine_b: float = 0.0
    arousal_affine_a: float = 1.0
    arousal_affine_b: float = 0.0
    export_annotation_sample: bool = True
    annotation_samples_per_cluster: int = 12

    # --- Profilage ---
    tfidf_max_features: int = 5000
    tfidf_min_df: int = 10
    tfidf_max_df: float = 0.70
    top_n_keywords: int = 10
    n_examples_per_cluster: int = 5

    def __post_init__(self):
        if self.source_filter is None:
            self.source_filter = ["senat", "assemblee"]


# ==============================================================================
# 1. RESSOURCES LINGUISTIQUES
# ==============================================================================
WORD_RE = re.compile(r"[a-zA-ZÀ-ÿ]{2,}")

EXPRESSIVE_PRAGMATIC_LVL1 = [
    "uppercase_word_fraction",
    "exclamation_density", "question_density", "ellipsis_density",
    "repeated_punctuation_density",
    "question_present", "exclamation_present", "interruption_cue_present",
    "negation_word_fraction",
    "native_negations_density", "native_obligation_density",
    "native_possibility_density", "native_uncertainty_density",
    "native_certainty_density", "native_contrast_density",
    "native_positive_frame_density", "native_negative_frame_density",
    "native_applause_cue", "native_laughter_cue", "native_interruption_cue",
    "native_question_sentence_fraction", "native_exclamation_sentence_fraction",
    "native_question_last_quarter", "native_exclamation_last_quarter",
    "native_end_question", "native_end_exclamation",
    "native_question_first_quarter", "native_exclamation_first_quarter",
]

EN_PRAGMATIC_LVL1 = [
    "en_negation_density", "en_hedging_density", "en_certainty_density",
    "en_obligation_density", "en_contrast_density",
    "en_positive_frame_density", "en_negative_frame_density",
    "en_thanks_density", "en_confrontation_density", "en_cooperation_density",
    "en_polite_address_density", "en_emphasis_density",
    "en_intensifier_density", "en_downtoner_density",
    "en_negative_positive_frame_ratio",
]

LVL2_CONTEXT_DROP = {"ctx_before_exclamation_arousal_mean", "ctx_after_question_valence_mean"}

LVL2_NATIVE_PRAGMATIC = [
    "negation_word_fraction", "native_negations_density",
    "native_obligation_density", "native_possibility_density",
    "native_uncertainty_density", "native_certainty_density",
    "native_contrast_density", "native_positive_frame_density",
    "native_negative_frame_density",
]

LVL2_EN_PRAGMATIC = [
    "en_negation_density", "en_hedging_density", "en_certainty_density",
    "en_obligation_density", "en_contrast_density",
    "en_positive_frame_density", "en_negative_frame_density",
    "en_confrontation_density", "en_cooperation_density",
    "en_emphasis_density", "en_intensifier_density",
    "en_downtoner_density", "en_negative_positive_frame_ratio",
]

INSTITUTIONAL_NEUTRAL_WORDS = {
    "article", "articles", "alinéa", "alinéas", "amendement", "amendements",
    "projet", "projets", "proposition", "propositions", "loi", "lois",
    "texte", "textes", "commission", "commissions", "gouvernement",
    "assemblée", "sénat", "séance", "scrutin", "vote", "votes", "parole",
    "président", "présidente", "monsieur", "madame", "messieurs", "mesdames",
    "collègue", "collègues", "rapporteur", "rapporteure", "ministre", "ministres",
    "groupe", "groupes", "banc", "bancs", "disposition", "dispositions",
    "lecture", "examen", "discussion", "débat", "débats", "chapitre", "titre",
    "code", "décret", "arrêté", "rapport", "rapports", "parlement", "parlementaire",
    "république", "france", "français", "française", "état", "national", "nationale",
    "interrompre", "interrompu", "interruption", "suspendre", "suspendu",
    "suspendue", "suspension", "reprendre", "reprendrons", "travaux",
    "vidéo", "disponible", "uniquement",
    "être", "avoir", "faire", "dire", "aller", "voir", "savoir", "pouvoir", "falloir",
    "celui", "celle", "ceux", "celles", "cette", "dans", "pour", "avec", "sous", "sur",
    "comme", "aussi", "ainsi", "alors", "donc", "entre", "depuis", "pendant", "avant", "après",
}

NEGATION_WORDS = {
    "ne", "pas", "non", "jamais", "aucun", "aucune", "aucuns", "aucunes",
    "rien", "sans", "nullement", "guère", "point", "ni",
}

INTENSIFIER_WORDS = {
    "très", "extrêmement", "profondément", "particulièrement", "totalement",
    "absolument", "gravement", "vivement", "hautement", "véritablement",
    "fortement", "considérablement", "immensément", "pleinement", "vraiment",
    "excessivement", "terriblement", "infiniment", "trop", "tout",
}

DOWNTONER_WORDS = {
    "peu", "légèrement", "assez", "plutôt", "modérément", "faiblement",
    "quelque", "relativement", "partiellement", "presque", "quasi",
}

CONTRAST_WORDS = {"mais", "cependant", "toutefois", "néanmoins", "pourtant", "malgré"}

FRENCH_STOPWORDS = INSTITUTIONAL_NEUTRAL_WORDS | NEGATION_WORDS | {
    "le", "la", "les", "de", "des", "du", "un", "une", "et", "à", "en", "est",
    "que", "qui", "par", "au", "aux", "ce", "ces", "il", "elle", "ils", "elles",
    "nous", "vous", "on", "se", "son", "sa", "ses", "ou", "mais", "plus", "tout",
    "fait", "a", "ont", "été", "sont", "si", "je", "tu", "mon", "ma", "mes",
    "nos", "vos", "leur", "leurs", "car", "or", "très", "bien", "encore", "déjà",
    "tous", "toute", "toutes", "cet", "dont", "où", "peut", "faut", "notre", "votre",
    "miniature", "cliquant", "consulter", "intervention",
}


# ==============================================================================
# 2. PRÉPARATION COMMUNE (TRAIN & TEST)
# ==============================================================================
def safe_col(df: pd.DataFrame, col: str, default: float = 0.0) -> pd.Series:
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce").fillna(default)
    return pd.Series(default, index=df.index, dtype=np.float64)


def prepare_dataframe(df_raw: pd.DataFrame, cfg: PipelineConfig, apply_source_filter: bool = True) -> pd.DataFrame:
    df = df_raw.copy()
    if "source" in df.columns:
        df["source"] = df["source"].astype(str).str.strip()
        if apply_source_filter and cfg.source_filter:
            df = df[df["source"].isin(cfg.source_filter)].copy().reset_index(drop=True)
        else:
            df = df.reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    if "id" not in df.columns:
        df = pd.concat([pd.Series(np.arange(len(df)), name="id", index=df.index), df], axis=1)

    if cfg.text_col not in df.columns:
        df[cfg.text_col] = ""
    else:
        df[cfg.text_col] = df[cfg.text_col].fillna("").astype(str)

    if "log_n_words" not in df.columns:
        word_counts = df[cfg.text_col].str.split().str.len().fillna(0)
        df = pd.concat([df, pd.Series(np.log1p(word_counts), name="log_n_words", index=df.index)], axis=1)

    return df


def compute_initial_va_scores(df: pd.DataFrame) -> pd.DataFrame:
    v_mean = safe_col(df, "nrc_V_mean", 0.5)
    v_balance = 0.5 + 0.5 * (
        safe_col(df, "nrc_V_fraction_above_060", 0.0) - safe_col(df, "nrc_V_fraction_below_040", 0.0)
    )
    v_extremes = 0.5 * (safe_col(df, "nrc_V_q10", 0.5) + safe_col(df, "nrc_V_q90", 0.5))
    v_hi_arousal = 0.5 + 0.5 * (
        safe_col(df, "ctx_positive_high_arousal_fraction", 0.0)
        - safe_col(df, "ctx_negative_high_arousal_fraction", 0.0)
    )
    v_neg_shift = -0.15 * safe_col(df, "ctx_negation_scope_hit_fraction", 0.0) * (
        safe_col(df, "ctx_negation_scope_valence_mean", 0.5) - 0.5
    )

    est_valence = np.clip(
        0.38 * v_mean + 0.30 * v_balance + 0.17 * v_extremes + 0.15 * v_hi_arousal + v_neg_shift,
        0.0, 1.0,
    )

    a_mean = safe_col(df, "nrc_A_mean", 0.45)
    a_q90 = safe_col(df, "nrc_A_q90", 0.45)
    a_burst = np.clip(0.30 + 0.70 * safe_col(df, "ctx_high_arousal_fraction", 0.0), 0.0, 1.0)

    excl_boost = 0.08 * np.tanh(np.log1p(safe_col(df, "exclamation_density", 0.0).clip(lower=0)) / 2.5)
    quest_boost = 0.03 * np.tanh(np.log1p(safe_col(df, "question_density", 0.0).clip(lower=0)) / 2.5)
    caps_boost = 0.05 * safe_col(df, "uppercase_word_fraction", 0.0).clip(0.0, 1.0)
    inter_boost = 0.04 * safe_col(df, "interruption_cue_present", 0.0).clip(0.0, 1.0)

    est_arousal = np.clip(
        0.45 * a_mean + 0.30 * a_q90 + 0.25 * a_burst + excl_boost + quest_boost + caps_boost + inter_boost,
        0.0, 1.0,
    )
    return pd.DataFrame({"est_valence": est_valence, "est_arousal": est_arousal}, index=df.index)


def build_lvl1_features(df: pd.DataFrame, cfg: PipelineConfig, expected_cols: Optional[List[str]] = None) -> pd.DataFrame:
    if expected_cols is None:
        selected = []
        for c in df.columns:
            if c == "nrc_word_coverage" or c.startswith("nrc_V_") or c.startswith("nrc_A_"):
                selected.append(c)
            elif cfg.include_dominance and c.startswith("nrc_D_"):
                selected.append(c)
            elif c.startswith("ctx_"):
                selected.append(c)
            elif c in EXPRESSIVE_PRAGMATIC_LVL1:
                selected.append(c)
            elif cfg.include_en_pragmatic and not cfg.drop_en_features_lvl1 and c in EN_PRAGMATIC_LVL1:
                selected.append(c)
        X_df = df[selected].copy()
    else:
        X_df = df.reindex(columns=expected_cols).copy()

    if {"ctx_before_exclamation_arousal_mean", "exclamation_present"}.issubset(X_df.columns):
        X_df["ctx_before_exclamation_arousal_mean"] = (
            (pd.to_numeric(X_df["ctx_before_exclamation_arousal_mean"], errors="coerce") - 0.5)
            * pd.to_numeric(X_df["exclamation_present"], errors="coerce")
        )
    if {"ctx_after_question_valence_mean", "question_present"}.issubset(X_df.columns):
        X_df["ctx_after_question_valence_mean"] = (
            (pd.to_numeric(X_df["ctx_after_question_valence_mean"], errors="coerce") - 0.5)
            * pd.to_numeric(X_df["question_present"], errors="coerce")
        )

    if cfg.log1p_punct_lvl1:
        for col in ["exclamation_density", "question_density", "ellipsis_density", "repeated_punctuation_density"]:
            if col in X_df.columns:
                X_df[col] = np.log1p(np.maximum(0.0, pd.to_numeric(X_df[col], errors="coerce")))

    return X_df


def build_lvl2_features(df_sub: pd.DataFrame, cfg: PipelineConfig, expected_cols: Optional[List[str]] = None) -> pd.DataFrame:
    if expected_cols is None:
        selected = []
        for c in df_sub.columns:
            if c == "nrc_word_coverage" or c.startswith("nrc_V_") or c.startswith("nrc_A_"):
                selected.append(c)
            elif cfg.include_dominance and c.startswith("nrc_D_"):
                selected.append(c)
            elif c.startswith("ctx_") and c not in LVL2_CONTEXT_DROP:
                selected.append(c)
            elif c in LVL2_NATIVE_PRAGMATIC:
                selected.append(c)
            elif cfg.include_en_pragmatic and c in LVL2_EN_PRAGMATIC:
                selected.append(c)
        return df_sub[selected].copy()
    return df_sub.reindex(columns=expected_cols).copy()


# ==============================================================================
# 3. FIT & PREDICT DU MOTEUR DE CLUSTERING HIÉRARCHIQUE
# ==============================================================================
def fit_hybrid_cah_stage(
    X_df: pd.DataFrame,
    df_meta: pd.DataFrame,
    stage_name: str,
    cfg: PipelineConfig,
    winsorize_q: Optional[Tuple[float, float]],
    use_pca: bool,
    pca_components: float,
    n_micro: int,
    k_range: Tuple[int, int],
    force_k: Optional[int],
):
    X_work = X_df.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna(axis=1, how="all")
    raw_medians = X_work.median()
    X_imp = X_work.fillna(raw_medians)

    if winsorize_q is not None:
        q_low, q_high = winsorize_q
        low_b = X_imp.quantile(q_low)
        high_b = X_imp.quantile(q_high)
        X_imp = X_imp.clip(lower=low_b, upper=high_b, axis=1)
    else:
        low_b, high_b = None, None

    variances = X_imp.var()
    kept_cols = variances[variances > 1e-10].index.tolist()
    X_imp = X_imp[kept_cols]
    medians_kept = raw_medians[kept_cols].fillna(0.0)
    low_kept = low_b[kept_cols] if low_b is not None else None
    high_kept = high_b[kept_cols] if high_b is not None else None

    # Standardisation (globale ou par source)
    global_scaler = StandardScaler().fit(X_imp)
    per_source_stats = None
    if cfg.standardize_per_source and "source" in df_meta.columns and df_meta["source"].nunique() > 1:
        per_source_stats = {}
        X_scaled = np.zeros_like(X_imp.to_numpy(), dtype=np.float64)
        for src, idx in df_meta.groupby("source").groups.items():
            sub = X_imp.loc[idx]
            mu = sub.mean()
            sd = sub.std(ddof=0).replace(0, 1)
            per_source_stats[src] = (mu, sd)
            pos = df_meta.index.get_indexer(idx)
            X_scaled[pos] = ((sub - mu) / sd).to_numpy()
        X_scaled = np.nan_to_num(X_scaled, nan=0.0)
    else:
        X_scaled = global_scaler.transform(X_imp)

    # PCA
    pca_model = None
    if use_pca and X_scaled.shape[0] > 50 and X_scaled.shape[1] > 10:
        solver = "full" if isinstance(pca_components, float) else "randomized"
        n_comp = (
            min(pca_components, X_scaled.shape[0] - 1, X_scaled.shape[1])
            if isinstance(pca_components, int)
            else pca_components
        )
        pca_model = PCA(n_components=n_comp, svd_solver=solver, random_state=cfg.random_state)
        X_proc = pca_model.fit_transform(X_scaled)
        print(f"[{stage_name}] PCA ({solver}) : {X_scaled.shape[1]} -> {X_proc.shape[1]} axes ({pca_model.explained_variance_ratio_.sum():.1%})")
    else:
        X_proc = X_scaled
        print(f"[{stage_name}] Espace direct : {X_proc.shape[1]} axes.")

    # Micro-clusters -> CAH Ward
    n_samples = X_proc.shape[0]
    if n_samples > cfg.direct_cah_threshold:
        n_micro_eff = min(n_micro, max(10, n_samples // 4))
        mbk = MiniBatchKMeans(
            n_clusters=n_micro_eff,
            batch_size=cfg.mbk_batch_size,
            n_init=cfg.mbk_n_init,
            max_iter=cfg.mbk_max_iter,
            random_state=cfg.random_state,
        )
        micro_labels = mbk.fit_predict(X_proc)
        unique_micro = np.unique(micro_labels)
        centroids_valid = mbk.cluster_centers_[unique_micro]
        print(f"[{stage_name}] MiniBatchKMeans : {len(unique_micro)}/{n_micro_eff} micro-clusters actifs.")
    else:
        micro_labels = np.arange(n_samples)
        unique_micro = np.arange(n_samples)
        centroids_valid = X_proc

    Z = linkage(centroids_valid, method="ward", metric="euclidean")

    # Dendrogramme
    plt.figure(figsize=(13, 6))
    dendrogram(Z, truncate_mode="lastp", p=min(cfg.dendrogram_p, len(unique_micro)), leaf_rotation=90.0, leaf_font_size=9.0, show_contracted=True)
    plt.title(f"Dendrogramme Ward - {stage_name}")
    plt.tight_layout()
    plt.savefig(os.path.join(cfg.output_dir, f"dendrogramme_{stage_name}.png"), dpi=150)
    plt.close()

    # Silhouette
    rng = np.random.default_rng(cfg.random_state)
    if n_samples > cfg.silhouette_sample_size and "source" in df_meta.columns and df_meta["source"].nunique() > 1:
        eval_parts = []
        for _, idx in df_meta.reset_index(drop=True).groupby("source").groups.items():
            idx_arr = np.asarray(idx)
            n_take = min(len(idx_arr), max(1, int(round(cfg.silhouette_sample_size * len(idx_arr) / n_samples))))
            eval_parts.append(rng.choice(idx_arr, size=n_take, replace=False))
        eval_idx = np.concatenate(eval_parts)
    elif n_samples > cfg.silhouette_sample_size:
        eval_idx = rng.choice(n_samples, size=cfg.silhouette_sample_size, replace=False)
    else:
        eval_idx = np.arange(n_samples)

    X_eval = X_proc[eval_idx]
    valid_ks = [k for k in range(k_range[0], k_range[1]) if 2 <= k < len(unique_micro)] or [2]

    def map_k(k_val):
        macro_v = fcluster(Z, t=k_val, criterion="maxclust") - 1
        lookup = np.full(int(unique_micro.max()) + 1, -1, dtype=int)
        lookup[unique_micro] = macro_v
        return lookup[micro_labels], macro_v

    sil_scores = []
    for k in valid_ks:
        lbls, _ = map_k(k)
        le = lbls[eval_idx]
        sil_scores.append(silhouette_score(X_eval, le, metric="euclidean") if len(np.unique(le)) > 1 else -1.0)

    last_merges = Z[-min(15, len(Z)):, 2][::-1]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(valid_ks, sil_scores, marker="o", linewidth=2)
    axes[0].set_title(f"Silhouette - {stage_name}")
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(range(1, len(last_merges) + 1), last_merges, marker="s", color="darkorange")
    axes[1].set_title(f"Sauts de Ward - {stage_name}")
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(cfg.output_dir, f"choix_k_{stage_name}.png"), dpi=150)
    plt.close()

    best_k = valid_ks[int(np.argmax(sil_scores))]
    k_final = min(force_k, len(unique_micro) - 1) if force_k is not None else best_k
    final_labels, macro_for_valid = map_k(k_final)
    print(f"[{stage_name}] k auto={best_k} ({max(sil_scores):.4f}) -> Retenu : k={k_final}")

    # Si CAH directe (sans MiniBatchKMeans), on stocke les centroïdes des macro-clusters pour l'inférence
    if n_samples <= cfg.direct_cah_threshold:
        unique_macro = np.sort(np.unique(final_labels))
        infer_centroids = np.vstack([X_proc[final_labels == m].mean(axis=0) for m in unique_macro])
        infer_macro_map = unique_macro
    else:
        infer_centroids = centroids_valid
        infer_macro_map = macro_for_valid

    stage_artifact = {
        "kept_cols": kept_cols,
        "medians": medians_kept,
        "low_bounds": low_kept,
        "high_bounds": high_kept,
        "global_scaler": global_scaler,
        "per_source_stats": per_source_stats,
        "pca": pca_model,
        "infer_centroids": infer_centroids,
        "infer_macro_map": infer_macro_map,
    }
    return final_labels, stage_artifact


def predict_hybrid_cah_stage(X_df: pd.DataFrame, df_meta: pd.DataFrame, artifact: dict) -> np.ndarray:
    """Projette x_test dans le même espace et affecte au macro-cluster le plus proche."""
    kept_cols = artifact["kept_cols"]
    X_sub = X_df.reindex(columns=kept_cols).apply(pd.to_numeric, errors="coerce")
    X_sub = X_sub.replace([np.inf, -np.inf], np.nan).fillna(artifact["medians"])

    if artifact["low_bounds"] is not None and artifact["high_bounds"] is not None:
        X_sub = X_sub.clip(lower=artifact["low_bounds"], upper=artifact["high_bounds"], axis=1)

    if artifact["per_source_stats"] is not None and "source" in df_meta.columns:
        X_scaled = artifact["global_scaler"].transform(X_sub)
        for src, idx in df_meta.groupby("source").groups.items():
            if src in artifact["per_source_stats"]:
                mu, sd = artifact["per_source_stats"][src]
                pos = df_meta.index.get_indexer(idx)
                X_scaled[pos] = ((X_sub.loc[idx] - mu) / sd).to_numpy()
        X_scaled = np.nan_to_num(X_scaled, nan=0.0)
    else:
        X_scaled = artifact["global_scaler"].transform(X_sub)

    X_proc = artifact["pca"].transform(X_scaled) if artifact["pca"] is not None else X_scaled

    nearest_idx = pairwise_distances_argmin(X_proc, artifact["infer_centroids"], metric="euclidean")
    return artifact["infer_macro_map"][nearest_idx]


def select_cluster_to_split(df, cluster_col, min_pct, min_log_words, min_docs, prefix_filter=None) -> Optional[str]:
    stats = df.groupby(cluster_col).agg(n_docs=(cluster_col, "size"), mean_log_words=("log_n_words", "mean"))
    stats["pct"] = stats["n_docs"] / len(df)
    if prefix_filter is not None:
        stats = stats[stats.index.astype(str).str.startswith(prefix_filter)]
    cand = stats[(stats["pct"] >= min_pct) & (stats["n_docs"] >= min_docs) & (stats["mean_log_words"] >= min_log_words)]
    if cand.empty:
        cand = stats[(stats["pct"] >= min_pct) & (stats["n_docs"] >= min_docs)]
    if cand.empty:
        return None
    chosen = str(cand["n_docs"].idxmax())
    print(f"[Auto-Select] Cluster sélectionné pour éclatement : '{chosen}' (n={int(cand.loc[chosen, 'n_docs'])})")
    return chosen


# ==============================================================================
# 4. NIVEAU 3 : LEXIQUE NRC & SCORING TF-IDF (FIT / TRANSFORM)
# ==============================================================================
def load_nrc_vad_french(filepath: str):
    lex = pd.read_csv(filepath, sep="\t", dtype=str)
    lex.columns = [c.strip() for c in lex.columns]
    lex["fr"] = lex["French Word"].fillna("").str.strip().str.lower()
    for col in ["Valence", "Arousal", "Dominance"]:
        lex[col] = pd.to_numeric(lex[col], errors="coerce")
    lex = lex.dropna(subset=["Valence", "Arousal", "Dominance"]).copy()
    if lex["Valence"].min() < 0.0:
        for col in ["Valence", "Arousal", "Dominance"]:
            lex[col] = (lex[col] + 1.0) / 2.0
    lex = lex[
        (lex["fr"] != "") & (lex["fr"] != "no translation")
        & (~lex["fr"].str.contains(r"\s", regex=True))
        & (~lex["fr"].isin(INSTITUTIONAL_NEUTRAL_WORDS))
    ].copy()

    exact_df = lex.groupby("fr")[["Valence", "Arousal", "Dominance"]].mean()
    exact_lex = {w: (float(r.Valence), float(r.Arousal), float(r.Dominance)) for w, r in exact_df.iterrows()}

    lex["lemma"] = [simplemma.lemmatize(w, lang="fr") for w in lex["fr"]]
    lex_lem = lex[~lex["lemma"].isin(INSTITUTIONAL_NEUTRAL_WORDS)]
    lemma_df = lex_lem.groupby("lemma")[["Valence", "Arousal", "Dominance"]].mean()
    lemma_lex = {l: (float(r.Valence), float(r.Arousal), float(r.Dominance)) for l, r in lemma_df.iterrows()}
    return exact_lex, lemma_lex


def compute_tfidf_salience_features(
    texts: List[str],
    exact_lex: dict,
    lemma_lex: dict,
    idf_map: Optional[dict] = None,
    default_idf: Optional[float] = None,
):
    """Si idf_map est None -> fit TF-IDF (train) ; sinon -> réutilise idf_map figé (test)."""
    if idf_map is None:
        vec = TfidfVectorizer(
            token_pattern=r"(?u)[a-zA-ZÀ-ÿ]{2,}",
            lowercase=True,
            min_df=3 if len(texts) >= 100 else 1,
            max_df=0.85 if len(texts) >= 20 else 1.0,
        )
        vec.fit(texts)
        idf_map = dict(zip(vec.get_feature_names_out(), vec.idf_))
        default_idf = float(np.median(vec.idf_))

    unique_tokens = set()
    for t in texts:
        unique_tokens.update(WORD_RE.findall(t.lower()))

    vocab_vad = {}
    for tok in unique_tokens:
        if tok in INSTITUTIONAL_NEUTRAL_WORDS:
            continue
        if tok in exact_lex:
            vocab_vad[tok] = exact_lex[tok]
        else:
            lem = simplemma.lemmatize(tok, lang="fr")
            if lem not in INSTITUTIONAL_NEUTRAL_WORDS and lem in lemma_lex:
                vocab_vad[tok] = lemma_lex[lem]

    n = len(texts)
    out = {
        "tfidf_V": np.full(n, 0.52, dtype=np.float64),
        "tfidf_A": np.full(n, 0.45, dtype=np.float64),
        "tfidf_D": np.full(n, 0.52, dtype=np.float64),
        "v_pos_strength": np.zeros(n, dtype=np.float64),
        "v_neg_strength": np.zeros(n, dtype=np.float64),
        "a_high_peak": np.full(n, 0.45, dtype=np.float64),
        "v_polarity_spread": np.zeros(n, dtype=np.float64),
        "neg_pos_ratio_tfidf": np.zeros(n, dtype=np.float64),
    }

    for idx, text in enumerate(texts):
        tokens = WORD_RE.findall(text.lower())
        if not tokens:
            continue

        last_contrast_idx = -1
        for i, tok in enumerate(tokens):
            if tok in CONTRAST_WORDS:
                last_contrast_idx = i

        neg_window = 0
        mod_mult = 1.0
        a_mod_shift = 0.0
        sum_w_v = sum_wv_val = sum_w_a = sum_wa_val = sum_w_d = sum_wd_val = 0.0
        pos_mass = neg_mass = total_idf_mass = 0.0
        v_vals, v_weights, a_vals = [], [], []

        for i, tok in enumerate(tokens):
            if tok in NEGATION_WORDS:
                neg_window = 3
                continue
            if tok in INTENSIFIER_WORDS:
                mod_mult, a_mod_shift = 1.35, 0.12
                continue
            if tok in DOWNTONER_WORDS:
                mod_mult, a_mod_shift = 0.65, -0.08
                continue

            vad = vocab_vad.get(tok)
            if vad is None:
                if neg_window > 0:
                    neg_window -= 1
                mod_mult, a_mod_shift = 1.0, 0.0
                continue

            v, a, d = vad
            if neg_window > 0:
                v = 0.5 - 0.60 * (v - 0.5)
                neg_window -= 1
            if mod_mult != 1.0:
                v = float(np.clip(0.5 + mod_mult * (v - 0.5), 0.0, 1.0))
                a = float(np.clip(a + a_mod_shift, 0.0, 1.0))
                mod_mult, a_mod_shift = 1.0, 0.0

            c_mult = 1.45 if (last_contrast_idx != -1 and i > last_contrast_idx) else (0.75 if last_contrast_idx != -1 else 1.0)
            idf = idf_map.get(tok, default_idf) * c_mult

            wv = idf * (0.03 + abs(v - 0.5) ** 1.5)
            wa = idf * (0.03 + abs(a - 0.45) ** 1.5)
            wd = idf * (0.03 + abs(d - 0.5) ** 1.3)

            sum_w_v += wv; sum_wv_val += wv * v
            sum_w_a += wa; sum_wa_val += wa * a
            sum_w_d += wd; sum_wd_val += wd * d

            total_idf_mass += idf
            if v > 0.60:
                pos_mass += idf * (v - 0.5)
            elif v < 0.40:
                neg_mass += idf * (0.5 - v)

            v_vals.append(v); v_weights.append(wv); a_vals.append(a)

        if sum_w_v > 0:
            v_mean = sum_wv_val / sum_w_v
            out["tfidf_V"][idx] = v_mean
            out["tfidf_A"][idx] = sum_wa_val / sum_w_a
            out["tfidf_D"][idx] = sum_wd_val / sum_w_d
            out["v_polarity_spread"][idx] = float(
                np.sqrt(np.average((np.asarray(v_vals) - v_mean) ** 2, weights=np.asarray(v_weights)))
            )
            out["a_high_peak"][idx] = float(np.percentile(a_vals, 90))
            if total_idf_mass > 0:
                out["v_pos_strength"][idx] = pos_mass / total_idf_mass
                out["v_neg_strength"][idx] = neg_mass / total_idf_mass
            out["neg_pos_ratio_tfidf"][idx] = (pos_mass - neg_mass) / (pos_mass + neg_mass + 1e-6)

    return pd.DataFrame(out), idf_map, default_idf


# ==============================================================================
# 5. CALIBRATION & PROFILAGE
# ==============================================================================
def compute_ccc(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, dtype=np.float64), np.asarray(y_pred, dtype=np.float64)
    mu_x, mu_y = np.mean(y_true), np.mean(y_pred)
    var_x, var_y = np.var(y_true), np.var(y_pred)
    cov_xy = np.mean((y_true - mu_x) * (y_pred - mu_y))
    denom = var_x + var_y + (mu_x - mu_y) ** 2
    return float((2.0 * cov_xy) / denom) if denom > 1e-12 else 0.0


def fit_ccc_linear_calibrator(y_true, y_pred) -> Tuple[float, float]:
    mu_x, std_x = float(np.mean(y_true)), float(np.std(y_true))
    mu_y, std_y = float(np.mean(y_pred)), float(np.std(y_pred))
    if std_y < 1e-8 or std_x < 1e-8:
        return 1.0, 0.0
    corr = np.corrcoef(y_true, y_pred)[0, 1]
    a = (1.0 if (np.isnan(corr) or corr >= 0.0) else -1.0) * (std_x / std_y)
    b = mu_x - a * mu_y
    return float(a), float(b)


def assign_calibrated_label(row: pd.Series) -> str:
    v, a = row["est_valence"], row["est_arousal"]
    v_tag = "Très négatif" if v < 0.30 else ("Négatif" if v < 0.46 else ("Neutre / Équilibré" if v <= 0.60 else ("Positif" if v <= 0.72 else "Très positif")))
    a_tag = "Très calme" if a < 0.35 else ("Calme / Posé" if a < 0.46 else ("Arousal modéré" if a <= 0.51 else ("Activé" if a <= 0.62 else "Très activé")))
    return f"{v_tag} | {a_tag}"


# ==============================================================================
# 6. FONCTION PRINCIPALE D'ENTRAÎNEMENT (FIT & SAVE)
# ==============================================================================
def fit_pipeline(cfg: PipelineConfig):
    os.makedirs(cfg.output_dir, exist_ok=True)
    df_raw = pd.read_csv(cfg.csv_path)
    df = prepare_dataframe(df_raw, cfg, apply_source_filter=True)

    va_init = compute_initial_va_scores(df)
    df = pd.concat([df, va_init], axis=1)

    # --- Niveau 1 ---
    X_lvl1 = build_lvl1_features(df, cfg)
    labels_lvl1, art_lvl1 = fit_hybrid_cah_stage(
        X_lvl1, df, "01_niveau1", cfg, None, cfg.use_pca_lvl1, cfg.pca_components_lvl1, cfg.n_micro_lvl1, cfg.k_range_lvl1, cfg.force_k_lvl1
    )
    df = pd.concat([
        df,
        pd.Series([str(c) for c in labels_lvl1], name="cluster_lvl1", index=df.index),
        pd.Series([str(c) for c in labels_lvl1], name="cluster_final", index=df.index),
    ], axis=1)

    # --- Niveau 2 ---
    target_lvl1, art_lvl2 = None, None
    if cfg.enable_lvl2:
        target_lvl1 = select_cluster_to_split(df, "cluster_lvl1", cfg.lvl2_min_pct_to_split, cfg.lvl2_min_mean_log_words, cfg.min_docs_to_split)
    if target_lvl1 is not None:
        m2 = (df["cluster_lvl1"] == target_lvl1)
        df_sub2 = df.loc[m2].copy()
        X_lvl2 = build_lvl2_features(df_sub2, cfg)
        if X_lvl2.shape[1] >= 2 and len(df_sub2) >= cfg.min_docs_to_split:
            labels_lvl2, art_lvl2 = fit_hybrid_cah_stage(
                X_lvl2, df_sub2, "02_niveau2_zoom", cfg, cfg.winsorize_lvl2, cfg.use_pca_lvl2, cfg.pca_components_lvl2, cfg.n_micro_lvl2, cfg.k_range_lvl2, cfg.force_k_lvl2
            )
            df.loc[m2, "cluster_final"] = [f"{target_lvl1}_{c}" for c in labels_lvl2]

    # --- Niveau 3 ---
    target_lvl2, art_lvl3, stage3_lex = None, None, None
    if cfg.enable_lvl3:
        prefix = f"{target_lvl1}_" if target_lvl1 is not None else None
        target_lvl2 = select_cluster_to_split(df, "cluster_final", cfg.lvl3_min_pct_to_split, cfg.lvl3_min_mean_log_words, cfg.min_docs_to_split, prefix_filter=prefix)
    if target_lvl2 is not None and os.path.exists(cfg.nrc_vad_fr_path):
        m3 = (df["cluster_final"] == target_lvl2)
        df_sub3 = df.loc[m3].copy()
        texts_3 = df_sub3[cfg.text_col].tolist()
        exact_lex, lemma_lex = load_nrc_vad_french(cfg.nrc_vad_fr_path)
        feat_3, idf_map, default_idf = compute_tfidf_salience_features(texts_3, exact_lex, lemma_lex)
        labels_lvl3, art_lvl3 = fit_hybrid_cah_stage(
            feat_3, df_sub3, "03_niveau3_tfidf", cfg, cfg.winsorize_lvl3, False, 1.0, cfg.n_micro_lvl3, cfg.k_range_lvl3, cfg.force_k_lvl3
        )
        stage3_lex = {"exact_lex": exact_lex, "lemma_lex": lemma_lex, "idf_map": idf_map, "default_idf": default_idf}
        df.loc[m3, "cluster_final"] = [f"{target_lvl2}_{c}" for c in labels_lvl3]
        df.loc[m3, "est_valence"] = np.clip(feat_3["tfidf_V"].values + cfg.stage3_valence_offset, 0.0, 1.0)
        df.loc[m3, "est_arousal"] = np.clip(feat_3["tfidf_A"].values + cfg.stage3_arousal_offset, 0.0, 1.0)

    # --- Calibration ---
    cal_a_v, cal_b_v = cfg.valence_affine_a, cfg.valence_affine_b
    cal_a_a, cal_b_a = cfg.arousal_affine_a, cfg.arousal_affine_b
    df["est_valence"] = np.clip(cal_a_v * df["est_valence"] + cal_b_v, 0.0, 1.0)
    df["est_arousal"] = np.clip(cal_a_a * df["est_arousal"] + cal_b_a, 0.0, 1.0)

    if cfg.gold_labels_csv and os.path.exists(cfg.gold_labels_csv):
        gold = pd.read_csv(cfg.gold_labels_csv).dropna(subset=["gold_valence", "gold_arousal"])
        merged = df[["id", "est_valence", "est_arousal"]].merge(gold[["id", "gold_valence", "gold_arousal"]], on="id")
        if len(merged) >= 15:
            a_v2, b_v2 = fit_ccc_linear_calibrator(merged["gold_valence"], merged["est_valence"])
            a_a2, b_a2 = fit_ccc_linear_calibrator(merged["gold_arousal"], merged["est_arousal"])
            df["est_valence"] = np.clip(a_v2 * df["est_valence"] + b_v2, 0.0, 1.0)
            df["est_arousal"] = np.clip(a_a2 * df["est_arousal"] + b_a2, 0.0, 1.0)
            # Compose les deux transformations affines
            cal_b_v = a_v2 * cal_b_v + b_v2; cal_a_v = a_v2 * cal_a_v
            cal_b_a = a_a2 * cal_b_a + b_a2; cal_a_a = a_a2 * cal_a_a

    v_med, v_std = float(df["est_valence"].median()), max(float(df["est_valence"].std()), 1e-6)
    a_med, a_std = float(df["est_arousal"].median()), max(float(df["est_arousal"].std()), 1e-6)
    df = pd.concat([
        df,
        ((df["est_valence"] - v_med) / v_std).rename("z_valence"),
        ((df["est_arousal"] - a_med) / a_std).rename("z_arousal"),
    ], axis=1)

    # Table de référence des profils par classe
    summary = df.groupby("cluster_final")[["est_valence", "est_arousal", "z_valence", "z_arousal", "log_n_words"]].mean().round(4)
    summary.insert(0, "n_docs", df["cluster_final"].value_counts().reindex(summary.index))
    summary.insert(1, "pct_docs", (summary["n_docs"] / len(df) * 100).round(2))
    summary["profil_affectif"] = summary.apply(assign_calibrated_label, axis=1)
    summary = summary.sort_values("est_valence", ascending=True)
    cluster_label_map = summary["profil_affectif"].to_dict()

    # Sauvegarde du bundle complet pour l'inférence sur x_test
    bundle = {
        "cfg": cfg,
        "lvl1_raw_cols": X_lvl1.columns.tolist(),
        "art_lvl1": art_lvl1,
        "target_lvl1": target_lvl1,
        "lvl2_raw_cols": X_lvl2.columns.tolist() if art_lvl2 is not None else None,
        "art_lvl2": art_lvl2,
        "target_lvl2": target_lvl2,
        "art_lvl3": art_lvl3,
        "stage3_lex": stage3_lex,
        "cal_params": {
            "cal_a_v": cal_a_v, "cal_b_v": cal_b_v,
            "cal_a_a": cal_a_a, "cal_b_a": cal_b_a,
            "v_med": v_med, "v_std": v_std,
            "a_med": a_med, "a_std": a_std,
        },
        "cluster_label_map": cluster_label_map,
    }
    model_path = os.path.join(cfg.output_dir, cfg.model_filename)
    joblib.dump(bundle, model_path, compress=3)
    print(f"[OK] Modèle complet sauvegardé pour l'inférence : {model_path}")

    summary.to_csv(os.path.join(cfg.output_dir, "profil_clusters_train.csv"))
    return df, summary, model_path


# ==============================================================================
# 7. FONCTION D'INFÉRENCE SUR x_test (PREDICT)
# ==============================================================================
def predict_pipeline(
    x_test: Union[str, pd.DataFrame],
    model_path: str,
    output_csv: Optional[str] = None,
    apply_source_filter: bool = False,
) -> pd.DataFrame:
    """
    Applique le pipeline figé (appris sur x_train) à un nouveau dataset x_test
    (chemin CSV ou DataFrame pandas), quelle que soit sa taille (1 ligne ou 100k lignes).
    """
    bundle = joblib.load(model_path)
    cfg: PipelineConfig = bundle["cfg"]

    df_raw = pd.read_csv(x_test) if isinstance(x_test, str) else x_test
    df = prepare_dataframe(df_raw, cfg, apply_source_filter=apply_source_filter)

    if len(df) == 0:
        raise ValueError("x_test est vide après préparation/filtrage.")

    # 1) Scores initiaux
    va_init = compute_initial_va_scores(df)
    df = pd.concat([df, va_init], axis=1)

    # 2) Niveau 1
    X_lvl1 = build_lvl1_features(df, cfg, expected_cols=bundle["lvl1_raw_cols"])
    labels_lvl1 = predict_hybrid_cah_stage(X_lvl1, df, bundle["art_lvl1"])
    cluster_lvl1 = pd.Series([str(c) for c in labels_lvl1], name="cluster_lvl1", index=df.index)
    cluster_final = cluster_lvl1.copy().rename("cluster_final")
    df = pd.concat([df, cluster_lvl1, cluster_final], axis=1)

    # 3) Niveau 2 (routage uniquement sur target_lvl1 si présent dans x_test)
    target_lvl1 = bundle["target_lvl1"]
    if target_lvl1 is not None and bundle["art_lvl2"] is not None:
        m2 = (df["cluster_lvl1"] == target_lvl1)
        if m2.any():
            df_sub2 = df.loc[m2].copy()
            X_lvl2 = build_lvl2_features(df_sub2, cfg, expected_cols=bundle["lvl2_raw_cols"])
            labels_lvl2 = predict_hybrid_cah_stage(X_lvl2, df_sub2, bundle["art_lvl2"])
            df.loc[m2, "cluster_final"] = [f"{target_lvl1}_{c}" for c in labels_lvl2]

    # 4) Niveau 3 (routage uniquement sur target_lvl2 si présent dans x_test)
    target_lvl2 = bundle["target_lvl2"]
    if target_lvl2 is not None and bundle["art_lvl3"] is not None and bundle["stage3_lex"] is not None:
        m3 = (df["cluster_final"] == target_lvl2)
        if m3.any():
            df_sub3 = df.loc[m3].copy()
            lex = bundle["stage3_lex"]
            feat_3, _, _ = compute_tfidf_salience_features(
                df_sub3[cfg.text_col].tolist(),
                lex["exact_lex"],
                lex["lemma_lex"],
                idf_map=lex["idf_map"],
                default_idf=lex["default_idf"],
            )
            labels_lvl3 = predict_hybrid_cah_stage(feat_3, df_sub3, bundle["art_lvl3"])
            df.loc[m3, "cluster_final"] = [f"{target_lvl2}_{c}" for c in labels_lvl3]
            df.loc[m3, "est_valence"] = np.clip(feat_3["tfidf_V"].values + cfg.stage3_valence_offset, 0.0, 1.0)
            df.loc[m3, "est_arousal"] = np.clip(feat_3["tfidf_A"].values + cfg.stage3_arousal_offset, 0.0, 1.0)

    # 5) Calibration et Z-scores appris sur x_train
    cp = bundle["cal_params"]
    df["est_valence"] = np.clip(cp["cal_a_v"] * df["est_valence"] + cp["cal_b_v"], 0.0, 1.0)
    df["est_arousal"] = np.clip(cp["cal_a_a"] * df["est_arousal"] + cp["cal_b_a"], 0.0, 1.0)

    df = pd.concat([
        df,
        ((df["est_valence"] - cp["v_med"]) / cp["v_std"]).rename("z_valence"),
        ((df["est_arousal"] - cp["a_med"]) / cp["a_std"]).rename("z_arousal"),
        df["cluster_final"].map(bundle["cluster_label_map"]).fillna("Autre").rename("profil_affectif"),
    ], axis=1)

    out_cols = [
        c for c in [
            "id", cfg.text_col, "date", "source",
            "cluster_lvl1", "cluster_final", "profil_affectif",
            "est_valence", "est_arousal", "z_valence", "z_arousal",
        ]
        if c in df.columns
    ]
    res = df[out_cols].copy()

    if output_csv is not None:
        res.to_csv(output_csv, index=False)
        print(f"[OK] Prédictions sur x_test exportées ({len(res)} lignes) : {output_csv}")

    return res


# ==============================================================================
# 8. EXEMPLE D'UTILISATION (TRAIN PUIS INFÉRENCE SUR x_test)
# ==============================================================================
if __name__ == "__main__":
    # --- ÉTAPE A : Entraînement sur x_train (une seule fois) ---
    cfg = PipelineConfig(
        csv_path="x_train.csv",
        nrc_vad_fr_path="data/French-NRC-VAD-Lexicon.txt",
        output_dir="resultats_pipeline_fr",
    )
    _, _, saved_model_path = fit_pipeline(cfg)

    # --- ÉTAPE B : Inférence sur x_test (sans jamais refitter !) ---
    # Vous pouvez passer un chemin CSV ("x_test.csv") ou directement un DataFrame pandas.
    preds_test = predict_pipeline(
        x_test="x_test.csv",
        model_path=saved_model_path,
        output_csv="resultats_pipeline_fr/predictions_x_test.csv",
        apply_source_filter=True,  # Mettre False si x_test est déjà filtré sur le français
    )
    print(preds_test.head())