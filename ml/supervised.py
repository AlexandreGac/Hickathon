import os
import re
import gc
import math
import json
import joblib
from dataclasses import dataclass, asdict, field
from typing import Optional, Tuple, List, Dict, Union
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import simplemma
from sklearn.feature_extraction.text import TfidfVectorizer


# ==============================================================================
# 0. CONFIGURATION CENTRALISÉE (FR + EN)
# ==============================================================================
@dataclass
class LangBranchConfig:
    lang: str
    sources: List[str]
    nrc_vad_path: str
    branch_valence_offset: float = 0.00
    branch_arousal_offset: float = 0.00


@dataclass
class PipelineConfig:
    # --- Entrées / Sorties (compatibles directement avec format.py) ---
    train_csv_path: str = "data/x_train_final.csv"
    test_csv_path: str = "data/x_test_final.csv"
    output_dir: str = "ml/resultats_multilingue"
    model_filename: str = "modele_va_unsupervised.joblib"
    test_output_csv: str = "ml/resultats_multilingue/predictions_x_test_pour_parseur.csv"
    text_col: str = "clean_text"

    # --- Branches par langue ---
    fr: LangBranchConfig = field(default_factory=lambda: LangBranchConfig(
        lang="fr",
        sources=["senat", "assemblee"],
        nrc_vad_path="data/French-NRC-VAD-Lexicon.txt",
    ))
    en: LangBranchConfig = field(default_factory=lambda: LangBranchConfig(
        lang="en",
        sources=["uk_commons", "us_congress"],
        nrc_vad_path="data/NRC-VAD-Lexicon.txt",
    ))

    # --- Calibration non supervisée pour Lin's CCC (avant agrégation par id) ---
    # L'agrégation des chunks dans format.py réduisant légèrement la std (~10-15%),
    # cibler 0.13 / 0.12 au niveau chunk donne ~0.11 / 0.10 au niveau document.
    target_valence_mean: float = 0.49
    target_valence_std: float = 0.13
    target_arousal_mean: float = 0.47
    target_arousal_std: float = 0.12
    tanh_soft_clip: float = 3.0       # Compresse en douceur au-delà de +/-3 sigma

    # --- Paramètres NLP & Lissage ---
    bayes_prior_m: float = 2.5        # Lissage des chunks avec < 2-3 mots NRC reconnus
    winsorize_q: Tuple[float, float] = (0.001, 0.999)
    include_dominance: bool = True

    # --- Performance sur 1M de lignes ---
    predict_chunk_size: int = 100_000
    n_examples_per_extreme: int = 8


# ==============================================================================
# 1. RESSOURCES LINGUISTIQUES FR & EN
# ==============================================================================
WORD_RE = re.compile(r"[a-zA-ZÀ-ÿ]{2,}")
EN_CONTRACTION_RE = re.compile(r"n['’]t\b")
FR_NEG_ELISION_RE = re.compile(r"\bn['’]([a-zA-ZÀ-ÿ]+)")

INSTITUTIONAL_NEUTRAL_FR = {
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
    "vidéo", "disponible", "uniquement", "miniature", "cliquant", "consulter", "intervention",
    # Protocole parlementaire qui gonflait artificiellement la valence moyenne :
    "cher", "chère", "chers", "chères", "député", "députés", "députée",
    "sénateur", "sénateurs", "sénatrice", "chambre", "hémicycle", "tribune",
    "ordre", "jour", "procédure", "règlement", "question", "questions",
    "réponse", "réponses", "ministère", "secrétaire", "premier", "première",
    "motion", "résolution", "majorité", "opposition", "publique", "public",
    # Verbes & outils neutres :
    "être", "avoir", "faire", "dire", "aller", "voir", "savoir", "pouvoir", "falloir",
    "celui", "celle", "ceux", "celles", "cette", "dans", "pour", "avec", "sous", "sur",
    "comme", "aussi", "ainsi", "alors", "donc", "entre", "depuis", "pendant", "avant", "après",
}

LANG_PACKS = {
    "fr": {
        "neutral": INSTITUTIONAL_NEUTRAL_FR,
        "negation": {"ne", "pas", "non", "jamais", "aucun", "aucune", "aucuns", "aucunes", "rien", "sans", "nullement", "guère", "point", "ni"},
        "intensifier": {"très", "extrêmement", "profondément", "particulièrement", "totalement", "absolument", "gravement", "vivement", "hautement", "véritablement", "fortement", "considérablement", "immensément", "pleinement", "vraiment", "excessivement", "terriblement", "infiniment", "trop", "tout"},
        "downtoner": {"peu", "légèrement", "assez", "plutôt", "modérément", "faiblement", "quelque", "relativement", "partiellement", "presque", "quasi"},
        "contrast": {"mais", "cependant", "toutefois", "néanmoins", "pourtant", "malgré"},
    },
    "en": {
        "neutral": {
            "mr", "mrs", "ms", "dr", "speaker", "madam", "chairman", "chairwoman", "chair",
            "gentlewoman", "gentleman", "lady", "lord", "hon", "honourable", "honorable",
            "distinguished", "friend", "friends", "dear", "member", "members", "colleague", "colleagues",
            "minister", "ministers", "secretary", "premier", "prime",
            "state", "government", "opposition", "majority", "minority", "house", "commons", "lords", "senate",
            "congress", "senator", "senators", "representative", "representatives", "congressman", "congresswoman",
            "committee", "subcommittee", "parliament", "parliamentary", "bill", "bills",
            "act", "acts", "amendment", "amendments", "clause", "clauses", "section",
            "subsection", "schedule", "motion", "motions", "resolution", "order", "orders",
            "debate", "debates", "reading", "division", "vote", "votes", "voting",
            "aye", "ayes", "noes", "nay", "nays", "yield", "yielded", "yielding", "floor",
            "time", "minute", "minutes", "hour", "hours", "adjourn", "adjourned", "adjournment",
            "suspend", "suspended", "suspension", "resume", "resumed", "proceed", "proceeding",
            "withdraw", "withdrawn", "statement", "report", "reports", "paper", "papers",
            "question", "questions", "answer", "answers", "beg", "move", "moved", "second",
            "seconded", "concur", "table", "tabled", "clerk", "whip", "whips", "bench", "benches",
            "party", "parties", "constituent", "constituents", "constituency", "district",
            "states", "united", "kingdom", "britain", "british", "america", "american", "country",
            "national", "public", "be", "is", "am", "are", "was", "were", "been", "being",
            "have", "has", "had", "having", "do", "does", "did", "doing", "will", "would",
            "shall", "should", "can", "could", "may", "might", "must", "that", "this",
            "these", "those", "which", "who", "whom", "whose", "what", "where", "when", "why", "how",
            "with", "from", "into", "onto", "upon", "about", "over", "under", "between",
            "through", "during", "before", "after", "above", "below", "such", "same", "other",
            "another", "also", "well", "even", "still", "already", "yet", "here", "there",
        },
        "negation": {
            "not", "no", "never", "neither", "nor", "none", "nothing", "nowhere", "nobody",
            "cannot", "cant", "without", "hardly", "scarcely", "barely",
        },
        "intensifier": {
            "very", "extremely", "deeply", "particularly", "totally", "completely",
            "absolutely", "gravely", "strongly", "highly", "truly", "really", "greatly",
            "enormously", "profoundly", "seriously", "utterly", "terribly", "remarkably",
            "extraordinarily", "overwhelmingly", "too", "quite",
        },
        "downtoner": {
            "slightly", "somewhat", "rather", "fairly", "moderately", "mildly",
            "partly", "partially", "almost", "nearly", "relatively", "little",
        },
        "contrast": {"but", "however", "nevertheless", "nonetheless", "yet", "although", "though", "whereas", "despite"},
    },
}


# ==============================================================================
# 2. UTILITAIRES DATAFRAME & ROUTAGE PAR LANGUE
# ==============================================================================
def safe_col(df: pd.DataFrame, col: str, default: float = 0.0) -> np.ndarray:
    if col in df.columns:
        arr = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
        return np.nan_to_num(arr, nan=default, posinf=default, neginf=default)
    return np.full(len(df), default, dtype=np.float64)


def detect_lang_fallback(text: str) -> str:
    t = text.lower()
    if any(ch in t for ch in "éèêàùçîô"):
        return "fr"
    tokens = set(WORD_RE.findall(t))
    fr_hits = len(tokens & {"le", "la", "les", "des", "est", "dans", "pour", "pas"})
    en_hits = len(tokens & {"the", "and", "of", "to", "is", "in", "that", "for"})
    return "fr" if fr_hits > en_hits else "en"


def assign_language_column(df: pd.DataFrame, cfg: PipelineConfig) -> pd.Series:
    source_to_lang = {s: "fr" for s in cfg.fr.sources}
    source_to_lang.update({s: "en" for s in cfg.en.sources})

    if "source" in df.columns:
        langs = df["source"].astype(str).str.strip().map(source_to_lang)
        missing_mask = langs.isna()
        if missing_mask.any():
            langs.loc[missing_mask] = df.loc[missing_mask, cfg.text_col].astype(str).map(detect_lang_fallback)
        return langs.rename("lang")
    return df[cfg.text_col].astype(str).map(detect_lang_fallback).rename("lang")


def prepare_base_dataframe(df_raw: pd.DataFrame, cfg: PipelineConfig) -> pd.DataFrame:
    df = df_raw.copy()
    df["_orig_row_idx"] = np.arange(len(df), dtype=np.int64)

    if "source" in df.columns:
        df["source"] = df["source"].astype(str).str.strip()
    if "id" not in df.columns:
        df["id"] = np.arange(len(df))
    if cfg.text_col not in df.columns:
        df[cfg.text_col] = ""
    else:
        df[cfg.text_col] = df[cfg.text_col].fillna("").astype(str)

    if "log_n_words" not in df.columns:
        wc = df[cfg.text_col].str.split().str.len().fillna(0)
        df["log_n_words"] = np.log1p(wc)

    df["lang"] = assign_language_column(df, cfg)
    return df


# ==============================================================================
# 3. LEXIQUE NRC VAD & EXTRACTION TF-IDF × SAILLANCE OPTIMISÉE
# ==============================================================================
def load_nrc_vad_lexicon(filepath: str, lang: str) -> Tuple[dict, dict]:
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Lexique NRC introuvable : {filepath}")

    with open(filepath, "r", encoding="utf-8") as f:
        first_parts = f.readline().rstrip("\r\n").split("\t")

    has_header = False
    if len(first_parts) >= 2:
        try:
            float(first_parts[1])
        except ValueError:
            has_header = True

    if has_header:
        lex = pd.read_csv(filepath, sep="\t", dtype=str)
        lex.columns = [c.strip() for c in lex.columns]
    else:
        if len(first_parts) == 4:
            cols = ["Word", "Valence", "Arousal", "Dominance"]
        elif len(first_parts) == 5:
            cols = ["English Word", "Valence", "Arousal", "Dominance", "French Word"]
        else:
            raise ValueError(f"Nombre de colonnes inattendu ({len(first_parts)}) dans {filepath}")
        lex = pd.read_csv(filepath, sep="\t", header=None, names=cols, dtype=str)

    if lang == "fr":
        word_col = "French Word" if "French Word" in lex.columns else lex.columns[-1]
    else:
        word_col = "Word" if "Word" in lex.columns else ("English Word" if "English Word" in lex.columns else lex.columns[0])

    neutral_set = LANG_PACKS[lang]["neutral"]
    lex["term"] = lex[word_col].fillna("").str.strip().str.lower()
    for col in ["Valence", "Arousal", "Dominance"]:
        lex[col] = pd.to_numeric(lex[col], errors="coerce")

    lex = lex.dropna(subset=["Valence", "Arousal", "Dominance"]).copy()
    if lex["Valence"].min() < 0.0:
        for col in ["Valence", "Arousal", "Dominance"]:
            lex[col] = (lex[col] + 1.0) / 2.0

    lex = lex[
        (lex["term"] != "") & (lex["term"] != "no translation")
        & (~lex["term"].str.contains(r"\s", regex=True))
        & (~lex["term"].isin(neutral_set))
    ].copy()

    exact_df = lex.groupby("term")[["Valence", "Arousal", "Dominance"]].mean()
    exact_lex = {w: (float(r.Valence), float(r.Arousal), float(r.Dominance)) for w, r in exact_df.iterrows()}

    lex["lemma"] = [simplemma.lemmatize(w, lang=lang) for w in lex["term"]]
    lex_lem = lex[~lex["lemma"].isin(neutral_set)]
    lemma_df = lex_lem.groupby("lemma")[["Valence", "Arousal", "Dominance"]].mean()
    lemma_lex = {l: (float(r.Valence), float(r.Arousal), float(r.Dominance)) for l, r in lemma_df.iterrows()}

    print(f"  [Info] Lexique NRC ({lang.upper()}) : {len(exact_lex)} formes exactes | {len(lemma_lex)} lemmes.")
    return exact_lex, lemma_lex


def normalize_text_for_vad(text: str, lang: str) -> str:
    t = text.lower()
    if lang == "en":
        return EN_CONTRACTION_RE.sub(" not", t)
    # Correction FR : "je n'aime pas" -> "je ne aime pas" pour ne pas rater la négation
    return FR_NEG_ELISION_RE.sub(r"ne \1", t)


def compute_tfidf_salience_features(
    texts: List[str],
    lang: str,
    exact_lex: dict,
    lemma_lex: dict,
    bayes_prior_m: float = 2.5,
    idf_map: Optional[dict] = None,
    default_idf: Optional[float] = None,
    vocab_vad_cache: Optional[dict] = None,
) -> Tuple[pd.DataFrame, dict, float, dict]:
    """
    Calcul rapide et vectorisé/optimisé de TF-IDF × Saillance NRC sur 100% des textes.
    Inclut : négations FR/EN corrigées, intensifieurs/atténuateurs, contrastes,
    et lissage bayésien sur les textes courts.
    """
    pack = LANG_PACKS[lang]
    neutral_set = pack["neutral"]
    neg_set = pack["negation"]
    int_set = pack["intensifier"]
    down_set = pack["downtoner"]
    contrast_set = pack["contrast"]

    norm_texts = [normalize_text_for_vad(t, lang) for t in texts]

    if idf_map is None:
        vec = TfidfVectorizer(
            token_pattern=r"(?u)[a-zA-ZÀ-ÿ]{2,}",
            lowercase=False,
            min_df=5 if len(norm_texts) >= 200 else 1,
            max_df=0.85 if len(norm_texts) >= 20 else 1.0,
        )
        vec.fit(norm_texts)
        idf_map = dict(zip(vec.get_feature_names_out(), [float(x) for x in vec.idf_]))
        default_idf = float(np.median(vec.idf_))

    tokenized_docs = [WORD_RE.findall(t) for t in norm_texts]
    del norm_texts

    if vocab_vad_cache is None:
        vocab_vad_cache = {}

    unique_tokens = {tok for doc in tokenized_docs for tok in doc}
    for tok in unique_tokens:
        if tok in vocab_vad_cache:
            continue
        if tok in neutral_set:
            vocab_vad_cache[tok] = None
        elif tok in exact_lex:
            vocab_vad_cache[tok] = exact_lex[tok]
        else:
            lem = simplemma.lemmatize(tok, lang=lang)
            if lem not in neutral_set and lem in lemma_lex:
                vocab_vad_cache[tok] = lemma_lex[lem]
            else:
                vocab_vad_cache[tok] = None

    n = len(tokenized_docs)
    tfidf_V = np.full(n, 0.50, dtype=np.float64)
    tfidf_A = np.full(n, 0.45, dtype=np.float64)
    tfidf_D = np.full(n, 0.50, dtype=np.float64)
    v_pos_strength = np.zeros(n, dtype=np.float64)
    v_neg_strength = np.zeros(n, dtype=np.float64)
    a_high_peak = np.full(n, 0.45, dtype=np.float64)
    v_polarity_spread = np.zeros(n, dtype=np.float64)
    neg_pos_ratio_tfidf = np.zeros(n, dtype=np.float64)
    n_matched_vad = np.zeros(n, dtype=np.float64)

    for idx, tokens in enumerate(tokenized_docs):
        if not tokens:
            continue

        last_contrast_idx = -1
        for i, tok in enumerate(tokens):
            if tok in contrast_set:
                last_contrast_idx = i

        neg_window = 0
        mod_mult = 1.0
        a_mod_shift = 0.0
        sum_w_v = sum_wv_val = sum_wv_val2 = 0.0
        sum_w_a = sum_wa_val = 0.0
        sum_w_d = sum_wd_val = 0.0
        pos_mass = neg_mass = total_idf_mass = 0.0
        matched_cnt = 0
        a_vals = []

        for i, tok in enumerate(tokens):
            if tok in neg_set:
                neg_window = 2
                continue
            if tok in int_set:
                mod_mult, a_mod_shift = 1.35, 0.12
                continue
            if tok in down_set:
                mod_mult, a_mod_shift = 0.65, -0.08
                continue

            vad = vocab_vad_cache.get(tok)
            if vad is None:
                if neg_window > 0:
                    neg_window -= 1
                mod_mult, a_mod_shift = 1.0, 0.0
                continue

            v, a, d = vad
            matched_cnt += 1

            if neg_window > 0:
                v = 0.50 - 0.65 * (v - 0.50)
                a = max(0.0, a - 0.04)
                neg_window -= 1

            if mod_mult != 1.0:
                v = 0.50 + mod_mult * (v - 0.50)
                if v < 0.0:
                    v = 0.0
                elif v > 1.0:
                    v = 1.0
                a = a + a_mod_shift
                if a < 0.0:
                    a = 0.0
                elif a > 1.0:
                    a = 1.0
                mod_mult, a_mod_shift = 1.0, 0.0

            c_mult = 1.45 if (last_contrast_idx != -1 and i > last_contrast_idx) else (0.75 if last_contrast_idx != -1 else 1.0)
            idf = idf_map.get(tok, default_idf) * c_mult

            wv = idf * (0.03 + abs(v - 0.50) ** 1.5)
            wa = idf * (0.03 + abs(a - 0.45) ** 1.5)
            wd = idf * (0.03 + abs(d - 0.50) ** 1.3)

            sum_w_v += wv
            sum_wv_val += wv * v
            sum_wv_val2 += wv * v * v

            sum_w_a += wa
            sum_wa_val += wa * a

            sum_w_d += wd
            sum_wd_val += wd * d

            total_idf_mass += idf
            if v > 0.60:
                pos_mass += idf * (v - 0.50)
            elif v < 0.40:
                neg_mass += idf * (0.50 - v)

            a_vals.append(a)

        n_matched_vad[idx] = float(matched_cnt)
        if matched_cnt > 0 and sum_w_v > 0.0:
            # Lissage bayésien selon le nombre de mots reconnus
            alpha = matched_cnt / (matched_cnt + bayes_prior_m)
            raw_v = sum_wv_val / sum_w_v
            raw_a = sum_wa_val / sum_w_a
            raw_d = sum_wd_val / sum_w_d

            tfidf_V[idx] = alpha * raw_v + (1.0 - alpha) * 0.50
            tfidf_A[idx] = alpha * raw_a + (1.0 - alpha) * 0.45
            tfidf_D[idx] = alpha * raw_d + (1.0 - alpha) * 0.50

            var_v = max(0.0, (sum_wv_val2 / sum_w_v) - (raw_v * raw_v))
            v_polarity_spread[idx] = alpha * math.sqrt(var_v)

            if len(a_vals) == 1:
                raw_peak = a_vals[0]
            else:
                a_vals.sort()
                raw_peak = a_vals[int(0.90 * (len(a_vals) - 1))]
            a_high_peak[idx] = alpha * raw_peak + (1.0 - alpha) * 0.45

            if total_idf_mass > 0.0:
                v_pos_strength[idx] = alpha * (pos_mass / total_idf_mass)
                v_neg_strength[idx] = alpha * (neg_mass / total_idf_mass)
            neg_pos_ratio_tfidf[idx] = alpha * ((pos_mass - neg_mass) / (pos_mass + neg_mass + 1e-6))

    df_sal = pd.DataFrame({
        "tfidf_V": tfidf_V,
        "tfidf_A": tfidf_A,
        "tfidf_D": tfidf_D,
        "v_pos_strength": v_pos_strength,
        "v_neg_strength": v_neg_strength,
        "a_high_peak": a_high_peak,
        "v_polarity_spread": v_polarity_spread,
        "neg_pos_ratio_tfidf": neg_pos_ratio_tfidf,
        "n_matched_vad": n_matched_vad,
    })
    return df_sal, idf_map, default_idf, vocab_vad_cache


# ==============================================================================
# 4. STANDARDISATION ROBUSTE & SCORING COMPOSITE MULTI-FAMILLES
# ==============================================================================
class RobustFeatureStandardizer:
    """Apprend quantiles de winsorisation, moyenne et std sur le train uniquement."""
    def __init__(self, winsorize_q: Tuple[float, float] = (0.001, 0.999)):
        self.winsorize_q = winsorize_q
        self.stats: Dict[str, Tuple[float, float, float, float]] = {}

    def fit_transform(self, name: str, arr: np.ndarray) -> np.ndarray:
        x = np.nan_to_num(np.asarray(arr, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        q_low = float(np.quantile(x, self.winsorize_q[0]))
        q_high = float(np.quantile(x, self.winsorize_q[1]))
        if q_high > q_low:
            x_clip = np.clip(x, q_low, q_high)
        else:
            x_clip = x
        mu = float(np.mean(x_clip))
        sd = float(np.std(x_clip))
        self.stats[name] = (q_low, q_high, mu, sd)
        if sd < 1e-9:
            return np.zeros_like(x_clip)
        return (x_clip - mu) / sd

    def transform(self, name: str, arr: np.ndarray) -> np.ndarray:
        x = np.nan_to_num(np.asarray(arr, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        if name not in self.stats:
            return np.zeros_like(x)
        q_low, q_high, mu, sd = self.stats[name]
        if q_high > q_low:
            x = np.clip(x, q_low, q_high)
        if sd < 1e-9:
            return np.zeros_like(x)
        return (x - mu) / sd


def compute_composite_raw_signals(
    df: pd.DataFrame,
    sal: pd.DataFrame,
    lang: str,
    cfg: PipelineConfig,
    std_mgr: Optional[RobustFeatureStandardizer] = None,
    tfidf_v_center: Optional[float] = None,
    nrc_v_center: Optional[float] = None,
):
    """
    Construit les signaux bruts de Valence et d'Arousal par combinaison normalisée
    de familles sémantiques, pragmatiques et rhétoriques.
    """
    is_fit = (std_mgr is None)
    if is_fit:
        std_mgr = RobustFeatureStandardizer(winsorize_q=cfg.winsorize_q)
        tfidf_v_center = float(np.median(sal["tfidf_V"].to_numpy(dtype=np.float64)))
        nrc_v_center = float(np.median(safe_col(df, "nrc_V_mean", 0.50)))

    def z_op(name: str, values: np.ndarray) -> np.ndarray:
        return std_mgr.fit_transform(name, values) if is_fit else std_mgr.transform(name, values)

    # ------------------------------------------------------------------
    # A. VALENCE
    # ------------------------------------------------------------------
    # Famille 1 : Lexique TF-IDF nettoyé (mots parlementaires retirés)
    f_lex_tfidf_v = (
        0.50 * z_op("v_tfidf_V", sal["tfidf_V"].to_numpy())
        + 0.25 * z_op("v_neg_pos_ratio", sal["neg_pos_ratio_tfidf"].to_numpy())
        + 0.25 * z_op("v_pos_minus_neg_str", sal["v_pos_strength"].to_numpy() - sal["v_neg_strength"].to_numpy())
    )
    f_lex_tfidf_v = z_op("fam_lex_tfidf_v", f_lex_tfidf_v)

    # Famille 2 : Features NRC & Contexte précalculées
    nrc_v_mean = safe_col(df, "nrc_V_mean", 0.50)
    nrc_v_bal = safe_col(df, "nrc_V_fraction_above_060", 0.0) - safe_col(df, "nrc_V_fraction_below_040", 0.0)
    nrc_v_ext = 0.5 * (safe_col(df, "nrc_V_q10", 0.50) + safe_col(df, "nrc_V_q90", 0.50))
    ctx_v_hi = safe_col(df, "ctx_positive_high_arousal_fraction", 0.0) - safe_col(df, "ctx_negative_high_arousal_fraction", 0.0)
    ctx_v_neg = -safe_col(df, "ctx_negation_scope_hit_fraction", 0.0) * (safe_col(df, "ctx_negation_scope_valence_mean", 0.50) - 0.50)

    f_lex_nrc_v = (
        0.35 * z_op("v_nrc_mean", nrc_v_mean)
        + 0.25 * z_op("v_nrc_bal", nrc_v_bal)
        + 0.20 * z_op("v_ctx_hi", ctx_v_hi)
        + 0.10 * z_op("v_nrc_ext", nrc_v_ext)
        + 0.10 * z_op("v_ctx_neg", ctx_v_neg)
    )
    f_lex_nrc_v = z_op("fam_lex_nrc_v", f_lex_nrc_v)

    # Famille 3 : Cadres pragmatiques & signaux de séance
    native_frame_bal = safe_col(df, "native_positive_frame_density", 0.0) - safe_col(df, "native_negative_frame_density", 0.0)
    native_cue_bal = (
        1.0 * safe_col(df, "native_applause_cue", 0.0)
        + 0.5 * safe_col(df, "native_laughter_cue", 0.0)
        - 1.0 * safe_col(df, "native_interruption_cue", 0.0)
        - 0.5 * safe_col(df, "interruption_cue_present", 0.0)
    )

    if lang == "en":
        en_frame_bal = safe_col(df, "en_positive_frame_density", 0.0) - safe_col(df, "en_negative_frame_density", 0.0)
        en_social_bal = (
            0.50 * safe_col(df, "en_cooperation_density", 0.0)
            + 0.40 * safe_col(df, "en_thanks_density", 0.0)
            - 0.80 * safe_col(df, "en_confrontation_density", 0.0)
        )
        f_prag_v = (
            0.35 * z_op("v_native_frame", native_frame_bal)
            + 0.20 * z_op("v_native_cue", native_cue_bal)
            + 0.25 * z_op("v_en_frame", en_frame_bal)
            + 0.20 * z_op("v_en_social", en_social_bal)
        )
    else:
        f_prag_v = (
            0.65 * z_op("v_native_frame", native_frame_bal)
            + 0.35 * z_op("v_native_cue", native_cue_bal)
        )
    f_prag_v = z_op("fam_pragmatic_v", f_prag_v)

    raw_v = 0.45 * f_lex_tfidf_v + 0.25 * f_lex_nrc_v + 0.30 * f_prag_v

    # ------------------------------------------------------------------
    # B. AROUSAL
    # ------------------------------------------------------------------
    # Famille 1 : Arousal lexical propre (TF-IDF + Pic)
    f_lex_tfidf_a = (
        0.55 * z_op("a_tfidf_A", sal["tfidf_A"].to_numpy())
        + 0.45 * z_op("a_high_peak", sal["a_high_peak"].to_numpy())
    )
    f_lex_tfidf_a = z_op("fam_lex_tfidf_a", f_lex_tfidf_a)

    # Famille 2 : Arousal NRC & contexte précalculés
    f_lex_nrc_a = (
        0.35 * z_op("a_nrc_mean", safe_col(df, "nrc_A_mean", 0.45))
        + 0.35 * z_op("a_nrc_q90", safe_col(df, "nrc_A_q90", 0.45))
        + 0.30 * z_op("a_ctx_hi", safe_col(df, "ctx_high_arousal_fraction", 0.0))
    )
    f_lex_nrc_a = z_op("fam_lex_nrc_a", f_lex_nrc_a)

    # Famille 3 : Intensité émotionnelle en U (|V - neutre| et amplitude)
    f_intensity_u_a = (
        0.35 * z_op("a_u_tfidf_v", np.abs(sal["tfidf_V"].to_numpy() - tfidf_v_center))
        + 0.35 * z_op("a_u_pos_plus_neg", sal["v_pos_strength"].to_numpy() + sal["v_neg_strength"].to_numpy())
        + 0.20 * z_op("a_u_spread", sal["v_polarity_spread"].to_numpy())
        + 0.10 * z_op("a_u_nrc_v", np.abs(nrc_v_mean - nrc_v_center))
    )
    f_intensity_u_a = z_op("fam_intensity_u_a", f_intensity_u_a)

    # Famille 4 : Force rhétorique + Ponctuation / Cues de séance
    rhet_native = (
        safe_col(df, "native_obligation_density", 0.0)
        + safe_col(df, "native_certainty_density", 0.0)
        + 0.70 * safe_col(df, "native_contrast_density", 0.0)
        + 0.40 * safe_col(df, "native_negations_density", 0.0)
        - 0.60 * safe_col(df, "native_uncertainty_density", 0.0)
        - 0.40 * safe_col(df, "native_possibility_density", 0.0)
    )
    if lang == "en":
        rhet_en = (
            safe_col(df, "en_emphasis_density", 0.0)
            + safe_col(df, "en_intensifier_density", 0.0)
            + safe_col(df, "en_confrontation_density", 0.0)
            + 0.70 * safe_col(df, "en_obligation_density", 0.0)
            + 0.50 * safe_col(df, "en_certainty_density", 0.0)
            - 0.70 * safe_col(df, "en_hedging_density", 0.0)
            - 0.50 * safe_col(df, "en_downtoner_density", 0.0)
        )
        f_rhet_a = 0.50 * z_op("a_rhet_native", rhet_native) + 0.50 * z_op("a_rhet_en", rhet_en)
    else:
        f_rhet_a = z_op("a_rhet_native", rhet_native)

    punct_a = (
        0.25 * z_op("a_excl_dens", np.log1p(np.maximum(0.0, safe_col(df, "exclamation_density", 0.0))))
        + 0.15 * z_op("a_quest_dens", np.log1p(np.maximum(0.0, safe_col(df, "question_density", 0.0))))
        + 0.15 * z_op("a_rep_punct", np.log1p(np.maximum(0.0, safe_col(df, "repeated_punctuation_density", 0.0))))
        + 0.15 * z_op("a_caps", safe_col(df, "uppercase_word_fraction", 0.0))
        + 0.15 * z_op("a_excl_sent", safe_col(df, "native_exclamation_sentence_fraction", 0.0))
        + 0.15 * z_op(
            "a_cues",
            safe_col(df, "native_interruption_cue", 0.0)
            + safe_col(df, "interruption_cue_present", 0.0)
            + 0.60 * safe_col(df, "native_applause_cue", 0.0),
        )
    )
    f_prag_punct_a = z_op("fam_prag_punct_a", 0.55 * f_rhet_a + 0.45 * punct_a)

    raw_a = 0.34 * f_lex_tfidf_a + 0.18 * f_lex_nrc_a + 0.22 * f_intensity_u_a + 0.26 * f_prag_punct_a

    return raw_v, raw_a, std_mgr, tfidf_v_center, nrc_v_center


def fit_and_project_ccc(raw_arr: np.ndarray, target_mean: float, target_std: float, tanh_clip: float, offset: float = 0.0):
    m1 = float(np.mean(raw_arr))
    s1 = max(float(np.std(raw_arr)), 1e-6)
    z1 = (raw_arr - m1) / s1
    z2 = tanh_clip * np.tanh(z1 / tanh_clip)
    m2 = float(np.mean(z2))
    s2 = max(float(np.std(z2)), 1e-6)
    z_final = (z2 - m2) / s2
    proj = np.clip(target_mean + target_std * z_final + offset, 0.0, 1.0)
    cal_params = {"m1": m1, "s1": s1, "m2": m2, "s2": s2, "tanh_clip": tanh_clip, "target_mean": target_mean, "target_std": target_std, "offset": offset}
    return proj, z_final, cal_params


def apply_project_ccc(raw_arr: np.ndarray, cp: dict) -> Tuple[np.ndarray, np.ndarray]:
    z1 = (raw_arr - cp["m1"]) / cp["s1"]
    z2 = cp["tanh_clip"] * np.tanh(z1 / cp["tanh_clip"])
    z_final = (z2 - cp["m2"]) / cp["s2"]
    proj = np.clip(cp["target_mean"] + cp["target_std"] * z_final + cp["offset"], 0.0, 1.0)
    return proj, z_final


# ==============================================================================
# 5. VISUALISATION & DIAGNOSTICS (VALIDATION SOCIOLOGIQUE FR vs EN)
# ==============================================================================
def plot_validation_dashboard(df_all: pd.DataFrame, out_dir: str):
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))

    for lang, color in [("fr", "royalblue"), ("en", "darkorange")]:
        sub = df_all.loc[df_all["lang"] == lang, "est_valence"]
        if len(sub) > 0:
            axes[0, 0].hist(sub, bins=60, density=True, alpha=0.45, color=color, label=f"{lang.upper()} (μ={sub.mean():.3f}, σ={sub.std():.3f})")
    axes[0, 0].set_title("Distribution de Valence calibrée (FR vs EN)")
    axes[0, 0].set_xlabel("est_valence")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.25)

    for lang, color in [("fr", "royalblue"), ("en", "darkorange")]:
        sub = df_all.loc[df_all["lang"] == lang, "est_arousal"]
        if len(sub) > 0:
            axes[0, 1].hist(sub, bins=60, density=True, alpha=0.45, color=color, label=f"{lang.upper()} (μ={sub.mean():.3f}, σ={sub.std():.3f})")
    axes[0, 1].set_title("Distribution d'Arousal calibré (FR vs EN)")
    axes[0, 1].set_xlabel("est_arousal")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.25)

    # Nuage V x A échantillonné
    sample_df = df_all.sample(n=min(15000, len(df_all)), random_state=42)
    for lang, color in [("fr", "royalblue"), ("en", "darkorange")]:
        sub = sample_df[sample_df["lang"] == lang]
        if len(sub) > 0:
            axes[1, 0].scatter(sub["est_valence"], sub["est_arousal"], s=8, alpha=0.20, color=color, label=lang.upper())
    axes[1, 0].axvline(0.50, color="gray", linestyle="--", alpha=0.5)
    axes[1, 0].axhline(0.47, color="gray", linestyle=":", alpha=0.5)
    axes[1, 0].set_title("Espace Valence × Arousal (échantillon)")
    axes[1, 0].set_xlabel("est_valence")
    axes[1, 0].set_ylabel("est_arousal")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.25)

    if "source" in df_all.columns:
        src_stats = df_all.groupby("source")[["est_valence", "est_arousal"]].mean()
        x = np.arange(len(src_stats))
        w = 0.35
        axes[1, 1].bar(x - w / 2, src_stats["est_valence"], width=w, label="Valence moyenne", color="teal")
        axes[1, 1].bar(x + w / 2, src_stats["est_arousal"], width=w, label="Arousal moyen", color="coral")
        axes[1, 1].set_xticks(x)
        axes[1, 1].set_xticklabels(src_stats.index, rotation=15)
        axes[1, 1].set_ylim(0.35, 0.65)
        axes[1, 1].set_title("Profil moyen V / A par parlement")
        axes[1, 1].legend()
        axes[1, 1].grid(True, axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "validation_fr_vs_en_distributions.png"), dpi=150)
    plt.close()


def export_extreme_examples(df: pd.DataFrame, lang: str, cfg: PipelineConfig):
    path = os.path.join(cfg.output_dir, f"exemples_extremes_{lang}.txt")
    long_df = df[df["log_n_words"] >= 2.3]
    if len(long_df) < cfg.n_examples_per_extreme * 2:
        long_df = df

    sections = [
        ("PLUS POSITIFS (Valence haute)", long_df.nlargest(cfg.n_examples_per_extreme, "est_valence")),
        ("PLUS NÉGATIFS (Valence basse)", long_df.nsmallest(cfg.n_examples_per_extreme, "est_valence")),
        ("PLUS ACTIVÉS (Arousal haut)", long_df.nlargest(cfg.n_examples_per_extreme, "est_arousal")),
        ("PLUS CALMES (Arousal bas)", long_df.nsmallest(cfg.n_examples_per_extreme, "est_arousal")),
    ]
    with open(path, "w", encoding="utf-8") as f:
        for title, sub in sections:
            f.write(f"\n{'='*80}\n{lang.upper()} — {title}\n{'='*80}\n")
            for i, (_, r) in enumerate(sub.iterrows(), 1):
                f.write(f"[{i}] ({r.get('source', lang)} | V={r['est_valence']:.3f} | A={r['est_arousal']:.3f}) {str(r[cfg.text_col])[:350]}\n")


# ==============================================================================
# 6. ENTRAÎNEMENT (FIT) & INFÉRENCE STREAMING SUR 1M LIGNES (PREDICT)
# ==============================================================================
def fit_language_branch(df_lang: pd.DataFrame, cfg: PipelineConfig, bcfg: LangBranchConfig):
    lang = bcfg.lang
    print(f"\n{'='*70}\n[TRAIN {lang.upper()}] Traitement de {len(df_lang)} textes ({bcfg.sources})\n{'='*70}")
    df = df_lang.reset_index(drop=True)

    exact_lex, lemma_lex = load_nrc_vad_lexicon(bcfg.nrc_vad_path, lang)
    sal_df, idf_map, default_idf, vocab_vad_cache = compute_tfidf_salience_features(
        df[cfg.text_col].tolist(),
        lang=lang,
        exact_lex=exact_lex,
        lemma_lex=lemma_lex,
        bayes_prior_m=cfg.bayes_prior_m,
    )

    raw_v, raw_a, std_mgr, tfidf_v_center, nrc_v_center = compute_composite_raw_signals(df, sal_df, lang, cfg)

    est_v, z_v, cp_v = fit_and_project_ccc(
        raw_v, cfg.target_valence_mean, cfg.target_valence_std, cfg.tanh_soft_clip, bcfg.branch_valence_offset
    )
    est_a, z_a, cp_a = fit_and_project_ccc(
        raw_a, cfg.target_arousal_mean, cfg.target_arousal_std, cfg.tanh_soft_clip, bcfg.branch_arousal_offset
    )

    out_cols = {
        "_orig_row_idx": df["_orig_row_idx"],
        "id": df["id"],
        cfg.text_col: df[cfg.text_col],
        "lang": df["lang"],
        "est_valence": est_v.astype(np.float32),
        "est_arousal": est_a.astype(np.float32),
        "z_valence": z_v.astype(np.float32),
        "z_arousal": z_a.astype(np.float32),
    }
    if "source" in df.columns:
        out_cols["source"] = df["source"]
    if "log_n_words" in df.columns:
        out_cols["log_n_words"] = df["log_n_words"]

    df_out = pd.DataFrame(out_cols)
    export_extreme_examples(df_out, lang, cfg)

    branch_artifact = {
        "bcfg": bcfg,
        "exact_lex": exact_lex,
        "lemma_lex": lemma_lex,
        "idf_map": idf_map,
        "default_idf": default_idf,
        "vocab_vad_cache": vocab_vad_cache,
        "std_mgr": std_mgr,
        "tfidf_v_center": tfidf_v_center,
        "nrc_v_center": nrc_v_center,
        "cp_v": cp_v,
        "cp_a": cp_a,
    }
    print(f"  [OK {lang.upper()}] V: mean={est_v.mean():.4f}, std={est_v.std():.4f} | A: mean={est_a.mean():.4f}, std={est_a.std():.4f}")
    return df_out, branch_artifact


def fit_pipeline(cfg: PipelineConfig) -> str:
    os.makedirs(cfg.output_dir, exist_ok=True)
    print(f"[Info] Chargement du train : {cfg.train_csv_path}")
    df_raw = pd.read_csv(cfg.train_csv_path)
    df_all = prepare_base_dataframe(df_raw, cfg)
    del df_raw
    gc.collect()

    branches = {}
    out_parts = []

    for bcfg in [cfg.fr, cfg.en]:
        sub = df_all[df_all["lang"] == bcfg.lang].copy()
        if len(sub) >= 10:
            res_part, art = fit_language_branch(sub, cfg, bcfg)
            branches[bcfg.lang] = art
            out_parts.append(res_part)
        del sub
        gc.collect()

    del df_all
    gc.collect()

    df_train_out = pd.concat(out_parts, axis=0).sort_values("_orig_row_idx").drop(columns=["_orig_row_idx"]).reset_index(drop=True)
    plot_validation_dashboard(df_train_out, cfg.output_dir)

    if "source" in df_train_out.columns:
        profil_src = df_train_out.groupby(["lang", "source"])[["est_valence", "est_arousal"]].agg(["count", "mean", "std", "median"]).round(4)
        profil_src.to_csv(os.path.join(cfg.output_dir, "profil_par_source_train.csv"))
        print("\n=== PROFIL TRAIN PAR SOURCE ===")
        print(profil_src.to_string())

    model_path = os.path.join(cfg.output_dir, cfg.model_filename)
    joblib.dump({"cfg": cfg, "branches": branches}, model_path, compress=3)

    with open(os.path.join(cfg.output_dir, "config_reproductibilite.json"), "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2, ensure_ascii=False)

    print(f"\n[OK] Entraînement terminé. Modèle sauvegardé -> {model_path}")
    return model_path


def predict_chunk(df_raw_chunk: pd.DataFrame, cfg: PipelineConfig, branches: Dict[str, dict]) -> pd.DataFrame:
    df_chunk = prepare_base_dataframe(df_raw_chunk, cfg)
    pred_parts = []

    for lang, b_art in branches.items():
        sub = df_chunk[df_chunk["lang"] == lang].reset_index(drop=True)
        if len(sub) == 0:
            continue

        sal_df, _, _, _ = compute_tfidf_salience_features(
            sub[cfg.text_col].tolist(),
            lang=lang,
            exact_lex=b_art["exact_lex"],
            lemma_lex=b_art["lemma_lex"],
            bayes_prior_m=cfg.bayes_prior_m,
            idf_map=b_art["idf_map"],
            default_idf=b_art["default_idf"],
            vocab_vad_cache=b_art["vocab_vad_cache"],
        )

        raw_v, raw_a, _, _, _ = compute_composite_raw_signals(
            sub,
            sal_df,
            lang,
            cfg,
            std_mgr=b_art["std_mgr"],
            tfidf_v_center=b_art["tfidf_v_center"],
            nrc_v_center=b_art["nrc_v_center"],
        )

        est_v, z_v = apply_project_ccc(raw_v, b_art["cp_v"])
        est_a, z_a = apply_project_ccc(raw_a, b_art["cp_a"])

        out_dict = {
            "_orig_row_idx": sub["_orig_row_idx"],
            "id": sub["id"],
            cfg.text_col: sub[cfg.text_col],
            "lang": sub["lang"],
            "est_valence": est_v.astype(np.float32),
            "est_arousal": est_a.astype(np.float32),
            "z_valence": z_v.astype(np.float32),
            "z_arousal": z_a.astype(np.float32),
        }
        if "source" in sub.columns:
            out_dict["source"] = sub["source"]
        pred_parts.append(pd.DataFrame(out_dict))

    res = pd.concat(pred_parts, axis=0).sort_values("_orig_row_idx").drop(columns=["_orig_row_idx"]).reset_index(drop=True)
    return res


def predict_pipeline(x_test: Union[str, pd.DataFrame], model_path: str, output_csv: Optional[str] = None) -> Optional[pd.DataFrame]:
    """
    Inférence streaming faible mémoire pour x_test (~1M+ lignes) :
    conserve strictement l'ordre des lignes de x_test et exporte au format attendu par format.py.
    """
    bundle = joblib.load(model_path)
    cfg: PipelineConfig = bundle["cfg"]
    branches: Dict[str, dict] = bundle["branches"]

    if isinstance(x_test, str):
        if output_csv is None:
            raise ValueError("output_csv doit être fourni pour l'inférence en streaming depuis un fichier CSV.")
        os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
        total_rows = 0
        for chunk_idx, df_chunk in enumerate(pd.read_csv(x_test, chunksize=cfg.predict_chunk_size)):
            pred_chunk = predict_chunk(df_chunk, cfg, branches)
            pred_chunk.to_csv(output_csv, mode="w" if chunk_idx == 0 else "a", header=(chunk_idx == 0), index=False)
            total_rows += len(pred_chunk)
            print(f"  [Predict] Chunk {chunk_idx + 1} traité ({total_rows} lignes exportées)...")
            del df_chunk, pred_chunk
            gc.collect()
        print(f"[OK] Inférence x_test terminée ({total_rows} lignes) -> {output_csv}")
        return None
    else:
        res = predict_chunk(x_test, cfg, branches)
        if output_csv is not None:
            os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
            res.to_csv(output_csv, index=False)
            print(f"[OK] Inférence x_test terminée ({len(res)} lignes) -> {output_csv}")
        return res


# ==============================================================================
# 7. EXÉCUTION
# ==============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline multilingue VA (fit / predict)")
    parser.add_argument(
        "--mode",
        choices=["auto", "fit", "predict", "all"],
        default="auto",
        help="auto: entraîne si absent puis prédit | fit: entraîne seul | predict: inférence seule | all: ré-entraîne et prédit",
    )
    parser.add_argument("--train-csv", default="data/x_train_final.csv")
    parser.add_argument("--test-csv", default="data/x_test_final.csv")
    parser.add_argument("--output-dir", default="ml/resultats_multilingue")
    parser.add_argument("--test-output-csv", default="ml/resultats_multilingue/predictions_x_test_pour_parseur.csv")
    parser.add_argument("--model-path", default=None, help="Chemin du modèle .joblib existant pour --mode predict")
    args = parser.parse_args()

    cfg = PipelineConfig(
        train_csv_path=args.train_csv,
        test_csv_path=args.test_csv,
        output_dir=args.output_dir,
        test_output_csv=args.test_output_csv,
    )
    model_path = args.model_path or os.path.join(cfg.output_dir, cfg.model_filename)

    if args.mode in ("fit", "all") or (args.mode == "auto" and not os.path.exists(model_path)):
        model_path = fit_pipeline(cfg)
    else:
        print(f"[Info] Chargement du modèle sauvegardé (sans ré-entraînement) : {model_path}")

    if args.mode in ("predict", "all", "auto"):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Modèle introuvable : {model_path}. Lancez d'abord avec --mode fit.")
        predict_pipeline(
            x_test=cfg.test_csv_path,
            model_path=model_path,
            output_csv=cfg.test_output_csv,
        )