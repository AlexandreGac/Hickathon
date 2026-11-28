"""Outils candidats, regroupes par famille, avec le SENS attendu (+1/-1)
deduit uniquement de la definition donnee dans Features_dictionary_EN_FR.xlsx.

Le chiffre +1/-1 est le seul choix "humain". Les POIDS ne sont pas ecrits ici :
ils sont appris par emotion_statistical.py (commande `fit`) sur 130 484 discours
du train SANS etiquette, et stockes dans symbolic/params.json.

Les commentaires ci-dessous donnent les poids appris (fit du 2026-11-28) :
  famille = part de la famille dans le score final
  final   = part de l'outil dans le score final (famille x part dans la famille)
  r       = correlation de l'outil avec le consensus des autres outils de sa famille
            (r <= 0 -> outil ecarte, poids 0)
  "ignore" = non nul dans moins de 2 % des discours, donc inutilisable
"""

# =============================================================================
# VALENCE  (k Bayes empirique = 13.3)
# =============================================================================
VALENCE_TOOLS = {
    # --- famille 41 % : ton moyen des mots (lexique NRC, notes humaines) -----
    "lexique_nrc": {
        "nrc_V_mean": +1,                  # final 21.8 %  r +0.96  <- outil n°1
        "nrc_V_median": +1,                # final  5.8 %  r +0.83
        "nrc_V_q10": +1,                   # final  2.9 %  r +0.69
        "nrc_V_q90": +1,                   # final  3.9 %  r +0.76
        "nrc_V_fraction_above_060": +1,    # final  5.6 %  r +0.82
        "nrc_V_fraction_below_040": -1,    # final  1.1 %  r +0.42
    },
    # --- famille 38 % : mots extremes et negation ---------------------------
    "contexte_nrc": {
        "ctx_extreme_positive_fraction": +1,          # final  2.7 %  r +0.13
        "ctx_extreme_negative_fraction": -1,          # final 16.8 %  r +0.55  <- outil n°2
        "ctx_positive_high_arousal_fraction": +1,     # final  1.3 %  r +0.06
        "ctx_negative_high_arousal_fraction": -1,     # final 15.1 %  r +0.52  <- outil n°3
        "ctx_negation_scope_positive_fraction": -1,   # final  1.8 %  r +0.08
        "ctx_negation_scope_negative_fraction": +1,   # ECARTE (0 %) r -0.20
    },
    # --- famille 11 % : cadrage positif / negatif ---------------------------
    "cadrage": {
        "en_positive_frame_density": +1,          # final 1.4 %  r +0.70
        "en_negative_frame_density": -1,          # final 0.8 %  r +0.55
        "en_negative_positive_frame_ratio": -1,   # final 7.1 %  r +0.93
        "native_positive_frame_density": +1,      # final 0.7 %  r +0.52
        "native_negative_frame_density": -1,      # final 0.7 %  r +0.49
    },
    # --- famille 10 % : relation aux autres ---------------------------------
    "relation": {
        "en_thanks_density": +1,          # final 5.2 %  r +0.05
        "en_cooperation_density": +1,     # final 5.2 %  r +0.05
        "en_confrontation_density": -1,   # IGNORE (nul dans 98 % des discours)
        "native_applause_cue": +1,        # IGNORE (nul dans ~100 %)
    },
}

# =============================================================================
# AROUSAL  (k Bayes empirique = 20.1)
# =============================================================================
AROUSAL_TOOLS = {
    # --- famille 4 % : activation moyenne des mots (lexique NRC) ------------
    # Tres solide en interne (alpha 0.86) mais peu correle aux autres familles,
    # d'ou un poids faible : point faible connu de la methode.
    "lexique_nrc": {
        "nrc_A_mean": +1,                  # final 2.0 %  r +0.93
        "nrc_A_median": +1,                # final 0.6 %  r +0.79
        "nrc_A_q90": +1,                   # final 0.4 %  r +0.73
        "nrc_A_fraction_above_060": +1,    # final 0.2 %  r +0.57
        "nrc_A_fraction_below_040": -1,    # final 0.4 %  r +0.71
    },
    # --- famille 34 % : intensite emotionnelle des mots ---------------------
    "intensite_emotionnelle": {
        "ctx_high_arousal_fraction": +1,              # final  2.1 %  r +0.32
        "ctx_negative_high_arousal_fraction": +1,     # final  1.4 %  r +0.23
        "ctx_lexical_emotional_magnitude_mean": +1,   # final 14.9 %  r +0.82  <- outil n°3
        "ctx_arousal_abs_neutral_q90": +1,            # final  3.1 %  r +0.43
        "nrc_V_mean_abs_neutral": +1,                 # final  9.4 %  r +0.74
        "ctx_emotional_run_mean": +1,                 # final  2.9 %  r +0.41
    },
    # --- famille 42 % : ponctuation -----------------------------------------
    # Les deux outils "!" mesurent quasiment la meme chose (r 0.98) : ensemble
    # ils font 42 % du score. Point faible connu (redondance).
    "ponctuation": {
        "exclamation_density": +1,                    # final 20.8 %  r +0.98  <- outil n°1
        "native_exclamation_sentence_fraction": +1,   # final 20.8 %  r +0.98  <- outil n°2
        "repeated_punctuation_density": +1,           # IGNORE (nul dans 99 %)
        "question_density": +1,                       # ECARTE (0 %) r -0.20
        "native_question_sentence_fraction": +1,      # ECARTE (0 %) r -0.18
    },
    # --- famille 21 % : rhetorique ------------------------------------------
    "rhetorique": {
        "en_intensifier_density": +1,     # final 8.0 %  r +0.45
        "en_emphasis_density": +1,        # final 8.2 %  r +0.45
        "en_certainty_density": +1,       # final 4.4 %  r +0.28
        "en_downtoner_density": -1,       # ECARTE (0 %) r -0.02
        "en_hedging_density": -1,         # ECARTE (0 %) r -0.01
        "en_confrontation_density": +1,   # IGNORE (nul dans 98 %)
        "en_pronoun_you_density": +1,     # final 0.4 %  r +0.03
    },
    # --- famille 0 % : agitation dans l'hemicycle ---------------------------
    # Tous IGNORES : ces indices sont absents de ~100 % des discours.
    "hemicycle": {
        "native_interruption_cue": +1,
        "interruption_cue_present": +1,
        "native_applause_cue": +1,
        "native_laughter_cue": +1,
    },
}

# Colonnes techniques : identifiant, source, couverture du lexique (pour le
# retrecissement Bayes empirique), longueur (retiree de chaque outil), et
# dispersion des mots NRC (pour estimer k).
EXTRA_COLS = ["id", "source", "nrc_hit_count_log", "log_n_words",
              "nrc_V_std", "nrc_A_std"]


def all_columns():
    cols = set(EXTRA_COLS)
    for tools in (VALENCE_TOOLS, AROUSAL_TOOLS):
        for fam in tools.values():
            cols.update(fam)
    return sorted(cols)
