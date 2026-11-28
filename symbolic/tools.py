"""
OUTILS UTILISES POUR LA VALENCE ET L'AROUSAL
============================================

Ce fichier liste les colonnes du jeu de features que l'on utilise, avec pour
chacune :
  - son SENS attendu (+1 ou -1) : c'est le SEUL choix humain de la methode.
    Il est tire de la definition de la colonne dans
    Features_dictionary_EN_FR.xlsx, par une regle logique ecrite a cote.
  - son POIDS appris (en commentaire) : il n'est PAS choisi a la main. Il est
    calcule par emotion_statistical.py (commande `fit`) sur 130 484 discours du
    train, SANS aucune note (ni humaine, ni LLM). Valeurs du fit du 2026-11-28,
    stockees dans symbolic/params.json.

Rappel des deux dimensions a predire
------------------------------------
  VALENCE : le discours est-il plutot positif (0 -> 1 = negatif -> positif) ?
  AROUSAL : le discours est-il plutot calme ou agite / active ?

Comment lire les commentaires
-----------------------------
  famille X %  = part de la famille dans le score final
  final  X %   = part de l'outil dans le score final
  r            = accord de l'outil avec les autres outils de sa famille
                 (correlation item-reste). Plus r est grand, plus l'outil pese.
  GARDE        = utilise dans le score
  ECARTE       = r <= 0 : l'outil contredit les autres outils de sa famille,
                 donc on ne lui fait pas confiance (poids 0)
  IGNORE       = l'outil vaut 0 dans plus de 98 % des discours : il ne permet
                 pas de distinguer les discours entre eux

Pourquoi des familles ?
-----------------------
  Plusieurs colonnes mesurent presque la meme chose (ex. moyenne et mediane du
  lexique). Si on les mettait toutes au meme niveau, une idee repetee 6 fois
  pèserait 6 fois plus qu'une idee presente une seule fois. On regroupe donc
  les colonnes par IDEE (famille), on fait un score par famille, puis on
  combine les familles.

Pourquoi le lexique NRC est central ?
-------------------------------------
  Le NRC VAD Lexicon donne, pour ~20 000 mots anglais, une note de valence et
  d'arousal attribuee par des humains (pas par un LLM). C'est la source la plus
  directe et la plus validee de l'emotion d'un mot. Les features nrc_* et
  ctx_* sont calculees a partir de ce lexique sur la traduction anglaise de
  chaque discours, elles marchent donc aussi pour le francais.
"""

# =============================================================================
# VALENCE   (k Bayes empirique = 13.3, voir emotion_statistical.py etape 5)
# =============================================================================
# 18 colonnes gardees, 1 ecartee, 2 ignorees.
# Ce qui compte le plus : le ton moyen des mots (nrc_V_mean, 22 %) et la
# presence de mots tres negatifs (ctx_extreme_negative_fraction 17 % +
# ctx_negative_high_arousal_fraction 15 %). A elles trois : 54 % du score.

VALENCE_TOOLS = {

    # --- Famille "lexique_nrc" : 41 % du score --------------------------------
    # IDEE : un discours fait de mots positifs est un discours positif.
    # Famille tres coherente (alpha de Cronbach 0.86) : toutes les colonnes
    # vont dans le meme sens, d'ou son poids eleve.
    "lexique_nrc": {
        # Moyenne des notes de valence des mots reconnus. Regle : mots plus
        # positifs en moyenne -> discours plus positif.
        "nrc_V_mean": +1,                  # GARDE  final 21.8 %  r +0.96  <- n°1
        # Mediane : meme idee, moins sensible a quelques mots extremes.
        "nrc_V_median": +1,                # GARDE  final  5.8 %  r +0.83
        # 10e centile : les mots les plus negatifs du discours sont-ils
        # vraiment negatifs ? Plus il est haut, moins il y a de "creux".
        "nrc_V_q10": +1,                   # GARDE  final  2.9 %  r +0.69
        # 90e centile : les mots les plus positifs du discours.
        "nrc_V_q90": +1,                   # GARDE  final  3.9 %  r +0.76
        # Part des mots nettement positifs (note > 0.6).
        "nrc_V_fraction_above_060": +1,    # GARDE  final  5.6 %  r +0.82
        # Part des mots nettement negatifs (note < 0.4). Signe - : plus il y en
        # a, plus le discours est negatif.
        "nrc_V_fraction_below_040": -1,    # GARDE  final  1.1 %  r +0.42
    },

    # --- Famille "contexte_nrc" : 38 % du score -------------------------------
    # IDEE : les mots extremes et la negation changent le ton percu.
    "contexte_nrc": {
        # Part de mots TRES positifs (ex. "wonderful").
        "ctx_extreme_positive_fraction": +1,          # GARDE  final  2.7 %  r +0.13
        # Part de mots TRES negatifs (ex. "disaster"). Signe - .
        # Pese beaucoup : un seul mot tres negatif marque fortement le ton.
        "ctx_extreme_negative_fraction": -1,          # GARDE  final 16.8 %  r +0.55  <- n°2
        # Mots positifs ET activants (enthousiasme, joie).
        "ctx_positive_high_arousal_fraction": +1,     # GARDE  final  1.3 %  r +0.06
        # Mots negatifs ET activants (colere, indignation). Signe - .
        "ctx_negative_high_arousal_fraction": -1,     # GARDE  final 15.1 %  r +0.52  <- n°3
        # Mot positif juste apres une negation ("not good") : en realite
        # negatif. Signe - .
        "ctx_negation_scope_positive_fraction": -1,   # GARDE  final  1.8 %  r +0.08
        # Mot negatif juste apres une negation ("not bad") : en theorie
        # positif, signe + ... mais les donnees le contredisent (r -0.20).
        # Explication probable (hypothese, non verifiee) : un discours qui nie
        # des mots negatifs parle quand meme de choses negatives.
        # -> ECARTE automatiquement par la regle r <= 0.
        "ctx_negation_scope_negative_fraction": +1,   # ECARTE (0 %)  r -0.20
    },

    # --- Famille "cadrage" : 11 % du score ------------------------------------
    # IDEE : presenter un sujet en termes de progres / succes (positif) ou de
    # crise / danger (negatif). Listes de mots plus courtes que le lexique NRC,
    # donc souvent nulles (87-95 % des discours) -> poids plus faible.
    "cadrage": {
        # "hope, success, improve, trust, benefit..."
        "en_positive_frame_density": +1,          # GARDE  final 1.4 %  r +0.70
        # "crisis, failure, danger, threat..."  Signe - .
        "en_negative_frame_density": -1,          # GARDE  final 0.8 %  r +0.55
        # negatif / (negatif + positif). Signe - . Jamais nul (lisse), d'ou
        # son poids eleve dans la famille : c'est le resume de la famille.
        "en_negative_positive_frame_ratio": -1,   # GARDE  final 7.1 %  r +0.93
        # Memes listes dans la langue d'origine (francais / anglais).
        "native_positive_frame_density": +1,      # GARDE  final 0.7 %  r +0.52
        "native_negative_frame_density": -1,      # GARDE  final 0.7 %  r +0.49
    },

    # --- Famille "relation" : 10 % du score -----------------------------------
    # IDEE : remercier et cooperer = ton positif ; s'opposer = ton negatif.
    "relation": {
        # "thank, grateful, appreciate, congratulate"
        "en_thanks_density": +1,          # GARDE  final 5.2 %  r +0.05
        # "agree, support, consensus, together"
        "en_cooperation_density": +1,     # GARDE  final 5.2 %  r +0.05
        # "oppose, reject, condemn"  -> nul dans 98 % des discours
        "en_confrontation_density": -1,   # IGNORE
        # applaudissements -> nul dans ~100 % des discours
        "native_applause_cue": +1,        # IGNORE
    },
    # Limite : remerciements et cooperation sont tres peu lies entre eux
    # (r 0.05). Avec seulement 2 outils, la regle leur donne 50/50 par defaut.
}

# =============================================================================
# AROUSAL   (k Bayes empirique = 20.1)
# =============================================================================
# 15 colonnes gardees, 4 ecartees, 8 ignorees.
# Ce qui compte le plus : les points d'exclamation (42 %) et l'intensite
# emotionnelle des mots (ctx_lexical_emotional_magnitude_mean 15 %).

AROUSAL_TOOLS = {

    # --- Famille "lexique_nrc" : 4 % du score ---------------------------------
    # IDEE : un discours fait de mots activants ("attack", "urgent") est agite.
    # Tres coherente en interne (alpha 0.86) MAIS presque pas correlee aux
    # autres familles (r 0.01), donc la regle du consensus lui donne peu de
    # poids. LIMITE CONNUE : c'est pourtant la source la plus directe.
    "lexique_nrc": {
        "nrc_A_mean": +1,                  # GARDE  final 2.0 %  r +0.93
        "nrc_A_median": +1,                # GARDE  final 0.6 %  r +0.79
        "nrc_A_q90": +1,                   # GARDE  final 0.4 %  r +0.73
        # Part des mots tres activants (> 0.6).
        "nrc_A_fraction_above_060": +1,    # GARDE  final 0.2 %  r +0.57
        # Part des mots tres calmes (< 0.4). Signe - .
        "nrc_A_fraction_below_040": -1,    # GARDE  final 0.4 %  r +0.71
    },

    # --- Famille "intensite_emotionnelle" : 34 % du score ---------------------
    # IDEE : plus les mots sont loin du "neutre", plus le discours est charge
    # emotionnellement, donc active. On ne regarde pas SI c'est positif ou
    # negatif, mais A QUEL POINT c'est fort.
    "intensite_emotionnelle": {
        # Part des mots dont l'arousal > 0.6.
        "ctx_high_arousal_fraction": +1,              # GARDE  final  2.1 %  r +0.32
        # Mots negatifs et activants : colere, indignation.
        "ctx_negative_high_arousal_fraction": +1,     # GARDE  final  1.4 %  r +0.23
        # Distance moyenne au neutre dans le plan valence-arousal : mesure
        # directe de "l'intensite emotionnelle" des mots.
        "ctx_lexical_emotional_magnitude_mean": +1,   # GARDE  final 14.9 %  r +0.82  <- n°3
        # Les mots les plus "forts" en arousal (90e centile de |A - 0.5|).
        "ctx_arousal_abs_neutral_q90": +1,            # GARDE  final  3.1 %  r +0.43
        # Distance moyenne au neutre en valence : un discours tres positif OU
        # tres negatif est plus engage qu'un discours neutre.
        "nrc_V_mean_abs_neutral": +1,                 # GARDE  final  9.4 %  r +0.74
        # Longueur moyenne des suites de mots emotionnels consecutifs.
        "ctx_emotional_run_mean": +1,                 # GARDE  final  2.9 %  r +0.41
    },

    # --- Famille "ponctuation" : 42 % du score --------------------------------
    # IDEE : la ponctuation expressive traduit l'agitation a l'ecrit.
    "ponctuation": {
        # Points d'exclamation pour 100 tokens.
        "exclamation_density": +1,                    # GARDE  final 20.8 %  r +0.98  <- n°1
        # Part des phrases qui contiennent un "!".
        "native_exclamation_sentence_fraction": +1,   # GARDE  final 20.8 %  r +0.98  <- n°2
        # "!!", "?!", "..." -> nul dans 99 % des discours.
        "repeated_punctuation_density": +1,           # IGNORE
        # Questions : on pensait "questions = interpellation = agitation" (+).
        # Les donnees le contredisent (r -0.20). Explication probable
        # (hypothese, non verifiee) : au Parlement, beaucoup de questions sont
        # procedurales ou poses calmement. -> ECARTE automatiquement.
        "question_density": +1,                       # ECARTE (0 %)  r -0.20
        "native_question_sentence_fraction": +1,      # ECARTE (0 %)  r -0.18
    },
    # LIMITE CONNUE : les deux colonnes "!" disent presque la meme chose
    # (r 0.98) et font 42 % du score a elles deux, alors que 88 % des discours
    # n'ont aucun "!". Piste : les fusionner avant de ponderer.

    # --- Famille "rhetorique" : 21 % du score ---------------------------------
    # IDEE : insister, amplifier, affirmer = discours engage ; nuancer,
    # attenuer = discours pose.
    "rhetorique": {
        # "very, extremely, deeply, strongly"
        "en_intensifier_density": +1,     # GARDE  final 8.0 %  r +0.45
        # "indeed, truly, absolutely"
        "en_emphasis_density": +1,        # GARDE  final 8.2 %  r +0.45
        # "definitely, certainly, clearly"
        "en_certainty_density": +1,       # GARDE  final 4.4 %  r +0.28
        # "slightly, somewhat, relatively" -> signe - (attenue). Les donnees ne
        # confirment pas (r -0.02) -> ECARTE.
        "en_downtoner_density": -1,       # ECARTE (0 %)  r -0.02
        # "perhaps, might, likely" -> signe - (prudence). Non confirme -> ECARTE.
        "en_hedging_density": -1,         # ECARTE (0 %)  r -0.01
        # "oppose, reject, condemn" -> nul dans 98 % des discours.
        "en_confrontation_density": +1,   # IGNORE
        # "you, your" : interpeller directement l'adversaire.
        "en_pronoun_you_density": +1,     # GARDE  final 0.4 %  r +0.03
    },

    # --- Famille "hemicycle" : 0 % du score -----------------------------------
    # IDEE : interruptions, applaudissements, rires = seance agitee.
    # Tres bonne idee sur le papier, mais ces indices sont absents de ~100 %
    # des discours nettoyes -> tous IGNORES.
    "hemicycle": {
        "native_interruption_cue": +1,    # IGNORE
        "interruption_cue_present": +1,   # IGNORE
        "native_applause_cue": +1,        # IGNORE
        "native_laughter_cue": +1,        # IGNORE
    },
}

# Colonnes techniques (pas des outils d'emotion) :
#   id, source         : identifiant et chambre (calibration par source)
#   nrc_hit_count_log  : nombre de mots reconnus par le lexique -> fiabilite
#   log_n_words        : longueur du discours -> effet retire de chaque outil
#   nrc_V_std, nrc_A_std : dispersion des notes des mots -> estimation de k
EXTRA_COLS = ["id", "source", "nrc_hit_count_log", "log_n_words",
              "nrc_V_std", "nrc_A_std"]


def all_columns():
    """Toutes les colonnes a lire dans les fichiers de features."""
    cols = set(EXTRA_COLS)
    for tools in (VALENCE_TOOLS, AROUSAL_TOOLS):
        for fam in tools.values():
            cols.update(fam)
    return sorted(cols)
