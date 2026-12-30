from __future__ import annotations

import re
import unicodedata
from typing import Literal

DetectedLang = Literal["ln", "fr", "en", "unknown"]
TargetTextLang = Literal["fr", "en"]
ConfirmationValue = Literal["yes", "no"]

_RE_WORD_TOKEN = re.compile(r"[a-zàâäæçéèêëîïôöœùûüÿɛɔ]+(?:['’\-][a-zàâäæçéèêëîïôöœùûüÿɛɔ]+)*", flags=re.IGNORECASE)
_RE_FRENCH_ACCENTS = re.compile(r"[éèêëàâçîïôùûüœæ]", flags=re.IGNORECASE)
_RE_FRENCH_CONTRACTION = re.compile(
    r"\b(?:c'|qu'|j'|n'|d'|l'|s'|m'|t')|\b(?:es|as|peux|veux|sais|fais|parles|avez|êtes|etes)-tu\b|\b(?:êtes|etes|avez|pouvez|voulez|parlez)-vous\b",
    flags=re.IGNORECASE,
)
_RE_ENGLISH_CONTRACTION = re.compile(
    r"\b(?:i'm|you're|he's|she's|it's|we're|they're|don't|doesn't|didn't|can't|won't|wouldn't|shouldn't|couldn't|isn't|aren't|wasn't|weren't|haven't|hasn't|what's|who's|where's|how's|let's|i've|you've|we've|i'll|you'll|i'd|you'd)\b",
    flags=re.IGNORECASE,
)

# Lexique Lingala fort (mots non partagés avec le français ou l'anglais courant).
# Note : "lingala" est volontairement exclu car un locuteur FR/EN peut écrire "je ne parle pas lingala".
_LN_STRONG_WORDS: frozenset[str] = frozenset(
    {
        "mbote", "mbute", "ezali", "azali", "bazali", "nazali", "ozali", "tozali", "bozali",
        "eza", "aza", "baza", "naza", "oza", "toza", "boza",
        "nini", "nani", "banani", "ndenge", "mpo", "mpona", "pona", "mpe", "soki",
        "sango", "basango", "lelo", "lobi", "mwana", "bana", "ndeko", "bandeko",
        "mboka", "mboka-mokonzi", "lopitalo", "mayi", "mingi", "makasi", "malamu", "mabe", "moke", "monene",
        "nyonso", "yonso", "nyoso", "banso", "kasi", "wapi", "ntango", "mokolo", "mikolo",
        "mbula", "nzoto", "motema", "bato", "biloko", "eloko", "likambo", "makambo",
        "mosala", "kelasi", "ngai", "ngayi", "biso", "bino", "bango",
        "nalingi", "olingi", "alingi", "tolingi", "bolingi", "balingi", "lingi",
        "koyeba", "kosala", "kokende", "koya", "koloba", "kolia", "komela", "koyekola",
        "kosomba", "koluka", "kotanga", "kokoma", "kotala", "kosunga", "kofuta", "kozwa",
        "kopesa", "kobika", "koyoka", "kosolola", "kotuna", "koyanola", "kozala",
        "kokota", "kobima", "kokima", "kolala", "kolamuka", "koseka", "kolela",
        "kolamba", "kosukola", "komeka", "kosalela", "kopona", "kolanda", "kofanda",
        "kotambola", "kotika", "kobanda", "kosilisa", "kokoba", "kolakisa", "koyebisa",
        "komona", "kokanisa", "kobosana", "kokundola", "kosepela", "kobanga", "kolinga",
        "kobenga", "koyamba", "kotinda", "kokata", "kokanga", "kofungola", "kobakisa",
        "kolongola", "kokabola", "alongi", "alangi", "ayekoli", "nayekoli", "oyekoli",
        "nayebi", "oyebi", "ayebi", "toyebi", "bayebi", "epesaka", "apesaka", "esalaka",
        "asalaka", "elobaka", "olobaka", "alobaka", "nalobaka", "asengeli", "esengeli",
        "nasengeli", "osengeli", "tosengeli", "nakoki", "okoki", "akoki", "ekoki", "tokoki",
        "bakoki", "lisusu", "kaka", "moko", "mibale", "misato", "minei", "mitano", "motoba",
        "nsambo", "mwambe", "libwa", "zomi", "ntuku", "nkama", "nkoto", "mokonzi", "ekolo",
        "mbongo", "ntalo", "bokolongono", "libateli", "mpasi", "nzala", "olobi", "nalobi",
        "alobi", "balobi", "tolobi", "yebisa", "masano", "liboso", "nsima", "likolo",
        "bongo", "wana", "oyo", "yango", "boye", "kimia", "esengo", "matondo", "ndako",
        "nzela", "tongo", "pokwa", "butu", "mvula", "mbisi", "nyama", "loso", "kwanga",
        "pondu", "lolemo", "maboko", "makolo", "miso", "matoyi", "bolingo", "boboto",
        "makila", "nkisi", "bokono", "maladi", "ngonga", "sanza", "lisolo", "masolo",
        "eyano", "motuna", "mituna", "maloba", "liloba", "mokanda", "mikanda", "eteyelo",
        "biteyelo", "likanisi", "makanisi", "mayele", "bwanya", "nguya", "makoki",
        "ndingisa", "mibeko", "mobeko", "engumba", "bingumba", "libota", "moninga",
        "baninga", "molakisi", "moyekoli", "monganga", "minganga", "naino", "nanu",
        "sikawa", "sikoyo", "awa", "kuna", "mwa", "ezalaka", "azalaka", "bazalaka",
        "ekozala", "akozala", "nakozala", "okozala", "esili", "esali", "asali", "nasali",
        "osali", "atuni", "natuni", "otuni", "abandi", "nabandi", "akeyi", "nakeyi",
        "okeyi", "banzete", "nzete", "bilei", "bilembeteli", "bolandela", "bomeki",
        "lifalanse", "falanse", "lingelesi", "tozongi", "nazongi", "zonga", "ekzame",
    }
)

# Particules grammaticales très fréquentes en Lingala (insuffisantes seules en 1 mot, mais clés en code-switching).
_LN_PARTICLES: frozenset[str] = frozenset({"ya", "na", "te", "pe", "po", "yo", "ye"})

_RE_LN_CONJUGATED = re.compile(
    r"^(?:na|o|a|e|to|bo|ba)(?:zali|koki|lingi|yebi|sali|lobi|kende|keyi|tuni|bandi|yekoli|longi|sengeli|pesaka|salaka|lobaka|moni|kanisi|zongi)$"
)

# Salutations 1 mot sans ambiguïté.
_FR_STANDALONE: frozenset[str] = frozenset({"bonjour", "bonsoir", "salut", "coucou", "merci"})
_EN_STANDALONE: frozenset[str] = frozenset({"hello", "hi", "hey", "greetings", "thanks", "goodbye"})

# Mots grammaticaux & fréquents français (hors mots ambigus Lingala/international comme "test", "ok", "na", "ya").
_FR_WORDS: frozenset[str] = frozenset(
    {
        "bonjour", "bonsoir", "salut", "coucou", "merci", "pardon", "excuse", "svp", "stp",
        "je", "tu", "il", "elle", "nous", "vous", "ils", "elles", "moi", "toi", "lui",
        "suis", "es", "est", "sommes", "etes", "sont", "ai", "as", "avons", "avez", "ont",
        "peux", "peut", "pouvez", "pouvons", "peuvent", "veux", "veut", "voulez", "voulons",
        "parles", "parle", "parlez", "parlons", "parler", "fais", "fait", "faites", "faire",
        "sais", "sait", "savez", "savoir", "dis", "dit", "dites", "dire", "vais", "vas", "va",
        "allons", "allez", "vont", "aller", "venir", "viens", "vient", "voir", "vois", "voit",
        "comment", "pourquoi", "quand", "combien", "quel", "quelle", "quels", "quelles",
        "qui", "quoi", "que", "ou", "lequel", "laquelle", "lesquels", "lesquelles",
        "dans", "avec", "pour", "sans", "sous", "chez", "entre", "vers", "depuis", "pendant",
        "mais", "donc", "alors", "aussi", "tres", "bien", "beaucoup", "peu", "tout", "tous",
        "toute", "toutes", "rien", "jamais", "toujours", "encore", "deja", "pas", "plus", "moins",
        "mon", "ton", "son", "notre", "votre", "leur", "leurs", "mes", "tes", "ses",
        "ce", "cet", "cette", "ces", "ceci", "cela", "ca", "un", "une", "des", "du", "au", "aux",
        "le", "la", "les", "de", "en", "et", "ne", "se", "me",
        "etre", "avoir", "pouvoir", "vouloir", "devoir", "falloir", "connaitre", "comprendre",
        "comprends", "explique", "expliquer", "expliquez", "aide", "aider", "aidez", "besoin",
        "reponds", "repondre", "repondez", "reponse", "ecris", "ecrire", "ecrit", "lire",
        "ecouter", "demander", "chercher", "trouver", "donne", "donner", "donnez", "soigner",
        "apprendre", "continuer", "passer", "basculer", "rester", "revenir", "retour",
        "voici", "voila", "aujourd'hui", "demain", "hier", "maintenant", "ici", "seulement",
        "vraiment", "exactement", "accord", "d'accord", "oui", "non",
        "francais", "francaise", "anglais", "anglaise", "langue", "voix", "vocal",
        "capitale", "president", "ministre", "pays", "ville", "sante", "fievre", "medecin",
        "hopital", "enfant", "enfants", "ecole", "travail", "maison", "famille", "eau", "monde",
        "jour", "jours", "heure", "heures", "semaine", "mois", "annee", "temps", "nom", "age",
        "c'est", "qu'est", "j'ai", "n'est", "d'un", "d'une", "s'il", "m'aider", "t'appelles",
        "es-tu", "as-tu", "peux-tu", "veux-tu", "sais-tu", "fais-tu", "parles-tu", "etes-vous",
        "pouvez-vous", "voulez-vous", "parlez-vous", "est-ce", "qu'est-ce", "dis-moi",
    }
)

# Mots grammaticaux & fréquents anglais.
_EN_WORDS: frozenset[str] = frozenset(
    {
        "hello", "hi", "hey", "greetings", "thanks", "thank", "please", "sorry", "goodbye",
        "yes", "no", "sure", "alright", "fine",
        "the", "is", "are", "am", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "can", "could", "will", "would", "shall",
        "should", "may", "might", "must",
        "what", "who", "where", "when", "why", "how", "which", "whose", "whom",
        "this", "that", "these", "those", "there", "here", "they", "them", "their", "theirs",
        "we", "us", "our", "ours", "you", "your", "yours", "he", "him", "his", "she", "her",
        "hers", "it", "its", "i", "my", "mine",
        "and", "or", "but", "if", "then", "than", "because", "while", "with", "without",
        "of", "for", "from", "into", "onto", "about", "above", "below", "between", "through",
        "during", "before", "after", "under", "over", "again", "very", "just", "only", "also",
        "even", "still", "already", "never", "always", "often", "sometimes", "now",
        "today", "tomorrow", "yesterday", "good", "bad", "new", "old", "first", "last",
        "great", "little", "other", "some", "any", "many", "much", "more", "most", "all",
        "both", "each", "few", "every",
        "speak", "talk", "tell", "say", "said", "ask", "answer", "reply", "respond", "know",
        "think", "make", "get", "give", "take", "come", "go", "see", "look", "use", "find",
        "want", "need", "help", "explain", "mean", "means", "understand", "learn", "work",
        "live", "feel", "try", "call", "keep", "let", "begin", "show", "hear", "write", "read",
        "listen", "treat", "switch", "continue", "stay", "back", "return",
        "english", "french", "language", "voice", "text", "morning", "afternoon", "evening",
        "night", "world", "country", "city", "capital", "weather", "fever", "doctor",
        "hospital", "child", "children", "school", "homework", "water", "food", "time", "day",
        "week", "month", "year", "name", "question",
        "i'm", "you're", "he's", "she's", "it's", "we're", "they're", "don't", "doesn't",
        "didn't", "can't", "won't", "wouldn't", "shouldn't", "couldn't", "isn't", "aren't",
        "wasn't", "weren't", "haven't", "hasn't", "what's", "who's", "where's", "how's",
        "let's", "i've", "you've", "we've", "i'll", "you'll", "i'd", "you'd",
    }
)

# Requêtes explicites de langue FR / EN (en français, en anglais ou en lingala).
_RE_EXPLICIT_FR = re.compile(
    r"(?:"
    r"\b(?:tu\s+parles|parles[\s-]tu|vous\s+parlez|parlez[\s-]vous|on\s+(?:peut\s+)?parle(?:r)?|"
    r"parlons|parler|reponds|repondre|repondez|ecris|ecrire|continuer|continue|passer|basculer|mode)\s+"
    r"(?:un\s+peu\s+|aussi\s+|donc\s+|en\s+|le\s+)?(?:francais|francaise|french)\b"
    r"|\b(?:olobaka|olobi|okoki\s+koloba|tokoki\s+(?:koloba|kosolola)|solola|loba|yanola|koma)\s+"
    r"(?:pe\s+|mpe\s+|na\s+)?(?:francais|francaise|lifalanse|falanse|french)\b"
    r"|\b(?:can\s+we|can\s+you|could\s+you|do\s+you|you|let'?s|switch\s+to)\s+"
    r"(?:speak|talk|answer|reply|respond|chat|write|continue)?\s*(?:in\s+|to\s+)?(?:french|francais)\b"
    r"|\b(?:en\s+francais|in\s+french)\s*(?:stp|svp|please|merci|\?|!|$)"
    r"|^\s*(?:francais|french)\s*(?:stp|svp|please|\?|!)*\s*$"
    r")",
    flags=re.IGNORECASE,
)

_RE_EXPLICIT_EN = re.compile(
    r"(?:"
    r"\b(?:do\s+you|you|can\s+you|can\s+we|could\s+you|let'?s|please|want\s+to|switch\s+to)\s+"
    r"(?:also\s+|even\s+)?(?:speak|talk|answer|reply|respond|chat|write|continue)?\s*"
    r"(?:in\s+|to\s+)?(?:english|anglais)\b"
    r"|\b(?:tu\s+parles|parles[\s-]tu|vous\s+parlez|parlez[\s-]vous|on\s+(?:peut\s+)?parle(?:r)?|"
    r"parlons|parler|reponds|repondre|repondez|ecris|ecrire|continuer|continue|passer|basculer|mode)\s+"
    r"(?:un\s+peu\s+|aussi\s+|donc\s+|en\s+|l'?\s*)?(?:anglais|english)\b"
    r"|\b(?:olobaka|olobi|okoki\s+koloba|tokoki\s+(?:koloba|kosolola)|solola|loba|yanola|koma)\s+"
    r"(?:pe\s+|mpe\s+|na\s+)?(?:anglais|lingelesi|english)\b"
    r"|\b(?:in\s+english|en\s+anglais)\s*(?:please|stp|svp|thanks|\?|!|$)"
    r"|^\s*(?:english|anglais)\s*(?:please|stp|svp|\?|!)*\s*$"
    r")",
    flags=re.IGNORECASE,
)

_RE_RETURN_LINGALA = re.compile(
    r"(?:"
    r"^\s*(?:en\s+|in\s+|na\s+|mode\s+|vocal\s+)?lingala\s*[!?.]*\s*$"
    r"|\b(?:retour|revenir|repasser|passer|basculer|rester|back|return|switch|go\s+back|stay)\s+"
    r"(?:en\s+|au\s+|a\s+|to\s+|vers\s+|in\s+|na\s+)?(?:le\s+|mode\s+|vocal\s+|voice\s+)*lingala(?:\s+(?:vocal|voice))?\b"
    r"|\b(?:parlons|parler|reponds|repondre|speak|talk|answer|reply|continue|continuer|zonga|tozonga|loba|koloba)\s+"
    r"(?:en\s+|in\s+|na\s+)?lingala\b"
    r"|^\s*(?:mode\s+vocal|voice\s+mode)\s*(?:lingala)?\s*[!?.]*\s*$"
    r")",
    flags=re.IGNORECASE,
)

_YES_EXACT: frozenset[str] = frozenset(
    {
        "oui", "ouais", "ouai", "ok", "okay", "d'accord", "daccord", "accord",
        "bien sur", "volontiers", "vas-y", "vas y", "allons-y", "allons y",
        "parfait", "yes", "yeah", "yep", "yup", "sure", "of course", "alright",
        "fine", "go ahead", "continue", "continuer", "francais", "en francais",
        "french", "in french", "english", "in english", "anglais", "en anglais",
        "oui merci", "oui stp", "oui svp", "oui je veux", "oui d'accord",
        "yes please", "yes sure", "yes ok", "ok merci", "ok thanks",
        "iyo", "ee", "eeh",
    }
)
_NO_EXACT: frozenset[str] = frozenset(
    {
        "non", "no", "nope", "nah", "non merci", "no thanks", "no thank you",
        "pas besoin", "pas maintenant", "non pas", "te", "lingala", "en lingala",
        "in lingala", "na lingala", "rester en lingala", "stay in lingala",
        "retour en lingala", "back to lingala", "annuler", "cancel", "stop",
        "non lingala", "no lingala",
    }
)
_RE_CONF_NO_PREFIX = re.compile(
    r"^(?:non|no|nope|nah|te|annuler|cancel)\b|\b(?:rester\s+en\s+lingala|stay\s+in\s+lingala|retour\s+en\s+lingala|back\s+to\s+lingala)\b",
    flags=re.IGNORECASE,
)
_RE_CONF_YES_PREFIX = re.compile(
    r"^(?:oui|ouais|ok|okay|d'?accord|yes|yeah|yep|sure|bien\s+sur|of\s+course|go\s+ahead)\b",
    flags=re.IGNORECASE,
)
_RE_CHOICE_FR = re.compile(
    r"\b(?:francais|francaise|french|lifalanse|falanse)\b",
    flags=re.IGNORECASE,
)
_RE_CHOICE_EN = re.compile(
    r"\b(?:english|anglais|anglaise|lingelesi)\b",
    flags=re.IGNORECASE,
)
_YES_FR_LANG_ONLY: frozenset[str] = frozenset(
    {
        "oui", "ouais", "ouai", "d'accord", "daccord", "accord",
        "bien sur", "volontiers", "vas-y", "vas y", "allons-y", "allons y",
        "parfait", "oui merci", "oui stp", "oui svp", "oui je veux", "oui d'accord",
        "ok merci",
    }
)
_YES_EN_LANG_ONLY: frozenset[str] = frozenset(
    {
        "yes", "yeah", "yep", "yup", "sure", "of course", "alright",
        "fine", "go ahead", "yes please", "yes sure", "yes ok", "ok thanks",
    }
)


def _fold_accents(text: str) -> str:
    """Plie les accents latins (é->e, ç->c, ɛ->e, ɔ->o) et unifie les apostrophes."""
    t = (text or "").replace("’", "'").replace("`", "'").replace("ɛ", "e").replace("ɔ", "o").replace("Ɛ", "E").replace("Ɔ", "O")
    return "".join(c for c in unicodedata.normalize("NFD", t) if unicodedata.category(c) != "Mn")


def _extract_tokens(text: str) -> list[str]:
    folded = _fold_accents(text).lower()
    return _RE_WORD_TOKEN.findall(folded)


def detect_language(text: str) -> DetectedLang:
    """Détection Lingala-first rapide (< 0.1 ms, 0 dépendance), robuste au code-switching FR/EN."""
    raw = (text or "").strip()
    if not raw:
        return "unknown"

    tokens = _extract_tokens(raw)
    if not tokens:
        return "unknown"

    has_ln_chars = ("ɛ" in raw.lower()) or ("ɔ" in raw.lower())
    ln_strong = 0
    ln_particles = 0
    fr_score = 0
    en_score = 0

    for tok in tokens:
        if tok in _LN_STRONG_WORDS or _RE_LN_CONJUGATED.match(tok):
            ln_strong += 1
            continue
        if tok in _LN_PARTICLES:
            ln_particles += 1
        if tok in _FR_WORDS:
            fr_score += 1
        if tok in _EN_WORDS:
            en_score += 1

    # Bonus léger sur contractions/accents caractéristiques FR ou EN
    raw_low = raw.lower().replace("’", "'")
    if _RE_FRENCH_CONTRACTION.search(raw_low):
        fr_score += 2
    elif _RE_FRENCH_ACCENTS.search(raw_low) and ln_strong == 0 and not has_ln_chars:
        fr_score += 1
    if _RE_ENGLISH_CONTRACTION.search(raw_low):
        en_score += 2

    # 1. Priorité Lingala (Lingala-first + code-switching Kinshasa/Brazzaville)
    if has_ln_chars:
        return "ln"
    if ln_strong >= 2:
        return "ln"
    if ln_strong == 1:
        if ln_particles >= 1 or (fr_score < 3 and en_score < 3):
            return "ln"
    if ln_strong == 0 and ln_particles >= 2 and fr_score <= 1 and en_score <= 1:
        return "ln"

    # 2. Message mono-mot : seules les salutations sans ambiguïté déclenchent FR/EN
    if len(tokens) == 1:
        tok0 = tokens[0]
        if tok0 in _FR_STANDALONE:
            return "fr"
        if tok0 in _EN_STANDALONE:
            return "en"
        if _RE_FRENCH_CONTRACTION.search(raw_low):
            return "fr"
        if _RE_ENGLISH_CONTRACTION.search(raw_low):
            return "en"
        return "unknown"

    # 3. Messages multi-mots clairement FR ou EN
    n_tok = len(tokens)
    fr_ratio = fr_score / n_tok
    en_ratio = en_score / n_tok
    has_fr_greeting = any(t in _FR_STANDALONE for t in tokens)
    has_en_greeting = any(t in _EN_STANDALONE for t in tokens)

    fr_strong_enough = (fr_score >= 2 and (fr_ratio >= 0.25 or fr_score >= 3)) or (
        has_fr_greeting and fr_score >= 1 and en_score == 0
    )
    en_strong_enough = (en_score >= 2 and (en_ratio >= 0.25 or en_score >= 3)) or (
        has_en_greeting and en_score >= 1 and fr_score == 0
    )

    if fr_strong_enough and fr_score > en_score:
        return "fr"
    if en_strong_enough and en_score > fr_score:
        return "en"
    if fr_strong_enough and en_strong_enough and fr_score == en_score:
        if _RE_FRENCH_ACCENTS.search(raw_low) or _RE_FRENCH_CONTRACTION.search(raw_low):
            return "fr"
        if _RE_ENGLISH_CONTRACTION.search(raw_low):
            return "en"

    return "unknown"


def detect_explicit_language_request(text: str) -> TargetTextLang | None:
    """Détecte une demande explicite de parler/répondre en français ou en anglais (y compris posée en Lingala)."""
    folded = _fold_accents(text or "").strip()
    if not folded:
        return None
    # Ne pas confondre avec une demande de retour en Lingala
    if _RE_RETURN_LINGALA.search(folded):
        return None
    if _RE_EXPLICIT_FR.search(folded):
        return "fr"
    if _RE_EXPLICIT_EN.search(folded):
        return "en"
    return None


def is_pure_language_meta_query(text: str) -> bool:
    """Retourne True si le message ne fait que demander un changement/support de langue (ex. 'tu parles français ?')."""
    folded = _fold_accents(text or "").strip()
    if not folded:
        return True
    if detect_explicit_language_request(folded) is None:
        return False
    # Retire la clause de demande de langue et vérifie s'il reste une vraie question métier (>= 3 mots significatifs).
    stripped = _RE_EXPLICIT_FR.sub(" ", folded)
    stripped = _RE_EXPLICIT_EN.sub(" ", stripped)
    filler = {
        "then", "please", "stp", "svp", "merci", "thanks", "bonjour", "salut", "hello", "hi",
        "hey", "mbote", "ok", "donc", "aussi", "too", "here", "ici", "now", "maintenant",
        "text", "only", "ecrit", "mode", "in", "en", "na", "et", "and", "or", "ou", "est",
        "ce", "que", "can", "we", "you", "do", "tu", "vous", "on", "peut", "peux", "veux",
    }
    remaining = [t for t in _extract_tokens(stripped) if t not in filler]
    return len(remaining) < 3


def detect_confirmation(text: str) -> ConfirmationValue | None:
    """Détecte Oui / Non lors de la confirmation du passage en mode texte seul FR/EN."""
    folded = _fold_accents(text or "").strip().lower()
    cleaned = re.sub(r"[^\w\s'-]", " ", folded)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return None

    if cleaned in _NO_EXACT:
        return "no"
    if cleaned in _YES_EXACT:
        return "yes"

    tokens = cleaned.split()
    if len(tokens) <= 6:
        if _RE_CONF_NO_PREFIX.search(cleaned):
            return "no"
        if _RE_CONF_YES_PREFIX.search(cleaned):
            return "yes"
    return None


def detect_confirmation_language(text: str, infer_from_yes: bool = False) -> TargetTextLang | None:
    """Résout un choix explicite FR ou EN lors de la confirmation (ex. 'Français', 'English', 'oui, français', 'yes, english')."""
    folded = _fold_accents(text or "").strip().lower()
    cleaned = re.sub(r"[^\w\s'-]", " ", folded)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return None
    if cleaned in _NO_EXACT or _RE_CONF_NO_PREFIX.search(cleaned) or _RE_RETURN_LINGALA.search(cleaned):
        return None
    if cleaned == "fr":
        return "fr"
    if cleaned == "en":
        return "en"

    tokens = cleaned.split()
    if len(tokens) <= 6:
        has_fr = bool(_RE_CHOICE_FR.search(cleaned))
        has_en = bool(_RE_CHOICE_EN.search(cleaned))
        if has_fr and not has_en:
            return "fr"
        if has_en and not has_fr:
            return "en"

    if infer_from_yes:
        if cleaned in _YES_FR_LANG_ONLY:
            return "fr"
        if cleaned in _YES_EN_LANG_ONLY:
            return "en"
    return None


def detect_return_to_lingala(text: str) -> bool:
    """Détecte une demande explicite de retour au mode vocal Lingala."""
    folded = _fold_accents(text or "").strip()
    if not folded:
        return False
    return bool(_RE_RETURN_LINGALA.search(folded))
