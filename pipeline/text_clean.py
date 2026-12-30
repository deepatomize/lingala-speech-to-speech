from __future__ import annotations

import re
import unicodedata

from .config import TextCleanConfig

_RE_CODE_BLOCK = re.compile(r"```.*?```", flags=re.DOTALL)
_RE_INLINE_CODE = re.compile(r"`([^`]+)`")
_RE_MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_RE_MD_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+", flags=re.MULTILINE)
_RE_MD_LIST_PREFIX = re.compile(r"^\s*(?:[-*+•]|\d+[.)])\s+", flags=re.MULTILINE)
_RE_BOLD_ITALIC = re.compile(r"(\*{1,3}|_{1,3})(.+?)\1")
_RE_MULTI_SPACE = re.compile(r"\s+")
_RE_SPACE_BEFORE_PUNCT = re.compile(r"\s+([,.;:!?])")
_RE_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")

_ABBREVIATIONS = {
    r"\bp\.\s*ex\.": "par exemple",
    r"\be\.g\.": "for example",
    r"\bi\.e\.": "that is",
    r"\bex\s*:": "par exemple :",
    r"\betc\.": "et cetera",
    r"\bvs\.": "versus",
    r"\bc\.-à-d\.": "c'est-à-dire",
    r"\bc-à-d\.": "c'est-à-dire",
}

# Expressions typiques qui restent parfois en français dans les sorties NLLB fr->ln.
_FRENCH_LEAK_PATTERNS = [
    r"\bdéveloppement du sujet\b",
    r"\bintroduction\s*:",
    r"\bconclusion\s*:",
    r"\bpar exemple\b",
    r"\bapplications pratiques\b",
    r"\ben résumé\b",
    r"\bvoici\b",
    r"\bc'est-à-dire\b",
    r"\bprocédure\b",
    r"\bétape\s+\d+\b",
]
_RE_FRENCH_LEAKS = [re.compile(p, flags=re.IGNORECASE) for p in _FRENCH_LEAK_PATTERNS]

# Expressions typiques qui restent parfois en anglais dans les sorties NLLB en->ln.
_ENGLISH_LEAK_PATTERNS = [
    r"\bfinal answer\b",
    r"\bhere is\b",
    r"\bfor example\b",
    r"\bin summary\b",
    r"\bstep\s+\d+\b",
    r"\bthought\s*:",
    r"\baction\s*:",
    r"\bobservation\s*:",
    r"\bintroduction\s*:",
    r"\bconclusion\s*:",
]
_RE_ENGLISH_LEAKS = [re.compile(p, flags=re.IGNORECASE) for p in _ENGLISH_LEAK_PATTERNS]

_RE_LABEL_PREFIX = re.compile(
    r"^(?:sujet|réponse|final answer|final|answer|subject|motó ya likambo|développement du sujet)\s*:\s*",
    flags=re.IGNORECASE,
)

# Noms propres géographiques & sigles courants que l'ASR ou le clavier laissent en minuscules,
# ce qui peut perturber la tokenisation SentencePiece de NLLB-200 (ex. "gabon" avalé ou "libreville" -> "library").
_PROPER_NOUN_CANONICAL: dict[str, str] = {
    # Afrique centrale & pays voisins
    "gabon": "Gabon",
    "congo": "Congo",
    "rdc": "RDC",
    "drc": "DRC",
    "cameroun": "Cameroun",
    "cameroon": "Cameroon",
    "tchad": "Tchad",
    "chad": "Chad",
    "centrafrique": "Centrafrique",
    "angola": "Angola",
    "rwanda": "Rwanda",
    "burundi": "Burundi",
    "ouganda": "Ouganda",
    "uganda": "Uganda",
    "kenya": "Kenya",
    "tanzanie": "Tanzanie",
    "tanzania": "Tanzania",
    "zambie": "Zambie",
    "zambia": "Zambia",
    "zimbabwe": "Zimbabwe",
    "soudan": "Soudan",
    "sudan": "Sudan",
    "éthiopie": "Éthiopie",
    "ethiopie": "Éthiopie",
    "ethiopia": "Ethiopia",
    "somalie": "Somalie",
    "somalia": "Somalia",
    "djibouti": "Djibouti",
    "nigeria": "Nigeria",
    "nigéria": "Nigéria",
    "ghana": "Ghana",
    "sénégal": "Sénégal",
    "senegal": "Sénégal",
    "côte d'ivoire": "Côte d'Ivoire",
    "cote d'ivoire": "Côte d'Ivoire",
    "ivory coast": "Ivory Coast",
    "bénin": "Bénin",
    "benin": "Bénin",
    "togo": "Togo",
    "niger": "Niger",
    "burkina faso": "Burkina Faso",
    "guinée": "Guinée",
    "guinee": "Guinée",
    "guinea": "Guinea",
    "liberia": "Liberia",
    "sierra leone": "Sierra Leone",
    "gambie": "Gambie",
    "gambia": "Gambia",
    "mauritanie": "Mauritanie",
    "mauritania": "Mauritania",
    "maroc": "Maroc",
    "morocco": "Morocco",
    "algérie": "Algérie",
    "algerie": "Algérie",
    "algeria": "Algeria",
    "tunisie": "Tunisie",
    "tunisia": "Tunisia",
    "égypte": "Égypte",
    "egypte": "Égypte",
    "egypt": "Egypt",
    "libye": "Libye",
    "libya": "Libya",
    "mozambique": "Mozambique",
    "madagascar": "Madagascar",
    "namibie": "Namibie",
    "namibia": "Namibia",
    "botswana": "Botswana",
    "afrique du sud": "Afrique du Sud",
    "south africa": "South Africa",
    "afrique": "Afrique",
    "africa": "Africa",
    # Autres pays & régions majeurs
    "france": "France",
    "belgique": "Belgique",
    "belgium": "Belgium",
    "suisse": "Suisse",
    "switzerland": "Switzerland",
    "allemagne": "Allemagne",
    "germany": "Germany",
    "espagne": "Espagne",
    "spain": "Spain",
    "italie": "Italie",
    "italy": "Italy",
    "portugal": "Portugal",
    "royaume-uni": "Royaume-Uni",
    "angleterre": "Angleterre",
    "england": "England",
    "russie": "Russie",
    "russia": "Russia",
    "ukraine": "Ukraine",
    "chine": "Chine",
    "china": "China",
    "japon": "Japon",
    "japan": "Japan",
    "inde": "Inde",
    "india": "India",
    "brésil": "Brésil",
    "bresil": "Brésil",
    "brazil": "Brazil",
    "canada": "Canada",
    "mexique": "Mexique",
    "mexico": "Mexico",
    "argentine": "Argentine",
    "argentina": "Argentina",
    "australie": "Australie",
    "australia": "Australia",
    "états-unis": "États-Unis",
    "etats-unis": "États-Unis",
    "usa": "USA",
    "europe": "Europe",
    "asie": "Asie",
    "asia": "Asia",
    "amérique": "Amérique",
    "amerique": "Amérique",
    "america": "America",
    # Grandes villes & capitales (Afrique centrale, Afrique, Monde)
    "libreville": "Libreville",
    "port-gentil": "Port-Gentil",
    "franceville": "Franceville",
    "oyem": "Oyem",
    "moanda": "Moanda",
    "lambaréné": "Lambaréné",
    "lambarene": "Lambaréné",
    "kinshasa": "Kinshasa",
    "brazzaville": "Brazzaville",
    "pointe-noire": "Pointe-Noire",
    "lubumbashi": "Lubumbashi",
    "goma": "Goma",
    "kisangani": "Kisangani",
    "matadi": "Matadi",
    "bukavu": "Bukavu",
    "mbuji-mayi": "Mbuji-Mayi",
    "kananga": "Kananga",
    "yaoundé": "Yaoundé",
    "yaounde": "Yaoundé",
    "douala": "Douala",
    "bangui": "Bangui",
    "n'djamena": "N'Djamena",
    "ndjamena": "N'Djamena",
    "malabo": "Malabo",
    "luanda": "Luanda",
    "dakar": "Dakar",
    "abidjan": "Abidjan",
    "accra": "Accra",
    "lagos": "Lagos",
    "abuja": "Abuja",
    "nairobi": "Nairobi",
    "kigali": "Kigali",
    "kampala": "Kampala",
    "bujumbura": "Bujumbura",
    "cotonou": "Cotonou",
    "lomé": "Lomé",
    "lome": "Lomé",
    "bamako": "Bamako",
    "ouagadougou": "Ouagadougou",
    "niamey": "Niamey",
    "conakry": "Conakry",
    "rabat": "Rabat",
    "casablanca": "Casablanca",
    "alger": "Alger",
    "tunis": "Tunis",
    "cairo": "Cairo",
    "johannesburg": "Johannesburg",
    "pretoria": "Pretoria",
    "addis-abeba": "Addis-Abeba",
    "addis ababa": "Addis Ababa",
    "paris": "Paris",
    "bruxelles": "Bruxelles",
    "brussels": "Brussels",
    "londres": "Londres",
    "london": "London",
    "genève": "Genève",
    "geneva": "Geneva",
    "berlin": "Berlin",
    "madrid": "Madrid",
    "rome": "Rome",
    "moscou": "Moscou",
    "moscow": "Moscow",
    "washington": "Washington",
    "new york": "New York",
    "montréal": "Montréal",
    "montreal": "Montréal",
    "tokyo": "Tokyo",
    "pékin": "Pékin",
    "pekin": "Pékin",
    "beijing": "Beijing",
    "shanghai": "Shanghai",
    # Organisations internationales courantes
    "onu": "ONU",
    "oms": "OMS",
    "unesco": "UNESCO",
    "unicef": "UNICEF",
    "fmi": "FMI",
}

_RE_PROPER_NOUNS = re.compile(
    r"(?<!\w)("
    + "|".join(re.escape(k) for k in sorted(_PROPER_NOUN_CANONICAL.keys(), key=len, reverse=True))
    + r")(?!\w)",
    flags=re.IGNORECASE,
)


def restore_proper_noun_casing(text: str) -> str:
    """Restaure la majuscule des noms propres géographiques/sigles avant NLLB (ex. 'gabon' -> 'Gabon')."""
    if not text:
        return ""

    def _repl(match: re.Match[str]) -> str:
        raw = match.group(1)
        canon = _PROPER_NOUN_CANONICAL.get(raw.lower())
        return canon if canon is not None else raw

    return _RE_PROPER_NOUNS.sub(_repl, text)


_RE_ASR_HEALTH_CTX = re.compile(
    r"\b(?:mwana|bana|nzoto|mpasi|lopitalo|hopital|hôpital|monganga|minganga|nkisi|maladi|bokono|"
    r"makasi|mingi|sante|santé|toux|kosu|tete|tête|motu|douleur|symptome|symptôme|température|temperature)\b",
    flags=re.IGNORECASE,
)
_RE_ASR_FIE_AFTER_VERB = re.compile(
    r"\b((?:azali|ezali|nazali|ozali|bazali|tozali|aza|eza|na|ya)\s+)fie\b",
    flags=re.IGNORECASE,
)
_RE_ASR_FIE_STANDALONE = re.compile(r"\bfie\b", flags=re.IGNORECASE)
_RE_ASR_FIEVRE_NO_ACCENT = re.compile(r"\bfievre\b", flags=re.IGNORECASE)
_RE_ASR_MBUTE = re.compile(r"\bmbute\b", flags=re.IGNORECASE)
_RE_ASR_BOTE_START = re.compile(r"^(\s*)bote\b", flags=re.IGNORECASE)
_RE_ASR_SPORT_CTX = re.compile(
    r"\b(?:match|masano|equipe|équipe|score|but|arsenal|chelsea|barca|barça|real|psg|"
    r"football|foot|ndembo|coupe|ligue|champion|finale|stade|ballon|club|goal)\b",
    flags=re.IGNORECASE,
)
_RE_ASR_ALANGI = re.compile(r"\balangi\b", flags=re.IGNORECASE)
_RE_ASR_MATCH_CTX = re.compile(
    r"\b(?:matchs?|masano|scores?|buts?|r[eé]sultats?|[eé]quipes?)\b",
    flags=re.IGNORECASE,
)
_RE_ASR_BATI_NA = re.compile(r"\bbati\s+na\b", flags=re.IGNORECASE)
_RE_ASR_CAPITAL_PREP = re.compile(
    r"\b(?:capitale|capital|kapital)\s+(?:ya|na)\b",
    flags=re.IGNORECASE,
)


def _match_case(original: str, replacement: str) -> str:
    if original.isupper() and len(original) > 1:
        return replacement.upper()
    if original and original[0].isupper():
        return replacement[0].upper() + replacement[1:]
    return replacement


def normalize_lingala_asr_text(text: str) -> str:
    """Corrige quelques déformations post-ASR critiques (santé, salutations, sport, géographie) sans altérer le Lingala valide."""
    out = (text or "").strip()
    if not out:
        return ""

    # 1. Santé : "fievre" -> "fièvre" ; "fie" en contexte santé ou après "na / azali na / ezali na" -> "fièvre"
    out = _RE_ASR_FIEVRE_NO_ACCENT.sub(lambda m: _match_case(m.group(0), "fièvre"), out)
    out = _RE_ASR_FIE_AFTER_VERB.sub(lambda m: f"{m.group(1)}fièvre", out)
    if _RE_ASR_HEALTH_CTX.search(out):
        out = _RE_ASR_FIE_STANDALONE.sub(lambda m: _match_case(m.group(0), "fièvre"), out)

    # 2. Salutations : "mbute" -> "mbote" ; "bote" en tête de phrase courte -> "mbote"
    out = _RE_ASR_MBUTE.sub(lambda m: _match_case(m.group(0), "mbote"), out)
    if len(out.split()) <= 6:
        out = _RE_ASR_BOTE_START.sub(
            lambda m: f"{m.group(1)}{_match_case(m.group(0).strip(), 'mbote')}",
            out,
        )

    # 3. Sport / homophonie : "alangi" -> "alongi" (a gagné) ; "bati na" -> "kati na" (entre) en contexte match
    if _RE_ASR_SPORT_CTX.search(out):
        out = _RE_ASR_ALANGI.sub(lambda m: _match_case(m.group(0), "alongi"), out)
    if _RE_ASR_MATCH_CTX.search(out):
        out = _RE_ASR_BATI_NA.sub(lambda m: _match_case(m.group(0), "kati na"), out)

    # 4. Géographie / code-switching : "capitale/capital/kapital na|ya" -> "mboka-mokonzi ya"
    # Évite toute ambiguïté financière ("capital" -> monnaie/PIB) dans NLLB-200.
    out = _RE_ASR_CAPITAL_PREP.sub(lambda m: _match_case(m.group(0), "mboka-mokonzi ya"), out)

    return out


def strip_markdown_for_speech(text: str) -> str:
    """Convertit un texte Markdown/structuré en prose fluide pour traduction et TTS."""
    out = text.strip()
    out = _RE_CODE_BLOCK.sub(" ", out)
    out = _RE_INLINE_CODE.sub(r"\1", out)
    out = _RE_MD_LINK.sub(r"\1", out)
    out = _RE_MD_HEADING.sub("", out)
    out = _RE_MD_LIST_PREFIX.sub("", out)
    out = _RE_BOLD_ITALIC.sub(r"\2", out)
    out = _RE_LABEL_PREFIX.sub("", out)
    # Remplace les retours ligne par un point s'il n'y a pas déjà de ponctuation finale.
    lines: list[str] = []
    for raw_line in out.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        line = _RE_LABEL_PREFIX.sub("", line).strip()
        if not line:
            continue
        if line[-1] not in ".!?:;,":
            line += "."
        lines.append(line)
    out = " ".join(lines)
    # Évite les doubles ponctuations du type ":. " ou ".. "
    out = re.sub(r":\s*\.", ".", out)
    out = re.sub(r"\.{2,}", ".", out)
    out = _RE_SPACE_BEFORE_PUNCT.sub(r"\1", out)
    out = _RE_MULTI_SPACE.sub(" ", out).strip()
    return out


def expand_abbreviations(text: str) -> str:
    out = text
    for pattern, repl in _ABBREVIATIONS.items():
        out = re.sub(pattern, repl, out, flags=re.IGNORECASE)
    return out


def limit_sentences_and_chars(text: str, max_sentences: int = 3, max_chars: int = 420) -> str:
    """Limite la longueur tout en essayant de couper proprement en fin de phrase."""
    if not text:
        return ""
    sentences = [s.strip() for s in _RE_SENTENCE_SPLIT.split(text) if s.strip()]
    if max_sentences > 0 and len(sentences) > max_sentences:
        sentences = sentences[:max_sentences]

    kept: list[str] = []
    total = 0
    for sent in sentences:
        sep = 1 if kept else 0
        if max_chars > 0 and total + sep + len(sent) > max_chars:
            if not kept:
                # Première phrase trop longue : coupe propre au dernier espace.
                cut = sent[:max_chars].rsplit(" ", 1)[0].rstrip(",;:")
                kept.append((cut + ".") if cut else sent[:max_chars])
            break
        kept.append(sent)
        total += sep + len(sent)

    return " ".join(kept).strip()


def clean_for_speech(text: str, cfg: TextCleanConfig | None = None) -> str:
    """Nettoyage complet avant NLLB retour ou avant VITS TTS."""
    if cfg is None:
        cfg = TextCleanConfig()
    out = text or ""
    if cfg.strip_markdown:
        out = strip_markdown_for_speech(out)
    if cfg.expand_common_abbreviations:
        out = expand_abbreviations(out)
    if cfg.normalize_punctuation:
        out = out.replace("—", ", ").replace("–", ", ").replace(";", ".")
        out = out.replace("(", ", ").replace(")", "")
        out = _RE_SPACE_BEFORE_PUNCT.sub(r"\1", out)
        out = _RE_MULTI_SPACE.sub(" ", out).strip()
    out = limit_sentences_and_chars(out, max_sentences=cfg.max_sentences, max_chars=cfg.max_chars)
    return out


def split_into_tts_chunks(text: str, max_chars: int = 180) -> list[str]:
    """Découpe un texte en segments courts pour VITS afin de réduire mémoire et latence."""
    cleaned = _RE_MULTI_SPACE.sub(" ", (text or "").strip())
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    sentences = [s.strip() for s in _RE_SENTENCE_SPLIT.split(cleaned) if s.strip()]
    chunks: list[str] = []
    current = ""
    for sent in sentences:
        if not current:
            if len(sent) <= max_chars:
                current = sent
            else:
                parts = [p.strip() for p in sent.split(",") if p.strip()]
                for part in parts:
                    candidate = f"{current}, {part}" if current else part
                    if len(candidate) <= max_chars:
                        current = candidate
                    else:
                        if current:
                            chunks.append(current)
                        current = part[:max_chars].strip()
        elif len(current) + 1 + len(sent) <= max_chars:
            current = f"{current} {sent}"
        else:
            chunks.append(current)
            current = sent if len(sent) <= max_chars else sent[:max_chars].strip()
    if current:
        chunks.append(current)
    return chunks


_ENGLISH_STOPWORDS = {
    "the", "is", "are", "was", "were", "and", "for", "with", "that", "this",
    "from", "have", "has", "will", "would", "should", "can", "cannot", "your",
    "which", "their", "about", "into", "more", "such", "these", "those",
    "of", "in", "to", "an", "it", "on", "or", "by", "not", "you", "we", "they",
    "refers", "means", "between", "primarily", "statement", "however",
}
_FRENCH_STOPWORDS = {
    "les", "des", "une", "dans", "pour", "avec", "sur", "sont", "nous", "vous",
    "mais", "plus", "comme", "cette", "ces", "qui", "est", "pas", "être", "avoir",
}
_RE_REACT_LEAKS = re.compile(r"\b(?:thought|action|observation)\s*:", flags=re.IGNORECASE)
_RE_MOJIBAKE = re.compile(r"Ġ|Ã[\x80-\xbf\u0141-\u0144]")
_RE_ALPHA_WORD = re.compile(r"[^\W\d_]+", flags=re.UNICODE)


def _norm_alpha_word(word: str) -> str:
    """Normalise un mot (minuscules, sans accents/diacritiques, ɛ->e, ɔ->o) pour détecter les boucles NLLB."""
    w = (word or "").lower().replace("ɛ", "e").replace("ɔ", "o")
    return "".join(c for c in unicodedata.normalize("NFD", w) if unicodedata.category(c) != "Mn")


def detect_morphological_degeneration(text: str) -> list[str]:
    """Détecte les hallucinations morphologiques/répétitives de NLLB (ex: bokoluka bokolanda bokolandi...)."""
    txt = (text or "").strip()
    if not txt:
        return []

    raw_words = _RE_ALPHA_WORD.findall(txt)
    if len(raw_words) < 3:
        return []
    words = [_norm_alpha_word(w) for w in raw_words]
    hits: list[str] = []

    # 1. Répétition immédiate d'un même mot (>= 3 lettres) 3 fois de suite, ou bigramme 3 fois de suite.
    for i in range(len(words) - 2):
        if len(words[i]) >= 3 and words[i] == words[i + 1] == words[i + 2]:
            hits.append(f"word_repetition_loop:{words[i]}")
            break
    if not hits and len(words) >= 6:
        for i in range(len(words) - 5):
            if words[i : i + 2] == words[i + 2 : i + 4] == words[i + 4 : i + 6]:
                hits.append(f"bigram_repetition_loop:{words[i]}_{words[i + 1]}")
                break

    # 2. Boucle de préfixe morphologique locale : >= 4 mots (>= 5 lettres) partageant le même préfixe de 4 lettres
    #    dans une fenêtre glissante de 6 mots (ex: bokoluka bokolanda bokolandi bokoluki...).
    prefix_hit: str | None = None
    win = 6
    for i in range(len(words)):
        window = [w for w in words[i : i + win] if len(w) >= 5]
        if len(window) < 4:
            continue
        counts: dict[str, int] = {}
        for w in window:
            p = w[:4]
            counts[p] = counts.get(p, 0) + 1
            if counts[p] >= 4:
                prefix_hit = p
                break
        if prefix_hit:
            break

    # 3. Dérive morphologique sur un radical de 5 lettres dans une même phrase (>= 4 mots de >= 6 lettres
    #    avec au moins 3 variantes distinctes, ex: bokundoli / bokundolɔ́ngɔnɔ / bokundola / bokundoleli).
    if not prefix_hit:
        for sent in _RE_SENTENCE_SPLIT.split(txt):
            s_words = [_norm_alpha_word(w) for w in _RE_ALPHA_WORD.findall(sent)]
            long_words = [w for w in s_words if len(w) >= 6]
            if len(long_words) < 4:
                continue
            by_stem: dict[str, list[str]] = {}
            for w in long_words:
                by_stem.setdefault(w[:5], []).append(w)
            for stem, group in by_stem.items():
                if len(group) >= 4 and len(set(group)) >= 3:
                    prefix_hit = stem
                    break
            if prefix_hit:
                break

    if prefix_hit:
        hits.append(f"morphological_prefix_loop:{prefix_hit}")

    # 4. Effondrement lexical sur une longue phrase (>= 16 mots de contenu >= 4 lettres, < 40% uniques).
    for sent in _RE_SENTENCE_SPLIT.split(txt):
        content = [_norm_alpha_word(w) for w in _RE_ALPHA_WORD.findall(sent) if len(w) >= 4]
        if len(content) >= 16 and (len(set(content)) / len(content)) < 0.40:
            hits.append("low_lexical_diversity_loop")
            break

    return hits


def clean_for_display_translation(text: str) -> str:
    """Retire les artefacts Markdown (**, #, `, liens) avant traduction affichée tout en gardant les lignes."""
    out = (text or "").strip()
    out = _RE_CODE_BLOCK.sub(" ", out)
    out = _RE_INLINE_CODE.sub(r"\1", out)
    out = _RE_MD_LINK.sub(r"\1", out)
    out = _RE_MD_HEADING.sub("", out)
    out = _RE_BOLD_ITALIC.sub(r"\2", out)
    out = out.replace("**", "").replace("__", "").replace("`", "")
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in out.splitlines()]
    return "\n".join(ln for ln in lines if ln).strip()


def detect_french_leaks(text: str) -> list[str]:
    """Repère des marqueurs français restés dans une sortie censée être en lingala."""
    hits: list[str] = []
    for regex in _RE_FRENCH_LEAKS:
        match = regex.search(text or "")
        if match:
            hits.append(match.group(0))
    return hits


def detect_source_leaks(text: str, pivot_lang: str = "eng_Latn") -> list[str]:
    """Repère les artefacts de tokenisation (Ġ/mojibake), traces ReAct et fuites EN/FR dans la sortie Lingala."""
    txt = text or ""
    hits: list[str] = []

    if _RE_MOJIBAKE.search(txt):
        hits.append("tokenizer_artifact_G_or_mojibake")
    hits.extend(detect_morphological_degeneration(txt))
    react_match = _RE_REACT_LEAKS.search(txt)
    if react_match:
        hits.append(f"react_trace:{react_match.group(0).strip()}")

    if pivot_lang.startswith("fra"):
        hits.extend(detect_french_leaks(txt))
        words = re.findall(r"[a-zàâçéèêëîïôûùüÿœæ]+", txt.lower())
        if len(words) >= 6:
            sw = [w for w in words if w in _FRENCH_STOPWORDS]
            if len(set(sw)) >= 3 and len(sw) / len(words) >= 0.22:
                hits.append("untranslated_french")
        return hits

    for regex in _RE_ENGLISH_LEAKS:
        match = regex.search(txt)
        if match:
            hits.append(match.group(0))

    words = re.findall(r"[a-z]+", txt.lower())
    if len(words) >= 6:
        sw = [w for w in words if w in _ENGLISH_STOPWORDS]
        if len(set(sw)) >= 3 and len(sw) / len(words) >= 0.22:
            hits.append("untranslated_english")
    return hits


def count_markdown_residues(text: str) -> int:
    """Compte les artefacts Markdown nuisibles à la lecture vocale."""
    if not text:
        return 0
    count = 0
    count += len(re.findall(r"(^|\n)\s*[-*+•]\s+", text))
    count += len(re.findall(r"(^|\n)\s*\d+[.)]\s+", text))
    count += len(re.findall(r"\*{1,3}|#{1,6}|`", text))
    return count


_LN_UNITS = [
    "zelo",
    "moko",
    "mibale",
    "misato",
    "minei",
    "mitano",
    "motoba",
    "nsambo",
    "mwambe",
    "libwa",
]


def _int_under_1000_ln(n: int) -> str:
    if n < 0 or n >= 1000:
        raise ValueError(f"Expected 0 <= n < 1000, got {n}")
    if n < 10:
        return _LN_UNITS[n]
    parts: list[str] = []
    hundreds = n // 100
    rem = n % 100
    if hundreds == 1:
        parts.append("nkama moko")
    elif hundreds > 1:
        parts.append(f"nkama {_LN_UNITS[hundreds]}")

    tens = rem // 10
    units = rem % 10
    if tens == 1:
        parts.append("zomi")
    elif tens > 1:
        parts.append(f"ntuku {_LN_UNITS[tens]}")
    if units > 0:
        parts.append(_LN_UNITS[units])
    return " na ".join(parts)


def int_to_lingala(n: int) -> str:
    """Convertit un entier en mots Lingala prononçables pour la synthèse vocale VITS."""
    if n < 0:
        return f"longola {int_to_lingala(-n)}"
    if n == 0:
        return "zelo"
    if n < 1000:
        return _int_under_1000_ln(n)

    scales = [
        (1_000_000_000_000, "miliare nkoto"),
        (1_000_000_000, "miliare"),
        (1_000_000, "milio"),
        (1_000, "nkoto"),
    ]
    parts: list[str] = []
    rem = n
    for value, label in scales:
        if rem >= value:
            qty = rem // value
            rem = rem % value
            if qty == 1:
                parts.append(f"{label} moko")
            elif qty == 100 and label in ("milio", "miliare"):
                parts.append(f"{label} nkama")
            else:
                qty_words = int_to_lingala(qty) if qty >= 1000 else _int_under_1000_ln(qty)
                parts.append(f"{label} {qty_words}")
    if rem > 0:
        parts.append(_int_under_1000_ln(rem))
    return " na ".join(parts)


_RE_GROUPED_NUM = re.compile(r"\b\d{1,3}(?:[,\u00a0 ]\d{3})+\b")
_RE_DECIMAL_NUM = re.compile(r"\b(\d+)[.,](\d+)\b")
_RE_INT_NUM = re.compile(r"\b\d+\b")
_RE_BETWEEN_NUM_MINUS = re.compile(r"(?<=\d)\s*[-−]\s*(?=\d)")
_RE_24_7_COMBO = re.compile(r"\b24\s*h?\s*/\s*24\s*(?:,|et|mpe|na|and)?\s*7\s*j?\s*/\s*7\b", flags=re.IGNORECASE)
_RE_24_7 = re.compile(r"\b24\s*h?\s*/\s*7\s*j?\b", flags=re.IGNORECASE)
_RE_24_24 = re.compile(r"\b24\s*h?\s*/\s*24\b", flags=re.IGNORECASE)
_RE_7_7 = re.compile(r"\b7\s*j?\s*/\s*7\b", flags=re.IGNORECASE)


def verbalize_lingala_for_tts(text: str) -> str:
    """Remplace les chiffres bruts et symboles mathématiques par des mots Lingala naturels avant Simba-TTS."""
    out = (text or "").strip()
    if not out:
        return ""

    # 0. Expressions de disponibilité 24/7, 24h/24, 7j/7 AVANT la règle générique de division '/'
    out = _RE_24_7_COMBO.sub("ntango nyonso", out)
    out = _RE_24_7.sub("ntango nyonso", out)
    out = _RE_24_24.sub("ntango nyonso", out)
    out = _RE_7_7.sub("mikolo nyonso", out)

    # 1. Supprime les séparateurs de milliers (100,000,000 ou 100 000 000 -> 100000000)
    out = _RE_GROUPED_NUM.sub(lambda m: re.sub(r"[,\u00a0 ]", "", m.group(0)), out)

    # 2. Verbalise les opérateurs mathématiques avant conversion des nombres
    out = re.sub(r"\*\*|\^", " na nguya ya ", out)
    out = re.sub(r"[*×]", " mbala ", out)
    out = re.sub(r"//|[÷/]", " kokabola na ", out)
    out = out.replace("+", " bakisa ")
    out = out.replace("=", " ezali ")
    out = _RE_BETWEEN_NUM_MINUS.sub(" longola ", out)
    out = re.sub(r"(\d+)\s*%", r"\1 na nkama", out)

    # 3. Nombres décimaux (ex. 12.5 -> zomi na mibale virgule mitano)
    def _repl_dec(m: re.Match[str]) -> str:
        whole = int(m.group(1))
        frac = m.group(2)
        whole_w = int_to_lingala(whole)
        if len(frac) <= 2:
            frac_w = int_to_lingala(int(frac))
        else:
            frac_w = " ".join(_LN_UNITS[int(d)] for d in frac[:4])
        return f"{whole_w} virgule {frac_w}"

    out = _RE_DECIMAL_NUM.sub(_repl_dec, out)

    # 4. Nombres entiers restants
    def _repl_int(m: re.Match[str]) -> str:
        raw = m.group(0)
        if len(raw) > 15:
            return " ".join(_LN_UNITS[int(d)] for d in raw[:15])
        return int_to_lingala(int(raw))

    out = _RE_INT_NUM.sub(_repl_int, out)
    out = _RE_SPACE_BEFORE_PUNCT.sub(r"\1", out)
    out = _RE_MULTI_SPACE.sub(" ", out).strip()
    return out
