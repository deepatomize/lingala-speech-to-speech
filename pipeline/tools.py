from __future__ import annotations

import ast
import datetime
import html
import json
import math
import operator
import os
import re
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class ToolResult:
    name: str
    query: str
    output: str
    ok: bool = True


_ALLOWED_BINOPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_ALLOWED_UNARYOPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_ALLOWED_FUNCS: dict[str, Callable[..., float]] = {
    "abs": abs,
    "round": round,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "ceil": math.ceil,
    "floor": math.floor,
}

_ALLOWED_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}


def _eval_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in _ALLOWED_CONSTS:
        return _ALLOWED_CONSTS[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
        left = _eval_ast(node.left)
        right = _eval_ast(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent too large.")
        return float(_ALLOWED_BINOPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARYOPS:
        return float(_ALLOWED_UNARYOPS[type(node.op)](_eval_ast(node.operand)))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _ALLOWED_FUNCS:
        args = [_eval_ast(arg) for arg in node.args]
        return float(_ALLOWED_FUNCS[node.func.id](*args))
    raise ValueError(f"Unsupported expression element: {type(node).__name__}")


def safe_calculator(expression: str) -> ToolResult:
    """Évaluateur mathématique sécurisé basé sur AST (zéro eval() / exec())."""
    cleaned = (
        (expression or "")
        .strip()
        .replace("×", "*")
        .replace("÷", "/")
        .replace("−", "-")
        .replace("^", "**")
        .replace(",", ".")
    )
    # Retire un éventuel signe '=' en fin d'expression ou du texte parasite autour.
    cleaned = cleaned.rstrip("=? ").strip()
    if not cleaned:
        return ToolResult(name="calculator", query=expression, output="Empty expression.", ok=False)
    try:
        tree = ast.parse(cleaned, mode="eval")
        value = _eval_ast(tree)
        formatted = str(int(value)) if value.is_integer() and abs(value) < 1e15 else f"{value:.6g}"
        return ToolResult(name="calculator", query=cleaned, output=formatted, ok=True)
    except Exception as exc:
        return ToolResult(name="calculator", query=cleaned, output=f"Calculation error: {exc}", ok=False)


def current_datetime(tz_name: str = "UTC") -> ToolResult:
    """Retourne la date/heure actuelle (UTC ou fuseau IANA si zoneinfo disponible)."""
    try:
        from zoneinfo import ZoneInfo

        tz = ZoneInfo(tz_name) if tz_name and tz_name.upper() != "UTC" else datetime.timezone.utc
    except Exception:
        tz = datetime.timezone.utc
        tz_name = "UTC"
    now = datetime.datetime.now(tz).strftime("%Y-%m-%d %H:%M %Z")
    return ToolResult(name="current_datetime", query=tz_name, output=now, ok=True)


_RE_HTML_TAGS = re.compile(r"<[^>]+>")


def _wikipedia_search(query: str, max_results: int = 3, timeout_s: float = 6.0) -> list[str]:
    """Fallback fiable via l'API publique Wikipédia (ne bloque pas les IP cloud, 0 clé API)."""
    ua = "DeepAtomize-OpenVoice/1.3 (https://deepatomize.org; open-source research)"
    snippets: list[str] = []
    for lang in ("en", "fr"):
        if snippets:
            break
        try:
            search_url = (
                f"https://{lang}.wikipedia.org/w/api.php?"
                + urllib.parse.urlencode(
                    {
                        "action": "query",
                        "list": "search",
                        "srsearch": query,
                        "srlimit": max(1, min(max_results, 4)),
                        "format": "json",
                        "utf8": "1",
                    }
                )
            )
            req = urllib.request.Request(search_url, headers={"User-Agent": ua})
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            hits = ((data.get("query") or {}).get("search")) or []
            if not hits:
                continue

            # Récupère aussi les 3 premières phrases du meilleur article pour les faits courants (ex. président actuel)
            top_title = str(hits[0].get("title") or "").strip()
            if top_title:
                try:
                    ext_url = (
                        f"https://{lang}.wikipedia.org/w/api.php?"
                        + urllib.parse.urlencode(
                            {
                                "action": "query",
                                "prop": "extracts",
                                "exintro": "1",
                                "explaintext": "1",
                                "exsentences": "6",
                                "titles": top_title,
                                "format": "json",
                                "utf8": "1",
                            }
                        )
                    )
                    req_ext = urllib.request.Request(ext_url, headers={"User-Agent": ua})
                    with urllib.request.urlopen(req_ext, timeout=timeout_s) as resp_ext:
                        ext_data = json.loads(resp_ext.read().decode("utf-8"))
                    pages = ((ext_data.get("query") or {}).get("pages")) or {}
                    for page in pages.values():
                        extract = str(page.get("extract") or "").strip()
                        if extract:
                            snippets.append(f"1. {top_title} (Wikipedia): {extract[:900]}")
                            break
                except Exception:
                    pass

            for idx, h in enumerate(hits[:max_results], start=len(snippets) + 1):
                title = str(h.get("title") or "").strip()
                raw_snip = _RE_HTML_TAGS.sub("", html.unescape(str(h.get("snippet") or ""))).strip()
                if title and raw_snip:
                    snippets.append(f"{idx}. {title}: {raw_snip}")
                if len(snippets) >= max_results:
                    break
        except Exception:
            continue
    return snippets


def web_search(query: str, max_results: int = 3, timeout_s: float = 8.0, mock: bool = False) -> ToolResult:
    """Recherche web : mock, Google Custom Search (si clés env), ddgs (avec retry), Wikipédia API, puis DDG Instant Answer."""
    # Retire les guillemets parasites souvent ajoutés par les petits LLM (qui font échouer ddgs).
    q = (query or "").strip().strip("\"'«»`").strip()
    if not q:
        return ToolResult(name="web_search", query=query, output="Empty query.", ok=False)
    if mock:
        return ToolResult(
            name="web_search",
            query=q,
            output=f"[Mock search result for '{q}'] Summary information retrieved for testing.",
            ok=True,
        )

    # 1. Google Custom Search JSON API si configuré (GOOGLE_CSE_API_KEY + GOOGLE_CSE_CX)
    g_key = os.environ.get("GOOGLE_CSE_API_KEY", "").strip()
    g_cx = os.environ.get("GOOGLE_CSE_CX", "").strip()
    if g_key and g_cx:
        try:
            url = (
                "https://www.googleapis.com/customsearch/v1?"
                + urllib.parse.urlencode(
                    {"key": g_key, "cx": g_cx, "q": q, "num": max(1, min(max_results, 10))}
                )
            )
            req = urllib.request.Request(url, headers={"User-Agent": "DeepAtomize-OpenVoice/1.3"})
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            items = data.get("items") or []
            if items:
                lines = []
                for idx, item in enumerate(items[:max_results], start=1):
                    title = (item.get("title") or "").strip()
                    snippet = (item.get("snippet") or "").strip()
                    lines.append(f"{idx}. {title}: {snippet}")
                return ToolResult(name="web_search", query=q, output="\n".join(lines), ok=True)
        except Exception:
            pass

    # 2. Option ddgs / duckduckgo_search (vrais résultats web, avec 1 retry en cas d'échec transitoire)
    for attempt in range(2):
        for mod_name in ("ddgs", "duckduckgo_search"):
            try:
                mod = __import__(mod_name)
                ddgs_cls = getattr(mod, "DDGS", None)
                if ddgs_cls is None:
                    continue
                with ddgs_cls() as ddgs:
                    hits = list(ddgs.text(q, max_results=max_results))
                if hits:
                    lines = []
                    for idx, h in enumerate(hits, start=1):
                        title = _RE_HTML_TAGS.sub("", html.unescape(str(h.get("title") or ""))).strip()
                        body = _RE_HTML_TAGS.sub("", html.unescape(str(h.get("body") or ""))).strip()[:550]
                        lines.append(f"{idx}. {title}: {body}")
                    return ToolResult(name="web_search", query=q, output="\n".join(lines), ok=True)
            except Exception:
                continue
        if attempt == 0:
            time.sleep(0.25)

    # 3. Fallback fiable Wikipédia API (en + fr) — idéal sur IP cloud (présidents, pays, entités, biographies)
    wiki_hits = _wikipedia_search(q, max_results=max_results, timeout_s=min(timeout_s, 6.0))
    if wiki_hits:
        return ToolResult(name="web_search", query=q, output="\n".join(wiki_hits), ok=True)

    # 4. Fallback HTTP léger sans dépendance externe (DuckDuckGo Instant Answer JSON)
    try:
        url = (
            "https://api.duckduckgo.com/?q="
            + urllib.parse.quote_plus(q)
            + "&format=json&no_html=1&skip_disambig=1"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "DeepAtomize-OpenVoice/1.3"})
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        snippets: list[str] = []
        abstract = (data.get("AbstractText") or "").strip()
        if abstract:
            snippets.append(abstract)
        for topic in data.get("RelatedTopics") or []:
            if isinstance(topic, dict) and topic.get("Text"):
                snippets.append(str(topic["Text"]).strip())
            if len(snippets) >= max_results:
                break
        if snippets:
            return ToolResult(name="web_search", query=q, output="\n".join(snippets), ok=True)
        return ToolResult(name="web_search", query=q, output="No instant web results found.", ok=False)
    except Exception as exc:
        return ToolResult(name="web_search", query=q, output=f"Web search unavailable: {exc}", ok=False)


_RE_INLINE_MATH = re.compile(
    r"("
    r"(?:\(\s*)*-?\d+(?:[.,]\d+)?(?:\s*\))*"
    r"(?:\s*(?:\*\*|//|[+\-*/^%×÷−])\s*(?:\(\s*)*-?\d+(?:[.,]\d+)?(?:\s*\))*)+"
    r")"
)
_RE_INLINE_FUNC = re.compile(
    r"(\b(?:sqrt|abs|round|log|log10|sin|cos|tan|ceil|floor)\s*\(\s*-?\d+(?:[.,]\d+)?(?:\s*(?:\*\*|//|[+\-*/^%×÷−])\s*-?\d+(?:[.,]\d+)?)*\s*\))",
    flags=re.IGNORECASE,
)
_RE_LIVE_INFO = re.compile(
    r"\b(latest|news|current|currently|recent|recently|price|weather|score|standings|update|right\s+now|"
    r"next\s+match|next\s+game|fixtures?|schedule|play\s+tomorrow|playing\s+tomorrow|play\s+next|playing\s+next|"
    r"prochain\s+match|calendrier|actuellement|actualité|actualités|prix|météo|récent|récente|sango|ntalo|2025|2026|2027)\b",
    flags=re.IGNORECASE,
)
_RE_TEMPORAL_WORD = re.compile(
    r"\b(today|tonight|yesterday|tomorrow|this\s+week|next\s+week|"
    r"aujourd'hui|demain|ce\s+soir|hier|cette\s+semaine|semaine\s+prochaine|lelo|lobi)\b",
    flags=re.IGNORECASE,
)
_RE_LIVE_CONTEXT = re.compile(
    r"\b(news|weather|forecast|temperature|price|rate|score|match|matches|game|games|"
    r"play|plays|playing|played|fixture|fixtures|schedule|versus|vs|against|opponent|win|won|beat|result|results|"
    r"election|market|stock|happening|event|headline|breaking|"
    r"météo|prix|taux|élection|actualité|joue|jouent|jouer|rencontre|calendrier|adversaire|gagné|gagner|résultat|résultats|"
    r"sango|ntalo|masano)\b",
    flags=re.IGNORECASE,
)
_RE_SELF_OR_GENERIC_WHO = re.compile(
    r"^\s*(?:(?:bonjour|bonsoir|salut|hello|hi|hey|mbote)[\s,!.:;]+)?"
    r"(?:"
    r"who\s+are\s+you|who\s+is\s+(?:it|this|that|there)|who['’]s\s+(?:it|this|that|there)|"
    r"what\s+are\s+you|what['’]s\s+your\s+name|what\s+is\s+your\s+name|"
    r"who\s+(?:made|created|built)\s+you|"
    r"qui\s+es[\s-]tu|qui\s+[eê]tes[\s-]vous|qui\s+est[\s-]ce|c['’]est\s+qui|"
    r"tu\s+es\s+qui|vous\s+[eê]tes\s+qui|qu['’]es[\s-]tu|quel\s+est\s+ton\s+nom|"
    r"comment\s+t['’]appelles[\s-]tu|"
    r"(?:yo\s+)?oza(?:li)?\s+nani|nani\s+aza(?:li)?\s+(?:yo|awa|wana)|kombo\s+na\s+yo\s+(?:ezali\s+|eza\s+)?nani"
    r")\b",
    flags=re.IGNORECASE,
)
_RE_ENTITY_LOOKUP = re.compile(
    r"(?:^\s*|[?!.:;,]\s*|\b(?:know|tell\s+me|sais|dis-moi)\s+)"
    r"(?:who\s+is|who's|who\s+was|who\s+are|qui\s+est|qui\s+était|qui\s+sont)\b"
    r"|\b(?:nani\s+azali|nani\s+aza|banani\s+bazali|biography\s+of|biographie\s+de|"
    r"when\s+(?:was|were)\s+\w+\s+born|where\s+(?:was|were)\s+\w+\s+born|"
    r"date\s+of\s+birth|date\s+de\s+naissance|how\s+old\s+(?:is|was)\s+(?:he|she|they)|"
    r"quel\s+âge\s+a\b|né\s+en|née\s+en)\b",
    flags=re.IGNORECASE,
)
_RE_CHANGEABLE_FACT = re.compile(
    r"\b(president|président|prime\s+minister|premier\s+ministre|minister|ministre|mayor|maire|"
    r"governor|gouverneur|ceo|pdg|champion|election|élection|exchange\s+rate|taux\s+de\s+change|"
    r"inflation|population|mokonzi\s+ya\s+mboka)\b",
    flags=re.IGNORECASE,
)
_RE_CALC_HINT = re.compile(
    r"\b(calculate|compute|percent|percentage|sum|multiply|divide|minus|plus|square root|"
    r"calcul|calcule|pourcent|pourcentage|somme|multiplie|divise|racine)\b"
    r"|\b(?:add|subtract|times)\s+-?\d",
    flags=re.IGNORECASE,
)
_RE_TIME_HINT = re.compile(
    r"\b(what\s+time|current\s+time|date\s+today|what\s+date|what\s+day|"
    r"quelle\s+heure|quelle\s+date|quel\s+jour|date\s+d'aujourd'hui|ngonga\s+nini)\b",
    flags=re.IGNORECASE,
)


def extract_math_expression(text: str) -> str | None:
    src = text or ""
    m_fn = _RE_INLINE_FUNC.search(src)
    if m_fn:
        return m_fn.group(1).strip()
    m = _RE_INLINE_MATH.search(src)
    if not m:
        return None
    expr = m.group(1).strip()
    # Équilibre d'éventuelles parenthèses parasites en bordure
    while expr.startswith("(") and expr.count("(") > expr.count(")"):
        expr = expr[1:].strip()
    while expr.endswith(")") and expr.count(")") > expr.count("("):
        expr = expr[:-1].strip()
    return expr or None


def route_question(
    text: str,
    *,
    enable_web_search: bool = True,
    intranet_only: bool = False,
) -> dict[str, Any]:
    """Routeur rapide (0 ms) : fast_qa pour le quotidien intemporel, react_web pour entités/actualité/faits changeants."""
    t = (text or "").strip()
    math_expr = extract_math_expression(t)
    needs_calc = bool(math_expr) or bool(_RE_CALC_HINT.search(t))
    is_live = bool(_RE_LIVE_INFO.search(t)) or (
        bool(_RE_TEMPORAL_WORD.search(t)) and bool(_RE_LIVE_CONTEXT.search(t))
    )
    is_self_or_generic = bool(_RE_SELF_OR_GENERIC_WHO.search(t))
    is_entity = False if is_self_or_generic else bool(_RE_ENTITY_LOOKUP.search(t))
    is_changeable = bool(_RE_CHANGEABLE_FACT.search(t))
    needs_web = is_live or is_entity or is_changeable
    needs_time = bool(_RE_TIME_HINT.search(t))
    web_allowed = bool(enable_web_search) and not bool(intranet_only)

    if needs_web and web_allowed:
        route = "react_web"
    elif needs_calc and math_expr:
        route = "fast_calc"
    elif needs_calc:
        route = "react_calc"
    elif needs_time:
        route = "fast_time"
    else:
        route = "fast_qa"

    return {
        "route": route,
        "needs_web": needs_web,
        "is_entity_lookup": is_entity,
        "is_changeable_fact": is_changeable,
        "needs_calc": needs_calc,
        "needs_time": needs_time,
        "math_expr": math_expr,
    }


_EN_MONTHS = (
    "", "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)


def _format_calendar_date(d: datetime.date) -> str:
    return f"{_EN_MONTHS[d.month]} {d.day} {d.year}"


_NATIVE_TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "web_search": {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the web for real-time or changeable facts: sports matches/fixtures/scores, "
                "weather, recent news, awards/prizes, prices, current officeholders, public figures, "
                "or specific organizations/events."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "Concise, self-contained search query without quotes. "
                            "Always use explicit calendar dates instead of relative words like 'today' or 'tomorrow'."
                        ),
                    }
                },
                "required": ["query"],
            },
        },
    },
    "calculator": {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": (
                "Evaluate any arithmetic or math expression accurately (e.g. '125 * 4 + 50', 'sqrt(144)'). "
                "Always use this instead of calculating mentally."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Pure math expression using numbers and operators (+, -, *, /, **, sqrt).",
                    }
                },
                "required": ["expression"],
            },
        },
    },
    "current_datetime": {
        "type": "function",
        "function": {
            "name": "current_datetime",
            "description": "Return the current date and time for a given timezone (default UTC).",
            "parameters": {
                "type": "object",
                "properties": {
                    "timezone": {
                        "type": "string",
                        "description": "IANA timezone such as 'UTC' or 'Africa/Kinshasa'.",
                    }
                },
                "required": [],
            },
        },
    },
}


def build_tool_schemas(allowed_tools: list[str]) -> list[dict[str, Any]]:
    """Retourne les schémas JSON standard (Ollama/OpenAI) filtrés strictement sur allowed_tools."""
    today = datetime.date.today()
    yesterday = today - datetime.timedelta(days=1)
    tomorrow = today + datetime.timedelta(days=1)
    yesterday_str = _format_calendar_date(yesterday)
    today_str = _format_calendar_date(today)
    tomorrow_str = _format_calendar_date(tomorrow)
    schemas: list[dict[str, Any]] = []
    for name in allowed_tools:
        if name not in _NATIVE_TOOL_SCHEMAS:
            continue
        if name == "web_search":
            base_fn = _NATIVE_TOOL_SCHEMAS["web_search"]["function"]
            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": base_fn["name"],
                        "description": base_fn["description"],
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "query": {
                                    "type": "string",
                                    "description": (
                                        "Concise keyword search query without quotes. "
                                        "Do NOT include the words 'today', 'tomorrow', or 'yesterday' — "
                                        f"replace 'yesterday' with '{yesterday_str}', 'today' with '{today_str}', "
                                        f"and 'tomorrow' with '{tomorrow_str}' (e.g. 'Premier League results {yesterday_str}')."
                                    ),
                                }
                            },
                            "required": ["query"],
                        },
                    },
                }
            )
        else:
            schemas.append(_NATIVE_TOOL_SCHEMAS[name])
    return schemas
