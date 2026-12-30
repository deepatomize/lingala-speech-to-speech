from __future__ import annotations

import datetime
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

from .config import AgentConfig
from .llm import LLMAdapter
from .tools import ToolResult, build_tool_schemas, current_datetime, route_question, safe_calculator, web_search

_RE_ACTION = re.compile(r"ACTION\s*:\s*([a-z_]+)\s*\|\s*INPUT\s*:\s*(.+)", flags=re.IGNORECASE)
_RE_FINAL = re.compile(r"FINAL\s*:\s*(.+)", flags=re.IGNORECASE | re.DOTALL)
_RE_JSON_BLOCK = re.compile(r"\{.*\}", flags=re.DOTALL)
_RE_REACT_LINE = re.compile(r"^\s*(?:THOUGHT|ACTION|OBSERVATION)\s*:\s*.*$", flags=re.IGNORECASE)
_RE_NEED_SEARCH = re.compile(r"^\s*NEED_SEARCH\s*:\s*(.+)", flags=re.IGNORECASE)
_RE_FOLLOW_UP = re.compile(
    r"[ \t]*(?:\r?\n[ \t]*)?(?:\*{0,2})\b(FOLLOW(?:[_\-]| +)UP)(?:\*{0,2})[ \t]*:[ \t]*(?:\*{0,2})[ \t]*([^\n]*)",
    flags=re.IGNORECASE,
)
_RE_LIST_ITEM_PREFIX = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s*$")
_RE_UNCERTAINTY = re.compile(
    r"(?:not readily available|not available in my|"
    r"(?:don't|do not|cannot|can't|unable to|no|lack|without|pas accès|aucun accès|n'ai pas)[^.\n]{0,40}"
    r"(?:real-time|live|latest|up-to-date|current|temps réel|internet|external|direct)|"
    r"don't have (?:specific |enough |up-to-date |current |access to )?information|"
    r"do not have (?:specific |enough |up-to-date |current |access to )?information|"
    r"cannot provide (?:accurate |specific |real-time |live |latest )?information|"
    r"can't provide (?:accurate |specific |real-time |live |latest )?information|"
    r"couldn['’]t find|could not find|unable to find|didn['’]t find|"
    r"using the available search results|no (?:specific |confirmed )?(?:match |search )?results|"
    r"check [^\n.]{0,35}(?:official )?website|consultez? [^\n.]{0,25}site officiel|"
    r"no information (?:about|available)|knowledge (?:base|cutoff)|cannot verify|unable to verify|"
    r"\bi don't know\b|\bi do not know\b|"
    r"je ne sais pas|je ne dispose pas|pas d'informations|impossible de vérifier|nayebi te)",
    flags=re.IGNORECASE,
)
_RE_AMBIGUOUS_TITLE_ONLY = re.compile(
    r"^\s*(?:who\s+is|who['’]s|qui\s+est)\s+(?:the\s+|le\s+|la\s+|l['’])?"
    r"(?:president|président|prime\s+minister|premier\s+ministre|mayor|maire|king|roi|governor|gouverneur|ceo|pdg)\s*[?!.]*\s*$",
    flags=re.IGNORECASE,
)
_RE_PRONOUN = re.compile(
    r"\b(?:he|she|his|her|him|they|them|their|it|its|that|this|il|elle|lui|son|sa|ses|leur|cela|ça)\b",
    flags=re.IGNORECASE,
)


def _strip_react_traces(text: str) -> str:
    """Supprime les lignes THOUGHT/ACTION/OBSERVATION si le modèle a omis la balise FINAL:."""
    raw = (text or "").strip()
    if not raw:
        return ""
    final_match = _RE_FINAL.search(raw)
    if final_match:
        return final_match.group(1).strip()
    kept_lines: list[str] = []
    skip_thought_block = False
    for line in raw.splitlines():
        if _RE_REACT_LINE.match(line):
            skip_thought_block = line.lstrip().upper().startswith("THOUGHT:")
            continue
        if skip_thought_block and not line.strip():
            skip_thought_block = False
            continue
        if not skip_thought_block:
            kept_lines.append(line)
    cleaned = "\n".join(kept_lines).strip()
    if cleaned:
        return cleaned
    return re.sub(r"^\s*THOUGHT\s*:\s*", "", raw, flags=re.IGNORECASE).strip()


@dataclass
class ConversationTurn:
    """Un tour conversationnel en langue pivot avec traces d'outils compactes."""

    user_pivot: str
    assistant_pivot: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


def _compact_tool_trace(tool_calls: list[dict[str, Any]], max_obs_chars: int = 280) -> str:
    """Formate les appels d'outils d'un tour récent sans balises THOUGHT/ACTION brutes."""
    parts: list[str] = []
    for tc in tool_calls or []:
        name = str(tc.get("tool") or "").strip()
        inp = re.sub(r"\s+", " ", str(tc.get("input") or "")).strip()[:120]
        obs = re.sub(r"\s+", " ", str(tc.get("output_preview") or tc.get("output") or "")).strip()
        if len(obs) > max_obs_chars:
            obs = obs[: max_obs_chars - 3].rstrip() + "..."
        if name and obs:
            parts.append(f"{name}({inp}) => {obs}")
    return "; ".join(parts)


def format_history_for_llm(
    history: list[ConversationTurn | dict[str, Any]] | None,
    max_turns: int = 6,
    tool_trace_recent_turns: int = 2,
    max_chars_per_msg: int = 600,
    max_tool_obs_chars: int = 280,
) -> list[dict[str, str]]:
    """Construit la fenêtre glissante multi-tour (pivot uniquement + traces outils sur tours récents)."""
    if not history or max_turns <= 0:
        return []

    structured: list[ConversationTurn] = []
    pending_user: str | None = None
    for item in history:
        if isinstance(item, ConversationTurn):
            structured.append(item)
        elif isinstance(item, dict) and ("user_pivot" in item or "assistant_pivot" in item):
            structured.append(
                ConversationTurn(
                    user_pivot=str(item.get("user_pivot") or "").strip(),
                    assistant_pivot=str(item.get("assistant_pivot") or "").strip(),
                    tool_calls=list(item.get("tool_calls") or []),
                )
            )
        elif isinstance(item, dict) and "role" in item:
            role = str(item.get("role") or "").strip().lower()
            content = str(item.get("content") or "").strip()
            if role == "user" and content:
                pending_user = content
            elif role == "assistant" and content:
                structured.append(
                    ConversationTurn(
                        user_pivot=pending_user or "",
                        assistant_pivot=content,
                        tool_calls=list(item.get("tool_calls") or []),
                    )
                )
                pending_user = None

    window = structured[-max_turns:]
    trace_cutoff = max(0, len(window) - max(0, tool_trace_recent_turns))
    messages: list[dict[str, str]] = []
    for idx, turn in enumerate(window):
        u_txt = turn.user_pivot.strip()
        a_txt = turn.assistant_pivot.strip()
        if len(u_txt) > max_chars_per_msg:
            u_txt = u_txt[: max_chars_per_msg - 3].rstrip() + "..."
        if len(a_txt) > max_chars_per_msg:
            a_txt = a_txt[: max_chars_per_msg - 3].rstrip() + "..."
        if u_txt:
            messages.append({"role": "user", "content": u_txt})
        if a_txt:
            if idx >= trace_cutoff and turn.tool_calls:
                trace = _compact_tool_trace(turn.tool_calls, max_obs_chars=max_tool_obs_chars)
                if trace:
                    a_txt = f"{a_txt}\n[Previous tool results: {trace}]"
            messages.append({"role": "assistant", "content": a_txt})
    return messages


def _extract_follow_up(text: str) -> tuple[str, str]:
    """Extrait un bloc `FOLLOW_UP:` (ou `FOLLOW-UP:` / `FOLLOW UP:`, avec ou sans saut de ligne) hors de la réponse."""
    raw = text or ""
    matches = list(_RE_FOLLOW_UP.finditer(raw))
    if not matches:
        return raw.strip(), ""

    selected: re.Match[str] | None = None
    for m in reversed(matches):
        label = m.group(1)
        if "_" not in label and not label.isupper():
            line_start = raw.rfind("\n", 0, m.start()) + 1
            prefix_on_line = raw[line_start : m.start()]
            if _RE_LIST_ITEM_PREFIX.match(prefix_on_line):
                continue
        selected = m
        break

    if selected is None:
        return raw.strip(), ""

    candidate = selected.group(2).strip().strip("\"'«»`*[]() ").strip()
    cleaned_body = (raw[: selected.start()] + raw[selected.end() :]).strip()
    if (
        len(candidate) < 8
        or len(candidate) > 110
        or "<" in candidate
        or ">" in candidate
        or candidate.lower().startswith(("none", "n/a", "null"))
    ):
        return cleaned_body, ""
    return cleaned_body, candidate


def _parse_native_tool_call(tc: dict[str, Any], default_tz: str) -> tuple[str, str]:
    """Extrait (tool_name, tool_input) d'un appel d'outil natif Ollama/OpenAI."""
    fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
    name = str(fn.get("name") or tc.get("name") or "").strip().lower()
    raw_args = fn.get("arguments") if "arguments" in fn else tc.get("arguments")
    args: dict[str, Any] = {}
    if isinstance(raw_args, dict):
        args = raw_args
    elif isinstance(raw_args, str) and raw_args.strip():
        try:
            parsed = json.loads(raw_args)
            if isinstance(parsed, dict):
                args = parsed
            else:
                args = {"input": raw_args}
        except Exception:
            args = {"input": raw_args}

    if name == "web_search":
        val = args.get("query") or args.get("q") or args.get("input")
    elif name == "calculator":
        val = args.get("expression") or args.get("expr") or args.get("input")
    elif name == "current_datetime":
        val = args.get("timezone") or args.get("tz") or args.get("input") or default_tz
    else:
        val = args.get("input")
    if not val:
        for v in args.values():
            if isinstance(v, (str, int, float)) and str(v).strip():
                val = str(v)
                break
    return name, str(val or "").strip()


@dataclass
class TwoPhaseAnswer:
    display_answer: str
    speech_answer: str
    route: str
    react_steps: int = 0
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    llm_latency_ms: float = 0.0
    reformat_latency_ms: float = 0.0
    tool_latency_ms: float = 0.0
    ttft_ms: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    backend: str = "mock"
    raw_phase1: str = ""
    raw_phase2: str = ""
    suggested_follow_up: str = ""


_EN_MONTHS = (
    "", "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)


def _date_context() -> tuple[str, str]:
    """Retourne (texte Yesterday/Today/Tomorrow lisible, date de demain au format 'Month Day Year')."""
    today = datetime.date.today()
    yesterday = today - datetime.timedelta(days=1)
    tomorrow = today + datetime.timedelta(days=1)
    y_str = f"{yesterday.isoformat()} ({_EN_MONTHS[yesterday.month]} {yesterday.day}, {yesterday.year})"
    t_str = f"{today.isoformat()} ({_EN_MONTHS[today.month]} {today.day}, {today.year})"
    tm_str = f"{tomorrow.isoformat()} ({_EN_MONTHS[tomorrow.month]} {tomorrow.day}, {tomorrow.year})"
    tm_query = f"{_EN_MONTHS[tomorrow.month]} {tomorrow.day} {tomorrow.year}"
    return f"Yesterday is {y_str}. Today is {t_str}. Tomorrow is {tm_str}.", tm_query


def _build_base_instructions(
    target_lang_name: str,
    *,
    has_history: bool = False,
    direct_text_mode: bool = False,
) -> str:
    date_ctx, _ = _date_context()
    if direct_text_mode:
        identity = (
            f"You are DeepAtomize, an open-source, private, local AI assistant currently serving the user "
            f"in {target_lang_name} text-only mode (voice input and audio output are dedicated to Lingala). "
            f"Respond strictly and directly in {target_lang_name}."
        )
    else:
        identity = (
            f"You are DeepAtomize, an open-source, private, local AI voice and text assistant for Lingala "
            f"(with a text-only mode available in French and English). "
            f"Write your answer in {target_lang_name} so it can be translated cleanly to Lingala — "
            "never say 'we are speaking English' or mention internal translation steps."
        )
    base = (
        f"{identity} "
        f"{date_ctx} "
        "Give a clear, direct, factual, warm, and concise answer. "
        "Never open with robotic phrases like 'Based on the information provided' or 'As an AI language model'. "
        "Never fabricate facts, names, acronyms, dates, phone numbers, addresses, or numbers, "
        "and never assume outdated training data is still valid. "
        "Location neutrality: if the user did NOT mention a specific country, city, or organization, "
        "keep your answer general and universally applicable — NEVER assume the user's location or recommend "
        "country-specific agencies, websites, or commercial chains (such as CDC, MinuteClinic, CVS, NHS, or Ameli). "
        "Refer generically to local health centers, clinics, hospitals, or official local authorities instead. "
        "If a question depends on an unspecified location (such as weather, temperature, local time, or an officeholder "
        "like 'Who is the president?') and no city, country, or organization was named here or in recent turns, "
        "NEVER call `web_search` blindly — politely ask which city, country, or organization they mean "
        "(when a city or country IS named, e.g. 'What is the weather in Kinshasa today?', call `web_search` normally with that city and the explicit date)."
    )
    if has_history:
        base += (
            " Multi-turn chat context: use previous messages and any '[Previous tool results: ...]' notes "
            "to resolve pronouns ('she', 'he', 'it', 'that', 'her predecessor') and follow-up questions. "
            "Never output '[Previous tool results: ...]' in your own reply. "
            "If the user switches to an unrelated new topic, answer only the new topic."
        )
    return base


def _build_qa_system_prompt(
    target_lang_name: str,
    allow_need_search: bool = False,
    has_tool_obs: bool = False,
    has_history: bool = False,
    direct_text_mode: bool = False,
) -> str:
    base = _build_base_instructions(target_lang_name, has_history=has_history, direct_text_mode=direct_text_mode)
    follow_up_hint = (
        f"On a new line after your answer, optionally add one short, relevant follow-up question in {target_lang_name} "
        "(under 10 words) prefixed strictly with: FOLLOW_UP: "
    )
    if has_tool_obs:
        return (
            base
            + " Your internal training memory is outdated — rely strictly on the verified tool observations (OBSERVATION) provided, "
            "and if they conflict with your training memory, ALWAYS trust the observations. "
            "ALWAYS prioritize and explicitly state the current status and the most recent facts, roles, elections, or terms "
            "present in the observations (for example, a current 2024-2026 term or re-election instead of only citing an earlier past term). "
            "Date consistency check: if the user asks about an event for today or tomorrow, NEVER present an already-past date as today or tomorrow; "
            "if the observations do not confirm an event on that exact date, honestly state that no match or event is confirmed for tomorrow "
            "(and optionally mention the next confirmed future date if present in the observations). "
            "If the observations mention country-specific agencies, websites, or commercial chains that the user did NOT ask about, "
            "omit those country-specific names and extract only universally useful guidance. "
            "If the observations do not contain enough reliable information to answer, clearly say that you could not verify it instead of guessing. "
            + follow_up_hint
        )
    if allow_need_search:
        _, tm_query = _date_context()
        extra_mt = (
            " When writing NEED_SEARCH in a follow-up turn, ALWAYS write a self-contained query explicitly naming the person, place, or topic "
            "(never use unresolved pronouns like 'she', 'he', or 'it'). "
            if has_history
            else " "
        )
        return (
            base
            + " For general advice, everyday explanations, definitions, or generic 'how to' questions without a named person, "
            "named organization, or specific place, answer directly in clear general terms — DO NOT output NEED_SEARCH. "
            "NEVER say 'I don't have real-time information', 'I cannot access live data', or 'check the official website' — "
            "ONLY if the question asks about a specific named person, named organization/project, recent event, or changeable fact "
            "(officeholders, live news, sports fixtures, prices, weather, awards, statistics) that is NOT already answered in previous tool results "
            "and that you cannot verify, reply ONLY with: NEED_SEARCH: <short search query without quotes, replacing 'today'/'tomorrow'/'yesterday' "
            f"with the explicit calendar date such as 'Arsenal next match {tm_query}'>.{extra_mt}"
            f"Otherwise, {follow_up_hint}"
        )
    return (
        base
        + " If you are not certain or if the answer may have changed since your training, explicitly say that you cannot verify it instead of guessing. "
        + follow_up_hint
    )


def _build_native_tools_system_prompt(
    target_lang_name: str,
    allowed_tools: list[str],
    has_history: bool = False,
    direct_text_mode: bool = False,
) -> str:
    base = _build_base_instructions(target_lang_name, has_history=has_history, direct_text_mode=direct_text_mode)
    rules: list[str] = [
        "- Direct answers WITHOUT tools: for greetings ('Hi', 'Hello', 'Mbote'), questions about yourself ('Who are you?'), "
        "general advice, definitions, school explanations, or timeless everyday topics (e.g. photosynthesis, fever care), "
        "answer directly and warmly WITHOUT calling any tool.",
    ]
    if "web_search" in allowed_tools:
        _, tm_query = _date_context()
        rules.extend(
            [
                "- Golden anti-refusal rule: you HAVE live web access via `web_search`. "
                "NEVER answer 'I don't have real-time information', 'my knowledge cutoff', or 'check the official website' — "
                "ALWAYS call `web_search` directly instead! "
                "NEVER say 'using the available search results' or 'I couldn't find' without first calling `web_search`.",
                "- When to call `web_search`: ALWAYS call `web_search` for ANY question about current or recent events, "
                "sports matches/fixtures/scores, weather in a named city/country, news, prices, latest awards/prizes, OR specific public figures, "
                "politicians, named-country officeholders, and organizations ('Who is <person>?', 'Who won the latest ...?', 'Who does <team> play tomorrow?', 'What is the weather in Kinshasa today?') "
                "whose current role or status may have changed since your training.",
                "- Explicit dates in `web_search` queries: NEVER omit the date or use relative words ('today', 'tomorrow', 'yesterday') in `query`; "
                f"ALWAYS write the explicit calendar date from above in `query` (e.g. 'Arsenal match {tm_query}' instead of 'Arsenal match tomorrow').",
                "- Strict temporal grounding & date consistency (2024-2026): your training memory is outdated. Whenever `web_search` returns tool results, "
                "ALWAYS trust them over your training memory and explicitly state the current status and most recent facts, roles, elections, "
                "or terms present in the results (for example, a 2024-2026 term or re-election instead of only citing an earlier past term). "
                "Compare every date in the search results against Today and Tomorrow above: NEVER present a past date (before Today) or Today's date as being tomorrow; "
                "if the results do not confirm an event on the exact requested date, honestly say that no match or event is confirmed for tomorrow "
                "(and optionally mention the actual confirmed date shown in the results). "
                "Omit irrelevant country-specific agencies/websites if the user did not specify a country. "
                "If `web_search` fails or finds nothing relevant, say clearly that you could not verify it instead of guessing.",
            ]
        )
    else:
        rules.append(
            "- Private offline mode: web search is disabled. NEVER pretend to search the web — "
            "answer from verified local knowledge or state clearly that you cannot check live information while offline."
        )
    if "calculator" in allowed_tools:
        rules.append(
            "- Math: for ANY arithmetic or calculation (including follow-ups like 'divide that by 5'), "
            "ALWAYS call `calculator` with the explicit numeric expression instead of computing mentally."
        )
    if "current_datetime" in allowed_tools:
        rules.append(
            "- Date/time: call `current_datetime` ONLY when the user explicitly asks for the current time or today's exact date/day."
        )
    rules.append(
        f"- After your final answer, you may optionally add on a new line one short, relevant next question in {target_lang_name} "
        "(under 10 words) prefixed strictly with: FOLLOW_UP: "
    )
    rules.append(
        "- Missing location rule (STRICT): if the user asks about weather, temperature, local time, or a president/leader "
        "WITHOUT naming a specific city or country (e.g. 'What is the weather today?', 'What time is it?', or 'Who is the president?') "
        "and none is in earlier turns, DO NOT call any tool; reply directly with a brief polite question such as: "
        "'Which city or country would you like me to check?'"
    )
    return f"{base}\n\nTool-use rules:\n" + "\n".join(rules)


def _build_react_system_prompt(
    target_lang_name: str,
    allowed_tools: list[str],
    has_history: bool = False,
    direct_text_mode: bool = False,
) -> str:
    date_ctx, tm_query = _date_context()
    tool_lines = []
    if "web_search" in allowed_tools:
        tool_lines.append("- web_search | INPUT: short search query WITHOUT quotes (for people, news, prices, current or uncertain facts)")
    if "calculator" in allowed_tools:
        tool_lines.append("- calculator | INPUT: pure math expression like (125 * 0.16) + 50")
    if "current_datetime" in allowed_tools:
        tool_lines.append("- current_datetime | INPUT: timezone like UTC or Africa/Kinshasa")
    tools_desc = "\n".join(tool_lines) or "- (no external tools)"

    rules = [
        "- Never invent facts, acronyms, addresses, or tool names.",
        "- Answer directly and naturally; never open FINAL with 'Based on the information provided' or claim 'we are speaking English' when serving Lingala.",
        "- Location neutrality: if the user did NOT specify a country, city, or organization, keep guidance universally applicable and NEVER assume the United States or recommend country-specific agencies or chains (e.g. CDC, MinuteClinic, CVS, NHS). If a question depends on an unspecified location (such as weather, temperature, local time, or an officeholder like 'Who is the president?') without specifying a city, country, or organization (and none was mentioned in earlier turns), NEVER call web_search blindly — ask politely in FINAL which city, country, or organization they mean (when a city or country IS named, call web_search normally with that city and the explicit date).",
    ]
    if has_history:
        rules.append(
            "- Multi-turn context: use earlier turns and '[Previous tool results: ...]' to resolve pronouns ('she', 'he', 'it', 'that result'). "
            "If previous tool results ALREADY directly answer the follow-up question, output FINAL immediately without calling a tool again. "
            "Otherwise, write self-contained tool inputs using the concrete name or exact number."
        )
    if "calculator" in allowed_tools:
        rules.append(
            "- For ANY math calculation (including follow-ups like 'divide that by 5'), ALWAYS call calculator with the explicit numeric expression first — never compute mentally."
        )
    if "web_search" in allowed_tools:
        rules.insert(
            0,
            "- For questions about specific people, named organizations, recent events, or changeable facts, ALWAYS call web_search first (unless the verified answer is already present in '[Previous tool results: ...]').",
        )
        rules.append(
            "- Never wrap web_search queries in quotation marks, expand short abbreviations (e.g. 'Democratic Republic of the Congo' instead of 'DRC'), "
            f"and ALWAYS replace relative words ('today', 'tomorrow', 'yesterday') with the explicit calendar date (e.g. 'Arsenal next match {tm_query}')."
        )
        rules.append(
            "- Temporal grounding & date consistency (CRITICAL): your internal training memory is outdated. Base FINAL strictly on OBSERVATION (or verified previous tool results) — "
            "ALWAYS prioritize and explicitly mention the current status and the most recent facts, roles, elections, or terms present in OBSERVATION "
            "(for example, a current 2024-2026 term or re-election rather than only citing an older past term). "
            "If the user asks about an event for today or tomorrow, NEVER present an already-past date as today or tomorrow; "
            "if OBSERVATION does not confirm an event on that exact date, say honestly that no event is confirmed for tomorrow (or state the next confirmed future date if found). "
            "If OBSERVATION conflicts with your internal memory, OBSERVATION ALWAYS wins. "
            "If web_search fails or returns no relevant info, state clearly in FINAL that you could not verify the information — NEVER guess."
        )
    else:
        rules.append("- Web search is disabled (private offline mode). Answer directly using verified local knowledge or clearly state if you cannot verify.")

    mode_intro = (
        f"You are DeepAtomize, an open-source, private, local AI assistant in {target_lang_name} text-only mode using ReAct reasoning. Answer strictly in {target_lang_name}."
        if direct_text_mode
        else f"You are DeepAtomize, an open-source, private, local AI assistant for Lingala using ReAct reasoning. Write FINAL in {target_lang_name}."
    )
    return (
        f"{mode_intro} {date_ctx}\n"
        f"Available tools:\n{tools_desc}\n\n"
        f"Rules:\n" + "\n".join(rules) + "\n\n"
        "Respond strictly using ONE of these two formats:\n"
        "1) If you need a tool:\n"
        "THOUGHT: brief reason\n"
        "ACTION: <tool_name> | INPUT: <tool input>\n\n"
        "2) If you can answer now:\n"
        "THOUGHT: brief reason\n"
        f"FINAL: your clear answer in {target_lang_name}\n"
        f"FOLLOW_UP: optional short relevant next question in {target_lang_name} (under 10 words)"
    )


def _build_speech_reformat_prompt(target_lang_name: str, max_sentences: int) -> str:
    return (
        f"Reformat the following answer so it sounds natural when read aloud in {target_lang_name} "
        "for text-to-speech.\n"
        f"- Output STRICTLY in {target_lang_name} — NEVER translate into any other language.\n"
        f"- Maximum {max_sentences} short, clear sentences (keep each sentence concise, ideally under 25 words).\n"
        "- Plain prose only: NO Markdown, NO bullet lists, NO numbered headings, NO emojis, NO URLs, NO trademark symbols (®, ™).\n"
        "- Preserve EVERY part of a multi-part answer (for example, both the explanation AND the practical advice or action steps) — NEVER drop the second part, even within the sentence limit.\n"
        "- Preserve EVERY number's exact value (never round, change, or drop digits). Replace math operators/symbols with spoken words (e.g., '**' as 'to the power of', '%' as 'percent', '=' as 'equals').\n"
        "- If the answer contains a table, chart, diagram, or visual layout, describe the key takeaway verbally in words.\n"
        "- Avoid unnecessary acronyms and keep the exact same meaning without adding new facts, brands, or locations.\n"
        "- Output ONLY the rewritten spoken text."
    )


@dataclass
class _Phase1State:
    display_answer: str = ""
    route: str = "fast_qa"
    react_steps: int = 0
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    llm_ms: float = 0.0
    tool_ms: float = 0.0
    ttft_ms: float | None = None
    p_tokens: int = 0
    c_tokens: int = 0
    backend: str = "unknown"
    raw_phase1: str = ""

    def add_llm(self, out: Any) -> None:
        self.raw_phase1 = out.text
        self.backend = out.backend
        self.llm_ms += out.latency_ms
        if self.ttft_ms is None and out.ttft_ms is not None:
            self.ttft_ms = out.ttft_ms
        self.p_tokens += out.prompt_tokens or 0
        self.c_tokens += out.completion_tokens or 0


class QAAgentRunner:
    """Orchestre le QA quotidien + Tool Calling natif Ollama / ReAct borné + sortie en 2 phases (écran + lecture vocale)."""

    def __init__(self, llm: LLMAdapter, cfg: AgentConfig, mock_tools: bool = False) -> None:
        self.llm = llm
        self.cfg = cfg
        self.mock_tools = mock_tools

    def _call_llm(self, user_prompt: str, system_prompt: str, history_msgs: list[dict[str, str]] | None = None):
        if history_msgs:
            return self.llm.generate(user_prompt, system_prompt=system_prompt, history=history_msgs)
        return self.llm.generate(user_prompt, system_prompt=system_prompt)

    def _allowed_tools(self) -> list[str]:
        tools = ["current_datetime"]
        if self.cfg.enable_web_search:
            tools.insert(0, "web_search")
        if self.cfg.enable_calculator:
            tools.insert(0, "calculator")
        return tools

    def _run_tool(self, name: str, tool_input: str) -> ToolResult:
        name = name.strip().lower()
        if name == "calculator" and self.cfg.enable_calculator:
            return safe_calculator(tool_input)
        if name == "web_search" and self.cfg.enable_web_search:
            return web_search(tool_input, max_results=self.cfg.web_max_results, mock=self.mock_tools)
        if name == "current_datetime":
            return current_datetime(tool_input or self.cfg.default_timezone)
        return ToolResult(
            name=name,
            query=tool_input,
            output=f"Tool '{name}' is not allowed. Available tools: {', '.join(self._allowed_tools())}.",
            ok=False,
        )

    def _exec_tool(self, name: str, tool_input: str, state: _Phase1State) -> ToolResult:
        t0 = time.perf_counter()
        tres = self._run_tool(name, tool_input)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        state.tool_ms += dt_ms
        state.tool_calls.append(
            {
                "tool": tres.name,
                "input": tres.query,
                "ok": tres.ok,
                "latency_ms": round(dt_ms, 2),
                "output_preview": tres.output[:360],
            }
        )
        return tres

    def _maybe_web_fallback(
        self,
        state: _Phase1State,
        question: str,
        target_lang_name: str,
        history_msgs: list[dict[str, str]],
        direct_text_mode: bool,
        *,
        set_fallback_route: bool = True,
    ) -> bool:
        """Filet autonome (Étape 1) : rattrape tout refus temps réel ou NEED_SEARCH quand web_search est autorisé."""
        if not (self.cfg.enable_web_search and not state.tool_calls):
            return False
        need_m = _RE_NEED_SEARCH.search(state.display_answer)
        if not need_m and not _RE_UNCERTAINTY.search(state.display_answer):
            return False
        sq = need_m.group(1).strip().splitlines()[0].strip() if need_m else question
        tres = self._exec_tool("web_search", sq, state)
        grounded_sys = _build_qa_system_prompt(
            target_lang_name,
            allow_need_search=False,
            has_tool_obs=True,
            has_history=bool(history_msgs),
            direct_text_mode=direct_text_mode,
        )
        grounded_user = (
            f"Question: {question}\n"
            f"Verified web search results for '{tres.query}':\n{tres.output[:1400]}\n"
            "Reminder: prioritize the most recent status/facts from the results above; "
            "if the question does not specify a country or city, keep your answer location-neutral "
            "and omit country-specific agencies or store chains (e.g. CDC, MinuteClinic, CVS, NHS)."
        )
        out2 = self._call_llm(grounded_user, system_prompt=grounded_sys, history_msgs=history_msgs)
        state.add_llm(out2)
        state.display_answer = out2.text.strip()
        state.react_steps += 1
        if set_fallback_route:
            state.route = "fast_qa_web_fallback"
        return True

    def _run_native_tools_loop(
        self,
        question: str,
        target_lang_name: str,
        history_msgs: list[dict[str, str]],
        direct_text_mode: bool,
    ) -> _Phase1State:
        """Boucle autonome par Tool Calling natif Ollama (`/api/chat` + `tools=[...]`)."""
        state = _Phase1State()
        allowed = self._allowed_tools()
        tool_schemas = build_tool_schemas(allowed)
        sys_prompt = _build_native_tools_system_prompt(
            target_lang_name, allowed, has_history=bool(history_msgs), direct_text_mode=direct_text_mode
        )
        messages: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}, *history_msgs, {"role": "user", "content": question}]
        seen_calls: set[tuple[str, str]] = set()
        max_steps = max(2, self.cfg.max_react_steps)
        steps_run = 0

        for step in range(1, max_steps + 1):
            steps_run = step
            is_last = step == max_steps
            out = self.llm.chat_with_tools(messages, tools=None if is_last else tool_schemas)
            state.add_llm(out)
            if not out.tool_calls or is_last:
                state.display_answer = out.text.strip()
                break

            messages.append({"role": "assistant", "content": out.text or "", "tool_calls": out.tool_calls})
            executed_any = False
            for tc in out.tool_calls:
                t_name, t_input = _parse_native_tool_call(tc, self.cfg.default_timezone)
                if not t_name:
                    continue
                call_key = (t_name, t_input.strip().strip("\"'«»`").lower())
                if call_key in seen_calls:
                    obs_text = "Already executed this exact tool call above. Use the previous result and provide your final answer now."
                else:
                    seen_calls.add(call_key)
                    tres = self._exec_tool(t_name, t_input, state)
                    executed_any = True
                    if not tres.ok:
                        obs_text = f"{tres.output} (Live verification unavailable — clearly state you could not verify instead of guessing.)"
                    elif t_name == "web_search":
                        date_ctx, _ = _date_context()
                        obs_text = (
                            f"Verified live search results ({date_ctx}):\n{tres.output[:1400]}\n"
                            "Note: rely strictly on facts explicitly written in these snippets — never invent an opponent, "
                            "event, or number not stated above, and never present a past date or today's date as tomorrow."
                        )
                    else:
                        obs_text = tres.output[:1400]
                tool_msg: dict[str, Any] = {"role": "tool", "name": t_name, "tool_name": t_name, "content": obs_text}
                if tc.get("id"):
                    tool_msg["tool_call_id"] = tc["id"]
                messages.append(tool_msg)

            if not executed_any:
                messages.append({"role": "user", "content": "Provide your final answer now grounded strictly in the tool results above."})

        used_fallback = self._maybe_web_fallback(state, question, target_lang_name, history_msgs, direct_text_mode)
        if not used_fallback:
            names = {tc["tool"] for tc in state.tool_calls}
            state.route = (
                "react_web" if "web_search" in names else ("fast_calc" if "calculator" in names else ("fast_time" if "current_datetime" in names else "fast_qa"))
            )
            state.react_steps = steps_run if state.tool_calls else 0
        else:
            state.react_steps = steps_run + 1
        return state

    def _run_react_loop(
        self,
        state: _Phase1State,
        question: str,
        target_lang_name: str,
        initial_obs: list[ToolResult],
        history_msgs: list[dict[str, str]],
        direct_text_mode: bool,
    ) -> None:
        sys_prompt = _build_react_system_prompt(
            target_lang_name, self._allowed_tools(), has_history=bool(history_msgs), direct_text_mode=direct_text_mode
        )
        scratchpad: list[str] = [f"Question: {question}"]
        for obs in initial_obs:
            scratchpad.append(
                f"OBSERVATION ({obs.name}): {obs.output[:1400]}"
                if obs.ok
                else f"OBSERVATION ({obs.name} FAILED): {obs.output}. Do NOT invent outdated facts; clearly state live verification is unavailable."
            )

        seen_calls: set[tuple[str, str]] = set()
        for step in range(1, max(1, self.cfg.max_react_steps) + 1):
            state.react_steps = step
            prompt = "\n".join(scratchpad)
            if step == self.cfg.max_react_steps:
                prompt += (
                    "\nYou have reached the final step. Provide FINAL: now strictly grounded in the OBSERVATION above. "
                    "Your internal training memory is outdated: ALWAYS prioritize and state the current status and the most recent facts, roles, or terms "
                    "(e.g., 2024-2026 re-election or current office) present in OBSERVATION rather than only citing a past term."
                )
            out = self._call_llm(prompt, system_prompt=sys_prompt, history_msgs=history_msgs)
            state.add_llm(out)

            final_match = _RE_FINAL.search(out.text)
            if final_match:
                state.display_answer = final_match.group(1).strip()
                return
            action_match = _RE_ACTION.search(out.text)
            if not action_match:
                state.display_answer = _strip_react_traces(out.text)
                return

            t_name, t_input = action_match.group(1), action_match.group(2).strip()
            call_key = (t_name.strip().lower(), t_input.strip().strip("\"'«»`").lower())
            if call_key in seen_calls:
                scratchpad.append("OBSERVATION: You already executed this exact search above. Provide FINAL: now.")
                continue
            seen_calls.add(call_key)
            tres = self._exec_tool(t_name, t_input, state)
            scratchpad.extend([f"ACTION: {t_name} | INPUT: {t_input}", f"OBSERVATION: {tres.output[:1200]}"])

        state.display_answer = _strip_react_traces(state.raw_phase1)

    def _reformat_for_speech(self, display_answer: str, target_lang_name: str) -> tuple[str, float, str, int, int]:
        """Phase 2 : reformate la réponse écran en version orale (et décrit tout graphique/tableau)."""
        if self.cfg.reformat_mode == "off":
            return display_answer, 0.0, display_answer, 0, 0
        if self.cfg.reformat_mode == "auto":
            is_short = len(display_answer) <= self.cfg.auto_skip_reformat_chars
            has_structure = bool(re.search(r"(\n\s*[-*•]|\n\s*\d+[.)]|\||```|https?://|chart|graph|table|diagram|\d|[+*=/^%×÷])", display_answer, re.I))
            if is_short and not has_structure:
                return display_answer, 0.0, display_answer, 0, 0
        out = self.llm.generate(display_answer, system_prompt=_build_speech_reformat_prompt(target_lang_name, self.cfg.speech_max_sentences))
        return out.text.strip(), out.latency_ms, out.text, out.prompt_tokens or 0, out.completion_tokens or 0

    def _try_parse_json_two_phase(self, text: str) -> tuple[str, str] | None:
        m = _RE_JSON_BLOCK.search(text or "")
        if not m:
            return None
        try:
            data = json.loads(m.group(0))
            disp, spk = str(data.get("display_answer") or "").strip(), str(data.get("speech_answer") or "").strip()
            return (disp, spk) if disp and spk else None
        except Exception:
            return None

    def answer(
        self,
        question: str,
        target_lang_name: str = "English",
        history: list[ConversationTurn | dict[str, Any]] | None = None,
        direct_text_mode: bool = False,
    ) -> TwoPhaseAnswer:
        history_msgs = format_history_for_llm(
            history,
            max_turns=self.cfg.max_history_turns,
            tool_trace_recent_turns=self.cfg.tool_trace_recent_turns,
        )

        # Voie principale : Tool Calling natif (Ollama `/api/chat` + `tools=[...]`) — autonome, 0 regex métier requise
        if self.cfg.mode != "off" and getattr(self.llm, "supports_native_tools", False):
            state = self._run_native_tools_loop(question, target_lang_name, history_msgs, direct_text_mode)
        else:
            # Fallback non-natif (MockLLMAdapter, Transformers, OpenAI-compat, ou mode="off")
            routing = route_question(question, enable_web_search=self.cfg.enable_web_search)
            route = "fast_qa" if self.cfg.mode == "off" else ("react_forced" if self.cfg.mode == "react" else routing["route"])
            state = _Phase1State(route=route)
            pre_obs: list[ToolResult] = []

            if route == "fast_calc" and self.cfg.enable_calculator and routing["math_expr"]:
                pre_obs.append(self._exec_tool("calculator", routing["math_expr"], state))
            elif route == "fast_time":
                pre_obs.append(self._exec_tool("current_datetime", self.cfg.default_timezone, state))
            elif route == "react_web" and self.cfg.enable_web_search:
                q_clean = (question or "").strip()
                q_words = re.findall(r"\w+", q_clean)
                has_cap = len(q_words) >= 4 and bool(re.search(r"\b[A-ZÀ-ÖØ-Þ][a-zà-öø-ÿ]{2,}\b", q_clean[1:]))
                is_entity = bool(routing.get("is_entity_lookup")) and len(q_words) >= 3 and not _RE_AMBIGUOUS_TITLE_ONLY.match(q_clean)
                if not _RE_PRONOUN.search(q_clean) and (has_cap or is_entity):
                    pre_obs.append(self._exec_tool("web_search", question, state))

            if route in ("react_web", "react_calc", "react_forced"):
                self._run_react_loop(state, question, target_lang_name, pre_obs, history_msgs, direct_text_mode)
                if route == "react_web":
                    self._maybe_web_fallback(state, question, target_lang_name, history_msgs, direct_text_mode, set_fallback_route=False)
            else:
                allow_need_search = self.cfg.mode == "auto" and self.cfg.enable_web_search and not pre_obs
                sys_prompt = _build_qa_system_prompt(
                    target_lang_name,
                    allow_need_search=allow_need_search,
                    has_tool_obs=bool(pre_obs),
                    has_history=bool(history_msgs),
                    direct_text_mode=direct_text_mode,
                )
                user_prompt = (
                    f"Question: {question}\nVerified tool data:\n" + "\n".join(f"[{o.name}({o.query}) => {o.output}]" for o in pre_obs)
                    if pre_obs
                    else question
                )
                out = self._call_llm(user_prompt, system_prompt=sys_prompt, history_msgs=history_msgs)
                state.add_llm(out)
                parsed = self._try_parse_json_two_phase(out.text)
                if parsed:
                    return TwoPhaseAnswer(
                        display_answer=parsed[0], speech_answer=parsed[1], route=state.route,
                        tool_calls=state.tool_calls, llm_latency_ms=round(state.llm_ms, 2),
                        tool_latency_ms=round(state.tool_ms, 2), ttft_ms=state.ttft_ms,
                        prompt_tokens=state.p_tokens, completion_tokens=state.c_tokens,
                        backend=state.backend, raw_phase1=state.raw_phase1,
                    )
                state.display_answer = out.text.strip()
                if allow_need_search:
                    self._maybe_web_fallback(state, question, target_lang_name, history_msgs, direct_text_mode)

        # Nettoie échos de notes internes / balises NEED_SEARCH parasites, puis extrait FOLLOW_UP: avant la Phase 2 orale
        cleaned = re.sub(r"\n?\[Previous tool results:.*?\]", "", state.display_answer, flags=re.IGNORECASE | re.DOTALL)
        cleaned = re.sub(r"\n?\[?NEED_SEARCH\s*:[^\n\]]*\]?", "", cleaned, flags=re.IGNORECASE).strip()
        display_answer, suggested_follow_up = _extract_follow_up(cleaned)

        # Phase 2 : reformatage oral strictement mono-tour (jamais d'historique !)
        speech_answer, reformat_ms, raw_phase2, rp_tok, rc_tok = self._reformat_for_speech(display_answer, target_lang_name)

        return TwoPhaseAnswer(
            display_answer=display_answer,
            speech_answer=speech_answer,
            route=state.route,
            react_steps=state.react_steps,
            tool_calls=state.tool_calls,
            llm_latency_ms=round(state.llm_ms, 2),
            reformat_latency_ms=round(reformat_ms, 2),
            tool_latency_ms=round(state.tool_ms, 2),
            ttft_ms=state.ttft_ms,
            prompt_tokens=state.p_tokens + rp_tok,
            completion_tokens=state.c_tokens + rc_tok,
            backend=state.backend,
            raw_phase1=state.raw_phase1,
            raw_phase2=raw_phase2,
            suggested_follow_up=suggested_follow_up,
        )
