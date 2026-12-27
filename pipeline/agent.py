from __future__ import annotations

import datetime
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

from .config import AgentConfig
from .llm import LLMAdapter
from .tools import ToolResult, current_datetime, route_question, safe_calculator, web_search

_RE_ACTION = re.compile(r"ACTION\s*:\s*([a-z_]+)\s*\|\s*INPUT\s*:\s*(.+)", flags=re.IGNORECASE)
_RE_FINAL = re.compile(r"FINAL\s*:\s*(.+)", flags=re.IGNORECASE | re.DOTALL)
_RE_JSON_BLOCK = re.compile(r"\{.*\}", flags=re.DOTALL)
_RE_REACT_LINE = re.compile(r"^\s*(?:THOUGHT|ACTION|OBSERVATION)\s*:\s*.*$", flags=re.IGNORECASE)
_RE_NEED_SEARCH = re.compile(r"^\s*NEED_SEARCH\s*:\s*(.+)", flags=re.IGNORECASE)
_RE_FOLLOW_UP = re.compile(r"(?:^|\n)\s*(?:\*{0,2})FOLLOW_UP(?:\*{0,2})\s*:\s*([^\n]+)", flags=re.IGNORECASE)
_RE_UNCERTAINTY = re.compile(
    r"(?:not readily available|not available in my|don't have (?:specific |enough |up-to-date |current |access to )?information|"
    r"do not have (?:specific |enough |up-to-date |current |access to )?information|"
    r"cannot provide (?:accurate |specific )?information|can't provide (?:accurate |specific )?information|"
    r"no information (?:about|available)|knowledge (?:base|cutoff)|cannot verify|unable to verify|"
    r"\bi don't know\b|\bi do not know\b|"
    r"je ne sais pas|je ne dispose pas|pas d'informations|impossible de vérifier|nayebi te)",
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
    # Garde les lignes qui ne sont pas des balises de raisonnement interne.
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
    # Dernier recours : si tout était préfixé par THOUGHT:, retire juste le préfixe "THOUGHT:".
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

    # Normalise d'éventuels messages bruts {role, content} ou tours structurés {user_pivot, assistant_pivot, tool_calls}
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
    """Extrait une éventuelle ligne `FOLLOW_UP: ...` et la retire proprement de la réponse affichée/orale."""
    raw = text or ""
    match = _RE_FOLLOW_UP.search(raw)
    if not match:
        return raw.strip(), ""
    candidate = match.group(1).strip().strip("\"'«»`*[]() ").strip()
    cleaned_body = _RE_FOLLOW_UP.sub("", raw).strip()
    # Ignore les placeholders ou relances trop courtes/longues
    if (
        len(candidate) < 8
        or len(candidate) > 110
        or "<" in candidate
        or ">" in candidate
        or candidate.lower().startswith(("none", "n/a", "null"))
    ):
        return cleaned_body, ""
    return cleaned_body, candidate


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


def _build_qa_system_prompt(
    target_lang_name: str,
    allow_need_search: bool = False,
    has_tool_obs: bool = False,
    has_history: bool = False,
) -> str:
    today = datetime.date.today().isoformat()
    base = (
        f"You are a helpful, accurate everyday QA assistant answering in {target_lang_name}. "
        f"Today's date is {today}. "
        "Give a clear, direct, factual, and concise answer. "
        "Never fabricate facts, names, acronyms, dates, phone numbers, addresses, or numbers, "
        "and never assume outdated training data is still valid. "
        "Location neutrality: if the user did NOT mention a specific country, city, or organization, "
        "keep your answer general and universally applicable — NEVER assume the user's location or recommend "
        "country-specific agencies, websites, or commercial chains (such as CDC, MinuteClinic, CVS, NHS, or Ameli). "
        "Refer generically to local health centers, clinics, hospitals, or official local authorities instead."
    )
    if has_history:
        base += (
            " Multi-turn chat context: use previous messages and any '[Previous tool results: ...]' notes "
            "to resolve pronouns ('she', 'he', 'it', 'that', 'her predecessor') and follow-up questions. "
            "Never output '[Previous tool results: ...]' in your own reply. "
            "If the user switches to an unrelated new topic, answer only the new topic."
        )
    if has_tool_obs:
        return (
            base
            + " Rely strictly on the verified tool observations provided. "
            "If the observations mention country-specific agencies, websites, or commercial chains that the user did NOT ask about, "
            "omit those country-specific names and extract only universally useful guidance. "
            "If the observations do not contain enough reliable information to answer, clearly say that you could not verify it instead of guessing. "
            f"On a new line after your answer, optionally add one short, relevant next question the user could ask in {target_lang_name} "
            "(under 10 words) prefixed strictly with: FOLLOW_UP: "
        )
    if allow_need_search:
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
            "ONLY if the question asks about a specific named person, named organization/project, recent event, or changeable fact "
            "(officeholders, live news, prices, weather, statistics) that is NOT already answered in previous tool results and that you cannot verify, "
            f"reply ONLY with: NEED_SEARCH: <short search query without quotes>.{extra_mt}"
            f"Otherwise, after giving your answer, you may optionally add on a new line one short, natural follow-up question in {target_lang_name} "
            "(under 10 words) prefixed strictly with: FOLLOW_UP: "
        )
    return (
        base
        + " If you are not certain or if the answer may have changed since your training, explicitly say that you cannot verify it instead of guessing. "
        f"On a new line after your answer, optionally add one short, relevant follow-up question in {target_lang_name} "
        "(under 10 words) prefixed strictly with: FOLLOW_UP: "
    )


def _build_react_system_prompt(
    target_lang_name: str,
    allowed_tools: list[str],
    has_history: bool = False,
) -> str:
    today = datetime.date.today().isoformat()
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
        "- Location neutrality: if the user did NOT specify a country, city, or organization, keep guidance universally applicable and NEVER assume the United States or recommend country-specific agencies or chains (e.g. CDC, MinuteClinic, CVS, NHS). If a question asks for an officeholder (e.g. 'Who is the president?') without specifying which country or organization (and none was mentioned in earlier turns), ask politely in FINAL which country or organization they mean.",
    ]
    if has_history:
        rules.append(
            "- Multi-turn context: use earlier turns and '[Previous tool results: ...]' to resolve pronouns ('she', 'he', 'it', 'that result'). "
            "If previous tool results ALREADY directly answer the follow-up question, output FINAL immediately without calling a tool again. "
            "Otherwise, write self-contained tool inputs using the concrete name or exact number (e.g. 'Judith Suminwa Tuluka birth date' or '550 / 5', never 'when was she born' or 'that / 5')."
        )
    if "calculator" in allowed_tools:
        rules.append(
            "- For ANY math calculation (including follow-ups like 'divide that by 5' or 'add 20'), ALWAYS call calculator with the explicit numeric expression first — never compute mentally."
        )
    if "web_search" in allowed_tools:
        rules.insert(
            0,
            "- For questions about specific people, named organizations, recent events, or changeable facts, ALWAYS call web_search first (unless the verified answer is already present in '[Previous tool results: ...]').",
        )
        rules.append("- Never wrap web_search queries in quotation marks, and expand short abbreviations (e.g. 'Democratic Republic of the Congo' instead of 'DRC').")
        rules.append("- Base FINAL strictly on OBSERVATION (or verified previous tool results). If web_search fails or returns no relevant info, state clearly in FINAL that you could not verify the information — NEVER guess or state claims from memory.")
    else:
        rules.append("- Web search is disabled (private offline mode). Answer directly using verified local knowledge or clearly state if you cannot verify.")
    rules_block = "\n".join(rules)

    return (
        f"You are a concise, factual QA assistant using ReAct reasoning. Answer in {target_lang_name}. Today's date is {today}.\n"
        f"Available tools:\n{tools_desc}\n\n"
        f"Rules:\n{rules_block}\n\n"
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
        "- Preserve EVERY number's exact value (never round, change, or drop digits). Replace math operators/symbols with spoken words (e.g., '**' as 'to the power of', '%' as 'percent', '=' as 'equals').\n"
        "- If the answer contains a table, chart, diagram, or visual layout, describe the key takeaway verbally in words.\n"
        "- Avoid unnecessary acronyms and keep the exact same meaning without adding new facts, brands, or locations.\n"
        "- Output ONLY the rewritten spoken text."
    )


class QAAgentRunner:
    """Orchestre le QA quotidien + ReAct borné + sortie en 2 phases (écran + lecture vocale)."""

    def __init__(self, llm: LLMAdapter, cfg: AgentConfig, mock_tools: bool = False) -> None:
        self.llm = llm
        self.cfg = cfg
        self.mock_tools = mock_tools

    def _call_llm(
        self,
        user_prompt: str,
        system_prompt: str,
        history_msgs: list[dict[str, str]] | None = None,
    ):
        if history_msgs:
            return self.llm.generate(user_prompt, system_prompt=system_prompt, history=history_msgs)
        return self.llm.generate(user_prompt, system_prompt=system_prompt)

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

    def _allowed_tools(self) -> list[str]:
        tools = ["current_datetime"]
        if self.cfg.enable_web_search:
            tools.insert(0, "web_search")
        if self.cfg.enable_calculator:
            tools.insert(0, "calculator")
        return tools

    def _run_react_loop(
        self,
        question: str,
        target_lang_name: str,
        initial_obs: list[ToolResult] | None = None,
        history_msgs: list[dict[str, str]] | None = None,
    ) -> tuple[str, int, list[dict[str, Any]], float, float, float | None, int, int, str]:
        sys_prompt = _build_react_system_prompt(
            target_lang_name,
            self._allowed_tools(),
            has_history=bool(history_msgs),
        )
        scratchpad: list[str] = [f"Question: {question}"]
        tool_calls: list[dict[str, Any]] = []
        llm_ms = 0.0
        tool_ms = 0.0
        ttft_ms: float | None = None
        p_tokens = 0
        c_tokens = 0
        backend = "unknown"
        raw_out = ""

        if initial_obs:
            for obs in initial_obs:
                if obs.ok:
                    scratchpad.append(f"OBSERVATION ({obs.name}): {obs.output[:1400]}")
                else:
                    scratchpad.append(
                        f"OBSERVATION ({obs.name} FAILED): {obs.output}. "
                        "Do NOT invent or assume outdated leaders, prices, or live facts from memory; "
                        "clearly state in FINAL that live verification is currently unavailable."
                    )

        seen_calls: set[tuple[str, str]] = set()
        steps_run = 0
        for step in range(1, max(1, self.cfg.max_react_steps) + 1):
            steps_run = step
            prompt = "\n".join(scratchpad)
            if step == self.cfg.max_react_steps:
                prompt += "\nYou have reached the final step. Provide FINAL: now using available information."

            out = self._call_llm(prompt, system_prompt=sys_prompt, history_msgs=history_msgs)
            raw_out = out.text
            backend = out.backend
            llm_ms += out.latency_ms
            if ttft_ms is None and out.ttft_ms is not None:
                ttft_ms = out.ttft_ms
            p_tokens += out.prompt_tokens or 0
            c_tokens += out.completion_tokens or 0

            final_match = _RE_FINAL.search(out.text)
            if final_match:
                return (
                    final_match.group(1).strip(),
                    steps_run,
                    tool_calls,
                    llm_ms,
                    tool_ms,
                    ttft_ms,
                    p_tokens,
                    c_tokens,
                    raw_out,
                )

            action_match = _RE_ACTION.search(out.text)
            if not action_match:
                # Le modèle a répondu directement sans balise FINAL: -> nettoie THOUGHT: éventuel sans boucler.
                return (
                    _strip_react_traces(out.text),
                    steps_run,
                    tool_calls,
                    llm_ms,
                    tool_ms,
                    ttft_ms,
                    p_tokens,
                    c_tokens,
                    raw_out,
                )

            t_name, t_input = action_match.group(1), action_match.group(2).strip()
            call_key = (t_name.strip().lower(), t_input.strip().strip("\"'«»`").lower())
            if call_key in seen_calls:
                scratchpad.append(
                    "OBSERVATION: You already executed this exact search above. "
                    "Do NOT repeat it — provide FINAL: now using the observation already retrieved."
                )
                continue
            seen_calls.add(call_key)
            t0 = time.perf_counter()
            tres = self._run_tool(t_name, t_input)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            tool_ms += dt_ms
            tool_calls.append(
                {
                    "tool": tres.name,
                    "input": tres.query,
                    "ok": tres.ok,
                    "latency_ms": round(dt_ms, 2),
                    "output_preview": tres.output[:360],
                }
            )
            scratchpad.append(f"ACTION: {t_name} | INPUT: {t_input}")
            scratchpad.append(f"OBSERVATION: {tres.output[:1200]}")

        return (
            _strip_react_traces(raw_out),
            steps_run,
            tool_calls,
            llm_ms,
            tool_ms,
            ttft_ms,
            p_tokens,
            c_tokens,
            raw_out,
        )

    def _reformat_for_speech(
        self,
        display_answer: str,
        target_lang_name: str,
    ) -> tuple[str, float, str, int, int]:
        """Phase 2 : reformate la réponse écran en version orale (et décrit tout graphique/tableau)."""
        if self.cfg.reformat_mode == "off":
            return display_answer, 0.0, display_answer, 0, 0

        if self.cfg.reformat_mode == "auto":
            # Économise un 2e appel LLM si la réponse est déjà courte, sans structure visuelle et sans chiffres/symboles math.
            is_short = len(display_answer) <= self.cfg.auto_skip_reformat_chars
            has_structure = bool(
                re.search(
                    r"(\n\s*[-*•]|\n\s*\d+[.)]|\||```|https?://|chart|graph|table|diagram|\d|[+*=/^%×÷])",
                    display_answer,
                    re.I,
                )
            )
            if is_short and not has_structure:
                return display_answer, 0.0, display_answer, 0, 0

        sys_prompt = _build_speech_reformat_prompt(target_lang_name, self.cfg.speech_max_sentences)
        out = self.llm.generate(display_answer, system_prompt=sys_prompt)
        return (
            out.text.strip(),
            out.latency_ms,
            out.text,
            out.prompt_tokens or 0,
            out.completion_tokens or 0,
        )

    def _try_parse_json_two_phase(self, text: str) -> tuple[str, str] | None:
        m = _RE_JSON_BLOCK.search(text or "")
        if not m:
            return None
        try:
            data = json.loads(m.group(0))
            disp = str(data.get("display_answer") or "").strip()
            spk = str(data.get("speech_answer") or "").strip()
            if disp and spk:
                return disp, spk
        except Exception:
            return None
        return None

    def answer(
        self,
        question: str,
        target_lang_name: str = "English",
        history: list[ConversationTurn | dict[str, Any]] | None = None,
    ) -> TwoPhaseAnswer:
        history_msgs = format_history_for_llm(
            history,
            max_turns=self.cfg.max_history_turns,
            tool_trace_recent_turns=self.cfg.tool_trace_recent_turns,
        )
        routing = route_question(question)
        route = routing["route"]

        if self.cfg.mode == "off":
            route = "fast_qa"
        elif self.cfg.mode == "react":
            route = "react_forced"
        elif route == "react_web" and not self.cfg.enable_web_search:
            # En mode privé / intranet (0 Web), ne jamais entrer dans react_web ni appeler web_search.
            if routing["needs_calc"] and routing["math_expr"]:
                route = "fast_calc"
            elif routing["needs_time"]:
                route = "fast_time"
            else:
                route = "fast_qa"

        tool_calls: list[dict[str, Any]] = []
        tool_ms = 0.0
        llm_ms = 0.0
        ttft_ms: float | None = None
        p_tokens = 0
        c_tokens = 0
        react_steps = 0
        raw_phase1 = ""
        backend = "unknown"

        # Fast-path avec outil direct (calculatrice / heure) -> 0 boucle ReAct !
        pre_obs: list[ToolResult] = []
        if route == "fast_calc" and self.cfg.enable_calculator and routing["math_expr"]:
            t0 = time.perf_counter()
            tres = self._run_tool("calculator", routing["math_expr"])
            dt_ms = (time.perf_counter() - t0) * 1000.0
            tool_ms += dt_ms
            tool_calls.append(
                {
                    "tool": tres.name,
                    "input": tres.query,
                    "ok": tres.ok,
                    "latency_ms": round(dt_ms, 2),
                    "output_preview": tres.output[:360],
                }
            )
            pre_obs.append(tres)
        elif route == "fast_time":
            t0 = time.perf_counter()
            tres = self._run_tool("current_datetime", self.cfg.default_timezone)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            tool_ms += dt_ms
            tool_calls.append(
                {
                    "tool": tres.name,
                    "input": tres.query,
                    "ok": tres.ok,
                    "latency_ms": round(dt_ms, 2),
                    "output_preview": tres.output[:360],
                }
            )
            pre_obs.append(tres)
        elif (
            route == "react_web"
            and self.cfg.enable_web_search
            and len((question or "").split()) >= 4
            and re.search(r"\b[A-ZÀ-ÖØ-Þ][a-zà-öø-ÿ]{2,}\b", (question or "").strip()[1:])
            and not re.search(
                r"\b(?:he|she|his|her|him|they|them|their|it|its|that|this|il|elle|lui|son|sa|ses|leur|cela|ça)\b",
                question or "",
                flags=re.IGNORECASE,
            )
        ):
            # Pré-recherche Web directe pour les questions autonomes nommant une entité/lieu
            # (évite qu'un petit LLM saute web_search et réponde avec ses poids 2024, tout en divisant la latence par 2).
            t0 = time.perf_counter()
            tres = self._run_tool("web_search", question)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            tool_ms += dt_ms
            tool_calls.append(
                {
                    "tool": tres.name,
                    "input": tres.query,
                    "ok": tres.ok,
                    "latency_ms": round(dt_ms, 2),
                    "output_preview": tres.output[:360],
                }
            )
            pre_obs.append(tres)

        # Phase 1 : réponse principale (fast 1-passe ou ReAct borné — avec mémoire multi-tour pivot)
        if route in ("react_web", "react_calc", "react_forced"):
            (
                display_answer,
                react_steps,
                react_tools,
                llm_ms,
                react_tool_ms,
                ttft_ms,
                p_tokens,
                c_tokens,
                raw_phase1,
            ) = self._run_react_loop(
                question,
                target_lang_name,
                initial_obs=pre_obs,
                history_msgs=history_msgs,
            )
            tool_calls.extend(react_tools)
            tool_ms += react_tool_ms
            backend = getattr(self.llm, "cfg", None).backend if hasattr(self.llm, "cfg") else "llm"

            # Filet de sécurité : si un petit LLM abandonne sans avoir appelé web_search en mode react_web.
            if (
                route == "react_web"
                and not tool_calls
                and self.cfg.enable_web_search
                and (_RE_UNCERTAINTY.search(display_answer) or _RE_NEED_SEARCH.search(display_answer))
            ):
                need_m = _RE_NEED_SEARCH.search(display_answer)
                sq = need_m.group(1).strip().splitlines()[0].strip() if need_m else question
                t0 = time.perf_counter()
                tres = self._run_tool("web_search", sq)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                tool_ms += dt_ms
                tool_calls.append(
                    {
                        "tool": tres.name,
                        "input": tres.query,
                        "ok": tres.ok,
                        "latency_ms": round(dt_ms, 2),
                        "output_preview": tres.output[:360],
                    }
                )
                grounded_sys = _build_qa_system_prompt(
                    target_lang_name,
                    allow_need_search=False,
                    has_tool_obs=True,
                    has_history=bool(history_msgs),
                )
                grounded_user = (
                    f"Question: {question}\n"
                    f"Verified web search results for '{tres.query}':\n{tres.output[:1200]}\n"
                    "Reminder: if the question does not specify a country or city, keep your answer location-neutral "
                    "and omit country-specific agencies or store chains (e.g. CDC, MinuteClinic, CVS, NHS)."
                )
                out2 = self._call_llm(grounded_user, system_prompt=grounded_sys, history_msgs=history_msgs)
                raw_phase1 = out2.text
                llm_ms += out2.latency_ms
                p_tokens += out2.prompt_tokens or 0
                c_tokens += out2.completion_tokens or 0
                react_steps += 1
                display_answer = out2.text.strip()
        else:
            allow_need_search = (
                self.cfg.mode == "auto"
                and self.cfg.enable_web_search
                and not pre_obs
            )
            sys_prompt = _build_qa_system_prompt(
                target_lang_name,
                allow_need_search=allow_need_search,
                has_tool_obs=bool(pre_obs),
                has_history=bool(history_msgs),
            )
            user_prompt = question
            if pre_obs:
                obs_text = "\n".join(f"[{o.name}({o.query}) => {o.output}]" for o in pre_obs)
                user_prompt = f"Question: {question}\nVerified tool data:\n{obs_text}"
            out = self._call_llm(user_prompt, system_prompt=sys_prompt, history_msgs=history_msgs)
            raw_phase1 = out.text
            backend = out.backend
            llm_ms = out.latency_ms
            ttft_ms = out.ttft_ms
            p_tokens = out.prompt_tokens or 0
            c_tokens = out.completion_tokens or 0
            parsed = self._try_parse_json_two_phase(out.text)
            if parsed:
                return TwoPhaseAnswer(
                    display_answer=parsed[0],
                    speech_answer=parsed[1],
                    route=route,
                    react_steps=0,
                    tool_calls=tool_calls,
                    llm_latency_ms=round(llm_ms, 2),
                    reformat_latency_ms=0.0,
                    tool_latency_ms=round(tool_ms, 2),
                    ttft_ms=ttft_ms,
                    prompt_tokens=p_tokens,
                    completion_tokens=c_tokens,
                    backend=backend,
                    raw_phase1=raw_phase1,
                    raw_phase2="",
                )
            display_answer = out.text.strip()

            # Fallback automatique vers web_search si le LLM demande NEED_SEARCH ou avoue son ignorance.
            if allow_need_search:
                need_match = _RE_NEED_SEARCH.search(display_answer)
                search_query: str | None = None
                if need_match:
                    search_query = need_match.group(1).strip().splitlines()[0].strip()
                elif _RE_UNCERTAINTY.search(display_answer):
                    search_query = question

                if search_query:
                    route = "fast_qa_web_fallback"
                    react_steps = 1
                    t0 = time.perf_counter()
                    tres = self._run_tool("web_search", search_query)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    tool_ms += dt_ms
                    tool_calls.append(
                        {
                            "tool": tres.name,
                            "input": tres.query,
                            "ok": tres.ok,
                            "latency_ms": round(dt_ms, 2),
                            "output_preview": tres.output[:360],
                        }
                    )
                    grounded_sys = _build_qa_system_prompt(
                        target_lang_name,
                        allow_need_search=False,
                        has_tool_obs=True,
                        has_history=bool(history_msgs),
                    )
                    grounded_user = (
                        f"Question: {question}\n"
                        f"Verified web search results for '{tres.query}':\n{tres.output[:1200]}\n"
                        "Reminder: if the question does not specify a country or city, keep your answer location-neutral "
                        "and omit country-specific agencies or store chains (e.g. CDC, MinuteClinic, CVS, NHS)."
                    )
                    out2 = self._call_llm(grounded_user, system_prompt=grounded_sys, history_msgs=history_msgs)
                    raw_phase1 = out2.text
                    llm_ms += out2.latency_ms
                    p_tokens += out2.prompt_tokens or 0
                    c_tokens += out2.completion_tokens or 0
                    display_answer = out2.text.strip()

        # Nettoie d'éventuels échos involontaires de notes internes ou balises NEED_SEARCH parasites en fin de réponse
        display_answer = re.sub(r"\n?\[Previous tool results:.*?\]", "", display_answer, flags=re.IGNORECASE | re.DOTALL)
        display_answer = re.sub(r"\n?\[?NEED_SEARCH\s*:[^\n\]]*\]?", "", display_answer, flags=re.IGNORECASE).strip()

        # Extrait la relance contextuelle unique (FOLLOW_UP:) avant la Phase 2 orale pour qu'elle ne passe jamais dans le TTS
        display_answer, suggested_follow_up = _extract_follow_up(display_answer)

        # Phase 2 : reformatage oral strictement mono-tour (jamais d'historique !)
        speech_answer, reformat_ms, raw_phase2, rp_tok, rc_tok = self._reformat_for_speech(
            display_answer,
            target_lang_name,
        )
        p_tokens += rp_tok
        c_tokens += rc_tok

        return TwoPhaseAnswer(
            display_answer=display_answer,
            speech_answer=speech_answer,
            route=route,
            react_steps=react_steps,
            tool_calls=tool_calls,
            llm_latency_ms=round(llm_ms, 2),
            reformat_latency_ms=round(reformat_ms, 2),
            tool_latency_ms=round(tool_ms, 2),
            ttft_ms=ttft_ms,
            prompt_tokens=p_tokens,
            completion_tokens=c_tokens,
            backend=backend,
            raw_phase1=raw_phase1,
            raw_phase2=raw_phase2,
            suggested_follow_up=suggested_follow_up,
        )
