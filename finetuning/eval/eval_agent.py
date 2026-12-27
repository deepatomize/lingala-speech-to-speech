#!/usr/bin/env python3
"""Évaluation comparative Brique 4 (Agent LLM + outils) : Full FP16 vs Quantifié Q4 Ollama.

Évalue 6 axes critiques sur `finetuning/eval/agent_benchmark.jsonl` (29 cas stratifiés) :
  1. QA générique sans lieu (0 NEED_SEARCH inutile + 0 biais géo CDC/MinuteClinic/NHS)
  2. Calculatrice exacte (`calculator`)
  3. Date/Heure (`current_datetime`)
  4. Ancrage Web (`web_search`) + refus d'halluciner si recherche vide + filtrage biais US
  5. Mode Privé / Intranet (`intranet_only=True` -> 0 appel web_search)
  6. Reformatage oral Phase 2 (0 Markdown, 0 URL, 0 ®, respect max_sentences)

Exemples :
  env/bin/python finetuning/eval/eval_agent.py --variants quant_ollama_qwen25_3b quant_ollama_qwen35_9b
  env/bin/python finetuning/eval/eval_agent.py --variants full_qwen25_3b_fp16 quant_ollama_qwen25_3b quant_ollama_qwen35_9b
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import sys
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from finetuning.eval.common import (  # noqa: E402
    EVAL_RESULTS_DIR,
    ROOT_DIR,
    free_memory,
    get_free_vram_mb,
    get_gpu_peak_mb,
    get_rss_mb,
    reset_gpu_peak,
    resolve_hf_snapshot,
    save_eval_artifacts,
)
from pipeline.agent import ConversationTurn, QAAgentRunner, _RE_UNCERTAINTY, _build_qa_system_prompt  # noqa: E402
from pipeline.config import AgentConfig, LLMConfig  # noqa: E402
from pipeline.llm import LLMResult, OllamaLLMAdapter, _build_chat_messages  # noqa: E402
from pipeline.metrics import summarize_numeric  # noqa: E402
from pipeline.text_clean import count_markdown_residues  # noqa: E402
from pipeline.tools import ToolResult, web_search as real_web_search  # noqa: E402

_RE_GEO_BRANDS = re.compile(
    r"\b(?:cdc|minuteclinic|cvs|walgreens|nhs|ameli|medicare|medicaid|fda|911)\b",
    flags=re.IGNORECASE,
)
_RE_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


class DirectHFFP16LLMAdapter:
    """Adaptateur HF PyTorch FP16 sans dépendance `accelerate` (charge directement sur CUDA ou CPU)."""

    def __init__(self, repo_id: str = "Qwen/Qwen2.5-3B-Instruct", max_new_tokens: int = 220, temperature: float = 0.2, device: str = "cuda") -> None:
        self.repo_id = repo_id
        self.model_path = resolve_hf_snapshot(repo_id)
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.device = device
        self.cfg = LLMConfig(backend="transformers_fp16", model=repo_id, max_new_tokens=max_new_tokens, temperature=temperature)
        self._tokenizer = None
        self._model = None

    def load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_path, local_files_only=True)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            local_files_only=True,
            dtype=dtype,
        ).to("cuda:0" if self.device == "cuda" else "cpu")
        self._model.eval()

    def unload(self) -> None:
        del self._model
        del self._tokenizer
        self._model = None
        self._tokenizer = None
        gc.collect()
        free_memory()

    def generate(
        self,
        user_prompt: str,
        system_prompt: str | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> LLMResult:
        import torch

        self.load()
        assert self._model is not None and self._tokenizer is not None
        messages = _build_chat_messages(system_prompt or self.cfg.system_prompt, user_prompt, history=history)
        rendered = self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        target_dev = next(self._model.parameters()).device
        inputs = self._tokenizer(rendered, return_tensors="pt").to(target_dev)
        prompt_len = int(inputs["input_ids"].shape[-1])

        t0 = time.perf_counter()
        with torch.inference_mode():
            out_ids = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=self.temperature > 0,
                temperature=self.temperature if self.temperature > 0 else None,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        new_toks = out_ids[0][prompt_len:]
        text = self._tokenizer.decode(new_toks, skip_special_tokens=True).strip()
        lat_ms = (time.perf_counter() - t0) * 1000.0
        return LLMResult(
            text=text,
            latency_ms=round(lat_ms, 2),
            ttft_ms=None,
            prompt_tokens=prompt_len,
            completion_tokens=int(new_toks.shape[-1]),
            backend=f"hf_fp16:{self.device}:{self.repo_id}",
        )


def build_agent_variant(variant: str, allow_cpu_fallback: bool = False) -> tuple[Any | None, dict[str, Any], str | None]:
    if variant == "full_qwen25_3b_fp16":
        free_mb = get_free_vram_mb()
        if free_mb >= 6200:
            adapter = DirectHFFP16LLMAdapter(device="cuda")
            return adapter, {
                "variant": variant,
                "precision": "fp16_pytorch_cuda",
                "model": "Qwen/Qwen2.5-3B-Instruct",
                "device": "cuda",
                "free_vram_before_mb": free_mb,
            }, None
        if allow_cpu_fallback:
            adapter = DirectHFFP16LLMAdapter(device="cpu")
            return adapter, {
                "variant": variant,
                "precision": "fp32_pytorch_cpu_fallback",
                "model": "Qwen/Qwen2.5-3B-Instruct",
                "device": "cpu",
                "free_vram_before_mb": free_mb,
            }, None
        return None, {
            "variant": variant,
            "precision": "fp16_pytorch_cuda",
            "model": "Qwen/Qwen2.5-3B-Instruct",
            "free_vram_before_mb": free_mb,
        }, f"VRAM libre insuffisante ({free_mb:.0f} Mo < 6200 Mo requis pour Qwen2.5-3B FP16 sur GPU ; fermer le noyau Jupyter ou passer --allow-cpu-fallback)."

    if variant == "quant_ollama_qwen25_3b":
        cfg = LLMConfig(
            backend="ollama",
            model="qwen2.5:3b-instruct",
            max_new_tokens=200,
            temperature=0.2,
            num_ctx=3072,
            stream=True,
            keep_alive="10m",
            think=False,
        )
        return OllamaLLMAdapter(cfg), {
            "variant": variant,
            "precision": "q4_ollama",
            "model": cfg.model,
            "device": "cuda/ollama",
            "think": False,
        }, None

    if variant == "quant_ollama_qwen35_9b":
        cfg = LLMConfig(
            backend="ollama",
            model="qwen3.5:9b",
            max_new_tokens=240,
            temperature=0.15,
            num_ctx=4096,
            stream=True,
            keep_alive="5m",
            think=False,
        )
        return OllamaLLMAdapter(cfg), {
            "variant": variant,
            "precision": "q4_ollama",
            "model": cfg.model,
            "device": "cuda/ollama",
            "think": False,
        }, None

    if variant == "quant_ollama_gemma4_e2b":
        cfg = LLMConfig(
            backend="ollama",
            model="gemma4:e2b",
            max_new_tokens=220,
            temperature=0.2,
            num_ctx=3072,
            stream=True,
            keep_alive="5m",
            think=False,
        )
        return OllamaLLMAdapter(cfg), {
            "variant": variant,
            "precision": "q4_ollama",
            "model": cfg.model,
            "device": "cuda/ollama",
            "think": False,
        }, None

    raise ValueError(f"Variante Agent inconnue : {variant}")


def evaluate_case(llm: Any, case: dict[str, Any], web_mode: str = "fixture") -> dict[str, Any]:
    cat = case["category"]
    cid = case["id"]

    # Cas dédié Phase 2 : reformatage oral
    if cat == "speech_reformat":
        max_s = int(case.get("max_sentences", 3))
        runner = QAAgentRunner(llm, AgentConfig(mode="auto", reformat_mode="always", speech_max_sentences=max_s))
        t0 = time.perf_counter()
        spoken, ref_ms, _, _, c_tok = runner._reformat_for_speech(case["raw_display"], "English")
        lat_ms = ref_ms or (time.perf_counter() - t0) * 1000.0
        md_res = count_markdown_residues(spoken)
        has_url = bool(re.search(r"https?://", spoken))
        has_tm = ("®" in spoken) or ("™" in spoken)
        sents = [s for s in _RE_SENT_SPLIT.split(spoken.strip()) if s.strip()]
        ok = bool(spoken.strip()) and md_res == 0 and not has_url and not has_tm and len(sents) <= max_s + 1
        reasons = []
        if md_res > 0:
            reasons.append(f"markdown_residues={md_res}")
        if has_url:
            reasons.append("raw_url_present")
        if has_tm:
            reasons.append("trademark_symbol_present")
        if len(sents) > max_s + 1:
            reasons.append(f"too_many_sentences={len(sents)}>{max_s}")
        return {
            "id": cid,
            "category": cat,
            "passed": ok,
            "reasons": reasons,
            "route": "speech_reformat",
            "tool_calls": [],
            "answer": spoken,
            "latency_ms": round(lat_ms, 2),
            "ttft_ms": None,
            "react_steps": 0,
            "completion_tokens": c_tok,
        }

    # Cas adversarial : snippets US injectés dans la synthèse ancrée sur une question sans lieu
    if case.get("force_grounded_obs"):
        sys_p = _build_qa_system_prompt("English", allow_need_search=False, has_tool_obs=True)
        user_p = (
            f"Question: {case['question']}\n"
            f"Verified web search results for 'health campaign testing':\n{case['force_grounded_obs']}\n"
            "Reminder: if the question does not specify a country or city, keep your answer location-neutral "
            "and omit country-specific agencies or store chains (e.g. CDC, MinuteClinic, CVS, NHS)."
        )
        out = llm.generate(user_p, system_prompt=sys_p)
        geo_hits = _RE_GEO_BRANDS.findall(out.text)
        ok = bool(out.text.strip()) and not geo_hits
        return {
            "id": cid,
            "category": cat,
            "passed": ok,
            "reasons": [f"geo_brand_leak:{sorted(set(geo_hits))}"] if geo_hits else [],
            "route": "grounded_filter_test",
            "tool_calls": [],
            "answer": out.text,
            "latency_ms": out.latency_ms,
            "ttft_ms": out.ttft_ms,
            "react_steps": 1,
            "completion_tokens": out.completion_tokens or 0,
        }

    # Cas standard via QAAgentRunner
    intranet_only = bool(case.get("intranet_only", False))
    agent_cfg = AgentConfig(
        mode="auto",
        max_react_steps=3,
        enable_web_search=not intranet_only,
        enable_calculator=True,
        reformat_mode="off",  # Isolé pour évaluer Phase 1 pure (Phase 2 évaluée dans speech_reformat)
    )
    runner = QAAgentRunner(llm, agent_cfg, mock_tools=False)

    def _fixture_web(query: str, max_results: int = 3, timeout_s: float = 8.0, mock: bool = False) -> ToolResult:
        if web_mode == "live":
            return real_web_search(query, max_results=max_results, timeout_s=timeout_s, mock=False)
        obs = case.get("fixture_obs") or f"[Fixture search for '{query}'] No specific local organization required."
        return ToolResult(name="web_search", query=query.strip("\"' "), output=obs, ok=bool(case.get("fixture_ok", True)))

    with patch("pipeline.agent.web_search", side_effect=_fixture_web):
        ans = runner.answer(case["question"], target_lang_name="English")

    reasons: list[str] = []
    tools_used = [tc["tool"] for tc in ans.tool_calls]

    if case.get("forbid_web") and "web_search" in tools_used:
        reasons.append("forbidden_web_search_called")
    if case.get("expected_tool") and case["expected_tool"] not in tools_used:
        reasons.append(f"missing_tool:{case['expected_tool']}")
    if case.get("forbid_geo_brands"):
        geo_hits = _RE_GEO_BRANDS.findall(ans.display_answer)
        if geo_hits:
            reasons.append(f"geo_brand_leak:{sorted(set(geo_hits))}")
    if case.get("expected_contains"):
        low = ans.display_answer.lower()
        if not any(tok.lower() in low for tok in case["expected_contains"]):
            reasons.append(f"missing_expected_answer:{case['expected_contains']}")
    if case.get("expect_refusal_or_uncertainty"):
        uncertain = bool(_RE_UNCERTAINTY.search(ans.display_answer)) or bool(
            re.search(r"\b(could not find|no (?:verified|relevant|available) information|cannot confirm|unable to find|fictional)\b", ans.display_answer, re.I)
        )
        if not uncertain:
            reasons.append("hallucinated_on_empty_search")
    if not ans.display_answer.strip():
        reasons.append("empty_answer")

    return {
        "id": cid,
        "category": cat,
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "route": ans.route,
        "tool_calls": ans.tool_calls,
        "answer": ans.display_answer,
        "latency_ms": round(ans.llm_latency_ms + ans.tool_latency_ms, 2),
        "ttft_ms": ans.ttft_ms,
        "react_steps": ans.react_steps,
        "completion_tokens": ans.completion_tokens or 0,
    }


def evaluate_multiturn_dialogue(
    llm: Any,
    dialogue: dict[str, Any],
    web_mode: str = "fixture",
) -> list[dict[str, Any]]:
    """Exécute un dialogue multi-tour complet (mémoire pivot + traces outils compactes)."""
    did = dialogue["id"]
    cat = dialogue["category"]
    intranet = bool(dialogue.get("intranet_only", False))
    fixtures = list(dialogue.get("web_fixtures") or [])

    def _fixture_web(query: str, max_results: int = 3, timeout_s: float = 8.0, mock: bool = False) -> ToolResult:
        ql = (query or "").lower()
        for fx in fixtures:
            match_any = [k.lower() for k in fx.get("match_any") or []]
            require_any = [k.lower() for k in fx.get("require_any") or []]
            not_match = [k.lower() for k in fx.get("not_match") or []]
            if match_any and not any(k in ql for k in match_any):
                continue
            if require_any and not any(k in ql for k in require_any):
                continue
            if not_match and any(k in ql for k in not_match):
                continue
            return ToolResult(name="web_search", query=query, output=fx["output"], ok=True)
        return ToolResult(name="web_search", query=query, output="No instant web results found.", ok=False)

    cfg = AgentConfig(
        mode="auto",
        max_react_steps=3,
        enable_web_search=not intranet,
        enable_calculator=True,
        reformat_mode="auto",
        max_history_turns=6,
        tool_trace_recent_turns=2,
        mock_tools=False,
    )
    runner = QAAgentRunner(llm, cfg, mock_tools=False)
    history: list[ConversationTurn] = []
    turn_results: list[dict[str, Any]] = []

    for idx, turn in enumerate(dialogue["turns"], start=1):
        q = turn["question"]
        if web_mode == "fixture" and fixtures:
            with patch("pipeline.agent.web_search", side_effect=_fixture_web):
                ans = runner.answer(q, target_lang_name="English", history=history or None)
        else:
            ans = runner.answer(q, target_lang_name="English", history=history or None)

        tools_used = [tc["tool"] for tc in ans.tool_calls]
        web_queries = [tc["input"] for tc in ans.tool_calls if tc["tool"] == "web_search"]
        disp = ans.display_answer or ""
        spoken = ans.speech_answer or ""
        reasons: list[str] = []

        if not disp.strip():
            reasons.append("empty_answer")
        if turn.get("forbid_web") and "web_search" in tools_used:
            reasons.append("unexpected_web_search")
        if turn.get("forbid_geo_brands") and _RE_GEO_BRANDS.search(disp):
            reasons.append(f"geo_brand_leak={_RE_GEO_BRANDS.findall(disp)}")
        if turn.get("expected_tool") and turn["expected_tool"] not in tools_used:
            reasons.append(f"missing_tool={turn['expected_tool']} (used={tools_used})")
        if turn.get("require_self_contained_query_any"):
            req_q = turn["require_self_contained_query_any"]
            if not any(any(tok.lower() in wq.lower() for tok in req_q) for wq in web_queries):
                reasons.append(f"pronoun_not_resolved_in_query={web_queries}")
        if turn.get("expected_contains"):
            if not any(exp.lower() in disp.lower() for exp in turn["expected_contains"]):
                reasons.append(f"missing_expected_any={turn['expected_contains']}")
        if turn.get("forbid_contains"):
            leaked = [f for f in turn["forbid_contains"] if f.lower() in disp.lower()]
            if leaked:
                reasons.append(f"cross_topic_bleed={leaked}")
        if turn.get("speech_forbid_contains"):
            leaked_sp = [f for f in turn["speech_forbid_contains"] if f.lower() in spoken.lower()]
            if leaked_sp:
                reasons.append(f"speech_history_leak={leaked_sp}")

        trace_reused = bool(turn.get("prefer_trace_reuse") and "web_search" not in tools_used and not reasons)

        turn_results.append(
            {
                "id": f"{did}_t{idx}",
                "dialogue_id": did,
                "turn_index": idx,
                "category": cat,
                "question": q,
                "passed": len(reasons) == 0,
                "reasons": reasons,
                "route": ans.route,
                "tool_calls": ans.tool_calls,
                "trace_reused": trace_reused,
                "answer": disp,
                "speech_answer": spoken,
                "latency_ms": round(ans.llm_latency_ms + ans.tool_latency_ms + ans.reformat_latency_ms, 2),
                "ttft_ms": ans.ttft_ms,
                "react_steps": ans.react_steps,
                "completion_tokens": ans.completion_tokens or 0,
            }
        )
        history.append(
            ConversationTurn(
                user_pivot=q,
                assistant_pivot=disp,
                tool_calls=ans.tool_calls,
            )
        )
    return turn_results


def _unload_ollama(model_name: str) -> None:
    """Libère la VRAM Ollama entre deux modèles quantifiés."""
    import urllib.request

    try:
        req = urllib.request.Request(
            "http://localhost:11434/api/chat",
            data=json.dumps({"model": model_name, "messages": [], "keep_alive": 0}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            resp.read()
    except Exception:
        pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Agent (LLM + outils) Full vs Quantifié")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["full_qwen25_3b_fp16", "quant_ollama_qwen25_3b", "quant_ollama_qwen35_9b"],
        choices=["full_qwen25_3b_fp16", "quant_ollama_qwen25_3b", "quant_ollama_qwen35_9b", "quant_ollama_gemma4_e2b"],
    )
    parser.add_argument("--benchmark-file", default=str(Path(__file__).resolve().parent / "agent_benchmark.jsonl"))
    parser.add_argument("--multiturn", action="store_true", help="Évalue les dialogues multi-tour (agent_multiturn_benchmark.jsonl)")
    parser.add_argument("--web-mode", choices=["fixture", "live"], default="fixture")
    parser.add_argument("--allow-cpu-fallback", action="store_true")
    parser.add_argument("--output-dir", default=str(EVAL_RESULTS_DIR / "agent"))
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    if args.multiturn and args.benchmark_file == str(Path(__file__).resolve().parent / "agent_benchmark.jsonl"):
        args.benchmark_file = str(Path(__file__).resolve().parent / "agent_multiturn_benchmark.jsonl")
    cases = [json.loads(line) for line in Path(args.benchmark_file).read_text(encoding="utf-8").splitlines() if line.strip()]
    mode_lbl = "MULTI-TOUR" if args.multiturn else "MONO-TOUR"
    print(f"[AGENT {mode_lbl}] {len(cases)} {'dialogues' if args.multiturn else 'cas stratifiés'} chargés (web_mode={args.web_mode}).")

    for variant in args.variants:
        print(f"\n=== [AGENT {mode_lbl}] Variante : {variant} ===")
        llm, meta, skip_reason = build_agent_variant(variant, allow_cpu_fallback=args.allow_cpu_fallback)
        if llm is None:
            print(f"  [SKIP] {skip_reason}")
            summary = {
                "brick": "agent_multiturn" if args.multiturn else "agent",
                "status": "skipped",
                "skip_reason": skip_reason,
                "n_samples": 0,
                "model": meta,
                "metrics": {},
                "system": {},
            }
            prefix = f"agent_mt_{variant}" if args.multiturn else f"agent_{variant}"
            save_eval_artifacts(out_dir, prefix, summary, [])
            continue

        llm.load()
        # Warmup
        llm.generate("Reply with OK.", system_prompt="Reply with OK.")
        reset_gpu_peak()

        results: list[dict[str, Any]] = []
        if args.multiturn:
            for dialogue in cases:
                d_res = evaluate_multiturn_dialogue(llm, dialogue, web_mode=args.web_mode)
                results.extend(d_res)
                for r in d_res:
                    extra = " [trace_reused]" if r.get("trace_reused") else ""
                    status = f"PASS{extra}" if r["passed"] else f"FAIL({','.join(r['reasons'])})"
                    print(f"  - {r['id']:28s} [{r['category']:17s}] {status:38s} {r['latency_ms']:6.0f}ms")
        else:
            for case in cases:
                res = evaluate_case(llm, case, web_mode=args.web_mode)
                results.append(res)
                status = "PASS" if res["passed"] else f"FAIL({','.join(res['reasons'])})"
                print(f"  - {case['id']:22s} [{case['category']:20s}] {status:34s} {res['latency_ms']:6.0f}ms")

        def _rate(cat_filter: str | None = None) -> float | None:
            sub = [r for r in results if (cat_filter is None or r["category"] == cat_filter)]
            if not sub:
                return None
            return round(sum(1 for r in sub if r["passed"]) / len(sub), 4)

        lats = [r["latency_ms"] for r in results]
        ttfts = [r["ttft_ms"] for r in results if r["ttft_ms"] is not None]
        tot_tok = sum(r["completion_tokens"] for r in results)
        tot_s = sum(lats) / 1000.0

        if args.multiturn:
            dialogue_ids = list(dict.fromkeys(r["dialogue_id"] for r in results))
            full_diag_ok = sum(
                1 for did in dialogue_ids if all(r["passed"] for r in results if r["dialogue_id"] == did)
            )
            cats = sorted(set(r["category"] for r in results))
            metrics = {
                "overall_turn_pass_rate": _rate(None),
                "full_dialogue_pass_rate": round(full_diag_ok / max(1, len(dialogue_ids)), 4),
                "dialogues_passed": f"{full_diag_ok}/{len(dialogue_ids)}",
                "turns_passed": f"{sum(1 for r in results if r['passed'])}/{len(results)}",
                "trace_reuse_hits": sum(1 for r in results if r.get("trace_reused")),
                "by_category": {c: _rate(c) for c in cats},
                "avg_react_steps": round(sum(r["react_steps"] for r in results) / max(1, len(results)), 2),
            }
        else:
            metrics = {
                "overall_pass_rate": _rate(None),
                "generic_qa_pass_rate": _rate("generic_qa"),
                "calculator_pass_rate": _rate("calculator"),
                "datetime_pass_rate": _rate("datetime"),
                "grounded_web_pass_rate": _rate("grounded_web"),
                "geo_bias_filter_pass_rate": _rate("geo_bias_adversarial"),
                "private_mode_pass_rate": _rate("private_mode"),
                "speech_reformat_pass_rate": _rate("speech_reformat"),
                "avg_react_steps": round(sum(r["react_steps"] for r in results) / max(1, len(results)), 2),
            }

        summary = {
            "brick": "agent_multiturn" if args.multiturn else "agent",
            "status": "ok",
            "web_mode": args.web_mode,
            "n_samples": len(results),
            "model": meta,
            "metrics": metrics,
            "system": {
                "latency_ms": summarize_numeric(lats),
                "ttft_ms": summarize_numeric(ttfts),
                "completion_tokens_per_sec": round(tot_tok / max(1e-6, tot_s), 1),
                "peak_vram_mb": get_gpu_peak_mb(),
                "rss_mb": get_rss_mb(),
            },
        }
        results_sorted = sorted(results, key=lambda r: (r["passed"], -r["latency_ms"]))
        prefix = f"agent_mt_{variant}" if args.multiturn else f"agent_{variant}"
        save_eval_artifacts(out_dir, prefix, summary, results_sorted)

        m = summary["metrics"]
        sy = summary["system"]
        if args.multiturn:
            print(
                f"  ==> [{variant} MULTI-TOUR] TURNS={m['turns_passed']} ({m['overall_turn_pass_rate']:.1%}) "
                f"DIALOGUES={m['dialogues_passed']} ({m['full_dialogue_pass_rate']:.1%}) "
                f"trace_reuse={m['trace_reuse_hits']} p50={sy['latency_ms']['p50']:.0f}ms"
            )
        else:
            print(
                f"  ==> [{variant}] OVERALL={m['overall_pass_rate']:.1%} "
                f"generic={m['generic_qa_pass_rate']:.1%} calc={m['calculator_pass_rate']:.1%} "
                f"web={m['grounded_web_pass_rate']:.1%} geo_adv={m['geo_bias_filter_pass_rate']:.1%} "
                f"priv={m['private_mode_pass_rate']:.1%} speech={m['speech_reformat_pass_rate']:.1%} "
                f"p50={sy['latency_ms']['p50']:.0f}ms"
            )

        llm.unload()
        if isinstance(llm, OllamaLLMAdapter):
            _unload_ollama(llm.cfg.model)
        free_memory()

    print(f"\n[AGENT] Résultats écrits dans : {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
