"""TACO (Ren et al., 2026): self-evolving rule-based terminal-output compression.

Drives the vendored TACO package (ccbench/methods_vendor/taco, unmodified
upstream code) the way Terminus-2 does in the official repo
(terminus_2.py: run() self-evo init, _smart_compress, per-episode feedback):

  * task start: CompressionPlanner selects/modifies/creates rules from the
    experiment-level rule pool (RuleCache), seeded with TACO's seed rules;
  * every bash observation: SafeOutputFilter rule chain, optional tier-2 LLM
    compression, uncovered-big-output detection -> RuleEvolver.spawn_new;
  * every agent reply: complaint detection -> spawn_replacement, else
    boost_confidence;
  * trial end: rules written back to the pool, so later trials reuse them.

The rule-evolution LLM is the target model. Its calls are tagged
``taco_gen`` (planner/evolver: the one-time cost E_gen for N*) or ``taco_llm``
(per-output tier-2 compression), separately from the agent's own calls.

Port notes: TACO compresses terminal output, so only OpenCode's ``bash`` tool
results are processed. Upstream calls ``detect_complaint`` with only the
agent's structured ``compression_feedback`` field (terminus_2.py:1558); OpenCode
has no such field, so the same call is made with it empty. Complaint-driven
replacement therefore never fires (as upstream whenever the agent leaves the
field empty); rule evolution happens through uncovered-output spawning and
confidence boosting, exactly as upstream.
"""

from __future__ import annotations

import json
import re
import time

from ccbench.config import TACO as CFG
from ccbench.methods_vendor.taco.compression import (
    CompressionPlanner,
    DynamicCompressionFilter,
    FeedbackCollector,
    RuleCache,
    RuleEvolver,
    SelfEvoLogger,
)
from ccbench.methods_vendor.taco.filter_prompts import get_compress_prompt
from ccbench.methods_vendor.taco.module.client import LLMClient
from ccbench.methods_vendor.taco.output_filter import FilterConfig, SafeOutputFilter
from ccbench.proxy import messages as M
from ccbench.proxy.methods.observation import ObservationCompressor


class _TacoClient(LLMClient):
    """LLMClient that targets vLLM with no-think settings and logs each call."""

    def __init__(self, method: "Taco"):
        spec = method.ctx.model
        super().__init__(base_url=f"{method.ctx.upstream_url}/v1", api_key="none",
                         model_name=spec.key, timeout=180, max_retries=2)
        self._method = method
        self.kind = "taco_gen"

    def chat_with_usage(self, *args, **kwargs):
        spec = self._method.ctx.model
        extra = dict(kwargs.pop("extra_body", None) or {})
        extra.update(spec.no_think)
        kwargs["extra_body"] = extra
        t0 = time.time()
        try:
            content, usage = super().chat_with_usage(*args, **kwargs)
        except Exception as e:
            self._method._record(kind=self.kind, t0=t0, t1=time.time(), target="vllm",
                                 error=repr(e)[:500])
            raise
        self._method._record(kind=self.kind, t0=t0, t1=time.time(), target="vllm",
                             prompt_tokens=usage.get("prompt_tokens", 0),
                             completion_tokens=usage.get("completion_tokens", 0))
        return content, usage


def _parse_llm_json(text: str) -> dict:
    """terminus_2._parse_llm_json_output."""
    for candidate in (text, re.sub(r"```", "", re.sub(r"```json\s*", "", text, flags=re.I)).strip()):
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass
    m = re.search(r"(\{.*\})", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass
    return {"is_redundant": False, "status": "success", "summary": text}


class Taco(ObservationCompressor):
    name = "taco"

    def __init__(self, ctx):
        super().__init__(ctx)
        self.client = _TacoClient(self)
        self.filter = SafeOutputFilter(config=FilterConfig())
        self.evo_logger = SelfEvoLogger(ctx.trial_dir / "taco")
        self.pool = RuleCache(cache_path=ctx.run_dir / "taco_rules_cache.json")
        self.feedback = FeedbackCollector(evo_logger=self.evo_logger)
        self.evolver = RuleEvolver(self.client, evo_logger=self.evo_logger)
        self.rules: list = []
        self.instruction = ""
        self.initialised = False
        self.episode = 0
        self.seen_assistants = 0
        self.stats.update(rules_initial=0, rules_spawned=0, complaints=0, llm_compress=0)

    # -- task start ----------------------------------------------------------
    def _init_plan(self, messages: list[dict]) -> None:
        self.initialised = True
        self.instruction = M.task_instruction(messages)
        cached = self.pool.load(CFG["task_category"])
        self.client.kind = "taco_gen"
        planner = CompressionPlanner(self.client, evo_logger=self.evo_logger)
        plan = planner.generate_plan(instruction=self.instruction,
                                     task_category=CFG["task_category"],
                                     terminal_state="", cached_rules=cached)
        active = list(plan.all_active_rules())
        for rid in plan.selected_rule_ids:
            for cr in cached:
                if cr.rule_id == rid:
                    active.append(cr.model_copy(deep=True))
                    break
        for rule in active:
            self.filter.add_filter(DynamicCompressionFilter(rule))
        self.rules = active
        self.stats["rules_initial"] = len(active)

    def _find_rule(self, rule_id: str):
        clean = rule_id.replace("dynamic_", "", 1)
        for r in self.rules:
            if r.rule_id == clean:
                return r
        return None

    def _add_rule(self, rule) -> None:
        self.filter.add_filter(DynamicCompressionFilter(rule))
        self.rules.append(rule)
        self.stats["rules_spawned"] += 1

    # -- per-episode feedback on the agent's latest reply(s) -----------------
    def _feedback(self, messages: list[dict]) -> None:
        assistants = [m for m in messages if m.get("role") == "assistant"]
        for msg in assistants[self.seen_assistants:]:
            self.episode += 1
            signal = self.feedback.detect_complaint(
                episode=self.episode, agent_response=M.get_text(msg),
                compression_feedback="")
            self.client.kind = "taco_gen"
            if signal:
                self.stats["complaints"] += 1
                for rid in signal.rules_applied:
                    old = self._find_rule(rid)
                    if old:
                        new = self.evolver.spawn_replacement(old, signal)
                        if new:
                            self._add_rule(new)
            elif self.feedback._last_rules_applied:
                self.evolver.boost_confidence(self.rules, self.feedback._last_rules_applied)
        self.seen_assistants = len(assistants)

    def before_observations(self, messages: list[dict]) -> None:
        if not self.initialised:
            self._init_plan(messages)
        self._feedback(messages)

    # -- _smart_compress -----------------------------------------------------
    def _llm_compress(self, output: str, command: str, kind: str) -> str:
        ctx = self.instruction[:500] + ("..." if len(self.instruction) > 500 else "")
        prompt = get_compress_prompt(kind).format(
            command=command or "(Empty/Wait Command)", terminal_output=output, task_instruction=ctx)
        self.client.kind = "taco_llm"
        self.stats["llm_compress"] += 1
        try:
            response, _ = self.client.chat_with_usage(user_content=prompt)
        except Exception:
            return output
        parsed = _parse_llm_json(response)
        if not parsed.get("is_safe_to_compress", False) or parsed.get("has_error", False):
            return output
        return parsed.get("summary", output)

    def compress_one(self, r: M.ToolResult, messages: list[dict]) -> str | None:
        if r.tool != "bash":
            return None
        raw, command = r.text, M.command_string(r.tool, r.args)
        fr = self.filter.process(raw, command)
        if fr.is_redundant or not fr.need_llm_compress:
            result = fr.output
        else:
            result = self._llm_compress(fr.output, command, fr.llm_compress_type)

        dynamic = [f for f in fr.applied_filters if f.startswith("dynamic_")]
        self.feedback.record_compression(episode=self.episode, command=command,
                                         raw_output=raw, compressed_output=result,
                                         rules_applied=dynamic)
        signal = self.feedback.detect_uncovered(episode=self.episode, command=command,
                                                raw_output=raw, rules_applied=dynamic,
                                                threshold=CFG["uncovered_threshold"])
        if signal:
            self.client.kind = "taco_gen"
            new = self.evolver.spawn_new(signal, self.instruction)
            if new:
                self._add_rule(new)

        if len(result) < len(raw) * 0.8:
            result = (f"[Terminal output compressed: {len(raw)} → {len(result)} chars. "
                      f"If you need specific information that appears missing, state what you need.]\n\n"
                      + result)
        return result

    def finish(self, accept: bool = True) -> dict:
        if self.rules:
            self.evo_logger.log_final_state([r.model_dump() for r in self.rules])
            if accept:  # only valid trials feed the shared rule pool
                self.pool.save(CFG["task_category"], self.rules)
        out = super().finish(accept)
        out["rules_final"] = len(self.rules)
        return out
