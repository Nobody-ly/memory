#!/usr/bin/env python3
"""Run prompt-based REALTALK Table 2 user-modeling baselines on all 519 messages.

Supports 5 methods spanning all 3 user-modeling families:
  1. memory  : Memory-Based User Modeling (flat textual historical memory from Ca)
  2. rag     : Memory-Based User Modeling (top-6 retrieved historical Ca exchanges)
  3. phf     : Structured User Modeling (Practice-Habitus-Field; Wang et al., 2026)
  4. aum     : Structured User Modeling (5-layer Atomic User Model + budgeted
               field retrieval; Sankar et al., 2026)
  5. humanlm : Latent State Modeling (turn-level 6-dimension latent state alignment:
               Belief, Goal, Value, Stance, Emotion, Communication Style -> response;
               Wu et al., 2026)

All methods share:
  - exact same REALTALK Table 8 splits (10 speakers, Ca/Cb first 3 sessions, 519 targets)
  - exact same causal history H_t (strictly prior real turns, no future leakage)
  - exact same backbone model (deepseek-v4-flash-0731, thinking disabled)
  - exact same generation decoding (temperature=0.6, top_p=0.9, max_tokens=300)
  - exact same REALTALK Appendix D.1 speaker contract
"""

from __future__ import annotations

import argparse
import importlib
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any


GEN_SYSTEM = """You are {speaker}. Continue the conversation.
Stay true to {speaker}'s voice, perspective, and natural messaging style as shown in the user model and conversation history.
Output only the message, not the speaker name."""

MEMORY_USER_TMPL = """HISTORICAL USER MEMORY FOR {speaker} (from prior conversations):
{memory_block}

REAL CONVERSATION HISTORY BEFORE YOUR NEXT MESSAGE:
{history}

CURRENT SESSION: {current_session}
YOU HAVE ALREADY SPOKEN IN THIS SESSION: {target_spoke_in_current_session}

Using {speaker}'s historical memory and the conversation history, write {speaker}'s next natural message."""

RAG_USER_TMPL = """RETRIEVED RELEVANT HISTORICAL EXCHANGES FOR {speaker} (from prior conversations):
{rag_block}

REAL CONVERSATION HISTORY BEFORE YOUR NEXT MESSAGE:
{history}

CURRENT SESSION: {current_session}
YOU HAVE ALREADY SPOKEN IN THIS SESSION: {target_spoke_in_current_session}

Using the retrieved historical exchanges and the conversation history, write {speaker}'s next natural message."""

PHF_USER_TMPL = """HIERARCHICAL USER MODEL FOR {speaker} (Practice-Habitus-Field):
{phf_block}

REAL CONVERSATION HISTORY BEFORE YOUR NEXT MESSAGE:
{history}

CURRENT SESSION: {current_session}
YOU HAVE ALREADY SPOKEN IN THIS SESSION: {target_spoke_in_current_session}

Using {speaker}'s hierarchical Practice-Habitus-Field user model and the conversation history, write {speaker}'s next natural message."""

AUM_USER_TMPL = """ATOMIC USER MODEL FOR {speaker} (Relevant Fields Across 5 Layers):
{aum_block}

REAL CONVERSATION HISTORY BEFORE YOUR NEXT MESSAGE:
{history}

CURRENT SESSION: {current_session}
YOU HAVE ALREADY SPOKEN IN THIS SESSION: {target_spoke_in_current_session}

Using {speaker}'s Atomic User Model and the conversation history, write {speaker}'s next natural message."""

HUMANLM_STATE_SYSTEM = """You are implementing HumanLM latent state alignment (Wu et al., 2026) for user simulation.
Before generating a response as the target speaker, infer the target speaker's current internal latent state
along six psychologically grounded dimensions across four aspects:
1. Cognitive Aspect:
   - belief: what the speaker currently believes to be true in this situation
   - goal: what the speaker wants to achieve in their next message
2. Normative Aspect:
   - value: what personal values or priorities are salient right now
   - stance: the speaker's specific position or attitude toward the current topic/partner
3. Affective Aspect:
   - emotion: how the speaker feels right now (and intensity)
4. Linguistic Aspect:
   - communication_style: how the speaker will phrase, structure, and pace their next message
Ground every dimension in the speaker's historical profile and the causal conversation history.
Return ONLY a valid JSON object with keys: belief, goal, value, stance, emotion, communication_style."""

HUMANLM_STATE_USER_TMPL = """TARGET SPEAKER: {speaker}

SPEAKER HISTORICAL ANCHOR (from prior conversations):
{anchor_block}

REAL CONVERSATION HISTORY BEFORE {speaker}'S NEXT MESSAGE:
{history}

CURRENT SESSION: {current_session}
{speaker} HAS ALREADY SPOKEN IN THIS SESSION: {target_spoke_in_current_session}

Infer {speaker}'s current 6-dimension latent state JSON for this turn. Return JSON only."""

HUMANLM_GEN_USER_TMPL = """SPEAKER HISTORICAL ANCHOR FOR {speaker}:
{anchor_block}

INFERRED CURRENT LATENT STATE FOR {speaker} (HumanLM State Alignment):
{state_block}

REAL CONVERSATION HISTORY BEFORE YOUR NEXT MESSAGE:
{history}

CURRENT SESSION: {current_session}
YOU HAVE ALREADY SPOKEN IN THIS SESSION: {target_spoke_in_current_session}

Realize {speaker}'s next natural message aligned with the inferred latent state (belief, goal, value, stance, emotion, and communication style)."""


def parse_json_obj(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I).strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", text, flags=re.S)
    if m:
        obj = json.loads(m.group(0))
        if isinstance(obj, dict):
            return obj
    return {"raw_state": text[:400]}


def format_memory(prof: dict[str, Any]) -> str:
    lines = ["Memories:"]
    for item in prof.get("memory_items", []):
        lines.append(f"- {item}")
    notes = prof.get("observed_style_notes", [])
    if notes:
        lines.append("Observed style:")
        for n in notes:
            lines.append(f"- {n}")
    return "\n".join(lines)


def format_rag(chunks: list[dict[str, Any]]) -> str:
    if not chunks:
        return "(none)"
    return "\n".join(f"{idx}. {c['text']}" for idx, c in enumerate(chunks, 1))


def format_phf(prof: dict[str, Any]) -> str:
    return json.dumps(
        {
            "Practice (episodic behaviors)": prof.get("practice", {}),
            "Habitus (stable dispositions)": prof.get("habitus", {}),
            "Field (shared peer regularities)": prof.get("field", {}),
        },
        ensure_ascii=False,
        indent=2,
    )


def format_aum(selected_fields: list[dict[str, Any]]) -> str:
    if not selected_fields:
        return "(none)"
    by_layer: dict[str, list[str]] = {}
    for f in selected_fields:
        by_layer.setdefault(f["layer"], []).append(f"- {f['field']}: {f['value']}")
    lines = []
    for layer, entries in by_layer.items():
        lines.append(f"[{layer}]")
        lines.extend(entries)
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--repo",
        type=Path,
        default=Path("/amax/xidian_ty/Ly/personaemp-exp2/releases/exp2-realtalk-v9-code"),
    )
    ap.add_argument(
        "--frozen",
        type=Path,
        default=Path("/amax/xidian_ty/Ly/personaemp-exp2/v9-judge-align-work/base-v9-frozen"),
    )
    ap.add_argument("--profiles-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--method", choices=("memory", "rag", "phf", "aum", "humanlm"), required=True)
    ap.add_argument(
        "--ids-file",
        type=Path,
        default=Path("/amax/xidian_ty/Ly/personaemp-exp2/v9-judge-align-work/probe/all519_ids.json"),
    )
    ap.add_argument("--model", default="deepseek-v4-flash-0731")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    sys.path.insert(0, str(args.repo))
    ours = importlib.import_module("src.experiments.realtalk_ours")
    proto = importlib.import_module("src.experiments.exp1_protocol")
    utils = importlib.import_module("src.utils")

    ds = args.frozen / "dataset"
    records: dict[str, dict] = {}
    for line in (args.frozen / "local" / "results_with_local_metrics.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            records[r["result_id"]] = r

    speakers = sorted({r["speaker"] for r in records.values()}, key=ours._split_order)
    points: dict[str, tuple[dict, str]] = {}
    for sp in speakers:
        for split in proto.select_realtalk_splits(ds, speaker_filter=[sp]):
            chat = utils.load_json(str(ds / split["test_chat"]))
            for p in proto.build_message_level_points(
                chat, split["speaker"], test_sessions=3, merge_adjacent_bubbles=True
            ):
                points[f"{ours._speaker_id(split['speaker'])}:{p['sample_id']}"] = (p, split["speaker"])

    ids = json.loads(args.ids_file.read_text(encoding="utf-8"))
    if args.limit:
        ids = ids[: args.limit]

    # Load method-specific profile artifact
    mem_profiles = (
        json.loads((args.profiles_dir / "memory_profiles.json").read_text(encoding="utf-8"))
        if args.method == "memory"
        else {}
    )
    rag_retrieved = (
        json.loads((args.profiles_dir / "rag_retrieved.json").read_text(encoding="utf-8"))
        if args.method == "rag"
        else {}
    )
    phf_profiles = (
        json.loads((args.profiles_dir / "phf_profiles.json").read_text(encoding="utf-8"))
        if args.method == "phf"
        else {}
    )
    aum_selected = (
        json.loads((args.profiles_dir / "aum_selected.json").read_text(encoding="utf-8"))
        if args.method == "aum"
        else {}
    )
    humanlm_profiles = (
        json.loads((args.profiles_dir / "humanlm_profiles.json").read_text(encoding="utf-8"))
        if args.method == "humanlm"
        else {}
    )

    backend = ours._backend_from_env(args.model)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / "generated.jsonl"

    done: dict[str, dict] = {}
    if out_path.exists():
        valid_lines = []
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                o = json.loads(line)
                if o.get("generated_message") and not o.get("error"):
                    done[o["result_id"]] = o
                    valid_lines.append(line)
        # Compact file to keep only valid completed records before resuming
        out_path.write_text(("\n".join(valid_lines) + "\n") if valid_lines else "", encoding="utf-8")

    todo = [i for i in ids if i not in done]
    print(
        f"[{args.method}] ids={len(ids)} already_done={len(done)} todo={len(todo)} "
        f"workers={args.workers} model={args.model}",
        flush=True,
    )

    lock = threading.Lock()
    fh = out_path.open("a", encoding="utf-8")
    counter = {"n": 0, "err": 0}
    started = time.time()

    def work(rid: str) -> dict[str, Any]:
        point, spk = points[rid]
        ctx = point["context_turns"]
        history = ours._turns_with_session_boundaries(ctx) if ctx else "(conversation start — no prior messages)"
        spoke_in_sess = ours._target_spoke_in_session(ctx, spk, point["target_session"])
        sys_prompt = GEN_SYSTEM.format(speaker=spk)

        extra_meta: dict[str, Any] = {}
        state_tokens_p = 0
        state_tokens_c = 0
        state_lat = 0.0

        try:
            if args.method == "memory":
                usr_prompt = MEMORY_USER_TMPL.format(
                    speaker=spk,
                    memory_block=format_memory(mem_profiles[spk]["profile"]),
                    history=history,
                    current_session=point["target_session"],
                    target_spoke_in_current_session=spoke_in_sess,
                )
            elif args.method == "rag":
                usr_prompt = RAG_USER_TMPL.format(
                    speaker=spk,
                    rag_block=format_rag(rag_retrieved[rid]),
                    history=history,
                    current_session=point["target_session"],
                    target_spoke_in_current_session=spoke_in_sess,
                )
            elif args.method == "phf":
                usr_prompt = PHF_USER_TMPL.format(
                    speaker=spk,
                    phf_block=format_phf(phf_profiles[spk]["profile"]),
                    history=history,
                    current_session=point["target_session"],
                    target_spoke_in_current_session=spoke_in_sess,
                )
            elif args.method == "aum":
                usr_prompt = AUM_USER_TMPL.format(
                    speaker=spk,
                    aum_block=format_aum(aum_selected[rid]),
                    history=history,
                    current_session=point["target_session"],
                    target_spoke_in_current_session=spoke_in_sess,
                )
            elif args.method == "humanlm":
                anchor_block = json.dumps(
                    humanlm_profiles[spk]["profile"], ensure_ascii=False, indent=2
                )
                state_user = HUMANLM_STATE_USER_TMPL.format(
                    speaker=spk,
                    anchor_block=anchor_block,
                    history=history,
                    current_session=point["target_session"],
                    target_spoke_in_current_session=spoke_in_sess,
                )
                st_res = backend.chat(
                    HUMANLM_STATE_SYSTEM,
                    state_user,
                    temperature=0.2,
                    top_p=0.9,
                    max_tokens=450,
                    enable_thinking=False,
                )
                state_obj = parse_json_obj(st_res.content)
                state_tokens_p = st_res.prompt_tokens
                state_tokens_c = st_res.completion_tokens
                state_lat = st_res.latency_seconds
                extra_meta["latent_state"] = state_obj
                usr_prompt = HUMANLM_GEN_USER_TMPL.format(
                    speaker=spk,
                    anchor_block=anchor_block,
                    state_block=json.dumps(state_obj, ensure_ascii=False, indent=2),
                    history=history,
                    current_session=point["target_session"],
                    target_spoke_in_current_session=spoke_in_sess,
                )
            else:
                raise ValueError(args.method)

            res = backend.chat(
                sys_prompt,
                usr_prompt,
                temperature=0.6,
                top_p=0.9,
                max_tokens=300,
                enable_thinking=False,
            )
            msg = ours._normalize_generated_message(res.content, spk)
            out = {
                "result_id": rid,
                "speaker": spk,
                "arm": args.method,
                "generated_message": msg,
                "raw": res.content,
                "model": res.model,
                "prompt_tokens": res.prompt_tokens + state_tokens_p,
                "completion_tokens": res.completion_tokens + state_tokens_c,
                "latency_seconds": round(res.latency_seconds + state_lat, 4),
                "error": None,
            }
            out.update(extra_meta)
            return out
        except Exception as exc:  # noqa: BLE001
            return {
                "result_id": rid,
                "speaker": spk,
                "arm": args.method,
                "generated_message": None,
                "error": f"{type(exc).__name__}: {exc}",
            }

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for fut in as_completed([pool.submit(work, i) for i in todo]):
            item = fut.result()
            with lock:
                counter["n"] += 1
                if item.get("error"):
                    counter["err"] += 1
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
                fh.flush()
                if counter["n"] % 25 == 0 or counter["n"] == len(todo):
                    rate = counter["n"] / max(1e-6, time.time() - started)
                    eta = (len(todo) - counter["n"]) / rate
                    print(
                        f"[{args.method}] {counter['n']}/{len(todo)} err={counter['err']} "
                        f"{rate:.2f}/s eta={eta:.0f}s",
                        flush=True,
                    )
    fh.close()

    rows = [json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    ok = sum(1 for r in rows if r.get("generated_message") and not r.get("error"))
    errs = sum(1 for r in rows if r.get("error"))
    print(
        f"[{args.method}] DONE total_rows={len(rows)} ok={ok} errors={errs} "
        f"elapsed={time.time()-started:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
