#!/usr/bin/env python3
"""Build Ca-only user representations for the 5 Reviewer-3 REALTALK baselines.

Methods covered here (all strictly built from each speaker's paper-assigned Ca
first 3 sessions, matching the exact Ca budget of Ours V9):
  - memory   : flat textual memory of user facts, preferences, and experiences
  - phf      : Practice-Habitus-Field hierarchical user model (Wang et al., 2026)
               Stage 1 extracts individual Practice + Habitus from Ca;
               Stage 2 (--phase phf_field) distills collaborative Field from the
               top-3 most similar peer speakers' Ca-only profiles (strictly
               excluding self and the speaker's Cb test partner).
  - aum      : 5-layer Atomic User Model (Sankar et al., 2026):
               Core Identity, Psychological, Cognitive & Experiential,
               Behavioral, Social-Contextual + Cross-Shell markers.
  - humanlm  : concise Ca speaker anchor used alongside turn-level 6-dimension
               latent state alignment (Belief, Goal, Value, Stance, Emotion,
               Communication Style; Wu et al., 2026).

(RAG uses raw Ca exchanges directly via dense retrieval in build_retrieval.py.)
"""

from __future__ import annotations

import argparse
import importlib
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any


MEMORY_SYSTEM = """You are building a flat textual user memory bank from prior conversation logs.
Extract observable user facts, personal preferences, hobbies/interests, relationships, daily routines,
past experiences, recurring topics, and typical casual wording/tone strictly grounded in the target
speaker's own messages. Do not invent facts or copy the partner's life details onto the target speaker.
Return ONLY a valid JSON object matching this structure:
{
  "memory_items": ["concise factual or preference memory bullet grounded in target messages", ...],
  "observed_style_notes": ["brief note on casual tone, punctuation, or message length", ...]
}"""

MEMORY_USER = """TARGET SPEAKER: {speaker}
SOURCE: First 3 sessions of {speaker}'s historical conversation (Ca).

CONVERSATION LOG:
{ca_text}

Extract 12 to 20 concise, non-redundant flat memory items and 3 to 5 brief style notes for {speaker}.
Return JSON only."""


PHF_STAGE1_SYSTEM = """You are implementing the Practice-Habitus-Field (PHF) hierarchical user modeling
framework (Wang et al., Beyond Isolated Behaviors) from a user's historical conversations.
Extract the first two individual levels strictly grounded in the target speaker's own messages:
1. Practice (Episodic Practice): recurring atomic conversational behaviors, typical dialogue moves
   (e.g., how they open, react, ask follow-up questions, share updates, use humor/emojis), and
   concrete behavioral examples observed across turns.
2. Habitus (Dispositional Habitus): temporally accumulated, stable personal dispositions, enduring
   attitudes, interpersonal orientation, emotional expression habits, and communication cadence
   distilled across sessions.
Do not copy the conversation partner's attributes onto the target speaker.
Return ONLY a valid JSON object:
{
  "practice": {
    "recurring_behaviors": ["..."],
    "turn_taking_moves": ["..."],
    "expressive_patterns": ["..."]
  },
  "habitus": {
    "stable_dispositions": ["..."],
    "interpersonal_orientation": "...",
    "affective_tendencies": "...",
    "communication_cadence": "..."
  }
}"""

PHF_STAGE1_USER = """TARGET SPEAKER: {speaker}
SOURCE: First 3 sessions of {speaker}'s historical conversation (Ca).

CONVERSATION LOG:
{ca_text}

Construct the Practice and Habitus levels for {speaker}. Return JSON only."""


PHF_FIELD_SYSTEM = """You are completing the third level — Collaborative Field — of the
Practice-Habitus-Field (PHF) hierarchical user modeling framework (Wang et al., Beyond Isolated Behaviors).
Given a target speaker's Practice and Habitus alongside the Practice and Habitus profiles of behaviorally
similar peer speakers from the same conversational domain, synthesize the shared Field: collective
behavioral regularities, shared social/conversational norms, and common interaction patterns shared by
this behavioral group. Keep claims concise, grounded, and non-generic.
Return ONLY a valid JSON object:
{
  "shared_behavioral_regularities": ["..."],
  "conversational_norms": ["..."],
  "group_alignment_summary": "..."
}"""

PHF_FIELD_USER = """TARGET SPEAKER: {speaker}

TARGET SPEAKER PRACTICE & HABITUS:
{target_ph}

SIMILAR PEER SPEAKERS' PRACTICE & HABITUS (from separate historical logs):
{peer_phs}

Distill the Collaborative Field level for {speaker}. Return JSON only."""


AUM_SYSTEM = """You are constructing a five-layer Atomic User Model (AUM; Sankar et al., 2026)
categorized by stability and observability, strictly grounded in the target speaker's own messages
from their historical conversation. Leave a field as an empty string "" if the conversation provides
insufficient evidence rather than guessing.
The 5 layers + cross-shell markers are:
- core_identity (Tier 0, highest stability, private):
    core_values, fundamental_beliefs, identity_anchors, moral_framework, existential_orientation
- psychological_layer (Shell 1):
    trait_tendencies, emotional_baselines, coping_mechanisms
- cognitive_experiential_layer (Shell 2):
    mental_models, domain_expertise, experiential_priors
- behavioral_layer (Shell 3):
    communication_style, workflow_rhythms, habitual_heuristics
- social_contextual_layer (Shell 4, highest observability):
    relational_stances, collaboration_preferences, contextual_masks
- cross_shell:
    internal_conflicts, authenticity_markers
Each field value must be a concise, human-readable, scrutably grounded string (1-2 sentences max).
Do not attribute the conversation partner's traits to the target speaker.
Return ONLY a valid JSON object with those exact top-level keys and nested field keys."""

AUM_USER = """TARGET SPEAKER: {speaker}
SOURCE: First 3 sessions of {speaker}'s historical conversation (Ca).

CONVERSATION LOG:
{ca_text}

Construct the 5-layer Atomic User Model (AUM) JSON for {speaker}. Return JSON only."""


HUMANLM_ANCHOR_SYSTEM = """You are summarizing a user's historical conversation into a concise
speaker background and expression anchor for state-aligned user simulation (HumanLM; Wu et al., 2026).
Capture strictly grounded background context, recurring interests/values, typical emotional tone,
and linguistic/message-length style observed in the target speaker's own messages. Do not invent facts.
Return ONLY a valid JSON object:
{
  "background_and_interests": ["..."],
  "core_values_and_beliefs": ["..."],
  "typical_emotional_tone": "...",
  "linguistic_and_pacing_style": "..."
}"""

HUMANLM_ANCHOR_USER = """TARGET SPEAKER: {speaker}
SOURCE: First 3 sessions of {speaker}'s historical conversation (Ca).

CONVERSATION LOG:
{ca_text}

Build the concise speaker anchor JSON for {speaker}. Return JSON only."""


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
    raise ValueError(f"Could not parse JSON object from: {text[:240]!r}")


def chat_json(backend: Any, system: str, user: str, max_tokens: int = 1200) -> dict[str, Any]:
    last_err: Exception | None = None
    prompt = user
    for attempt in range(3):
        res = backend.chat(
            system,
            prompt,
            temperature=0.2,
            top_p=0.9,
            max_tokens=max_tokens,
            enable_thinking=False,
        )
        try:
            return parse_json_obj(res.content)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            prompt = (
                user
                + "\n\nIMPORTANT: Your previous output was not valid JSON. "
                "Return ONLY a single valid JSON object with no markdown fences or extra text."
            )
    raise RuntimeError(f"JSON extraction failed after 3 attempts: {last_err}")


def load_ca_texts(dataset_dir: Path, repo_dir: Path) -> list[dict[str, Any]]:
    sys.path.insert(0, str(repo_dir))
    proto = importlib.import_module("src.experiments.exp1_protocol")
    ps = importlib.import_module("src.experiments.persona_simulation")
    ours = importlib.import_module("src.experiments.realtalk_ours")
    utils = importlib.import_module("src.utils")

    items = []
    for split in proto.select_realtalk_splits(dataset_dir):
        ca_chat = utils.load_json(str(dataset_dir / split["train_chat"]))
        cb_chat = utils.load_json(str(dataset_dir / split["test_chat"]))
        first3 = set(ps.session_keys(ca_chat)[:3])
        ca_turns = [
            t
            for t in proto.protocol_turns(ca_chat, merge_adjacent_bubbles=True)
            if t["session_id"] in first3
        ]
        cb_speakers = proto.message_speakers(cb_chat)
        partner = [s for s in cb_speakers if s.casefold() != split["speaker"].casefold()][0]
        items.append({
            "speaker": split["speaker"],
            "train_chat": split["train_chat"],
            "test_chat": split["test_chat"],
            "cb_partner": partner,
            "ca_text": ours._turns_with_session_boundaries(ca_turns),
            "ca_turn_count": len(ca_turns),
        })
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--repo",
        type=Path,
        default=Path("/amax/xidian_ty/Ly/personaemp-exp2/releases/exp2-realtalk-v9-code"),
    )
    ap.add_argument(
        "--dataset",
        type=Path,
        default=Path("/amax/xidian_ty/Ly/personaemp-exp2/v9-judge-align-work/base-v9-frozen/dataset"),
    )
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model", default="deepseek-v4-flash-0731")
    ap.add_argument("--phase", choices=("stage1", "phf_field"), default="stage1")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    sys.path.insert(0, str(args.repo))
    ours = importlib.import_module("src.experiments.realtalk_ours")
    backend = ours._backend_from_env(args.model)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    splits = load_ca_texts(args.dataset, args.repo)

    if args.phase == "stage1":
        specs = [
            ("memory_profiles.json", MEMORY_SYSTEM, MEMORY_USER, 1000),
            ("phf_stage1.json", PHF_STAGE1_SYSTEM, PHF_STAGE1_USER, 1000),
            ("aum_profiles.json", AUM_SYSTEM, AUM_USER, 1400),
            ("humanlm_profiles.json", HUMANLM_ANCHOR_SYSTEM, HUMANLM_ANCHOR_USER, 800),
        ]
        for fname, sys_p, usr_t, max_tok in specs:
            out_path = args.out_dir / fname
            existing = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
            todo = [s for s in splits if s["speaker"] not in existing]
            print(f"[{fname}] total={len(splits)} todo={len(todo)} model={args.model}", flush=True)
            t0 = time.time()

            def run_one(item: dict[str, Any]):
                usr = usr_t.format(speaker=item["speaker"], ca_text=item["ca_text"])
                obj = chat_json(backend, sys_p, usr, max_tokens=max_tok)
                return item["speaker"], {
                    "speaker": item["speaker"],
                    "train_chat": item["train_chat"],
                    "cb_partner": item["cb_partner"],
                    "model": args.model,
                    "profile": obj,
                }

            with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
                for fut in as_completed([pool.submit(run_one, s) for s in todo]):
                    spk, rec = fut.result()
                    existing[spk] = rec
                    out_path.write_text(
                        json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8"
                    )
                    print(f"  [{fname}] done {spk}", flush=True)
            print(f"[{fname}] finished in {time.time()-t0:.1f}s", flush=True)

    elif args.phase == "phf_field":
        s1_path = args.out_dir / "phf_stage1.json"
        nb_path = args.out_dir / "phf_neighbors.json"
        out_path = args.out_dir / "phf_profiles.json"
        s1 = json.loads(s1_path.read_text(encoding="utf-8"))
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        existing = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
        todo = [s for s in splits if s["speaker"] not in existing]
        print(f"[phf_profiles.json] total={len(splits)} todo={len(todo)}", flush=True)

        def run_field(item: dict[str, Any]):
            spk = item["speaker"]
            peers = nb[spk]
            peer_blob = {p["speaker"]: s1[p["speaker"]]["profile"] for p in peers}
            usr = PHF_FIELD_USER.format(
                speaker=spk,
                target_ph=json.dumps(s1[spk]["profile"], ensure_ascii=False, indent=2),
                peer_phs=json.dumps(peer_blob, ensure_ascii=False, indent=2),
            )
            field_obj = chat_json(backend, PHF_FIELD_SYSTEM, usr, max_tokens=800)
            full_profile = {
                "practice": s1[spk]["profile"].get("practice", {}),
                "habitus": s1[spk]["profile"].get("habitus", {}),
                "field": field_obj,
                "field_peer_speakers": [p["speaker"] for p in peers],
            }
            return spk, {
                "speaker": spk,
                "train_chat": item["train_chat"],
                "cb_partner": item["cb_partner"],
                "model": args.model,
                "profile": full_profile,
            }

        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            for fut in as_completed([pool.submit(run_field, s) for s in todo]):
                spk, rec = fut.result()
                existing[spk] = rec
                out_path.write_text(
                    json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                print(f"  [phf_profiles.json] done {spk}", flush=True)


if __name__ == "__main__":
    main()
