#!/usr/bin/env python3
"""Precompute dense retrieval indices using cached facebook/contriever (offline).

Produces three strictly Ca-only / causal retrieval artifacts:
  1. rag_retrieved.json : top-6 Ca dialogue exchanges for each of the 519 Cb turns
  2. phf_neighbors.json : top-3 most behaviorally similar peer speakers per speaker
                          (computed over Ca-only Practice+Habitus, strictly excluding
                          self and the speaker's Cb test partner)
  3. aum_selected.json  : budgeted top-8 atomic profile fields per Cb turn
                          (faithful to Sankar et al.'s budgeted AUM retriever)
"""

from __future__ import annotations

import argparse
import importlib
import json
import re
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


def speaker_id(speaker: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", speaker.casefold()).strip("_")


def encode_texts(
    tokenizer: Any, model: Any, texts: list[str], batch_size: int = 32
) -> np.ndarray:
    if not texts:
        return np.zeros((0, 768), dtype=np.float32)
    vecs = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )
            out = model(**enc)
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            norm = pooled.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-9)
            vecs.append((pooled / norm).cpu().numpy().astype(np.float32))
    return np.vstack(vecs)


def flatten_aum_fields(profile: dict[str, Any]) -> list[dict[str, str]]:
    items = []
    layer_order = [
        "core_identity",
        "psychological_layer",
        "cognitive_experiential_layer",
        "behavioral_layer",
        "social_contextual_layer",
        "cross_shell",
    ]
    for layer in layer_order:
        block = profile.get(layer)
        if not isinstance(block, dict):
            continue
        for field, val in block.items():
            if isinstance(val, list):
                s = "; ".join(str(x).strip() for x in val if str(x).strip())
            else:
                s = str(val or "").strip()
            if s:
                items.append({
                    "layer": layer,
                    "field": field,
                    "key": f"{layer}.{field}",
                    "value": s,
                    "text": f"{layer} - {field}: {s}",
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
    ap.add_argument("--profiles-dir", type=Path, required=True)
    ap.add_argument("--encoder", default="facebook/contriever")
    ap.add_argument("--rag-topk", type=int, default=6)
    ap.add_argument("--aum-budget", type=int, default=8)
    args = ap.parse_args()

    sys.path.insert(0, str(args.repo))
    _stub_llm = types.ModuleType("src.llm_client")
    _stub_llm.LLMClient = object
    sys.modules["src.llm_client"] = _stub_llm
    proto = importlib.import_module("src.experiments.exp1_protocol")
    ps = importlib.import_module("src.experiments.persona_simulation")
    utils = importlib.import_module("src.utils")

    t0 = time.time()
    print(f"Loading encoder {args.encoder}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.encoder)
    model = AutoModel.from_pretrained(args.encoder)
    model.eval()

    splits = proto.select_realtalk_splits(args.dataset)
    phf_s1 = json.loads((args.profiles_dir / "phf_stage1.json").read_text(encoding="utf-8"))
    aum_all = json.loads((args.profiles_dir / "aum_profiles.json").read_text(encoding="utf-8"))

    # 1) PHF peer neighbors (Ca-only, excluding self and Cb partner)
    speakers = [s["speaker"] for s in splits]
    phf_texts = [
        json.dumps(phf_s1[spk]["profile"], ensure_ascii=False) for spk in speakers
    ]
    phf_vecs = encode_texts(tokenizer, model, phf_texts)
    sim_mat = phf_vecs @ phf_vecs.T

    phf_neighbors: dict[str, list[dict[str, Any]]] = {}
    for idx, spk in enumerate(speakers):
        cb_partner = phf_s1[spk]["cb_partner"].casefold()
        cands = []
        for j, other in enumerate(speakers):
            if other.casefold() == spk.casefold():
                continue
            if other.casefold() == cb_partner:
                continue
            cands.append({"speaker": other, "cosine": round(float(sim_mat[idx, j]), 4)})
        cands.sort(key=lambda x: x["cosine"], reverse=True)
        phf_neighbors[spk] = cands[:3]

    (args.profiles_dir / "phf_neighbors.json").write_text(
        json.dumps(phf_neighbors, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Saved phf_neighbors.json ({len(phf_neighbors)} speakers)", flush=True)

    # 2) RAG Ca exchanges & AUM budgeted field selection for all 519 Cb turns
    rag_retrieved: dict[str, list[dict[str, Any]]] = {}
    aum_selected: dict[str, list[dict[str, Any]]] = {}

    for split in splits:
        spk = split["speaker"]
        ca_chat = utils.load_json(str(args.dataset / split["train_chat"]))
        cb_chat = utils.load_json(str(args.dataset / split["test_chat"]))
        first3 = set(ps.session_keys(ca_chat)[:3])
        ca_turns = [
            t
            for t in proto.protocol_turns(ca_chat, merge_adjacent_bubbles=True)
            if t["session_id"] in first3
        ]

        # Build Ca exchange chunks centered on each target speaker turn
        ca_chunks = []
        for k, turn in enumerate(ca_turns):
            if turn["speaker"].casefold() != spk.casefold():
                continue
            parts = []
            if k > 0 and ca_turns[k - 1]["session_id"] == turn["session_id"]:
                prev = ca_turns[k - 1]
                parts.append(f"{prev['speaker']}: {prev['content']}")
            parts.append(f"{turn['speaker']}: {turn['content']}")
            chunk_text = f"[{turn['session_id']}] " + " | ".join(parts)
            ca_chunks.append({
                "turn_id": turn["turn_id"],
                "session_id": turn["session_id"],
                "text": chunk_text,
            })

        ca_vecs = encode_texts(tokenizer, model, [c["text"] for c in ca_chunks])

        # AUM atomic fields for this speaker
        aum_items = flatten_aum_fields(aum_all[spk]["profile"])
        aum_vecs = encode_texts(tokenizer, model, [x["text"] for x in aum_items])

        # All Cb target turns (first 3 sessions)
        points = proto.build_message_level_points(
            cb_chat, spk, test_sessions=3, merge_adjacent_bubbles=True
        )
        queries = []
        rids = []
        for p in points:
            rid = f"{speaker_id(spk)}:{p['sample_id']}"
            rids.append(rid)
            ctx = p["context_turns"]
            if ctx:
                recent = ctx[-3:]
                q = "\n".join(f"{t['speaker']}: {t['content']}" for t in recent)
            else:
                q = f"Starting a casual conversation with a greeting as {spk}."
            queries.append(q)

        q_vecs = encode_texts(tokenizer, model, queries)

        # RAG top-k
        rag_sims = q_vecs @ ca_vecs.T
        for row_idx, rid in enumerate(rids):
            order = np.argsort(-rag_sims[row_idx])[: args.rag_topk]
            rag_retrieved[rid] = [
                {
                    "turn_id": ca_chunks[c_i]["turn_id"],
                    "score": round(float(rag_sims[row_idx, c_i]), 4),
                    "text": ca_chunks[c_i]["text"],
                }
                for c_i in order
            ]

        # AUM budgeted top-8 (always include behavioral_layer.communication_style if present)
        if len(aum_items) > 0:
            aum_sims = q_vecs @ aum_vecs.T
            style_idx = next(
                (i for i, x in enumerate(aum_items) if x["key"] == "behavioral_layer.communication_style"),
                None,
            )
            for row_idx, rid in enumerate(rids):
                chosen_indices: list[int] = []
                if style_idx is not None:
                    chosen_indices.append(style_idx)
                for c_i in np.argsort(-aum_sims[row_idx]).tolist():
                    if c_i not in chosen_indices:
                        chosen_indices.append(c_i)
                    if len(chosen_indices) >= args.aum_budget:
                        break
                aum_selected[rid] = [
                    {
                        "layer": aum_items[c_i]["layer"],
                        "field": aum_items[c_i]["field"],
                        "value": aum_items[c_i]["value"],
                        "score": round(float(aum_sims[row_idx, c_i]), 4),
                    }
                    for c_i in chosen_indices
                ]
        else:
            for rid in rids:
                aum_selected[rid] = []

        print(
            f"  speaker={spk:12s} ca_chunks={len(ca_chunks):3d} "
            f"aum_fields={len(aum_items):2d} cb_points={len(points):3d}",
            flush=True,
        )

    (args.profiles_dir / "rag_retrieved.json").write_text(
        json.dumps(rag_retrieved, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.profiles_dir / "aum_selected.json").write_text(
        json.dumps(aum_selected, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"Done in {time.time()-t0:.1f}s: rag={len(rag_retrieved)} aum={len(aum_selected)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
