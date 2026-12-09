"""Prepare a held-out MuSiQue (answerable validation split) benchmark for PositionScope AI.

Usage:
    PYTHONPATH=src python scripts/prepare_musique.py --test-cases 100 --dev-cases 20 --seed 42
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, List

from positionscope.config import AppConfig
from positionscope.context import TokenCounter
from positionscope.evaluation import retrieval_recall_at_k
from positionscope.persistence import Database, Repository
from positionscope.retrieval import BM25Retriever, DenseRetriever, HybridRetriever
from positionscope.schemas import BenchmarkCase, ChunkRecord, DatasetRecord, DocumentRecord


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare MuSiQue Dev/Test benchmarks for PositionScope AI")
    parser.add_argument("--dev-cases", type=int, default=20)
    parser.add_argument("--test-cases", type=int, default=100)
    parser.add_argument("--max-passages", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=str, default="data/musique_retrieval_benchmark.json")
    args = parser.parse_args()

    from datasets import load_dataset  # type: ignore

    counter = TokenCounter(prefer_tiktoken=True)
    print(f"Tokenizer active: {counter.method_name}")
    print("Loading bdsaglam/musique (answerable, validation)...")
    hf_ds = load_dataset("bdsaglam/musique", "answerable", split="validation")

    rng = random.Random(args.seed)
    indices = list(range(len(hf_ds)))
    rng.shuffle(indices)

    total_needed = args.dev_cases + args.test_cases
    selected_rows = [hf_ds[i] for i in indices[:total_needed]]

    doc_id = f"doc_musique_v1_s{args.seed}"
    passage_by_key: Dict[str, ChunkRecord] = {}
    chunks: List[ChunkRecord] = []

    def _add_para(title: str, ptext: str) -> str:
        key = f"{title.strip()}||{ptext.strip()[:120]}"
        if key in passage_by_key:
            return passage_by_key[key].chunk_id
        idx = len(chunks)
        text = f"{title.strip()}: {ptext.strip()}"
        cid = f"mq_chunk_{idx:05d}"
        rec = ChunkRecord(
            chunk_id=cid,
            source_document_id=doc_id,
            source_filename="musique_answerable_val.jsonl",
            page_number=None,
            chunk_index=idx,
            text=text,
            character_count=len(text),
            token_count=counter.count(text),
            tokenization_method=counter.method_name,
            metadata={"title": title.strip(), "source": "bdsaglam/musique"},
        )
        passage_by_key[key] = rec
        chunks.append(rec)
        return cid

    for row in selected_rows:
        for para in row["paragraphs"]:
            _add_para(para["title"], para["paragraph_text"])

    for i in indices[total_needed:]:
        if len(chunks) >= args.max_passages:
            break
        for para in hf_ds[i]["paragraphs"]:
            _add_para(para["title"], para["paragraph_text"])
            if len(chunks) >= args.max_passages:
                break

    print(f"Built MuSiQue corpus with {len(chunks):,} unique passages.")
    bm25 = BM25Retriever(chunks)

    def _build_cases(rows, ds_id: str) -> List[BenchmarkCase]:
        built: List[BenchmarkCase] = []
        for idx, row in enumerate(rows):
            ev_ids, native_dists = [], []
            for para in row["paragraphs"]:
                cid = _add_para(para["title"], para["paragraph_text"])
                if para.get("is_supporting"):
                    ev_ids.append(cid)
                else:
                    native_dists.append(cid)
            ev_ids = list(dict.fromkeys(ev_ids))
            if not ev_ids:
                continue
            ev_set = set(ev_ids)
            native_dists = [c for c in dict.fromkeys(native_dists) if c not in ev_set]
            bm25_hits = bm25.retrieve(row["question"], top_k=60)
            mined = [h.chunk.chunk_id for h in bm25_hits if h.chunk.chunk_id not in ev_set and h.chunk.chunk_id not in native_dists]
            distractors = list(dict.fromkeys(native_dists + mined))[:45]
            hop_tag = str(row.get("id", "")).split("__")[0]
            aliases = [str(a).strip() for a in (row.get("answer_aliases") or []) if str(a).strip()]
            built.append(
                BenchmarkCase(
                    case_id=f"{ds_id}_{idx + 1:04d}",
                    dataset_id=ds_id,
                    question=str(row["question"]).strip(),
                    gold_answer=str(row["answer"]).strip(),
                    answer_aliases=aliases,
                    evidence_ids=ev_ids,
                    distractor_ids=distractors,
                    domain="musique",
                    difficulty=hop_tag or "multi_hop",
                    metadata={"musique_id": row["id"], "hop_type": hop_tag, "n_hops": len(ev_ids)},
                )
            )
        return built

    dev_cases = _build_cases(selected_rows[: args.dev_cases], "musique_dev")
    test_cases = _build_cases(selected_rows[args.dev_cases :], "musique_test")

    cfg = AppConfig.from_env()
    repo = Repository(Database(cfg.db_path))
    repo.save_document(
        DocumentRecord(
            document_id=doc_id,
            filename="musique_answerable_val.jsonl",
            file_type="txt",
            extraction_method="huggingface_musique",
            status="ready",
            chunk_count=len(chunks),
            character_count=sum(c.character_count for c in chunks),
            metadata={"seed": args.seed, "tokenization_method": counter.method_name},
        ),
        chunks,
    )
    all_cids = [c.chunk_id for c in chunks]
    repo.save_dataset(
        DatasetRecord(dataset_id="musique_dev", name=f"MuSiQue Dev ({len(dev_cases)} cases)", source_type="imported", seed=args.seed, case_count=len(dev_cases), chunk_count=len(chunks)),
        dev_cases,
        all_cids,
    )
    repo.save_dataset(
        DatasetRecord(dataset_id="musique_test", name=f"MuSiQue Held-Out Test ({len(test_cases)} cases, {len(chunks)} passages)", source_type="imported", seed=args.seed, case_count=len(test_cases), chunk_count=len(chunks)),
        test_cases,
        all_cids,
    )
    print(f"Saved musique_dev ({len(dev_cases)}) and musique_test ({len(test_cases)}) to {cfg.db_path}")

    # Retrieval benchmark
    summary = {}
    for name, ret in [
        ("bm25", bm25),
        ("tfidf_cosine", DenseRetriever(chunks, prefer_neural=False)),
        ("hybrid_rrf", HybridRetriever(chunks, prefer_neural=True)),
    ]:
        r5, r10, lats = [], [], []
        for c in test_cases:
            t0 = time.perf_counter()
            hits = ret.retrieve(c.question, top_k=10)
            lats.append((time.perf_counter() - t0) * 1000.0)
            ids = [h.chunk.chunk_id for h in hits]
            r5.append(retrieval_recall_at_k(ids[:5], c.evidence_ids) or 0.0)
            r10.append(retrieval_recall_at_k(ids[:10], c.evidence_ids) or 0.0)
        summary[name] = {
            "backend": getattr(ret, "backend_name", name),
            "recall_at_5": round(sum(r5) / len(r5), 4),
            "recall_at_10": round(sum(r10) / len(r10), 4),
            "avg_ms": round(sum(lats) / len(lats), 2),
        }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
