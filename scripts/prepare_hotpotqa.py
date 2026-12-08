"""Prepare a held-out HotpotQA (distractor split) benchmark for PositionScope AI.

Creates:
- A 10,000+ passage corpus stored in SQLite (with corpus-hash BM25 index caching).
- Strict Dev (20 cases) and Held-Out Test (200 cases) splits with 2 gold evidence chunks
  and 18 hard distractors (8 HotpotQA topical distractors + 10 BM25 hard negatives),
  producing ~3,500-4,500 token contexts at context_length=20.
- Benchmarks BM25, TF-IDF Cosine, Neural Dense (if sentence-transformers+faiss installed),
  and Hybrid RRF + Reranker on the full 10k+ passage pool.

Requirements (install in your local .venv):
    pip install datasets tiktoken sentence-transformers faiss-cpu

Usage:
    PYTHONPATH=src python scripts/prepare_hotpotqa.py --test-cases 200 --dev-cases 20 --seed 42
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
from positionscope.retrieval import BM25Retriever, DenseRetriever, HybridRetriever, PassageReranker
from positionscope.schemas import BenchmarkCase, ChunkRecord, DatasetRecord, DocumentRecord


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare HotpotQA Dev/Test benchmarks for PositionScope AI")
    parser.add_argument("--dev-cases", type=int, default=20)
    parser.add_argument("--test-cases", type=int, default=200)
    parser.add_argument("--max-passages", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=str, default="data/hotpotqa_retrieval_benchmark.json")
    args = parser.parse_args()

    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:
        raise SystemExit("Install Hugging Face datasets first: pip install datasets") from exc

    counter = TokenCounter(prefer_tiktoken=True)
    print(f"Tokenizer active: {counter.method_name}")
    if counter.method_name != "tiktoken_cl100k_base":
        print("WARNING: tiktoken not installed. Install `pip install tiktoken` for exact BPE token counts.")

    print("Loading HotpotQA distractor validation split...")
    hf_ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")

    rng = random.Random(args.seed)
    indices = list(range(len(hf_ds)))
    rng.shuffle(indices)

    total_needed = args.dev_cases + args.test_cases
    selected_rows = [hf_ds[i] for i in indices[:total_needed]]

    # Build deduplicated passage corpus (~10k passages)
    doc_id = f"doc_hotpotqa_v1_s{args.seed}"
    passage_by_title: Dict[str, ChunkRecord] = {}
    chunks: List[ChunkRecord] = []

    def _add_passage(title: str, sentences: List[str]) -> str:
        if title in passage_by_title:
            return passage_by_title[title].chunk_id
        idx = len(chunks)
        text = f"{title}: " + " ".join(s.strip() for s in sentences if s.strip())
        cid = f"hp_chunk_{idx:05d}"
        rec = ChunkRecord(
            chunk_id=cid,
            source_document_id=doc_id,
            source_filename="hotpotqa_distractor_val.jsonl",
            page_number=None,
            chunk_index=idx,
            text=text,
            character_count=len(text),
            token_count=counter.count(text),
            tokenization_method=counter.method_name,
            metadata={"title": title, "source": "hotpotqa/hotpot_qa"},
        )
        passage_by_title[title] = rec
        chunks.append(rec)
        return cid

    # 1. Add all passages from selected dev/test rows first
    for row in selected_rows:
        for title, sents in zip(row["context"]["title"], row["context"]["sentences"]):
            _add_passage(title, sents)

    # 2. Fill remaining corpus up to max_passages from additional rows for hard-negative retrieval
    for i in indices[total_needed:]:
        if len(chunks) >= args.max_passages:
            break
        row = hf_ds[i]
        for title, sents in zip(row["context"]["title"], row["context"]["sentences"]):
            _add_passage(title, sents)
            if len(chunks) >= args.max_passages:
                break

    print(f"Built corpus with {len(chunks):,} unique passages.")
    bm25 = BM25Retriever(chunks)

    def _build_cases(rows, ds_id: str) -> List[BenchmarkCase]:
        built: List[BenchmarkCase] = []
        for idx, row in enumerate(rows):
            gold_titles = list(dict.fromkeys(row["supporting_facts"]["title"]))
            ev_ids = [passage_by_title[t].chunk_id for t in gold_titles if t in passage_by_title]
            if not ev_ids:
                continue
            ev_set = set(ev_ids)
            # 8 native HotpotQA topical distractors
            native_dists = [
                passage_by_title[t].chunk_id
                for t in row["context"]["title"]
                if t in passage_by_title and passage_by_title[t].chunk_id not in ev_set
            ]
            # Mine additional BM25 hard negatives from the 10k corpus to support >=20-chunk contexts
            bm25_hits = bm25.retrieve(row["question"], top_k=30)
            mined = [
                h.chunk.chunk_id
                for h in bm25_hits
                if h.chunk.chunk_id not in ev_set and h.chunk.chunk_id not in native_dists
            ]
            distractors = list(dict.fromkeys(native_dists + mined))[:25]
            built.append(
                BenchmarkCase(
                    case_id=f"{ds_id}_{idx + 1:04d}",
                    dataset_id=ds_id,
                    question=row["question"].strip(),
                    gold_answer=row["answer"].strip(),
                    answer_aliases=[],
                    evidence_ids=ev_ids,
                    distractor_ids=distractors,
                    domain="hotpotqa",
                    difficulty=str(row.get("level", "hard")),
                    metadata={"hotpot_id": row["id"], "type": row.get("type", "")},
                )
            )
        return built

    dev_cases = _build_cases(selected_rows[: args.dev_cases], "hotpotqa_dev")
    test_cases = _build_cases(selected_rows[args.dev_cases :], "hotpotqa_test")

    cfg = AppConfig.from_env()
    repo = Repository(Database(cfg.db_path))
    doc = DocumentRecord(
        document_id=doc_id,
        filename="hotpotqa_distractor_val.jsonl",
        file_type="txt",
        extraction_method="huggingface_hotpotqa",
        status="ready",
        chunk_count=len(chunks),
        character_count=sum(c.character_count for c in chunks),
        metadata={"seed": args.seed, "tokenization_method": counter.method_name},
    )
    repo.save_document(doc, chunks)
    all_cids = [c.chunk_id for c in chunks]
    repo.save_dataset(
        DatasetRecord(
            dataset_id="hotpotqa_dev",
            name=f"HotpotQA Dev Split ({len(dev_cases)} cases, prompt dev only)",
            source_type="imported",
            seed=args.seed,
            case_count=len(dev_cases),
            chunk_count=len(chunks),
        ),
        dev_cases,
        all_cids,
    )
    repo.save_dataset(
        DatasetRecord(
            dataset_id="hotpotqa_test",
            name=f"HotpotQA Held-Out Test Split ({len(test_cases)} cases, {len(chunks)} passages)",
            source_type="imported",
            seed=args.seed,
            case_count=len(test_cases),
            chunk_count=len(chunks),
        ),
        test_cases,
        all_cids,
    )
    print(f"Saved hotpotqa_dev ({len(dev_cases)} cases) and hotpotqa_test ({len(test_cases)} cases) to {cfg.db_path}")

    # Non-saturated retrieval benchmark over the full 10k+ passage pool
    print("Benchmarking retrievers on hotpotqa_test...")
    retrievers = {
        "bm25": bm25,
        "tfidf_cosine": DenseRetriever(chunks, prefer_neural=False),
        "neural_dense": DenseRetriever(chunks, prefer_neural=True),
        "hybrid_rrf": HybridRetriever(chunks, prefer_neural=True),
    }
    reranker = PassageReranker()
    summary = {}
    for name, ret in retrievers.items():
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

    # Hybrid + Reranker
    r5_rr, r10_rr = [], []
    for c in test_cases:
        hits = reranker.rerank(c.question, retrievers["hybrid_rrf"].retrieve(c.question, top_k=25), top_k=10)
        ids = [h.chunk.chunk_id for h in hits]
        r5_rr.append(retrieval_recall_at_k(ids[:5], c.evidence_ids) or 0.0)
        r10_rr.append(retrieval_recall_at_k(ids[:10], c.evidence_ids) or 0.0)
    summary["hybrid_rrf+reranker"] = {
        "recall_at_5": round(sum(r5_rr) / len(r5_rr), 4),
        "recall_at_10": round(sum(r10_rr) / len(r10_rr), 4),
    }

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
