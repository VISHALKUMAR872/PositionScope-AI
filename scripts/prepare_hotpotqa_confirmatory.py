"""Prepare an independent, zero-overlap HotpotQA confirmatory split (n = 200)."""

from __future__ import annotations

import argparse
import random
from typing import Dict, List

from positionscope.config import AppConfig
from positionscope.context import TokenCounter
from positionscope.persistence import Database, Repository
from positionscope.retrieval import BM25Retriever
from positionscope.schemas import BenchmarkCase, ChunkRecord, DatasetRecord, DocumentRecord


def main() -> None:
    parser = argparse.ArgumentParser(description="Build zero-overlap hotpotqa_confirm split (n = 200)")
    parser.add_argument("--offset", type=int, default=220, help="Skip dev(20) + test(200)")
    parser.add_argument("--cases", type=int, default=200)
    parser.add_argument("--max-passages", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from datasets import load_dataset  # type: ignore

    counter = TokenCounter(prefer_tiktoken=True)
    hf_ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")

    rng = random.Random(args.seed)
    indices = list(range(len(hf_ds)))
    rng.shuffle(indices)

    prior_ids = {hf_ds[i]["id"] for i in indices[: args.offset]}
    confirm_indices = indices[args.offset : args.offset + args.cases]
    selected_rows = [hf_ds[i] for i in confirm_indices]
    confirm_ids = {r["id"] for r in selected_rows}
    overlap = prior_ids & confirm_ids
    assert len(overlap) == 0, f"Overlap detected: {len(overlap)}"

    doc_id = f"doc_hotpotqa_confirm_s{args.seed}"
    passage_by_title: Dict[str, ChunkRecord] = {}
    chunks: List[ChunkRecord] = []

    def _add_passage(title: str, sentences: List[str]) -> str:
        if title in passage_by_title:
            return passage_by_title[title].chunk_id
        idx = len(chunks)
        text = f"{title}: " + " ".join(s.strip() for s in sentences if s.strip())
        cid = f"hpc_chunk_{idx:05d}"
        rec = ChunkRecord(
            chunk_id=cid,
            source_document_id=doc_id,
            source_filename="hotpotqa_confirm_val.jsonl",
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

    for row in selected_rows:
        for title, sents in zip(row["context"]["title"], row["context"]["sentences"]):
            _add_passage(title, sents)

    for i in indices[args.offset + args.cases :]:
        if len(chunks) >= args.max_passages:
            break
        row = hf_ds[i]
        for title, sents in zip(row["context"]["title"], row["context"]["sentences"]):
            _add_passage(title, sents)
            if len(chunks) >= args.max_passages:
                break

    print(f"Built confirmatory corpus with {len(chunks):,} unique passages (0 overlap verified).")
    bm25 = BM25Retriever(chunks)

    built: List[BenchmarkCase] = []
    for idx, row in enumerate(selected_rows):
        gold_titles = list(dict.fromkeys(row["supporting_facts"]["title"]))
        ev_ids = [passage_by_title[t].chunk_id for t in gold_titles if t in passage_by_title]
        if not ev_ids:
            continue
        ev_set = set(ev_ids)
        native_dists = [
            passage_by_title[t].chunk_id
            for t in row["context"]["title"]
            if t in passage_by_title and passage_by_title[t].chunk_id not in ev_set
        ]
        bm25_hits = bm25.retrieve(row["question"], top_k=55)
        mined = [
            h.chunk.chunk_id
            for h in bm25_hits
            if h.chunk.chunk_id not in ev_set and h.chunk.chunk_id not in native_dists
        ]
        distractors = list(dict.fromkeys(native_dists + mined))[:45]
        built.append(
            BenchmarkCase(
                case_id=f"hotpotqa_confirm_{idx + 1:04d}",
                dataset_id="hotpotqa_confirm",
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

    cfg = AppConfig.from_env()
    repo = Repository(Database(cfg.db_path))
    doc = DocumentRecord(
        document_id=doc_id,
        filename="hotpotqa_confirm_val.jsonl",
        file_type="txt",
        extraction_method="huggingface_hotpotqa_confirm",
        status="ready",
        chunk_count=len(chunks),
        character_count=sum(c.character_count for c in chunks),
        metadata={"seed": args.seed, "offset": args.offset, "tokenization_method": counter.method_name},
    )
    repo.save_document(doc, chunks)
    all_cids = [c.chunk_id for c in chunks]
    repo.save_dataset(
        DatasetRecord(
            dataset_id="hotpotqa_confirm",
            name=f"HotpotQA Prospective Confirmatory Split ({len(built)} cases, 0 overlap)",
            source_type="imported",
            seed=args.seed,
            case_count=len(built),
            chunk_count=len(chunks),
        ),
        built,
        all_cids,
    )
    print(f"Saved hotpotqa_confirm ({len(built)} cases, 0 overlap) to {cfg.db_path}")


if __name__ == "__main__":
    main()
