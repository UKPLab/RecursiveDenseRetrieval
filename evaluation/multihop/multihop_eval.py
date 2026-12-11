#!/usr/bin/env python3
"""Training-aligned Dataset 5 evaluation for LatentGraphRAG search settings."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoConfig, AutoModel, AutoTokenizer


# Aligned 2026-06-22 to the ACTUAL Dataset5-A training data (verified per-row).
# Previously these were stale (old strings + colon DOC_PASSAGE) — see
# workspace/state-transformers/dataset-5-eval-format-blocker.md
DOC_FIRST = "Retrieve the first document needed to begin answering this multi-hop question."
DOC_LATER = "Given the question and the documents already retrieved, retrieve the next document needed to continue answering it."
RECOVERY = "The previously retrieved document is a distractor. Given the question and this incorrect document, retrieve the correct document that continues the chain."
DOC_PASSAGE = "Represent this text."   # PERIOD — matches Dataset5-A Document_Instruction (was "Represent this text:" colon)
RAW_PASSAGE = "RAW_TEXT_NO_PASSAGE_INSTRUCTION"
GRITHOPPER_QUERY = (
    "You answer multi-hop questions by iteratively retrieving documents. "
    "If a document is relevant, think by yourself which information is important to continue the search. "
    "If a document is irrelevant, stop the search. Once all information is extracted to answer the question, provide the final answer."
)
GRITHOPPER_PASSAGE = "Represent the document: "
CACHE_VERSION = 2


def last_token_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if mask[:, -1].sum() == mask.shape[0]:
        return hidden[:, -1]
    lengths = mask.sum(dim=1) - 1
    return hidden[torch.arange(hidden.shape[0], device=hidden.device), lengths]


class Encoder:
    def __init__(self, checkpoint: Path, base_model: str, query_batch_size: int,
                 passage_batch_size: int,
                 query_max_length: int, passage_max_length: int):
        self.device = torch.device("cuda:0")
        self.query_batch_size = query_batch_size
        self.passage_batch_size = passage_batch_size
        self.query_max_length = query_max_length
        self.passage_max_length = passage_max_length
        self.query_length_stats: dict[str, list[int]] = {}
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, padding_side="left")
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(base_model, padding_side="left")
        if (checkpoint / "config.json").exists():
            config = AutoConfig.from_pretrained(checkpoint, trust_remote_code=True)
        else:
            config = AutoConfig.from_pretrained(base_model, trust_remote_code=True)
        try:
            self.model = AutoModel.from_pretrained(
                checkpoint, config=config, torch_dtype=torch.bfloat16,
                attn_implementation="flash_attention_2", trust_remote_code=True,
            ).to(self.device)
        except Exception:
            self.model = AutoModel.from_pretrained(
                checkpoint, config=config, torch_dtype=torch.bfloat16,
                trust_remote_code=True,
            ).to(self.device)
        self.model.eval()
        self.embedding_dimension = int(self.model.config.hidden_size)

    def render_query(self, text: str, instruction: str) -> str:
        return f"Instruct: {instruction}\nQuery: {text}"

    def render_passage(self, text: str, instruction: str) -> str:
        return f"Instruct: {instruction}\n{text}"

    def _encode(self, prompts: list[str], max_length: int, progress: str | None = None,
                batch_size: int | None = None) -> np.ndarray:
        output = []
        batch_size = batch_size or self.query_batch_size
        starts = range(0, len(prompts), batch_size)
        iterator = tqdm(starts, desc=progress) if progress else starts
        with torch.inference_mode():
            for start in iterator:
                tokens = self.tokenizer(
                    prompts[start:start + batch_size], padding=True, truncation=True,
                    max_length=max_length, return_tensors="pt",
                ).to(self.device)
                hidden = self.model(**tokens).last_hidden_state
                emb = F.normalize(last_token_pool(hidden, tokens["attention_mask"]), p=2, dim=1)
                output.append(emb.float().cpu().numpy())
        return np.concatenate(output) if output else np.empty((0, self.embedding_dimension), np.float32)

    def queries(self, texts: list[str], instruction: str, hop_label: str = "unspecified") -> np.ndarray:
        prompts = [self.render_query(text, instruction) for text in texts]
        self.query_length_stats.setdefault(hop_label, []).extend(
            len(self.tokenizer.encode(text, add_special_tokens=False)) for text in prompts
        )
        return self._encode(
            prompts,
            self.query_max_length,
            batch_size=self.query_batch_size,
        )

    def passages(self, texts: list[str], instruction: str, label: str) -> np.ndarray:
        prompts = [self.render_passage(text, instruction) for text in texts]
        return self._encode(
            prompts, self.passage_max_length, progress=f"encode {label}",
            batch_size=self.passage_batch_size,
        )


class NativeEmbeddingEncoder(Encoder):
    """Legacy raw-document contract with the historical no-space query delimiter."""

    def render_query(self, text: str, instruction: str) -> str:
        return f"Instruct: {instruction}\nQuery:{text}"

    def render_passage(self, text: str, instruction: str) -> str:
        del instruction
        return text


class RawTrainerEncoder(Encoder):
    """RDR-8B contract: raw documents and ``Query: {text}`` queries."""

    def render_passage(self, text: str, instruction: str) -> str:
        del instruction
        return text


class GritEncoder:
    """GritHopper adapter using the same GritLM encoding contract as the paper runner."""

    def __init__(self, checkpoint: Path, base_model: str, query_batch_size: int,
                 passage_batch_size: int, query_max_length: int, passage_max_length: int):
        from gritlm import GritLM

        self.device = torch.device("cuda:0")
        self.query_batch_size = query_batch_size
        self.passage_batch_size = passage_batch_size
        self.query_max_length = query_max_length
        self.passage_max_length = passage_max_length
        self.query_length_stats: dict[str, list[int]] = {}
        self.model = GritLM(model_name_or_path=base_model, torch_dtype=torch.bfloat16)
        weight_file = checkpoint / "pytorch_model.bin"
        if not weight_file.exists():
            raise FileNotFoundError(f"GritHopper weights not found: {weight_file}")
        state = torch.load(weight_file, map_location="cpu")
        # GritHopper checkpoints contain keys for the outer GritLM module. Loading
        # them into ``.model`` silently leaves most finetuned weights unused.
        self.model.load_state_dict(state, strict=False)
        try:
            self.model.to(self.device)
        except AttributeError:
            self.model.model.to(self.device)
        self.tokenizer = self.model.tokenizer
        self.embedding_dimension = int(self.model.model.config.hidden_size)

    @staticmethod
    def _instruction(value: str) -> str:
        return f"<|user|>\n{value}\n<|embed|>\n" if value else "<|embed|>\n"

    def _encode(self, texts: list[str], instruction: str, max_length: int,
                batch_size: int, label: str | None = None) -> np.ndarray:
        output = []
        starts = range(0, len(texts), batch_size)
        iterator = tqdm(starts, desc=label) if label else starts
        for start in iterator:
            with torch.inference_mode():
                value = self.model.encode(
                    sentences=texts[start:start + batch_size],
                    instruction=self._instruction(instruction),
                    batch_size=min(batch_size, len(texts) - start),
                    max_length=max_length,
                )
            output.append(value.cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value))
        return np.vstack(output) if output else np.empty((0, self.embedding_dimension), np.float32)

    def queries(self, texts: list[str], instruction: str, hop_label: str = "unspecified") -> np.ndarray:
        del instruction
        rendered = [self._instruction(GRITHOPPER_QUERY) + text for text in texts]
        self.query_length_stats.setdefault(hop_label, []).extend(
            len(self.tokenizer.encode(text, add_special_tokens=False)) for text in rendered
        )
        return self._encode(texts, GRITHOPPER_QUERY, self.query_max_length, self.query_batch_size)

    def passages(self, texts: list[str], instruction: str, label: str) -> np.ndarray:
        del instruction
        return self._encode(texts, GRITHOPPER_PASSAGE, self.passage_max_length,
                            self.passage_batch_size, f"encode {label}")


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def norm(text: str) -> str:
    return " ".join(str(text).split())


def load_dataset(args) -> tuple[list[str], list[str], list[str], dict[str, list[object]], list[str], dict[str, list[str]]]:
    """Return queries, docs, named qrel sets, memories, and memory-to-doc map."""
    if args.dataset == "browsecomp":
        # These are the exact Tevatron corpus files of the paper's GPU-index evaluator.
        # The HippoRAG chunk corpus is a different ID space.
        doc_ids = [str(x) for x in json.load((args.data_dir / "doc_ids.json").open())]
        doc_texts = json.load((args.data_dir / "doc_texts.json").open())
        if len(doc_ids) != 100_195 or len(doc_texts) != len(doc_ids) or len(set(doc_ids)) != len(doc_ids):
            raise ValueError("BrowseComp exact corpus must contain 100,195 unique documents")
        queries = {}
        with (args.data_dir / "queries.tsv").open() as handle:
            for line in handle:
                qid, question = line.rstrip("\n").split("\t", 1)
                queries[qid] = question
        qrels: dict[str, dict[str, set[str]]] = {}
        for label, filename in (("evidence", "qrel_evidence.txt"), ("gold", "qrel_golds.txt")):
            targets: dict[str, set[str]] = {qid: set() for qid in queries}
            with (args.data_dir / filename).open() as handle:
                for line in handle:
                    fields = line.split()
                    if len(fields) >= 3 and fields[0] in targets:
                        targets[fields[0]].add(fields[2])
            missing = set().union(*targets.values()) - set(doc_ids)
            if missing:
                raise ValueError(f"BrowseComp {label} qrels have {len(missing)} IDs absent from exact corpus")
            qrels[label] = targets
        qids = list(queries)
        if len(qids) != 830:
            raise ValueError(f"BrowseComp exact evaluation requires 830 queries, got {len(qids)}")
        return ([queries[x] for x in qids], doc_ids, doc_texts,
                {label: [targets[x] for x in qids] for label, targets in qrels.items()}, [], {})

    docs = read_jsonl(args.data_dir / "fanoutqa_docs.jsonl") if args.dataset == "fanoutqa" else None
    if docs is not None:
        required = ("fanoutqa_dev_corpus.json", "queries.tsv", "qrel_source_groups.tsv")
        missing = [name for name in required if not (args.data_dir / name).exists()]
        if missing:
            raise FileNotFoundError(f"FanOutQA official source-group evaluation requires: {missing}")
        official_corpus = json.load((args.data_dir / "fanoutqa_dev_corpus.json").open())
        if len(docs) != 40_209 or len(official_corpus) != len(docs):
            raise ValueError("FanOutQA evaluation requires exactly 40,209 documents")
        text_to_official: dict[str, set[str]] = {}
        for i, row in enumerate(official_corpus):
            official_id = f"fanoutqa_{i:06d}"
            title, text = str(row.get("title", "")), str(row.get("text", ""))
            for candidate in (text, f"{title}\n{text}", f"{title} {text}"):
                text_to_official.setdefault(norm(candidate), set()).add(official_id)
        internal_to_official = {}
        doc_ids, doc_texts = [], []
        for row in docs:
            matches = text_to_official.get(norm(row["text"]), set())
            if len(matches) != 1:
                raise ValueError(f"FanOutQA document has {len(matches)} official ID matches")
            official_id = next(iter(matches))
            internal_to_official[str(row["doc_id"])] = official_id
            doc_ids.append(official_id)
            doc_texts.append(row["text"])
        if len(set(doc_ids)) != len(docs):
            raise ValueError("FanOutQA internal-to-official document mapping is not one-to-one")
        queries, qids = [], []
        with (args.data_dir / "queries.tsv").open() as handle:
            for line in handle:
                qid, question = line.rstrip("\n").split("\t", 1)
                qids.append(qid)
                queries.append(question)
        groups: dict[str, dict[str, set[str]]] = {qid: {} for qid in qids}
        with (args.data_dir / "qrel_source_groups.tsv").open() as handle:
            header = next(handle).rstrip("\n").split("\t")
            if header[:4] != ["query_id", "group_id", "docid", "relevance"]:
                raise ValueError("Unexpected FanOutQA source-group qrel header")
            for line in handle:
                qid, group_id, doc_id, relevance = line.rstrip("\n").split("\t")[:4]
                if int(relevance) > 0 and qid in groups:
                    groups[qid].setdefault(group_id, set()).add(doc_id)
        group_count = sum(len(value) for value in groups.values())
        qrel_docs = set().union(*(docs for value in groups.values() for docs in value.values()))
        if len(qids) != 310 or any(not groups[qid] for qid in qids):
            raise ValueError("FanOutQA requires source-group qrels for all 310 queries")
        if group_count != 2_138 or len(qrel_docs) != 40_209 or qrel_docs != set(doc_ids):
            raise ValueError(
                f"FanOutQA contract mismatch: groups={group_count}, qrel_docs={len(qrel_docs)}, "
                f"corpus_docs={len(doc_ids)}"
            )
        raw_memory_map = json.load((args.data_dir / "grithopper_sentence_to_doc_map.json").open())
        memory_map = {}
        for memory, values in raw_memory_map.items():
            values = [values] if isinstance(values, str) else values
            translated = [internal_to_official[str(value)] for value in values if str(value) in internal_to_official]
            if len(translated) != len(values):
                raise ValueError("FanOutQA memory provenance contains unmapped document IDs")
            memory_map[memory] = translated
        # The memory shard merger stores one vector per unique normalized sentence.
        # Use the map keys rather than duplicate JSONL source rows.
        memories = list(memory_map)
        return queries, doc_ids, doc_texts, {"source_group": [groups[qid] for qid in qids]}, memories, memory_map

    samples = json.load((args.data_dir / "musique.json").open())
    corpus = json.load((args.data_dir / "musique_corpus.json").open())
    doc_texts = [f"{x['title']}\n{x.get('paragraph_text', x.get('text', ''))}" for x in corpus]
    doc_ids = ["chunk-" + hashlib.md5(x.encode()).hexdigest() for x in doc_texts]
    by_text = {norm(text): doc_id for doc_id, text in zip(doc_ids, doc_texts)}
    gold = []
    for sample in samples:
        ids = set()
        for paragraph in sample.get("paragraphs", []):
            if paragraph.get("is_supporting", True) is not False:
                text = f"{paragraph['title']}\n{paragraph.get('text', paragraph.get('paragraph_text', ''))}"
                if norm(text) in by_text:
                    ids.add(by_text[norm(text)])
        gold.append(ids)
    memory_map = json.load((args.data_dir / "grithopper_sentence_to_doc_map.json").open())
    memories = list(memory_map)
    return [x["question"] for x in samples], doc_ids, doc_texts, {"support": gold}, memories, memory_map


def hash_strings(values: list[str]) -> str:
    digest = hashlib.sha256()
    for value in values:
        encoded = value.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_hash(checkpoint: Path) -> str:
    weights = checkpoint / "model.safetensors"
    if not weights.exists():
        weights = checkpoint / "pytorch_model.bin"
    for sidecar in (checkpoint / f"{weights.name}.sha256", checkpoint / "SHA256SUMS"):
        if sidecar.exists():
            value = sidecar.read_text().split()[0]
            if len(value) == 64:
                return value
    return hash_file(weights)


def cache_prefix(args, docs: list[str], memories: list[str]) -> tuple[Path, dict[str, object]]:
    model_digest = args.model_sha256 if getattr(args, "model_sha256", "") else checkpoint_hash(args.checkpoint)
    corpus_digest = hash_strings(docs + ["\0MEMORIES\0"] + memories)
    passage_instruction = getattr(args, "passage_instruction", DOC_PASSAGE)
    instruction_digest = hashlib.sha256(passage_instruction.encode()).hexdigest()
    key = f"{model_digest[:16]}-{corpus_digest[:16]}-{instruction_digest[:12]}"
    path = args.cache_dir / f"v{CACHE_VERSION}" / args.model_tag / args.dataset / f"passage-{args.passage_max_length}" / key
    return path, {
        "cache_version": CACHE_VERSION,
        "model_sha256": model_digest,
        "corpus_sha256": corpus_digest,
        "passage_instruction": passage_instruction,
        "passage_instruction_sha256": instruction_digest,
        "passage_max_length": args.passage_max_length,
        "documents": len(docs),
        "memories": len(memories),
    }


def atomic_json(path: Path, value: dict[str, object]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True))
    os.replace(temporary, path)


def cache_embeddings(path: Path, texts: list[str], encoder: Encoder, instruction: str,
                     label: str, expected: dict[str, object], require: bool) -> np.ndarray:
    manifest_path = path.with_suffix(".manifest.json")
    if path.exists() and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        value = np.load(path, mmap_mode="r")
        matches = all(manifest.get(key) == expected_value for key, expected_value in expected.items())
        if matches and value.shape == (len(texts), int(expected["embedding_dimension"])):
            return value
    if require:
        raise FileNotFoundError(f"Missing or invalid content-addressed cache: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    started = time.time()
    value = encoder.passages(texts, instruction, label).astype(np.float16)
    elapsed = time.time() - started
    expected = {
        **expected, "dtype": str(value.dtype), "shape": list(value.shape),
        "elapsed_seconds": elapsed,
        "items_per_second": len(texts) / elapsed if elapsed else None,
        "peak_vram_bytes": torch.cuda.max_memory_allocated(),
    }
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as handle:
        np.save(handle, value)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    atomic_json(manifest_path, expected)
    return np.load(path, mmap_mode="r")


def truncate_for_tree(text: str, encoder: Encoder, max_tokens: int = 512) -> str:
    token_ids = encoder.tokenizer.encode(text, add_special_tokens=False)
    if len(token_ids) <= max_tokens:
        return text
    return encoder.tokenizer.decode(token_ids[:max_tokens], skip_special_tokens=True)


def truncate_for_prompt_budget(text: str, current_prompt: str, encoder: Encoder) -> str:
    prompt_tokens = encoder.tokenizer.encode(current_prompt, add_special_tokens=False)
    doc_tokens = encoder.tokenizer.encode(text, add_special_tokens=False)
    if len(prompt_tokens) + len(doc_tokens) + 30 <= encoder.query_max_length:
        return text
    budget = min(512, encoder.query_max_length - len(prompt_tokens) - 30)
    budget = max(50, budget)
    return text if len(doc_tokens) <= budget else encoder.tokenizer.decode(doc_tokens[:budget], skip_special_tokens=True)


def prompt(question: str, path: tuple[int, ...], texts: list[str], encoder: Encoder,
           prompt_mode: str, context_header: str = "", item_label: str = "Document") -> str:
    # Training-faithful injection (verified against Dataset5-A 2026-06-22), replacing the
    # old ReAct "Question:/Action:/Document:" shape that matched NO training source.
    #   multihop_qa : header=""                  -> "{q}\nDocument N: {t}"
    #   deep_research: header="Retrieved context:"   -> "{q}\n\nRetrieved context:\nDocument N: {t}"
    #   seeded/company: header="Retrieved documents:"-> "{q}\n\nRetrieved documents:\nDocument N: {t}"
    #   kg_*        : header="Retrieved facts:", item_label="Fact"
    if not path:
        return question
    lines = []
    for i, idx in enumerate(path):
        text = (truncate_for_tree(texts[idx], encoder) if prompt_mode == "fixed512"
                else truncate_for_prompt_budget(texts[idx], question, encoder))
        lines.append(f"{item_label} {i + 1}: {text}")
    if context_header:
        return f"{question}\n\n{context_header}\n" + "\n".join(lines)
    return f"{question}\n" + "\n".join(lines)


def select_mmr(scores: torch.Tensor, available: torch.Tensor, matrix: torch.Tensor, k: int) -> torch.Tensor:
    pool_k = min(k * 5, int(available.sum()))
    candidates = torch.topk(scores.masked_fill(~available, -torch.inf), pool_k).indices
    chosen = []
    while len(chosen) < min(k, pool_k):
        if not chosen:
            pos = 0
        else:
            redundancy = matrix[candidates] @ matrix[candidates[chosen]].T
            objective = 0.5 * scores[candidates] - 0.5 * redundancy.max(dim=1).values
            objective[chosen] = -torch.inf
            pos = int(objective.argmax())
        chosen.append(pos)
    return candidates[chosen]


def tree(question: str, texts: list[str], matrix: torch.Tensor, encoder: Encoder, branching: int,
         first: str, later: str, triplets: bool, mmr: bool = False, hops: int = 4,
         prompt_mode: str = "fixed512", sort_frontier: bool = False,
         context_header: str = "", item_label: str = "Document") -> dict[int, float]:
    available = torch.ones(len(texts), dtype=torch.bool, device=matrix.device)
    frontier: list[tuple[tuple[int, ...], float]] = [((), 1.0)]
    result: dict[int, float] = {}
    for hop in range(hops):
        if sort_frontier:
            frontier.sort(key=lambda item: item[1], reverse=True)
        prompts = [prompt(question, path, texts, encoder, prompt_mode, context_header, item_label) for path, _ in frontier]
        query = torch.from_numpy(encoder.queries(prompts, first if hop == 0 else later, f"hop-{hop + 1}")).to(
            matrix.device, dtype=matrix.dtype
        )
        similarities = matrix @ query.T
        lo, hi = similarities.amin(dim=0), similarities.amax(dim=0)
        similarities = (similarities - lo) / (hi - lo + 1e-12)
        next_frontier = []
        for column, (path, parent_score) in enumerate(frontier):
            scores = similarities[:, column]
            if not available.any():
                break
            if mmr:
                picked = select_mmr(scores, available, matrix, branching)
            else:
                picked = torch.topk(scores.masked_fill(~available, -torch.inf), min(branching, int(available.sum()))).indices
            available[picked] = False
            for idx_tensor in picked:
                idx = int(idx_tensor)
                score = parent_score * float(scores[idx])
                result[idx] = max(score, result.get(idx, 0.0))
                next_frontier.append((path + (idx,), score))
        frontier = next_frontier
        if not frontier:
            break
    return result


def recovery_prompt(question: str, path: tuple[int, ...], texts: list[str], encoder: Encoder,
                    prompt_mode: str) -> str:
    if not path:
        raise ValueError("Recovery prompt requires an incorrect retrieved node")
    value = prompt(question, path[:-1], texts, encoder, prompt_mode)
    incorrect = (truncate_for_tree(texts[path[-1]], encoder) if prompt_mode == "fixed512"
                 else truncate_for_prompt_budget(texts[path[-1]], value, encoder))
    return f"{value}\nRetrieved (incorrect):\n{incorrect}"


def tree_with_recovery(question: str, texts: list[str], matrix: torch.Tensor, encoder: Encoder,
                       hops: int = 4, prompt_mode: str = "fixed512",
                       sort_frontier: bool = False) -> dict[int, float]:
    """Expand b=3 normally and add one recovery redirect for each parent."""
    available = torch.ones(len(texts), dtype=torch.bool, device=matrix.device)
    frontier: list[tuple[tuple[int, ...], float]] = [((), 1.0)]
    result: dict[int, float] = {}
    for hop in range(hops):
        if sort_frontier:
            frontier.sort(key=lambda item: item[1], reverse=True)
        normal_prompts = [prompt(question, path, texts, encoder, prompt_mode) for path, _ in frontier]
        normal_query = torch.from_numpy(encoder.queries(
            normal_prompts, DOC_FIRST if hop == 0 else DOC_LATER, f"hop-{hop + 1}-normal"
        )).to(
            matrix.device, dtype=matrix.dtype
        )
        normal_scores = matrix @ normal_query.T
        lo, hi = normal_scores.amin(dim=0), normal_scores.amax(dim=0)
        normal_scores = (normal_scores - lo) / (hi - lo + 1e-12)
        normal_children: list[list[tuple[int, float]]] = []
        for column, _ in enumerate(frontier):
            scores = normal_scores[:, column]
            picked = torch.topk(scores.masked_fill(~available, -torch.inf), min(3, int(available.sum()))).indices
            available[picked] = False
            normal_children.append([(int(idx), float(scores[idx])) for idx in picked])
        recovery_prompts = [
            recovery_prompt(question, path + (children[0][0],), texts, encoder, prompt_mode)
            for (path, _), children in zip(frontier, normal_children) if children
        ]
        recovery_scores = None
        if recovery_prompts:
            recovery_query = torch.from_numpy(encoder.queries(
                recovery_prompts, RECOVERY, f"hop-{hop + 1}-recovery"
            )).to(
                matrix.device, dtype=matrix.dtype
            )
            recovery_scores = matrix @ recovery_query.T
            lo, hi = recovery_scores.amin(dim=0), recovery_scores.amax(dim=0)
            recovery_scores = (recovery_scores - lo) / (hi - lo + 1e-12)
        next_frontier = []
        recovery_column = 0
        for (path, parent_score), children in zip(frontier, normal_children):
            for idx, local_score in children:
                score = parent_score * local_score
                result[idx] = max(score, result.get(idx, 0.0))
                next_frontier.append((path + (idx,), score))
            if children and recovery_scores is not None and available.any():
                scores = recovery_scores[:, recovery_column]
                recovered = int(torch.topk(scores.masked_fill(~available, -torch.inf), 1).indices[0])
                available[recovered] = False
                score = parent_score * float(scores[recovered])
                result[recovered] = max(score, result.get(recovered, 0.0))
                next_frontier.append((path + (recovered,), score))
                recovery_column += 1
        frontier = next_frontier
        if not frontier:
            break
    return result


def zscores(values: dict[str, float]) -> dict[str, float]:
    if not values:
        return {}
    array = np.asarray(list(values.values()))
    return {key: (value - float(array.mean())) / (float(array.std()) + 1e-6) for key, value in values.items()}


def metrics(rankings: list[list[str]], gold: list[object]) -> dict[str, float]:
    output = {}
    valid = [i for i, targets in enumerate(gold) if targets]
    for k in (1, 5, 10, 20, 50, 100):
        values = []
        for i in valid:
            targets = gold[i]
            retrieved = set(rankings[i][:k])
            if isinstance(targets, dict):
                values.append(sum(bool(retrieved & docs) for docs in targets.values()) / len(targets))
            elif isinstance(targets, set):
                values.append(len(retrieved & targets) / len(targets))
            else:
                raise TypeError(f"Unsupported qrel target type: {type(targets).__name__}")
        output[f"recall@{k}"] = float(np.mean(values)) if values else 0.0
    output["queries_with_gold"] = len(valid)
    return output


def query_length_summary(encoder) -> dict[str, dict[str, float | int]]:
    output = {}
    for label, values in encoder.query_length_stats.items():
        array = np.asarray(values)
        output[label] = {
            "queries": len(values), "mean_tokens": float(array.mean()),
            "p95_tokens": float(np.quantile(array, 0.95)), "max_tokens": int(array.max()),
            "truncated": int((array > encoder.query_max_length).sum()),
            "truncation_rate": float((array > encoder.query_max_length).mean()),
        }
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("musique", "fanoutqa", "browsecomp"), required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model-tag", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--base-model", default="Qwen/Qwen3-Embedding-8B")
    parser.add_argument(
        "--encoder-type",
        choices=("dataset552_raw", "dataset5", "dataset5_embedding", "grithopper"),
        default="dataset552_raw",
        help=(
            "dataset552_raw is the final 5.5.2 contract (raw passages and "
            "'Query: {text}'). dataset5_embedding preserves the historical "
            "raw-passage/'Query:{text}' ablation."
        ),
    )
    parser.add_argument("--model-sha256", default="")
    parser.add_argument("--query-batch-size", type=int, default=8)
    parser.add_argument("--passage-batch-size", type=int, default=64)
    parser.add_argument("--query-max-length", type=int, default=4096)
    parser.add_argument("--passage-max-length", type=int, default=512)
    parser.add_argument("--run-variant", default="")
    parser.add_argument("--tree-prompt-mode", choices=("fixed512", "paper_budget"), default="fixed512")
    parser.add_argument("--sort-frontier", action="store_true")
    parser.add_argument("--phase", choices=("encode", "retrieve", "all"), default="all")
    parser.add_argument("--search-mode", choices=("standard", "recovery_ablation"), default="standard")
    # Injected-context header prefixed before the retrieved documents in later-hop
    # query prompts. Empty ("") reproduces the bare "{q}\nDocument N: ..." format
    # of earlier internal checkpoints. Later training data unified the format to
    # "{q}\n\nRetrieved context:\nDocument N: ..." across ALL sources; for checkpoints trained
    # that way, pass --context-header "Retrieved context:" to match the training contract.
    parser.add_argument("--context-header", default="")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    queries, doc_ids, docs, qrels, memories, memory_map = load_dataset(args)
    if args.limit:
        queries = queries[:args.limit]
        qrels = {label: targets[:args.limit] for label, targets in qrels.items()}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.encoder_type == "grithopper":
        args.passage_instruction = GRITHOPPER_PASSAGE
        encoder_class = GritEncoder
    elif args.encoder_type == "dataset5_embedding":
        args.passage_instruction = RAW_PASSAGE
        encoder_class = NativeEmbeddingEncoder
    elif args.encoder_type == "dataset552_raw":
        args.passage_instruction = RAW_PASSAGE
        encoder_class = RawTrainerEncoder
    else:
        args.passage_instruction = DOC_PASSAGE
        encoder_class = Encoder
    encoder = encoder_class(
        args.checkpoint, args.base_model, args.query_batch_size, args.passage_batch_size,
        args.query_max_length, args.passage_max_length,
    )
    prefix, cache_meta = cache_prefix(args, docs, memories)
    common = {**cache_meta, "embedding_dimension": encoder.embedding_dimension}
    require_cache = args.phase == "retrieve"
    doc_np = cache_embeddings(
        prefix / "documents_text.npy", docs, encoder, args.passage_instruction, "documents",
        {**common, "kind": "documents", "items": len(docs)}, require_cache,
    )
    mem = None
    if memories:
        mem = cache_embeddings(
            prefix / "memories_text.npy", memories, encoder, args.passage_instruction, "memories as text",
            {**common, "kind": "memories", "items": len(memories)}, require_cache,
        )

    if args.phase == "encode":
        cache_summary = {
            **cache_meta, "embedding_dimension": common["embedding_dimension"], "cache_dir": str(prefix),
            "files": {
                name: json.loads((prefix / name).with_suffix(".manifest.json").read_text())
                for name in ("documents_text.npy", "memories_text.npy") if (prefix / name).exists()
            },
        }
        args.output_dir.mkdir(parents=True, exist_ok=True)
        atomic_json(args.output_dir / "cache_summary.json", cache_summary)
        print(json.dumps(cache_summary, indent=2))
        return

    doc_matrix = torch.from_numpy(np.asarray(doc_np)).to("cuda", dtype=torch.float16)
    mem_matrix = torch.from_numpy(np.asarray(mem)).to("cuda", dtype=torch.float16) if mem is not None else None

    if args.search_mode == "recovery_ablation" and args.dataset != "musique":
        parser.error("recovery_ablation is defined only for MuSiQue")
    modes = (["baseline_b3", "recovery_b3_r1", "compute_control_b4"]
             if args.search_mode == "recovery_ablation"
             else (["document_only"] if args.dataset == "browsecomp" else ["document_only", "dual_document"]))
    rankings = {mode: [] for mode in modes}
    started = time.time()
    for q in tqdm(queries, desc=f"retrieve {args.dataset}"):
        if args.search_mode == "recovery_ablation":
            values = {
                "baseline_b3": tree(q, docs, doc_matrix, encoder, 3, DOC_FIRST, DOC_LATER, False,
                                    prompt_mode=args.tree_prompt_mode, sort_frontier=args.sort_frontier),
                "recovery_b3_r1": tree_with_recovery(q, docs, doc_matrix, encoder,
                                                     prompt_mode=args.tree_prompt_mode,
                                                     sort_frontier=args.sort_frontier),
                "compute_control_b4": tree(q, docs, doc_matrix, encoder, 4, DOC_FIRST, DOC_LATER, False,
                                            prompt_mode=args.tree_prompt_mode, sort_frontier=args.sort_frontier),
            }
            for mode, scores in values.items():
                by_id = {doc_ids[idx]: score for idx, score in scores.items()}
                rankings[mode].append([key for key, _ in sorted(by_id.items(), key=lambda x: -x[1])])
            continue
        query_first = GRITHOPPER_QUERY if args.encoder_type == "grithopper" else DOC_FIRST
        query_later = query_first if args.encoder_type == "grithopper" else DOC_LATER
        doc_scores_idx = tree(
            q, docs, doc_matrix, encoder, 3, query_first, query_later, False,
            prompt_mode=args.tree_prompt_mode, sort_frontier=args.sort_frontier,
            context_header=args.context_header,
        )
        doc_scores: dict[str, float] = {}
        for idx, score in doc_scores_idx.items():
            doc_id = doc_ids[idx]
            doc_scores[doc_id] = max(score, doc_scores.get(doc_id, 0.0))
        rankings["document_only"].append([key for key, _ in sorted(doc_scores.items(), key=lambda x: -x[1])])
        for mode, matrix, first, later, triplets in (
            ("dual_document", mem_matrix, DOC_FIRST, DOC_LATER, False),
        ):
            if mode not in rankings:
                continue
            mem_idx = tree(
                q, memories, matrix, encoder, 5, query_first, query_later, triplets, mmr=True,
                prompt_mode=args.tree_prompt_mode, sort_frontier=args.sort_frontier,
                context_header=args.context_header,
            )
            mem_docs: dict[str, float] = {}
            for idx, score in mem_idx.items():
                mapped = memory_map.get(memories[idx], [])
                if isinstance(mapped, str):
                    mapped = [mapped]
                for doc_id in mapped:
                    mem_docs[str(doc_id)] = max(score, mem_docs.get(str(doc_id), 0.0))
            zd, zm = zscores(doc_scores), zscores(mem_docs)
            fused = {key: zd.get(key, 0.0) + zm.get(key, 0.0) for key in set(zd) | set(zm)}
            rankings[mode].append([key for key, _ in sorted(fused.items(), key=lambda x: -x[1])])

    summary = {
        mode: {"metrics": {label: metrics(value, targets) for label, targets in qrels.items()}, "config": {
            "query_max_length": args.query_max_length,
            "passage_max_length": args.passage_max_length,
            "tree_document_truncate_tokens": 512,
            "hops": 4, "branching_docs": (4 if mode == "compute_control_b4" else 3),
            "recovery_redirects_per_parent": 1 if mode == "recovery_b3_r1" else 0,
            "branching_memories": 5 if mode == "dual_document" else None,
            "memory_mmr_lambda": 0.5 if mode == "dual_document" else None,
            "fusion": "z_agreement" if mode == "dual_document" else None,
            "query_instruction_first": GRITHOPPER_QUERY if args.encoder_type == "grithopper" else DOC_FIRST,
            "query_instruction_later": GRITHOPPER_QUERY if args.encoder_type == "grithopper" else DOC_LATER,
            "passage_instruction": args.passage_instruction,
            "encoder_type": args.encoder_type,
            "tree_prompt_mode": args.tree_prompt_mode,
            "sort_frontier_by_cumulative_score": args.sort_frontier,
        }} for mode, value in rankings.items()
    }
    summary["meta"] = {"dataset": args.dataset, "model_tag": args.model_tag,
                       "checkpoint": str(args.checkpoint), "elapsed_seconds": time.time() - started,
                       "documents": len(doc_ids), "queries": len(queries),
                       "qrel_sets": list(qrels), "run_variant": args.run_variant,
                       "search_mode": args.search_mode,
                       "cache": {**cache_meta, "path": str(prefix)},
                       "query_lengths_by_hop": query_length_summary(encoder),
                       "peak_vram_bytes": torch.cuda.max_memory_allocated()}
    with (args.output_dir / "summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
