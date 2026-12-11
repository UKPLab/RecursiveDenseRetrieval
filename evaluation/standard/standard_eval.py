#!/usr/bin/env python3
"""Exact dense-retrieval evaluation and query-side recovery ablations.

The data adapters intentionally use the benchmark authors' public datasets
directly.  This keeps access to corpus IDs, qrels, and BRIGHT exclusions, which
is required for cached corpus embeddings and compact retrieval trajectories.
"""

from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import json
import logging
import math
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from datasets import Dataset, DatasetDict, concatenate_datasets, load_dataset
import transformers.utils.import_utils as transformers_import_utils
from transformers import AutoConfig, AutoModel, AutoTokenizer

# Text-only Qwen evaluation does not use the optional audio/vision stacks.  Some
# long-lived cluster images expose binary wheels for those stacks that were built
# against a different NumPy ABI, so keep them out of the lazy model import.
transformers_import_utils._librosa_available = False
transformers_import_utils._torchvision_available = False

try:
    import faiss
except ImportError:  # pragma: no cover - checked on the compute host
    faiss = None


LOG = logging.getLogger("ds55-standard-eval")

QWEN_BASE = "Qwen/Qwen3-Embedding-8B"
RECOVERY_INSTRUCTION = (
    "The previously retrieved document is a distractor. Given the query and "
    "this incorrect document, retrieve the correct document that satisfies the query."
)
RECOVERY_HEADER = "Retrieved Context:"
BRIGHT_REVISION = "c26703e6600d97c579ee2985f16cf307db13ed85"
TOP_K_SEARCH = 100
TOP_K_TRACE = 30

NANOBEIR_TASKS = {
    "NanoArguAna": "Given a claim, find documents that refute the claim",
    "NanoClimateFEVER": (
        "Given a claim about climate change, retrieve documents that support or refute the claim"
    ),
    "NanoDBPedia": "Given a query, retrieve relevant entity descriptions from DBPedia",
    "NanoFEVER": "Given a claim, retrieve documents that support or refute the claim",
    "NanoFiQA2018": "Given a financial question, retrieve user replies that best answer the question",
    "NanoHotpotQA": "Given a multi-hop question, retrieve documents that can help answer the question",
    "NanoMSMARCO": "Given a web search query, retrieve relevant passages that answer the query",
    "NanoNFCorpus": "Given a question, retrieve relevant documents that best answer the question",
    "NanoNQ": "Given a question, retrieve Wikipedia passages that answer the question",
    "NanoQuoraRetrieval": (
        "Given a question, retrieve questions that are semantically equivalent to the given question"
    ),
    "NanoSCIDOCS": (
        "Given a scientific paper title, retrieve paper abstracts that are cited by the given paper"
    ),
    "NanoSciFact": "Given a scientific claim, retrieve documents that support or refute the claim",
    "NanoTouche2020": (
        "Given a question, retrieve detailed and persuasive arguments that answer the question"
    ),
}

COIR_PARENT_TASKS = {
    "codetrans-dl": (
        ["codetrans-dl"],
        "CodeTransOceanDL",
        "Given a piece for code, retrieval semantically similar code",
    ),
    "codetrans-contest": (
        ["codetrans-contest"],
        "CodeTransOceanContest",
        "Given a piece for code, retrieval semantically similar code",
    ),
    "codesearchnet-ccr": (
        [
            "CodeSearchNet-ccr-go",
            "CodeSearchNet-ccr-java",
            "CodeSearchNet-ccr-javascript",
            "CodeSearchNet-ccr-ruby",
            "CodeSearchNet-ccr-python",
            "CodeSearchNet-ccr-php",
        ],
        "CodeSearchNetCCRetrieval",
        "Given a code comment, retrieve the code snippet corresponding to that comment.",
    ),
    "codesearchnet": (
        [
            "CodeSearchNet-go",
            "CodeSearchNet-java",
            "CodeSearchNet-javascript",
            "CodeSearchNet-ruby",
            "CodeSearchNet-python",
            "CodeSearchNet-php",
        ],
        "COIRCodeSearchNetRetrieval",
        "Given a code snippet, retrieve the comment corresponding to that code.",
    ),
    "cosqa": (
        ["cosqa"],
        "CosQA",
        "Given a question about coding, retrieval code or passage that can solve user's question",
    ),
    "apps": (
        ["apps"],
        "AppsRetrieval",
        "Given a question about code problem, retrieval code that can solve user's problem",
    ),
    "synthetic-text2sql": (
        ["synthetic-text2sql"],
        "SyntheticText2SQL",
        "Given a user's question, retrieve SQL queries that are appropriate responses to the question",
    ),
    "stackoverflow-qa": (
        ["stackoverflow-qa"],
        "StackOverflowQA",
        "Given a question about coding, retrieval code or passage that can solve user's question",
    ),
    "codefeedback-st": (
        ["codefeedback-st"],
        "CodeFeedbackST",
        "Given a question about coding, retrieval code or passage that can solve user's question",
    ),
    "codefeedback-mt": (
        ["codefeedback-mt"],
        "CodeFeedbackMT",
        "Given a question about coding, retrieval code or passage that can solve user's question",
    ),
}

BRIGHT_TASKS = {
    "biology": "Represent this biology post for searching relevant passages: ",
    "earth_science": "Represent this earth_science post for searching relevant passages: ",
    "economics": "Represent this economics post for searching relevant passages: ",
    "psychology": "Represent this psychology post for searching relevant passages: ",
    "robotics": "Represent this robotics post for searching relevant passages: ",
    "stackoverflow": "Represent this stackoverflow post for searching relevant passages: ",
    "sustainable_living": (
        "Represent this sustainable_living post for searching relevant passages: "
    ),
    "pony": "Represent this Pony question for searching relevant passages: ",
    "leetcode": "Represent this Coding problem for searching relevant examples: ",
    "aops": "Represent this Math problem for searching relevant examples: ",
    "theoremqa_theorems": "Represent this Math problem for searching relevant theorems: ",
    "theoremqa_questions": "Represent this Math problem for searching relevant examples: ",
}

TOOLRET_TASK_TO_CATEGORY = {
    "craft-math-algebra": "code",
    "craft-tabmwp": "code",
    "craft-vqa": "code",
    "gorilla-huggingface": "code",
    "gorilla-pytorch": "code",
    "gorilla-tensor": "code",
    "toolink": "code",
    "apibank": "web",
    "apigen": "web",
    "mnms": "web",
    "reversechain": "web",
    "rotbench": "web",
    "t-eval-dialog": "web",
    "t-eval-step": "web",
    "taskbench-daily": "web",
    "toolace": "web",
    "toolbench": "web",
    "toolemu": "web",
    "tooleyes": "web",
    "toollens": "web",
    "ultratool": "web",
    "autotools-food": "web",
    "autotools-music": "web",
    "autotools-weather": "web",
    "restgpt-spotify": "web",
    "restgpt-tmdb": "web",
    "appbench": "customized",
    "gpt4tools": "customized",
    "gta": "customized",
    "taskbench-huggingface": "customized",
    "taskbench-multimedia": "customized",
    "metatool": "customized",
    "tool-be-honest": "customized",
    "toolalpaca": "customized",
    "toolbench-sam": "customized",
}


@dataclass
class TaskData:
    name: str
    corpus_ids: list[str]
    corpus_texts: list[str]
    query_ids: list[str]
    query_texts: list[str]
    query_instructions: list[str]
    qrels: dict[str, dict[str, int]]
    excluded_ids: dict[str, set[str]] = field(default_factory=dict)
    query_groups: dict[str, str] = field(default_factory=dict)
    cache_key: str | None = None
    parent: str | None = None


def _as_splits(ds: Dataset | DatasetDict) -> dict[str, Dataset]:
    if isinstance(ds, DatasetDict):
        return dict(ds)
    return {"all": ds}


def _join_title_text(row: Mapping[str, Any]) -> str:
    title = str(row.get("title") or "").strip()
    text = str(row.get("text") or row.get("content") or "").strip()
    return f"{title} {text}".strip()


def load_nanobeir(
    cache_dir: str, selected: set[str] | None = None
) -> list[TaskData]:
    repo = "sentence-transformers/NanoBEIR-en"
    corpora = _as_splits(load_dataset(repo, "corpus", cache_dir=cache_dir))
    queries = _as_splits(load_dataset(repo, "queries", cache_dir=cache_dir))
    qrels = _as_splits(load_dataset(repo, "qrels", cache_dir=cache_dir))
    tasks = []
    for split, instruction in NANOBEIR_TASKS.items():
        if selected and split not in selected:
            continue
        corpus_rows = corpora[split]
        query_rows = queries[split]
        rels: dict[str, dict[str, int]] = {}
        for row in qrels[split]:
            qid = str(row["query-id"])
            did = str(row["corpus-id"])
            score = int(row.get("score", 1))
            rels.setdefault(qid, {})[did] = score
        qids = [str(row["_id"]) for row in query_rows if str(row["_id"]) in rels]
        qmap = {str(row["_id"]): str(row["text"]) for row in query_rows}
        tasks.append(
            TaskData(
                name=split,
                corpus_ids=[str(row["_id"]) for row in corpus_rows],
                corpus_texts=[str(row["text"]) for row in corpus_rows],
                query_ids=qids,
                query_texts=[qmap[qid] for qid in qids],
                query_instructions=[instruction] * len(qids),
                qrels=rels,
                cache_key=split,
            )
        )
    return tasks


def _load_coir_leaf(name: str, parent: str, instruction: str, cache_dir: str) -> TaskData:
    qc = load_dataset(f"CoIR-Retrieval/{name}-queries-corpus", cache_dir=cache_dir)
    rel_ds = load_dataset(f"CoIR-Retrieval/{name}-qrels", cache_dir=cache_dir)["test"]
    corpus_rows = qc["corpus"]
    query_rows = qc["queries"]
    rels: dict[str, dict[str, int]] = {}
    for row in rel_ds:
        rels.setdefault(str(row["query_id"]), {})[str(row["corpus_id"])] = int(row["score"])
    qmap = {str(row["_id"]): str(row["text"]) for row in query_rows}
    qids = [qid for qid in qmap if qid in rels]
    return TaskData(
        name=name,
        parent=parent,
        corpus_ids=[str(row["_id"]) for row in corpus_rows],
        corpus_texts=[_join_title_text(row) for row in corpus_rows],
        query_ids=qids,
        query_texts=[qmap[qid] for qid in qids],
        query_instructions=[instruction] * len(qids),
        qrels=rels,
        cache_key=name,
    )


def load_coir(cache_dir: str, selected: set[str] | None = None) -> list[TaskData]:
    tasks = []
    for parent, (leaves, _mteb_name, instruction) in COIR_PARENT_TASKS.items():
        for leaf in leaves:
            if selected and leaf not in selected and parent not in selected:
                continue
            tasks.append(_load_coir_leaf(leaf, parent, instruction, cache_dir))
    return tasks


def load_bright(cache_dir: str, selected: set[str] | None = None) -> list[TaskData]:
    tasks = []
    for domain, instruction in BRIGHT_TASKS.items():
        task_name = f"Bright-{domain}"
        if selected and domain not in selected and task_name not in selected:
            continue
        corpus_rows = load_dataset(
            "mteb/BRIGHT",
            "documents",
            split=domain,
            cache_dir=cache_dir,
            revision=BRIGHT_REVISION,
        )
        examples = load_dataset(
            "mteb/BRIGHT",
            "examples",
            split=domain,
            cache_dir=cache_dir,
            revision=BRIGHT_REVISION,
        )
        rels: dict[str, dict[str, int]] = {}
        excluded: dict[str, set[str]] = {}
        for row in examples:
            qid = str(row["id"])
            rels[qid] = {str(did): 1 for did in row["gold_ids"]}
            ids = {str(did) for did in (row.get("excluded_ids") or []) if str(did) != "N/A"}
            if ids:
                excluded[qid] = ids
        tasks.append(
            TaskData(
                name=f"Bright-{domain}",
                corpus_ids=[str(row["id"]) for row in corpus_rows],
                corpus_texts=[str(row["content"]) for row in corpus_rows],
                query_ids=[str(row["id"]) for row in examples],
                query_texts=[str(row["query"]) for row in examples],
                query_instructions=[instruction] * len(examples),
                qrels=rels,
                excluded_ids=excluded,
                cache_key=f"bright-{domain}",
            )
        )
    return tasks


def _json_labels(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, str):
        return list(json.loads(value))
    return list(value)


def load_toolret(
    cache_dir: str, selected: set[str] | None = None
) -> list[TaskData]:
    if selected and "ToolRet" not in selected:
        return []
    categories = ["web", "code", "customized"]
    tool_sets = [
        load_dataset("mangopy/ToolRet-Tools", category, cache_dir=cache_dir)["tools"]
        for category in categories
    ]
    tools = concatenate_datasets(tool_sets)
    corpus_ids = [str(row["id"]) for row in tools]
    corpus_texts = [str(row["documentation"]) for row in tools]

    qids: list[str] = []
    qtexts: list[str] = []
    instructions: list[str] = []
    rels: dict[str, dict[str, int]] = {}
    groups: dict[str, str] = {}
    seen: set[str] = set()
    for task, category in TOOLRET_TASK_TO_CATEGORY.items():
        rows = load_dataset(
            "mangopy/ToolRet-Queries",
            task,
            cache_dir=cache_dir,
        )["queries"]
        for row in rows:
            raw_qid = str(row["id"])
            qid = raw_qid if raw_qid not in seen else f"{task}::{raw_qid}"
            seen.add(qid)
            qids.append(qid)
            qtexts.append(str(row["query"]))
            instructions.append(str(row.get("instruction") or "Retrieve the most relevant tool."))
            rels[qid] = {
                str(item["id"]): int(item["relevance"]) for item in _json_labels(row["labels"])
            }
            groups[qid] = f"{category}::{task}"
    return [
        TaskData(
            name="ToolRet",
            corpus_ids=corpus_ids,
            corpus_texts=corpus_texts,
            query_ids=qids,
            query_texts=qtexts,
            query_instructions=instructions,
            qrels=rels,
            query_groups=groups,
            cache_key="toolret-all-tools",
        )
    ]


def format_query(instruction: str, query: str, trainer_query_space: bool = False) -> str:
    if trainer_query_space:
        instruction = (instruction or "").strip()
        query = (query or "").strip()
        if not instruction:
            return query
    separator = " " if trainer_query_space else ""
    return f"Instruct: {instruction}\nQuery:{separator}{query}"


def format_recovery_query(
    query: str,
    provisional_document: str,
    trainer_query_space: bool = False,
) -> str:
    if trainer_query_space:
        query = (query or "").strip()
        provisional_document = (provisional_document or "").strip()
    separator = " " if trainer_query_space else ""
    return (
        f"Instruct: {RECOVERY_INSTRUCTION}\n"
        f"Query:{separator}{query}\n{RECOVERY_HEADER}\n"
        f"Document 1: {provisional_document}"
    )


def last_token_pool(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    if bool((attention_mask[:, -1].sum() == attention_mask.shape[0]).item()):
        return hidden[:, -1]
    lengths = attention_mask.sum(dim=1) - 1
    return hidden[torch.arange(hidden.shape[0], device=hidden.device), lengths]


class QwenEncoder:
    def __init__(
        self,
        model_path: str,
        base_model: str,
        device: str,
        max_length: int,
        batch_size: int,
    ) -> None:
        self.device = torch.device(device)
        self.max_length = max_length
        self.batch_size = batch_size
        is_local = Path(model_path).exists()
        config_source = base_model if is_local else model_path
        tokenizer_source = model_path if is_local else model_path
        config = AutoConfig.from_pretrained(config_source, trust_remote_code=True)
        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_source,
            trust_remote_code=True,
            padding_side="left",
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        config.pad_token_id = self.tokenizer.pad_token_id
        self.model = AutoModel.from_pretrained(
            model_path,
            config=config,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
        ).to(self.device)
        self.model.eval()
        self.dimension = int(config.hidden_size)
        self.last_effective_batch_size = batch_size

    @torch.inference_mode()
    def encode(
        self,
        texts: Sequence[str],
        batch_size: int | None = None,
        max_length: int | None = None,
    ) -> np.ndarray:
        use_batch = batch_size or self.batch_size
        use_max_length = max_length or self.max_length
        out = np.empty((len(texts), self.dimension), dtype=np.float16)
        cursor = 0
        while cursor < len(texts):
            stop = min(cursor + use_batch, len(texts))
            try:
                tokens = self.tokenizer(
                    list(texts[cursor:stop]),
                    padding=True,
                    truncation=True,
                    max_length=use_max_length,
                    return_tensors="pt",
                ).to(self.device)
                hidden = self.model(**tokens).last_hidden_state
                embeddings = F.normalize(last_token_pool(hidden, tokens["attention_mask"]), p=2, dim=1)
                out[cursor:stop] = embeddings.float().cpu().numpy().astype(np.float16)
                cursor = stop
                self.last_effective_batch_size = use_batch
                del tokens, hidden, embeddings
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if use_batch == 1:
                    raise
                use_batch = max(1, use_batch // 2)
                LOG.warning("CUDA OOM; retrying with batch size %d", use_batch)
        return out

    def encode_iter(
        self,
        texts: Sequence[str],
        output: np.ndarray,
        batch_size: int | None = None,
        max_length: int | None = None,
    ) -> None:
        use_batch = batch_size or self.batch_size
        start = 0
        while start < len(texts):
            stop = min(start + use_batch, len(texts))
            output[start:stop] = self.encode(
                texts[start:stop], batch_size=use_batch, max_length=max_length
            )
            use_batch = min(use_batch, self.last_effective_batch_size)
            if start == 0 or stop == len(texts) or stop % 1000 < use_batch:
                LOG.info("encoded %d/%d", stop, len(texts))
            output.flush()
            start = stop


class InstructionPrefixedTexts(Sequence[str]):
    """Apply a passage instruction lazily so large corpora are not duplicated in RAM."""

    def __init__(self, texts: Sequence[str], instruction: str):
        self.texts = texts
        self.prefix = f"Instruct: {(instruction or '').strip()}\n"

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index):
        selected = self.texts[index]
        if isinstance(index, slice):
            return [self.prefix + (text or "").strip() for text in selected]
        return self.prefix + (selected or "").strip()


def _cache_fingerprint(
    model_path: str,
    base_model: str,
    task: TaskData,
    max_length: int,
    document_instruction: str,
) -> str:
    payload = {
        "model_path": str(Path(model_path).resolve()) if Path(model_path).exists() else model_path,
        "base_model": base_model,
        "cache_key": task.cache_key or task.name,
        "corpus_size": len(task.corpus_ids),
        "first_id": task.corpus_ids[0] if task.corpus_ids else None,
        "last_id": task.corpus_ids[-1] if task.corpus_ids else None,
        "max_length": max_length,
        "format": (
            f"instructed-doc-strip-leftpad-lasttoken-l2-v3:{document_instruction}"
            if document_instruction
            else "raw-doc-leftpad-lasttoken-l2-v1"
        ),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def corpus_embeddings(
    encoder: QwenEncoder,
    task: TaskData,
    cache_root: Path,
    model_path: str,
    base_model: str,
    max_length: int,
    keep_cache: bool,
    passage_batch_size: int,
    document_instruction: str,
) -> np.ndarray:
    fingerprint = _cache_fingerprint(
        model_path,
        base_model,
        task,
        max_length,
        document_instruction,
    )
    task_dir = cache_root / (task.cache_key or task.name)
    meta_path = task_dir / "corpus_embeddings.meta.json"
    mmap_path = task_dir / "corpus_embeddings.f16.mmap"
    shape = (len(task.corpus_ids), encoder.dimension)
    if keep_cache and meta_path.exists() and mmap_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("fingerprint") == fingerprint and tuple(meta["shape"]) == shape:
            LOG.info("reusing corpus cache %s", mmap_path)
            return np.memmap(mmap_path, mode="r", dtype=np.float16, shape=shape)

    task_dir.mkdir(parents=True, exist_ok=True)
    target_path = mmap_path if keep_cache else task_dir / f"temporary-{os.getpid()}.f16.mmap"
    matrix = np.memmap(target_path, mode="w+", dtype=np.float16, shape=shape)
    corpus_texts = (
        InstructionPrefixedTexts(task.corpus_texts, document_instruction)
        if document_instruction
        else task.corpus_texts
    )
    encoder.encode_iter(
        corpus_texts,
        matrix,
        batch_size=passage_batch_size,
        max_length=max_length,
    )
    matrix.flush()
    if keep_cache:
        meta = {
            "fingerprint": fingerprint,
            "shape": list(shape),
            "dtype": "float16",
            "corpus_ids": "corpus_ids.json",
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "document_instruction": document_instruction,
        }
        (task_dir / "corpus_ids.json").write_text(json.dumps(task.corpus_ids))
        meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    return matrix


class FaissSearchIndex:
    """Keep GPU resources alive alongside a FAISS search index."""

    def __init__(self, index: Any, resources: Any = None, device: int | None = None):
        self.index = index
        self.resources = resources
        self.device = device

    @property
    def ntotal(self) -> int:
        return int(self.index.ntotal)

    def add(self, values: np.ndarray) -> None:
        self.index.add(values)

    def search(self, values: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
        return self.index.search(values, top_k)


def build_index(
    matrix: np.ndarray,
    add_batch: int = 4096,
    gpu_faiss: bool = False,
) -> FaissSearchIndex:
    if faiss is None:
        raise RuntimeError("faiss is required for exact inner-product search")
    cpu_index = faiss.IndexFlatIP(matrix.shape[1])
    resources = None
    device = None
    index: Any = cpu_index
    if gpu_faiss:
        if not hasattr(faiss, "StandardGpuResources") or faiss.get_num_gpus() < 1:
            # requirements-eval.txt deliberately installs the portable CPU wheel.
            # A CUDA-enabled FAISS build is an optional acceleration, not a
            # correctness requirement.  Falling back here makes the documented
            # quick start work in a clean environment while preserving exact
            # float32 IndexFlatIP scoring.
            LOG.warning(
                "GPU FAISS requested but unavailable; using exact CPU FAISS. "
                "Install a CUDA-enabled FAISS build for faster search."
            )
            gpu_faiss = False
    if gpu_faiss:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            gc.collect()
            torch.cuda.empty_cache()
        resources = faiss.StandardGpuResources()
        resources.setTempMemory(256 * 1024 * 1024)
        options = faiss.GpuClonerOptions()
        options.useFloat16 = False
        device = 0
        index = faiss.index_cpu_to_gpu(resources, device, cpu_index, options)
        LOG.info("using exact float32 GPU FAISS on visible device %d", device)
    wrapped = FaissSearchIndex(index=index, resources=resources, device=device)
    try:
        for start in range(0, len(matrix), add_batch):
            stop = min(start + add_batch, len(matrix))
            wrapped.add(np.asarray(matrix[start:stop], dtype=np.float32))
        return wrapped
    except RuntimeError as exc:
        if not gpu_faiss or "out of memory" not in str(exc).lower():
            raise
        # Long BRIGHT corpora can leave enough allocator fragmentation after
        # document encoding that a full float32 GPU IndexFlat no longer fits.
        # Falling back to CPU preserves exact float32 scoring and, because the
        # corpus mmap is already complete, avoids another multi-hour encoding.
        LOG.warning(
            "GPU FAISS index allocation failed; falling back to exact CPU FAISS: %s",
            exc,
        )
        del wrapped, index, resources
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        cpu_fallback = FaissSearchIndex(index=faiss.IndexFlatIP(matrix.shape[1]))
        for start in range(0, len(matrix), add_batch):
            stop = min(start + add_batch, len(matrix))
            cpu_fallback.add(np.asarray(matrix[start:stop], dtype=np.float32))
        return cpu_fallback


def _filter_rankings(
    ids: np.ndarray,
    scores: np.ndarray,
    qids: Sequence[str],
    corpus_ids: Sequence[str],
    excluded: Mapping[str, set[str]],
    top_k: int,
    provisional: Sequence[str] | None = None,
) -> tuple[list[list[str]], list[list[float]]]:
    out_ids: list[list[str]] = []
    out_scores: list[list[float]] = []
    for row_idx, qid in enumerate(qids):
        banned = set(excluded.get(qid, set()))
        if provisional is not None:
            banned.add(provisional[row_idx])
        selected_ids: list[str] = []
        selected_scores: list[float] = []
        for idx, score in zip(ids[row_idx], scores[row_idx]):
            did = corpus_ids[int(idx)]
            if did in banned:
                continue
            selected_ids.append(did)
            selected_scores.append(float(score))
            if len(selected_ids) == top_k:
                break
        out_ids.append(selected_ids)
        out_scores.append(selected_scores)
    return out_ids, out_scores


def search(
    index: FaissSearchIndex,
    embeddings: np.ndarray,
    task: TaskData,
    top_k: int,
    provisional: Sequence[str] | None = None,
) -> tuple[list[list[str]], list[list[float]]]:
    max_excluded = max((len(v) for v in task.excluded_ids.values()), default=0)
    extra = max_excluded + (1 if provisional is not None else 0)
    requested = min(index.ntotal, top_k + extra)
    if index.device is not None and requested > 2048:
        LOG.info(
            "capping GPU FAISS candidate depth from %d to 2048 for per-query exclusions",
            requested,
        )
        requested = min(index.ntotal, 2048)
    scores, ids = index.search(np.asarray(embeddings, dtype=np.float32), requested)
    rankings, ranking_scores = _filter_rankings(
        ids,
        scores,
        task.query_ids,
        task.corpus_ids,
        task.excluded_ids,
        top_k,
        provisional,
    )
    minimum = min(top_k, TOP_K_TRACE)
    short = sum(len(row) < minimum for row in rankings)
    if short:
        LOG.warning(
            "%d/%d queries retained fewer than %d candidates after exclusions",
            short,
            len(rankings),
            minimum,
        )
    return rankings, ranking_scores


def ndcg_at_10(ranking: Sequence[str], rels: Mapping[str, int]) -> float:
    def gain(relevance: int) -> float:
        return float((2**relevance) - 1)

    dcg = sum(
        gain(int(rels.get(did, 0))) / math.log2(rank + 2)
        for rank, did in enumerate(ranking[:10])
    )
    ideal = sorted((int(v) for v in rels.values()), reverse=True)[:10]
    idcg = sum(gain(rel) / math.log2(rank + 2) for rank, rel in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def evaluate_rankings(
    task: TaskData, rankings: Sequence[Sequence[str]], qid_subset: set[str] | None = None
) -> float:
    values = [
        ndcg_at_10(ranking, task.qrels[qid])
        for qid, ranking in zip(task.query_ids, rankings)
        if qid_subset is None or qid in qid_subset
    ]
    return float(np.mean(values)) if values else 0.0


def weighted_rrf(
    first: Sequence[Sequence[str]],
    second: Sequence[Sequence[str]],
    second_weight: float,
    top_k: int,
    constant: int = 60,
) -> list[list[str]]:
    output = []
    for base, recovery in zip(first, second):
        scores: dict[str, float] = {}
        for rank, did in enumerate(base):
            scores[did] = scores.get(did, 0.0) + 1.0 / (constant + rank + 1)
        for rank, did in enumerate(recovery):
            scores[did] = scores.get(did, 0.0) + second_weight / (constant + rank + 1)
        output.append(sorted(scores, key=scores.__getitem__, reverse=True)[:top_k])
    return output


def l2_normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)


def score_fusion(
    first_ids: Sequence[Sequence[str]],
    first_scores: Sequence[Sequence[float]],
    second_ids: Sequence[Sequence[str]],
    second_scores: Sequence[Sequence[float]],
    second_weight: float,
    top_k: int,
    mode: str,
    temperature: float = 0.05,
) -> tuple[list[list[str]], list[list[float]]]:
    """Fuse two query-result score distributions without another index search."""

    def normalized(scores: Sequence[float]) -> np.ndarray:
        values = np.asarray(scores, dtype=np.float64)
        if mode == "minmax":
            low = float(values.min())
            span = max(float(values.max()) - low, 1e-12)
            return (values - low) / span
        if mode == "softmax":
            logits = (values - float(values.max())) / max(temperature, 1e-6)
            probs = np.exp(logits)
            return probs / max(float(probs.sum()), 1e-12)
        raise ValueError(f"unsupported score-fusion mode: {mode}")

    output_ids: list[list[str]] = []
    output_scores: list[list[float]] = []
    for base_ids, base_scores, recovery_ids, recovery_scores in zip(
        first_ids, first_scores, second_ids, second_scores
    ):
        scores: dict[str, float] = {}
        for did, value in zip(base_ids, normalized(base_scores)):
            scores[did] = scores.get(did, 0.0) + float(value)
        for did, value in zip(recovery_ids, normalized(recovery_scores)):
            scores[did] = scores.get(did, 0.0) + second_weight * float(value)
        ranked = sorted(scores, key=scores.__getitem__, reverse=True)[:top_k]
        output_ids.append(ranked)
        output_scores.append([scores[did] for did in ranked])
    return output_ids, output_scores


def select_rankings(
    base_ids: Sequence[Sequence[str]],
    base_scores: Sequence[Sequence[float]],
    alternate_ids: Sequence[Sequence[str]],
    alternate_scores: Sequence[Sequence[float]],
    active: np.ndarray,
) -> tuple[list[list[str]], list[list[float]]]:
    ids = [
        list(alternate if enabled else base)
        for base, alternate, enabled in zip(base_ids, alternate_ids, active)
    ]
    scores = [
        list(alternate if enabled else base)
        for base, alternate, enabled in zip(base_scores, alternate_scores, active)
    ]
    return ids, scores


def _trace_rows(
    task: TaskData,
    method_rankings: Mapping[str, Sequence[Sequence[str]]],
    method_scores: Mapping[str, Sequence[Sequence[float]]],
    provisional: Sequence[str],
) -> Iterator[dict[str, Any]]:
    for idx, qid in enumerate(task.query_ids):
        rels = task.qrels[qid]
        yield {
            "task": task.name,
            "query_id": qid,
            "query_group": task.query_groups.get(qid),
            "query": task.query_texts[idx],
            "instruction": task.query_instructions[idx],
            "provisional_top1": provisional[idx],
            "provisional_top1_relevance": int(rels.get(provisional[idx], 0)),
            "rankings": {
                method: [
                    {
                        "doc_id": did,
                        "score": (
                            float(method_scores[method][idx][rank])
                            if method in method_scores
                            and rank < len(method_scores[method][idx])
                            else None
                        ),
                        "relevance": int(rels.get(did, 0)),
                    }
                    for rank, did in enumerate(rankings[idx][:TOP_K_TRACE])
                ]
                for method, rankings in method_rankings.items()
            },
        }


def evaluate_task(
    task: TaskData,
    encoder: QwenEncoder,
    output_dir: Path,
    cache_root: Path,
    model_path: str,
    base_model: str,
    max_length: int,
    keep_cache: bool,
    passage_batch_size: int,
    recovery: bool,
    gpu_faiss: bool,
    coupling_sweep: bool,
    skip_trajectories: bool,
    document_instruction: str,
    trainer_query_space: bool,
    query_max_length: int,
) -> dict[str, Any]:
    task_dir = output_dir / re.sub(r"[^A-Za-z0-9_.-]+", "_", task.name)
    task_dir.mkdir(parents=True, exist_ok=True)
    matrix = corpus_embeddings(
        encoder,
        task,
        cache_root,
        model_path,
        base_model,
        max_length,
        keep_cache,
        passage_batch_size,
        document_instruction,
    )
    temporary_matrix = (
        Path(str(getattr(matrix, "filename", ""))) if not keep_cache else None
    )
    index = build_index(matrix, gpu_faiss=gpu_faiss)
    if temporary_matrix is not None and not coupling_sweep:
        del matrix
        temporary_matrix.unlink(missing_ok=True)
    formatted_queries = [
        format_query(inst, query, trainer_query_space)
        for inst, query in zip(task.query_instructions, task.query_texts)
    ]
    base_embeddings = encoder.encode(
        formatted_queries, max_length=query_max_length
    )
    base_rank, base_scores = search(index, base_embeddings, task, TOP_K_SEARCH)
    methods: dict[str, list[list[str]]] = {"baseline": base_rank}
    method_scores: dict[str, list[list[float]]] = {"baseline": base_scores}
    provisional = [ranking[0] for ranking in base_rank]

    if recovery:
        doc_by_id = dict(zip(task.corpus_ids, task.corpus_texts))
        recovery_queries = [
            format_recovery_query(query, doc_by_id[did], trainer_query_space)
            for query, did in zip(task.query_texts, provisional)
        ]
        recovery_embeddings = encoder.encode(
            recovery_queries, max_length=query_max_length
        )
        recovery_rank, recovery_scores = search(
            index,
            recovery_embeddings,
            task,
            TOP_K_SEARCH,
            provisional=provisional,
        )
        methods["recovery_only"] = recovery_rank
        method_scores["recovery_only"] = recovery_scores

        latent_additions: dict[float, str] = {}
        alphas = (0.25, 0.5, 1.0)
        if coupling_sweep:
            alphas = (0.1, 0.15, 0.2, 0.25, 0.35, 0.5, 0.75, 1.0)
        for alpha in alphas:
            name = f"latent_add_a{str(alpha).replace('.', '')}"
            fused = l2_normalize(
                np.asarray(base_embeddings, dtype=np.float32)
                + alpha * np.asarray(recovery_embeddings, dtype=np.float32)
            )
            rank, scores = search(index, fused, task, TOP_K_SEARCH)
            methods[name] = rank
            method_scores[name] = scores
            latent_additions[alpha] = name

        methods["rrf_recovery_w05"] = weighted_rrf(base_rank, recovery_rank, 0.5, TOP_K_SEARCH)

        margins = np.asarray(
            [
                (scores[0] - scores[1]) if len(scores) > 1 else float("inf")
                for scores in base_scores
            ],
            dtype=np.float32,
        )
        threshold = float(np.median(margins))
        gated = np.asarray(base_embeddings, dtype=np.float32).copy()
        active = margins <= threshold
        gated[active] += 0.5 * np.asarray(recovery_embeddings, dtype=np.float32)[active]
        gated /= np.maximum(np.linalg.norm(gated, axis=1, keepdims=True), 1e-12)
        rank, scores = search(index, gated, task, TOP_K_SEARCH)
        methods["gated_add_a05_lowmargin50"] = rank
        method_scores["gated_add_a05_lowmargin50"] = scores

        if coupling_sweep:
            base32 = np.asarray(base_embeddings, dtype=np.float32)
            recovery32 = np.asarray(recovery_embeddings, dtype=np.float32)
            dot = np.sum(base32 * recovery32, axis=1, keepdims=True)
            recovery_orthogonal = recovery32 - dot * base32
            for alpha in (0.25, 0.5, 1.0):
                name = f"latent_orth_a{str(alpha).replace('.', '')}"
                fused = l2_normalize(base32 + alpha * recovery_orthogonal)
                rank, scores = search(index, fused, task, TOP_K_SEARCH)
                methods[name] = rank
                method_scores[name] = scores

            corpus_position = {did: idx for idx, did in enumerate(task.corpus_ids)}
            provisional_embeddings = np.asarray(
                matrix[[corpus_position[did] for did in provisional]],
                dtype=np.float32,
            )
            for alpha, beta in ((0.25, 0.1), (0.25, 0.25), (0.5, 0.1), (0.5, 0.25)):
                name = (
                    f"latent_repel_a{str(alpha).replace('.', '')}"
                    f"_b{str(beta).replace('.', '')}"
                )
                fused = l2_normalize(
                    base32 + alpha * recovery32 - beta * provisional_embeddings
                )
                rank, scores = search(index, fused, task, TOP_K_SEARCH)
                methods[name] = rank
                method_scores[name] = scores

            for weight in (0.1, 0.25, 1.0):
                name = f"rrf_recovery_w{str(weight).replace('.', '')}"
                methods[name] = weighted_rrf(
                    base_rank, recovery_rank, weight, TOP_K_SEARCH
                )

            for mode in ("minmax", "softmax"):
                for weight in (0.1, 0.25, 0.5, 1.0):
                    name = (
                        f"score_{mode}_recovery_w"
                        f"{str(weight).replace('.', '')}"
                    )
                    rank, scores = score_fusion(
                        base_rank,
                        base_scores,
                        recovery_rank,
                        recovery_scores,
                        weight,
                        TOP_K_SEARCH,
                        mode,
                    )
                    methods[name] = rank
                    method_scores[name] = scores

            for percentile in (10, 20, 30, 40):
                percentile_active = margins <= float(np.percentile(margins, percentile))
                for alpha in (0.25, 0.5, 1.0):
                    source = latent_additions[alpha]
                    name = (
                        f"gate_margin_p{percentile}_"
                        f"{source}"
                    )
                    rank, scores = select_rankings(
                        base_rank,
                        base_scores,
                        methods[source],
                        method_scores[source],
                        percentile_active,
                    )
                    methods[name] = rank
                    method_scores[name] = scores
    else:
        threshold = None
        active = np.zeros(len(task.query_ids), dtype=bool)

    metrics: dict[str, Any] = {
        method: {"ndcg_at_10": evaluate_rankings(task, ranking)}
        for method, ranking in methods.items()
    }
    if task.query_groups:
        for method, ranking in methods.items():
            metrics[method]["groups"] = {
                group: evaluate_rankings(
                    task,
                    ranking,
                    {qid for qid, value in task.query_groups.items() if value == group},
                )
                for group in sorted(set(task.query_groups.values()))
            }
    result = {
        "task": task.name,
        "parent": task.parent,
        "num_corpus": len(task.corpus_ids),
        "num_queries": len(task.query_ids),
        "metrics": metrics,
        "recovery": recovery,
        "gating": {
            "definition": "baseline top1-top2 score margin <= within-task median",
            "threshold": threshold,
            "activation_rate": float(np.mean(active)) if recovery else 0.0,
        },
        "coupling_sweep": coupling_sweep,
    }
    (task_dir / "metrics.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    if not skip_trajectories:
        with gzip.open(task_dir / "trajectories.jsonl.gz", "wt", encoding="utf-8") as handle:
            for row in _trace_rows(task, methods, method_scores, provisional):
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    if temporary_matrix is not None and coupling_sweep:
        del matrix
        temporary_matrix.unlink(missing_ok=True)
    return result


def aggregate_results(benchmark: str, results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    methods = sorted({method for result in results for method in result["metrics"]})
    aggregate: dict[str, Any] = {"benchmark": benchmark, "methods": {}}
    for method in methods:
        if benchmark == "coir":
            parent_scores: dict[str, list[float]] = {}
            for result in results:
                if method in result["metrics"]:
                    parent_scores.setdefault(str(result["parent"]), []).append(
                        float(result["metrics"][method]["ndcg_at_10"])
                    )
            parent_macro = {key: float(np.mean(value)) for key, value in parent_scores.items()}
            groups: dict[str, float] = {}
            group_members = {
                "code2code_avg": [
                    "codetrans-dl",
                    "codetrans-contest",
                    "codesearchnet-ccr",
                ],
                "code2text_avg": ["codesearchnet"],
                "text2code_avg": ["cosqa", "apps", "synthetic-text2sql"],
                "hybrid_avg": [
                    "stackoverflow-qa",
                    "codefeedback-st",
                    "codefeedback-mt",
                ],
            }
            for group, members in group_members.items():
                if all(member in parent_macro for member in members):
                    groups[group] = float(np.mean([parent_macro[member] for member in members]))
            aggregate["methods"][method] = {
                "ndcg_at_10": float(np.mean(list(parent_macro.values()))),
                "parent_tasks": parent_macro,
                "groups": groups,
            }
        elif benchmark == "toolret":
            item = results[0]["metrics"][method]
            raw_groups = item.get("groups", {})
            if any("::" in key for key in raw_groups):
                category_tasks: dict[str, list[float]] = {}
                for key, value in raw_groups.items():
                    category, _task = key.split("::", 1)
                    category_tasks.setdefault(category, []).append(float(value))
                category_macro = {
                    category: float(np.mean(values))
                    for category, values in category_tasks.items()
                }
                all_task_macro = float(np.mean(list(raw_groups.values())))
            else:
                category_macro = raw_groups
                all_task_macro = float(item["ndcg_at_10"])
            aggregate["methods"][method] = {
                "ndcg_at_10": all_task_macro,
                "groups": category_macro,
                "tasks": raw_groups,
            }
        else:
            values = [
                float(result["metrics"][method]["ndcg_at_10"])
                for result in results
                if method in result["metrics"]
            ]
            aggregate["methods"][method] = {
                "ndcg_at_10": float(np.mean(values)),
                "tasks": {
                    str(result["task"]): float(result["metrics"][method]["ndcg_at_10"])
                    for result in results
                    if method in result["metrics"]
                },
            }
    return aggregate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", choices=["nanobeir", "toolret", "coir", "bright"], required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--base-model", default=QWEN_BASE)
    parser.add_argument("--model-kind", choices=["qwen", "checkpoint"], required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--corpus-cache-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--query-max-length",
        type=int,
        default=4096,
        help="Query-side maximum length; RDR-8B was trained with 4096.",
    )
    parser.add_argument(
        "--passage-max-length",
        type=int,
        default=2048,
        help="Passage-side maximum length; RDR-8B was trained with 2048.",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--passage-batch-size", type=int, default=4)
    parser.add_argument(
        "--document-instruction",
        default="",
        help=(
            "Optional trainer-style passage instruction. Documents become "
            "'Instruct: {instruction}\\n{document}'."
        ),
    )
    parser.add_argument(
        "--trainer-query-space",
        action="store_true",
        help="Use the exact training delimiter 'Query: {query}' instead of 'Query:{query}'.",
    )
    parser.add_argument("--recovery", action="store_true")
    parser.add_argument(
        "--coupling-sweep",
        action="store_true",
        help="Run the expanded query-side recovery coupling family.",
    )
    parser.add_argument(
        "--skip-trajectories",
        action="store_true",
        help="Write metrics only; useful for large coupling sweeps.",
    )
    parser.add_argument("--keep-corpus-cache", action="store_true")
    parser.add_argument("--gpu-faiss", action="store_true")
    parser.add_argument(
        "--task-filter",
        default="",
        help="Comma-separated task/domain names for one parallel worker.",
    )
    parser.add_argument(
        "--summary-name",
        default="summary.json",
        help="Per-worker summary filename when workers share an output root.",
    )
    parser.add_argument(
        "--skip-completed",
        action="store_true",
        help=(
            "Reuse task metrics already present in this exact output root. "
            "This is intended for safe resume/rebalancing within one run tag."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    document_instruction = (args.document_instruction or "").strip()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_root = Path(args.corpus_cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    loaders = {
        "nanobeir": load_nanobeir,
        "toolret": load_toolret,
        "coir": load_coir,
        "bright": load_bright,
    }
    selected = {item for item in args.task_filter.split(",") if item} or None
    tasks = loaders[args.benchmark](args.cache_dir, selected)
    if not tasks:
        raise ValueError(f"task filter selected no {args.benchmark} tasks: {selected}")
    results = []
    pending_tasks = []
    for task in tasks:
        metrics_path = (
            output_dir
            / re.sub(r"[^A-Za-z0-9_.-]+", "_", task.name)
            / "metrics.json"
        )
        if args.skip_completed and metrics_path.is_file():
            try:
                completed = json.loads(metrics_path.read_text())
            except (OSError, json.JSONDecodeError):
                completed = None
            if (
                isinstance(completed, dict)
                and completed.get("task") == task.name
                and bool(completed.get("recovery")) == bool(args.recovery)
                and bool(completed.get("coupling_sweep")) == bool(args.coupling_sweep)
            ):
                LOG.info("reusing completed task %s from %s", task.name, metrics_path)
                results.append(completed)
                continue
        pending_tasks.append(task)

    encoder = None
    if pending_tasks:
        encoder = QwenEncoder(
            args.model_path,
            args.base_model,
            args.device,
            max(args.query_max_length, args.passage_max_length),
            args.batch_size,
        )
    for task in pending_tasks:
        LOG.info(
            "starting %s: corpus=%d queries=%d",
            task.name,
            len(task.corpus_ids),
            len(task.query_ids),
        )
        results.append(
            evaluate_task(
                task=task,
                encoder=encoder,
                output_dir=output_dir,
                cache_root=cache_root,
                model_path=args.model_path,
                base_model=args.base_model,
                max_length=args.passage_max_length,
                keep_cache=args.keep_corpus_cache,
                passage_batch_size=args.passage_batch_size,
                recovery=args.recovery,
                gpu_faiss=args.gpu_faiss,
                coupling_sweep=args.coupling_sweep,
                skip_trajectories=args.skip_trajectories,
                document_instruction=document_instruction,
                trainer_query_space=args.trainer_query_space,
                query_max_length=args.query_max_length,
            )
        )
    summary = aggregate_results(args.benchmark, results)
    summary.update(
        {
            "model_path": args.model_path,
            "model_kind": args.model_kind,
            "base_model": args.base_model,
            "query_format": (
                "Instruct: {task}\\nQuery: {query}"
                if args.trainer_query_space
                else "Instruct: {task}\\nQuery:{query}"
            ),
            "document_format": (
                f"Instruct: {document_instruction}\\n{{document}}"
                if document_instruction
                else "raw"
            ),
            "document_instruction": document_instruction,
            "pooling": "left-padding last-token L2",
            "query_max_length": args.query_max_length,
            "passage_max_length": args.passage_max_length,
            "recovery_instruction": RECOVERY_INSTRUCTION if args.recovery else None,
            "coupling_sweep": args.coupling_sweep,
            "skip_trajectories": args.skip_trajectories,
            "gpu_faiss": args.gpu_faiss,
            "task_filter": sorted(selected) if selected else None,
            "skip_completed": args.skip_completed,
        }
    )
    (output_dir / args.summary_name).write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    LOG.info("complete: %s", output_dir / args.summary_name)


if __name__ == "__main__":
    main()
