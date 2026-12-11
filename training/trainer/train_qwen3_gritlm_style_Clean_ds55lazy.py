#!/usr/bin/env python3
"""
GritLM-style training for Qwen3 with FSDP + GradCache support
Based on GritLM implementation but adapted for Qwen3 embedding model training
"""

import logging
import json
import os
import random
from dataclasses import dataclass, field
from typing import List, Optional, Iterator
import glob
import re

# Memory optimizations (like GritLM)
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:256"
os.environ["TOKENIZERS_PARALLELISM"] = "false"  # Avoid warnings
os.environ["CUDA_LAUNCH_BLOCKING"] = "0"  # Async CUDA operations
os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "1"  # Better error handling
# CRITICAL: GritLM requires this for FSDP + GradCache timeout handling
os.environ["NCCL_ASYNC_ERROR_HANDLING"] = "1"  # Required by GritLM

# Weights & Biases: authenticate with `wandb login` or WANDB_API_KEY in your environment (never in code).
# Project and entity can be set with WANDB_PROJECT / WANDB_ENTITY.
os.environ.setdefault("WANDB_PROJECT", "rdr-training")
os.environ.setdefault("WANDB_IGNORE_GLOBS", "*.pt,*.bin,*.ckpt,*.safetensors,checkpoint-*")
os.environ.setdefault("WANDB_WATCH", "false")

import torch
import torch.distributed as dist
import numpy as np
from transformers import (
    AutoTokenizer, AutoModel, HfArgumentParser, 
    Trainer, TrainingArguments, set_seed, TrainerCallback
)
from transformers.file_utils import ModelOutput
from datasets import load_from_disk
from torch.utils.data import Dataset
from torch.utils.data.sampler import RandomSampler
from torch.utils.data.distributed import DistributedSampler

# Import wandb for logging
import wandb

# Set up logging to /logs folder
def setup_logging():
    """Setup logging to both console and file in /logs folder"""
    import datetime
    
    # Create logs directory
    logs_dir = os.path.join(os.getcwd(), "logs")
    os.makedirs(logs_dir, exist_ok=True)
    
    # Create timestamped log file
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(logs_dir, f"qwen3_fsdp_training_{timestamp}.log")
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    
    logger = logging.getLogger(__name__)
    logger.info(f"📝 Logging to: {log_file}")
    logger.info(f"📁 Working directory: {os.getcwd()}")
    
    return logger

# Set up logging first
logger = setup_logging()

# Try to import GradCache
try:
    from grad_cache import GradCache
    GRADCACHE_AVAILABLE = True
except ImportError:
    logger.warning("GradCache not available, falling back to standard training")
    GRADCACHE_AVAILABLE = False

# Base directory for default output paths (RDR_TRAIN_HOME, default: the working directory).
HOME = os.environ.get("RDR_TRAIN_HOME", os.getcwd())

"""
RESUME TRAINING USAGE:
======================

If your training crashes after many hours, you can resume from where you left off:

METHOD 1: Auto-resume (Recommended) ⭐
-------------------------------------
Provide the model folder path and the script will automatically find the latest checkpoint with optimizer state:

    python train_qwen3_gritlm_style_SaveOptimizer_old.py \
        --continue_from /path/to/models/Qwen3-ReasonIR-4B-fsdp-gritlm-20250106_143022 \
        --save_optimizer_state True \
        ... (all other original training args - but DON'T provide --output_dir)

This will:
1. Scan the folder for checkpoint-* directories
2. Find the latest checkpoint that has optimizer state saved
3. Resume training from that exact point (with optimizer state)
4. Continue saving checkpoints in the same folder
5. Automatically set output_dir to the continue_from folder

CRITICAL: Do NOT provide --output_dir when using --continue_from!
          The output_dir will be automatically set to match continue_from.

METHOD 2: Manual resume
------------------------
Specify the exact checkpoint folder:

    python train_qwen3_gritlm_style_SaveOptimizer_old.py \
        --checkpoint_folder /path/to/models/Qwen3-ReasonIR-4B-fsdp-gritlm-20250106_143022/checkpoint-1500 \
        --output_dir /path/to/models/Qwen3-ReasonIR-4B-fsdp-gritlm-20250106_143022 \
        ... (other args)

IMPORTANT: 
- Make sure --save_optimizer_state was True during the original training run
- The --output_dir MUST match the original model folder for proper resuming
- If output_dir doesn't match, training will start from step 0 again!
"""

@dataclass
class ModelArguments:
    """Arguments for model configuration"""
    model_name_or_path: str = field(default="Qwen/Qwen3-Embedding-4B")
    pooling_method: str = field(default="lasttoken")  # Qwen3 uses last token pooling
    normalized: bool = field(default=True)
    attn_implementation: str = field(default="flash_attention_2")

@dataclass
class DataArguments:
    """Arguments for data configuration"""
    train_data: str = field(default="data/training/reasonIR_data")
    query_max_len: int = field(default=512)
    passage_max_len: int = field(default=512)
    
    # CRITICAL: train_group_size = number of passages per query (1 pos + N neg)
    # Must be consistent across all samples for correct loss calculation!
    train_group_size: int = field(default=3)  # 1 pos + 2 neg for unified format
    
    # Harmonized batching configuration (like GRITLM)
    use_harmonized_batching: bool = field(default=False)  # Default: False = basic distributed Random sampler
    
    # PRE-TOKENIZED DATA: Path to preprocessed dataset (created by preprocess_training_data.py)
    # When provided, skips all text processing and tokenization for instant loading
    # Use this when resuming training to avoid 15+ minute preprocessing time
    preprocessed_data_path: Optional[str] = field(default=None)

@dataclass
class CustomTrainingArguments(TrainingArguments):
    """Custom training arguments for Qwen3 embedding model with FSDP support"""
    temperature: float = field(default=0.02)
    negatives_cross_device: bool = field(default=True)
    
    # MEMORY-SAFE GritLM configuration for 1024 global batch size
    per_device_train_batch_size: int = field(default=16)  # Reduced from 32 for memory safety
    gradient_accumulation_steps: int = field(default=8)   # Keep GritLM default
    # This gives: 16 * 8 * 8_GPUs = 1024 global batch size (half of GritLM's 2048)
    
    # WandB integration
    report_to: List[str] = field(default_factory=lambda: ["wandb"])
    
    # CHECKPOINT CONFIGURATION: Flexible saving options
    logging_steps: int = field(default=1)   # Log loss every step
    save_steps: int = field(default=50)     # Save checkpoints every 50 steps
    save_total_limit: int = field(default=2)  # Keep only 2 most recent checkpoints (save disk space)
    
    # OPTIMIZER STATE CONTROL: Critical for scaling
    save_optimizer_state: bool = field(default=True)  # Whether to save optimizer state (expensive!)
    # When False: Only saves model weights (~6GB) - Perfect for short runs (<3 hours)
    # When True: Saves full state (~50GB) - Needed for very long runs (>24 hours) where resuming is critical
    
    # OPTIMIZER STATE RETENTION: Control how many optimizer states to keep
    # Default (None): Keep only the latest optimizer state (most disk-efficient)
    # Set to N: Keep optimizer states in the N most recent checkpoints
    optimizer_state_save_limit: Optional[int] = field(default=None)
    
    # OPTIMIZER STATE FREQUENCY: Save optimizer state every N checkpoints
    # Default (None): Save optimizer state with every checkpoint
    # Set to N: Only save optimizer state every Nth checkpoint (e.g., 2 = every other checkpoint)
    optimizer_state_save_frequency: Optional[int] = field(default=None)
    
    # EMERGENCY CHECKPOINT PROTECTION: For scheduler interruption protection
    # When set: Checkpoints saved at steps NOT divisible by this value are "emergency" checkpoints
    # Emergency checkpoints: Only keep 1 (deleted when next save happens)
    # Persistent checkpoints (step % persistent_checkpoint_steps == 0): Kept according to save_total_limit
    # 
    # Example: save_steps=10, persistent_checkpoint_steps=50
    #   - Step 10, 20, 30, 40: emergency (only keep latest)
    #   - Step 50, 100, 150: persistent (kept according to save_total_limit)
    # 
    # Default (None): All checkpoints are persistent (current behavior)
    persistent_checkpoint_steps: Optional[int] = field(default=None)
    
    # RESUME TRAINING OPTIONS (use ONE of these):
    # Option 1: Manual resume - specify exact checkpoint folder path
    checkpoint_folder: Optional[str] = field(default=None)  # e.g., "/path/to/model/checkpoint-1500"
    
    # Option 2: Auto-resume - provide model folder, automatically finds latest checkpoint with optimizer state
    # This is useful when training crashes and you want to resume from the last saved state
    continue_from: Optional[str] = field(default=None)  # e.g., "/path/to/model" (will find checkpoint-XXXX automatically)
    
    # CRITICAL: Force single-threaded data loading to avoid multiprocessing issues
    dataloader_num_workers: int = field(default=0)

@dataclass
class Qwen3TrainOutput(ModelOutput):
    q_reps: Optional[torch.Tensor] = None
    p_reps: Optional[torch.Tensor] = None
    loss: Optional[torch.Tensor] = None

class DistributedContrastiveLoss:
    """Distributed contrastive loss for FSDP training"""
    def __init__(self, temperature: float, negatives_cross_device: bool):
        self.cross_entropy = torch.nn.CrossEntropyLoss(reduction='mean')
        self.temperature = temperature
        self.negatives_cross_device = negatives_cross_device        
        if self.negatives_cross_device:
            if not dist.is_initialized():
                raise ValueError('Cannot do negatives_cross_device without distributed training')
            self.rank = dist.get_rank()
            self.world_size = dist.get_world_size()

    def __call__(self, q_reps, p_reps):
        if self.negatives_cross_device:
            q_reps = self._dist_gather_tensor(q_reps)
            p_reps = self._dist_gather_tensor(p_reps)
            
        # EXACT GritLM calculation (unchanged from reference)
        scores = self.compute_similarity(q_reps, p_reps) / self.temperature
        scores = scores.view(q_reps.size(0), -1)

        target = torch.arange(scores.size(0), device=scores.device, dtype=torch.long)
        target *= (p_reps.size(0) // q_reps.size(0))
        
        loss = self.cross_entropy(scores, target)
        return loss

    def _dist_gather_tensor(self, t: Optional[torch.Tensor]):
        if t is None: return None
        t = t.contiguous()
        all_tensors = [torch.empty_like(t) for _ in range(self.world_size)]
        dist.all_gather(all_tensors, t)
        all_tensors[self.rank] = t
        all_tensors = torch.cat(all_tensors, dim=0)
        return all_tensors

    def compute_similarity(self, q_reps, p_reps):
        if len(p_reps.size()) == 2: 
            return torch.matmul(q_reps, p_reps.transpose(0, 1))
        return torch.matmul(q_reps, p_reps.transpose(-2, -1))

class Qwen3EmbeddingModel(torch.nn.Module):
    """Qwen3 model for embedding with contrastive learning - GritLM style"""
    
    def __init__(
        self,
        model_name_or_path: str,
        pooling_method: str = 'lasttoken',
        normalized: bool = True,
        temperature: float = 0.02,
        negatives_cross_device: bool = True,
        attn_implementation: str = "flash_attention_2",
        torch_dtype: torch.dtype = torch.bfloat16,
        use_cache: bool = False,
        low_cpu_mem_usage: bool = True,
        device_map=None,
        **kwargs
    ):
        super().__init__()
        
        # Load model directly (like GritLM)
        self.model = AutoModel.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
            torch_dtype=torch_dtype,
            attn_implementation=attn_implementation,
            use_cache=use_cache,
            low_cpu_mem_usage=low_cpu_mem_usage,
            device_map=device_map,
            **kwargs
        )
        
        self.pooling_method = pooling_method
        self.normalized = normalized
        
        # Loss function
        self.emb_loss_fn = DistributedContrastiveLoss(temperature, negatives_cross_device)
        
        # Required for FSDP integration
        self.config = self.model.config
        
        logger.info(f"Created Qwen3 embedding model: {self.model.dtype} dtype, {pooling_method} pool")

    def gradient_checkpointing_enable(self, *args, **kwargs):
        """Enable gradient checkpointing for memory efficiency - EXACT GritLM pattern"""
        if hasattr(self.model, 'gradient_checkpointing_enable'):
            self.model.gradient_checkpointing_enable(*args, **kwargs)
            logger.info("✅ Gradient checkpointing enabled on underlying model")
        else:
            logger.warning("⚠️  Model doesn't support gradient_checkpointing_enable")

    def pooling(self, last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Official Qwen3 last token pooling implementation
        """
        if self.pooling_method == 'cls':
            embedding = last_hidden_states[:, 0]
        elif self.pooling_method == 'mean':
            s = torch.sum(last_hidden_states * attention_mask.unsqueeze(-1).float(), dim=1)
            d = attention_mask.sum(dim=1, keepdim=True).float()
            embedding = s / d
        elif self.pooling_method == 'lasttoken':
            # Official Qwen3 last token pooling (exactly as provided by user)
            left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
            if left_padding:
                return last_hidden_states[:, -1]
            else:
                sequence_lengths = attention_mask.sum(dim=1) - 1
                batch_size = last_hidden_states.shape[0]
                return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]
        else:
            raise NotImplementedError(f"Unknown pooling method: {self.pooling_method}")
        
        return embedding

    def encode(self, features=None, input_ids=None, attention_mask=None):
        """
        Encode input to embeddings - GritLM style
        
        Can be called in two ways:
        1. encode(features) - for training (GradCache)
        2. encode(input_ids=..., attention_mask=...) - for inference/evaluation
        """
        if features is None and input_ids is not None:
            # Direct input_ids/attention_mask call
            features = {'input_ids': input_ids, 'attention_mask': attention_mask}
        elif features is None:
            return None
            
        # Handle both dict and direct inputs
        if isinstance(features, dict):
            input_ids = features['input_ids']
            attention_mask = features['attention_mask']
        else:
            # Legacy support for direct parameters - create basic attention mask
            input_ids = features
            attention_mask = torch.ones_like(input_ids)
        
        # Forward pass through model with proper mixed precision handling
        # CRITICAL: Handle bfloat16 mixed precision for FSDP compatibility
        try:
            # Try with autocast first for mixed precision models
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=True):
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        except (RuntimeError, TypeError) as e:
            if "dtype" in str(e) or "precision" in str(e):
                # Fallback: disable autocast if there are dtype issues
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            else:
                raise e
        
        last_hidden_state = outputs.last_hidden_state
        
        # Apply Qwen3 last token pooling
        embeddings = self.pooling(last_hidden_state, attention_mask)
        
        # Normalize if requested
        if self.normalized:
            in_dtype = embeddings.dtype
            embeddings = torch.nn.functional.normalize(embeddings, dim=-1).to(in_dtype)
        
        embeddings = embeddings.contiguous()
        
        # Return format depends on how we were called
        if input_ids is not None and attention_mask is not None and features.get('input_ids') is input_ids:
            # Evaluation expects dict with q_reps
            return {"q_reps": embeddings}
        else:
            # Training expects direct tensor
            return embeddings

    def forward(
        self,
        query=None,  # GritLM format: dict with input_ids, attention_mask
        passage=None,  # GritLM format: dict with input_ids, attention_mask
        q_reps=None,
        p_reps=None,
        **kwargs  # Catch any additional arguments
    ):
        """
        Forward pass for training - EXACT GritLM compatible pattern
        
        GradCache calls this method in different ways:
        1. model(query_batch) - encode queries only
        2. model(passage_batch) - encode passages only  
        3. model(query=query_batch, passage=passage_batch) - full forward for loss
        """
        
        # EXACT GritLM pattern: handle individual encoding calls from GradCache
        if (q_reps is None) and (query is not None):
            q_reps = self.encode(query)

        if (p_reps is None) and (passage is not None):
            p_reps = self.encode(passage)
            
        # Compute loss only if we have both representations
        loss_emb = None
        if (q_reps is not None) and (p_reps is not None):
            loss_emb = self.emb_loss_fn(q_reps, p_reps)
        
        # Return GritLM-compatible output
        return Qwen3TrainOutput(
            q_reps=q_reps,
            p_reps=p_reps,
            loss=loss_emb,
        )

class PreTokenizedDataset(Dataset):
    """
    Dataset for PRE-TOKENIZED training data created by preprocess_training_data.py.
    
    This provides instant loading (seconds) instead of 15+ minute processing.
    The data is already tokenized and stored in HuggingFace Dataset format (Arrow files).
    
    CRITICAL: The preprocessing script uses EXACTLY the same logic as ReasonIRDataset
    to ensure identical data order when resuming from checkpoints.
    """
    
    def __init__(self, preprocessed_path: str, args: DataArguments, seed: int = 42):
        self.args = args
        self.seed = seed
        self.preprocessed_path = preprocessed_path
        
        # Set seed for reproducibility
        random.seed(seed)
        np.random.seed(seed)
        
        logger.info(f"⚡ Loading PRE-TOKENIZED dataset from: {preprocessed_path}")
        
        # Load the pre-tokenized dataset (instant - memory mapped)
        self.data = load_from_disk(preprocessed_path)
        logger.info(f"✅ Pre-tokenized dataset loaded: {len(self.data)} examples")
        logger.info(f"   Columns: {self.data.column_names}")
        
        # Load metadata for verification
        metadata_path = os.path.join(preprocessed_path, "preprocessing_metadata.json")
        if os.path.exists(metadata_path):
            with open(metadata_path, "r") as f:
                self.metadata = json.load(f)
            logger.info(f"📋 Loaded preprocessing metadata:")
            logger.info(f"   Original dataset: {self.metadata.get('dataset_path', 'unknown')}")
            logger.info(f"   Fingerprint: {self.metadata.get('fingerprint', 'unknown')}")
            logger.info(f"   train_group_size: {self.metadata.get('train_group_size', 'unknown')}")
            logger.info(f"   query_max_len: {self.metadata.get('query_max_len', 'unknown')}")
            logger.info(f"   passage_max_len: {self.metadata.get('passage_max_len', 'unknown')}")
            
            # Verify train_group_size matches
            if self.metadata.get('train_group_size') != args.train_group_size:
                logger.warning(f"⚠️  train_group_size mismatch: metadata={self.metadata.get('train_group_size')}, args={args.train_group_size}")
        else:
            logger.warning(f"⚠️  No preprocessing_metadata.json found at {metadata_path}")
            self.metadata = {}
        
        # Load example sources for harmonized batching
        sources_path = os.path.join(preprocessed_path, "example_sources.json")
        if os.path.exists(sources_path):
            with open(sources_path, "r") as f:
                self.example_sources = json.load(f)
            logger.info(f"✅ Loaded {len(self.example_sources):,} example sources for harmonized batching")
        else:
            # Fallback: extract from dataset
            logger.warning(f"⚠️  example_sources.json not found, extracting from dataset...")
            self.example_sources = [item["source"] for item in self.data]
        
        # Build dataset_source_counts for logging
        self.dataset_source_counts = {}
        for source in self.example_sources:
            self.dataset_source_counts[source] = self.dataset_source_counts.get(source, 0) + 1
        
        # Log unique datasets and their counts
        self._log_dataset_sources()
    
    def _log_dataset_sources(self):
        """Log unique datasets and their counts for harmonized batching"""
        logger.info("📊 Dataset Source Analysis (from pre-tokenized data):")
        total_samples = sum(self.dataset_source_counts.values())
        
        if total_samples == 0:
            logger.warning("⚠️ No samples found!")
            return
        
        # Sort by count (descending)
        sorted_sources = sorted(self.dataset_source_counts.items(), key=lambda x: x[1], reverse=True)
        
        # Show top 20 sources
        for dataset_name, count in sorted_sources[:20]:
            percentage = (count / total_samples) * 100
            logger.info(f"  📁 {dataset_name}: {count:,} samples ({percentage:.1f}%)")
        
        if len(sorted_sources) > 20:
            logger.info(f"  ... and {len(sorted_sources) - 20} more sources")
        
        logger.info(f"  🎯 Total unique datasets: {len(self.dataset_source_counts)}")
        logger.info(f"  📈 Total samples: {total_samples:,}")
        
        # Log harmonized batching availability
        if self.args.use_harmonized_batching:
            logger.info("🎯 Harmonized batching ENABLED - batches will prioritize same dataset sources")
        else:
            logger.info("🎲 Standard random sampling ENABLED - batches will be fully random")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        """Return pre-tokenized data for a single example."""
        if idx >= len(self.data):
            raise IndexError(f"Index {idx} out of range for dataset of size {len(self.data)}")
        
        item = self.data[idx]
        
        # Return dict with tokenized data
        result = {
            "query_input_ids": item["query_input_ids"],
            "query_attention_mask": item["query_attention_mask"],
            "passage_input_ids": [],
            "passage_attention_mask": [],
        }
        
        # Collect passage tokens
        train_group_size = self.args.train_group_size
        for i in range(train_group_size):
            result["passage_input_ids"].append(item[f"passage_{i}_input_ids"])
            result["passage_attention_mask"].append(item[f"passage_{i}_attention_mask"])
        
        return result


class ReasonIRDataset(Dataset):
    """
    Dataset for training data - GritLM structure with dataset source tracking.
    
    Expected format (unified):
        Query, Query_Instruction, Document, Document_Instruction,
        Hard_Negative_1, Hard_Negative_1_Instruction,
        Hard_Negative_2, Hard_Negative_2_Instruction, Source
    
    NOTE: For faster loading when resuming from checkpoints, use PreTokenizedDataset
    with data preprocessed by preprocess_training_data.py
    """
    
    def __init__(self, data_path: str, tokenizer, args: DataArguments, seed: int = 42):
        self.tokenizer = tokenizer
        self.args = args
        self.seed = seed
        
        # Set seed for reproducibility
        random.seed(seed)
        np.random.seed(seed)
        
        # Load data
        logger.info(f"Loading dataset from: {data_path}")
        dataset = load_from_disk(data_path)
        
        # Handle both Dataset and DatasetDict formats
        from datasets import Dataset as HFDataset, DatasetDict
        if isinstance(dataset, DatasetDict):
            # It's a DatasetDict with splits
            if "train" in dataset:
                self.data = dataset["train"]
            else:
                # Use first available split
                split_name = list(dataset.keys())[0]
                logger.warning(f"No 'train' split found, using '{split_name}' split")
                self.data = dataset[split_name]
        elif isinstance(dataset, HFDataset):
            # It's already a plain Dataset (no splits)
            self.data = dataset
        else:
            raise ValueError(f"Unexpected dataset type: {type(dataset)}")
        
        logger.info(f"Raw dataset loaded: {len(self.data)} items")
        logger.info(f"Columns: {self.data.column_names}")
        
        # Verify unified format (Query, Document, Hard_Negative_1, Hard_Negative_2)
        required_cols = {"Query", "Document", "Hard_Negative_1"}
        if not required_cols.issubset(set(self.data.column_names)):
            raise ValueError(f"Dataset must have columns: {required_cols}. Found: {self.data.column_names}")
        logger.info("📋 Unified format detected (Query, Document, Hard_Negative_1, Hard_Negative_2)")
        
        # LAZY (2026-07-20): do NOT materialize all examples as a Python list.
        # That built the full formatted-text list in EVERY process (8x/node) ->
        # host-RAM SIGKILL at 4.4M rows (2M fit, 4.4M didn't). self.data stays
        # memory-mapped (shared, cheap); we store only the VALID row indices +
        # per-example source (ints / interned short strings, tiny). __getitem__
        # renders one row on the fly (cheap string ops; tokenization is already
        # on-the-fly in the collator). Global sampler / random batching unchanged.
        self.valid_indices: List[int] = []
        self.example_sources: List[str] = []  # Source per valid example (aligned)
        self.dataset_source_counts = {}
        self._process_data()

        logger.info(f"Dataset indexed (lazy): {len(self.valid_indices)} valid examples out of {len(self.data)} raw items")
        
        # Log unique datasets and their counts
        self._log_dataset_sources()
    
    @staticmethod
    def _format_with_instruction(instruction: str, text: str) -> str:
        """Format text with instruction prefix if instruction is non-empty."""
        instruction = (instruction or "").strip()
        text = (text or "").strip()
        if instruction:
            return f"Instruct: {instruction}\n{text}"
        return text
    
    def _process_data(self):
        """LAZY index pass: record valid row indices + sources only (no text list)."""
        train_group_size = self.args.train_group_size
        total = len(self.data)
        need2 = train_group_size >= 3
        has_src = "Source" in self.data.column_names
        logger.info(f"Indexing {total:,} rows (lazy) with train_group_size={train_group_size}...")

        chunk_size = 100000
        successful = 0
        src_intern = {}   # intern source strings -> tiny memory

        for chunk_start in range(0, total, chunk_size):
            chunk_end = min(chunk_start + chunk_size, total)
            batch = self.data[chunk_start:chunk_end]   # dict of column lists (transient)
            q = batch["Query"]; d = batch["Document"]; n1 = batch["Hard_Negative_1"]
            n2 = batch["Hard_Negative_2"] if need2 else None
            srcs = batch["Source"] if has_src else None
            for j in range(chunk_end - chunk_start):
                if not (q[j] or "").strip() or not (d[j] or "").strip() or not (n1[j] or "").strip():
                    continue
                if need2 and not (n2[j] or "").strip():
                    continue
                self.valid_indices.append(chunk_start + j)
                src = (srcs[j] if srcs is not None else "unknown") or "unknown"
                src = src_intern.setdefault(src, src)
                self.example_sources.append(src)
                self.dataset_source_counts[src] = self.dataset_source_counts.get(src, 0) + 1
                successful += 1
            logger.info(f"📊 Indexing: {chunk_end:,}/{total:,} ({100*chunk_end/total:.1f}%) - {successful:,} valid")

        failed = total - successful
        logger.info(f"✅ Indexing complete (lazy): {successful:,} valid, {failed:,} skipped")

        import hashlib
        fp = f"{successful}:{failed}:{len(self.example_sources)}"
        if self.valid_indices:
            f0 = self._render(self.valid_indices[0]); fl = self._render(self.valid_indices[-1])
            fp += ":" + hashlib.md5((f0[0][:100] + f0[1][0][:100]).encode()).hexdigest()[:8]
            fp += ":" + hashlib.md5((fl[0][:100] + fl[1][0][:100]).encode()).hexdigest()[:8]
        logger.info(f"📋 Dataset fingerprint: {hashlib.md5(fp.encode()).hexdigest()[:16]} (compare when resuming)")

    def _render(self, global_idx):
        """Format ONE raw row into GritLM tuple (query, [passages], None) on demand."""
        item = self.data[int(global_idx)]
        fmt = self._format_with_instruction
        q_text = (item.get("Query") or "").strip()
        q_instr = (item.get("Query_Instruction") or "").strip()
        query = f"Instruct: {q_instr}\nQuery: {q_text}" if q_instr else q_text
        passages = [fmt(item.get("Document_Instruction"), item.get("Document")),
                    fmt(item.get("Hard_Negative_1_Instruction"), item.get("Hard_Negative_1"))]
        if self.args.train_group_size >= 3:
            passages.append(fmt(item.get("Hard_Negative_2_Instruction"), item.get("Hard_Negative_2")))
        return (query, passages, None)
    
    def _log_dataset_sources(self):
        """Log unique datasets and their counts for harmonized batching"""
        logger.info("📊 Dataset Source Analysis:")
        total_samples = sum(self.dataset_source_counts.values())
        
        if total_samples == 0:
            logger.warning("⚠️ No samples found!")
            return
        
        # Sort by count (descending)
        sorted_sources = sorted(self.dataset_source_counts.items(), key=lambda x: x[1], reverse=True)
        
        # Show top 20 sources
        for dataset_name, count in sorted_sources[:20]:
            percentage = (count / total_samples) * 100
            logger.info(f"  📁 {dataset_name}: {count:,} samples ({percentage:.1f}%)")
        
        if len(sorted_sources) > 20:
            logger.info(f"  ... and {len(sorted_sources) - 20} more sources")
        
        logger.info(f"  🎯 Total unique datasets: {len(self.dataset_source_counts)}")
        logger.info(f"  📈 Total samples: {total_samples:,}")
        
        # Log harmonized batching availability
        if self.args.use_harmonized_batching:
            logger.info("🎯 Harmonized batching ENABLED - batches will prioritize same dataset sources")
        else:
            logger.info("🎲 Standard random sampling ENABLED - batches will be fully random")

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        """Return EXACT GritLM format (query, passages_list, generative), rendered lazily."""
        if idx >= len(self.valid_indices):
            raise IndexError(f"Index {idx} out of range for dataset of size {len(self.valid_indices)}")
        return self._render(self.valid_indices[idx])  # rendered on the fly from memory-mapped self.data

class Qwen3DataCollator:
    """Data collator matching EXACT GritLM CustomCollator logic for Qwen3"""
    
    def __init__(self, tokenizer, query_max_len=512, passage_max_len=512):
        self.tokenizer = tokenizer
        self.query_max_len = query_max_len
        self.passage_max_len = passage_max_len
        
        # Ensure tokenizer uses left padding for Qwen3 causal attention
        if self.tokenizer.padding_side != "left":
            logger.warning(f"⚠️  Tokenizer padding_side is {self.tokenizer.padding_side}, changing to 'left' for Qwen3")
            self.tokenizer.padding_side = "left"
    
    def __call__(self, features):
        """GritLM-style collator for Qwen3 embedding training"""
        
        # Extract queries and passages from tuples (query, [passages], None)
        query = [f[0] for f in features]
        passage = [f[1] for f in features]
        
        # Flatten passage lists: [[pos1,neg1], [pos2,neg2]] -> [pos1,neg1,pos2,neg2]
        if isinstance(passage[0], list):
            passage = sum(passage, [])
        
        # Tokenize queries and passages
        return {
            "query": self.tokenizer(
                query,
                padding=True,
                truncation=True,
                max_length=self.query_max_len,
                return_tensors="pt",
                add_special_tokens=True
            ),
            "passage": self.tokenizer(
                passage,
                padding=True,
                truncation=True,
                max_length=self.passage_max_len,
                return_tensors="pt",
                add_special_tokens=True
            )
        }


class PreTokenizedCollator:
    """
    Data collator for PRE-TOKENIZED data from PreTokenizedDataset.
    
    This collator only pads the already-tokenized sequences to batch max length.
    Much faster than Qwen3DataCollator which tokenizes on-the-fly.
    """
    
    def __init__(self, tokenizer, query_max_len=512, passage_max_len=512):
        self.tokenizer = tokenizer
        self.query_max_len = query_max_len
        self.passage_max_len = passage_max_len
        self.pad_token_id = tokenizer.pad_token_id
        
        # Ensure tokenizer uses left padding for Qwen3 causal attention
        if self.tokenizer.padding_side != "left":
            logger.warning(f"⚠️  Tokenizer padding_side is {self.tokenizer.padding_side}, changing to 'left' for Qwen3")
            self.tokenizer.padding_side = "left"
    
    def _pad_sequences(self, sequences: List[List[int]], max_len: int, pad_left: bool = True) -> tuple:
        """Pad sequences to the same length and return input_ids and attention_mask tensors."""
        # Find max length in this batch (capped by max_len)
        batch_max_len = min(max(len(seq) for seq in sequences), max_len)
        
        padded_input_ids = []
        attention_masks = []
        
        for seq in sequences:
            # Truncate if needed
            if len(seq) > max_len:
                seq = seq[:max_len]
            
            # Calculate padding
            pad_len = batch_max_len - len(seq)
            
            if pad_left:
                # Left padding for Qwen3
                padded = [self.pad_token_id] * pad_len + list(seq)
                mask = [0] * pad_len + [1] * len(seq)
            else:
                # Right padding
                padded = list(seq) + [self.pad_token_id] * pad_len
                mask = [1] * len(seq) + [0] * pad_len
            
            padded_input_ids.append(padded)
            attention_masks.append(mask)
        
        return torch.tensor(padded_input_ids, dtype=torch.long), torch.tensor(attention_masks, dtype=torch.long)
    
    def __call__(self, features):
        """Collate pre-tokenized features into batched tensors."""
        
        # Extract pre-tokenized query sequences
        query_input_ids = [f["query_input_ids"] for f in features]
        query_attention_mask = [f["query_attention_mask"] for f in features]
        
        # Extract pre-tokenized passage sequences (flatten across train_group_size)
        passage_input_ids = []
        passage_attention_mask = []
        for f in features:
            passage_input_ids.extend(f["passage_input_ids"])
            passage_attention_mask.extend(f["passage_attention_mask"])
        
        # Pad queries
        padded_query_ids, padded_query_mask = self._pad_sequences(
            query_input_ids, self.query_max_len, pad_left=True
        )
        
        # Pad passages
        padded_passage_ids, padded_passage_mask = self._pad_sequences(
            passage_input_ids, self.passage_max_len, pad_left=True
        )
        
        # Return in same format as Qwen3DataCollator
        return {
            "query": {
                "input_ids": padded_query_ids,
                "attention_mask": padded_query_mask,
            },
            "passage": {
                "input_ids": padded_passage_ids,
                "attention_mask": padded_passage_mask,
            }
        }

class HarmonizedRandomSampler(torch.utils.data.Sampler):
    """
    GRITLM-like sampler for homogeneous batching.
    
    How it works:
    1. Groups all sample indices by their dataset source (from dataset.example_sources)
    2. For each source, shuffles its indices deterministically
    3. Splits each source's indices into global-batch-sized chunks (e.g., 2048 samples)
    4. Full batches from single sources stay together (~80% homogeneous)
    5. Leftover partial batches from different sources get mixed together (~20% mixed)
    6. All batches are then shuffled in order
    7. Finally sharded by rank for distributed training
    
    Reproducibility:
    - Uses deterministic seed + epoch for reproducible shuffling
    - Same seed across ranks ensures consistent global ordering before sharding
    - set_epoch() allows per-epoch re-shuffling while maintaining reproducibility
    """
    def __init__(self, data_source: Dataset, total_batch_size: int, seed: int = 42):
        self.data_source = data_source
        self.total_batch_size = total_batch_size
        self.seed = seed
        self.epoch = 0  # For per-epoch shuffling
        
        # Shard inside the sampler to avoid double-sharding elsewhere
        if dist.is_initialized():
            self.rank = dist.get_rank()
            self.world_size = dist.get_world_size()
        else:
            import os as _os
            self.world_size = int(_os.environ.get("WORLD_SIZE", "1"))
            self.rank = int(_os.environ.get("RANK", "0"))
        
        # Create generator with seed (will be updated in __iter__ with epoch)
        self.generator = torch.Generator()
        self.generator.manual_seed(int(seed))

        if not hasattr(self.data_source, "example_sources"):
            raise ValueError("HarmonizedRandomSampler requires dataset.example_sources")
        
        logger.info(f"🎯 HarmonizedRandomSampler initialized:")
        logger.info(f"   Total batch size: {total_batch_size}")
        logger.info(f"   Seed: {seed}")
        logger.info(f"   World size: {self.world_size}, Rank: {self.rank}")
    
    def set_epoch(self, epoch: int):
        """Set epoch for reproducible shuffling across epochs."""
        self.epoch = epoch
        logger.info(f"🔄 HarmonizedRandomSampler: set_epoch({epoch})")

    def __len__(self) -> int:
        # Approximate number of samples seen by this rank
        import math
        return math.ceil(len(self.data_source) / max(self.world_size, 1))

    def __iter__(self) -> Iterator[int]:
        # Seed generator with seed + epoch for reproducible per-epoch shuffling
        effective_seed = self.seed + self.epoch
        self.generator.manual_seed(effective_seed)
        
        # Build mapping: source -> list of indices
        source_to_indices = {}
        for idx, src in enumerate(self.data_source.example_sources):
            source_to_indices.setdefault(src, []).append(idx)

        # Deterministic stable source order (sorted for reproducibility)
        ordered_sources = sorted(source_to_indices.keys())

        # Shuffle indices for each source
        ds_batches = []
        incomplete_parts = []
        for src in ordered_sources:
            idxs = source_to_indices[src]
            if len(idxs) == 0:
                continue
            # Shuffle with torch generator
            perm = torch.randperm(len(idxs), generator=self.generator).tolist()
            shuffled = [idxs[i] for i in perm]
            # Split into global-size batches
            tens = torch.tensor(shuffled, dtype=torch.long)
            batches = list(torch.split(tens, self.total_batch_size))
            if len(batches) == 0:
                continue
            if len(batches[-1]) < self.total_batch_size:
                incomplete_parts.append(batches.pop())
            ds_batches.extend(batches)

        # Mix leftovers into full batches
        mixed_batches = []
        if incomplete_parts:
            order = torch.randperm(len(incomplete_parts), generator=self.generator).tolist()
            cat = torch.cat([incomplete_parts[i] for i in order])
            mixed_batches = list(torch.split(cat, self.total_batch_size))
            if len(mixed_batches) and len(mixed_batches[-1]) < self.total_batch_size:
                mixed_batches.pop()

        # Concatenate all batches and permute batch order
        all_batches = ds_batches + mixed_batches
        if not all_batches:
            # Fallback to plain random order
            full = torch.randperm(len(self.data_source), generator=self.generator).tolist()
            if self.world_size > 1:
                full = full[self.rank::self.world_size]
            return iter(full)

        order = torch.randperm(len(all_batches), generator=self.generator).tolist()
        merged = torch.cat([all_batches[i] for i in order]).tolist()

        # One-time debug: report majority composition to resolve conflicting logs
        try:
            first_global = merged[: self.total_batch_size]
            if len(first_global) > 0:
                from collections import Counter
                g_counts = Counter([self.data_source.example_sources[i] for i in first_global])
                g_src, g_cnt = g_counts.most_common(1)[0]
                logger.info(f"HarmonizedRandomSampler: global first-batch majority={g_src} ({g_cnt}/{len(first_global)})")
        except Exception:
            pass

        # Shard by rank to ensure disjoint samples across GPUs
        if self.world_size > 1:
            merged = merged[self.rank::self.world_size]
            try:
                first_rank = merged[: max(1, self.total_batch_size // max(self.world_size, 1))]
                if len(first_rank) > 0:
                    from collections import Counter
                    r_counts = Counter([self.data_source.example_sources[i] for i in first_rank])
                    r_src, r_cnt = r_counts.most_common(1)[0]
                    logger.info(f"HarmonizedRandomSampler: rank{self.rank} first-batch majority={r_src} ({r_cnt}/{len(first_rank)})")
            except Exception:
                pass
        return iter(merged)

class Qwen3WandBCallback(TrainerCallback):
    """Custom WandB callback for enhanced logging including gradient norms"""
    
    def on_log(self, args, state, control, model=None, logs=None, **kwargs):
        """Enhanced logging to WandB"""
        if state.is_world_process_zero and logs:
            # Log everything to WandB
            wandb_logs = {}
            
            # Training metrics
            for key in ["loss", "train_loss"]:
                if key in logs:
                    wandb_logs["train/loss"] = logs[key]
                    break
                    
            if "learning_rate" in logs:
                wandb_logs["train/learning_rate"] = logs["learning_rate"]
            if "epoch" in logs:
                wandb_logs["train/epoch"] = logs["epoch"]
            if "grad_norm" in logs:
                wandb_logs["train/grad_norm"] = logs["grad_norm"]
            
            # Capture any eval_ prefixed metrics
            for key, value in logs.items():
                if key.startswith("eval_"):
                    wandb_logs[f"eval/{key[5:]}"] = value
            
            # Log to WandB with current step
            if wandb_logs:
                try:
                    import wandb
                    if wandb.run is not None:
                        wandb.log(wandb_logs, step=state.global_step)
                except Exception as e:
                    logger.warning(f"Failed to log to WandB: {e}")
    
    def on_step_end(self, args, state, control, model=None, logs=None, **kwargs):
        """Called at the end of each training step"""
        # Log step completion for debugging
        if state.global_step % 100 == 0:
            logger.info(f"✅ Completed step {state.global_step}")
        return control

class OptimizerStatePruningCallback(TrainerCallback):
    """
    Manages optimizer state retention across checkpoints.
    
    Args:
        keep_limit: Number of checkpoints to keep optimizer states for.
                   None or 1 = keep only latest (default, most disk-efficient)
                   N > 1 = keep optimizer states in N most recent checkpoints
        save_frequency: Save optimizer state every N checkpoints.
                       None or 1 = save with every checkpoint (default)
                       N > 1 = only save optimizer state every Nth checkpoint
    """
    def __init__(self, keep_limit: Optional[int] = None, save_frequency: Optional[int] = None):
        super().__init__()
        self.keep_limit = keep_limit if keep_limit and keep_limit > 0 else 1
        self.save_frequency = save_frequency if save_frequency and save_frequency > 0 else 1
        self._save_count = 0  # Track number of saves to implement frequency
    
    def _remove_optimizer_state(self, checkpoint_path: str) -> bool:
        """Remove optimizer/scheduler/scaler state files from a checkpoint directory."""
        patterns = [
            os.path.join(checkpoint_path, "optimizer*"),
            os.path.join(checkpoint_path, "scheduler*"),
            os.path.join(checkpoint_path, "scaler*"),
            os.path.join(checkpoint_path, "*optimizer*"),
            os.path.join(checkpoint_path, "*scheduler*"),
            os.path.join(checkpoint_path, "*scaler*"),
        ]
        removed_any = False
        for pattern in patterns:
            for f in glob.glob(pattern):
                try:
                    if os.path.isfile(f):
                        os.remove(f)
                        removed_any = True
                    elif os.path.isdir(f):
                        import shutil
                        shutil.rmtree(f, ignore_errors=True)
                        removed_any = True
                except Exception as e:
                    logger.warning(f"Failed to remove optimizer state '{f}': {e}")
        return removed_any
    
    def on_save(self, args, state, control, **kwargs):
        try:
            # Only act if we are saving optimizer state at all
            if not hasattr(args, "save_optimizer_state") or not args.save_optimizer_state:
                return control
            
            output_dir = getattr(args, "output_dir", None)
            if not output_dir or not os.path.isdir(output_dir):
                return control
            
            # Increment save counter
            self._save_count += 1
            
            # Find all checkpoint dirs
            ckpt_dirs = [
                d for d in os.listdir(output_dir)
                if d.startswith("checkpoint-") and os.path.isdir(os.path.join(output_dir, d))
            ]
            if not ckpt_dirs:
                return control
            
            # Sort by step number (oldest first)
            def step_num(dname: str) -> int:
                m = re.search(r"checkpoint-(\d+)$", dname)
                return int(m.group(1)) if m else -1
            ckpt_dirs.sort(key=step_num)
            
            # Handle save frequency: remove optimizer state from current checkpoint if not on frequency
            if self.save_frequency > 1 and (self._save_count % self.save_frequency) != 0:
                latest_ckpt = os.path.join(output_dir, ckpt_dirs[-1])
                if self._remove_optimizer_state(latest_ckpt):
                    logger.info(f"⏭️  Skipped optimizer state (frequency={self.save_frequency}): {ckpt_dirs[-1]}")
            
            # Handle keep limit: remove optimizer states from older checkpoints
            if len(ckpt_dirs) > self.keep_limit:
                # Remove optimizer states from checkpoints beyond the keep limit
                for d in ckpt_dirs[:-self.keep_limit]:
                    full = os.path.join(output_dir, d)
                    if self._remove_optimizer_state(full):
                        logger.info(f"🧹 Pruned optimizer state (limit={self.keep_limit}): {d}")
                        
        except Exception as e:
            logger.warning(f"Optimizer state pruning callback failed: {e}")
        return control


class EmergencyCheckpointCallback(TrainerCallback):
    """
    Manages emergency vs persistent checkpoints for scheduler interruption protection.
    
    When enabled:
    - Emergency checkpoints (step NOT divisible by persistent_steps): Only keep 1
    - Persistent checkpoints (step divisible by persistent_steps): Keep according to save_total_limit
    
    This allows frequent saving (e.g., every 10 steps) for protection against scheduler kills,
    while maintaining the long-term checkpoint strategy (e.g., every 50 steps).
    
    Example with save_steps=10, persistent_checkpoint_steps=50:
        Step 10: save → emergency, keep
        Step 20: save → emergency, delete step-10
        Step 30: save → emergency, delete step-20
        Step 40: save → emergency, delete step-30
        Step 50: save → PERSISTENT (kept long-term), delete step-40
        Step 60: save → emergency, keep (new emergency cycle)
        ...
    """
    
    def __init__(self, persistent_checkpoint_steps: int, save_total_limit: int = 100):
        super().__init__()
        self.persistent_steps = persistent_checkpoint_steps
        self.save_total_limit = save_total_limit
        logger.info(f"🛡️  EmergencyCheckpointCallback initialized:")
        logger.info(f"   Persistent checkpoints: every {persistent_checkpoint_steps} steps")
        logger.info(f"   Emergency checkpoints: all others (only keep 1)")
        logger.info(f"   Persistent limit: {save_total_limit}")
    
    def _get_step_from_dir(self, dirname: str) -> int:
        """Extract step number from checkpoint directory name."""
        m = re.search(r"checkpoint-(\d+)$", dirname)
        return int(m.group(1)) if m else -1
    
    def _is_persistent(self, step: int) -> bool:
        """Check if a step is a persistent checkpoint."""
        return step > 0 and (step % self.persistent_steps) == 0
    
    def on_save(self, args, state, control, **kwargs):
        """After each save, manage emergency vs persistent checkpoints."""
        try:
            output_dir = getattr(args, "output_dir", None)
            if not output_dir or not os.path.isdir(output_dir):
                return control
            
            # Find all checkpoint directories
            ckpt_dirs = [
                d for d in os.listdir(output_dir)
                if d.startswith("checkpoint-") and os.path.isdir(os.path.join(output_dir, d))
            ]
            if not ckpt_dirs:
                return control
            
            # Sort by step number
            ckpt_dirs.sort(key=self._get_step_from_dir)

            # 2026-07-21 DISK FIX: strip the redundant 30GB model.safetensors from
            # every checkpoint EXCEPT the newest. Resume loads pytorch_model_fsdp.bin
            # + optimizer.bin via accelerator.load_state (see _inner_training_loop) —
            # NOT safetensors — so removing it is safe; the newest keeps it as a
            # belt-and-braces fallback. Roughly halves the model footprint per ckpt.
            for _d in ckpt_dirs[:-1]:
                _st = os.path.join(output_dir, _d, "model.safetensors")
                if os.path.exists(_st):
                    try:
                        os.remove(_st)
                        logger.info(f"🗑️  Removed redundant model.safetensors from {_d} (kept pytorch_model_fsdp.bin)")
                    except Exception as _e:
                        logger.warning(f"Failed to remove safetensors in {_d}: {_e}")

            # Separate into persistent and emergency checkpoints
            persistent_ckpts = []
            emergency_ckpts = []
            
            for d in ckpt_dirs:
                step = self._get_step_from_dir(d)
                if self._is_persistent(step):
                    persistent_ckpts.append(d)
                else:
                    emergency_ckpts.append(d)
            
            # Handle emergency checkpoints: only keep the LATEST one
            # Delete all but the most recent emergency checkpoint
            if len(emergency_ckpts) > 1:
                import shutil
                for d in emergency_ckpts[:-1]:  # All except the last (most recent)
                    full_path = os.path.join(output_dir, d)
                    step = self._get_step_from_dir(d)
                    try:
                        shutil.rmtree(full_path)
                        logger.info(f"🗑️  Deleted emergency checkpoint: {d} (step {step})")
                    except Exception as e:
                        logger.warning(f"Failed to delete emergency checkpoint {d}: {e}")
            
            # Handle persistent checkpoints: keep according to save_total_limit
            if len(persistent_ckpts) > self.save_total_limit:
                import shutil
                for d in persistent_ckpts[:-self.save_total_limit]:
                    full_path = os.path.join(output_dir, d)
                    step = self._get_step_from_dir(d)
                    try:
                        shutil.rmtree(full_path)
                        logger.info(f"🧹 Deleted old persistent checkpoint: {d} (step {step}, limit={self.save_total_limit})")
                    except Exception as e:
                        logger.warning(f"Failed to delete persistent checkpoint {d}: {e}")
            
            # Log current state
            current_step = state.global_step if state else 0
            is_current_persistent = self._is_persistent(current_step)
            remaining_emergency = len([d for d in emergency_ckpts if os.path.exists(os.path.join(output_dir, d))])
            remaining_persistent = len([d for d in persistent_ckpts if os.path.exists(os.path.join(output_dir, d))])
            
            if is_current_persistent:
                logger.info(f"💾 Saved PERSISTENT checkpoint at step {current_step} (kept: {remaining_persistent} persistent, {remaining_emergency} emergency)")
            else:
                logger.info(f"⚡ Saved EMERGENCY checkpoint at step {current_step} (kept: {remaining_persistent} persistent, {remaining_emergency} emergency)")
                
        except Exception as e:
            logger.warning(f"EmergencyCheckpointCallback failed: {e}")
        
        return control


class Qwen3GradCacheTrainer(Trainer):
    """Custom trainer with EXACT GritLM patterns for FSDP + GradCache - adapted for Qwen3"""
    
    def __init__(self, gc_chunk_size=8, **kwargs):
        # Set custom attributes BEFORE calling super().__init__ (like GritLM)
        self.gc_chunk_size = gc_chunk_size
        self.emb_loss_fn = None  # Will be set from model
        
        # Call parent __init__
        super().__init__(**kwargs)
        
        # SIMPLE NUCLEAR FIX: Initialize stateful_callbacks right after parent init
        # This prevents ALL callback-related KeyErrors during checkpoint saving
        if not hasattr(self.state, 'stateful_callbacks'):
            self.state.stateful_callbacks = {}
        
        # Initialize ALL possible callback states that might be checked
        required_states = [
            'TrainerControl', 'DefaultFlowCallback', 'ProgressCallback', 
            'Qwen3WandBCallback', 'WandbCallback', 'TensorBoardCallback', 
            'MLflowCallback', 'PrinterCallback', 'EarlyStoppingCallback',
            'OptimizerStatePruningCallback', 'EmergencyCheckpointCallback'
        ]
        
        for state_name in required_states:
            if state_name not in self.state.stateful_callbacks:
                self.state.stateful_callbacks[state_name] = []
        
        # Add all registered callbacks from callback_handler
        if hasattr(self, 'callback_handler') and hasattr(self.callback_handler, 'callbacks'):
            for callback in self.callback_handler.callbacks:
                callback_name = callback.__class__.__name__
                if callback_name not in self.state.stateful_callbacks:
                    self.state.stateful_callbacks[callback_name] = []
        
        logger.info(f"🚀 Initialized {len(self.state.stateful_callbacks)} callback states in __init__")
        logger.info(f"🚀 Qwen3 GradCache Trainer initialized like GritLM, chunk size: {gc_chunk_size}")
    
    def _get_train_sampler(self):
        """Close to GRITLM: inject CustomRandomSampler when harmonized batching is enabled.
        Otherwise fall back to Trainer default (which is RandomSampler when shuffle is True).
        """
        if not hasattr(self.train_dataset, "__len__") or len(self.train_dataset) == 0:
            return None

        # Determine if harmonized batching is enabled (prefer DataArguments if present)
        harmonized_enabled = (
            getattr(self.args, "use_harmonized_batching", None)
            if hasattr(self, "args") else None
        )
        if harmonized_enabled is None and hasattr(self, "train_dataset") and hasattr(self.train_dataset, "args"):
            harmonized_enabled = getattr(self.train_dataset.args, "use_harmonized_batching", False)
        harmonized_enabled = bool(harmonized_enabled)

        # Harmonized batching path (GRITLM-like)
        if harmonized_enabled:
            if hasattr(self.train_dataset, "example_sources"):
                # Compute GLOBAL batch size so that after sharding each rank sees per_device * GAS
                import os as _os
                try:
                    _dist_world = dist.get_world_size() if dist.is_initialized() else 0
                except Exception:
                    _dist_world = 0
                world = _dist_world or int(_os.environ.get("WORLD_SIZE", "1")) or 1
                global_bs = self.args.per_device_train_batch_size * self.args.gradient_accumulation_steps * world
                logger.info(
                    f"🎯 Using HarmonizedRandomSampler with global_bs={global_bs} "
                    f"(per_device={self.args.per_device_train_batch_size}, GAS={self.args.gradient_accumulation_steps}, world_size={world})"
                )
                return HarmonizedRandomSampler(self.train_dataset, total_batch_size=global_bs, seed=self.args.seed)
            else:
                logger.warning("Harmonized batching enabled but dataset lacks source metadata; falling back to random sampler")
                gen = torch.Generator(); gen.manual_seed(int(self.args.seed))
                return RandomSampler(self.train_dataset, generator=gen)

        # Default path: explicit distributed/random sampler
        import os as _os
        try:
            _dist_world = dist.get_world_size() if dist.is_initialized() else 0
            _dist_rank = dist.get_rank() if dist.is_initialized() else 0
        except Exception:
            _dist_world, _dist_rank = 0, 0
        _env_world = int(_os.environ.get("WORLD_SIZE", "0"))
        _env_rank = int(_os.environ.get("RANK", "0"))
        _args_world = int(getattr(self.args, "world_size", 0) or 0)
        _args_rank = int(getattr(self.args, "process_index", 0) or getattr(self.args, "local_rank", 0) or 0)
        world = max(_dist_world, _env_world, _args_world, 1)
        rank = max(_dist_rank, _env_rank, _args_rank, 0)
        if world > 1:
            from torch.utils.data.distributed import DistributedSampler
            logger.info(
                f"🎯 Using DistributedSampler with shuffle=True (per_device={self.args.per_device_train_batch_size}, "
                f"GAS={self.args.gradient_accumulation_steps}, world_size={world}, rank={rank})"
            )
            return DistributedSampler(
                self.train_dataset,
                num_replicas=world,
                rank=rank,
                shuffle=True,
                seed=int(self.args.seed),
                drop_last=self.args.dataloader_drop_last,
            )
        # Single-process random
        gen = torch.Generator(); gen.manual_seed(int(self.args.seed))
        logger.info("🎲 Using RandomSampler (single GPU) with seeding")
        return RandomSampler(self.train_dataset, generator=gen)
    
    def get_train_dataloader(self):
        """Ensure per-rank batch_size equals per_device_train_batch_size and use our sampler."""
        if self.train_dataset is None:
            raise ValueError("Trainer: training requires a train_dataset.")
        sampler = self._get_train_sampler()
        sampler_name = sampler.__class__.__name__ if sampler is not None else 'default'
        logger.info(f"🧩 Building DataLoader with per_device_batch={self.args.per_device_train_batch_size} and sampler={sampler_name}")
        # Record sampler identity for later audit inside the training loop
        self._selected_sampler_id = id(sampler) if sampler is not None else None
        self._selected_sampler_name = sampler_name
        return torch.utils.data.DataLoader(
            self.train_dataset,
            batch_size=self.args.per_device_train_batch_size,
            sampler=sampler,
            collate_fn=self.data_collator,
            drop_last=self.args.dataloader_drop_last,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=getattr(self.args, 'dataloader_pin_memory', True),
            persistent_workers=False,
        )
    
    # REMOVED: Complex method overrides that caused signature issues
    # The simple fix in __init__ handles all callback state initialization

    def create_accelerator_and_postprocess(self):
        """EXACT copy of GritLM's accelerator setup - critical for FSDP + GradCache compatibility"""
        from datetime import timedelta
        from accelerate.utils import InitProcessGroupKwargs

        # Below requires setting NCCL_ASYNC_ERROR_HANDLING=1 (like GritLM)
        kwargs = InitProcessGroupKwargs(timeout=timedelta(seconds=36000))  # 10 hours
        grad_acc_kwargs = {"num_steps": self.args.gradient_accumulation_steps}
        grad_acc_kwargs["sync_with_dataloader"] = False
        
        from accelerate.utils import GradientAccumulationPlugin
        gradient_accumulation_plugin = GradientAccumulationPlugin(**grad_acc_kwargs)

        # create accelerator object (EXACT GritLM pattern)
        # CRITICAL: This works WITH accelerate launch config, not instead of it
        from accelerate import Accelerator
        # Use default Accelerator signature compatible with installed version
        self.accelerator = Accelerator(
            gradient_accumulation_plugin=gradient_accumulation_plugin,
            kwargs_handlers=[kwargs],
        )
        # some Trainer classes need to use `gather` instead of `gather_for_metrics`, thus we store a flag
        self.gather_function = self.accelerator.gather_for_metrics

        # deepspeed and accelerate flags covering both trainer args and accelerate launcher
        self.is_deepspeed_enabled = getattr(self.accelerator.state, "deepspeed_plugin", None) is not None
        self.is_fsdp_enabled = getattr(self.accelerator.state, "fsdp_plugin", None) is not None

        # post accelerator creation setup (EXACT GritLM)
        if self.is_fsdp_enabled:
            fsdp_plugin = self.accelerator.state.fsdp_plugin
            # Use settings from accelerate config, but allow override from training args
            if hasattr(self.args, 'fsdp_config') and self.args.fsdp_config:
                fsdp_plugin.limit_all_gathers = self.args.fsdp_config.get(
                    "limit_all_gathers", fsdp_plugin.limit_all_gathers
                )
            try:
                from accelerate import __version__ as accelerate_version
                from packaging import version
                if version.parse(accelerate_version) >= version.parse("0.23.0"):
                    if hasattr(self.args, 'fsdp_config') and self.args.fsdp_config:
                        fsdp_plugin.activation_checkpointing = self.args.fsdp_config.get(
                            "activation_checkpointing", fsdp_plugin.activation_checkpointing
                        )
                    if fsdp_plugin.activation_checkpointing and self.args.gradient_checkpointing:
                        raise ValueError(
                            "The activation_checkpointing in FSDP config and the gradient_checkpointing in training arg "
                            "can't be set to True simultaneously. Please use FSDP's activation_checkpointing logic "
                            "when using FSDP."
                        )
            except ImportError:
                logger.warning("Could not check accelerate version for activation checkpointing")

            logger.info(f"✅ FSDP plugin configured: limit_all_gathers={fsdp_plugin.limit_all_gathers}, "
                       f"activation_checkpointing={getattr(fsdp_plugin, 'activation_checkpointing', 'N/A')}")

        if self.is_deepspeed_enabled and getattr(self.args, "hf_deepspeed_config", None) is None:
            if hasattr(self, 'propagate_args_to_deepspeed'):
                self.propagate_args_to_deepspeed()

    def _inner_training_loop(
        self, batch_size=None, args=None, resume_from_checkpoint=None, trial=None, ignore_keys_for_eval=None
    ):
        """
        EXACT GritLM training loop adapted for Qwen3 embedding model
        This is where the magic happens - GradCache setup AFTER model wrapping
        """
        import math
        import sys
        import time
        from transformers.trainer_utils import TrainOutput, has_length, speed_metrics
        from transformers.trainer_pt_utils import get_model_param_count
        from transformers.trainer_callback import TrainerState
        
        # Basic setup (like GritLM)
        self.accelerator.free_memory()
        self._train_batch_size = batch_size
        if self.args.auto_find_batch_size:
            self.state.train_batch_size = self._train_batch_size
        logger.debug(f"Currently training with a batch size of: {self._train_batch_size}")
        
        # Data loader and number of training steps
        train_dataloader = self.get_train_dataloader()
        sampler = getattr(train_dataloader, "sampler", None)
        if self.is_world_process_zero():
            logger.info(f"Sampler: {sampler.__class__.__name__} | shuffle={getattr(sampler, 'shuffle', None)}")
        # One-time sampler audit to prove the dataloader uses our selected sampler
        if self.is_world_process_zero() and not hasattr(self, "_sampler_audit_logged"):
            used_id = id(sampler) if sampler is not None else None
            selected_id = getattr(self, "_selected_sampler_id", None)
            selected_name = getattr(self, "_selected_sampler_name", "unknown")
            match = (used_id == selected_id)
            logger.info(
                f"🔐 SAMPLER_AUDIT selected={selected_name} used={sampler.__class__.__name__ if sampler is not None else 'default'} "
                f"match={match} world_size={args.world_size} rank={getattr(self.args, 'process_index', getattr(self.args, 'local_rank', 0))} "
                f"harmonized={getattr(self.args, 'use_harmonized_batching', False)}"
            )
            self._sampler_audit_logged = True

        # Setting up training control variables (like GritLM)
        # IMPORTANT: num_update_steps_per_epoch should be based on len(dataloader).
        # total_train_batch_size here is informational (for logging consistency with HF).
        total_train_batch_size = self._train_batch_size * args.gradient_accumulation_steps * args.world_size

        len_dataloader = None
        num_train_tokens = None
        if has_length(train_dataloader):
            len_dataloader = len(train_dataloader)
            logger.info(f"🔎 DEBUG len(dataloader)={len_dataloader}, world_size={args.world_size}, per_device={self._train_batch_size}, GAS={args.gradient_accumulation_steps}")
            num_update_steps_per_epoch = len_dataloader // args.gradient_accumulation_steps
            num_update_steps_per_epoch = max(num_update_steps_per_epoch, 1)
            num_examples = self.num_examples(train_dataloader)
            if args.max_steps > 0:
                max_steps = args.max_steps
                num_train_epochs = args.max_steps // num_update_steps_per_epoch + int(
                    args.max_steps % num_update_steps_per_epoch > 0
                )
                num_train_samples = args.max_steps * total_train_batch_size
            else:
                max_steps = math.ceil(args.num_train_epochs * num_update_steps_per_epoch)
                num_train_epochs = math.ceil(args.num_train_epochs)
                num_train_samples = self.num_examples(train_dataloader) * args.num_train_epochs
        elif args.max_steps > 0:
            max_steps = args.max_steps
            num_train_epochs = sys.maxsize
            num_update_steps_per_epoch = max_steps
            num_examples = total_train_batch_size * args.max_steps
            num_train_samples = args.max_steps * total_train_batch_size
        else:
            raise ValueError(
                "args.max_steps must be set to a positive value if dataloader does not have a length, was"
                f" {args.max_steps}"
            )

        # We need to reset the scheduler, as its parameters may be different on subsequent calls
        if getattr(self, '_created_lr_scheduler', False):
            self.lr_scheduler = None
            self._created_lr_scheduler = False

        # =========================================================================
        # CHECKPOINT RESUME: Load trainer state FIRST before creating optimizer
        # =========================================================================
        epochs_trained = 0
        steps_trained_in_current_epoch = 0
        steps_trained_progress_bar = 0
        
        # CRITICAL: Preserve stateful_callbacks
        old_stateful_callbacks = getattr(self.state, 'stateful_callbacks', {}) if hasattr(self, 'state') else {}
        
        # Load trainer state from checkpoint BEFORE creating optimizer/scheduler
        if resume_from_checkpoint is not None:
            import json
            trainer_state_file = os.path.join(resume_from_checkpoint, "trainer_state.json")
            if os.path.exists(trainer_state_file):
                with open(trainer_state_file, 'r') as f:
                    trainer_state_dict = json.load(f)
                
                # Create TrainerState with loaded values
                self.state = TrainerState()
                self.state.global_step = trainer_state_dict.get("global_step", 0)
                self.state.epoch = trainer_state_dict.get("epoch", 0)
                self.state.total_flos = trainer_state_dict.get("total_flos", 0)
                self.state.log_history = trainer_state_dict.get("log_history", [])
                self.state.best_metric = trainer_state_dict.get("best_metric", None)
                self.state.best_model_checkpoint = trainer_state_dict.get("best_model_checkpoint", None)
                
                logger.info(f"✅ Loaded trainer state from checkpoint:")
                logger.info(f"   🔢 Resuming from global_step: {self.state.global_step}")
                logger.info(f"   📊 Epoch: {self.state.epoch}")
                logger.info(f"   📝 Previous log entries: {len(self.state.log_history)}")
                
                # Calculate epochs and steps to skip
                epochs_trained = int(self.state.epoch)
                if num_update_steps_per_epoch > 0:
                    steps_trained_in_current_epoch = self.state.global_step % num_update_steps_per_epoch
                    steps_trained_progress_bar = self.state.global_step
                
                logger.info(f"   🔄 Will skip to epoch {epochs_trained}, step {steps_trained_in_current_epoch} in current epoch")
            else:
                logger.warning(f"⚠️  trainer_state.json not found at {trainer_state_file}")
                logger.warning(f"   Training will start from step 0")
                self.state = TrainerState()
        else:
            self.state = TrainerState()
        
        self.state.train_batch_size = self._train_batch_size
        
        # Restore callback states
        if not hasattr(self.state, 'stateful_callbacks'):
            self.state.stateful_callbacks = {}
        self.state.stateful_callbacks.update(old_stateful_callbacks)
        
        # Ensure all required callback states exist
        required_states = [
            'TrainerControl', 'DefaultFlowCallback', 'ProgressCallback', 
            'Qwen3WandBCallback', 'WandbCallback', 'TensorBoardCallback', 
            'MLflowCallback', 'PrinterCallback', 'EarlyStoppingCallback'
        ]
        for state_name in required_states:
            if state_name not in self.state.stateful_callbacks:
                self.state.stateful_callbacks[state_name] = []
        
        logger.info(f"🔥 FIX: Preserved {len(self.state.stateful_callbacks)} callback states")

        # Optimizer and scheduler creation (like GritLM)
        delay_optimizer_creation = getattr(self, 'is_fsdp_xla_enabled', False) or self.is_fsdp_enabled

        if not delay_optimizer_creation:
            self.create_optimizer_and_scheduler(num_training_steps=max_steps)

        # Compute absolute values for logging, eval, and save if given as ratio
        if args.logging_steps is not None:
            if args.logging_steps < 1:
                self.state.logging_steps = math.ceil(max_steps * args.logging_steps)
            else:
                self.state.logging_steps = args.logging_steps
        if args.eval_steps is not None:
            if args.eval_steps < 1:
                self.state.eval_steps = math.ceil(max_steps * args.eval_steps)
            else:
                self.state.eval_steps = args.eval_steps
        if args.save_steps is not None:
            if args.save_steps < 1:
                self.state.save_steps = math.ceil(max_steps * args.save_steps)
            else:
                self.state.save_steps = args.save_steps

        # Activate gradient checkpointing if needed (like GritLM)
        if args.gradient_checkpointing:
            if args.gradient_checkpointing_kwargs is None:
                gradient_checkpointing_kwargs = {}
            else:
                gradient_checkpointing_kwargs = args.gradient_checkpointing_kwargs

            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gradient_checkpointing_kwargs)
            logger.info("✅ Gradient checkpointing enabled (like GritLM)")

        # Wrap model (CRITICAL: this is where FSDP wrapping happens)
        model = self._wrap_model(self.model_wrapped)

        # Handle optimizer creation after model wrapping
        if delay_optimizer_creation:
            self.create_optimizer_and_scheduler(num_training_steps=max_steps)

        # Prepare using accelerator (FSDP setup happens here)
        use_accelerator_prepare = True if model is self.model else False

        if use_accelerator_prepare:
            self.model.train()
            if hasattr(self.lr_scheduler, "step"):
                model, self.optimizer = self.accelerator.prepare(self.model, self.optimizer)
            else:
                model, self.optimizer, self.lr_scheduler = self.accelerator.prepare(
                    self.model, self.optimizer, self.lr_scheduler
                )

        if self.is_fsdp_enabled:
            self.model = self.model_wrapped = model

        # For the rest of this function `model` is the outside model
        if model is not self.model:
            self.model_wrapped = model

        # =========================================================================
        # CHECKPOINT RESUME: Load optimizer/scheduler AFTER model wrapping
        # =========================================================================
        if resume_from_checkpoint is not None and self.state.global_step > 0:
            logger.info(f"🔄 Loading optimizer/scheduler states from checkpoint...")
            
            optimizer_loaded = False
            
            # For FSDP, try using accelerator's load_state first (handles sharding)
            if self.is_fsdp_enabled:
                try:
                    # Check for FSDP-style sharded optimizer state
                    fsdp_optim_path = os.path.join(resume_from_checkpoint, "pytorch_model_fsdp.bin")
                    rng_path = os.path.join(resume_from_checkpoint, "rng_state.pth")
                    
                    if os.path.exists(fsdp_optim_path) or os.path.exists(rng_path):
                        logger.info(f"   🔧 Detected FSDP checkpoint, using accelerator.load_state...")
                        self.accelerator.load_state(resume_from_checkpoint)
                        optimizer_loaded = True
                        logger.info(f"   ✅ FSDP state loaded via accelerator")
                except Exception as e:
                    logger.warning(f"   ⚠️  FSDP accelerator.load_state failed: {e}")
            
            # Fallback: Try standard optimizer.pt loading
            if not optimizer_loaded:
                optimizer_path = os.path.join(resume_from_checkpoint, "optimizer.pt")
                if os.path.exists(optimizer_path):
                    try:
                        optimizer_state = torch.load(optimizer_path, map_location="cpu")
                        self.optimizer.load_state_dict(optimizer_state)
                        optimizer_loaded = True
                        logger.info(f"   ✅ Optimizer state loaded from {optimizer_path}")
                        
                        # Move optimizer state to correct device
                        for state in self.optimizer.state.values():
                            for k, v in state.items():
                                if isinstance(v, torch.Tensor):
                                    state[k] = v.to(args.device)
                        logger.info(f"   ✅ Optimizer state moved to {args.device}")
                    except Exception as e:
                        logger.warning(f"   ⚠️  Failed to load optimizer state: {e}")
            
            if not optimizer_loaded:
                logger.warning(f"   ⚠️  No optimizer state found - training with FRESH optimizer")
                logger.warning(f"   ⚠️  This WILL cause a loss spike! Consider saving optimizer state.")
            
            # Try to load scheduler state
            scheduler_path = os.path.join(resume_from_checkpoint, "scheduler.pt")
            if os.path.exists(scheduler_path):
                try:
                    scheduler_state = torch.load(scheduler_path, map_location="cpu")
                    self.lr_scheduler.load_state_dict(scheduler_state)
                    logger.info(f"   ✅ Scheduler state loaded from {scheduler_path}")
                    logger.info(f"   📈 Current LR: {self.lr_scheduler.get_last_lr()}")
                except Exception as e:
                    logger.warning(f"   ⚠️  Failed to load scheduler state: {e}")
                    # Fast-forward as fallback
                    if hasattr(self.lr_scheduler, 'last_epoch'):
                        target_step = self.state.global_step
                        logger.info(f"   🔄 Fast-forwarding LR scheduler to step {target_step}...")
                        for _ in range(target_step):
                            self.lr_scheduler.step()
                        try:
                            logger.info(f"   📈 LR after fast-forward: {self.lr_scheduler.get_last_lr()[0]:.2e}")
                        except:
                            pass
            else:
                logger.warning(f"   ⚠️  scheduler.pt not found - fast-forwarding scheduler...")
                # Fast-forward LR scheduler to current global_step
                if hasattr(self, 'lr_scheduler') and self.lr_scheduler is not None:
                    if hasattr(self.lr_scheduler, 'last_epoch'):
                        target_step = self.state.global_step
                        logger.info(f"   🔄 Fast-forwarding LR scheduler to step {target_step}...")
                        for _ in range(target_step):
                            self.lr_scheduler.step()
                        try:
                            logger.info(f"   📈 LR after fast-forward: {self.lr_scheduler.get_last_lr()[0]:.2e}")
                        except:
                            pass

        # CRITICAL: GradCache setup AFTER model wrapping (like GritLM)
        logger.info("🚀 Setting up GradCache AFTER FSDP wrapping (GritLM)")
        
        # Get loss function from the original model (before wrapping)
        if hasattr(self.model, 'emb_loss_fn'):
            self.emb_loss_fn = self.model.emb_loss_fn
        else:
            # Fallback: access through wrapped model
            original_model = model.module if hasattr(model, 'module') else model
            self.emb_loss_fn = original_model.emb_loss_fn
        
        # GradCache setup (like GritLM)
        dtype = None
        if self.args.bf16:
            dtype = torch.bfloat16
        elif self.args.fp16:
            dtype = torch.float16
        
        # EXACT GritLM pattern with Qwen3 adaptations
        if dtype is not None:
            logger.info(f"🔧 GritLM-style GradCache with {dtype} dtype conversion")
            gc = GradCache(
                models=[model, model, model],  # FSDP-wrapped model (like GritLM)             
                chunk_sizes=self.gc_chunk_size, 
                loss_fn=self.emb_loss_fn,
                # Qwen3 adaptation: handle both dict and direct tensor outputs
                get_rep_fn=lambda x: x["q_reps"].to(dtype=dtype) if isinstance(x, dict) and "q_reps" in x else x.to(dtype=dtype) if hasattr(x, 'to') else x,
            )
        else:
            logger.info("🔧 GritLM-style GradCache without dtype conversion")
            gc = GradCache(
                models=[model, model, model],  # FSDP-wrapped model (like GritLM)             
                chunk_sizes=self.gc_chunk_size, 
                loss_fn=self.emb_loss_fn,
                # Qwen3 adaptation: handle both dict and direct tensor outputs
                get_rep_fn=lambda x: x["q_reps"] if isinstance(x, dict) and "q_reps" in x else x,
            )
        
        # EXACT GritLM model_call pattern
        def model_call(self, model, model_input): 
            return model(model_input)
        gc.model_call = model_call.__get__(gc)
        
        no_sync_except_last = torch.distributed.is_initialized()
        
        logger.info("✅ GradCache setup completed like GritLM")

        # Training info (like GritLM)
        if resume_from_checkpoint is not None and self.state.global_step > 0:
            logger.info("=" * 60)
            logger.info("***** RESUMING TRAINING FROM CHECKPOINT *****")
            logger.info("=" * 60)
            logger.info(f"  📍 Checkpoint: {resume_from_checkpoint}")
            logger.info(f"  🔢 Resuming from global_step: {self.state.global_step}")
            logger.info(f"  📊 Remaining steps: {max_steps - self.state.global_step}")
            logger.info(f"  🔄 Skipping {epochs_trained} epochs + {steps_trained_in_current_epoch} steps")
            if hasattr(self.lr_scheduler, 'get_last_lr'):
                try:
                    logger.info(f"  📈 Current LR: {self.lr_scheduler.get_last_lr()[0]:.2e}")
                except:
                    pass
            logger.info("=" * 60)
        else:
            logger.info("***** Running training from scratch *****")
        
        logger.info(f"  Num examples = {num_examples:,}")
        logger.info(f"  Num Epochs = {num_train_epochs:,}")
        logger.info(f"  Instantaneous batch size per device = {self.args.per_device_train_batch_size:,}")
        if self.args.per_device_train_batch_size != self._train_batch_size:
            logger.info(f"  Training with DataParallel so batch size has been adjusted to: {self._train_batch_size:,}")
        logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_train_batch_size:,}")
        logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
        logger.info(f"  Total optimization steps = {max_steps:,}")
        logger.info(f"  Number of trainable parameters = {get_model_param_count(model, trainable_only=True):,}")

        # Training state setup
        # Note: epochs_trained and steps_trained_in_current_epoch already set above during checkpoint loading
        start_time = time.time()

        # Update the references
        self.callback_handler.model = self.model
        self.callback_handler.optimizer = self.optimizer
        self.callback_handler.lr_scheduler = self.lr_scheduler
        self.callback_handler.train_dataloader = train_dataloader
        
        self.state.max_steps = max_steps
        self.state.num_train_epochs = num_train_epochs
        self.state.is_local_process_zero = self.is_local_process_zero()
        self.state.is_world_process_zero = self.is_world_process_zero()

        # tr_loss is a tensor to avoid synchronization of TPUs through .item()
        tr_loss = torch.tensor(0.0).to(args.device)
        self._total_loss_scalar = 0.0
        self._globalstep_last_logged = self.state.global_step
        model.zero_grad()

        self.control = self.callback_handler.on_train_begin(args, self.state, self.control)

        total_batched_samples = 0
        for epoch in range(epochs_trained, num_train_epochs):
            epoch_iterator = train_dataloader
            # Ensure per-epoch reshuffle for distributed sampler
            sampler = getattr(epoch_iterator, "sampler", None)
            if sampler is not None and hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)

            steps_in_epoch = (
                len(epoch_iterator)
                if len_dataloader is not None
                else args.max_steps * args.gradient_accumulation_steps
            )
            self.control = self.callback_handler.on_epoch_begin(args, self.state, self.control)

            step = -1
            for step, inputs in enumerate(epoch_iterator):
                total_batched_samples += 1
                
                # Skip steps that were already completed (when resuming from checkpoint)
                if steps_trained_in_current_epoch > 0:
                    steps_trained_in_current_epoch -= 1
                    if step % args.gradient_accumulation_steps == 0:
                        if self.is_world_process_zero() and step % 100 == 0:
                            logger.info(f"⏭️  Skipping already-trained step {step + 1}/{steps_in_epoch}")
                    continue

                if step % args.gradient_accumulation_steps == 0:
                    self.control = self.callback_handler.on_step_begin(args, self.state, self.control)

                with self.accelerator.accumulate(model):
                    # QWEN3 EMBEDDING TRAINING (adapted from GritLM embedding branch)
                    model.train()
                    inputs = self._prepare_inputs(inputs)

                    # Debug first batch
                    if self.state.global_step == 0:
                        logger.info(f"🔍 Input structure: {list(inputs.keys())}")
                        for key, value in inputs.items():
                            if isinstance(value, dict):
                                logger.info(f"  {key}: {list(value.keys())} - shapes: {[v.shape for v in value.values() if hasattr(v, 'shape')]}")

                    # Use GradCache for Qwen3 embedding (EXACT GritLM pattern)
                    try:
                        # EXACT GritLM call pattern for embedding mode
                        loss_emb = gc(inputs["query"], inputs["passage"], no_sync_except_last=no_sync_except_last)
                        tr_loss_step = loss_emb
                        
                        # Debug gradient flow
                        if self.state.global_step == 0:
                            logger.info(f"✅ GradCache: loss={loss_emb:.4f}, requires_grad={loss_emb.requires_grad}")
                            
                    except Exception as e:
                        logger.error(f"❌ GradCache failed: {e}")
                        # Fallback to standard forward (for debugging)
                        outputs = model(query=inputs['query'], passage=inputs['passage'])
                        tr_loss_step = outputs.loss
                        logger.info(f"🔄 Fallback: loss={tr_loss_step:.4f}, requires_grad={tr_loss_step.requires_grad}")

                # Loss validation and accumulation (like GritLM)
                if (
                    args.logging_nan_inf_filter
                    and (torch.isnan(tr_loss_step) or torch.isinf(tr_loss_step))
                ):
                    tr_loss += tr_loss / (1 + self.state.global_step - self._globalstep_last_logged)
                else:
                    tr_loss += tr_loss_step

                self.current_flos += float(self.floating_point_ops(inputs))

                is_last_step_and_steps_less_than_grad_acc = (
                    steps_in_epoch <= args.gradient_accumulation_steps and (step + 1) == steps_in_epoch
                )

                if (
                    total_batched_samples % args.gradient_accumulation_steps == 0
                    or is_last_step_and_steps_less_than_grad_acc
                ):
                    if is_last_step_and_steps_less_than_grad_acc:
                        self.accelerator.gradient_state._set_sync_gradients(True)

                    # Gradient clipping (like GritLM)
                    grad_norm = None
                    if args.max_grad_norm is not None and args.max_grad_norm > 0:
                        # Capture gradient norm like transformers PR #27326
                        _grad_norm = self.accelerator.clip_grad_norm_(
                            model.parameters(),
                            args.max_grad_norm,
                        )
                        # Convert to float for logging (from the PR)
                        if self.accelerator.distributed_type == "DEEPSPEED":
                            # For DeepSpeed, get the norm differently
                            if hasattr(model, 'get_global_grad_norm'):
                                grad_norm = model.get_global_grad_norm()
                            else:
                                grad_norm = _grad_norm.item() if _grad_norm is not None else None
                        else:
                            grad_norm = _grad_norm.item() if _grad_norm is not None else None
                        
                        # Save gradient norm for WandB logging
                        if grad_norm is not None:
                            self.state.last_grad_norm = grad_norm

                    # Optimizer step
                    self.optimizer.step()
                    optimizer_was_run = not self.accelerator.optimizer_step_was_skipped
                    if optimizer_was_run:
                        if not isinstance(self.lr_scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                            self.lr_scheduler.step()

                    model.zero_grad()
                    self.state.global_step += 1
                    self.state.epoch = epoch + (step + 1) / steps_in_epoch
                    self.control = self.callback_handler.on_step_end(args, self.state, self.control)

                    self._maybe_log_save_evaluate(
                        tr_loss,
                        grad_norm,
                        model,
                        trial,
                        epoch,
                        ignore_keys_for_eval,
                        start_time,
                    )
                else:
                    self.control = self.callback_handler.on_substep_end(args, self.state, self.control)

                if self.control.should_epoch_stop or self.control.should_training_stop:
                    break
                    
            if step < 0:
                logger.warning(
                    "There seems to be not a single sample in your epoch_iterator, stopping training at step"
                    f" {self.state.global_step}!"
                )
                self.control.should_training_stop = True

            self.control = self.callback_handler.on_epoch_end(args, self.state, self.control)
            
            # Calculate grad_norm for epoch end logging
            grad_norm = None  # No gradient norm available at epoch end
            self._maybe_log_save_evaluate(
                tr_loss,
                grad_norm,
                model,
                trial,
                epoch,
                ignore_keys_for_eval,
                start_time,
            )

            if self.control.should_training_stop:
                break

        logger.info("\n\nTraining completed with GritLM style! 🎉\n\n")

        # Final metrics (like GritLM)
        self._total_loss_scalar += tr_loss.item()
        train_loss = self._total_loss_scalar / self.state.global_step

        metrics = speed_metrics(
            "train",
            start_time,
            num_samples=num_train_samples,
            num_steps=self.state.max_steps,
        )
        self.store_flos()
        metrics["total_flos"] = self.state.total_flos
        metrics["train_loss"] = train_loss

        self.is_in_train = False
        self.log(metrics)

        return TrainOutput(self.state.global_step, train_loss, metrics)

def args_to_dtype(args):
    """Convert training arguments to torch dtype - exactly like GritLM"""
    if args.bf16: return torch.bfloat16
    if args.fp16: return torch.float16
    return torch.float32

def find_latest_checkpoint_with_optimizer(model_folder: str) -> Optional[str]:
    """
    Automatically find the latest checkpoint folder that contains optimizer state.
    
    Args:
        model_folder: Path to the model output directory containing checkpoint folders
        
    Returns:
        Path to the latest checkpoint folder with optimizer state, or None if not found
    """
    if not os.path.isdir(model_folder):
        logger.warning(f"⚠️  Model folder does not exist: {model_folder}")
        return None
    
    # Find all checkpoint directories
    checkpoint_dirs = [
        d for d in os.listdir(model_folder)
        if d.startswith("checkpoint-") and os.path.isdir(os.path.join(model_folder, d))
    ]
    
    if not checkpoint_dirs:
        logger.warning(f"⚠️  No checkpoint directories found in: {model_folder}")
        return None
    
    # Sort by step number (descending - newest first)
    def get_step_num(dirname: str) -> int:
        match = re.search(r"checkpoint-(\d+)$", dirname)
        return int(match.group(1)) if match else -1
    
    checkpoint_dirs.sort(key=get_step_num, reverse=True)
    
    # Find the latest checkpoint that has optimizer state
    optimizer_patterns = ["optimizer*", "scheduler*", "scaler*", "*optimizer*", "*scheduler*"]
    
    for checkpoint_dir in checkpoint_dirs:
        checkpoint_path = os.path.join(model_folder, checkpoint_dir)
        
        # Check if this checkpoint has optimizer state files
        has_optimizer = False
        for pattern in optimizer_patterns:
            matching_files = glob.glob(os.path.join(checkpoint_path, pattern))
            if matching_files:
                has_optimizer = True
                break
        
        if has_optimizer:
            step_num = get_step_num(checkpoint_dir)
            logger.info(f"✅ Found latest checkpoint with optimizer state: {checkpoint_dir} (step {step_num})")
            return checkpoint_path
    
    # If no checkpoint with optimizer found, return the latest checkpoint anyway
    latest_checkpoint = os.path.join(model_folder, checkpoint_dirs[0])
    logger.warning(f"⚠️  No checkpoints with optimizer state found. Using latest checkpoint: {checkpoint_dirs[0]}")
    logger.warning(f"    Note: Training will resume but optimizer state will be reset")
    return latest_checkpoint

def main():
    parser = HfArgumentParser((ModelArguments, DataArguments, CustomTrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    
    # Handle continue_from parameter: auto-find latest checkpoint with optimizer state
    if training_args.continue_from and training_args.checkpoint_folder:
        logger.warning("⚠️  Both 'continue_from' and 'checkpoint_folder' provided. Using 'checkpoint_folder' (manual override).")
    elif training_args.continue_from:
        logger.info(f"🔄 Auto-resume requested from: {training_args.continue_from}")
        
        # Find the latest checkpoint with optimizer state
        found_checkpoint = find_latest_checkpoint_with_optimizer(training_args.continue_from)
        
        if found_checkpoint:
            training_args.checkpoint_folder = found_checkpoint
            logger.info(f"✅ Will resume training from: {found_checkpoint}")
            
            # CRITICAL: Force output_dir to match continue_from folder
            # This ensures trainer knows it's continuing the same run
            if hasattr(training_args, 'output_dir') and training_args.output_dir and training_args.output_dir != training_args.continue_from:
                logger.warning(f"⚠️  Overriding provided output_dir to match continue_from folder")
                logger.warning(f"    Provided: {training_args.output_dir}")
                logger.warning(f"    Using:    {training_args.continue_from}")
            
            training_args.output_dir = training_args.continue_from
            logger.info(f"📁 Set output_dir = continue_from: {training_args.output_dir}")
        else:
            logger.error(f"❌ Could not find checkpoint in: {training_args.continue_from}")
            logger.error("   Training will start from scratch instead.")
    
    # Set timestamped output directory if not provided (and not continuing)
    if not hasattr(training_args, 'output_dir') or not training_args.output_dir:
        import datetime
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        training_args.output_dir = f"{HOME}/models/Qwen3-ReasonIR-4B-fsdp-gritlm-{timestamp}"
        logger.info(f"📁 Set output directory: {training_args.output_dir}")
    
    # CRITICAL: Force dataloader_num_workers to 0 to prevent multiprocessing issues  
    training_args.dataloader_num_workers = 0
    logger.info(f"🔧 FORCED dataloader_num_workers=0 to prevent multiprocessing KeyError issues")
    
    # Initialize WandB with comprehensive configuration
    # 2026-07-21: GLOBAL rank 0 only (was `local_rank in [-1,0]` => one wandb run
    # per NODE = 4 runs on a 4-node job; only the global-rank-0 run ever received
    # the loss, the other 3 were empty clutter). A single init is also REQUIRED for
    # WANDB_RUN_ID resume, else all nodes collide on the same run id.
    if int(os.environ.get("RANK", "0")) == 0:  # global main process only
        # Create custom run name: base_model + dataset
        model_name = model_args.model_name_or_path.split("/")[-1]  # Extract model name
        dataset_name = data_args.train_data.split("/")[-1]  # Extract dataset name
        custom_run_name = f"{model_name}_{dataset_name}_Harmon_{data_args.use_harmonized_batching}"
        
        # If resuming, add "resumed" to run name for clarity
        if training_args.checkpoint_folder or training_args.continue_from:
            checkpoint_path = training_args.checkpoint_folder or training_args.continue_from
            # Extract step number from checkpoint path
            import re
            step_match = re.search(r'checkpoint-(\d+)', checkpoint_path)
            if step_match:
                custom_run_name = f"{custom_run_name}_resumed_from_step{step_match.group(1)}"
            else:
                custom_run_name = f"{custom_run_name}_resumed"
        
        wandb.init(
            project=os.environ.get("WANDB_PROJECT", "rdr-training"),
            name=custom_run_name,
            config={
                # Model parameters
                "model_name": model_args.model_name_or_path,
                "pooling_method": model_args.pooling_method,
                "normalized": model_args.normalized,
                "attn_implementation": model_args.attn_implementation,
                
                # Training parameters
                "learning_rate": training_args.learning_rate,
                "per_device_train_batch_size": training_args.per_device_train_batch_size,
                "gradient_accumulation_steps": training_args.gradient_accumulation_steps,
                "max_steps": training_args.max_steps,
                "num_train_epochs": training_args.num_train_epochs,
                "warmup_steps": training_args.warmup_steps,
                "weight_decay": training_args.weight_decay,
                "adam_beta1": training_args.adam_beta1,
                "adam_beta2": training_args.adam_beta2,
                "adam_epsilon": training_args.adam_epsilon,
                "max_grad_norm": training_args.max_grad_norm,
                
                # Embedding-specific parameters
                "temperature": training_args.temperature,
                "negatives_cross_device": training_args.negatives_cross_device,
                
                # Data parameters
                "query_max_len": data_args.query_max_len,
                "passage_max_len": data_args.passage_max_len,
                
                # Training configuration
                "bf16": training_args.bf16,
                "fp16": training_args.fp16,
                "dataloader_drop_last": training_args.dataloader_drop_last,
                "dataloader_num_workers": training_args.dataloader_num_workers,
                "save_steps": training_args.save_steps,
                "logging_steps": training_args.logging_steps,
                "save_total_limit": training_args.save_total_limit,
                "save_optimizer_state": training_args.save_optimizer_state,
                "optimizer_state_save_limit": training_args.optimizer_state_save_limit,
                "optimizer_state_save_frequency": training_args.optimizer_state_save_frequency,
                
                # FSDP/Hardware configuration
                "world_size": training_args.world_size,
                "local_rank": training_args.local_rank,
                "fsdp": getattr(training_args, 'fsdp', []),
            },
            tags=["qwen3", "embedding", "fsdp", "gradcache", "reasonir", "gritlm"],
            notes="Qwen3 4B embedding model training with FSDP + GradCache using exact GritLM patterns"
        )
        logger.info(f"✨ WandB initialized with custom run name: {custom_run_name}")
        
        # =====================================================================
        # RESUME HISTORY: Log previous training history to new WandB run
        # This creates a continuous loss curve even with a new run
        # =====================================================================
        if training_args.checkpoint_folder or training_args.continue_from:
            checkpoint_path = training_args.checkpoint_folder or training_args.continue_from
            
            # Find trainer_state.json (might be in parent dir if checkpoint_folder is checkpoint-XXX)
            trainer_state_file = os.path.join(checkpoint_path, "trainer_state.json")
            if not os.path.exists(trainer_state_file):
                # Try parent directory
                parent_dir = os.path.dirname(checkpoint_path)
                for ckpt_dir in sorted(os.listdir(parent_dir), reverse=True):
                    if ckpt_dir.startswith("checkpoint-"):
                        candidate = os.path.join(parent_dir, ckpt_dir, "trainer_state.json")
                        if os.path.exists(candidate):
                            trainer_state_file = candidate
                            break
            
            if os.path.exists(trainer_state_file):
                try:
                    with open(trainer_state_file, 'r') as f:
                        prev_state = json.load(f)
                    
                    log_history = prev_state.get("log_history", [])
                    if log_history:
                        logger.info(f"📊 Logging {len(log_history)} historical data points to WandB...")
                        
                        for entry in log_history:
                            step = entry.get("step", entry.get("global_step", 0))
                            wandb_log = {}
                            
                            # Map common fields
                            if "loss" in entry:
                                wandb_log["train/loss"] = entry["loss"]
                            if "learning_rate" in entry:
                                wandb_log["train/learning_rate"] = entry["learning_rate"]
                            if "grad_norm" in entry:
                                wandb_log["train/grad_norm"] = entry["grad_norm"]
                            if "epoch" in entry:
                                wandb_log["train/epoch"] = entry["epoch"]
                            
                            # Log any eval metrics
                            for key, value in entry.items():
                                if key.startswith("eval_"):
                                    wandb_log[f"eval/{key}"] = value
                            
                            if wandb_log and step > 0:
                                wandb.log(wandb_log, step=step)
                        
                        logger.info(f"✅ Logged historical data up to step {log_history[-1].get('step', 'unknown')}")
                        logger.info(f"📈 Previous final loss: {log_history[-1].get('loss', 'unknown')}")
                    else:
                        logger.warning("⚠️  No log_history found in trainer_state.json")
                        
                except Exception as e:
                    logger.warning(f"⚠️  Failed to load historical data: {e}")
            else:
                logger.warning(f"⚠️  trainer_state.json not found, starting fresh WandB curve")
    
    # CRITICAL: Set BF16 environment variable for GritLM compatibility (matches GritLM pattern)
    if training_args.bf16:
        os.environ["BF16"] = "1"
        logger.info("🔧 Set BF16=1 environment variable for GritLM-style dtype handling")
    
    # Setup logging with DEBUG level for gradient troubleshooting
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.DEBUG if training_args.local_rank in [-1, 0] else logging.WARN,
    )
    
    logger.info("🚀 Starting Qwen3 FSDP + GradCache Training (EXACT GritLM patterns)")
    logger.info(f"Training arguments: {training_args}")
    logger.info(f"Model arguments: {model_args}")
    logger.info(f"Data arguments: {data_args}")
    
    # EXACT GRITLM: Uses ONLY gradient_checkpointing (NOT FSDP activation checkpointing)
    if not training_args.gradient_checkpointing:
        logger.info("🔧 Enabling gradient checkpointing for memory efficiency (EXACT GritLM pattern)")
        training_args.gradient_checkpointing = True
    
    # Set gradient checkpointing kwargs to suppress PyTorch warning
    if training_args.gradient_checkpointing:
        training_args.gradient_checkpointing_kwargs = {"use_reentrant": False}
        logger.info("🔧 Set gradient_checkpointing_kwargs to use_reentrant=False (recommended)")
    
    logger.info("✅ Memory optimization via gradient_checkpointing ONLY (EXACT GritLM pattern)")
    
    # Set seed
    set_seed(training_args.seed)
    
    # CRITICAL: FSDP configuration comes from accelerate config file (training/config/accelerate_config_fsdp.yaml)
    # No need to set programmatically - accelerate launch handles this
    logger.info("✅ FSDP configuration will be loaded from accelerate config file")
    
    # GradCache setup for Qwen3 (with FSDP) - match your original trainer behavior
    gc_chunk_size = None
    if GRADCACHE_AVAILABLE and training_args.negatives_cross_device:
        # Use per_device as chunk size, collapse GAS to 1, and scale per_device for the dataloader.
        # This yields Instantaneous per-device batch = original_per_device * original_gas and
        # Total steps per epoch ~= N / (world_size * (original_per_device * original_gas)).
        original_per_device = training_args.per_device_train_batch_size
        original_gas = training_args.gradient_accumulation_steps
        gc_chunk_size = original_per_device
        training_args.per_device_train_batch_size = original_per_device * original_gas
        training_args.gradient_accumulation_steps = 1
        global_batch_size = training_args.per_device_train_batch_size * training_args.world_size
        logger.info("🚀 GradCache enabled (original-style): scaling per-device, setting GAS=1")
        logger.info(f"  GradCache chunk size: {gc_chunk_size} (= original per_device)")
        logger.info(f"  Instantaneous per-device batch size: {training_args.per_device_train_batch_size}")
        logger.info(f"🎯 Global batch size: {global_batch_size}")
    else:
        logger.info("🚀 Standard training (no GradCache - using provided gradient accumulation)")
    
    # Load tokenizer with LEFT padding (as per official Qwen3 implementation)
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        padding_side="left",  # Qwen3 official: left padding for last token pooling
        trust_remote_code=True
    )
    
    if not tokenizer.pad_token:
        tokenizer.pad_token = tokenizer.eos_token
        logger.info(f'Set pad token to eos token: {tokenizer.pad_token}')
    
    # Create model with memory-efficient settings (like GritLM)
    model = Qwen3EmbeddingModel(
        model_name_or_path=model_args.model_name_or_path,
        pooling_method=model_args.pooling_method,
        normalized=model_args.normalized,
        temperature=training_args.temperature,
        negatives_cross_device=training_args.negatives_cross_device,
        attn_implementation=model_args.attn_implementation,
        torch_dtype=args_to_dtype(training_args),
        use_cache=False,
        low_cpu_mem_usage=True,
        device_map=None,  # Let FSDP handle device placement
    )
    
    # CRITICAL: Aggressively cast ALL model parameters to bf16 for FSDP consistency
    target_dtype = args_to_dtype(training_args)
    if target_dtype is not None:
        logger.info(f"🔧 Aggressively casting all model parameters to {target_dtype}")
        model = model.to(dtype=target_dtype)
        
        # Double-check: manually cast any remaining fp32 parameters
        for name, param in model.named_parameters():
            if param.dtype != target_dtype:
                logger.warning(f"⚠️  Manually casting {name} from {param.dtype} to {target_dtype}")
                param.data = param.data.to(dtype=target_dtype)
        
        # Also cast buffers (batch norm stats, etc.)
        for name, buffer in model.named_buffers():
            if buffer.dtype != target_dtype and buffer.dtype.is_floating_point:
                logger.warning(f"⚠️  Manually casting buffer {name} from {buffer.dtype} to {target_dtype}")
                buffer.data = buffer.data.to(dtype=target_dtype)
        
        logger.info(f"✅ All model parameters and buffers cast to {target_dtype}")
    else:
        logger.warning("⚠️  No target dtype specified - using model default")
    
    # CRITICAL: Ensure model parameters require gradients for FSDP + GradCache
    # This is the core issue - model must require gradients before FSDP wrapping
    for param in model.parameters():
        param.requires_grad_(True)
    
    # Enable input require grads for embedding models (critical for GradCache)
    if hasattr(model.model, 'enable_input_require_grads'):
        model.model.enable_input_require_grads()
    
    logger.info("✅ Model gradient setup completed for FSDP + GradCache")
    
    # Load dataset - choose between pre-tokenized (fast) or raw (slow but flexible)
    if data_args.preprocessed_data_path:
        # ⚡ FAST PATH: Load pre-tokenized data (instant loading)
        logger.info("=" * 60)
        logger.info("⚡ USING PRE-TOKENIZED DATA (instant loading)")
        logger.info("=" * 60)
        train_dataset = PreTokenizedDataset(
            preprocessed_path=data_args.preprocessed_data_path,
            args=data_args,
            seed=training_args.seed
        )
        logger.info(f"✅ Pre-tokenized dataset loaded: {len(train_dataset)} examples")
        
        # Test dataset structure (debug first example)
        if len(train_dataset) > 0:
            sample = train_dataset[0]
            logger.info(f"🔍 Pre-tokenized sample structure: {type(sample)}")
            logger.info(f"  Query input_ids len: {len(sample['query_input_ids'])}")
            logger.info(f"  Num passages: {len(sample['passage_input_ids'])}")
        
        # Use pre-tokenized collator (just pads, no tokenization)
        data_collator = PreTokenizedCollator(
            tokenizer=tokenizer,
            query_max_len=data_args.query_max_len,
            passage_max_len=data_args.passage_max_len
        )
        logger.info("✅ Using PreTokenizedCollator (padding only, no tokenization)")
    else:
        # 🐢 SLOW PATH: Load raw data and process (15+ minutes)
        logger.info("=" * 60)
        logger.info("📂 Loading RAW dataset (will process and tokenize on-the-fly)")
        logger.info("⚠️  This takes 15+ minutes. Consider using --preprocessed_data_path")
        logger.info("=" * 60)
        train_dataset = ReasonIRDataset(
            data_path=data_args.train_data,
            tokenizer=tokenizer,
            args=data_args,
            seed=training_args.seed  # Pass seed for reproducibility
        )
        logger.info(f"✅ Dataset loaded: {len(train_dataset)} examples")
        
        # Test dataset structure (debug first example)
        if len(train_dataset) > 0:
            sample = train_dataset[0]
            logger.info(f"🔍 Dataset sample structure: {type(sample)}")
            logger.info(f"  Query: {type(sample[0])} - '{sample[0][:50]}...'")
            logger.info(f"  Passages: {type(sample[1])} with {len(sample[1])} items")
            logger.info(f"  Generative: {sample[2]}")
        
        # Data collator using EXACT GritLM structure (tokenizes on-the-fly)
        data_collator = Qwen3DataCollator(
            tokenizer=tokenizer,
            query_max_len=data_args.query_max_len,
            passage_max_len=data_args.passage_max_len
        )
        logger.info("✅ Data collator created with EXACT GritLM structure")
    
    # Create callbacks
    callbacks = []
    
    # Add WandB callback for enhanced logging
    if training_args.local_rank in [-1, 0]:  # Only on main process
        wandb_callback = Qwen3WandBCallback()
        callbacks.append(wandb_callback)
        logger.info("📊 WandB callback added for enhanced logging")
    
    # Add optimizer state pruning callback
    if training_args.save_optimizer_state:
        keep_limit = training_args.optimizer_state_save_limit
        save_freq = training_args.optimizer_state_save_frequency
        callbacks.append(OptimizerStatePruningCallback(keep_limit=keep_limit, save_frequency=save_freq))
        
        # Log optimizer state strategy
        limit_str = f"keep {keep_limit}" if keep_limit and keep_limit > 1 else "keep only latest"
        freq_str = f"every {save_freq} checkpoints" if save_freq and save_freq > 1 else "every checkpoint"
        logger.info(f"🧹 Optimizer state pruning: {limit_str}, save {freq_str}")
    
    # Add emergency checkpoint callback for scheduler interruption protection
    if training_args.persistent_checkpoint_steps is not None:
        callbacks.append(EmergencyCheckpointCallback(
            persistent_checkpoint_steps=training_args.persistent_checkpoint_steps,
            save_total_limit=training_args.save_total_limit
        ))
        logger.info(f"🛡️  Emergency checkpoint protection ENABLED:")
        logger.info(f"   Save every {training_args.save_steps} steps (emergency: only keep 1)")
        logger.info(f"   Persistent every {training_args.persistent_checkpoint_steps} steps (keep {training_args.save_total_limit})")
    
    # Apply optimizer state saving preference to training_args
    training_args.save_only_model = not training_args.save_optimizer_state
    
    # Log the checkpoint strategy
    if training_args.save_optimizer_state:
        logger.info("💾 CHECKPOINT STRATEGY: Full state (model + optimizer + scheduler)")
        logger.info("  ✅ Pros: Can resume training exactly where left off")
        logger.info("  ⚠️  Cons: ~50GB per checkpoint, slower saving")
    else:
        logger.info("💾 CHECKPOINT STRATEGY: Model weights only")
        logger.info("  ✅ Pros: Fast saving, ~6GB per checkpoint, efficient storage")
        logger.info("  ⚠️  Cons: Resuming requires restarting optimizer state")
    
    # Create trainer with GritLM-style GradCache configuration
    trainer = Qwen3GradCacheTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator,
        processing_class=tokenizer,  # Use processing_class instead of tokenizer (HF v5.0 compatibility)
        gc_chunk_size=gc_chunk_size,  # GradCache chunk size from GritLM calculation
        callbacks=callbacks,
    )
    
    # CRITICAL: Fix gradient flow after FSDP wrapping
    trainer.model.train()
    
    # Re-enable gradients on FSDP-wrapped model (critical for GradCache)
    for param in trainer.model.parameters():
        param.requires_grad_(True)
    
    # CRITICAL: Aggressively ensure FSDP-wrapped model has consistent dtypes
    target_dtype = args_to_dtype(training_args)
    if target_dtype is not None:
        logger.info(f"🔧 Post-FSDP dtype verification and correction to {target_dtype}")
        
        # Check and fix any dtype mismatches after FSDP wrapping
        fixed_params = 0
        buffer_fixes = 0
        
        # Fix any remaining parameters
        for name, param in trainer.model.named_parameters():
            if param.dtype != target_dtype:
                logger.warning(f"🔥 Fixing param {name}: {param.dtype} → {target_dtype}")
                param.data = param.data.to(dtype=target_dtype)
                fixed_params += 1
        
        # Fix any remaining buffers
        for name, buffer in trainer.model.named_buffers():
            if buffer.dtype != target_dtype and buffer.dtype.is_floating_point:
                logger.warning(f"🔥 Fixing buffer {name}: {buffer.dtype} → {target_dtype}")
                buffer.data = buffer.data.to(dtype=target_dtype)
                buffer_fixes += 1
        
        logger.info(f"🎯 All model components should now be in {target_dtype}")
    
    # Enable input gradients on wrapped model
    if hasattr(trainer.model, 'enable_input_require_grads'):
        trainer.model.enable_input_require_grads()
    elif hasattr(trainer.model, 'model') and hasattr(trainer.model.model, 'enable_input_require_grads'):
        trainer.model.model.enable_input_require_grads()
    
    # Verify gradient setup
    param_count = sum(1 for _ in trainer.model.parameters())
    grad_count = sum(1 for p in trainer.model.parameters() if p.requires_grad)
    logger.info(f"📊 Model parameters: {param_count} total, {grad_count} require gradients")
    
    if grad_count == 0:
        logger.error("❌ NO PARAMETERS REQUIRE GRADIENTS after FSDP wrapping!")
        raise RuntimeError("Model parameters don't require gradients - this will break training")
    else:
        logger.info("✅ FSDP + GradCache gradient flow validated")
    
    # COMPREHENSIVE TRAINING CONFIGURATION SUMMARY
    logger.info("\n" + "="*80)
    logger.info("🚀 QWEN3 TRAINING CONFIGURATION SUMMARY (EXACT GRITLM PATTERNS)")
    logger.info("="*80)
    logger.info(f"📊 Model: {model_args.model_name_or_path}")
    logger.info(f"🎯 Global Batch Size: {training_args.per_device_train_batch_size * training_args.world_size} (EXACT GritLM target: 2048)")
    logger.info(f"🔧 Per-Device Batch Size: {training_args.per_device_train_batch_size} (effective after GradCache)")
    logger.info(f"🌍 World Size: {training_args.world_size} GPUs")
    logger.info(f"📈 GradCache Chunk Size: {gc_chunk_size} (original per_device)")
    logger.info(f"🎓 Learning Rate: {training_args.learning_rate}")
    logger.info(f"🌡️  Temperature: {training_args.temperature}")
    logger.info(f"💾 Save Every: {training_args.save_steps} steps")
    logger.info(f"📊 Log Every: {training_args.logging_steps} steps")
    logger.info(f"🗄️  Checkpoint Strategy: {'Full State (~50GB)' if training_args.save_optimizer_state else 'Model Only (~6GB)'}")
    if training_args.checkpoint_folder:
        logger.info(f"🔄 Resuming from checkpoint: {training_args.checkpoint_folder}")
    logger.info(f"📁 Output Dir: {training_args.output_dir}")
    logger.info(f"🎨 WandB Project: {os.environ.get('WANDB_PROJECT', 'rdr-training')}")
    logger.info(f"🔥 Dtype: {target_dtype}")
    logger.info(f"📚 Dataset: {len(train_dataset)} examples")
    logger.info("="*80 + "\n")
    
    # Train
    if training_args.checkpoint_folder:
        logger.info(f"🔄 RESUMING TRAINING FROM CHECKPOINT: {training_args.checkpoint_folder}")
        
        # Verify checkpoint exists and has required files
        checkpoint_path = training_args.checkpoint_folder
        if os.path.exists(checkpoint_path):
            logger.info(f"✅ Checkpoint directory exists")
            
            # List checkpoint contents for debugging
            checkpoint_files = os.listdir(checkpoint_path)
            logger.info(f"📁 Checkpoint contains {len(checkpoint_files)} files/folders:")
            
            # Check for key files
            has_model = any("model" in f.lower() or "pytorch" in f.lower() for f in checkpoint_files)
            has_optimizer = any("optimizer" in f.lower() for f in checkpoint_files)
            has_scheduler = any("scheduler" in f.lower() for f in checkpoint_files)
            has_trainer_state = "trainer_state.json" in checkpoint_files
            
            logger.info(f"   📦 Model weights: {'✅' if has_model else '❌'}")
            logger.info(f"   🔧 Optimizer state: {'✅' if has_optimizer else '❌'}")
            logger.info(f"   📊 Scheduler state: {'✅' if has_scheduler else '❌'}")
            logger.info(f"   📝 Trainer state: {'✅' if has_trainer_state else '❌'}")
            
            if not has_trainer_state:
                logger.warning("⚠️  trainer_state.json not found - training may start from step 0")
            
            # Log the exact resume checkpoint path
            logger.info(f"🎯 Calling trainer.train(resume_from_checkpoint='{checkpoint_path}')")
            
        else:
            logger.error(f"❌ Checkpoint directory does not exist: {checkpoint_path}")
            logger.error("   Training will start from scratch!")
        
        trainer.train(resume_from_checkpoint=training_args.checkpoint_folder)
    else:
        logger.info("🚀 Starting training from scratch (no checkpoint provided)")
        trainer.train()
    
    # Save model with FSDP-specific method
    if trainer.is_world_process_zero():
        logger.info("💾 Saving final model with FSDP compatibility...")
        
        # FSDP-specific saving
        if trainer.is_fsdp_enabled:
            trainer.accelerator.state.fsdp_plugin.set_state_dict_type("FULL_STATE_DICT")
            trainer.save_model(f"{HOME}/models/Qwen3-Embedding-4B-reasonIR-fsdp-gritlm")
        else:
            trainer.save_model(f"{HOME}/models/Qwen3-Embedding-4B-reasonIR-fsdp-gritlm")
        
        # Save tokenizer
        tokenizer.save_pretrained(f"{HOME}/models/Qwen3-Embedding-4B-reasonIR-fsdp-gritlm")
        
        logger.info("🎉 Training completed successfully!")
        logger.info("✨ Model saved with FSDP compatibility")
        
        # Finish WandB run
        if training_args.local_rank in [-1, 0]:
            wandb.finish()
            logger.info("📊 WandB run finished successfully")

if __name__ == "__main__":
    main() 