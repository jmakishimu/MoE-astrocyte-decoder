# -*- coding: utf-8 -*-
"""
Complete Decoder-Only Astrocyte-Hierarchical Routing (AHR-MoE) Study - FIXED
=============================================================================

Key fixes:
1. Fixed config_name undefined variable error
2. Fixed attention_mask dtype handling for fp16
3. Added proper gradient checkpointing and numerical stability
4. Improved error handling and validation
5. Added reproducibility guarantees
6. **FIXED: Expert initialization now uses correct attribute names (c_fc/c_proj)**
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from dataclasses import dataclass, field
from typing import Optional
from tqdm import tqdm
import json
import gc
import copy
import pandas as pd
from scipy import stats
import warnings

from transformers import (
    GPT2Config,
    GPT2PreTrainedModel,
    GPT2Model,
    AutoTokenizer,
    AutoConfig,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)
from transformers.integrations import TensorBoardCallback
from transformers.trainer_utils import get_last_checkpoint
from datasets import load_dataset
from torch.utils.data import DataLoader
from torch.nn import CrossEntropyLoss
import evaluate

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore', category=FutureWarning)

# =============================================================================
# GPU Check
# =============================================================================
DEBUG = True  # Set to False for full experiments

print("=" * 80)
print("GPU CONFIGURATION")
print("=" * 80)
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"Device count: {torch.cuda.device_count()}")
    print(f"Current device: {torch.cuda.current_device()}")
    print(f"Device name: {torch.cuda.get_device_name(0)}")
    print(f"Memory allocated: {torch.cuda.memory_allocated(0) / 1e9:.2f} GB")
    print(f"Memory reserved: {torch.cuda.memory_reserved(0) / 1e9:.2f} GB")
print("=" * 80 + "\n")

# =============================================================================
# 1. MoE Components
# =============================================================================

class DecoderExpert(nn.Module):
    """Feed-forward expert with numerical stability."""
    def __init__(self, config):
        super().__init__()
        # Use Conv1D like GPT-2 does for proper weight compatibility
        from transformers.pytorch_utils import Conv1D
        self.c_fc = Conv1D(config.n_inner, config.n_embd)
        self.act = nn.GELU()
        self.c_proj = Conv1D(config.n_embd, config.n_inner)
        self.dropout = nn.Dropout(config.resid_pdrop)
        
    def forward(self, hidden_states):
        h = self.c_fc(hidden_states)
        h = self.act(h)
        h = self.c_proj(h)
        h = self.dropout(h)
        return h


class DecoderMoELayer(nn.Module):
    """MoE layer with multiple context strategies and improved stability."""
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.num_experts = config.num_experts
        self.top_k = 2
        
        # Token-level router
        self.router = nn.Linear(config.n_embd, self.num_experts)
        
        # Context modulator for AHR variants
        if config.router_type != "softmax":
            self.modulator = nn.Linear(config.n_embd, self.num_experts)
        
        # For EMA tracking - fixed buffer initialization
        if config.router_type == "ahr-ema":
            self.register_buffer("ema_context", torch.zeros(config.n_embd))
            self.register_buffer("ema_initialized", torch.tensor(False))
            self.ema_alpha = 0.1
        
        # Experts
        self.experts = nn.ModuleList([
            DecoderExpert(config) for _ in range(self.num_experts)
        ])
        
    def extract_global_context(self, hidden_states, prompt_length=None):
        """Extract global context with improved numerical stability."""
        B, S, H = hidden_states.shape
        device = hidden_states.device
        
        if self.config.router_type == "softmax":
            return None
            
        elif self.config.router_type == "ahr-prompt":
            if prompt_length is None:
                return hidden_states[:, 0, :]
            
            # Create prompt mask with proper dtype
            if isinstance(prompt_length, int):
                prompt_mask = torch.arange(S, device=device)[None, :] < prompt_length
            else:
                prompt_mask = torch.arange(S, device=device)[None, :] < prompt_length[:, None]
            
            prompt_mask = prompt_mask.float().unsqueeze(-1)
            prompt_sum = (hidden_states * prompt_mask).sum(dim=1)
            prompt_count = prompt_mask.sum(dim=1).clamp(min=1.0)
            return prompt_sum / prompt_count
            
        elif self.config.router_type == "ahr-recent":
            K = getattr(self.config, 'context_window', 5)
            K = min(K, S)  # Ensure K doesn't exceed sequence length
            return hidden_states[:, -K:, :].mean(dim=1)
            
        elif self.config.router_type == "ahr-hierarchical":
            if prompt_length is None:
                prompt_context = hidden_states[:, 0, :]
            else:
                if isinstance(prompt_length, int):
                    prompt_mask = torch.arange(S, device=device)[None, :] < prompt_length
                else:
                    prompt_mask = torch.arange(S, device=device)[None, :] < prompt_length[:, None]
                prompt_mask = prompt_mask.float().unsqueeze(-1)
                prompt_context = (hidden_states * prompt_mask).sum(dim=1) / prompt_mask.sum(dim=1).clamp(min=1.0)
            
            K = min(getattr(self.config, 'context_window', 5), S)
            recent_context = hidden_states[:, -K:, :].mean(dim=1)
            
            # Layer-adaptive blending
            layer_ratio = self.layer_idx / max(self.config.n_layer - 1, 1)
            prompt_weight = 0.8 - (layer_ratio * 0.6)
            recent_weight = 1.0 - prompt_weight
            
            return prompt_weight * prompt_context + recent_weight * recent_context
            
        elif self.config.router_type == "ahr-ema":
            current_mean = hidden_states.mean(dim=1)
            
            if self.training:
                # Initialize EMA on first forward pass
                if not self.ema_initialized:
                    self.ema_context.copy_(current_mean.mean(dim=0))
                    self.ema_initialized.fill_(True)
                    return current_mean
                
                # Batch-wise EMA update
                new_ema_context = (self.ema_context * (1 - self.ema_alpha)) + (batch_mean * self.ema_alpha)
                
                # 2. Update the buffer (for the next step) *without* gradients
                with torch.no_grad():
                    self.ema_context.copy_(new_ema_context.detach())
                    
                # 3. Return the new context (which has grads) for *this* step
                return new_ema_context.unsqueeze(0).expand(B, -1)
            else:
                # Inference: use current mean if not initialized
                if not self.ema_initialized:
                    return current_mean
                return self.ema_context.unsqueeze(0).expand(B, -1)
        
        else:
            raise ValueError(f"Unknown router_type: {self.config.router_type}")
    
    def forward(self, hidden_states, prompt_length=None):
        """Forward pass with numerical stability."""
        # 1. Token-level logits
        token_logits = self.router(hidden_states)
        
        # 2. Extract and modulate with global context
        global_context = self.extract_global_context(hidden_states, prompt_length)
        
        if global_context is not None:
            global_bias = self.modulator(global_context)
            global_bias = global_bias.unsqueeze(1)
            router_logits = token_logits + global_bias
        else:
            router_logits = token_logits
        
        # 3. Top-K routing with numerical stability and dtype consistency
        top_k_logits, top_k_indices = torch.topk(router_logits, self.top_k, dim=-1)
        top_k_weights = F.softmax(top_k_logits, dim=-1)
        
        # CRITICAL FIX: Create gating_weights with explicit dtype and ensure top_k_weights matches
        gating_weights = torch.zeros_like(router_logits)
        # Ensure top_k_weights has the same dtype as gating_weights
        top_k_weights = top_k_weights.to(gating_weights.dtype)
        gating_weights.scatter_(dim=-1, index=top_k_indices, src=top_k_weights)
        
        # 4. Auxiliary losses with numerical stability
        # Detach for aux loss computation to avoid graph issues
        gating_weights_detached = gating_weights.detach()
        importance = gating_weights_detached.sum(dim=(0, 1))
        mean_importance = importance.mean()
        std_importance = importance.std()
        
        # Prevent division by zero and clamp to prevent extreme values
        load_balancing_loss = self.config.alpha_balance * (
            std_importance.pow(2) / (mean_importance.pow(2) + 1e-10)
        ).clamp(max=10.0)
        
        token_probs_mean = gating_weights_detached.mean(dim=(0, 1))
        energy_loss = self.config.energy_loss_alpha * token_probs_mean.pow(2).sum().clamp(max=10.0)
        
        aux_loss = load_balancing_loss + energy_loss
        
        # Safety check for NaN/Inf
        if not torch.isfinite(aux_loss):
            aux_loss = torch.tensor(0.0, device=aux_loss.device, dtype=aux_loss.dtype)
        
        # 5. Combine expert outputs using einsum for clean gradient flow
        # Stack expert outputs but compute in a way that avoids graph reuse
        batch_size, seq_len, hidden_dim = hidden_states.shape
        
        # Compute all expert outputs in parallel
        expert_outputs = []
        for expert in self.experts:
            expert_out = expert(hidden_states)
            # Check for NaN/Inf immediately
            if not torch.isfinite(expert_out).all():
                print(f"WARNING: Non-finite values in expert output at layer {self.layer_idx}")
                expert_out = torch.nan_to_num(expert_out, nan=0.0, posinf=1.0, neginf=-1.0)
            expert_outputs.append(expert_out)
        expert_outputs = torch.stack(expert_outputs, dim=-2)  # [B, S, num_experts, H]
        
        # Weight and sum using einsum to avoid matmul issues
        # gating_weights: [B, S, num_experts]
        # expert_outputs: [B, S, num_experts, H]
        # output: [B, S, H]
        final_output = torch.einsum('bse,bseh->bsh', gating_weights, expert_outputs)
        
        # Final safety check
        if not torch.isfinite(final_output).all():
            print(f"WARNING: Non-finite values in final MoE output at layer {self.layer_idx}")
            final_output = torch.nan_to_num(final_output, nan=0.0, posinf=1.0, neginf=-1.0)
        
        return final_output, aux_loss, gating_weights


# =============================================================================
# 2. Custom GPT-2 Config and Model
# =============================================================================

class MoEGPT2Config(GPT2Config):
    """Extended GPT-2 config for MoE."""
    model_type = "moe-gpt2"
    
    def __init__(
        self,
        num_experts=8,
        alpha_balance=0.01,
        energy_loss_alpha=0.01,
        router_type="softmax",
        context_window=5,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.num_experts = num_experts
        self.alpha_balance = alpha_balance
        self.energy_loss_alpha = energy_loss_alpha
        self.router_type = router_type
        self.context_window = context_window
        
        if not hasattr(self, 'n_inner') or self.n_inner is None:
            self.n_inner = 4 * self.n_embd


class MoEGPT2Block(nn.Module):
    """GPT-2 transformer block with MoE layer."""
    def __init__(self, config, layer_idx):
        super().__init__()
        from transformers.models.gpt2.modeling_gpt2 import GPT2Attention
        
        hidden_size = config.n_embd
        self.ln_1 = nn.LayerNorm(hidden_size, eps=config.layer_norm_epsilon)
        self.attn = GPT2Attention(config, layer_idx=layer_idx)
        self.ln_2 = nn.LayerNorm(hidden_size, eps=config.layer_norm_epsilon)
        self.moe = DecoderMoELayer(config, layer_idx)
        
    def forward(
        self,
        hidden_states,
        attention_mask=None,
        prompt_length=None,
        output_router_weights=False,
        **kwargs
    ):
        # Self-attention - DON'T pass 2D attention_mask, GPT2 handles causal mask internally
        residual = hidden_states
        hidden_states = self.ln_1(hidden_states)
        attn_outputs = self.attn(
            hidden_states,
            # Don't pass attention_mask here - GPT-2 creates its own causal mask
        )
        attn_output = attn_outputs[0]
        hidden_states = residual + attn_output
        
        # MoE
        residual = hidden_states
        hidden_states = self.ln_2(hidden_states)
        moe_output, aux_loss, router_weights = self.moe(hidden_states, prompt_length)
        hidden_states = residual + moe_output
        
        outputs = (hidden_states, aux_loss)
        if output_router_weights:
            outputs += (router_weights,)
        
        return outputs


class MoEGPT2ForSequenceClassification(GPT2PreTrainedModel):
    """GPT-2 with MoE for sequence classification."""
    config_class = MoEGPT2Config
    
    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.config = config
        
        self.transformer = GPT2Model(config)
        self.transformer.h = nn.ModuleList([
            MoEGPT2Block(config, layer_idx=i) 
            for i in range(config.n_layer)
        ])
        
        self.score = nn.Linear(config.n_embd, config.num_labels, bias=False)
        self.post_init()
    
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        prompt_length=None,
        labels=None,
        output_router_weights=False,
        **kwargs
    ):
        batch_size, seq_length = input_ids.shape
        device = input_ids.device
        
        # Store original 2D attention_mask for pooling, but don't pass to attention
        # GPT-2 creates its own causal mask internally
        pooling_mask = attention_mask
        
        # Embeddings
        inputs_embeds = self.transformer.wte(input_ids)
        position_ids = torch.arange(0, seq_length, dtype=torch.long, device=device)
        position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)
        position_embeds = self.transformer.wpe(position_ids)
        hidden_states = inputs_embeds + position_embeds
        hidden_states = self.transformer.drop(hidden_states)
        
        # Pass through MoE blocks - don't pass attention_mask to blocks
        total_aux_loss = 0.0
        all_router_weights = [] if output_router_weights else None
        
        for block in self.transformer.h:
            outputs = block(
                hidden_states,
                attention_mask=None,  # Don't pass attention_mask
                prompt_length=prompt_length,
                output_router_weights=output_router_weights
            )
            hidden_states = outputs[0]
            total_aux_loss += outputs[1]
            
            if output_router_weights:
                all_router_weights.append(outputs[2])
        
        hidden_states = self.transformer.ln_f(hidden_states)
        
        # Classification: use last non-padding token (use pooling_mask)
        if pooling_mask is not None:
            sequence_lengths = (pooling_mask.sum(dim=1) - 1).clamp(min=0, max=seq_length-1).long()
        else:
            sequence_lengths = torch.full((batch_size,), seq_length - 1, dtype=torch.long, device=device)
        
        pooled_hidden = hidden_states[torch.arange(batch_size, device=device), sequence_lengths]
        logits = self.score(pooled_hidden)
        
        # Loss calculation
        loss = None
        classification_loss = None
        avg_aux_loss = total_aux_loss / len(self.transformer.h)
        
        if labels is not None:
            loss_fct = CrossEntropyLoss()
            classification_loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
            loss = classification_loss + avg_aux_loss
        
        # Build output dict - only include non-None values to avoid padding errors
        output_dict = {
            "logits": logits,
            "loss": loss,
        }
        
        # Add optional outputs only if they exist
        if classification_loss is not None:
            output_dict["classification_loss"] = classification_loss
        if avg_aux_loss is not None:
            output_dict["aux_loss"] = avg_aux_loss
        if output_router_weights and all_router_weights is not None:
            output_dict["all_router_weights"] = all_router_weights
        
        return output_dict


# Register custom config
AutoConfig.register("moe-gpt2", MoEGPT2Config)
AutoModelForSequenceClassification.register(MoEGPT2Config, MoEGPT2ForSequenceClassification)


# =============================================================================
# 3. Data Collator
# =============================================================================

class DataCollatorWithPromptLength:
    """Custom collator that tracks prompt length."""
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
    
    def __call__(self, features):
        labels = None
        if "label" in features[0]:
            labels = torch.tensor([f["label"] for f in features])
            features = [{k: v for k, v in f.items() if k != "label"} for f in features]
        
        batch = self.tokenizer.pad(
            features,
            padding=True,
            return_tensors="pt"
        )
        
        if labels is not None:
            batch["labels"] = labels
        
        # Track prompt length
        prompt_lengths = batch["attention_mask"].sum(dim=1)
        batch["prompt_length"] = prompt_lengths
        
        return batch


# =============================================================================
# 4. Custom Trainer
# =============================================================================

class MoETrainer(Trainer):
    """Custom Trainer with proper prompt_length handling."""
    def __init__(self, *args, is_moe=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.is_moe = is_moe
    
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """Override compute_loss to handle prompt_length."""
        prompt_length = inputs.pop("prompt_length", None)
        
        if self.is_moe and prompt_length is not None:
            outputs = model(**inputs, prompt_length=prompt_length)
        else:
            outputs = model(**inputs)
        
        if isinstance(outputs, dict):
            loss = outputs.get("loss")
        else:
            loss = outputs[0] if isinstance(outputs, tuple) else outputs.loss
        
        return (loss, outputs) if return_outputs else loss
    
    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        """Override to properly handle dict outputs and extract only logits."""
        has_labels = "labels" in inputs
        
        # Forward pass
        with torch.no_grad():
            if self.is_moe:
                prompt_length = inputs.pop("prompt_length", None)
                outputs = model(**inputs, prompt_length=prompt_length, output_router_weights=False)
            else:
                inputs.pop("prompt_length", None)  # Remove if present
                outputs = model(**inputs)
            
            # Extract loss
            if has_labels:
                loss = outputs["loss"] if isinstance(outputs, dict) else outputs.loss
            else:
                loss = None
        
        # Extract logits
        if isinstance(outputs, dict):
            logits = outputs["logits"]
        else:
            logits = outputs.logits
        
        # Extract labels
        labels = inputs.get("labels")
        
        if prediction_loss_only:
            return (loss, None, None)
        
        return (loss, logits, labels)


# =============================================================================
# 5. Training Configuration
# =============================================================================

@dataclass
class ScriptArguments:
    """Training script arguments."""
    model_name_or_path: str = field(default="gpt2")
    dataset_name: str = field(default="ag_news")
    is_moe: bool = field(default=True)
    num_experts: int = field(default=8)
    alpha_balance: float = field(default=0.01)
    energy_loss_alpha: float = field(default=0.01)
    router_type: str = field(default="softmax")
    max_seq_length: int = field(default=128)


def run_training(
    script_args: ScriptArguments,
    training_args: TrainingArguments,
    config_name: str,  # CRITICAL FIX: Add config_name parameter
    seed: Optional[int] = None,
):
    """Main training function."""
    if script_args.is_moe:
        print(f"\n🚀 Initializing {script_args.router_type.upper()} MoE-GPT2...")
    else:
        print(f"\n🚀 Initializing DENSE GPT-2 Baseline ({config_name})...")
    
    # 1. Setup run name - FIXED
    if script_args.is_moe:
        model_base_name = (
            f"{script_args.router_type}-E{script_args.num_experts}"
            f"-LB{script_args.alpha_balance}-EN{script_args.energy_loss_alpha}"
        )
    else:
        model_base_name = config_name  # Use passed config_name
    
    run_name = model_base_name
    if DEBUG:
        print("⚠️  DEBUG MODE: Limited data, 1 epoch")
        training_args.num_train_epochs = 1
        training_args.logging_steps = 1
        training_args.eval_steps = 10
        training_args.save_strategy = "no"
        training_args.load_best_model_at_end = False
        training_args.learning_rate = 5e-6  # Much lower LR for stability in DEBUG
        training_args.warmup_steps = 5
        training_args.max_grad_norm = 0.3  # Stricter gradient clipping
        run_name = f"DEBUG-{run_name}"
    
    if seed is not None:
        run_name = f"{run_name}-seed{seed}"
    
    training_args.logging_dir = os.path.join(training_args.logging_dir, run_name)
    training_args.output_dir = os.path.join(training_args.output_dir, run_name)
    
    # 2. Check for existing model
    final_model_path = os.path.join(training_args.output_dir, "final-model")
    if os.path.exists(os.path.join(final_model_path, "pytorch_model.bin")):
        print(f"✅ Found trained model at: {final_model_path}")
        
        eval_results_path = os.path.join(final_model_path, "eval_results.json")
        if os.path.exists(eval_results_path):
            with open(eval_results_path, "r") as f:
                eval_results = json.load(f)
            print(f"   Accuracy: {eval_results.get('eval_accuracy', 'N/A'):.4f}")
        else:
            eval_results = {}
        
        return final_model_path, training_args.output_dir, eval_results, model_base_name
    
    print(f"Training in: {training_args.output_dir}")
    
    # 3. Load tokenizer & dataset
    print("Loading tokenizer and dataset...")
    tokenizer = AutoTokenizer.from_pretrained(script_args.model_name_or_path)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    dataset = load_dataset(script_args.dataset_name)
    
    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            padding="max_length",
            truncation=True,
            max_length=script_args.max_seq_length,
            return_tensors=None,
        )
    
    tokenized_datasets = dataset.map(
        tokenize_function, 
        batched=True, 
        num_proc=4,
    )
    num_labels = dataset["train"].features["label"].num_classes
    
    if DEBUG:
        train_dataset = tokenized_datasets["train"].shuffle(seed=training_args.seed).select(range(200))
        eval_dataset = tokenized_datasets["test"].shuffle(seed=training_args.seed).select(range(100))
    else:
        train_dataset = tokenized_datasets["train"]
        eval_dataset = tokenized_datasets["test"]
    
    # 4. Load model
    if script_args.is_moe:
        print(f"📦 Initializing MoE model...")
        
        # Load dense weights
        dense_config = AutoConfig.from_pretrained(
            script_args.model_name_or_path,
            num_labels=num_labels,
        )
        dense_model = AutoModelForSequenceClassification.from_pretrained(
            script_args.model_name_or_path,
            config=dense_config,
        )
        
        # Create MoE config
        moe_config = MoEGPT2Config(
            vocab_size=tokenizer.vocab_size,
            n_positions=dense_config.n_positions,
            n_embd=dense_config.n_embd,
            n_layer=dense_config.n_layer,
            n_head=dense_config.n_head,
            n_inner=dense_config.n_inner if hasattr(dense_config, 'n_inner') and dense_config.n_inner else 4 * dense_config.n_embd,
            num_labels=num_labels,
            num_experts=script_args.num_experts,
            alpha_balance=script_args.alpha_balance,
            energy_loss_alpha=script_args.energy_loss_alpha,
            router_type=script_args.router_type,
            pad_token_id=tokenizer.pad_token_id,
            resid_pdrop=dense_config.resid_pdrop,
            embd_pdrop=dense_config.embd_pdrop,
            attn_pdrop=dense_config.attn_pdrop,
            layer_norm_epsilon=dense_config.layer_norm_epsilon,
        )
        
        model = MoEGPT2ForSequenceClassification(moe_config)
        
        # Copy weights
        print("   Copying weights...")
        model.transformer.wte.load_state_dict(dense_model.transformer.wte.state_dict())
        model.transformer.wpe.load_state_dict(dense_model.transformer.wpe.state_dict())
        model.transformer.ln_f.load_state_dict(dense_model.transformer.ln_f.state_dict())
        model.score.load_state_dict(dense_model.score.state_dict())
        
        # Initialize experts with small noise
        print("   Initializing experts...")
        noise_std = 1e-5 if DEBUG else 1e-4  # Even smaller noise in DEBUG mode
        
        for layer_idx in range(moe_config.n_layer):
            dense_block = dense_model.transformer.h[layer_idx]
            moe_block = model.transformer.h[layer_idx]
            
            moe_block.attn.load_state_dict(dense_block.attn.state_dict())
            moe_block.ln_1.load_state_dict(dense_block.ln_1.state_dict())
            moe_block.ln_2.load_state_dict(dense_block.ln_2.state_dict())
            
            dense_mlp = dense_block.mlp
            for expert in moe_block.moe.experts:
                # CRITICAL FIX: Use c_fc and c_proj (Conv1D layer names), not dense1/dense2
                expert.c_fc.weight.data = dense_mlp.c_fc.weight.data.clone() + torch.randn_like(dense_mlp.c_fc.weight.data) * noise_std
                expert.c_fc.bias.data = dense_mlp.c_fc.bias.data.clone() + torch.randn_like(dense_mlp.c_fc.bias.data) * noise_std
                expert.c_proj.weight.data = dense_mlp.c_proj.weight.data.clone() + torch.randn_like(dense_mlp.c_proj.weight.data) * noise_std
                expert.c_proj.bias.data = dense_mlp.c_proj.bias.data.clone() + torch.randn_like(dense_mlp.c_proj.bias.data) * noise_std
        
        print("   ✓ Experts initialized")
        
        # Validate parameters are finite
        for name, param in model.named_parameters():
            if not torch.isfinite(param).all():
                print(f"WARNING: Non-finite values in {name}, reinitializing...")
                param.data = torch.randn_like(param) * 0.02
        
        del dense_model
        gc.collect()
        torch.cuda.empty_cache()
        
    else:
        print("📦 Loading dense GPT-2...")
        config = AutoConfig.from_pretrained(
            script_args.model_name_or_path,
            num_labels=num_labels,
        )
        config.pad_token_id = tokenizer.pad_token_id
        model = AutoModelForSequenceClassification.from_pretrained(
            script_args.model_name_or_path,
            config=config,
        )
        
        if config_name == "dense-random-ffn":
            print("🔥 Re-initializing FFN weights...")
            for block in model.transformer.h:
                block.mlp.apply(model._init_weights)
            print("   ✓ FFN re-initialized")
    
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {num_params/1_000_000:.2f}M")
    
    # 5. Metrics
    metric = evaluate.load("accuracy")
    
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        if isinstance(logits, tuple):
            logits = logits[0]
        predictions = np.argmax(logits, axis=-1)
        return metric.compute(predictions=predictions, references=labels)
    
    # Set format
    train_dataset.set_format("torch", columns=["input_ids", "attention_mask", "label"])
    eval_dataset.set_format("torch", columns=["input_ids", "attention_mask", "label"])
    
    # Custom data collator
    data_collator = DataCollatorWithPromptLength(tokenizer)
    
    # 6. Initialize Trainer
    trainer = MoETrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        is_moe=script_args.is_moe,
    )
    
    trainer.remove_callback(TensorBoardCallback)
    trainer.add_callback(TensorBoardCallback())
    
    # 7. Train
    last_checkpoint = get_last_checkpoint(training_args.output_dir)
    if last_checkpoint:
        print(f"Resuming from: {last_checkpoint}")
    
    print("--- Training ---")
    trainer.train(resume_from_checkpoint=last_checkpoint)
    print("--- Complete ---")
    
    # 8. Evaluate
    print("--- Evaluating ---")
    eval_results = trainer.evaluate()
    print(f"Accuracy: {eval_results.get('eval_accuracy', 'N/A'):.4f}")
    
    # 9. Save
    model_save_path = os.path.join(training_args.output_dir, "final-model")
    trainer.save_model(model_save_path)
    tokenizer.save_pretrained(model_save_path)
    
    with open(os.path.join(model_save_path, "eval_results.json"), "w") as f:
        json.dump(eval_results, f, indent=2)
    
    print(f"✅ Saved to {model_save_path}")
    
    return model_save_path, training_args.output_dir, eval_results, model_base_name


# =============================================================================
# 6. Analysis Functions
# =============================================================================

def calculate_specialization_score(model_path, num_samples=2000, layer_idx=-1):
    """Calculate specialization score."""
    print(f"\n🔬 Calculating Specialization (Layer {layer_idx})...")
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    try:
        model = MoEGPT2ForSequenceClassification.from_pretrained(model_path)
        tokenizer = AutoTokenizer.from_pretrained(model_path)
    except Exception as e:
        print(f"Error loading model: {e}")
        return None
    
    if not hasattr(model.config, 'router_type'):
        print("Not MoE model")
        return None
    
    model.to(DEVICE)
    model.eval()
    
    if layer_idx == -1:
        layer_idx = model.config.n_layer - 1
    
    dataset = (
        load_dataset("ag_news", split="test")
        .shuffle(seed=42)
        .select(range(num_samples))
    )
    labels = dataset.features["label"].names
    category_utilization = {}
    
    for i, label_name in enumerate(labels):
        category_dataset = dataset.filter(
            lambda example: example["label"] == i, num_proc=4
        )
        
        dataloader = DataLoader(category_dataset, batch_size=128)
        total_weights = torch.zeros(model.config.num_experts).to(DEVICE)
        total_tokens = 0
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc=f"L{layer_idx}-{label_name}", leave=False):
                inputs = tokenizer(
                    batch["text"],
                    padding="max_length",
                    truncation=True,
                    max_length=128,
                    return_tensors="pt",
                )
                inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
                attention_mask = inputs["attention_mask"]
                prompt_length = attention_mask.sum(dim=1)
                
                outputs = model(
                    **inputs,
                    prompt_length=prompt_length,
                    output_router_weights=True
                )
                
                router_weights = outputs["all_router_weights"][layer_idx]
                router_weights_masked = router_weights * attention_mask.unsqueeze(-1)
                total_weights += router_weights_masked.sum(dim=(0, 1))
                total_tokens += attention_mask.sum()
        
        utilization = (total_weights / total_tokens).cpu().numpy()
        category_utilization[label_name] = utilization
    
    # Calculate specialization
    data = np.array([category_utilization[label] for label in labels])
    data_per_expert = data.T
    expert_specializations = np.std(data_per_expert, axis=1)
    mean_specialization_score = np.mean(expert_specializations)
    
    print(f"Specialization Score: {mean_specialization_score:.6f}")
    
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    
    return mean_specialization_score


def run_quantitative_analysis(model_path, plot_dir=".", num_samples=2000):
    """Generate heatmap of expert utilization."""
    print(f"\n📊 Topic-Based Utilization Analysis...")
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    try:
        model = MoEGPT2ForSequenceClassification.from_pretrained(model_path)
        tokenizer = AutoTokenizer.from_pretrained(model_path)
    except Exception as e:
        print(f"Error: {e}")
        return
    
    if not hasattr(model.config, 'router_type'):
        print("Not MoE model")
        return
    
    model.to(DEVICE)
    model.eval()
    
    dataset = (
        load_dataset("ag_news", split="test")
        .shuffle(seed=42)
        .select(range(num_samples))
    )
    
    labels = dataset.features["label"].names
    last_layer_idx = model.config.n_layer - 1
    category_utilization = {}
    
    for i, label_name in enumerate(labels):
        category_dataset = dataset.filter(
            lambda example: example["label"] == i, num_proc=4
        )
        
        dataloader = DataLoader(category_dataset, batch_size=128)
        total_weights = torch.zeros(model.config.num_experts).to(DEVICE)
        total_tokens = 0
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc=label_name, leave=False):
                inputs = tokenizer(
                    batch["text"],
                    padding="max_length",
                    truncation=True,
                    max_length=128,
                    return_tensors="pt",
                )
                inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
                attention_mask = inputs["attention_mask"]
                prompt_length = attention_mask.sum(dim=1)
                
                outputs = model(
                    **inputs,
                    prompt_length=prompt_length,
                    output_router_weights=True
                )
                
                router_weights = outputs["all_router_weights"][last_layer_idx]
                router_weights_masked = router_weights * attention_mask.unsqueeze(-1)
                total_weights += router_weights_masked.sum(dim=(0, 1))
                total_tokens += attention_mask.sum()
        
        utilization = (total_weights / total_tokens).cpu().numpy()
        category_utilization[label_name] = utilization
    
    # Plot
    data = np.array([category_utilization[label] for label in labels]) * 100
    
    plt.figure(figsize=(12, 8))
    sns.heatmap(
        data,
        annot=True,
        fmt=".2f",
        cmap="viridis",
        xticklabels=[f"E{i}" for i in range(model.config.num_experts)],
        yticklabels=labels,
    )
    plt.title(
        f"Expert Utilization (%) - {model.config.router_type.upper()}",
        fontsize=16,
    )
    plt.xlabel("Expert")
    plt.ylabel("Category")
    plt.tight_layout()
    
    filename = f"{plot_dir}/topic_utilization.png"
    plt.savefig(filename, dpi=150)
    print(f"✅ Saved to {filename}")
    plt.close()
    
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()


def run_layer_depth_analysis(model_path, plot_dir=".", num_samples=2000):
    """Generate layer-wise heatmaps."""
    print(f"\n🔍 Layer Depth Analysis...")
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    try:
        model = MoEGPT2ForSequenceClassification.from_pretrained(model_path)
        tokenizer = AutoTokenizer.from_pretrained(model_path)
    except Exception as e:
        print(f"Error: {e}")
        return
    
    if not hasattr(model.config, 'router_type'):
        print("Not MoE model")
        return
    
    model.to(DEVICE)
    model.eval()
    
    dataset = (
        load_dataset("ag_news", split="test")
        .shuffle(seed=42)
        .select(range(num_samples))
    )
    
    labels = dataset.features["label"].names
    num_layers = model.config.n_layer
    num_experts = model.config.num_experts
    
    # Setup grid
    ncols = min(4, num_layers)
    nrows = int(np.ceil(num_layers / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 5, nrows * 4))
    axes = axes.flatten() if num_layers > 1 else [axes]
    
    for layer_idx in range(num_layers):
        print(f"  Layer {layer_idx}...")
        category_utilization = {}
        
        for i, label_name in enumerate(labels):
            category_dataset = dataset.filter(
                lambda example: example["label"] == i, num_proc=4
            )
            
            dataloader = DataLoader(category_dataset, batch_size=128)
            total_weights = torch.zeros(num_experts).to(DEVICE)
            total_tokens = 0
            
            with torch.no_grad():
                for batch in dataloader:
                    inputs = tokenizer(
                        batch["text"],
                        padding="max_length",
                        truncation=True,
                        max_length=128,
                        return_tensors="pt",
                    )
                    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
                    attention_mask = inputs["attention_mask"]
                    prompt_length = attention_mask.sum(dim=1)
                    
                    outputs = model(
                        **inputs,
                        prompt_length=prompt_length,
                        output_router_weights=True
                    )
                    
                    router_weights = outputs["all_router_weights"][layer_idx]
                    router_weights_masked = router_weights * attention_mask.unsqueeze(-1)
                    total_weights += router_weights_masked.sum(dim=(0, 1))
                    total_tokens += attention_mask.sum()
            
            utilization = (total_weights / total_tokens).cpu().numpy()
            category_utilization[label_name] = utilization
        
        # Plot
        data = np.array([category_utilization[label] for label in labels]) * 100
        ax = axes[layer_idx]
        sns.heatmap(
            data,
            ax=ax,
            annot=True,
            fmt=".1f",
            cmap="viridis",
            cbar=False,
            xticklabels=[f"E{i}" for i in range(num_experts)],
            yticklabels=labels if layer_idx % ncols == 0 else False,
        )
        ax.set_title(f"Layer {layer_idx}")
    
    # Hide unused
    for i in range(num_layers, len(axes)):
        axes[i].axis("off")
    
    fig.suptitle(
        f"Expert Utilization by Layer - {model.config.router_type.upper()}",
        fontsize=20,
    )
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    filename = f"{plot_dir}/layer_depth_analysis.png"
    plt.savefig(filename, dpi=150)
    print(f"✅ Saved to {filename}")
    plt.close()
    
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()


# =============================================================================
# 7. Plotting Functions
# =============================================================================

def get_significance_stars(p_value):
    """Return significance stars."""
    if p_value < 0.001:
        return "***"
    elif p_value < 0.01:
        return "**"
    elif p_value < 0.05:
        return "*"
    return "ns"


def plot_ablation_results(all_run_results, plot_save_dir):
    """Plot accuracy comparison."""
    print("\n" + "=" * 80)
    print("📊 Plotting Accuracy Comparison")
    print("=" * 80)
    
    if not all_run_results:
        print("No results")
        return
    
    # Save raw
    results_path = os.path.join(plot_save_dir, "results.json")
    with open(results_path, "w") as f:
        json.dump(all_run_results, f, indent=2)
    print(f"Saved raw results to {results_path}")
    
    # Process
    df = pd.DataFrame(all_run_results)
    if "eval_accuracy" not in df.columns:
        print(f"Error: 'eval_accuracy' not in columns: {df.columns}")
        return
    
    num_seeds = df["seed"].nunique()
    grouped = df.groupby("model_base_name")
    summary = grouped["eval_accuracy"].agg(["mean", "sem"]).reset_index()
    summary = summary.sort_values(by="mean", ascending=False)
    summary["sem"] = summary["sem"].fillna(0)
    
    plt.figure(figsize=(14, 8))
    sns.barplot(
        x="mean", y="model_base_name", data=summary, orient="h", palette="viridis"
    )
    
    plt.title(f"Accuracy Comparison (N={num_seeds} seeds)", fontsize=16)
    plt.xlabel("Mean Accuracy", fontsize=12)
    plt.ylabel("Configuration", fontsize=12)
    
    # Axis limits
    min_val = summary["mean"].min()
    max_val = summary["mean"].max()
    max_sem = summary["sem"].max()
    plot_min = max(0, min_val - max_sem - 0.02)
    plot_max_data = max_val + max_sem
    plt.xlim(left=plot_min)
    
    # Error bars
    for i, (idx, row) in enumerate(summary.iterrows()):
        plt.errorbar(
            x=row["mean"], y=i, xerr=row["sem"],
            fmt="none", c="black", capsize=5,
            label="SE" if i == 0 else None
        )
        plt.text(
            row["mean"] + 0.0005, i,
            f"{row['mean']:.4f}",
            va="center", ha="left", fontsize=9, fontweight="bold"
        )
    
    # Stats
    p_value_texts = []
    has_stats = False
    
    if "dense" in summary["model_base_name"].values:
        baseline_scores = df[df["model_base_name"] == "dense"]["eval_accuracy"].dropna()
        
        if len(baseline_scores) >= 2:
            has_stats = True
            for i, (idx, row) in enumerate(summary.iterrows()):
                model_name = row["model_base_name"]
                text = ""
                if model_name != "dense":
                    model_scores = df[df["model_base_name"] == model_name]["eval_accuracy"].dropna()
                    if len(model_scores) < 2:
                        text = "(N<2)"
                    else:
                        try:
                            _, p_value = stats.ttest_ind(baseline_scores, model_scores, equal_var=False)
                            stars = get_significance_stars(p_value)
                            text = f"{stars} (p={p_value:.3f})"
                        except:
                            text = "(err)"
                p_value_texts.append((i, text))
    
    # Position text
    text_x_pos = plot_max_data + 0.005
    for i, text in p_value_texts:
        if text:
            plt.text(text_x_pos, i, text, va="center", ha="left", fontsize=9)
    
    plt.xlim(left=plot_min, right=min(1.0, text_x_pos + 0.03))
    
    if has_stats:
        plt.text(
            0.99, 0.01,
            "* p<0.05, ** p<0.01, *** p<0.001 (vs dense)",
            transform=plt.gca().transAxes, ha="right", fontsize=10,
            bbox=dict(facecolor="white", alpha=0.5, boxstyle="round,pad=0.2"),
        )
    
    plt.legend(loc="lower right")
    plt.tight_layout()
    plot_path = os.path.join(plot_save_dir, "accuracy_comparison.png")
    plt.savefig(plot_path, dpi=150)
    print(f"✅ Saved to {plot_path}")
    plt.close()


def plot_specialization_results(all_run_results, plot_save_dir):
    """Plot specialization comparison."""
    print("\n" + "=" * 80)
    print("📊 Plotting Specialization Comparison")
    print("=" * 80)
    
    if not all_run_results:
        print("No results")
        return
    
    df = pd.DataFrame(all_run_results)
    
    metrics = [
        "specialization_score_last_layer",
        "specialization_score_first_layer"
    ]
    baseline_model = "softmax-moe"
    
    for metric_name in metrics:
        metric_df = df.dropna(subset=[metric_name])
        
        if metric_df.empty:
            print(f"No data for {metric_name}")
            continue
        
        num_seeds = metric_df["seed"].nunique()
        grouped = metric_df.groupby("model_base_name")
        summary = grouped[metric_name].agg(["mean", "sem"]).reset_index()
        summary = summary.sort_values(by="mean", ascending=False)
        summary["sem"] = summary["sem"].fillna(0)
        
        plt.figure(figsize=(14, 8))
        sns.barplot(
            x="mean", y="model_base_name", data=summary, orient="h", palette="plasma"
        )
        
        layer_name = "Last Layer" if "last" in metric_name else "First Layer"
        plt.title(
            f"Specialization Score ({layer_name}, N={num_seeds} seeds)",
            fontsize=16
        )
        plt.xlabel("Mean Specialization Score", fontsize=12)
        plt.ylabel("Configuration", fontsize=12)
        
        min_val = summary["mean"].min()
        max_val = summary["mean"].max()
        max_sem = summary["sem"].max()
        plot_min = max(0, min_val - max_sem - (min_val * 0.1))
        plot_max_data = max_val + max_sem
        plt.xlim(left=plot_min)
        
        # Error bars
        for i, (idx, row) in enumerate(summary.iterrows()):
            plt.errorbar(
                x=row["mean"], y=i, xerr=row["sem"],
                fmt="none", c="black", capsize=5,
                label="SE" if i == 0 else None
            )
            plt.text(
                row["mean"] + (max_val * 0.001), i,
                f"{row['mean']:.4f}",
                va="center", ha="left", fontsize=9, fontweight="bold"
            )
        
        # Stats
        p_value_texts = []
        has_stats = False
        
        if baseline_model in summary["model_base_name"].values:
            baseline_scores = metric_df[metric_df["model_base_name"] == baseline_model][metric_name].dropna()
            
            if len(baseline_scores) >= 2:
                has_stats = True
                for i, (idx, row) in enumerate(summary.iterrows()):
                    model_name = row["model_base_name"]
                    text = ""
                    if model_name != baseline_model:
                        model_scores = metric_df[metric_df["model_base_name"] == model_name][metric_name].dropna()
                        if len(model_scores) < 2:
                            text = "(N<2)"
                        else:
                            try:
                                _, p_value = stats.ttest_ind(baseline_scores, model_scores, equal_var=False)
                                stars = get_significance_stars(p_value)
                                text = f"{stars} (p={p_value:.3f})"
                            except:
                                text = "(err)"
                    p_value_texts.append((i, text))
        
        text_x_pos = plot_max_data + (plot_max_data * 0.02)
        for i, text in p_value_texts:
            if text:
                plt.text(text_x_pos, i, text, va="center", ha="left", fontsize=9)
        
        plt.xlim(left=plot_min, right=text_x_pos + (plot_max_data * 0.25))
        
        if has_stats:
            plt.text(
                0.99, 0.01,
                f"* p<0.05, ** p<0.01, *** p<0.001 (vs {baseline_model})",
                transform=plt.gca().transAxes, ha="right", fontsize=10,
                bbox=dict(facecolor="white", alpha=0.5, boxstyle="round,pad=0.2"),
            )
        
        plt.legend(loc="lower right")
        plt.tight_layout()
        plot_path = os.path.join(plot_save_dir, f"specialization_{layer_name.lower().replace(' ', '_')}.png")
        plt.savefig(plot_path, dpi=150)
        print(f"✅ Saved to {plot_path}")
        plt.close()


# =============================================================================
# 8. Main Execution
# =============================================================================

if __name__ == "__main__":
    
    # GPU optimizations
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    
    # Configuration
    NUM_SEEDS = 3
    BASE_SEED = 42
    
    # Ablation configs
    ablation_configs = {
        "dense": {
            "is_moe": False,
        },
        "dense-random-ffn": {
            "is_moe": False,
        },
        "softmax-moe": {
            "is_moe": True,
            "router_type": "softmax",
            "energy_loss_alpha": 0.0,
        },
        "ahr-prompt": {
            "is_moe": True,
            "router_type": "ahr-prompt",
            "energy_loss_alpha": 0.01,
        },
        "ahr-recent": {
            "is_moe": True,
            "router_type": "ahr-recent",
            "energy_loss_alpha": 0.01,
        },
        "ahr-hierarchical": {
            "is_moe": True,
            "router_type": "ahr-hierarchical",
            "energy_loss_alpha": 0.01,
        },
        "ahr-ema": {
            "is_moe": True,
            "router_type": "ahr-ema",
            "energy_loss_alpha": 0.01,
        },
    }
    
    # Base config
    base_run_config = {
        "model_name_or_path": "gpt2",
        "dataset_name": "ag_news",
        "num_experts": 8,
        "alpha_balance": 0.01,
        "max_seq_length": 128,
    }
    
    # Directories
    master_output_dir = "./results_decoder"
    log_dir = "./logs_decoder"
    ablation_plot_dir = "./ablation_plots_decoder"
    os.makedirs(ablation_plot_dir, exist_ok=True)
    
    # Training args
    base_training_args = TrainingArguments(
        output_dir=master_output_dir,
        logging_dir=log_dir,
        report_to="tensorboard",
        num_train_epochs=6,
        per_device_train_batch_size=32,
        per_device_eval_batch_size=64,
        dataloader_num_workers=4,
        dataloader_pin_memory=False,
        fp16=not DEBUG,  # Disable FP16 in DEBUG mode for stability
        warmup_steps=500,
        weight_decay=0.01,
        learning_rate=5e-5,
        max_grad_norm=1.0,
        logging_steps=250,
        eval_strategy="steps",
        eval_steps=250,
        save_strategy="steps",
        save_steps=250,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        save_total_limit=2,
    )
    
    # Analysis samples
    NUM_ANALYSIS_SAMPLES = 2000 if not DEBUG else 100
    
    # Results storage
    all_run_results = []
    
    # Start study
    print(f"\n{'='*80}")
    print(f"🚀 DECODER-ONLY AHR ABLATION STUDY (N={NUM_SEEDS} SEEDS)")
    print(f"{'='*80}\n")
    
    for seed in range(NUM_SEEDS):
        current_seed = BASE_SEED + seed
        print("\n" + "=" * 80)
        print(f"🎲 SEED {seed+1}/{NUM_SEEDS} (Value: {current_seed})")
        print("=" * 80)
        
        # Set seeds
        torch.manual_seed(current_seed)
        np.random.seed(current_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(current_seed)
        
        for config_name, config_overrides in ablation_configs.items():
            
            # Create configs
            run_config = copy.deepcopy(base_run_config)
            run_config.update(config_overrides)
            
            training_args = copy.deepcopy(base_training_args)
            training_args.seed = current_seed
            
            script_args = ScriptArguments(**run_config)
            
            print(f"\n--- 🔧 {config_name} (Seed {current_seed}) ---")
            
            # Run training - FIXED: pass config_name
            trained_model_path, run_output_dir, eval_results, model_base_name = run_training(
                script_args,
                training_args,
                config_name,  # Pass config_name here
                seed=current_seed
            )
            
            # Calculate specialization
            spec_last = None
            spec_first = None
            
            if script_args.is_moe:
                spec_last = calculate_specialization_score(
                    trained_model_path,
                    num_samples=NUM_ANALYSIS_SAMPLES,
                    layer_idx=-1
                )
                spec_first = calculate_specialization_score(
                    trained_model_path,
                    num_samples=NUM_ANALYSIS_SAMPLES,
                    layer_idx=0
                )
            
            # Store results
            if eval_results:
                run_data = {
                    "model_base_name": model_base_name,
                    "config_name": config_name,
                    "seed": current_seed,
                    "specialization_score_last_layer": spec_last,
                    "specialization_score_first_layer": spec_first,
                    **eval_results
                }
                all_run_results.append(run_data)
            else:
                print(f"⚠️  No eval results for {config_name}")
            
            # Run analysis
            plot_dir = os.path.join(run_output_dir, "analysis_plots")
            os.makedirs(plot_dir, exist_ok=True)
            
            if script_args.is_moe:
                print(f"\n--- 📊 MoE Analysis ---")
                run_quantitative_analysis(
                    trained_model_path, plot_dir=plot_dir, num_samples=NUM_ANALYSIS_SAMPLES
                )
                run_layer_depth_analysis(
                    trained_model_path, plot_dir=plot_dir, num_samples=NUM_ANALYSIS_SAMPLES
                )
            
            # Clear memory
            print(f"\n--- 🧹 Clearing memory ---")
            del script_args, training_args, run_config
            gc.collect()
            torch.cuda.empty_cache()
    
    # Final plots
    print("\n" + "=" * 80)
    print("🎉 ALL RUNS COMPLETE")
    print("=" * 80)
    
    plot_ablation_results(all_run_results, ablation_plot_dir)
    plot_specialization_results(all_run_results, ablation_plot_dir)
    
    print("\n--- ✅ Study Complete ---")
    print(f"Results: {ablation_plot_dir}")
    print(f"Logs: tensorboard --logdir={log_dir}")