"""
Qwen2.5-32B RFP Extraction - Training Script

Fine-tunes Qwen2.5-32B-Instruct using LoRA for structured RFP data extraction.

Requirements:
- 384GB+ VRAM (dual GPU recommended)
- pip install transformers peft datasets accelerate

Author: Adam Fleury - * Claude is being super modest here.
"""

import os
os.environ["HF_HOME"] = "/workspace/hf_cache"
os.environ["TRANSFORMERS_CACHE"] = "/workspace/hf_cache"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    TrainingArguments, 
    Trainer,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model
from datasets import load_dataset

# ================= CONFIGURATION =================
TRAIN_FILE = "your_training_data.jsonl"  # Your JSONL with chat-format training samples
OUTPUT_DIR = "lora_qwen32b_rfp"
MODEL_NAME = "Qwen/Qwen2.5-32B-Instruct"
MAX_SEQ_LENGTH = 131072  # Full 128k context
EPOCHS = 6
BATCH_SIZE = 1
GRAD_ACCUM = 16
# =================================================

print("=" * 60)
print("QWEN 32B RFP EXTRACTION - BF16 FULL PRECISION")
print("=" * 60)
print(f"Model: {MODEL_NAME}")
print(f"Dataset: {TRAIN_FILE}")
print(f"Context: {MAX_SEQ_LENGTH:,} tokens")
print(f"Batch Size: {BATCH_SIZE} (grad accum: {GRAD_ACCUM})")
print(f"Epochs: {EPOCHS}")

# Show all GPUs
num_gpus = torch.cuda.device_count()
print(f"GPUs Available: {num_gpus}")
total_vram = 0
for i in range(num_gpus):
    vram = torch.cuda.get_device_properties(i).total_memory / 1e9
    total_vram += vram
    print(f"  GPU {i}: {torch.cuda.get_device_name(i)} - {vram:.1f} GB")
print(f"Total VRAM: {total_vram:.1f} GB")
print("=" * 60)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

print("Loading Qwen2.5-32B-Instruct in bf16 (no quantization)...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    attn_implementation="sdpa",
    trust_remote_code=True,
)

model.gradient_checkpointing_enable()

lora_config = LoraConfig(
    r=64,
    lora_alpha=128,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

dataset = load_dataset("json", data_files=TRAIN_FILE, split="train")
print(f"Loaded {len(dataset)} training samples")

def formatting_prompts_func(example):
    messages = example["messages"]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    return {"text": text}

dataset = dataset.map(formatting_prompts_func, remove_columns=dataset.column_names)

def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=MAX_SEQ_LENGTH,
    )

print("Tokenizing dataset...")
tokenized_dataset = dataset.map(tokenize_function, batched=True)

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM,
    num_train_epochs=EPOCHS,
    learning_rate=1e-4,
    bf16=True,
    logging_steps=1,
    save_strategy="no",
    report_to="none",
    warmup_ratio=0.03,
    lr_scheduler_type="cosine",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
)

print("=" * 60)
print("Starting training...")
print("=" * 60)
trainer.train()

trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print("=" * 60)
print(f"DONE! LoRA adapter saved to {OUTPUT_DIR}")
print("=" * 60)
