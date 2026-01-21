"""
Qwen2.5-32B RFP Extraction - Inference Script

Loads the fine-tuned LoRA adapter and extracts structured data from RFPs.

Requirements:
- pip install transformers peft accelerate
- Trained LoRA adapter (not included in repo)

Author: Adam Fleury
"""

import os
import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# ================= CONFIGURATION =================
MODEL_NAME = "Qwen/Qwen2.5-32B-Instruct"
LORA_PATH = "./lora_qwen32b_rfp"  # Path to your trained LoRA adapter
TEST_DIR = "./test_rfps"
OUTPUT_DIR = "./results"
MAX_SEQ_LENGTH = 131072  # 128k context
# =================================================

SYSTEM_PROMPT = """
MISSION: Extract structured data from Janitorial RFPs.

CRITICAL RULES:
1. Pricing Supremacy: The Pricing Schedule/Bid Sheet is the source of truth for site counts.
2. Zero-Collapse: If the pricing sheet lists 5 buildings, create 5 site objects.
3. Null Safety: If a value is missing, use null. Do not guess.
4. Clean Text: No <br>, <div>, or markdown formatting in values.

OUTPUT SCHEMA:
You must output a valid JSON object. Do not include markdown formatting.
"""

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 60)
print("QWEN 32B RFP EXTRACTION - INFERENCE")
print("=" * 60)
print(f"Model: {MODEL_NAME}")
print(f"LoRA: {LORA_PATH}")
print(f"Max Context: {MAX_SEQ_LENGTH:,} tokens")
print(f"GPU: {torch.cuda.get_device_name(0)}")
print("=" * 60)

print("Loading base model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
    rope_scaling={"type": "yarn", "factor": 4.0}  # Enable extended context
)

# Explicitly set max position embeddings
model.config.max_position_embeddings = MAX_SEQ_LENGTH

print("Loading LoRA adapter...")
model = PeftModel.from_pretrained(model, LORA_PATH)
model.eval()

print("=" * 60)

# Get test files
test_files = [f for f in os.listdir(TEST_DIR) if f.endswith('.txt')]
print(f"Found {len(test_files)} test RFPs")

for filename in test_files:
    print(f"\n{'='*60}")
    print(f"Processing: {filename}")
    print("=" * 60)
    
    # Read RFP
    with open(os.path.join(TEST_DIR, filename), 'r', encoding='utf-8') as f:
        rfp_text = f.read()
    
    print(f"RFP length: {len(rfp_text):,} characters")
    
    # Build messages
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": rfp_text}
    ]
    #Cudos to actually looking this far! Drinks are on me. 
    # Tokenize
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    
    print(f"Token count: {inputs['input_ids'].shape[1]:,}")
    print("Generating...")
    
    # Generate
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=8192,
            temperature=0.1,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    
    # Decode response only (skip input)
    response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    
    # Save output
    output_filename = filename.replace('.txt', '_output.json')
    output_path = os.path.join(OUTPUT_DIR, output_filename)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(response)
    
    print(f"Saved: {output_path}")
    print(f"Response preview: {response[:500]}...")

print("\n" + "=" * 60)
print("DONE! All RFPs processed.")
print(f"Results saved to: {OUTPUT_DIR}")
print("=" * 60)
