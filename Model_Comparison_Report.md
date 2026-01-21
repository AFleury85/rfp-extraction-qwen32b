# RFP Extraction Model Comparison
## Qwen2.5-32B-Instruct (Fine-tuned) vs LLaMA 3.1 8B (Fine-tuned)

### Training Configuration Comparison

| Aspect | Qwen 32B | LLaMA 8B |
|--------|----------|----------|
| **Base Model** | Qwen2.5-32B-Instruct | LLaMA 3.1 8B |
| **Parameters** | 32 billion | 8 billion |
| **Training Samples** | 549 RFPs | 557 RFPs |
| **Context Window** | 128k tokens | 8k tokens |
| **Training Hardware** | Dual GB100 (384GB VRAM) | RTX 3090 (24GB VRAM) |
| **Precision** | BF16 Full | QLoRA 4-bit |
| **Training Time** | ~3 hours | ~4 hours |
| **Final Loss** | 0.68 | ~0.9 |

---

### Test Case: UNM Hospital Environmental Services RFP

#### Sites Extracted

**LLaMA 8B Output:**
- 4 sites identified
- Basic site info (name, address, some metrics)
- Missing product details
- Some null values for metrics

**Qwen 32B Output:**
- 3 sites with detailed breakdowns
- Complete product lists (40+ items per site)
- Comprehensive metrics captured
- No null values where data existed

---

#### Detail Comparison: UNM Main Hospital Site

**LLaMA 8B:**
```json
{
  "site_metrics": {
    "total_sq_ft": null,
    "beds": 628,
    "outpatient_visits": 575060,
    "emergency_visits": 78467,
    "births": 2867
  },
  "site_specific_requirements": {
    "description": "Academic medical center, Level One Trauma Center..."
  }
}
```

**Qwen 32B:**
```json
{
  "site_metrics": {
    "emergency_room_visits": 78467,
    "outpatient_visits": 575060,
    "inpatient_days": 175698,
    "outpatient_operations": 13354,
    "inpatient_operations": 7533,
    "births": 2867
  },
  "site_products": [
    "Towel Roll SlimRoll Scott KC 580'",
    "Liner LDPE 37X50 1.5MIL Clear",
    "Tissue Bath KC Coreless 2PLY",
    "Disinfectant J-Fil Virex Plus",
    "Mop Microfiber Disposable 18\"",
    "... (40+ specific products)"
  ],
  "site_requirements": {
    "contract_duration": "Initial Term of up to four (4) years with option to renew",
    "pricing_structure": "Uniform pricing for all UNMHS locations",
    "e_payables": "Required to participate in ePayables card program",
    "installation": "Vendor responsible for installing dispensers",
    "transition_plan": "Required",
    "training": "Required"
  }
}
```

---

### Key Differences Summary

| Capability | LLaMA 8B | Qwen 32B | Winner |
|------------|----------|----------|--------|
| **Basic Metadata** | ✅ Good | ✅ Good | Tie |
| **Site Identification** | ✅ 4 sites | ✅ 3 sites | LLaMA |
| **Metrics Depth** | 5 metrics | 6 metrics + operations | Qwen |
| **Product Lists** | ❌ Not extracted | ✅ 40+ products/site | Qwen |
| **Requirements Detail** | Basic | Comprehensive | Qwen |
| **Contract Terms** | ✅ Good | ✅ Good | Tie |
| **JSON Quality** | Valid, some nulls | Valid, minimal nulls | Qwen |

---

### Inference Performance

| Metric | LLaMA 8B | Qwen 32B |
|--------|----------|----------|
| **Input Tokens** | 27,664 | 28,676 |
| **Output Tokens** | 1,234 | ~4,000+ |
| **Inference Time** | 151s | ~300s |
| **Hardware** | Local RTX 3090 | Dual GB100 Cloud |
| **Cost per Inference** | Free (local) | ~$0.50 (cloud) |

---

### Conclusions

1. **Qwen 32B excels at granular extraction** - Product lists, detailed requirements, operational specifics
2. **LLaMA 8B is efficient for basic extraction** - Fast, local, good for metadata and structure
3. **Context window matters** - Qwen's 128k allowed it to see full RFPs without truncation
4. **4x parameters = deeper understanding** - Qwen captured nuances LLaMA missed

### Recommended Use Cases

- **LLaMA 8B**: Quick screening, basic RFP triage, cost-sensitive deployments
- **Qwen 32B**: Full extraction, pricing preparation, detailed bid analysis

---

*Comparison generated: January 20, 2026*
*Training data: 549 real-world janitorial RFP samples*
*By: Adam Fleury*
