# RFP Extraction with Fine-Tuned Qwen2.5-32B

**Extract structured data from messy RFP documents without wanting to throw your laptop out the window.**

## The Problem

If you've ever priced a janitorial bid, you know the pain. 80-page RFPs. Buried requirements. Sly Penalties.  Site lists scattered across exhibits. Product specifications hidden in appendices.

I've been doing this for 8+ years and I'm so very tired of the manual extraction. (╯°□°)╯︵ ┻━┻

## The Solution

Fine-tuned Qwen2.5-32B-Instruct on 549 real-world janitorial RFP samples to extract structured JSON automatically.

## Results: 8B vs 32B Comparison

I tested my fine-tuned LLaMA 3.1 8B against the new Qwen 32B on the same RFPs.

| What LLaMA 8B Extracted | What Qwen 32B Extracted |
|-------------------------|-------------------------|
| ✅ RFP Title | ✅ RFP Title |
| ✅ Due Dates | ✅ Due Dates |
| ✅ Site Names | ✅ Site Names |
| ✅ Basic Metrics | ✅ Detailed Metrics |
| ❌ Product Lists | ✅ **40+ Products with Specs** |
| ❌ Equipment Details | ✅ Equipment Details |
| ❌ Specific Requirements | ✅ Comprehensive Requirements |

The 32B model with 128k context sees what the 8B model misses.

### Sample Extraction (Products)

```json
"site_products": [
  "Towel Roll SlimRoll Scott KC 580'",
  "Liner LDPE 37X50 1.5MIL Clear",
  "Tissue Bath KC Coreless 2PLY",
  "Disinfectant J-Fil Virex Plus",
  "Mop Microfiber Disposable 18\"",
  "Finish Floor Amplify High Solids",
  "Cleaner Div Emerel Plus",
  "Soap Antimicrobial Dial Gold"
  // ... 40+ products per site
]
```

This is the difference between "here's an RFP summary" and "here's everything you need to price the bid."

## Training Specs

| Parameter | Value |
|-----------|-------|
| Base Model | Qwen/Qwen2.5-32B-Instruct |
| Training Samples | 549 janitorial RFPs |
| Context Window | 128k tokens |
| Method | LoRA (r=64, alpha=128) |
| Hardware | Dual NVIDIA GB100 (384GB VRAM) |
| Precision | BF16 Full |
| Epochs | 6 |
| Final Loss | 0.68 |

## Repository Contents

```
├── README.md                 # You're here
├── Model_Comparison_Report.md # Detailed comparison analysis
├── scripts/
│   ├── train_qwen32b_simple.py   # Training script
│   └── inference_qwen32b.py      # Inference script
└── sample_outputs/
    └── extraction_example.json   # Example extraction output
```

## What's NOT Included

The trained LoRA adapter and full training dataset are not included in this repository.

**Interested in licensing the model or training data? Let's talk.**

## The Story
Started year ago testing models on different use cases with different agentic frameworks, like langchain/crewai.

3 OOM errors on a single GB100 before saying "screw it" and renting two. 

Some of my training samples are 60k+ tokens. 

Now I have a model that extracts what actually matters for pricing bids - not just metadata, but the products, the specs, the requirements buried on page 47.
Final goal is to write a script that will interpret the json so that it's fed into a pricing model. This is going to get fun :D
## Contact

Adam Fleury  
LinkedIn: www.linkedin.com/in/adamfleury
Email: afleur844@gmail.com

---

*Built with 8+ years of janitorial RFP pricing experience and a lot of RunPod credits.*
