# Multimodal Conversational Fashion Recommendation with Iterative Preference Elicitation

A conversational recommender system for fashion retail that combines CLIP-based multimodal retrieval with LLM-driven dialogue and Rocchio-based feedback refinement. Built on the Amazon Fashion dataset, the system accepts an inspiration image and/or text query and iteratively refines recommendations through multi-turn conversation — no retraining required.

The accompanying paper is included in this repository.

## Pipeline

1. **Item embeddings**: each item is represented by a weighted fusion of CLIP ViT-B/32 image and text embeddings, mean-centred across the catalogue for stable cosine-similarity retrieval
2. **User representation**: mean of item embeddings from the user's interaction history
3. **Query construction**: image, text, or both — fused via weighted interpolation and combined with the user history vector
4. **Conversational loop**: GPT-4.1 mini manages dialogue, extracts accepted/rejected items, and elicits a refined textual query each round
5. **Rocchio update**: retrieval vector is shifted toward accepted and away from rejected items after each round, l2-renormalised to stay on the unit hypersphere

## Evaluation

Three-tier protocol designed to capture what standard offline metrics miss in interactive systems:
- **Offline**: single-step retrieval quality (NDCG, Recall, Precision, MRR @k)
- **Adaptive**: average target item rank across 5 Rocchio update iterations
- **End-to-end**: manual sessions across 5 categories (sweaters, jackets, dresses, sunglasses, watches)

Ablation studies on modality fusion weight α, user history vs. request balance β, and Rocchio update strength γ.

## Baselines

Popularity, user-based KNN, one-class SVM, and ALS — all trained on BM25-weighted interaction matrices to mitigate popularity bias.

## Project Structure

```
├── multimodal_CRS.ipynb      # Full pipeline: embeddings, retrieval, conversational loop, evaluation
├── embeddings_factory.py     # CLIP image and text encoding, fusion, user input retrieval
├── requirements              # Dependencies
└── README.md
```

## Requirements

```bash
pip install -r requirements
```

Key dependencies: `transformers`, `torch`, `openai`, `scikit-learn`, `Pillow`, `requests`, `numpy`, `pandas`, `implicit`

## Setup

Set your OpenAI API key as an environment variable before running:
```bash
export OPENAI_API_KEY="your_key_here"
```

## Data

Expects the Amazon Fashion dataset with interaction records, product metadata (text descriptions + image URLs).
