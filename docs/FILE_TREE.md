# Glyce File Tree

This map highlights the files relevant to the current glyph-visual retrieval
experiment. It is not a replacement for the upstream model documentation.

```text
dlt_glyce/
├── README.md                          # Upstream Glyce overview and task references
├── setup.py / requirements.txt         # Legacy package and runtime dependencies
├── character.txt                      # 25 curated visual-positive character pairs (TSV)
├── experiments/
│   ├── glyph_similarity.py            # Pure GlyphGroupCNN extraction, cosine, Top-K, Recall@K/MRR
│   └── README.md                      # Runner usage and checkpoint constraints
├── docs/
│   ├── plan0813.md                    # Original pure-glyph experiment scope
│   ├── FILE_TREE.md                   # This repository map
│   └── EXPERIMENT_STATUS_AND_ANALYSIS.md
│                                     # Current facts, result state, and analysis protocol
│   └── VISUAL_MODEL_COMPARISON.md     # Versioned PLOME-vs-Glyce comparison protocol
├── glyce/
│   ├── __init__.py                    # Public CharGlyceEmbedding / WordGlyceEmbedding exports
│   ├── configs/                       # BERT and Glyce task JSON configurations
│   ├── utils/
│   │   ├── render.py                  # Token-ID aligned glyph-image rendering
│   │   ├── tokenization.py            # BERT vocabulary loading and ID mapping
│   │   └── default_config.py          # Glyph embedding configuration defaults
│   ├── glyph_cnn_models/
│   │   └── glyph_group_cnn.py         # Tianzige-style group CNN feature extractor
│   ├── layers/
│   │   ├── char_glyph_embedding.py    # Glyph image table, CNN, and later fusion path
│   │   ├── glyph_position_embed.py    # Adds position embeddings in Glyce-BERT path
│   │   └── glyce_transformer.py       # Concatenates glyph and BERT streams for downstream tasks
│   ├── models/                        # BERT, Glyce-BERT, LSTM, SRL, parsing model definitions
│   ├── dataset_readers/               # Task-specific data readers and BERT feature conversion
│   ├── bin/                           # Original training/evaluation entry points
│   └── scripts/                       # Historical task launch scripts with environment-specific paths
└── AGENTS.md                          # Project-specific experiment constraints for future agents
```

## Active Similarity Path

```text
experiments/glyph_similarity.py
  -> utils/tokenization.py: vocab.txt token ID mapping
  -> utils/render.py: ID-aligned glyph image table
  -> layers/char_glyph_embedding.py: glyph_embeddings + glyph_cnn_model
  -> glyph_cnn_models/glyph_group_cnn.py
  -> concatenated pure glyph features -> cosine / Top-K / Recall@K / MRR
```

The standard Glyce-BERT fusion and original task runners are preserved for
weight compatibility, but are not part of the active visual-only benchmark.
