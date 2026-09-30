# Glyce Agent Notes

## Scope

This repository is used here to evaluate trained **pure visual glyph-CNN
features** for Chinese similar-character retrieval, not to reproduce BERT NER,
CWS, classification, or language-model benchmark scores.

## Runtime

- Use the environment already capable of loading this legacy Glyce checkpoint
  and its fonts; the original repository targets an old PyTorch stack.
- The BERT `vocab.txt`, glyph JSON config, font bundle, and Glyce checkpoint
  must come from the same training setup.
- Reject a base BERT checkpoint: it lacks trained glyph-encoder weights.

## Conventions

- The experiment vector is the concatenated `GlyphGroupCNN` output before
  character-ID, position, BERT, or task-head fusion.
- Keep `character.txt` identical to PLOME's pair file.
- Do not present random CNN features, char-ID fusion outputs, BERT hidden
  states, or task logits as pure glyph visual embeddings.
- Keep candidate sets and random-negative samples frozen before comparing with
  PLOME or later visual/OCR encoders.

## Key Locations

- `experiments/glyph_similarity.py`: pure glyph-CNN extraction and retrieval.
- `experiments/README.md`: current runner instructions.
- `glyce/utils/render.py`: glyph image generation from token IDs and fonts.
- `glyce/layers/char_glyph_embedding.py`: glyph CNN and normal embedding path.
- `glyce/glyph_cnn_models/glyph_group_cnn.py`: visual feature extractor.

## Current State

The evaluation script and 25-pair data are present but uncommitted. Local
checkpoint, fonts, and a runnable PyTorch environment are absent; real
similarity results remain pending remote execution.
