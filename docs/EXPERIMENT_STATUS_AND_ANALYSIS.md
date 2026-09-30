# Glyce Pure Glyph Similarity: Status And Result Analysis

Updated: 2026-09-30

## Question

Can the learned 2D glyph representation from Glyce retrieve human-judged
similar Chinese characters, especially where a stroke-sequence model cannot
represent spatial layout differences?

The evaluated feature is:

```text
BERT token ID -> rendered glyph image -> GlyphGroupCNN -> concatenated CNN feature
```

It is extracted before character-ID embedding, position embedding, BERT,
transformer fusion, and downstream task heads.

## What Is Implemented

`experiments/glyph_similarity.py`:

- loads a Glyce JSON config and the matching BERT `vocab.txt`;
- reconstructs `CharGlyphEmbedding` and restores only its trained glyph encoder;
- extracts each configured glyph-image table through `glyph_cnn_model` and
  concatenates the outputs in the original forward-path order;
- reports the 25 curated positive pair cosines, explicit negative-pair cosines,
  Top-K retrieval, bidirectional Recall@1/5/10, MRR, and an optional JSON file;
- rejects a checkpoint missing glyph-encoder variables.

## Current Evidence And Limits

The script and its 25-pair TSV input are present. Earlier static inspection
confirmed that the pair table has 25 valid rows and that the script has valid
Python syntax. This is not a model benchmark: the current local copy has no
Glyce font bundle, trained fine-tuning checkpoint, or runnable PyTorch runtime.

No real cosine values, retrieval output, or Recall/MRR results exist yet.

## Result Analysis Protocol

On the remote server, use matching config, font assets, BERT vocabulary and
fine-tuned Glyce checkpoint:

```bash
CUDA_VISIBLE_DEVICES=0 python3 experiments/glyph_similarity.py \
  --config glyce/configs/bq_glyce_bert.json \
  --checkpoint /absolute/path/to/bert_finetune_model.bin \
  --vocab /absolute/path/to/chinese_L-12_H-768_A-12 \
  --pairs character.txt \
  --negative-pairs '乃,猫;未,河' \
  --queries '未,土,人' \
  --top-k 20 \
  --output outputs/glyce_shape_similarity.json
```

For a fair PLOME comparison, replace the two example negative pairs with the
same frozen random-negative file used by PLOME, and use the same candidate
universe. Save both the raw JSON and a human-readable Top-K table.

Interpret results in this order:

1. Check whether curated positives generally exceed the frozen random negatives.
2. Inspect `未/末`, `土/士`, and `人/入`; these diagnose whether 2D image
   features add information beyond stroke sequence identity.
3. Inspect Top-20 lists for `未`, `土`, and `人`; report both intuitive and
   counterintuitive neighbors instead of cherry-picking successes.
4. Compare bidirectional Recall@K and MRR only after candidate and negative
   protocols are identical across models.

## Result State

| Item | Status |
| --- | --- |
| Pure GlyphGroupCNN extraction implementation | `verified-current` |
| Shared 25-pair positive table | `verified-current` |
| Matching fonts/config/vocab/checkpoint availability | `pending` |
| Actual glyph encoder restore | `pending` |
| Positive/negative statistics | `pending` |
| Top-K qualitative review | `pending` |
| Cross-model comparison with PLOME | `pending` |

Do not use a randomly initialized CNN as evidence. When remote results are
available, record the exact checkpoint, config, font set, candidate universe,
random-negative artifact, command, JSON path, and all exceptions before
drawing a conclusion.
