# Glyph Similarity Experiment

`glyph_similarity.py` evaluates the trained visual branch of this Glyce codebase.
It extracts the concatenated output of `CharGlyphEmbedding.glyph_cnn_model` for
each configured glyph image table. This is the first learned visual feature:
it is produced after glyph rendering and `GlyphGroupCNN`, and before character-ID
embedding, normalization, merge layers, position embedding, BERT, and task heads.

Run it on the server with the configuration and a *Glyce fine-tuning checkpoint*
from the same experiment. `--vocab` must point at the matching BERT model directory.

```bash
cd /data/dlt/glyce
CUDA_VISIBLE_DEVICES=0 python3 experiments/glyph_similarity.py \
  --config glyce/configs/bq_glyce_bert.json \
  --checkpoint /path/to/bert_finetune_model.bin \
  --vocab /path/to/chinese_L-12_H-768_A-12 \
  --pairs character.txt \
  --queries '乃,未,己' \
  --output outputs/glyph_similarity.json
```

Without `--candidates-file`, Top-K is searched over all single Han characters
in `vocab.txt`. A custom candidate file may contain arbitrary text; each unique
in-vocabulary Han character becomes a candidate. Evaluation treats all rows in
`character.txt` bidirectionally and reports Recall@1/5/10 and MRR.

The script intentionally refuses a base BERT checkpoint or a checkpoint without
trained glyph-CNN parameters. Similarity from a newly initialized glyph CNN is
not a valid test of visual representation quality.
