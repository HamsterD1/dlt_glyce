#!/usr/bin/env python3
"""Evaluate trained Glyce visual glyph embeddings for similar-character retrieval.

The embedding used here is the output of ``CharGlyphEmbedding.glyph_cnn_model``
for each configured glyph image table, concatenated exactly as the normal forward
path would concatenate it.  It deliberately excludes character-ID embeddings,
position embeddings, normalization/merge layers, BERT, and the task head.

The checkpoint must be a trained Glyce-BERT checkpoint saved by this repository
(or another checkpoint containing the glyph encoder CNN weights).  A freshly
initialized Glyce model is rejected because random CNN features cannot test
visual similarity.
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from glyce.dataset_readers.bert_config import Config
from glyce.layers.char_glyph_embedding import CharGlyphEmbedding
from glyce.utils.tokenization import BertTokenizer


Pair = Tuple[str, str, str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate pure trained Glyce visual embeddings on similar Chinese characters."
    )
    parser.add_argument("--config", required=True, help="Glyce-BERT JSON config used for the checkpoint.")
    parser.add_argument("--checkpoint", required=True, help="Trained Glyce checkpoint (.bin/.pt).")
    parser.add_argument(
        "--vocab",
        required=True,
        help="BERT model directory containing vocab.txt, or a direct vocab.txt path.",
    )
    parser.add_argument(
        "--pairs",
        default=str(PROJECT_ROOT / "character.txt"),
        help="TSV with columns: id, character A, character B, description.",
    )
    parser.add_argument(
        "--candidates-file",
        help="Optional UTF-8 candidate character file. Without it, use single Han characters in vocab.txt.",
    )
    parser.add_argument("--queries", default="乃,未,己", help="Comma-separated retrieval queries.")
    parser.add_argument("--top-k", type=int, default=10, help="Number of retrieval results to print.")
    parser.add_argument("--batch-size", type=int, default=1024, help="CNN inference batch size.")
    parser.add_argument("--device", default="cuda", help="Torch device, for example cuda:0 or cpu.")
    parser.add_argument(
        "--negative-pairs",
        default="乃,猫;未,河",
        help="Semicolon-separated negative pairs, e.g. '乃,猫;未,河'.",
    )
    parser.add_argument("--output", help="Optional path for a JSON result report.")
    return parser.parse_args()


def read_pairs(path: Path) -> List[Pair]:
    pairs: List[Pair] = []
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.reader(handle, delimiter="\t")
        for line_number, row in enumerate(reader, start=1):
            if not row or row[0].startswith("#"):
                continue
            if len(row) < 3:
                raise ValueError(f"{path}:{line_number}: expected at least three tab-separated columns")
            first, second = row[1].strip(), row[2].strip()
            if len(first) != 1 or len(second) != 1:
                raise ValueError(f"{path}:{line_number}: pairs must contain one character per side")
            pairs.append((first, second, row[3].strip() if len(row) > 3 else ""))
    if not pairs:
        raise ValueError(f"No character pairs found in {path}")
    return pairs


def read_negative_pairs(raw_pairs: str) -> List[Tuple[str, str]]:
    pairs = []
    for item in filter(None, (part.strip() for part in raw_pairs.split(";"))):
        parts = [part.strip() for part in item.split(",")]
        if len(parts) != 2 or any(len(part) != 1 for part in parts):
            raise ValueError(f"Invalid negative pair '{item}'; expected exactly two one-character values")
        pairs.append((parts[0], parts[1]))
    return pairs


def is_han_character(token: str) -> bool:
    return len(token) == 1 and "\u3400" <= token <= "\u9fff"


def read_candidates(path: Optional[Path], vocab: Mapping[str, int]) -> List[str]:
    if path is None:
        candidates = [token for token in vocab if is_han_character(token)]
    else:
        text = path.read_text(encoding="utf-8")
        candidates = [character for character in text if is_han_character(character)]
    # Preserve source order while removing repetitions and vocabulary OOVs.
    return list(dict.fromkeys(char for char in candidates if char in vocab))


def checkpoint_state_dict(path: Path) -> Mapping[str, torch.Tensor]:
    checkpoint = torch.load(str(path), map_location="cpu")
    if isinstance(checkpoint, Mapping) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    if not isinstance(checkpoint, Mapping):
        raise ValueError(f"{path} is not a PyTorch state dict or a checkpoint containing 'state_dict'")
    return checkpoint


def glyph_encoder_state_dict(
    checkpoint: Mapping[str, torch.Tensor], expected_keys: Iterable[str]
) -> Dict[str, torch.Tensor]:
    expected = set(expected_keys)
    result: Dict[str, torch.Tensor] = {}
    marker = "glyph_embedder.glyph_encoder."
    for key, value in checkpoint.items():
        if marker in key:
            suffix = key.split(marker, 1)[1]
        else:
            suffix = key[len("module."):] if key.startswith("module.") else key
        if suffix in expected:
            result[suffix] = value

    missing = sorted(expected - set(result))
    if missing:
        preview = ", ".join(missing[:5])
        raise ValueError(
            "Checkpoint does not contain the trained CharGlyphEmbedding weights "
            f"required by this config (missing: {preview}). Pass a Glyce-BERT fine-tuning checkpoint, "
            "not a base BERT checkpoint."
        )
    return result


def build_glyph_encoder(config_path: Path, vocab_path: str, checkpoint_path: Path, device: torch.device) -> Tuple[CharGlyphEmbedding, Dict[str, int]]:
    config = Config.from_json_file(str(config_path))
    if not hasattr(config, "glyph_config"):
        raise ValueError(f"{config_path} has no glyph_config section")
    tokenizer = BertTokenizer.from_pretrained(vocab_path, do_lower_case=False)
    if tokenizer is None:
        raise ValueError(f"Could not load vocab.txt from {vocab_path}")

    glyph_encoder = CharGlyphEmbedding(config.glyph_config, tokenizer.ids_to_tokens)
    trained_state = glyph_encoder_state_dict(checkpoint_state_dict(checkpoint_path), glyph_encoder.state_dict())
    glyph_encoder.load_state_dict(trained_state, strict=True)
    glyph_encoder.to(device).eval()
    return glyph_encoder, dict(tokenizer.vocab)


@torch.no_grad()
def extract_pure_glyph_embeddings(
    glyph_encoder: CharGlyphEmbedding,
    characters: Sequence[str],
    vocab: Mapping[str, int],
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    if not glyph_encoder.config.num_fonts_concat:
        raise ValueError("The supplied config disables glyph CNN features (num_fonts_concat=0)")
    missing = [character for character in characters if character not in vocab]
    if missing:
        raise ValueError(f"Characters missing from vocab.txt: {''.join(missing)}")

    ids = torch.tensor([vocab[character] for character in characters], dtype=torch.long)
    all_features = []
    for batch_ids in ids.split(batch_size):
        batch_ids = batch_ids.to(device)
        font_features = []
        for glyph_images in glyph_encoder.glyph_embeddings:
            images = glyph_images.index_select(0, batch_ids)
            font_features.append(glyph_encoder.glyph_cnn_model(images))
        all_features.append(torch.cat(font_features, dim=-1).cpu())
    return torch.cat(all_features, dim=0)


def cosine(first: torch.Tensor, second: torch.Tensor) -> float:
    return float(F.cosine_similarity(first.unsqueeze(0), second.unsqueeze(0)).item())


def top_k(
    query: str,
    candidates: Sequence[str],
    normalized_embeddings: torch.Tensor,
    index: Mapping[str, int],
    k: int,
) -> List[Tuple[str, float]]:
    scores = normalized_embeddings @ normalized_embeddings[index[query]]
    scores[index[query]] = -math.inf
    count = min(k, len(candidates) - 1)
    values, indices = torch.topk(scores, count)
    return [(candidates[position], float(value)) for value, position in zip(values.tolist(), indices.tolist())]


def evaluate_pairs(
    pairs: Sequence[Pair],
    candidates: Sequence[str],
    normalized_embeddings: torch.Tensor,
    index: Mapping[str, int],
) -> Dict[str, Union[float, int]]:
    ranks = []
    skipped = 0
    for first, second, _ in pairs:
        if first not in index or second not in index:
            skipped += 1
            continue
        for query, target in ((first, second), (second, first)):
            scores = normalized_embeddings @ normalized_embeddings[index[query]]
            scores[index[query]] = -math.inf
            rank = int((scores > scores[index[target]]).sum().item()) + 1
            ranks.append(rank)
    if not ranks:
        raise ValueError("None of the annotated pairs is present in the retrieval candidate set")
    return {
        "evaluated_directions": len(ranks),
        "skipped_pairs": skipped,
        "recall_at_1": sum(rank <= 1 for rank in ranks) / len(ranks),
        "recall_at_5": sum(rank <= 5 for rank in ranks) / len(ranks),
        "recall_at_10": sum(rank <= 10 for rank in ranks) / len(ranks),
        "mrr": sum(1.0 / rank for rank in ranks) / len(ranks),
    }


def main() -> None:
    args = parse_args()
    if args.top_k < 1 or args.batch_size < 1:
        raise ValueError("--top-k and --batch-size must be positive")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available; pass --device cpu to run on CPU")

    pairs = read_pairs(Path(args.pairs))
    glyph_encoder, vocab = build_glyph_encoder(Path(args.config), args.vocab, Path(args.checkpoint), device)
    candidates = read_candidates(Path(args.candidates_file) if args.candidates_file else None, vocab)

    required = list(dict.fromkeys(
        [character for pair in pairs for character in pair[:2]]
        + [character.strip() for character in args.queries.split(",") if character.strip()]
        + [character for pair in read_negative_pairs(args.negative_pairs) for character in pair]
    ))
    absent = [character for character in required if character not in vocab]
    if absent:
        raise ValueError(f"Required test character(s) missing from vocab.txt: {''.join(absent)}")
    candidates = list(dict.fromkeys(candidates + required))
    if len(candidates) < 2:
        raise ValueError("Candidate set must contain at least two in-vocabulary Chinese characters")

    embeddings = extract_pure_glyph_embeddings(glyph_encoder, candidates, vocab, args.batch_size, device)
    normalized = F.normalize(embeddings, p=2, dim=1)
    index = {character: position for position, character in enumerate(candidates)}

    print(f"Loaded trained pure glyph CNN embeddings: {embeddings.shape[1]} dimensions, {len(candidates)} candidates")
    print("\nAnnotated positive pairs")
    positive_scores = []
    for first, second, description in pairs:
        score = cosine(normalized[index[first]], normalized[index[second]])
        positive_scores.append(score)
        print(f"{first} {second}\t{score:.6f}\t{description}")

    negatives = read_negative_pairs(args.negative_pairs)
    print("\nNegative pairs")
    negative_scores = []
    for first, second in negatives:
        score = cosine(normalized[index[first]], normalized[index[second]])
        negative_scores.append(score)
        print(f"{first} {second}\t{score:.6f}")

    queries = [character.strip() for character in args.queries.split(",") if character.strip()]
    retrievals = {}
    print(f"\nTop-{args.top_k} retrieval")
    for query in queries:
        if query not in index:
            print(f"{query}\tSKIPPED (not in candidate set)")
            continue
        results = top_k(query, candidates, normalized, index, args.top_k)
        retrievals[query] = results
        rendered = ", ".join(f"({character}, {score:.6f})" for character, score in results)
        print(f"{query} -> [{rendered}]")

    metrics = evaluate_pairs(pairs, candidates, normalized, index)
    print("\nBidirectional retrieval metrics")
    for name, value in metrics.items():
        print(f"{name}: {value}" if isinstance(value, int) else f"{name}: {value:.6f}")
    print(f"mean_positive_cosine: {sum(positive_scores) / len(positive_scores):.6f}")
    if negative_scores:
        print(f"mean_negative_cosine: {sum(negative_scores) / len(negative_scores):.6f}")

    if args.output:
        report = {
            "embedding": "concatenated GlyphGroupCNN outputs before CharGlyphEmbedding fusion",
            "embedding_dimension": embeddings.shape[1],
            "candidate_count": len(candidates),
            "positive_pairs": [
                {"first": first, "second": second, "description": description, "cosine": score}
                for (first, second, description), score in zip(pairs, positive_scores)
            ],
            "negative_pairs": [
                {"first": first, "second": second, "cosine": score}
                for (first, second), score in zip(negatives, negative_scores)
            ],
            "retrievals": retrievals,
            "metrics": metrics,
        }
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote report: {output_path}")


if __name__ == "__main__":
    main()
