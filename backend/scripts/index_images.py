"""Index a folder of images with EmbeddingGemma 2 (and optionally run a text query) from the CLI.

Vectors are saved to ``--index-dir`` (``index_meta.json`` + ``index_vectors.npz``) in the exact
format used by the web server, so pre-indexing in Colab makes the Image Search tab instant.

Examples:
    python scripts/index_images.py /path/to/images --index-dir /path/to/image_index
    python scripts/index_images.py /path/to/images --index-dir /path/to/image_index --query "red car" --top-k 5
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings
from app.detector import resolve_device
from app.image_search import EmbeddingGemmaEmbedder, ImageCorpusIndex


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    settings = get_settings()

    parser = argparse.ArgumentParser(description="Index an image corpus with EmbeddingGemma 2 and optionally query it.")
    parser.add_argument("image_dir", type=Path, help="Folder containing corpus images (scanned recursively)")
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=settings.image_index_dir,
        help=f"Where to save cached embeddings (default: {settings.image_index_dir})",
    )
    parser.add_argument("--model", default=settings.embedding_model, help=f"Model ID (default: {settings.embedding_model})")
    parser.add_argument("--device", default=settings.device, help=f"Device: auto, cuda, cpu (default: {settings.device})")
    parser.add_argument("--batch-size", type=int, default=settings.embedding_batch_size, help="Embedding batch size")
    parser.add_argument("--dim", type=int, default=settings.embedding_dim, help="Optional Matryoshka dim (e.g. 512, 256, 128)")
    parser.add_argument("--rebuild", action="store_true", help="Ignore cached vectors and re-embed all images")
    parser.add_argument("--query", type=str, default=None, help="Optional text query to run after indexing")
    parser.add_argument("--top-k", type=int, default=5, help="Number of results to print for --query")
    args = parser.parse_args()

    if not args.image_dir.is_dir():
        raise SystemExit(f"Image folder not found: {args.image_dir}")

    device = resolve_device(args.device)
    embedder = EmbeddingGemmaEmbedder(
        model_name=args.model,
        device=device,
        batch_size=args.batch_size,
        truncate_dim=args.dim,
    )
    index = ImageCorpusIndex(
        embedder=embedder,
        image_dir=args.image_dir,
        upload_dir=None,
        index_dir=args.index_dir,
        batch_size=args.batch_size,
    )
    stats = index.sync(rebuild=args.rebuild)
    print(
        f"Indexed {stats.total_indexed} images ({stats.newly_indexed} new, {stats.reused} cached, "
        f"{stats.removed} removed, {stats.failed} failed) | dim={index.dim} | {stats.elapsed_seconds:.2f}s"
    )
    print(f"Cache saved to: {args.index_dir.resolve()}")

    if args.query:
        hits = index.search_text(args.query, top_k=args.top_k)
        print(f"\nTop {len(hits)} matches for {args.query!r}:")
        for rank, hit in enumerate(hits, start=1):
            print(f"  {rank}. [{hit.score:.4f}] {hit.image.rel_path} ({hit.image.width}x{hit.image.height})")


if __name__ == "__main__":
    main()
