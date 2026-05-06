from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rag_app.core.config import get_settings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Index all supported documents from data/raw into the configured vector store."
    )
    parser.add_argument(
        "--path",
        default=None,
        help="Optional custom directory to index. Defaults to data/raw from settings.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Also index files from nested subdirectories.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    settings = get_settings()
    source_dir = Path(args.path).resolve() if args.path else settings.raw_data_dir

    if not source_dir.exists():
        print(f"Directory does not exist: {source_dir}")
        return 1

    from rag_app.core.pipeline import RagPipeline

    pipeline = RagPipeline(settings)
    preview_files = pipeline._collect_supported_files(source_dir, recursive=args.recursive)
    if not preview_files:
        print(f"No supported files found in: {source_dir}")
        print(f"Supported formats: {', '.join(sorted(pipeline.loader.supported_suffixes))}")
        return 0

    print(f"Source directory: {source_dir}")
    print(f"Vector store: {pipeline.store_backend}")
    print(f"Embedding backend: {pipeline.embedding_backend}")
    print(f"Files found: {len(preview_files)}")

    precheck = pipeline.precheck_directory(directory=source_dir, recursive=args.recursive)
    print("")
    print("Precheck:")
    print(f"- Total files: {precheck.total_files}")
    print(f"- Ready to index: {precheck.ready_to_index}")
    print(f"- Already indexed: {precheck.already_indexed}")
    print(f"- Changed files: {precheck.changed_files}")

    result = pipeline.index_directory(directory=source_dir, recursive=args.recursive)

    print("")
    print("Summary:")
    print(f"- Indexed files: {result.indexed_files}")
    print(f"- Indexed chunks: {result.indexed_chunks}")
    print(f"- Skipped files: {result.skipped_files}")
    print(f"- Failed files: {result.failed_files}")

    if result.failures:
        print("")
        print("Failures:")
        for failure in result.failures:
            print(f"- {failure.path}: {failure.error}")

    return 0 if not result.failures else 2


if __name__ == "__main__":
    raise SystemExit(main())
