"""Import approved reserved-test annotations, isolated from development partitions."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from src.processing.annotations import import_test_annotations
from src.processing.datasets import read_jsonl


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _write_jsonl(path: Path, records: list[dict]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--normalized", type=Path, default=Path("data/processed/career_match_all_sources.normalized.jsonl"))
    parser.add_argument("--annotations", type=Path, action="append", required=True)
    parser.add_argument("--sample-manifest", type=Path, action="append", required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--expected-profile-version")
    parser.add_argument("--expected-rubric-version")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if len(args.annotations) != len(args.sample_manifest):
        parser.error("provide one --sample-manifest for each --annotations input")
    if args.train.resolve() == args.validation.resolve():
        parser.error("--train and --validation must be different files")

    normalized = read_jsonl(args.normalized)
    development = {
        "train": read_jsonl(args.train),
        "validation": read_jsonl(args.validation),
    }
    imported: list[dict] = []
    seen_source_ids: set[str] = set()
    reports = []
    for annotation_path, manifest_path in zip(args.annotations, args.sample_manifest):
        annotation_rows = _read_csv(annotation_path)
        input_ids = {str(row.get("job_id") or "").strip() for row in annotation_rows}
        input_ids.discard("")
        overlap = seen_source_ids & input_ids
        if overlap:
            raise ValueError(f"duplicate reserved-test annotation job_id across samples: {sorted(overlap)[0]}")
        seen_source_ids.update(input_ids)
        rows, report = import_test_annotations(
            annotation_rows,
            normalized,
            annotation_sample=manifest_path.stem,
            sample_records=read_jsonl(manifest_path),
            development_partitions=development,
            expected_profile_version=args.expected_profile_version,
            expected_rubric_version=args.expected_rubric_version,
        )
        imported.extend(rows)
        reports.append(report)

    _write_jsonl(args.output, imported)
    print(json.dumps({
        "imported_test_annotations": len(imported),
        "samples": reports,
        "development_partitions": {
            "train": len(development["train"]),
            "validation": len(development["validation"]),
        },
        "test_labels_are_for_final_evaluation_only": True,
        "output": str(args.output),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
