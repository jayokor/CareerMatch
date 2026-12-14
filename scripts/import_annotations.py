"""Import approved development annotations and report whether splits are ready."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from src.processing.annotations import build_development_splits, import_annotations


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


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
    parser.add_argument("--import-output", type=Path, default=Path("data/splits/approved_dev_annotations.jsonl"))
    parser.add_argument("--train-output", type=Path, default=Path("data/splits/development_train.jsonl"))
    parser.add_argument("--validation-output", type=Path, default=Path("data/splits/development_validation.jsonl"))
    parser.add_argument("--minimum-approved", type=int, default=150)
    parser.add_argument("--expected-profile-version")
    parser.add_argument("--expected-rubric-version")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if len(args.annotations) != len(args.sample_manifest):
        parser.error("provide one --sample-manifest for each --annotations input")
    if args.minimum_approved <= 0:
        parser.error("--minimum-approved must be positive")

    normalized = _read_jsonl(args.normalized)
    imported: list[dict] = []
    import_reports: list[dict] = []
    seen_source_job_ids: set[str] = set()
    for annotation_path, manifest_path in zip(args.annotations, args.sample_manifest):
        source_rows = _read_csv(annotation_path)
        input_ids = {str(row.get("job_id") or "").strip() for row in source_rows}
        input_ids.discard("")
        overlap = seen_source_job_ids & input_ids
        if overlap:
            raise ValueError(f"duplicate annotation job_id across input samples: {sorted(overlap)[0]}")
        seen_source_job_ids.update(input_ids)
        source_imported, source_report = import_annotations(
            source_rows,
            normalized,
            annotation_sample=manifest_path.stem,
            sample_records=_read_jsonl(manifest_path),
            expected_profile_version=args.expected_profile_version,
            expected_rubric_version=args.expected_rubric_version,
        )
        imported.extend(source_imported)
        import_reports.append(source_report)
    import_report = {
        "input_samples": import_reports,
        "input_rows": sum(report["input_rows"] for report in import_reports),
        "imported_approved_relevance": len(imported),
        "excluded_non_job": sum(report["excluded_non_job"] for report in import_reports),
        "skipped_unapproved_relevance": sum(report["skipped_unapproved_relevance"] for report in import_reports),
        "skipped_non_development": sum(report["skipped_non_development"] for report in import_reports),
        "eligibility_human_approved": sum(report["eligibility_approved"] for report in import_reports),
        "eligibility_reassessed_but_unapproved": sum(
            report["eligibility_reassessed_but_unapproved"] for report in import_reports
        ),
        "profile_versions": sorted({v for report in import_reports for v in report["profile_versions"]}),
        "rubric_versions": sorted({v for report in import_reports for v in report["rubric_versions"]}),
    }
    train, validation, split_report = build_development_splits(
        imported,
        seed=args.seed,
        minimum_approved=args.minimum_approved,
    )
    targets = [args.import_output]
    if split_report["ready"]:
        targets.extend((args.train_output, args.validation_output))
    if len({path.resolve() for path in targets}) != len(targets):
        raise ValueError("import and split output paths must be different")
    existing = [path for path in targets if path.exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite existing output: {existing[0]}")

    _write_jsonl(args.import_output, imported)
    outputs = {"approved_annotations": str(args.import_output)}
    if split_report["ready"]:
        assert train is not None and validation is not None
        _write_jsonl(args.train_output, train)
        _write_jsonl(args.validation_output, validation)
        outputs["train"] = str(args.train_output)
        outputs["validation"] = str(args.validation_output)
    print(json.dumps({
        "import": import_report,
        "development_split": split_report,
        "outputs": outputs,
        "split_files_written": split_report["ready"],
        "reserved_test_policy": "test records are never importable into development training or validation",
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
