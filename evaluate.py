"""Prepare question-only inputs and score completed OPERA runs offline."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from opera.metrics import metric  # noqa: E402


def _unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field {key!r}")
        result[key] = value
    return result


def _text(x: object) -> bool:
    return isinstance(x, str) and bool(x.strip())


def _index(raw: bytes, path: Path, *, predictions: bool = False) -> dict:
    """Validate every row, preserving the original ID type and question text."""
    result = {}
    for line_number, line in enumerate(raw.splitlines(), 1):
        where = f"{path} line {line_number}"
        try:
            item = json.loads(line, object_pairs_hook=_unique_fields)
        except ValueError as exc:
            raise ValueError(f"{where} has invalid JSON ({exc})") from exc
        if not isinstance(item, dict):
            raise ValueError(f"{where} requires a JSON object")
        uid = item.get("id", item.get("uid"))
        if type(uid) is not int and not _text(uid):
            raise ValueError(f"{where} requires an integer or nonempty string ID")
        if "uid" in item and (type(uid) is not type(item["uid"]) or uid != item["uid"]):
            raise ValueError(f"{where} has conflicting id and uid")
        if uid in result:
            raise ValueError(f"{where} repeats ID {uid!r}")
        if not _text(item.get("question")):
            raise ValueError(f"{where} requires a nonempty question")
        row = {"id": uid, "question": item["question"]}
        if "dataset" in item:
            if not _text(item["dataset"]):
                raise ValueError(f"{where} requires a nonempty dataset name")
            row["dataset"] = item["dataset"]
        if predictions:
            if not isinstance(item.get("answer"), str):
                raise ValueError(f"{where} requires a string answer")
            row["answer"] = item["answer"]
        else:
            aliases = item.get("references")
            if (
                not isinstance(aliases, list)
                or not aliases
                or not all(map(_text, aliases))
            ):
                raise ValueError(
                    f"{where} requires a nonempty list of reference strings"
                )
            row["references"] = aliases
        result[uid] = row

    if not result:
        raise ValueError(f"{path} contains no examples")
    if len({"dataset" in item for item in result.values()}) > 1:
        raise ValueError(f"{path} has incomplete dataset names")
    return result


def _write(path: Path, rows) -> None:
    with path.open("x", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare(source: Path, questions: Path, references: Path) -> dict:
    """Write only IDs and questions to the file read by the inference client."""
    if questions.resolve() == references.resolve():
        raise ValueError("Choose separate question and reference files")
    for path in (questions, references):
        if not path.parent.is_dir():
            raise NotADirectoryError(f"Output directory missing at {path.parent}")
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Output already exists at {path}")
    rows = _index(source.read_bytes(), source)
    _write(references, rows.values())
    _write(questions, ({"id": k, "question": v["question"]} for k, v in rows.items()))
    return {"n": len(rows)}


def _totals(rows: list[dict]) -> dict:
    return {
        "n": len(rows),
        "correct": sum(row["em"] for row in rows),
        "EM": round(100 * mean(row["em"] for row in rows), 4),
        "F1": round(100 * mean(row["f1"] for row in rows), 4),
    }


def score(
    predictions: Path,
    references: Path,
    *,
    details: Path | None = None,
    sha256: str | None = None,
) -> dict:
    """Read the complete prediction file before loading any reference answers."""
    if predictions.samefile(references):
        raise ValueError("Predictions and references must be separate files")
    raw = predictions.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if sha256 is not None and sha256.lower() != digest:
        raise ValueError("Prediction SHA-256 mismatch")
    answers = _index(raw, predictions, predictions=True)
    gold = _index(references.read_bytes(), references)
    if gold.keys() != answers.keys():
        missing = len(gold.keys() - answers.keys())
        extra = len(answers.keys() - gold.keys())
        raise ValueError(
            f"Prediction IDs differ ({missing} missing, {extra} unexpected)"
        )

    rows = []
    grouped = defaultdict(list)
    for uid, record in gold.items():
        candidate = answers[uid]
        if candidate["question"] != record["question"]:
            raise ValueError(f"Question mismatch for ID {uid!r}")
        if "dataset" in candidate and candidate["dataset"] != record.get("dataset"):
            raise ValueError(f"Dataset mismatch for ID {uid!r}")
        values = [metric(candidate["answer"], label) for label in record["references"]]
        em, f1 = map(max, zip(*values))
        row = {"id": uid, "em": em, "f1": f1}
        if "dataset" in record:
            row["dataset"] = record["dataset"]
            grouped[row["dataset"]].append(row)
        rows.append(row)

    if details is not None:
        _write(details, rows)
    summary = _totals(rows)
    if grouped:
        summary["by_dataset"] = {
            name: _totals(items) for name, items in grouped.items()
        }
    summary["predictions_sha256"] = digest
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    split = commands.add_parser("prepare", help="Split labeled JSONL into two files")
    split.add_argument("source", type=Path)
    split.add_argument("questions", type=Path)
    split.add_argument("references", type=Path)
    evaluate = commands.add_parser("score", help="Compute exact match and token F1")
    evaluate.add_argument("predictions", type=Path)
    evaluate.add_argument("references", type=Path)
    evaluate.add_argument(
        "--details", type=Path, help="Write per-question scores to JSONL"
    )
    evaluate.add_argument("--sha256", help="Require this prediction file digest")
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            summary = prepare(args.source, args.questions, args.references)
        else:
            summary = score(
                args.predictions,
                args.references,
                details=args.details,
                sha256=args.sha256,
            )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
