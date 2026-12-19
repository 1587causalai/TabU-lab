"""CPU inference CLI and bundle loader for the frozen TabU V11 base 909 checkpoint."""

from __future__ import annotations

import argparse
import csv
from dataclasses import fields
from hashlib import file_digest
import json
from math import isfinite
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Any


CHECKPOINT_SHA = "4c2205f695070dc94f5dfdb84e13bab1e12ca1ea5dfd78828cf8b9603d245d95"
REVISION = "52465e8de4d378310dc9701074ce9a9b628a5031"
EXPECTED_SOURCE_MANIFEST_SHA256 = (
    "299bfe8e1a8f1dfcfc2f3e6834bf076efc6dc8f1b6cf6e1ceacb9e1a4cdb8d80"
)
EXPECTED_WEIGHTS_SHA256 = (
    "bc0be398d70d8d017152a28b3c43d3da77b6a6a0151b9c77bdda3c4542b32ef7"
)
WEIGHT_FILE = "model.safetensors"
BUNDLE_FORMAT = "TabU V11 base 909 CPU inference v1"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def build_model(layout: dict[str, Any]):
    import torch

    from .codec import CodecSettings
    from .v11_qk_v2 import V11Settings, build_v11

    settings = layout["settings"]
    arguments = {
        field.name: settings[field.name] for field in fields(V11Settings) if field.init
    }
    arguments["codec"] = CodecSettings(**settings["codec"])
    with torch.random.fork_rng(devices=[]):
        model = build_v11(V11Settings(**arguments), "cpu", fused_column_read=False)
    expected = {**layout, "column_read_kernel": "torch"}
    if json.dumps(model.layout(), sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError("CPU model layout differs from the archived checkpoint layout")
    return model.eval().requires_grad_(False)


def load_archive(path: Path):
    import torch

    if digest(path) != CHECKPOINT_SHA:
        raise ValueError("Checkpoint does not match the frozen base 909 artifact")
    record = torch.load(path, map_location="cpu", weights_only=True)
    if record["step"] != 909 or record["code_revision"] != REVISION:
        raise ValueError("Checkpoint step or source revision mismatch")
    model = build_model(record["identity"]["model"])
    model.load_state_dict(record["model"], strict=True)
    return model


def export_model(checkpoint: Path, output: Path) -> dict[str, Any]:
    import torch
    from safetensors.torch import load_file, save_file

    if output.exists() or output.is_symlink():
        raise FileExistsError(f"A bundle already exists at {output}")
    model = load_archive(checkpoint)
    state = model.state_dict()
    tensors = {
        k: v.contiguous().clone() for k, v in state.items() if isinstance(v, torch.Tensor)
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        bundle = Path(temp) / "bundle"
        bundle.mkdir(mode=0o700)
        staged = bundle / WEIGHT_FILE
        save_file(tensors, str(staged))
        reloaded = load_file(str(staged), device="cpu")
        if reloaded.keys() != tensors.keys() or not all(
            torch.equal(reloaded[k], v) for k, v in tensors.items()
        ):
            raise ValueError("Exported tensors changed on round trip")
        manifest = {
            "format": BUNDLE_FORMAT,
            "parent_checkpoint_sha256": CHECKPOINT_SHA,
            "source_revision": REVISION,
            "source_manifest_sha256": EXPECTED_SOURCE_MANIFEST_SHA256,
            "layout": model.layout(),
            "weights": {
                "file": WEIGHT_FILE,
                "bytes": staged.stat().st_size,
                "sha256": digest(staged),
                "tensors": len(tensors),
            },
        }
        (bundle / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        bundle.rename(output)
    return manifest


def load_export(bundle: Path):
    import torch
    from safetensors.torch import load_file

    manifest_path = bundle / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"Missing bundle manifest: {manifest_path}")
    meta = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        meta.get("format"),
        meta.get("parent_checkpoint_sha256"),
        meta.get("source_revision"),
        meta.get("source_manifest_sha256"),
    ) != (
        BUNDLE_FORMAT,
        CHECKPOINT_SHA,
        REVISION,
        EXPECTED_SOURCE_MANIFEST_SHA256,
    ):
        raise ValueError("Bundle identity or native sources do not match V11 base 909")
    weights = bundle / WEIGHT_FILE
    if (
        not weights.is_file()
        or weights.stat().st_size != meta["weights"]["bytes"]
        or digest(weights) != meta["weights"]["sha256"]
        or meta["weights"]["sha256"] != EXPECTED_WEIGHTS_SHA256
    ):
        raise ValueError("Bundle weight checksum mismatch")
    model = build_model(meta["layout"])
    tensor_state = load_file(str(weights), device="cpu")
    expected = model.state_dict()
    names = {k for k, v in expected.items() if isinstance(v, torch.Tensor)}
    if tensor_state.keys() != names or any(
        v.dtype != torch.float32 for v in tensor_state.values()
    ):
        raise ValueError("Bundle must contain exactly the expected FP32 tensor keys")
    extras = {k: v for k, v in expected.items() if k not in names}
    model.load_state_dict({**tensor_state, **extras}, strict=True)
    return model


def read_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader, [])
        if not header or any(not name for name in header) or len(header) != len(set(header)):
            raise ValueError("CSV must have unique, nonempty column names")
        rows = []
        for row in reader:
            if len(row) != len(header):
                raise ValueError(
                    f"CSV row {reader.line_num} has the wrong number of fields"
                )
            rows.append(dict(zip(header, row, strict=True)))
    return header, rows


def number(value: str) -> float:
    parsed = float(value)
    if not isfinite(parsed):
        raise ValueError(f"Nonfinite numeric value {value!r}")
    return parsed


def split_support(
    rows: list[dict[str, str]], labels: list[str], task: str
) -> tuple[list[dict[str, str]], list[str], int]:
    size = len(rows)
    fit_count = size - size // 4
    if task == "classification":
        first: dict[str, int] = {}
        for index, label in enumerate(labels):
            first.setdefault(label, index)
        seeds = set(first.values())
        fit_count = max(fit_count, len(seeds))
        fit = sorted(seeds) + [i for i in range(size) if i not in seeds][
            : fit_count - len(seeds)
        ]
    else:
        fit = list(range(fit_count))
    fit_set = set(fit)
    order = fit + [i for i in range(size) if i not in fit_set]
    return [rows[i] for i in order], [labels[i] for i in order], fit_count


def predict(
    model,
    support: list[dict[str, str]],
    query: list[dict[str, str]],
    feature_names: list[str],
    target: str,
    task: str,
):
    import torch

    from .codec import Column
    from .quantile_model import Features

    with torch.inference_mode():
        if len(support) < 2 or not query or not feature_names:
            raise ValueError(
                "Prediction needs at least two Support rows, one Query row and one feature"
            )
        labels = [row[target] for row in support]
        if any(label == "" for label in labels):
            raise ValueError("The Support target cannot be missing")
        support, labels, fit_count = split_support(support, labels, task)
        rows = support + query
        values = torch.zeros(len(rows), len(feature_names), dtype=torch.float64)
        visible = torch.zeros_like(values, dtype=torch.bool)
        columns = []
        max_categories = model.settings.codec.max_categories
        for j, field in enumerate(feature_names):
            fit_values = [row[field] for row in support[:fit_count] if row[field] != ""]
            try:
                for value in fit_values:
                    float(value)
                numeric = True
            except ValueError:
                numeric = False
            domain = (
                {}
                if numeric
                else {label: k for k, label in enumerate(sorted(set(fit_values)))}
            )
            if len(domain) > max_categories:
                raise ValueError(f"Feature {field!r} exceeds the native category budget")
            columns.append(Column() if numeric else Column("nominal"))
            for i, row in enumerate(rows):
                raw = row[field]
                if raw == "" or not fit_values or (not numeric and raw not in domain):
                    continue
                values[i, j] = number(raw) if numeric else domain[raw]
                visible[i, j] = True

        classes = sorted(set(labels)) if task == "classification" else []
        if task == "classification" and not 2 <= len(classes) <= max_categories:
            raise ValueError(
                f"Classification requires 2–{max_categories} observed target classes"
            )
        if task == "classification":
            target_ids = {label: i for i, label in enumerate(classes)}
            target_values: list[int | float] = [target_ids[label] for label in labels]
        else:
            target_values = [number(label) for label in labels]
        y = torch.tensor(target_values, dtype=torch.float64)
        table = Features(
            values, visible, tuple(columns), fit_count, len(support) - fit_count
        )
        reference = y[fit_count:] if table.reference_rows else None
        result = model(
            table, y[:fit_count], reference, Column("nominal") if classes else Column()
        )
        if classes:
            if result.target.domain.tolist() != list(range(len(classes))):
                raise ValueError("Native returned unexpected class order")
            output = result.target.read(result.code).softmax(dim=-1)
        else:
            output = result.prediction
        if output.dtype != torch.float32 or not torch.isfinite(output).all():
            raise ValueError("Native CPU predictor must return finite FP32 predictions")
        return output, classes, fit_count


def validate_and_read_csv_pair(
    support_path: Path, query_path: Path, target: str
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[str]]:
    support_columns, support = read_rows(support_path)
    query_columns, query = read_rows(query_path)
    if target not in support_columns:
        raise ValueError(f"The Support CSV must contain the target column {target!r}.")
    features = [name for name in support_columns if name != target]
    if set(query_columns) != set(features):
        missing = sorted(set(features) - set(query_columns))
        extra = sorted(set(query_columns) - set(features))
        raise ValueError(
            f"Query CSV columns must match the Support features. Missing: {missing}. Extra: {extra}."
        )
    return support, query, features


def predict_files(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    started = monotonic()
    if args.output.exists() or args.output.is_symlink():
        raise ValueError(
            f"Output file already exists: {args.output}. Choose a new output path."
        )
    support, query, features = validate_and_read_csv_pair(
        args.support, args.query, args.target
    )
    model = load_export(args.bundle)
    output, classes, fit_rows = predict(
        model, support, query, features, args.target, args.task
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        staged = Path(temp) / "predictions.csv"
        with staged.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                ["query_row", "prediction", *[f"probability:{label}" for label in classes]]
            )
            if classes:
                for i, row in enumerate(output.tolist(), 1):
                    writer.writerow(
                        [i, classes[max(range(len(row)), key=row.__getitem__)], *row]
                    )
            else:
                writer.writerows(enumerate(output.tolist(), 1))
        os.link(staged, args.output)
    return {
        "checkpoint_sha256": CHECKPOINT_SHA,
        "torch": torch.__version__,
        "device": "cpu",
        "output_dtype": str(output.dtype),
        "task": args.task,
        "fit_rows": fit_rows,
        "reference_rows": len(support) - fit_rows,
        "query_rows": len(query),
        "support_sha256": digest(args.support),
        "query_sha256": digest(args.query),
        "seconds": round(monotonic() - started, 3),
    }


def _run_v11_predict_handler(args: argparse.Namespace) -> int:
    import torch

    os.umask(0o077)
    torch.set_num_threads(2)
    result = predict_files(args)
    print(json.dumps(result, indent=2))
    return 0


def add_v11_predict_command(subparsers) -> None:
    cmd = subparsers.add_parser(
        "v11-predict",
        help="run frozen TabU V11 base 909 CPU FP32 inference on Support/Query CSV files",
    )
    cmd.add_argument(
        "--bundle",
        type=Path,
        required=True,
        help="directory containing SHA-256 verified manifest.json and model.safetensors",
    )
    cmd.add_argument("--support", type=Path, required=True, help="labeled Support CSV path")
    cmd.add_argument("--query", type=Path, required=True, help="unlabeled Query CSV path")
    cmd.add_argument("--target", required=True, help="target column name in Support CSV")
    cmd.add_argument(
        "--task",
        choices=("classification", "regression"),
        required=True,
        help="supervised prediction task kind",
    )
    cmd.add_argument(
        "--output",
        type=Path,
        required=True,
        help="new output CSV path (refuses to overwrite existing files)",
    )
    cmd.set_defaults(handler=_run_v11_predict_handler)


def main(argv: list[str] | None = None) -> int:
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export")
    export.add_argument("--checkpoint", type=Path, required=True)
    export.add_argument("--bundle", type=Path, required=True)
    run = commands.add_parser("predict")
    run.add_argument("--bundle", type=Path, required=True)
    run.add_argument("--support", type=Path, required=True)
    run.add_argument("--query", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--target", required=True)
    run.add_argument("--task", choices=("classification", "regression"), required=True)
    args = parser.parse_args(argv)
    os.umask(0o077)
    torch.set_num_threads(2)
    try:
        result = (
            export_model(args.checkpoint, args.bundle)
            if args.command == "export"
            else predict_files(args)
        )
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(2, f"TabU V11 909: {error}\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
