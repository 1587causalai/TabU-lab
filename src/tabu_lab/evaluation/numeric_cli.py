"""Offline numeric scoring through the installed evaluation command."""

from __future__ import annotations

from hashlib import file_digest
import json
from pathlib import Path
from typing import Any

from .predictive_gains import DEFAULT_SCALE_FLOOR, evaluate_numeric


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return payload


def _write_json_exclusive(path: Path, payload: dict[str, Any]) -> None:
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Output file already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")


def add_numeric_command(actions) -> None:
    command = actions.add_parser("numeric", help="R² and S_log from saved numeric predictions")
    source = command.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--input", type=Path, help="NPZ: support_y, query_y, predictions; optional weights"
    )
    source.add_argument("--task-dir", type=Path, help="saved TabArena regression task directory")
    command.add_argument("--include-asinh", action="store_true")
    command.add_argument("--scale-floor", type=float, default=DEFAULT_SCALE_FLOOR)
    command.add_argument("--output", type=Path, help="new JSON file; omitted prints only")
    command.set_defaults(handler=run_numeric)


def run_numeric(args) -> int:
    import numpy as np

    if args.input:
        with np.load(args.input, allow_pickle=False) as arrays:
            weights = arrays["weights"] if "weights" in arrays.files else None
            result = evaluate_numeric(
                arrays["support_y"],
                arrays["query_y"],
                arrays["predictions"],
                weights=weights,
                scale_floor=args.scale_floor,
                include_asinh=args.include_asinh,
            )
        result["inputs"] = {"archive_sha256": _digest(args.input)}
    else:
        folder = args.task_dir
        record = _read_json(folder / "terminal.json")
        if record.get("state") != "completed" or record.get("problem_type") != "regression":
            raise ValueError("Expected a completed regression task")
        hashes = {}
        for name in ("inputs.json", "support-targets.npy", "targets.npy", "predictions.npy"):
            hashes[name] = _digest(folder / name)
            if hashes[name] != record["artifacts"][name]:
                raise ValueError(f"Saved task artifact integrity mismatch: {name}")
        support, truth, pred = [
            np.load(folder / name, allow_pickle=False)
            for name in ("support-targets.npy", "targets.npy", "predictions.npy")
        ]
        result = evaluate_numeric(
            support, truth, pred, scale_floor=args.scale_floor, include_asinh=args.include_asinh
        )
        result["inputs"] = {
            "dataset": record["dataset"],
            "artifacts": hashes,
            "verification": "saved-artifact hashes; no source-data re-audit",
        }
    if args.output:
        _write_json_exclusive(args.output, result)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0
