#!/usr/bin/env python3
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def run(cli, plugin_dir, *args, env=None):
    effective_env = dict(os.environ, LMFLOW_KERNEL_PATH=plugin_dir)
    if env:
        effective_env.update(env)
    return subprocess.run(
        [cli, *args], env=effective_env, check=True, text=True, capture_output=True
    ).stdout


def main():
    cli, plugin_dir, pipeline = sys.argv[1:4]
    contracts = json.loads(run(cli, plugin_dir, "kernels", "--json", "--contracts"))
    by_name = {kernel["name"]: kernel for kernel in contracts["kernels"]}
    source = by_name["JsonlSource"]["contract"]
    sink = by_name["JsonlSink"]["contract"]
    assert source["status"] == "declared", source
    assert [port["type"] for port in source["inputs"]] == [], source
    assert [port["type"] for port in source["outputs"]] == ["Str"], source
    assert sink["status"] == "declared", sink
    assert [port["type"] for port in sink["inputs"]] == ["Str"], sink
    assert [port["type"] for port in sink["outputs"]] == [], sink

    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        input_path = root / "input.jsonl"
        output_path = root / "output.jsonl"
        rows = [
            {"id": 1, "timestamp_us": 1000000, "label": "caf\u00e9"},
            {"id": 2, "timestamp_us": 1000001, "label": "ok"},
        ]
        input_path.write_text(
            "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows),
            encoding="utf-8",
        )
        params = [f"input_path={input_path}", f"output_path={output_path}"]
        run(cli, plugin_dir, "check-config", pipeline, "--json", "--", *params)
        result = json.loads(
            run(
                cli,
                plugin_dir,
                "run",
                pipeline,
                "--json",
                "--trace",
                str(root / "trace.json"),
                "--diag-dot",
                str(root / "diag.dot"),
                "--",
                *params,
            )
        )
        assert result["ok"] is True, result
        assert output_path.read_text(encoding="utf-8").splitlines() == [
            json.dumps(row, ensure_ascii=False, separators=(",", ":")) for row in rows
        ]
        counters = result["counters"]
        assert counters["lines_read"] == 2, counters
        assert counters["lines_emitted"] == 2, counters
        assert counters.get("lines_skipped", 0) == 0, counters
        assert counters["lines_written"] == 2, counters
        assert (root / "trace.json").stat().st_size > 0
        assert (root / "diag.dot").stat().st_size > 0

    print("jsonl_cli_smoke: OK")


if __name__ == "__main__":
    main()
