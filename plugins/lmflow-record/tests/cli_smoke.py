#!/usr/bin/env python3
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def run(cmd, env=None, check=True):
    return subprocess.run(cmd, env=env, check=check, text=True, capture_output=True)


def main():
    cli, plugin_dir, diff_tool, rec_yaml, replay_yaml = sys.argv[1:6]
    env = dict(os.environ, LMFLOW_KERNEL_PATH=plugin_dir)

    # 1. Verify contract discovery via lmflow kernels --contracts
    contracts = json.loads(run([cli, "kernels", "--json", "--contracts"], env=env).stdout)
    by_name = {k["name"]: k for k in contracts["kernels"]}
    assert "PacketRecorder" in by_name, sorted(by_name)
    assert "PacketReplayer" in by_name, sorted(by_name)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        input_txt = root / "input.txt"
        rec1 = root / "session.lmrec"
        rec2 = root / "replayed.lmrec"
        output_txt = root / "output.txt"
        lines = [
            "10",
            "20",
            "30",
        ]
        input_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")

        # 2. Validate & run recording pipeline
        rec_params = [f"input_path={input_txt}", f"recording_path={rec1}"]
        run([cli, "check-config", rec_yaml, "--json", "--", *rec_params], env=env)
        rec_out = json.loads(run([cli, "run", rec_yaml, "--json", "--", *rec_params], env=env).stdout)
        assert rec_out["ok"] is True, rec_out
        assert rec_out["counters"]["packets_recorded"] == 3, rec_out

        # 3. Inspect recorded .lmrec
        info = json.loads(run([diff_tool, "inspect", str(rec1), "--json"]).stdout)
        assert info["ok"] is True, info
        assert info["eos_found"] is True, info
        assert info["total_packets"] == 3, info
        assert info["ports"][0]["name"] == "lines", info

        # 4. Validate & run deterministic replay + re-record pipeline
        rep_params = [
            f"recording_path={rec1}",
            f"replayed_recording_path={rec2}",
            f"output_path={output_txt}",
        ]
        run([cli, "check-config", replay_yaml, "--json", "--", *rep_params], env=env)
        rep_out = json.loads(run([cli, "run", replay_yaml, "--json", "--", *rep_params], env=env).stdout)
        assert rep_out["ok"] is True, rep_out
        assert rep_out["counters"]["packets_replayed"] == 3, rep_out
        assert rep_out["counters"]["packets_recorded"] == 3, rep_out
        assert output_txt.read_text(encoding="utf-8").splitlines() == lines

        # 5. Golden-output bit-exact diff must return exit 0
        cmp_res = run([diff_tool, "compare", str(rec1), str(rec2), "--json"])
        cmp_json = json.loads(cmp_res.stdout)
        assert cmp_json["ok"] is True, cmp_json
        assert cmp_json["packets_compared"] == 3, cmp_json
        assert cmp_json["total_mismatches"] == 0, cmp_json

        # 6. Golden diff against modified recording must return exit 1
        modified_txt = root / "modified.txt"
        rec3 = root / "modified.lmrec"
        modified_txt.write_text("\n".join([lines[0], "99", lines[2]]) + "\n", encoding="utf-8")
        run([cli, "run", rec_yaml, "--json", "--", f"input_path={modified_txt}", f"recording_path={rec3}"], env=env)
        bad_res = run([diff_tool, "compare", str(rec1), str(rec3), "--json"], check=False)
        assert bad_res.returncode == 1, bad_res
        bad_json = json.loads(bad_res.stdout)
        assert bad_json["ok"] is False and bad_json["total_mismatches"] == 1, bad_json

    print("record_cli_smoke: OK")


if __name__ == "__main__":
    main()
