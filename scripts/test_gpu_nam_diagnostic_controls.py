import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("executable", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    command = [
        str(args.executable.resolve()),
        f"--model-path={args.model.resolve()}",
        "--block-size=32",
        "--lead-blocks=4",
    ]

    def run(control, *options):
        result = subprocess.run(
            [*command, *options], capture_output=True, text=True, check=False, timeout=30
        )
        print(f"control={control} exit_code={result.returncode}")
        print(result.stdout, end="")
        print(result.stderr, end="", file=sys.stderr)
        fields = dict(part.split("=", 1) for part in result.stdout.split() if "=" in part)
        return result, fields

    result, fields = run("positive")
    assert result.returncode == 0
    assert fields["diagnostic_status"] == "passed"
    assert fields["direct_model_parity_failures"] == "0"
    assert fields["parity_failures"] == "0"
    assert fields["input_blocks"] == "96"
    assert fields["measured_blocks"] == "96"
    assert fields["drain_blocks"] == "0"
    assert int(fields["process_cpu_ticks_per_second"]) > 0

    result, fields = run("injected", "--inject-direct-output-error")
    assert result.returncode == 3
    assert fields["diagnostic_status"] == "failed"
    assert int(fields["direct_model_parity_failures"]) > 0
    assert fields["parity_failures"] == "0"
    print("diagnostic control positive/injection checks passed")


if __name__ == "__main__":
    main()
