"""Pin an indicator 03 candidate built from the current Hygon source."""
import argparse
import hashlib
import json
import platform
import subprocess
from pathlib import Path


def hashes(paths):
    result = {}
    for path in paths:
        with path.open("rb") as handle:
            digest = hashlib.sha256()
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        result[path.name] = digest.hexdigest()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_environment", type=Path)
    parser.add_argument("build", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    source = Path(__file__).resolve().parents[1]
    build = args.build.resolve()
    sdk = build / "sdk/lib"
    native = build / "InfiniLM/linux" / platform.machine() / "release"
    native_modules = list(native.glob("_infinilm*.so"))
    if len(native_modules) != 1 or not (build / "activate.sh").is_file():
        parser.error("Build InfiniLM and the Hygon SDK before pinning the candidate")

    commit = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    sdk_hashes = hashes(sdk / name for name in (
        "libinfiniops.so", "libinfinirt.so", "libinfiniccl.so", "libinfini_deepseek_tp8_tuner.so"
    ))
    data = json.loads(args.base_environment.read_text())
    # Older InfiniLM comparison recipes still need their original SDK path.
    for role, config in data["roles"].items():
        if role != "optimized" and "sdk" not in config:
            config["sdk"] = data["sdk"]
            config["sdk_sha256"] = data.get("sdk_sha256", {})

    data.update(infini_env=str(build / "activate.sh"), sdk=str(sdk), sdk_sha256=sdk_hashes)
    data["roles"]["optimized"] = {
        "source": str(source),
        "commit": commit,
        "native": str(native),
        "native_sha256": hashes([*native_modules, native / "libinfinilm_runtime.so"]),
        "sdk": str(sdk),
        "sdk_sha256": sdk_hashes,
    }
    args.output.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
