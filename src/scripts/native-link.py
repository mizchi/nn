import json
import os
from pathlib import Path
import shlex
import subprocess
import sys


if os.environ["MOON_BACKEND"] != "native":
    print("{}")
else:
    root = Path(__file__).resolve().parents[2]
    library = root / "deps/wgpu-native/target/release"
    host = os.environ["MOON_HOST_OS"]
    extension = "dylib" if host == "macos" else "so"
    if not (library / f"libwgpu_native.{extension}").is_file():
        subprocess.run(
            ["bash", str(root / "src/scripts/build-wgpu-native.sh")],
            cwd=root,
            check=True,
            stdout=sys.stderr,
        )
    wgpu = shlex.join([f"-L{library}", "-lwgpu_native", f"-Wl,-rpath,{library}"])
    blas = "-framework Accelerate" if host == "macos" else "-lopenblas -llapack -lm"
    print(json.dumps({
        "link_configs": [
            {"package": "mizchi/nn", "link_flags": wgpu},
            {"package": "mizchi/nn/tensor", "link_flags": blas},
            {"package": "mizchi/nn/nn-cpu", "link_flags": blas},
        ],
    }))
