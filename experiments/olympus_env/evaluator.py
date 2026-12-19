"""
Olympus evaluation server (runs inside the Olympus environment, Python 3.8).

Olympus needs TensorFlow 2.13 / Python 3.8 and cannot live in the same environment as alphagabo. This script loads
an Olympus emulator and answers evaluation requests through JSON files:
    <shared_dir>/input/<id>.json          {"x": [...]}            (written by experiments/problems/olympus.py)
    <shared_dir>/output/<id>_result.json  {"y": float} or {"error": str}

Usage (normally started by experiments/problems/olympus.py):
    python evaluator.py --dataset photo_pce10 --model NeuralNet --shared-dir /tmp/olympus_xyz
"""

import argparse
import json
import time
import traceback
from pathlib import Path

import numpy as np
from olympus import Emulator


def serve(dataset, model, shared_dir, verbose=False):
    shared_dir = Path(shared_dir)
    input_dir, output_dir = shared_dir / "input", shared_dir / "output"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    emulator = Emulator(dataset=dataset, model=model)
    if verbose:
        print(f"Olympus emulator ready: dataset={dataset}, model={model}, "
              f"dimension={len(emulator.get_param_space())}", flush=True)

    while True:
        for input_file in sorted(input_dir.glob("*.json")):
            output_file = output_dir / f"{input_file.stem}_result.json"
            try:
                x = json.loads(input_file.read_text())["x"]
                result = {"y": float(emulator.run(np.array(x)))}
            except Exception as err:  # reported to the BO process
                result = {"error": f"{err}\n{traceback.format_exc()}"}
            tmp = output_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(result))
            tmp.rename(output_file)  # atomic: the client never reads a partial file
            input_file.unlink(missing_ok=True)
            if verbose:
                print(f"{input_file.stem}: {result}", flush=True)
        time.sleep(0.05)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="photo_pce10")
    parser.add_argument("--model", default="NeuralNet")
    parser.add_argument("--shared-dir", required=True)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    serve(args.dataset, args.model, args.shared_dir, args.verbose)
