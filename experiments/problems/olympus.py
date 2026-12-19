"""
Olympus photodegradation benchmarks (Sec. 5.2): mixtures of 4 ingredients (Delta^3), datasets photo_pce10 and
photo_wf3, NeuralNet emulator. The emulator runs in a separate Python 3.8 environment (experiments/olympus_env)
started as a subprocess; points are exchanged through JSON files. The BO minimizes the photodegradation.
"""

import json
import os
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

from alphagabo import Simplex
from problems import Problem

EVALUATOR = Path(__file__).resolve().parents[1] / "olympus_env" / "evaluator.py"


class OlympusProblem(Problem):
    domain = [Simplex(4)]
    maximize = False

    def __init__(self, dataset="photo_pce10", model="NeuralNet", python=None, timeout=180.0, verbose=False):
        """
        :param python: Python interpreter of the Olympus environment (default: $OLYMPUS_PYTHON, then
            experiments/olympus_env/.venv/bin/python)
        """
        self.name = f"olympus_{dataset}"
        python = python or os.environ.get("OLYMPUS_PYTHON") or str(EVALUATOR.parent / ".venv" / "bin" / "python")
        if not Path(python).exists():
            raise FileNotFoundError(f"Olympus interpreter not found: {python}. See the README (Olympus section).")
        self.timeout = timeout
        self.shared_dir = Path(tempfile.mkdtemp(prefix="olympus_"))
        (self.shared_dir / "input").mkdir()
        (self.shared_dir / "output").mkdir()
        cmd = [python, str(EVALUATOR), "--dataset", dataset, "--model", model, "--shared-dir", str(self.shared_dir)]
        if verbose:
            cmd.append("--verbose")
        self.process = subprocess.Popen(cmd, stdout=None if verbose else subprocess.DEVNULL,
                                        stderr=None if verbose else subprocess.DEVNULL)

    def __call__(self, z):
        eval_id = uuid.uuid4().hex
        tmp = self.shared_dir / "input" / f"{eval_id}.tmp"
        tmp.write_text(json.dumps({"x": [float(v) for v in z]}))
        tmp.rename(self.shared_dir / "input" / f"{eval_id}.json")

        output = self.shared_dir / "output" / f"{eval_id}_result.json"
        start = time.time()
        while not output.exists():
            if self.process.poll() is not None:
                raise RuntimeError("The Olympus evaluator stopped. Run it with verbose: true to see its output.")
            if time.time() - start > self.timeout:
                raise TimeoutError(f"No answer from the Olympus evaluator after {self.timeout} s.")
            time.sleep(0.05)
        result = json.loads(output.read_text())
        output.unlink()
        if "error" in result:
            raise RuntimeError(f"Olympus evaluation failed: {result['error']}")
        return float(result["y"])

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
        shutil.rmtree(self.shared_dir, ignore_errors=True)
