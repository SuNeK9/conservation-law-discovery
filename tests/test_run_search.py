import importlib.util
import json
import sys
from pathlib import Path

import pytest

from conslaw.simulate import simulate

SPEC = importlib.util.spec_from_file_location(
    "run_search", Path(__file__).resolve().parents[1] / "scripts" / "run_search.py"
)
run_search = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(run_search)


@pytest.mark.parametrize("old_inputs", [None, "x y vx vy mu", "x y vx vy mu r"])
def test_resume_distinguishes_input_configurations(tmp_path, monkeypatch, capsys, old_inputs):
    path = tmp_path / "runs.json"
    existing = {"dataset": "B", "noise": 0.01, "seed": 0}
    if old_inputs is not None:
        existing["inputs"] = old_inputs
    path.write_text(json.dumps([existing]))

    calls = []

    class Equations:
        def iterrows(self):
            yield 0, {"equation": "x * vy - y * vx", "complexity": 7, "loss": 0.1}

    def fake_pysr(X, orbit, seed, niterations, add_r=False):
        calls.append(add_r)
        return Equations()

    monkeypatch.setattr(run_search, "run_pysr", fake_pysr)
    monkeypatch.setattr(run_search, "make",
                        lambda dataset, noise, seed: simulate(5, 8, noise, seed))
    monkeypatch.setattr(run_search, "classify", lambda equation: "angular momentum")

    def run(add_r):
        args = ["run_search.py", "--datasets", "B", "--noise", "0.01",
                "--stability-seeds", "--out", str(path)]
        monkeypatch.setattr(sys, "argv", args + (["--add-r"] if add_r else []))
        run_search.main()
        return capsys.readouterr().out

    existing_has_r = old_inputs == "x y vx vy mu r"
    before = path.read_bytes()
    output = run(existing_has_r)
    assert calls == []
    assert path.read_bytes() == before

    run(not existing_has_r)
    assert calls == [not existing_has_r]
    saved = json.loads(path.read_text())
    assert len(saved) == 2
    assert saved[0] == existing
    assert saved[1]["inputs"] == ("x y vx vy mu" if existing_has_r else "x y vx vy mu r")
    assert "skip" in output.lower()
    assert "B" in output and "noise=0.01" in output and "seed=0" in output

    before = path.read_bytes()
    for add_r in (False, True):
        assert "skip" in run(add_r).lower()
    assert calls == [not existing_has_r]
    assert path.read_bytes() == before
