import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_search  # noqa: E402


@pytest.mark.parametrize("dataset", ["a", "b", "C", "", "AB"])
def test_make_rejects_unknown_dataset(dataset):
    with pytest.raises(ValueError, match="unknown dataset"):
        run_search.make(dataset, 0.0, 0)


def test_make_dispatches_known_datasets(monkeypatch):
    monkeypatch.setattr(run_search, "simulate", lambda n, samples, noise, seed: ("A", n, samples, noise, seed))
    monkeypatch.setattr(run_search, "fixed_L_orbits", lambda noise, seed: ("B", noise, seed))

    assert run_search.make("A", 0.01, 3) == ("A", run_search.N_ORBITS, run_search.SAMPLES, 0.01, 3)
    assert run_search.make("B", 0.01, 3) == ("B", 0.01, 3)
