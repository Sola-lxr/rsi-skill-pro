"""Hash the Python files used in a new experiment, independent of the run directory."""
import hashlib
from rsi_skill_pro import ROOT


def source_hashes(experiment):
    files = set((ROOT / "rsi_skill_pro").rglob("*.py"))
    files.update((ROOT / "experiments" / experiment).glob("*.py"))
    files.add(ROOT / "experiments/__init__.py")
    if experiment == "evaluation":
        files.add(ROOT / "data/mastermind/groups.csv")
    return {
        path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(files)
    }
