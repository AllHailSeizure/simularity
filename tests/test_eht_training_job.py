from pathlib import Path
from scripts.run_eht_training_job import EXPERIMENTS, command_plan
import pytest


def test_all_research_jobs_are_train_only_and_bounded():
    revision = "a" * 40
    for experiment in EXPERIMENTS:
        commands = command_plan(experiment, Path("scratch"), revision, 4)
        for command in commands:
            assert not any(word in command for word in ("heldout", "external", "validation"))
            assert "scratch" in command[command.index("--directory") + 1]
        if experiment.startswith(("riaf-", "MAD-", "SANE-")):
            assert [c[c.index("--stage") + 1] for c in commands] == ["coarse", "refine", "refine"]
            assert [c[c.index("--size") + 1] for c in commands] == ["64", "128", "128"]
            assert all(c[c.index("--model-revision") + 1] == revision for c in commands)
            assert "--free-gains" not in commands[1] and "--free-gains" in commands[2]
    with pytest.raises(ValueError):
        command_plan("heldout", Path("scratch"), revision, 4)
    with pytest.raises(ValueError):
        command_plan("geometry", Path("scratch"), revision, 0)
