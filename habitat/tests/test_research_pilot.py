from scripts.research_pilot import without_goal
from scripts.strategic_prompt_trial import candidate_prompt

from habitat.mind import system_prompt


def test_prompt_ablation_only_removes_shared_purpose(hab):
    from datetime import datetime, timezone

    original = system_prompt(hab, hab.agent("ash"), datetime.now(timezone.utc), None, "research-room")
    baseline = without_goal(original)
    assert "## Shared purpose" in original and "## Shared purpose" not in baseline
    assert "## Afterlife" in baseline and "## Working notes" in baseline
    assert "## Where you are" in baseline


def test_candidate_replaces_only_shared_purpose(hab):
    from datetime import datetime, timezone

    original = system_prompt(hab, hab.agent("ash"), datetime.now(timezone.utc), None, "research-room")
    mission = "## Shared purpose\n\nA new research question."
    trial = candidate_prompt(original, mission)
    assert trial.count("## Shared purpose") == 1
    assert "A new research question." in trial and "Build your own destiny" not in trial
    assert original.split("## Afterlife\n\n", 1)[1] == trial.split("## Afterlife\n\n", 1)[1]
