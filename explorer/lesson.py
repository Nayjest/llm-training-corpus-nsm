"""A throw-away scenario pack using the same loader and validator as the CLI."""

from __future__ import annotations

import random
import re
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path

from nsm import validate
from nsm.core import plan, yamlio
from nsm.core.story import Library, Scenario, generate

STARTERS = ("hide_find", "fear", "give_eat")


def starter(name: str) -> str:
    if name not in STARTERS:
        raise ValueError("Choose one of the listed starter scenarios.")
    source = (plan.PACKS / "base.yaml").read_text(encoding="utf-8")
    record = next(part for part in source.split("\n\n") if f"- scenario: {name}\n" in part)
    return record[record.index("- scenario:"):].replace(f"scenario: {name}", f"scenario: my_{name}", 1)


def draft(source: str, library: Library) -> tuple[Library, Scenario]:
    records = yamlio.loads(source)
    if len(records) != 1 or not isinstance(records[0], dict) or "scenario" not in records[0]:
        raise ValueError("Write exactly one record starting with “- scenario: my_story”.")
    record = records[0]
    name = record["scenario"]
    if not isinstance(name, str) or not re.fullmatch("[a-z][a-z0-9_]{0,62}", name):
        raise ValueError("Use a lowercase scenario name with letters, digits and underscores.")
    if name in library.scenarios:
        raise ValueError(f"{name} already exists. Give your copy a new name.")
    if any(key in record for key in ("goal", "after", "genders")):
        raise ValueError("This lesson covers standalone steps. Leave goal, after and genders for the full pack.")
    if not record.get("steps") or len(record["steps"]) > 16 or len(record.get("vary", [])) > 5:
        raise ValueError("Use 1–16 steps and at most five optional branches.")
    # plan.problems expects a directory. Only temporary copies are written.
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        for path in plan.PACKS.glob("*.yaml"):
            shutil.copyfile(path, root / path.name)
        (root / "lesson.yaml").write_text(source, encoding="utf-8")
        errors = plan.problems(root)
    if errors:
        raise ValueError("\n".join(errors))
    scenario = Scenario.of(dict(record, pack="lesson"))
    people, things = set(scenario.people), set(scenario.things)
    if len(people) != len(scenario.people) or people & things:
        raise ValueError("Each person and thing needs a distinct key.")
    for step in scenario.steps:
        action = library.actions[step["action"]]
        for role, expected in action.roles.items():
            if step[role] not in people | things:
                raise ValueError(f"{action.id}: {role} refers to undeclared {step[role]}.")
            if expected == "person" and step[role] not in people:
                raise ValueError(f"{action.id}: {role} must be a person.")
    return replace(library, scenarios={**library.scenarios, name: scenario}), scenario


def try_story(source: str, seed: int, library: Library, language) -> dict:
    try:
        temporary, scenario = draft(source, library)
        if not language.supports(scenario, temporary.actions):
            raise ValueError(f"The selected language ({language.code}) cannot render these steps.")
        findings = validate.check(language, temporary, scenario.id, seed)
        scene = generate(temporary, random.Random(seed), scenario.id)
        text = language.render(scene, rng=random.Random(seed))
        if not any(p.action for p in scene.props):
            findings.append("No action fired. Check the starting facts and action requirements.")
        return dict(findings=findings, scene=scene, text=text, name=scenario.id)
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, AssertionError,
            RuntimeError, OverflowError, StopIteration, ZeroDivisionError) as exc:
        return dict(findings=[str(exc) or "Check the keys, roles and facts in the draft."])
