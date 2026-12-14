"""Release workflow Docker tag rules: stable and experimental must not collide.

`.github/workflows/release.yml` pushes every tag that docker/metadata-action
generates. When an unanchored ``v(...)`` rule also matched ``exp-vX.Y.Z`` and
both channels emitted the bare version, an experimental build could overwrite
the numbered stable image ``:X.Y.Z``.

These tests parse the workflow and evaluate its tag rules for a stable and an
experimental ref without running any release. The evaluator models the parts
of metadata-action that the workflow uses: ``type=match`` (JS ``RegExp.exec``
on the tag name, which behaves like ``re.search`` for these patterns),
``type=raw``, and the ``group``, ``prefix``, ``suffix`` and ``enable``
attributes, plus the ``flavor: latest`` switch.
"""

from __future__ import annotations

import fnmatch
import re
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "release.yml"

STABLE_REF = "refs/tags/v2.3.4"
EXPERIMENTAL_REF = "refs/tags/exp-v2.3.4"


def _workflow():
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def _steps():
    return _workflow()["jobs"]["release"]["steps"]


def _step(predicate):
    matches = [step for step in _steps() if predicate(step)]
    assert len(matches) == 1, matches
    return matches[0]


def _metadata_step():
    return _step(lambda s: str(s.get("uses", "")).startswith("docker/metadata-action@"))


def _is_stable(ref: str) -> bool:
    """Evaluate the "Detect release channel" step's `[[ ref == refs/tags/<glob> ]]`."""
    run = _step(lambda s: s.get("id") == "channel")["run"]
    m = re.search(r'"\$\{\{ github\.ref \}\}" == (\S+) \]\]', run)
    assert m, "channel detection condition not found"
    return fnmatch.fnmatchcase(ref, m.group(1))


def _split_attrs(line: str) -> dict:
    attrs = {}
    for part in line.split(","):
        key, _, value = part.partition("=")
        attrs[key.strip()] = value.strip()
    return attrs


def _eval_enable(expr: str, is_stable: bool) -> bool:
    if not expr:
        return True
    m = re.fullmatch(
        r"\$\{\{\s*steps\.channel\.outputs\.is_stable\s*==\s*'(true|false)'\s*\}\}", expr
    )
    assert m, f"unsupported enable expression: {expr!r}"
    return (m.group(1) == "true") == is_stable


def _flavor_latest(step) -> str:
    flavor = step["with"].get("flavor") or ""
    for line in str(flavor).splitlines():
        key, _, value = line.strip().partition("=")
        if key == "latest":
            return value.strip()
    return "auto"


def generated_tags(ref: str) -> set[str]:
    """Return the image tags the metadata step would generate for ``ref``."""
    step = _metadata_step()
    tag_name = ref[len("refs/tags/"):]
    is_stable = _is_stable(ref)
    out = set()
    for raw_line in str(step["with"]["tags"]).splitlines():
        line = raw_line.strip()
        if not line:
            continue
        attrs = _split_attrs(line)
        if not _eval_enable(attrs.get("enable", ""), is_stable):
            continue
        kind = attrs["type"]
        if kind == "match":
            m = re.search(attrs["pattern"], tag_name)
            if not m:
                continue
            value = m.group(int(attrs.get("group", "0")))
        elif kind == "raw":
            value = attrs["value"]
        else:
            raise AssertionError(f"unmodelled tag type: {kind}")
        out.add(f"{attrs.get('prefix', '')}{value}{attrs.get('suffix', '')}")
    return out


def test_latest_flavor_is_disabled():
    """latest=auto would let metadata-action add `latest` by itself; only the
    explicit, channel-gated raw rule may produce it (the evaluator above
    relies on this)."""
    assert _flavor_latest(_metadata_step()) == "false"


def test_workflow_triggers_on_both_release_channels():
    wf = _workflow()
    on = wf.get("on", wf.get(True))  # PyYAML reads a bare `on:` key as True
    tags = on["push"]["tags"]
    assert "v*" in tags and "exp-v*" in tags
    assert _is_stable(STABLE_REF) is True
    assert _is_stable(EXPERIMENTAL_REF) is False


def test_stable_and_experimental_tag_sets_are_disjoint():
    stable = generated_tags(STABLE_REF)
    experimental = generated_tags(EXPERIMENTAL_REF)
    assert stable & experimental == set()


def test_stable_release_tags():
    assert generated_tags(STABLE_REF) == {"2.3.4", "latest"}
    assert generated_tags("refs/tags/v1.5") == {"1.5", "latest"}


def test_experimental_release_tags_keep_exp_prefix():
    assert generated_tags(EXPERIMENTAL_REF) == {"exp-2.3.4", "experimental"}
    assert generated_tags("refs/tags/exp-v0.52.264") == {"exp-0.52.264", "experimental"}


def test_version_patterns_are_anchored():
    """A suffixed or prefixed ref must not leak a bare numbered tag."""
    assert "2.3.4" not in generated_tags("refs/tags/v2.3.4-rc1")
    assert "2.3.4" not in generated_tags("refs/tags/exp-v2.3.4")
