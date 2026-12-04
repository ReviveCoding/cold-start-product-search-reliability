import hashlib
import importlib.util
from pathlib import Path

import pytest

path = Path(__file__).resolve().parents[1] / ".github/dependency_review.py"
spec = importlib.util.spec_from_file_location("dependency_review", path)
reviewer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reviewer)
COMMIT = "a" * 40


def files(**contents):
    objects = {hashlib.sha256(v.encode()).hexdigest(): v for v in contents.values()}
    entries = {k: ("100644", hashlib.sha256(v.encode()).hexdigest()) for k, v in contents.items()}
    return reviewer.inventory(entries, objects.__getitem__)


def advisory(name="demo", ecosystem="pip", severity="high"):
    return {
        "ghsa_id": "GHSA-example",
        "severity": severity,
        "withdrawn_at": None,
        "vulnerabilities": [
            {"package": {"name": name, "ecosystem": ecosystem}, "vulnerable_version_range": "<2"}
        ],
    }


def set_service(monkeypatch, records, tags=None):
    def fetch(url):
        if url.startswith("https://pypi.org/pypi/"):
            return {"releases": {"1.0": [{}], "2.0": [{}]}}
        if "/advisories?" in url:
            return records
        if "/git/commits/" in url:
            return {"sha": COMMIT}
        if "/tags?" in url:
            return [{"name": tag, "commit": {"sha": COMMIT}} for tag in tags]
        pytest.fail(f"Unexpected endpoint: {url}")

    monkeypatch.setattr(reviewer, "fetch", fetch)


def test_source_only_and_removed_selections_need_no_service(monkeypatch):
    monkeypatch.setattr(reviewer, "fetch", lambda url: pytest.fail(url))
    old = files(**{"requirements.txt": "demo==1", "src/model.py": "old"})
    reviewer.review(old, files(**{"requirements.txt": "demo==1", "src/model.py": "new"}))
    reviewer.review(old, files())


@pytest.mark.parametrize(
    "severity,version,blocked",
    [("high", 1, True), ("critical", 1, True), ("medium", 1, False), ("high", 2, False)],
)
def test_threshold_and_changed_version(monkeypatch, severity, version, blocked):
    set_service(monkeypatch, [advisory(severity=severity)])
    selected = files(**{"requirements.txt": f"demo=={version}"})
    if blocked:
        with pytest.raises(reviewer.VulnerableSelection, match="GHSA-example"):
            reviewer.review(files(), selected)
    else:
        reviewer.review(files(), selected)


def test_project_constraint_removal_and_new_extra(monkeypatch):
    set_service(monkeypatch, [advisory()])
    root = {
        "pyproject.toml": '[project]\ndependencies = ["demo>=1"]',
        "constraints/validated.txt": "demo==2",
        "requirements.txt": "-c constraints/validated.txt\n-e .",
    }
    reviewer.review(files(), files(**root))
    with pytest.raises(reviewer.VulnerableSelection):
        reviewer.review(files(**root), files(**dict(root, **{"requirements.txt": "-e ."})))
    extra = "[project.optional-dependencies]\nother = [\"demo==1; sys_platform == 'darwin'\"]"
    with pytest.raises(reviewer.VulnerableSelection):
        reviewer.review(files(), files(**{"pyproject.toml": extra}))


def test_unavailable_service_and_unresolved_versions(monkeypatch):
    def offline(url):
        raise OSError("unavailable")

    head = files(**{"requirements.txt": "demo==1"})
    monkeypatch.setattr(reviewer, "fetch", offline)
    with pytest.raises(OSError, match="unavailable"):
        reviewer.review(files(), head)
    set_service(monkeypatch, [])
    with pytest.raises(ValueError, match="No published release"):
        reviewer.review(files(), files(**{"requirements.txt": "demo>2"}))


def test_included_file_and_unsupported_lock(monkeypatch):
    set_service(monkeypatch, [advisory()])
    with pytest.raises(reviewer.VulnerableSelection):
        reviewer.review(
            files(), files(**{"requirements.txt": "-r lists/common", "lists/common": "demo==1"})
        )
    with pytest.raises(ValueError, match="unsupported"):
        reviewer.review(files(), files(**{"subproject/uv.lock": "version = 1"}))


def test_action_release_checked_by_upstream_sha(monkeypatch):
    workflow = "jobs:\n  build:\n    steps:\n      - uses: example/tool@" + COMMIT + " # v9.9.9\n"
    new = files(**{".github/workflows/build.yml": workflow})
    set_service(monkeypatch, [advisory("example/tool", "actions")], ["v1.0.0"])
    with pytest.raises(reviewer.VulnerableSelection):
        reviewer.review(files(), new)
    set_service(monkeypatch, [advisory("example/tool", "actions")], ["v2.0.0"])
    reviewer.review(files(), new)
    set_service(monkeypatch, [advisory("example/tool", "actions")], [])
    with pytest.raises(ValueError, match="Cannot map"):
        reviewer.review(files(), new)


def test_block_mutable_composite_action():
    with pytest.raises(ValueError, match="immutable"):
        reviewer.review(
            files(), files(**{"nested/action.yml": "runs:\n  steps: [{uses: 'org/action@main'}]"})
        )
