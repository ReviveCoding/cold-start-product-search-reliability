"""Compare dependency declarations in two Git trees without installing project code."""

import argparse
import functools
import json
import os
import posixpath
import re
import shlex
import subprocess
import tomllib
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import PurePosixPath

import yaml
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version


def git(*args):
    return subprocess.check_output(["git", *args])


def tree(ref):
    if not re.fullmatch(r"[0-9a-f]{40}", ref):
        raise ValueError("Expected a full Git commit ID")
    entries = {}
    for entry in git("ls-tree", "-rz", ref).split(b"\0"):
        if entry:
            metadata, path = entry.split(b"\t", 1)
            mode, _, oid = metadata.decode().split()
            entries[path.decode()] = mode, oid
    return entries


def kind(path):
    p = PurePosixPath(path)
    n = p.name.lower()
    if n in {"action.yml", "action.yaml"} or (
        path.startswith(".github/workflows/") and p.suffix.lower() in {".yml", ".yaml"}
    ):
        return "actions"
    if n == "pyproject.toml":
        return "project"
    if p.suffix.lower() in {".in", ".txt", ".pip"} and (
        "requirements" in n
        or "constraints" in n
        or {"requirements", "constraints"}.intersection(p.parts[:-1])
    ):
        return "requirements"
    if n in {
        "setup.py",
        "setup.cfg",
        "pipfile",
        "environment.yml",
        "environment.yaml",
        "pylock.toml",
        "package.json",
        "package-lock.json",
        "yarn.lock",
        "go.mod",
        "go.sum",
        "cargo.toml",
        "gemfile",
        "pom.xml",
        "composer.json",
    } or (n.endswith((".lock", ".lockb")) or (n.startswith("pylock.") and n.endswith(".toml"))):
        return "unsupported"
    return None


def inventory(entries, read):
    packages = set()
    actions = set()
    opaque = set()
    includes = set()
    visited = set()
    validated = defaultdict(set)

    def declare(path, group, value):
        dep = Requirement(value)
        if dep.url:
            opaque.add((path, group, value))
            return
        name = canonicalize_name(dep.name)
        marker = str(dep.marker or "")
        spec = str(dep.specifier)
        packages.add((path, group, name, marker, tuple(sorted(dep.extras)), spec))
        if path == "constraints/validated.txt":
            validated[name, marker].add(spec)

    def collect(path, category):
        if path in visited:
            return
        visited.add(path)
        mode, oid = entries[path]
        if category == "unsupported" or mode not in {"100644", "100755"}:
            opaque.add((path, category, oid))
            return
        content = read(oid)
        if category == "project":
            doc = tomllib.loads(content)
            project = doc.get("project", {})
            groups = {
                "runtime": project.get("dependencies", []),
                "build": doc.get("build-system", {}).get("requires", []),
            }
            groups.update(
                {"extra:" + k: v for k, v in project.get("optional-dependencies", {}).items()}
            )
            groups.update({"group:" + k: v for k, v in doc.get("dependency-groups", {}).items()})
            for group, deps in groups.items():
                for value in deps:
                    if isinstance(value, str):
                        declare(path, group, value)
                    else:
                        opaque.add((path, group, json.dumps(value, sort_keys=True)))
            for key in ("poetry", "uv", "pdm", "hatch"):
                if key in doc.get("tool", {}):
                    opaque.add(
                        (path, key, json.dumps(doc["tool"][key], sort_keys=True, default=str))
                    )
            for field in set(project.get("dynamic", [])) & {
                "dependencies",
                "optional-dependencies",
            }:
                opaque.add((path, "dynamic", field))
        elif category == "requirements":
            for line in content.replace("\\\r\n", "").replace("\\\n", "").splitlines():
                line = re.sub(r"(^|\s+)#.*$", "", line).strip()
                if not line or line in {"-e .", "--editable .", "."}:
                    continue
                include = re.fullmatch(
                    r"(?:-[cr]\s*|--(?:constraint|requirement)(?:=|\s+))(.+)", line
                )
                if include:
                    args = shlex.split(include[1])
                    if len(args) != 1:
                        raise ValueError(f"Invalid include in {path}")
                    target = posixpath.normpath(posixpath.join(posixpath.dirname(path), args[0]))
                    if target not in entries or target.startswith(("/", "../")):
                        raise ValueError(f"Missing or external requirements include in {path}")
                    includes.add((path, line, target))
                    collect(target, "requirements")
                elif line.startswith("-"):
                    opaque.add((path, "pip option", line))
                else:
                    # Hashes verify downloaded bytes; the pinned version remains the audit input.
                    declare(path, "pip", re.sub(r"\s+--hash=[\w]+:[0-9a-fA-F]+", "", line))
        elif category == "actions":
            doc = yaml.safe_load(content)
            if not isinstance(doc, dict):
                raise ValueError(f"Invalid Actions YAML in {path}")
            jobs = doc.get("jobs", {})
            blocks = [*jobs.values(), doc.get("runs", {})]
            for block in blocks:
                for item in [block, *block.get("steps", [])]:
                    if "uses" in item:
                        ref = item["uses"]
                        if not isinstance(ref, str):
                            raise ValueError(f"Invalid action reference in {path}")
                        if ref.startswith("./"):
                            local = posixpath.normpath(ref)
                            targets = {local, local + "/action.yml", local + "/action.yaml"}
                            if not targets.intersection(entries) or local.startswith("../"):
                                opaque.add((path, "unresolved local action", ref))
                        else:
                            actions.add((path, ref))

    for path in entries:
        if category := kind(path):
            collect(path, category)
    effective = set()
    for path, group, name, marker, extras, spec in packages:
        # The repository's install and CI entry points apply this file to the root project.
        if path == "pyproject.toml" and any(
            source == "requirements.txt" and target == "constraints/validated.txt"
            for source, _, target in includes
        ):
            spec = str(
                SpecifierSet(",".join([spec, *validated[name, ""], *validated[name, marker]]))
            )
        effective.add((path, group, name, marker, extras, spec))
    return effective, actions, opaque, includes


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError(f"Unexpected redirect from {req.host}")


@functools.cache
def fetch(url):
    headers = {"User-Agent": "dependency-review", "Accept": "application/json"}
    if url.startswith("https://api.github.com/") and os.environ.get("GH_TOKEN"):
        headers["Authorization"] = "Bearer " + os.environ["GH_TOKEN"]
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.build_opener(NoRedirect).open(request, timeout=30) as response:
        return json.load(response)


def pages(path, query):
    for page in range(1, 101):
        params = urllib.parse.urlencode(dict(query, per_page=100, page=page))
        rows = fetch(f"https://api.github.com/{path}?{params}")
        if not isinstance(rows, list):
            raise TypeError(f"Unexpected response for {path}")
        yield from rows
        if len(rows) < 100:
            return
    raise ValueError(f"Pagination limit reached for {path}")


def advisories(ecosystem, name):
    for row in pages("advisories", {"type": "reviewed", "ecosystem": ecosystem, "affects": name}):
        severity = row["severity"]
        if severity not in {"unknown", "low", "medium", "high", "critical"}:
            raise ValueError(f"Unknown severity in {row['ghsa_id']}")
        if row["withdrawn_at"] or severity not in {"high", "critical"}:
            continue
        matches = [
            v
            for v in row["vulnerabilities"]
            if v["package"]["ecosystem"] == ecosystem
            and canonicalize_name(v["package"]["name"]) == canonicalize_name(name)
        ]
        if not matches:
            raise ValueError(f"No matching package range in {row['ghsa_id']}")
        for vuln in matches:
            value = vuln["vulnerable_version_range"]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Missing version range in {row['ghsa_id']}")
            yield row["ghsa_id"], SpecifierSet(value if value != "*" else "")


def python_versions(name, spec):
    requirement = SpecifierSet(spec)
    data = fetch("https://pypi.org/pypi/" + urllib.parse.quote(name, safe="") + "/json")
    releases = data["releases"]
    if not isinstance(releases, dict) or not releases:
        raise ValueError(f"No published releases for {name}")
    versions = []
    for value, files in releases.items():
        try:
            version = Version(value)
        except InvalidVersion:
            continue  # pip also ignores non-PEP-440 release versions.
        if files and requirement.contains(version, prereleases=True):
            versions.append(version)
    if not versions:
        raise ValueError(f"No published release matching {name} {spec}")
    return versions


def action_versions(name, commit):
    versions = set()
    for tag in pages("repos/" + name + "/tags", {}):
        if tag["commit"]["sha"] == commit and re.fullmatch(
            r"v?\d+\.\d+\.\d+(?:[-+][\w.-]+)?", tag["name"]
        ):
            versions.add(Version(tag["name"]))
    if not versions:
        raise ValueError(
            f"Cannot map {name}@{commit} to an upstream release for advisory comparison"
        )
    return versions


class VulnerableSelection(ValueError):
    pass


def review(before, after):
    old_pip, old_actions, old_opaque, old_includes = before
    new_pip, new_actions, new_opaque, new_includes = after
    for path, kind_, _ in sorted(old_opaque ^ new_opaque):
        raise ValueError(f"Changed unsupported dependency input in {path} ({kind_})")
    changed = new_pip - old_pip
    if old_includes != new_includes:
        # Include changes can remove constraints, even if the referenced file still exists.
        changed = new_pip
    checks = {("pip", name, spec) for _, _, name, _, _, spec in changed}
    for _, action in new_actions - old_actions:
        m = re.fullmatch(r"([\w.-]+/[\w.-]+)(?:/[\w./-]+)?@([0-9a-f]{40})", action)
        if not m:
            raise ValueError(f"Changed remote action requires an immutable Git commit: {action}")
        checks.add(("actions", m[1].lower(), m[2]))
    blocked = []
    for ecosystem, name, ref in sorted(checks):
        if ecosystem == "pip":
            versions = python_versions(name, ref)
        else:
            remote = fetch(f"https://api.github.com/repos/{name}/git/commits/{ref}")
            if remote["sha"] != ref:
                raise ValueError(f"Cannot verify upstream commit for {name}@{ref}")
        records = list(advisories(ecosystem, name))
        if records and ecosystem == "actions":
            versions = action_versions(name, ref)
        for ghsa, affected in records:
            if any(affected.contains(v, prereleases=True) for v in versions):
                blocked.append(f"{ecosystem} {name} {ref or '(any version)'}: {ghsa}")
    if blocked:
        raise VulnerableSelection("High or critical advisory: " + "; ".join(blocked))
    print(f"Dependency review passed ({len(checks)} changed package or action selections).")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--check-service", action="store_true", help="Check published PyYAML advisory fixtures"
    )
    cli.add_argument("base", nargs="?")
    cli.add_argument("head", nargs="?")
    args = cli.parse_args()
    if args.check_service:
        empty = inventory({}, None)

        def from_pin(pin):
            return inventory(
                {"requirements.txt": ("100644", "fixture")}, lambda _: "PyYAML==" + pin
            )

        try:
            review(empty, from_pin("5.3.1"))
        except VulnerableSelection as error:
            if "GHSA-8q59-q68h-6hv4" not in str(error):
                raise
            print("Confirmed rejection of PyYAML 5.3.1 under GHSA-8q59-q68h-6hv4.")
        else:
            raise ValueError("Published critical PyYAML advisory was not detected")
        review(empty, from_pin("6.0.3"))
        return
    if not args.base or not args.head:
        cli.error("base and head must both be supplied")
    read = functools.cache(lambda oid: git("cat-file", "blob", oid).decode())
    review(inventory(tree(args.base), read), inventory(tree(args.head), read))


if __name__ == "__main__":
    main()
