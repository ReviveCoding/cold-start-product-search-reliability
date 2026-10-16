# Private-repository dependency audit boundary

The repository is private. GitHub's dependency-review-action requires a supported
GitHub Code Security entitlement for private repositories, and has returned an
unsupported-repository error in the linked Actions environment.

The workflow named `dependency-review` now checks the validated runtime and
development dependency set in a fresh Ubuntu Python 3.11 environment. It fails
on unresolved dependency conflicts, known vulnerabilities detected by PyPA
`pip-audit`, or incomplete audit responses when strict audit mode is active.

For transitive coverage, the workflow audits a pinned snapshot of installed
third-party distributions generated with `pip freeze --exclude-editable`.
The local editable project's own source is excluded from this *package*
vulnerability audit, but remains covered by separate lint, tests, contracts,
and build checks. The package auditor itself is installed at a pinned version.

## Limitations

- This is a known-vulnerability scan of installed Python package versions.
- It does not implement the GitHub PR base/head dependency delta API.
- It does not establish license compliance or detect malicious source code.
- The Unix runner environment is audited; Windows and release-container
  environments need their own SBOM/scan evidence when those differ.
- Never reduce the model release gates or turn audit errors into success
  to obtain a green pull-request status.

The original workflow's unsupported-repository error is retained in PR #21
Actions logs. Re-enable GitHub's native dependency review only after the
private-repository security entitlement and API access are verified, and
do so in a separate reviewed change.
