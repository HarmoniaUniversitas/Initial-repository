#!/usr/bin/env python3
"""Generate a dated AMDP evidence-maintenance report."""

from __future__ import annotations

import datetime as dt
import json
import pathlib
import urllib.parse
import urllib.request

OWNER = "HarmoniaUniversitas"
REPO = "Initial-repository"
ARXIV_IDS = ("2610.21128", "2610.21214")
OSF_REGISTRATION = "2epjn"


def http_json(url: str, timeout: int = 20):
    request = urllib.request.Request(
        url,
        headers={"Accept": "application/json", "User-Agent": "Harmonia-AMDP-Maintenance/1.0"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def http_status(url: str, timeout: int = 20):
    request = urllib.request.Request(url, headers={"User-Agent": "Harmonia-AMDP-Maintenance/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status
    except Exception as error:
        return f"ERROR: {type(error).__name__}: {error}"


def github_api(path: str):
    return http_json(f"https://api.github.com/repos/{OWNER}/{REPO}/{path}")


def compact_commit(commit: dict) -> str:
    sha = commit["sha"][:12]
    message = commit["commit"]["message"].splitlines()[0]
    date = commit["commit"]["committer"]["date"]
    url = commit["html_url"]
    return f"- [`{sha}`]({url}) {message} — {date}"


def main() -> None:
    today = dt.datetime.now(dt.timezone.utc).date()
    issues = github_api("issues?state=open&per_page=100")
    commits = github_api("commits?per_page=20")

    osf_status = http_status(f"https://api.osf.io/v2/registrations/{OSF_REGISTRATION}/")
    arxiv_status = {
        arxiv_id: http_status(
            f"https://export.arxiv.org/api/query?id_list={urllib.parse.quote(arxiv_id)}"
        )
        for arxiv_id in ARXIV_IDS
    }

    issue_lines = [
        f"- [#{issue['number']}]({issue['html_url']}) {issue['title']} — {issue['state']}"
        for issue in issues
        if "pull_request" not in issue
    ]

    lines = [
        f"# AMDP Morning Evidence Brief — {today.isoformat()}",
        "",
        "**Classification:** Automated evidence inventory. This is not a claim of execution, success, or validity.",
        "",
        "## Live GitHub inventory",
        "",
        f"Repository: https://github.com/{OWNER}/{REPO}",
        "",
        "### Open issues",
        "",
        *(issue_lines or ["- No open issues returned."]),
        "",
        "### Recent commits",
        "",
        *(compact_commit(commit) for commit in commits[:10]),
        "",
        "## Institutional evidence state",
        "",
        "- **HU-PR-01:** Pre-registration/scaffold exists; execution remains pending until task IDs, solver, perturbation schedule, run hashes, and independent disposition are complete.",
        "- **HU-PR-02:** Repository-cited draft only; no confirmatory registration or execution result was established by this report.",
        "- **HU-PR-03:** Repository-cited draft only; no confirmatory registration or execution result was established by this report.",
        "- **HU-FALS-004:** Repository issue remains an inconclusive simulation result, not empirical support.",
        "- **HU-2026-14:** Repository issue remains a post-hoc proposal, not validated evidence.",
        "",
        "## External provenance probes",
        "",
        f"- OSF registration `{OSF_REGISTRATION}`: HTTP status `{osf_status}` — https://osf.io/{OSF_REGISTRATION}/",
        *(
            f"- arXiv `{arxiv_id}`: HTTP status `{status}` — https://arxiv.org/abs/{arxiv_id}"
            for arxiv_id, status in arxiv_status.items()
        ),
        "",
        "## Register discipline",
        "",
        "- `E` requires independently established empirical evidence.",
        "- `M` denotes a mathematical or computational model, not evidence.",
        "- `H` denotes a falsifiable hypothesis or preregistered claim.",
        "- `S` denotes speculation or a simulation artifact.",
        "- `G` denotes a recorded governance rule or action.",
        "",
        "## Required human review",
        "",
        "- Confirm the OSF registration and material contents directly.",
        "- Verify whether each draft is deposited, amended, or only branch-local.",
        "- Reconcile the HU-PR-01 task manifest and perturbation structure.",
        "- Do not promote implementation or issue text to `E` without a run receipt and independent disposition.",
        "",
        "---",
        "",
        "Generated automatically by `.github/workflows/amdp-morning-brief.yml`.",
        "No historical brief is authoritative until reviewed and linked to source snapshots.",
        "",
    ]

    report_dir = pathlib.Path("reports/amdp")
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / f"{today.isoformat()}.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
