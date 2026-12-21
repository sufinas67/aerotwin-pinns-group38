"""
Pull Request & Cross-Branch Integration Summary Generator
AeroTwin: PINNs (Group 38) — Final Stretch to Dec 24
Author: Sufia Nasreen (Team Lead, intern-sufia)
"""

import json
from pathlib import Path

from module_interfaces import MODULE_CONTRACTS
from release_checklist import build_release_report


def render_markdown_summary(repo_root: str = ".") -> str:
    """Render a concise PR integration table for main branch review."""
    report = build_release_report(repo_root=repo_root)
    lines = [
        "# AeroTwin: PINNs — Integration Summary",
        f"- Lead branch: `{report['lead_branch']}`",
        f"- Target completion: `{report['target_date']}`",
        f"- Core scripts complete: `{report['all_core_scripts_present']}`",
        f"- Benchmark summary present: `{report['benchmark_summary_present']}`",
        "",
        "| Module | Directory | Branch Prefix | Validation Metric | Status |",
        "| --- | --- | --- | --- | --- |",
    ]

    for item in report["modules"]:
        lines.append(
            f"| {item['module']} | `{item['directory']}` | `{item['branch_pattern']}` "
            f"| `{item['metric']}` | `{item['status']}` |"
        )

    return "\n".join(lines) + "\n"


def save_pr_summary(output_path: str = "outputs/burgers/pr_summary.md") -> str:
    """Write the Markdown summary to disk and return its path."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    content = render_markdown_summary(".")
    out.write_text(content, encoding="utf-8")
    return str(out)


if __name__ == "__main__":
    md = render_markdown_summary(".")
    saved = save_pr_summary()
    print(md)
    print(json.dumps({"contracts_count": len(MODULE_CONTRACTS), "saved_to": saved}, indent=2))
