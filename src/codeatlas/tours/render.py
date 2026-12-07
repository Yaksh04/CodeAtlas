"""A tour as Markdown: readable in a terminal, an editor or on GitHub."""

from __future__ import annotations

from codeatlas.tours.model import Ref, Tour

_ARROWS = 30  # of the diagram, strongest first


def _cite(ref: Ref) -> str:
    end = "" if ref.start_line == ref.end_line else f"-{ref.end_line}"
    return f"[{ref.file_path}:{ref.start_line}{end}]"


def _files(count: int) -> str:
    return f"{count} file" if count == 1 else f"{count} files"


def diagram(tour: Tour) -> str:
    """The groups and who uses whom, as a Mermaid flowchart."""
    lines = ["flowchart LR"]
    for cluster in tour.clusters:
        name = cluster.name.replace('"', "'")
        lines.append(f'  c{cluster.id}["{name} ({_files(len(cluster.files))})"]')
    strongest = sorted(tour.links, key=lambda x: (-x.weight, x.source, x.target))[:_ARROWS]
    for link in sorted(strongest, key=lambda x: (x.source, x.target)):
        lines.append(f"  c{link.source} -->|{link.weight}| c{link.target}")
    return "\n".join(lines)


def to_markdown(tour: Tour) -> str:
    out = [
        f"# Tour of {tour.repository_id.replace('__', '/')}",
        "",
        f"Commit `{tour.commit[:12]}`. "
        + (
            f"Wording checked from {tour.model.split('|')[0]}."
            if tour.model
            else "Descriptions are taken from the code itself; no model was used."
        ),
        "",
        "## Architecture",
        "",
        "```mermaid",
        diagram(tour),
        "```",
        "",
    ]
    for cluster in tour.clusters:
        shown = ", ".join(f"`{f}`" for f in cluster.files[:6])
        if len(cluster.files) > 6:
            shown += f" and {len(cluster.files) - 6} more"
        out += [f"### {cluster.id}. {cluster.name}", "", cluster.summary, "", shown, ""]
    out += ["## Walkthroughs", ""]
    for walkthrough in tour.walkthroughs:
        out += [f"### {walkthrough.title}", "", f"Starts here because it is {walkthrough.why}."]
        if walkthrough.why.startswith(("handles", "runs")):
            out[-1] = f"Starts here: it {walkthrough.why}."
        out.append("")
        depth = {1: 0}
        for step in walkthrough.steps:
            if step.parent is not None:
                depth[step.number] = depth[step.parent] + 1
            indent = "   " * depth[step.number]
            called = f" (called at {_cite(step.call)})" if step.call else ""
            out.append(
                f"{indent}{step.number}. **`{step.name}`** {_cite(step.ref)}{called}: {step.text}"
            )
            # fenced and indented under its list item; four backticks, as code may hold three
            inside = indent + "   "
            out += ["", f"{inside}````python"]
            out += [f"{inside}{line}" for line in step.code.split("\n")]
            out += [f"{inside}````", ""]
        out.append("")
    out += ["## What to read in the first week", ""]
    for number, item in enumerate(tour.reading, start=1):
        names = ", ".join(f"`{d.name.rsplit('.', 1)[-1]}` {_cite(d.ref)}" for d in item.definitions)
        out.append(f"{number}. `{item.file_path}`: {item.why}. Start with {names}.")
    checks = tour.checks
    out += [
        "",
        "## Checks",
        "",
        f"{checks.steps_proposed - checks.steps_dropped} of {checks.steps_proposed} steps and "
        f"{checks.calls_proposed - checks.calls_dropped} of {checks.calls_proposed} call lines "
        "passed the citation check. The checks show that the lines exist and contain the name; "
        "they do not show that a description is right.",
    ]
    if checks.narration_offered:
        accepted = checks.narration_offered - checks.narration_rejected
        out.append(f"Model wording accepted: {accepted} of {checks.narration_offered} pieces.")
    out += [f"Note: {note}" for note in tour.notes]
    return "\n".join(out) + "\n"
