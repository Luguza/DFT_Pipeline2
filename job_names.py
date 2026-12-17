"""Job names of the exchange flows: atomate2's name, then the material's formula.

A static is named e.g. "static 2/6 (round 1) (MnO)", so the Slurm queue shows the
material. Flows submitted before 2026-12-17 lack the formula.
"""

from __future__ import annotations

from jobflow import Flow


def name_jobs_by_formula(flow: Flow, formula: str) -> None:
    """Append ` (formula)` to the name of every job of `flow`, also of those it creates later."""
    for step in flow.jobs:
        step.append_name(f" ({formula})")


def is_job(job_name: str, name: str) -> bool:
    """Return whether `job_name` is the job `name`, with or without the formula."""
    return job_name == name or job_name.startswith(f"{name} (")


def job_index(job_names: list[str], name: str) -> int:
    """Return the index of the job `name` in `job_names`; raise ValueError if absent."""
    for index, job_name in enumerate(job_names):
        if is_job(job_name, name):
            return index
    raise ValueError(f"no job named {name!r}")
