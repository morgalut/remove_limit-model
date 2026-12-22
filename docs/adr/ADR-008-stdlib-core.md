# ADR-008: Core is Python 3.12 standard library only
Status: Proposed (S00), pending owner approval
Context: Spec §07 lists Pydantic for core. This machine has no pydantic or pytest, and S00 forbids network installs.
Decision: Core uses dataclasses, sqlite3, json and argparse, plus a small in-repo JSON-Schema-subset validator. Tests use unittest. Configs are JSON (a subset of YAML 1.2).
Consequences: A zero-dependency core wheel and trivial offline install. Pydantic can be adopted later behind the same contracts if approved.
