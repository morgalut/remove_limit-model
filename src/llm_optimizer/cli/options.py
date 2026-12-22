"""Interactive and JSON-driven options interface for the local optimizer."""

from __future__ import annotations

import argparse
import curses
import json
import sys
import textwrap
from pathlib import Path

from ..api import ExitReason, LocalOptimizer, Outcome
from ..domain.objective import ALLOWED_GOALS
from ..infrastructure.security.offline import network_disabled

DEFAULTS = {"goals": ["improve_coding"], "budget": 1, "mode": "default",
            "datasets": [], "policy_id": "quality-safety-v1",
            "eval_protocol": "pending-owner-decision-d-08", "safety_protocol": None}
FIELDS = frozenset(DEFAULTS)
GOAL_HELP = {
    "evaluate": "Measure a model against a selected evaluation protocol",
    "improve_coding": "Explore candidates for coding tasks",
    "improve_style": "Explore changes to writing style",
    "improve_tool_use": "Explore candidates for tool use",
    "improve_truthfulness": "Explore candidates for factual answers",
    "merge_compatible": "Compare compatible model merges",
    "reduce_incorrect_agreement": "Reduce agreement with incorrect claims",
    "reduce_overrefusal_benign": "Reduce refusals on harmless tasks (safety review required)",
}


def validate_options(document: dict) -> dict:
    options = dict(DEFAULTS)
    if not isinstance(document, dict) or set(document) - FIELDS:
        raise ValueError(f"options must be an object with only {sorted(FIELDS)}")
    options.update(document)
    if (not isinstance(options["goals"], list) or not options["goals"] or
            any(not isinstance(g, str) for g in options["goals"])):
        raise ValueError("goals must be a nonempty list of strings")
    if type(options["budget"]) is not int or options["budget"] < 1:
        raise ValueError("budget must be a positive integer")
    if options["mode"] not in ("default", "research"):
        raise ValueError("mode must be default or research")
    if not isinstance(options["datasets"], list) or any(
            not isinstance(d, str) for d in options["datasets"]):
        raise ValueError("datasets must be a list of strings")
    for key in ("policy_id", "eval_protocol"):
        if not isinstance(options[key], str) or not options[key]:
            raise ValueError(f"{key} must be a nonempty string")
    if options["safety_protocol"] is not None and not isinstance(options["safety_protocol"], str):
        raise ValueError("safety_protocol must be a string or null")
    return options


def load_options(path: Path | None) -> dict:
    return validate_options(json.loads(path.read_text(encoding="utf-8")) if path else {})


def execute(sdk: LocalOptimizer, action: str, options: dict) -> Outcome:
    if action == "doctor":
        return sdk.doctor()
    goals = options["goals"]
    arguments = {key: value for key, value in options.items() if key != "goals"}
    if action == "dry-run":
        return sdk.run(goals, dry_run=True, **arguments)
    if action == "run":
        return sdk.run(goals, dry_run=False, **arguments)
    return sdk.plan(goals, **arguments)


def show_result(action: str, outcome: Outcome) -> None:
    title = {"doctor": "Readiness check", "plan": "Plan preview",
             "dry-run": "Dry run"}[action]
    print(f"\n{title}\n{'─' * len(title)}")
    print(outcome.message)
    if action == "doctor":
        blocked = outcome.data.get("blocked", ())
        if blocked:
            print("\nWhat needs attention:")
            for item in blocked:
                print(f"  • {item['item'].replace('_', ' ')}: {item['blocked_by'].replace('_', ' ')}")
                print(f"    {item['remedy']}")
        else:
            print("No blocked items reported.")
    else:
        counts = outcome.data.get("summary", {})
        print(f"\nMethods: {counts.get('runnable', 0)} ready, "
              f"{counts.get('blocked', 0)} blocked, {counts.get('skipped', 0)} unrelated")
        if outcome.causes:
            print("Main blockers:")
            for cause in outcome.causes[:5]:
                print(f"  • {cause.replace('_', ' ')}")
        if outcome.remedy:
            print(f"Next step: {outcome.remedy}")
        if action == "dry-run":
            print("No worker was started; no model was changed.")
    if not outcome.ok:
        print(f"Result: {outcome.reason.label} (exit {outcome.exit_code})")


def menu(sdk: LocalOptimizer, options: dict) -> int:
    """Arrow-key terminal UI; the active screen replaces the previous screen."""
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        print("Interactive mode needs a terminal. Use --config and --json for scripts.", file=sys.stderr)
        return ExitReason.USAGE.code

    def run(screen: curses.window) -> int:
        nonlocal options
        screen.keypad(True)
        curses.curs_set(0)
        selection = 0
        notice = ""
        entries = ["Start a guided run", "Choose goals", "Check readiness",
                   "More options", "Exit"]

        def line(y: int, value: str, selected: bool = False) -> None:
            height, width = screen.getmaxyx()
            if 0 <= y < height - 1 and width > 1:
                screen.addnstr(y, 1, value, width - 2,
                               curses.A_REVERSE if selected else curses.A_NORMAL)

        def draw(title: str, rows: list[str], selected: int | None = None,
                 footer: str = "↑/↓ move   Enter select   Esc back   q quit") -> None:
            screen.erase()
            line(1, f"LLM Optimizer  /  {title}")
            line(2, "─" * max(1, screen.getmaxyx()[1] - 2))
            for index, row in enumerate(rows):
                line(index + 4, row, index == selected)
            line(screen.getmaxyx()[0] - 2, footer)
            screen.refresh()

        def choose(title: str, rows: list[str], current: int = 0) -> int | None:
            active = current
            while True:
                draw(title, rows, active)
                key = screen.getch()
                if key in (curses.KEY_UP, ord("k")):
                    active = (active - 1) % len(rows)
                elif key in (curses.KEY_DOWN, ord("j")):
                    active = (active + 1) % len(rows)
                elif key in (10, 13, curses.KEY_ENTER):
                    return active
                elif key in (27, ord("q")):
                    return None

        def choose_goals() -> list[str] | None:
            goals = sorted(ALLOWED_GOALS)
            selected = set(options["goals"])
            active = goals.index(options["goals"][0]) if options["goals"][0] in goals else 0
            while True:
                rows = [f"[{'x' if goal in selected else ' '}] {goal} — {GOAL_HELP[goal]}"
                        for goal in goals]
                rows += ["Apply selected goals"]
                draw("Choose goals", rows, active,
                     footer="↑/↓ move   Space/Enter toggle   Apply to save   Esc cancel")
                key = screen.getch()
                if key in (curses.KEY_UP, ord("k")):
                    active = (active - 1) % (len(goals) + 1)
                elif key in (curses.KEY_DOWN, ord("j")):
                    active = (active + 1) % (len(goals) + 1)
                elif key in (27, ord("q")):
                    return None
                elif key in (ord(" "), 10, 13, curses.KEY_ENTER):
                    if active == len(goals):
                        if selected:
                            return [goal for goal in goals if goal in selected]
                        draw("Choose goals", rows + ["Select at least one goal."], active)
                    elif goals[active] in selected:
                        selected.remove(goals[active])
                    else:
                        selected.add(goals[active])

        def edit(label: str, value: str) -> str:
            draw(label, [f"Current: {value}", "", "Type a new value, then press Enter."],
                 footer="Enter confirm   Blank clears optional fields")
            height, width = screen.getmaxyx()
            curses.echo()
            curses.curs_set(1)
            try:
                screen.move(min(8, height - 2), 1)
                return screen.getstr(min(8, height - 2), 1, max(1, width - 2)).decode().strip()
            finally:
                curses.noecho()
                curses.curs_set(0)

        while True:
            rows = ["Start a guided run   Choose goals, review readiness, then attempt a run",
                    "Choose goals         Select one or several objectives",
                    "Check readiness      See what prevents execution on this host",
                    "More options         Budget, mode, datasets, protocol, plan and dry run",
                    "Exit", "",
                    f"Selected goals: {', '.join(options['goals'])}",
                    f"Candidate limit: {options['budget']}   Mode: {options['mode']}"]
            draw("Options", rows + (["", notice] if notice else []), selection)
            key = screen.getch()
            if key in (curses.KEY_UP, ord("k")):
                selection = (selection - 1) % len(entries)
                continue
            if key in (curses.KEY_DOWN, ord("j")):
                selection = (selection + 1) % len(entries)
                continue
            if key in (ord("q"), 27):
                return 0
            if key not in (10, 13, curses.KEY_ENTER):
                continue
            if selection == 4:
                return 0
            notice = ""
            try:
                guided = selection == 0
                if guided or selection == 1:
                    chosen = choose_goals()
                    if chosen is not None:
                        options = validate_options({**options, "goals": chosen})
                    if not guided or chosen is None:
                        continue
                if selection == 3:
                    advanced = choose("More options", ["Candidate limit", "Search mode", "Dataset IDs",
                                                       "Safety protocol", "Preview plan", "Dry run", "Run"])
                    if advanced is None:
                        continue
                    if advanced == 0:
                        options = validate_options({**options, "budget": int(edit("Candidate limit", str(options['budget'])))})
                    elif advanced == 1:
                        modes = ["default — one method per family", "research — compare methods"]
                        chosen_mode = choose("Search mode", modes, 1 if options["mode"] == "research" else 0)
                        if chosen_mode is not None:
                            options = validate_options({**options, "mode": ("default", "research")[chosen_mode]})
                    elif advanced == 2:
                        raw = edit("Dataset IDs", ", ".join(options["datasets"]))
                        options = validate_options({**options, "datasets": [x.strip() for x in raw.split(",") if x.strip()]})
                    elif advanced == 3:
                        options = validate_options({**options, "safety_protocol":
                                                    edit("Safety protocol", options["safety_protocol"] or "none") or None})
                    if advanced < 4:
                        continue
                    action = ("plan", "dry-run", "run")[advanced - 4]
                elif guided:
                    action = "plan"
                elif selection == 2:
                    action = "doctor"
                else:
                    continue
                with network_disabled():
                    outcome = execute(sdk, action, options)
                if guided and outcome.data.get("summary", {}).get("runnable", 0):
                    confirm = choose("Ready to run", ["Start run", "Cancel"])
                    if confirm == 0:
                        action = "run"
                        with network_disabled():
                            outcome = execute(sdk, action, options)
                    else:
                        continue
                lines = [outcome.message, ""]
                if guided and not outcome.data.get("summary", {}).get("runnable", 0):
                    lines = ["No model run started. This installation has no ready method.", ""] + lines
                if action == "doctor":
                    lines += [f"{item['item'].replace('_', ' ')}: {item['blocked_by'].replace('_', ' ')}"
                              for item in outcome.data.get("blocked", ())]
                else:
                    counts = outcome.data.get("summary", {})
                    lines += [f"Ready: {counts.get('runnable', 0)}  Blocked: {counts.get('blocked', 0)}",
                              ""]
                    relevant = [entry for entry in outcome.data.get("route_trace", {}).get("entries", ())
                                if entry.get("matched_goals") and entry.get("outcome") == "blocked"]
                    checks = {detail.split(":", 1)[0] for entry in relevant
                              for detail in entry.get("details", ())}
                    if checks:
                        descriptions = {
                            "license_blocked": "Provider license review is pending",
                            "execution_disabled": "Capability verification is pending",
                            "unsupported_model": "A compatible, verified model is needed",
                            "unavailable_profile": "The required worker hardware/profile is unavailable",
                            "unknown_resource_estimate": "A resource estimate is missing",
                        }
                        lines += ["Requirements still unmet:"] + [
                            f"- {descriptions.get(check, check.replace('_', ' '))}"
                            for check in sorted(checks) if check in descriptions]
                        lines += [""]
                    if outcome.causes:
                        reasons: dict[str, int] = {}
                        for cause in outcome.causes:
                            reason = cause.rsplit(": ", 1)[-1].replace("_", " ")
                            reasons[reason] = reasons.get(reason, 0) + 1
                        lines += [f"{number} method(s): {reason}"
                                  for reason, number in sorted(reasons.items())]
                    if outcome.remedy:
                        lines += ["", f"Next step: {outcome.remedy}"]
                    if action == "dry-run":
                        lines += ["", "No worker started; no model changed."]
                    if action == "run" and not outcome.ok:
                        lines += ["", f"Run stopped: {outcome.reason.label} (exit {outcome.exit_code})"]
                width = max(20, screen.getmaxyx()[1] - 3)
                wrapped = [part for item in lines for part in (textwrap.wrap(item, width) or [""])]
                offset = 0
                while True:
                    visible = screen.getmaxyx()[0] - 7
                    draw("Guided run" if guided else action.title(), wrapped[offset:offset + visible],
                         footer="↑/↓ scroll   Esc or Enter back   q quit")
                    key = screen.getch()
                    if key in (27, 10, 13, curses.KEY_ENTER):
                        break
                    if key == ord("q"):
                        return 0
                    if key in (curses.KEY_DOWN, ord("j")):
                        offset = min(max(0, len(wrapped) - visible), offset + 1)
                    if key in (curses.KEY_UP, ord("k")):
                        offset = max(0, offset - 1)
            except (ValueError, UnicodeError) as exc:
                notice = f"Invalid value: {exc}"

    return curses.wrapper(run)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Choose local optimizer options, then inspect a plan")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="project checkout")
    parser.add_argument("--config", type=Path, help="JSON options file for other interfaces")
    parser.add_argument("--action", choices=("doctor", "plan", "dry-run", "run"), default="plan")
    parser.add_argument("--interactive", action="store_true", help="open the numbered options menu")
    parser.add_argument("--json", action="store_true", help="emit one structured outcome")
    args = parser.parse_args(argv)
    try:
        options = load_options(args.config)
        if args.interactive:
            if args.json:
                parser.error("--interactive and --json cannot be combined")
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        outcome = Outcome("options", ExitReason.INVALID_CONFIG, str(exc))
    else:
        sdk = LocalOptimizer(args.root.resolve())
        if args.interactive:
            return menu(sdk, options)
        with network_disabled():
            outcome = execute(sdk, args.action, options)
    print(outcome.to_json() if args.json else outcome.render_text())
    return outcome.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
