# ADR-003: Worker environment per compatibility group
Status: Accepted (spec §03, §07)
Decision: Separate interpreter/venv per worker group (core, merge, train, eval, research, teacher, distributed). A venv is not a security boundary.
