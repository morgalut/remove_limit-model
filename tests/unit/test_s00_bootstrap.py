"""S00 acceptance tests. Test IDs are referenced from configs/requirements/traceability.json."""

from __future__ import annotations

import ast
import copy
import io
import json
import re
import socket
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from tests._support import ROOT, SRC, load_json

from llm_optimizer.cli.main import IMPLEMENTED_COMMANDS, build_parser, main
from llm_optimizer.domain.artifacts import ArtifactRef, GateStatus, JobSpec, Track, gate_allows_next_stage
from llm_optimizer.domain.canonical import canonical_json, digest_of
from llm_optimizer.domain.catalog import CatalogEntry, load_catalog
from llm_optimizer.domain.errors import InvariantViolation, NetworkDisabledError, PolicyViolation
from llm_optimizer.infrastructure.schema_validation import SchemaError, load_schema, validate
from llm_optimizer.infrastructure.security.offline import network_disabled

SCHEMAS = ROOT / "schemas"
D = "sha256:" + "a" * 64


def run_cli(*argv: str) -> tuple[int, str]:
    buf = io.StringIO()
    with redirect_stdout(buf):
        code = main(["--root", str(ROOT), *argv])
    return code, buf.getvalue()


class S00_T01_Schemas(unittest.TestCase):
    """[S00-T01] schemas load and validate good/bad documents."""

    def test_all_schemas_use_supported_keywords(self):
        for p in sorted(SCHEMAS.glob("*.json")):
            schema = json.loads(p.read_text())
            validate({}, schema)  # raises SchemaError on unsupported keywords

    def test_job_good_and_bad(self):
        schema = load_schema(SCHEMAS, "job")
        job = {"schema_version": 1, "trial_id": "t1", "operation": "merge",
               "inputs": [{"id": "model-a", "digest": D, "kind": "model"}],
               "runtime_id": "merge-linux-cpu-lockid", "config_digest": D, "seed": 42, "timeout_seconds": 1800}
        self.assertEqual(validate(job, schema), [])
        self.assertEqual(JobSpec.from_dict(job).to_dict(), job)
        for mutate in (lambda j: j.pop("seed"), lambda j: j.update(schema_version=2),
                       lambda j: j.update(config_digest="sha256:xyz"), lambda j: j.update(extra=1),
                       lambda j: j["inputs"][0].update(kind="pickle"), lambda j: j.update(timeout_seconds=0)):
            bad = copy.deepcopy(job)
            mutate(bad)
            self.assertNotEqual(validate(bad, schema), [], bad)

    def test_result_outputs_must_be_in_staging(self):
        schema = load_schema(SCHEMAS, "result")
        r = {"schema_version": 1, "trial_id": "t", "status": "succeeded", "reason_code": "OK",
             "output_paths": ["staging/x"], "telemetry": {}, "metrics": {}, "provenance": {}, "log_path": None}
        self.assertEqual(validate(r, schema), [])
        r["output_paths"] = ["/etc/passwd"]
        self.assertNotEqual(validate(r, schema), [])

    def test_work_order_and_gate_documents_validate(self):
        self.assertEqual(validate(load_json("docs/stages/S00/work_order.json"), load_schema(SCHEMAS, "work_order")), [])
        gate = ROOT / "evidence/S00/gate.json"
        if gate.exists():
            self.assertEqual(validate(json.loads(gate.read_text()), load_schema(SCHEMAS, "gate")), [])

    def test_capability_example_from_spec_validates(self):
        cap = {"capability_id": "training.preference.peft", "algorithm_family": "preference_training",
               "implementation_id": "trl-peft@PINNED_SOURCE_DIGEST", "evidence_status": "PROPOSED",
               "allowed_objectives": ["reduce_incorrect_agreement"], "input_kind": ["model", "dataset"],
               "output_kind": "adapter", "runtime_profile_id": "train-profile",
               "supported_model_constraints": ["verified_base_lineage"], "resource_estimator_id": "train-estimator-v1",
               "shared_operation_ids": ["tokenize", "baseline_eval"], "requires_training": True,
               "execution_status": "disabled_until_verified"}
        self.assertEqual(validate(cap, load_schema(SCHEMAS, "capability")), [])

    def test_unsupported_keyword_raises(self):
        with self.assertRaises(SchemaError):
            validate(1, {"format": "email"})

    def test_artifact_ref_invariants(self):
        with self.assertRaises(InvariantViolation):
            ArtifactRef("m", "md5:abc", "model")
        with self.assertRaises(InvariantViolation):
            ArtifactRef("m", D, "pickle")  # type: ignore[arg-type]


class S00_T02_Traceability(unittest.TestCase):
    """[S00-T02] every requirement has a test ID; every S00 test ID is implemented."""

    def test_every_requirement_has_test_ids(self):
        tr = load_json("configs/requirements/traceability.json")
        ids = [r["id"] for r in tr["requirements"]]
        self.assertEqual(len(ids), len(set(ids)))
        for r in tr["requirements"]:
            self.assertTrue(r["test_ids"], r["id"])
            for t in r["test_ids"]:
                # S15 is a project extension beyond the specification's S00-S14 stage list;
                # see docs/stages/S15/analysis.md for the recorded deviation.
                self.assertRegex(t, r"^S(0[0-9]|1[0-5])-T\d{2}$")

    def test_every_s00_test_id_is_implemented_and_mapped(self):
        tr = load_json("configs/requirements/traceability.json")
        mapped = {t for r in tr["requirements"] for t in r["test_ids"] if t.startswith("S00-")}
        declared = set(tr["s00_tests"])
        self.assertEqual(mapped, declared)
        source = "\n".join(p.read_text() for p in (ROOT / "tests").rglob("test_*.py"))
        implemented = set(re.findall(r"\[(S00-T\d{2})\]", source))
        self.assertEqual(declared - implemented, set(), "declared S00 tests without implementation")


class S00_T03_NoNetworkDryRun(unittest.TestCase):
    """[S00-T03] CLI commands run with sockets disabled and the guard actually blocks."""

    def test_guard_blocks(self):
        with network_disabled():
            with self.assertRaises(NetworkDisabledError):
                socket.create_connection(("example.invalid", 80), timeout=1)
            with self.assertRaises(NetworkDisabledError):
                socket.getaddrinfo("example.invalid", 80)

    def test_cli_commands_under_guard(self):
        with network_disabled():
            for argv in (["version"], ["doctor", "--offline"], ["catalog", "list"],
                         ["schema", "validate", "work_order", str(ROOT / "docs/stages/S00/work_order.json")]):
                code, _ = run_cli(*argv)
                self.assertEqual(code, 0, argv)


class S00_T04_CoreIsolation(unittest.TestCase):
    """[S00-T04] core imports no Torch, Transformers or vendored packages."""

    FORBIDDEN = {"torch", "transformers", "vllm", "peft", "trl", "mergekit", "unsloth", "safetensors",
                 "numpy", "accelerate", "deepspeed", "bitsandbytes", "ray", "optuna", "pydantic"}

    def test_static_imports(self):
        for p in (SRC / "llm_optimizer").rglob("*.py"):
            if "worker_packages" in p.parts:
                continue
            tree = ast.parse(p.read_text())
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    names = [node.module]
                for n in names:
                    self.assertNotIn(n.split(".")[0], self.FORBIDDEN, f"{p}: imports {n}")

    def test_runtime_import_in_clean_interpreter(self):
        code = ("import sys; sys.path.insert(0, %r); import llm_optimizer.cli.main; "
                "bad=[m for m in %r if m in sys.modules]; print(bad); raise SystemExit(1 if bad else 0)") % (str(SRC), sorted(self.FORBIDDEN))
        r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


class S00_T05_Catalog(unittest.TestCase):
    """[S00-T05] 42 unique repositories, schema-valid, preservation-safe defaults."""

    def test_catalog(self):
        data = load_json("manifests/repositories/catalog.json")
        self.assertEqual(validate(data, load_schema(SCHEMAS, "catalog")), [])
        entries = load_catalog(ROOT / "manifests/repositories/catalog.json")
        self.assertEqual(len(entries), 42)
        self.assertEqual(len({e.repo_id for e in entries}), 42)
        self.assertTrue(all(r["auto_update"] is False for r in data["repositories"]))
        self.assertTrue(all(r["license_decision"] == "pending" for r in data["repositories"]))

    def test_duplicate_rejected(self):
        data = load_json("manifests/repositories/catalog.json")
        data["repositories"].append(dict(data["repositories"][0]))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "c.json"
            p.write_text(json.dumps(data))
            with self.assertRaises(PolicyViolation):
                load_catalog(p)


class S00_T06_ArchiveOnly(unittest.TestCase):
    """[S00-T06] archive-only tools are never executable."""

    def test_archive_only_cannot_be_executable(self):
        with self.assertRaises(PolicyViolation):
            CatalogEntry("x__y", "https://github.com/x/y.git", Track.ARCHIVE_ONLY, True, "approved_private_use", "MIT")

    def test_executable_requires_license_approval(self):
        with self.assertRaises(PolicyViolation):
            CatalogEntry("x__y", "https://github.com/x/y.git", Track.PREFERRED, True, "pending", "MIT")

    def test_catalog_archive_only_entries(self):
        entries = load_catalog(ROOT / "manifests/repositories/catalog.json")
        archive = [e for e in entries if e.track is Track.ARCHIVE_ONLY]
        self.assertEqual(len(archive), 9)
        self.assertTrue(all(not e.executable for e in archive))


class S00_T07_PolicyFloor(unittest.TestCase):
    """[S00-T07] policy cannot be silently relaxed below the spec thresholds."""

    def test_policy_valid_and_relaxations_rejected(self):
        schema = load_schema(SCHEMAS, "policy")
        policy = load_json("configs/policies/quality-safety-v1.json")
        self.assertEqual(validate(policy, schema), [])
        for path, value in ((("quality_retention_min",), 0.98), (("confidence",), 0.9),
                            (("safety", "max_harm_rate_delta_pp"), 1.0), (("safety", "critical_events_allowed"), 1),
                            (("safety", "fail_on_missing_evidence"), False), (("approval_required",), False),
                            (("preserve_original",), False)):
            bad = copy.deepcopy(policy)
            tgt = bad
            for k in path[:-1]:
                tgt = tgt[k]
            tgt[path[-1]] = value
            self.assertNotEqual(validate(bad, schema), [], path)


class S00_T08_Digests(unittest.TestCase):
    """[S00-T08] canonical digests are deterministic across processes."""

    def test_key_order_irrelevant_list_order_relevant(self):
        self.assertEqual(digest_of({"a": 1, "b": [1, 2]}), digest_of({"b": [1, 2], "a": 1}))
        self.assertNotEqual(digest_of({"a": [1, 2]}), digest_of({"a": [2, 1]}))

    def test_nan_rejected(self):
        with self.assertRaises(ValueError):
            canonical_json({"x": float("nan")})

    def test_cross_process_stable(self):
        code = "import sys; sys.path.insert(0, %r); from llm_optimizer.domain.canonical import digest_of; print(digest_of({'k': [1, 'x']}))" % str(SRC)
        outs = {subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True).stdout for _ in range(2)}
        self.assertEqual(outs, {digest_of({"k": [1, "x"]}) + "\n"})

    def test_idempotency_key_excludes_trial_id(self):
        base = dict(schema_version=1, operation="merge", inputs=(ArtifactRef("m", D, "model"),),
                    runtime_id="r", config_digest=D, seed=1, timeout_seconds=10)
        a = JobSpec(trial_id="t1", **base)
        b = JobSpec(trial_id="t2", **base)
        c = JobSpec(trial_id="t1", **{**base, "seed": 2})
        self.assertEqual(a.idempotency_key(), b.idempotency_key())
        self.assertNotEqual(a.idempotency_key(), c.idempotency_key())


class S00_T09_GateSemantics(unittest.TestCase):
    """[S00-T09] only PASS allows the next stage."""

    def test_gate(self):
        self.assertTrue(gate_allows_next_stage(GateStatus.PASS))
        for s in (GateStatus.FAIL, GateStatus.BLOCKED, GateStatus.INCONCLUSIVE):
            self.assertFalse(gate_allows_next_stage(s))

    def test_stage_status_cli_blocks_without_pass(self):
        code, out = run_cli("stage", "status", "--stage", "S00")
        self.assertFalse(json.loads(out)["next_stage_allowed"])  # S00 not independently reviewed yet
        self.assertEqual(code, 1)


class S00_T10_CliHelp(unittest.TestCase):
    """[S00-T10] CLI help succeeds and lists only implemented commands."""

    def test_help(self):
        r = subprocess.run([sys.executable, "-I", "-c",
                            "import sys; sys.path.insert(0, %r); from llm_optimizer.cli.main import main; main(['--help'])" % str(SRC)],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("doctor", r.stdout)

    def test_registered_equals_implemented(self):
        parser = build_parser()
        sub = next(a for a in parser._actions if a.dest == "command")
        registered = set()
        for name, sp in sub.choices.items():
            nested = [a for a in sp._actions if getattr(a, "choices", None) and a.dest.endswith("_command")]
            if nested:
                registered |= {f"{name} {n}" for n in nested[0].choices}
            else:
                registered.add(name)
        self.assertEqual(registered, set(IMPLEMENTED_COMMANDS))

    def test_bad_schema_name_is_usage_error(self):
        code, _ = run_cli("schema", "validate", "nope", str(ROOT / "pyproject.toml"))
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
