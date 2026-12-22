"""S02 tests: offline build boundary, wheel provenance and the licence gate.

Test IDs are mapped in configs/requirements/traceability.json ("s02_tests").
The install test is a real ``pip install --no-index`` of a fixture wheel into a fresh virtual
environment, run inside an unprivileged network namespace when one is available. No test contacts
the network, and no catalog repository is built.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests._support import ROOT
from tests.offline.s02_fixtures import DIST_NAME, IMPORT_NAME, VERSION, build_wheel, sha256_of, write_lock

from llm_optimizer.domain.errors import NetworkDisabledError, PolicyViolation, ReasonCode
from llm_optimizer.domain.license import (
    LicenseDecision,
    LicenseDecisionStatus,
    allows_packaging,
    evaluate_license_gate,
    requires_legal_review,
)
from llm_optimizer.domain.runtime import Accelerator, ProfileStatus, RuntimeProfile, wheel_compatible
from llm_optimizer.infrastructure.build.install_plan import (
    BLACKHOLE_PROXY,
    OfflineInstallBlocked,
    assert_no_hidden_index,
    execute_plan,
    network_namespace_available,
    offline_env,
    plan_offline_install,
)
from llm_optimizer.infrastructure.build.lockfile import LockError, parse_lock_file, parse_lock_text
from llm_optimizer.infrastructure.build.profile import load_profile_matrix, status_on_host
from llm_optimizer.infrastructure.build.wheelhouse import (
    WheelhouseError,
    build_manifest,
    size_report,
    verify_manifest,
    verify_wheelhouse,
)
from llm_optimizer.infrastructure.security.integrity import generate_key_file, load_key, sign_document, verify_document
from llm_optimizer.infrastructure.security.offline import network_disabled

PROFILE = RuntimeProfile(profile_id="linux-x86_64-py312-cpu", os="linux", arch="x86_64", python_abi="cp312",
                         python_version="3.12.3", libc="glibc_2.39", accelerator=Accelerator.CPU)


def approved(component: str) -> LicenseDecision:
    return LicenseDecision(component=component, status=LicenseDecisionStatus.APPROVED_PRIVATE_USE, spdx_ids=("MIT",),
                           reviewer="owner", rationale="permissive", decided_at="2026-12-22T00:00:00Z")


class _Fixture(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="s02-")
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.wheelhouse = self.tmp / "wheels"
        self.wheel = build_wheel(self.wheelhouse)
        self.lock = write_lock(self.tmp / "locks" / "core.txt", self.wheel)


class S02_T01_HashedLock(unittest.TestCase):
    """[S02-T01] A lock is fully pinned and hashed; anything that could reach an index is refused."""

    def test_valid_lock_parses(self) -> None:
        lock = parse_lock_text("demo-pkg==1.0.0 --hash=sha256:" + "a" * 64 + "\n")
        self.assertEqual([e.name for e in lock.entries], ["demo-pkg"])
        self.assertEqual(lock.entries[0].version, "1.0.0")
        self.assertEqual(lock.entries[0].sha256, ("a" * 64,))
        self.assertTrue(lock.digest().startswith("sha256:"))

    def test_continuation_lines_and_markers(self) -> None:
        lock = parse_lock_text(
            "demo-pkg==1.0.0 ; python_version >= '3.12' \\\n    --hash=sha256:" + "b" * 64 + "\n")
        self.assertEqual(lock.entries[0].marker, "python_version >= '3.12'")

    def test_unpinned_or_unhashed_requirements_are_refused(self) -> None:
        for text, why in [
            ("demo-pkg\n", "no version"),
            ("demo-pkg>=1.0.0 --hash=sha256:" + "a" * 64 + "\n", "range"),
            ("demo-pkg==1.0.0\n", "no hash"),
            ("demo-pkg==1.0.0 --hash=md5:" + "a" * 32 + "\n", "weak hash"),
            ("demo-pkg==1.0.0 --hash=sha256:tooshort\n", "malformed hash"),
        ]:
            with self.subTest(why=why), self.assertRaises(LockError):
                parse_lock_text(text)

    def test_index_and_source_escapes_are_refused(self) -> None:
        for text, why in [
            ("--index-url https://pypi.org/simple\ndemo-pkg==1.0.0 --hash=sha256:" + "a" * 64 + "\n", "index url"),
            ("--extra-index-url https://example.invalid\n", "extra index"),
            ("-e ./local\n", "editable install"),
            ("-r other.txt\n", "nested requirements"),
            ("-f /some/dir\n", "find-links"),
            ("demo-pkg @ https://example.invalid/demo.whl\n", "direct reference"),
            ("demo-pkg==1.0.0 --hash=sha256:" + "a" * 64 + " --no-binary=:all:\n", "per-req option"),
            ("https://example.invalid/demo-1.0.0.tar.gz\n", "url requirement"),
            ("./vendor/demo\n", "path requirement"),
            ("git+https://example.invalid/demo.git\n", "vcs requirement"),
        ]:
            with self.subTest(why=why), self.assertRaises(LockError):
                parse_lock_text(text)

    def test_duplicate_projects_are_refused(self) -> None:
        with self.assertRaises(LockError):
            parse_lock_text("demo-pkg==1.0.0 --hash=sha256:" + "a" * 64 + "\n"
                            "Demo_Pkg==1.0.1 --hash=sha256:" + "b" * 64 + "\n")

    def test_empty_lock_is_refused(self) -> None:
        with self.assertRaises(LockError):
            parse_lock_text("# only a comment\n")


class S02_T02_WheelhouseProvenance(_Fixture):
    """[S02-T02] Every wheel is hash-verified against the lock and carries provenance."""

    def test_matching_wheelhouse_verifies(self) -> None:
        report = verify_wheelhouse(self.wheelhouse, parse_lock_file(self.lock), PROFILE)
        self.assertTrue(report.ok, [i.to_dict() for i in report.issues])
        self.assertEqual([w.name for w in report.wheels], [IMPORT_NAME.replace("_", "-")])
        self.assertEqual(report.wheels[0].sha256, sha256_of(self.wheel))

    def test_tampered_wheel_fails_the_hash_check(self) -> None:
        self.wheel.write_bytes(self.wheel.read_bytes() + b"tamper")
        report = verify_wheelhouse(self.wheelhouse, parse_lock_file(self.lock), PROFILE)
        self.assertFalse(report.ok)
        kinds = {i.kind for i in report.issues}
        self.assertIn("hash_mismatch", kinds)
        self.assertEqual(report.reason_code, ReasonCode.INTEGRITY_ERROR)

    def test_unlocked_wheel_is_rejected(self) -> None:
        build_wheel(self.wheelhouse, version="9.9.9")
        report = verify_wheelhouse(self.wheelhouse, parse_lock_file(self.lock), PROFILE)
        self.assertFalse(report.ok)
        self.assertIn("unlocked_file", {i.kind for i in report.issues})

    def test_sdists_are_rejected(self) -> None:
        (self.wheelhouse / "demo-1.0.0.tar.gz").write_bytes(b"source distribution")
        report = verify_wheelhouse(self.wheelhouse, parse_lock_file(self.lock), PROFILE)
        self.assertFalse(report.ok)
        self.assertIn("sdist_rejected", {i.kind for i in report.issues})

    def test_missing_wheel_is_reported(self) -> None:
        self.wheel.unlink()
        report = verify_wheelhouse(self.wheelhouse, parse_lock_file(self.lock), PROFILE)
        self.assertFalse(report.ok)
        self.assertIn("missing_wheel", {i.kind for i in report.issues})
        self.assertEqual(report.reason_code, ReasonCode.OFFLINE_MISSING_DEP)

    def test_wrong_abi_is_reported_not_silently_skipped(self) -> None:
        wrong = build_wheel(self.tmp / "other", tag="cp311-cp311-manylinux_2_17_x86_64")
        shutil.rmtree(self.wheelhouse)
        self.wheelhouse.mkdir()
        shutil.copy(wrong, self.wheelhouse / wrong.name)
        lock = write_lock(self.tmp / "locks" / "abi.txt", self.wheelhouse / wrong.name)
        report = verify_wheelhouse(self.wheelhouse, parse_lock_file(lock), PROFILE)
        self.assertFalse(report.ok)
        self.assertIn("abi_incompatible", {i.kind for i in report.issues})

    def test_wheel_compatibility_rules(self) -> None:
        from llm_optimizer.domain.runtime import parse_wheel_filename
        ok = parse_wheel_filename("demo-1.0.0-py3-none-any.whl")
        self.assertTrue(wheel_compatible(ok, PROFILE))
        for bad in ("demo-1.0.0-cp311-cp311-manylinux_2_17_x86_64.whl",
                    "demo-1.0.0-cp312-cp312-macosx_11_0_arm64.whl",
                    "demo-1.0.0-cp312-cp312-win_amd64.whl",
                    "demo-1.0.0-cp312-cp312-musllinux_1_2_x86_64.whl"):
            with self.subTest(bad=bad):
                self.assertFalse(wheel_compatible(parse_wheel_filename(bad), PROFILE))

    def test_manifest_requires_provenance_for_every_wheel(self) -> None:
        key = load_key(generate_key_file(self.tmp / "key"))
        report = verify_wheelhouse(self.wheelhouse, parse_lock_file(self.lock), PROFILE)
        with self.assertRaises(WheelhouseError) as cm:
            build_manifest(report, {}, lock_path="locks/core.txt", key=key)
        self.assertIn("missing provenance", str(cm.exception))

    def test_manifest_rejects_unknown_or_incomplete_provenance(self) -> None:
        key = load_key(generate_key_file(self.tmp / "key"))
        report = verify_wheelhouse(self.wheelhouse, parse_lock_file(self.lock), PROFILE)
        for prov, why in [
            ({"origin": "mystery", "source_ref": "x"}, "unknown origin"),
            ({"origin": "index-download"}, "no source_ref"),
            ({"origin": "local-build", "source_ref": "x"}, "local build without recipe"),
        ]:
            with self.subTest(why=why), self.assertRaises(WheelhouseError):
                build_manifest(report, {self.wheel.name: prov}, lock_path="locks/core.txt", key=key)

    def test_signed_manifest_round_trip_and_tamper_detection(self) -> None:
        key = load_key(generate_key_file(self.tmp / "key"))
        report = verify_wheelhouse(self.wheelhouse, parse_lock_file(self.lock), PROFILE)
        prov = {self.wheel.name: {"origin": "test-fixture", "source_ref": "tests/offline/s02_fixtures.py"}}
        manifest = build_manifest(report, prov, lock_path="locks/core.txt", key=key)
        verify_manifest(manifest, self.wheelhouse, key)  # must not raise

        self.assertEqual(validate_against_schema(manifest), [], "the manifest must match its schema")

        # A wheel changed after signing is caught by re-hashing.
        self.wheel.write_bytes(self.wheel.read_bytes() + b"x")
        with self.assertRaises(WheelhouseError) as cm:
            verify_manifest(manifest, self.wheelhouse, key)
        self.assertIn("sha256 changed since signing", str(cm.exception))

    def test_manifest_signature_is_bound_to_the_key(self) -> None:
        key = load_key(generate_key_file(self.tmp / "key"))
        other = load_key(generate_key_file(self.tmp / "key2"))
        report = verify_wheelhouse(self.wheelhouse, parse_lock_file(self.lock), PROFILE)
        prov = {self.wheel.name: {"origin": "test-fixture", "source_ref": "fixture"}}
        manifest = build_manifest(report, prov, lock_path="locks/core.txt", key=key)
        with self.assertRaises(Exception):
            verify_manifest(manifest, self.wheelhouse, other)

    def test_edited_manifest_body_is_detected(self) -> None:
        key = load_key(generate_key_file(self.tmp / "key"))
        report = verify_wheelhouse(self.wheelhouse, parse_lock_file(self.lock), PROFILE)
        prov = {self.wheel.name: {"origin": "test-fixture", "source_ref": "fixture"}}
        manifest = build_manifest(report, prov, lock_path="locks/core.txt", key=key)
        manifest["wheels"][0]["sha256"] = "0" * 64
        with self.assertRaises(Exception):
            verify_manifest(manifest, self.wheelhouse, key)

    def test_dry_run_size_report_writes_nothing(self) -> None:
        before = sorted(p.name for p in self.wheelhouse.iterdir())
        report = size_report(self.wheelhouse, parse_lock_file(self.lock), PROFILE)
        self.assertEqual(sorted(p.name for p in self.wheelhouse.iterdir()), before)
        self.assertTrue(report["dry_run"])
        self.assertGreater(report["total_wheel_bytes"], 0, "sizes are measured from the wheels on disk")
        self.assertEqual(report["missing"], [])
        self.assertEqual(report["integrity_errors"], [])
        self.assertTrue(report["would_succeed"])
        self.assertEqual(report["wheel_count"], report["locked_count"])


def validate_against_schema(manifest: dict) -> list:
    from llm_optimizer.infrastructure.schema_validation import load_schema, validate
    return validate(manifest, load_schema(ROOT / "schemas", "wheel_manifest"))


class S02_T03_LicenseBoundary(_Fixture):
    """[S02-T03] An executable profile requires an approved licence decision; unknown is blocked."""

    def test_unknown_license_blocks_execution(self) -> None:
        gate = evaluate_license_gate([DIST_NAME], {}, purpose="execution")
        self.assertFalse(gate.allowed)
        self.assertEqual(gate.reason_code, ReasonCode.LICENSE_BLOCKED)
        self.assertEqual(gate.blocked_components, (DIST_NAME,))
        with self.assertRaises(PolicyViolation):
            gate.raise_if_blocked()

    def test_pending_decision_blocks_execution(self) -> None:
        pending = LicenseDecision(component=DIST_NAME, status=LicenseDecisionStatus.PENDING)
        self.assertFalse(evaluate_license_gate([DIST_NAME], {DIST_NAME: pending}, purpose="execution").allowed)

    def test_approved_decision_allows_execution(self) -> None:
        gate = evaluate_license_gate([DIST_NAME], {DIST_NAME: approved(DIST_NAME)}, purpose="execution")
        self.assertTrue(gate.allowed)
        self.assertEqual(gate.reason_code, ReasonCode.OK)

    def test_redistribution_needs_a_stronger_decision_than_private_use(self) -> None:
        decision = approved(DIST_NAME)  # APPROVED_PRIVATE_USE, not APPROVED_REDISTRIBUTION
        self.assertTrue(allows_packaging(decision, redistribution=False))
        self.assertFalse(allows_packaging(decision, redistribution=True))
        self.assertFalse(evaluate_license_gate([DIST_NAME], {DIST_NAME: decision},
                                               purpose="redistribution").allowed)

    def test_copyleft_requires_legal_review(self) -> None:
        self.assertTrue(requires_legal_review(("AGPL-3.0",)))
        self.assertTrue(requires_legal_review(("LGPL-2.1",)))
        self.assertFalse(requires_legal_review(("MIT",)))
        self.assertTrue(requires_legal_review(("NOASSERTION",)))

    def test_install_is_blocked_without_a_license_decision(self) -> None:
        with self.assertRaises(OfflineInstallBlocked) as cm:
            plan_offline_install(venv_python=Path(sys.executable), wheelhouse=self.wheelhouse,
                                 lock_path=self.lock, profile=PROFILE, license_decisions={},
                                 use_network_namespace=False)
        self.assertEqual(cm.exception.reason_code, ReasonCode.LICENSE_BLOCKED)

    def test_license_decision_documents_validate(self) -> None:
        from llm_optimizer.infrastructure.schema_validation import load_schema, validate
        schema = load_schema(ROOT / "schemas", "license_decision")
        self.assertEqual(validate(approved(DIST_NAME).to_dict(), schema), [])


class S02_T04_OfflineInstall(_Fixture):
    """[S02-T04] A clean offline install from the wheelhouse succeeds and passes ``pip check``."""

    def plan(self, venv_python: Path, **kw):
        params = dict(venv_python=venv_python, wheelhouse=self.wheelhouse, lock_path=self.lock,
                      profile=PROFILE, license_decisions={DIST_NAME: approved(DIST_NAME)})
        params.update(kw)
        return plan_offline_install(**params)

    def test_plan_cannot_reach_an_index(self) -> None:
        plan = self.plan(Path(sys.executable), use_network_namespace=False)
        assert_no_hidden_index(plan)  # must not raise
        self.assertIn("--no-index", plan.argv)
        self.assertIn("--require-hashes", plan.argv)
        self.assertIn("--only-binary=:all:", plan.argv)
        self.assertEqual(plan.env["PIP_NO_INDEX"], "1")
        self.assertEqual(plan.env["PIP_CONFIG_FILE"], os.devnull)
        self.assertEqual(plan.env["HTTPS_PROXY"], BLACKHOLE_PROXY)
        self.assertEqual(plan.wheel_count, 1)

    def test_environment_is_scrubbed_of_index_settings(self) -> None:
        polluted = {"PIP_INDEX_URL": "https://evil.invalid/simple", "PIP_EXTRA_INDEX_URL": "https://also.invalid",
                    "HTTPS_PROXY": "http://corp-proxy:3128", "PATH": "/usr/bin"}
        env = offline_env(polluted)
        for key in ("PIP_INDEX_URL", "PIP_EXTRA_INDEX_URL"):
            self.assertNotIn(key, env, f"{key} must be scrubbed")
        self.assertEqual(env["HTTPS_PROXY"], BLACKHOLE_PROXY, "a corporate proxy must be replaced")
        self.assertEqual(env["PATH"], "/usr/bin", "unrelated variables are preserved")

    def test_a_plan_with_an_index_is_refused_by_the_static_guard(self) -> None:
        plan = self.plan(Path(sys.executable), use_network_namespace=False)
        from dataclasses import replace
        tampered = replace(plan, argv=plan.argv + ("--index-url", "https://pypi.org/simple"))
        with self.assertRaises(OfflineInstallBlocked):
            assert_no_hidden_index(tampered)
        no_flag = replace(plan, argv=tuple(a for a in plan.argv if a != "--no-index"))
        with self.assertRaises(OfflineInstallBlocked):
            assert_no_hidden_index(no_flag)
        bad_env = replace(plan, env={**plan.env, "PIP_INDEX_URL": "https://pypi.org/simple"})
        with self.assertRaises(OfflineInstallBlocked):
            assert_no_hidden_index(bad_env)

    @unittest.skipUnless(shutil.which("python3"), "python3 not found")
    def test_clean_offline_install_and_pip_check(self) -> None:
        """The real thing: fresh venv, install from the wheelhouse with no index, then ``pip check``."""
        venv = self.tmp / "venv"
        created = subprocess.run([sys.executable, "-m", "venv", str(venv)], capture_output=True, text=True,
                                 timeout=300)
        if created.returncode != 0:
            self.skipTest(f"python3 -m venv unavailable: {created.stderr[-300:]}")
        venv_python = venv / "bin" / "python"
        self.assertTrue(venv_python.exists())

        plan = self.plan(venv_python)
        result = execute_plan(plan, timeout=300)
        self.assertEqual(result["install_exit_code"], 0,
                         f"offline install failed: {result['install_stderr'][-800:]}")
        self.assertEqual(result["check_exit_code"], 0, f"pip check failed: {result['check_stdout'][-400:]}")

        shown = subprocess.run([str(venv_python), "-c", f"import {IMPORT_NAME}; print({IMPORT_NAME}.VALUE)"],
                               capture_output=True, text=True, timeout=60)
        self.assertEqual(shown.stdout.strip(), "42", "the installed package must be importable")
        self.assertIn(VERSION, subprocess.run([str(venv_python), "-m", "pip", "show", DIST_NAME],
                                              capture_output=True, text=True, timeout=60).stdout)

    def test_install_is_blocked_when_a_wheel_is_missing(self) -> None:
        self.wheel.unlink()
        with self.assertRaises(OfflineInstallBlocked) as cm:
            self.plan(Path(sys.executable), use_network_namespace=False)
        self.assertEqual(cm.exception.reason_code, ReasonCode.OFFLINE_MISSING_DEP)

    def test_install_is_blocked_when_a_hash_does_not_match(self) -> None:
        self.wheel.write_bytes(self.wheel.read_bytes() + b"tamper")
        with self.assertRaises(OfflineInstallBlocked) as cm:
            self.plan(Path(sys.executable), use_network_namespace=False)
        self.assertEqual(cm.exception.reason_code, ReasonCode.INTEGRITY_ERROR)

    def test_network_namespace_support_is_reported_honestly(self) -> None:
        available = network_namespace_available()
        plan = self.plan(Path(sys.executable))
        self.assertEqual(plan.network_namespace, available)
        joined = " ".join(plan.notes)
        self.assertIn("not a security sandbox", joined, "the plan must not overstate its isolation")
        if available:
            self.assertEqual(plan.argv[:2], (shutil.which("unshare"), "-rn"))
        else:
            self.assertIn("No network namespace available", joined)

    def test_the_offline_guard_blocks_sockets(self) -> None:
        import socket
        with network_disabled():
            with self.assertRaises(NetworkDisabledError):
                socket.create_connection(("example.invalid", 80), timeout=1)


class S02_T05_ProfileMatrix(unittest.TestCase):
    """[S02-T05] Profiles are reported per host, and unsupported hardware is listed, not claimed."""

    def setUp(self) -> None:
        self.entries = load_profile_matrix(ROOT / "configs" / "profiles" / "profiles.json")

    def test_matrix_loads_and_covers_the_cpu_profile(self) -> None:
        self.assertTrue(self.entries)
        ids = [e.profile.profile_id for e in self.entries]
        self.assertIn("linux-x86_64-py312-cpu", ids)
        self.assertEqual(len(ids), len(set(ids)), "profile ids must be unique")

    def test_no_profile_claims_to_be_verified(self) -> None:
        raw = json.loads((ROOT / "configs" / "profiles" / "profiles.json").read_text(encoding="utf-8"))
        self.assertNotIn("verified", raw["statuses"],
                         "verification is a reviewed gate outcome, never a configuration value")
        for e in self.entries:
            with self.subTest(profile=e.profile.profile_id):
                self.assertIn(e.status, set(ProfileStatus))

    def test_no_accelerator_profile_is_a_candidate_without_gpu_evidence(self) -> None:
        """Unsupported hardware is listed as such; a GPU profile is never claimed to work here."""
        no_gpu = {"gpu_detected": False, "vendor": None, "driver": None, "cuda_version": None}
        gpu_entries = [e for e in self.entries if e.profile.accelerator is not Accelerator.CPU]
        self.assertTrue(gpu_entries, "the matrix must list the accelerator profiles it cannot validate")
        for e in gpu_entries:
            with self.subTest(profile=e.profile.profile_id):
                self.assertNotEqual(status_on_host(e, no_gpu), ProfileStatus.CANDIDATE,
                                    "a GPU profile must not be a candidate on a host with no GPU")
        cuda = [e for e in gpu_entries if e.profile.accelerator is Accelerator.CUDA
                and e.status is ProfileStatus.CANDIDATE]
        for e in cuda:
            with self.subTest(profile=e.profile.profile_id):
                self.assertEqual(status_on_host(e, no_gpu), ProfileStatus.UNSUPPORTED_ON_THIS_HOST)

    def test_gpu_evidence_does_not_downgrade_the_cpu_profile(self) -> None:
        cpu = next(e for e in self.entries if e.profile.profile_id == "linux-x86_64-py312-cpu")
        self.assertEqual(status_on_host(cpu, {"gpu_detected": False}), cpu.status)

    def test_profile_documents_validate(self) -> None:
        from llm_optimizer.infrastructure.schema_validation import load_schema, validate
        schema = load_schema(ROOT / "schemas", "runtime_profile")
        for e in self.entries:
            with self.subTest(profile=e.profile.profile_id):
                self.assertEqual(validate(e.profile.to_dict(), schema), [])

    def test_profile_matrix_makes_no_claim_about_the_42_repositories(self) -> None:
        raw = json.loads((ROOT / "configs" / "profiles" / "profiles.json").read_text(encoding="utf-8"))
        self.assertIn("No claim is made that all 42 catalog repositories build or run", raw["note"])

    def test_profile_identity_includes_the_lock(self) -> None:
        unlocked = PROFILE
        locked = RuntimeProfile(**{**{f: getattr(PROFILE, f) for f in (
            "profile_id", "os", "arch", "python_abi", "python_version", "libc", "accelerator")},
            "lock_hash": "sha256:" + "a" * 64})
        self.assertNotEqual(unlocked.digest(), locked.digest(),
                            "a profile pinned to a different lock is a different profile")


class S02_T06_Traceability(unittest.TestCase):
    """[S02-T06] every S02 test ID is declared, mapped to a requirement and implemented."""

    def test_s02_ids_declared_mapped_implemented(self) -> None:
        tr = json.loads((ROOT / "configs/requirements/traceability.json").read_text(encoding="utf-8"))
        declared = set(tr["s02_tests"])
        mapped = {t for r in tr["requirements"] for t in r["test_ids"] if t.startswith("S02-")}
        self.assertEqual(mapped, declared)
        source = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "tests").rglob("test_*.py"))
        implemented = set(re.findall(r"\[(S02-T\d{2})\]", source))
        self.assertEqual(declared, implemented)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
