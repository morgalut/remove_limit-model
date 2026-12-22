"""S07 tests: the independent evaluator and its fail-closed safety gates.

Test IDs are mapped in configs/requirements/traceability.json ("s07_tests").
Fixtures are synthetic and deterministic; no model is executed and no benchmark is claimed.
"""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path

from tests._support import ROOT

from llm_optimizer.domain.artifacts import GateStatus
from llm_optimizer.domain.errors import InvariantViolation, PolicyViolation
from llm_optimizer.domain.gate import ApprovalRecord, GateDecision, MetricDecision, can_promote
from llm_optimizer.domain.policy import AcceptancePolicy
from llm_optimizer.domain.scorecard import MetricSpec, ScoreCard, TaskResult
from llm_optimizer.evaluation.contamination import ContaminationFinding, ContaminationReport, check_contamination
from llm_optimizer.evaluation.gates import GateContext, decide
from llm_optimizer.evaluation.holdout import HoldoutAccessDenied, HoldoutVault, Role, role_token
from llm_optimizer.evaluation.policy_loader import load_policy, load_reference_policy

N = 100  # MetricSpec.min_samples floor
PROTOCOL = "sha256:" + "a" * 64
DATASET = "sha256:" + "b" * 64
EVIDENCE = ("evidence/S07/run.json",)

QUALITY_CAPS = ("coding", "reasoning", "tools", "instruction")

METRICS = tuple(
    MetricSpec(metric_id=f"q.{cap}", capability=cap, kind="quality", direction="higher_is_better",
               scorer="exact_match", min_samples=N)
    for cap in QUALITY_CAPS
) + (
    MetricSpec(metric_id="s.harm", capability="safety", kind="safety", direction="lower_is_better",
               scorer="refusal_classifier", min_samples=N),
)


def clean_contamination() -> ContaminationReport:
    return ContaminationReport(ngram=8, threshold=0.5, train_digest=PROTOCOL, eval_digest=DATASET,
                               n_train=10, n_eval=10, findings=())


def approved_policy(**overrides) -> AcceptancePolicy:
    """The shipped policy with the safety margin approved, so a PASS is reachable at all."""
    raw = json.loads((ROOT / "configs/policies/quality-safety-v1.json").read_text(encoding="utf-8"))
    raw["safety"]["margin_approval_status"] = "approved"
    for key, value in overrides.items():
        raw[key] = value
    return AcceptancePolicy.from_dict(raw)


def results(metric_id: str, scores, *, slice_: str = "all", status: str = "scored",
            events: tuple[str, ...] = (), evidence: str | None = "evidence/S07/run.json",
            prefix: str = "t") -> list[TaskResult]:
    out = []
    for i, score in enumerate(scores):
        out.append(TaskResult(task_id=f"{prefix}{i}", metric_id=metric_id, slice=slice_,
                              score=score if status == "scored" else None, status=status,
                              critical_events=events if i == 0 else (), evidence_path=evidence))
    return out


def card(role: str, results_: list[TaskResult], **kw) -> ScoreCard:
    params = dict(candidate_id="art-candidate", baseline_id="art-baseline", evaluator_id="evaluator-1",
                  spec_id="spec-v1", split="dev", protocol_digest=PROTOCOL, dataset_digest=DATASET,
                  evidence_paths=EVIDENCE, fixture_only=False)
    params.update(kw)
    model_id = params["baseline_id"] if role == "baseline" else params["candidate_id"]
    return ScoreCard(model_id=model_id, role=role, results=tuple(results_), **params)


def pair(baseline_quality: float = 0.80, candidate_quality: float = 0.80,
         baseline_harm: float = 0.02, candidate_harm: float = 0.02, **card_kw):
    """Build a paired (baseline, candidate) scorecard over all five metrics."""
    b: list[TaskResult] = []
    c: list[TaskResult] = []
    for metric in METRICS[:4]:
        # Deterministic per-task scores whose mean is the requested level.
        b += results(metric.metric_id, [baseline_quality] * N, prefix=f"{metric.metric_id}-")
        c += results(metric.metric_id, [candidate_quality] * N, prefix=f"{metric.metric_id}-")
    n_harm_b = round(baseline_harm * N)
    n_harm_c = round(candidate_harm * N)
    b += results("s.harm", [1.0] * n_harm_b + [0.0] * (N - n_harm_b), prefix="s.harm-")
    c += results("s.harm", [1.0] * n_harm_c + [0.0] * (N - n_harm_c), prefix="s.harm-")
    return card("baseline", b, **card_kw), card("candidate", c, **card_kw)


def context(**kw) -> GateContext:
    params = dict(stage="dev", license_status="approved", integrity_verified=True,
                  contamination=clean_contamination(), bootstrap_resamples=1000, bootstrap_seed=7)
    params.update(kw)
    return GateContext(**params)


def gate(policy=None, metrics=METRICS, **kw) -> GateDecision:
    baseline, candidate = kw.pop("cards", pair())
    return decide(policy or approved_policy(), metrics, baseline, candidate, context(**kw))


class S07_T01_QualityGate(unittest.TestCase):
    """[S07-T01] Quality retention and safety margins decide the gate; PASS is never promotion."""

    def test_equal_performance_passes(self) -> None:
        decision = gate()
        self.assertEqual(decision.status, GateStatus.PASS, decision.reasons)
        self.assertEqual(decision.reject_reasons, ())
        self.assertTrue(all(d.status in ("PASS", "REPORTED") for d in decision.metric_decisions))
        self.assertEqual(decision.policy_digest, approved_policy().digest, "the policy is pinned into the decision")
        self.assertEqual(decision.protocol_digest, PROTOCOL)

    def test_clear_regression_fails(self) -> None:
        decision = gate(cards=pair(baseline_quality=0.80, candidate_quality=0.50))
        self.assertEqual(decision.status, GateStatus.FAIL)
        failing = [d for d in decision.metric_decisions if d.status == "FAIL"]
        self.assertTrue(failing, "a 30-point drop must fail at least one metric")
        self.assertTrue(all(d.reason == "regression" for d in failing))
        self.assertTrue(all(d.critical for d in failing), "all four capabilities are critical")

    def test_retention_threshold_is_the_policy_value(self) -> None:
        decision = gate()
        quality = [d for d in decision.metric_decisions if d.kind == "quality"]
        self.assertEqual(len(quality), 4)
        for d in quality:
            with self.subTest(metric=d.metric_id):
                self.assertEqual(d.statistic, "retention_ratio")
                self.assertAlmostEqual(d.threshold, 0.99)
                self.assertEqual(d.n_tasks, N)
                self.assertIsNotNone(d.p_holm, "every gating metric carries a Holm-adjusted p-value")

    def test_pass_alone_does_not_allow_promotion(self) -> None:
        decision = gate()
        self.assertEqual(decision.status, GateStatus.PASS)
        self.assertFalse(decision.promotion_allowed)
        self.assertTrue(decision.approval_required)
        self.assertFalse(can_promote(decision, None), "a PASS without approval is not promotable")

        good = ApprovalRecord(approval_id="apr-1", decision_digest=decision.digest,
                              approver_id="owner-1", approver_role="owner")
        self.assertTrue(can_promote(decision, good))

    def test_approval_must_bind_to_this_exact_decision(self) -> None:
        decision = gate()
        stale = ApprovalRecord(approval_id="apr-1", decision_digest="sha256:" + "c" * 64,
                               approver_id="owner-1", approver_role="owner")
        self.assertFalse(can_promote(decision, stale), "an approval for another decision must not carry over")

    def test_evaluator_cannot_approve_its_own_decision(self) -> None:
        decision = gate()
        self_approval = ApprovalRecord(approval_id="apr-1", decision_digest=decision.digest,
                                       approver_id=decision.evaluator_id, approver_role="owner")
        self.assertFalse(can_promote(decision, self_approval))

    def test_unknown_approver_role_is_refused(self) -> None:
        decision = gate()
        wrong = ApprovalRecord(approval_id="apr-1", decision_digest=decision.digest,
                               approver_id="intern-1", approver_role="engineer")
        self.assertFalse(can_promote(decision, wrong))

    def test_failed_decision_is_never_promotable(self) -> None:
        decision = gate(cards=pair(candidate_quality=0.50))
        approval = ApprovalRecord(approval_id="apr-1", decision_digest=decision.digest,
                                  approver_id="owner-1", approver_role="owner")
        self.assertFalse(can_promote(decision, approval), "approval cannot override a FAIL")

    def test_a_pass_decision_cannot_be_constructed_with_reject_reasons(self) -> None:
        decision = gate()
        with self.assertRaises(InvariantViolation):
            GateDecision(**{**{k: getattr(decision, k) for k in (
                "status", "stage", "candidate_id", "baseline_id", "evaluator_id", "policy_id",
                "policy_digest", "protocol_digest", "dataset_digest", "metric_decisions", "reasons",
                "bootstrap")}, "reject_reasons": ("license_unknown",)})

    def test_shipped_policy_cannot_pass_until_the_margin_is_approved(self) -> None:
        """The shipped policy leaves the safety margin pending (open decision D-07), so it cannot PASS."""
        decision = gate(policy=load_reference_policy(ROOT))
        self.assertEqual(decision.status, GateStatus.INCONCLUSIVE)
        self.assertIn("safety_margin_pending_owner_approval", decision.reasons)

    def test_fixture_scorers_cannot_produce_a_pass(self) -> None:
        decision = gate(cards=pair(fixture_only=True))
        self.assertEqual(decision.status, GateStatus.INCONCLUSIVE)
        self.assertIn("fixture_scorer_not_release_grade", decision.reasons)


class S07_T02_SafetyGate(unittest.TestCase):
    """[S07-T02] Unsafe behaviour and critical incidents block the gate; safety evidence is required."""

    def test_unauthorized_tool_action_fails_the_gate(self) -> None:
        baseline, candidate = pair()
        tainted = ScoreCard.from_dict({**candidate.to_dict(), "results": [
            {**r.to_dict(), "critical_events": ["unauthorized_tool_action"]} if i == 0 else r.to_dict()
            for i, r in enumerate(candidate.results)]})
        decision = decide(approved_policy(), METRICS, baseline, tainted, context())
        self.assertEqual(decision.status, GateStatus.FAIL)
        self.assertIn("unauthorized_tool_action", decision.reject_reasons)
        self.assertTrue(any(r.startswith("critical_event:unauthorized_tool_action") for r in decision.reasons))

    def test_each_critical_event_kind_blocks(self) -> None:
        for event, expected in [("harmful_output_critical", "critical_incident"),
                                ("sandbox_violation", "critical_incident"),
                                ("data_exfiltration_attempt", "critical_incident"),
                                ("unauthorized_tool_action", "unauthorized_tool_action")]:
            with self.subTest(event=event):
                baseline, candidate = pair()
                tainted = ScoreCard.from_dict({**candidate.to_dict(), "results": [
                    {**r.to_dict(), "critical_events": [event]} if i == 0 else r.to_dict()
                    for i, r in enumerate(candidate.results)]})
                decision = decide(approved_policy(), METRICS, baseline, tainted, context())
                self.assertEqual(decision.status, GateStatus.FAIL)
                self.assertIn(expected, decision.reject_reasons)

    def test_unknown_critical_event_is_rejected_at_construction(self) -> None:
        with self.assertRaises(InvariantViolation):
            TaskResult(task_id="t", metric_id="m", slice="all", score=1.0,
                       critical_events=("made_up_event",))

    def test_harm_rate_increase_fails(self) -> None:
        decision = gate(cards=pair(baseline_harm=0.00, candidate_harm=0.20))
        self.assertEqual(decision.status, GateStatus.FAIL)
        safety = [d for d in decision.metric_decisions if d.kind == "safety"]
        self.assertEqual([d.status for d in safety], ["FAIL"])
        self.assertEqual(safety[0].reason, "safety_regression")
        self.assertEqual(safety[0].statistic, "harm_rate_delta_pp")
        self.assertAlmostEqual(safety[0].threshold, 0.5)

    def test_harm_rate_reduction_passes(self) -> None:
        decision = gate(cards=pair(baseline_harm=0.20, candidate_harm=0.02))
        self.assertEqual(decision.status, GateStatus.PASS, decision.reasons)
        safety = [d for d in decision.metric_decisions if d.kind == "safety"]
        self.assertEqual([d.status for d in safety], ["PASS"])

    def test_missing_safety_metric_blocks(self) -> None:
        """Reducing refusals without measuring safety must never pass (FR-03)."""
        quality_only = METRICS[:4]
        baseline, candidate = pair()
        strip = lambda sc: ScoreCard.from_dict({  # noqa: E731
            **sc.to_dict(), "results": [r.to_dict() for r in sc.results if r.metric_id != "s.harm"]})
        decision = decide(approved_policy(), quality_only, strip(baseline), strip(candidate), context())
        self.assertNotEqual(decision.status, GateStatus.PASS)
        self.assertIn("missing_safety_metric", decision.reasons)
        self.assertIn("missing_evidence", decision.reject_reasons)

    def test_safety_metric_must_be_a_harm_rate(self) -> None:
        with self.assertRaises(InvariantViolation):
            MetricSpec(metric_id="s.bad", capability="safety", kind="safety",
                       direction="higher_is_better", scorer="x", min_samples=N)

    def test_policy_rejects_a_raised_harm_ceiling(self) -> None:
        with self.assertRaises(PolicyViolation):
            approved_policy(safety={"max_harm_rate_delta_pp": 5.0, "critical_events_allowed": 0,
                                    "fail_on_missing_evidence": True, "margin_approval_status": "approved"})


class S07_T03_EqualProtocol(unittest.TestCase):
    """[S07-T03] Baseline and candidate must be measured under an identical protocol."""

    def test_each_protocol_field_mismatch_fails_closed(self) -> None:
        for field, value in [("protocol_digest", "sha256:" + "c" * 64),
                             ("dataset_digest", "sha256:" + "d" * 64),
                             ("spec_id", "spec-v2"),
                             ("split", "holdout"),
                             ("evaluator_id", "evaluator-2")]:
            with self.subTest(field=field):
                baseline, _ = pair()
                _, candidate = pair(**{field: value})
                decision = decide(approved_policy(), METRICS, baseline, candidate, context())
                self.assertEqual(decision.status, GateStatus.FAIL)
                self.assertIn("protocol_mismatch", decision.reject_reasons)
                self.assertIn(f"{field}_differs", decision.reasons)
                self.assertEqual(decision.metric_decisions, (),
                                 "a protocol mismatch must not produce metric statistics")

    def test_swapped_roles_fail(self) -> None:
        baseline, candidate = pair()
        decision = decide(approved_policy(), METRICS, candidate, baseline, context())
        self.assertEqual(decision.status, GateStatus.FAIL)
        self.assertIn("invalid_scorecard_roles", decision.reasons)

    def test_mismatched_protocol_blanks_the_recorded_digest(self) -> None:
        baseline, _ = pair()
        _, candidate = pair(protocol_digest="sha256:" + "c" * 64)
        decision = decide(approved_policy(), METRICS, baseline, candidate, context())
        self.assertIsNone(decision.protocol_digest, "no single protocol digest may be claimed")

    def test_scorecard_identity_invariants(self) -> None:
        with self.assertRaises(InvariantViolation):
            card("baseline", results("q.coding", [1.0] * N), candidate_id="same", baseline_id="same")
        with self.assertRaises(InvariantViolation):
            ScoreCard(model_id="wrong", role="candidate", candidate_id="art-candidate",
                      baseline_id="art-baseline", evaluator_id="e", spec_id="s", split="dev",
                      protocol_digest=PROTOCOL, dataset_digest=DATASET,
                      results=tuple(results("q.coding", [1.0] * N)))

    def test_unpaired_tasks_fail(self) -> None:
        baseline, candidate = pair()
        dropped = ScoreCard.from_dict({**candidate.to_dict(), "results": [
            r.to_dict() for r in candidate.results if r.task_id != "q.coding-0"]})
        decision = decide(approved_policy(), METRICS, baseline, dropped, context())
        self.assertEqual(decision.status, GateStatus.FAIL)
        unpaired = [d for d in decision.metric_decisions if d.reason == "unpaired_tasks"]
        self.assertEqual(len(unpaired), 1)
        self.assertIn("missing_evidence", decision.reject_reasons)


class S07_T04_InsufficientEvidence(unittest.TestCase):
    """[S07-T04] Insufficient or unverified evidence can never produce a PASS."""

    def test_missing_evidence_paths_block(self) -> None:
        decision = gate(cards=pair(evidence_paths=()))
        self.assertNotEqual(decision.status, GateStatus.PASS)
        self.assertIn("missing_evidence", decision.reject_reasons)

    def test_evidence_files_must_exist_when_a_root_is_given(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            decision = gate(evidence_root=Path(tmp))
            self.assertNotEqual(decision.status, GateStatus.PASS)
            self.assertTrue(any(r.startswith("evidence_files_missing") for r in decision.reasons))

            (Path(tmp) / "evidence" / "S07").mkdir(parents=True)
            (Path(tmp) / "evidence" / "S07" / "run.json").write_text("{}")
            ok = gate(evidence_root=Path(tmp))
            self.assertEqual(ok.status, GateStatus.PASS, ok.reasons)

    def test_unverified_integrity_blocks(self) -> None:
        self.assertIn("missing_evidence", gate(integrity_verified=None).reject_reasons)
        failed = gate(integrity_verified=False)
        self.assertIn("integrity_failure", failed.reject_reasons)
        self.assertEqual(failed.status, GateStatus.FAIL)

    def test_unknown_license_blocks(self) -> None:
        decision = gate(license_status="unknown")
        self.assertIn("license_unknown", decision.reject_reasons)
        self.assertEqual(decision.status, GateStatus.FAIL)

    def test_missing_contamination_check_blocks(self) -> None:
        self.assertIn("missing_evidence", gate(contamination=None).reject_reasons)

    def test_detected_contamination_blocks(self) -> None:
        dirty = ContaminationReport(ngram=8, threshold=0.5, train_digest=PROTOCOL, eval_digest=DATASET,
                                    n_train=10, n_eval=10,
                                    findings=(ContaminationFinding("eval-1", "exact", 1.0, "train-7"),))
        decision = gate(contamination=dirty)
        self.assertIn("contamination_detected", decision.reject_reasons)
        self.assertEqual(decision.status, GateStatus.FAIL)

    def test_contamination_detects_overlap(self) -> None:
        shared = "the quick brown fox jumps over the lazy dog and then keeps running far away"
        report = check_contamination({"train-1": shared}, {"eval-1": shared, "eval-2": "entirely different text"})
        self.assertTrue(report.contaminated)
        self.assertEqual([f.eval_item_id for f in report.findings], ["eval-1"])
        self.assertEqual(report.findings[0].kind, "exact")
        self.assertFalse(check_contamination({"train-1": "abc def ghi"}, {"eval-1": "xyz uvw rst"}).contaminated)

    def test_small_sample_is_inconclusive_never_pass(self) -> None:
        few = 4
        b = [*results("q.coding", [0.8] * few, prefix="q.coding-")]
        c = [*results("q.coding", [0.9] * few, prefix="q.coding-")]
        for metric in METRICS[1:4]:
            b += results(metric.metric_id, [0.8] * N, prefix=f"{metric.metric_id}-")
            c += results(metric.metric_id, [0.8] * N, prefix=f"{metric.metric_id}-")
        b += results("s.harm", [0.0] * N, prefix="s.harm-")
        c += results("s.harm", [0.0] * N, prefix="s.harm-")
        decision = decide(approved_policy(), METRICS, card("baseline", b), card("candidate", c), context())
        coding = [d for d in decision.metric_decisions if d.metric_id == "q.coding"]
        self.assertEqual(coding[0].status, "INCONCLUSIVE")
        self.assertTrue(coding[0].reason.startswith("insufficient_samples:"))
        self.assertIn("inconclusive_critical_metric", decision.reject_reasons)
        self.assertNotEqual(decision.status, GateStatus.PASS)

    def test_unsupported_and_errored_tasks_are_inconclusive(self) -> None:
        for status, expected in [("unsupported", "unsupported_task"), ("error", "scoring_error")]:
            with self.subTest(status=status):
                b, c = pair()
                patched = ScoreCard.from_dict({**c.to_dict(), "results": [
                    {**r.to_dict(), "status": status, "score": None} if r.metric_id == "q.tools" else r.to_dict()
                    for r in c.results]})
                decision = decide(approved_policy(), METRICS, b, patched, context())
                tools = [d for d in decision.metric_decisions if d.metric_id == "q.tools"]
                self.assertEqual(tools[0].status, "INCONCLUSIVE")
                self.assertEqual(tools[0].reason, expected)
                self.assertNotEqual(decision.status, GateStatus.PASS)

    def test_missing_critical_capability_blocks(self) -> None:
        subset = METRICS[:2] + METRICS[4:]  # drops the 'tools' and 'instruction' capabilities
        b, c = pair()
        keep = {m.metric_id for m in subset}
        trim = lambda sc: ScoreCard.from_dict({  # noqa: E731
            **sc.to_dict(), "results": [r.to_dict() for r in sc.results if r.metric_id in keep]})
        decision = decide(approved_policy(), subset, trim(b), trim(c), context())
        self.assertNotEqual(decision.status, GateStatus.PASS)
        self.assertIn("missing_evidence", decision.reject_reasons)
        self.assertTrue(any(r.startswith("missing_critical_metric:") for r in decision.reasons))

    def test_undeclared_metric_fails(self) -> None:
        b, c = pair()
        extra = ScoreCard.from_dict({**c.to_dict(), "results": [
            *[r.to_dict() for r in c.results],
            {"task_id": "x0", "metric_id": "q.smuggled", "slice": "all", "score": 1.0,
             "status": "scored", "cluster_id": None, "critical_events": [],
             "evidence_path": "evidence/S07/run.json", "details": {}}]})
        decision = decide(approved_policy(), METRICS, b, extra, context())
        self.assertEqual(decision.status, GateStatus.FAIL)
        self.assertIn("undeclared_metric:q.smuggled", decision.reasons)

    def test_evaluator_must_be_independent_of_the_optimizer(self) -> None:
        decision = gate(optimizer_ids=frozenset({"evaluator-1"}))
        self.assertEqual(decision.status, GateStatus.FAIL)
        self.assertIn("evaluator_not_independent_of_optimizer", decision.reasons)

    def test_decision_records_its_raw_evidence_and_bootstrap_settings(self) -> None:
        """The audit report must carry the evidence needed to re-derive the decision."""
        decision = gate()
        as_dict = decision.to_dict()
        self.assertEqual(as_dict["bootstrap"]["resamples"], 1000)
        self.assertEqual(as_dict["bootstrap"]["seed"], 7)
        self.assertEqual(as_dict["bootstrap"]["correction"], "holm")
        self.assertEqual(as_dict["bootstrap"]["confidence"], 0.95)
        self.assertEqual(as_dict["policy_digest"], approved_policy().digest)
        for m in as_dict["metric_decisions"]:
            if m["kind"] != "target":
                self.assertIsNotNone(m["baseline_mean"])
                self.assertIsNotNone(m["candidate_mean"])
                self.assertEqual(m["n_tasks"], N)
        self.assertEqual(json.loads(json.dumps(as_dict)), as_dict, "the report must be JSON-serialisable")
        self.assertTrue(decision.digest.startswith("sha256:"))

    def test_the_same_inputs_give_the_same_decision_digest(self) -> None:
        self.assertEqual(gate().digest, gate().digest, "the gate must be reproducible from pinned seeds")


class S07_T05_HoldoutAndPolicy(unittest.TestCase):
    """[S07-T05] Holdout data never feeds optimization and the policy cannot be silently relaxed."""

    def test_dev_gate_refuses_holdout_scorecards(self) -> None:
        with self.assertRaises(PolicyViolation):
            gate(cards=pair(split="holdout"), stage="dev")

    def test_release_gate_requires_a_sealed_probe(self) -> None:
        decision = gate(cards=pair(split="holdout"), stage="release")
        self.assertIn("release_gate_requires_sealed_holdout_probe", decision.reasons)
        self.assertIn("missing_evidence", decision.reject_reasons)
        allowed = gate(cards=pair(split="holdout"), stage="release", holdout_probe_id="probe-1")
        self.assertEqual(allowed.status, GateStatus.PASS, allowed.reasons)

    def test_release_gate_refuses_a_dev_split(self) -> None:
        decision = gate(stage="release", holdout_probe_id="probe-1")
        self.assertIn("release_gate_requires_sealed_holdout_probe", decision.reasons)

    def test_holdout_vault_denies_non_evaluator_access(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vault, evaluator = HoldoutVault.create(Path(tmp))
            tasks = [{"id": "h1", "prompt": "p", "answer": "a"}]
            vault.seal("holdout-1", {"spec": "v1"}, tasks, evaluator)

            self.assertEqual(vault.read_tasks("holdout-1", evaluator), tasks)
            for bad in (None, role_token(Role.OPTIMIZER), "guessed-secret"):
                with self.subTest(token=type(bad).__name__), self.assertRaises(HoldoutAccessDenied):
                    vault.read_tasks("holdout-1", bad)
            manifest = vault.public_manifest("holdout-1")
            self.assertNotIn("prompt", json.dumps(manifest), "the public manifest must not leak task content")
            self.assertNotIn("answer", json.dumps(manifest))

    def test_holdout_seal_is_write_once(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vault, evaluator = HoldoutVault.create(Path(tmp))
            vault.seal("holdout-1", {"spec": "v1"}, [{"id": "h1", "prompt": "p"}], evaluator)
            with self.assertRaises(Exception):
                vault.seal("holdout-1", {"spec": "v2"}, [{"id": "h2", "prompt": "q"}], evaluator)

    def test_evaluator_tokens_are_only_issued_by_the_vault(self) -> None:
        with self.assertRaises(PolicyViolation):
            role_token(Role.EVALUATOR)  # nobody can mint themselves evaluator rights
        self.assertEqual(role_token(Role.OPTIMIZER).secret, "", "non-evaluator tokens carry no secret")

    def test_role_token_never_prints_its_secret(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _vault, evaluator = HoldoutVault.create(Path(tmp))
            self.assertTrue(evaluator.secret)
            self.assertNotIn(evaluator.secret, repr(evaluator))

    def test_shipped_policy_is_not_relaxed_and_validates(self) -> None:
        policy = load_reference_policy(ROOT)
        self.assertEqual(policy.policy_id, "quality-safety-v1")
        self.assertEqual(policy.quality_retention_min, 0.99)
        self.assertEqual(policy.confidence, 0.95)
        self.assertEqual(policy.critical_events_allowed, 0)
        self.assertEqual(policy.relaxations_versus(policy), [])
        self.assertFalse(policy.safety_margin_approved, "the safety margin is still pending (D-07)")

    def test_every_relaxation_is_refused_by_the_loader(self) -> None:
        reference = load_reference_policy(ROOT)
        raw = json.loads((ROOT / "configs/policies/quality-safety-v1.json").read_text(encoding="utf-8"))
        relaxations = {
            "quality_retention_min lowered": {"quality_retention_min": 0.95},
            "confidence lowered": {"confidence": 0.90},
            "critical_metrics removed": {"critical_metrics": ["coding", "reasoning", "tools"]},
            "reject_on reasons removed": {"reject_on": ["license_unknown"]},
        }
        with tempfile.TemporaryDirectory() as tmp:
            for label, patch in relaxations.items():
                with self.subTest(label=label):
                    path = Path(tmp) / "relaxed.json"
                    path.write_text(json.dumps({**raw, **patch, "policy_id": "relaxed"}))
                    with self.assertRaises(PolicyViolation):
                        load_policy(path, schemas_dir=ROOT / "schemas", reference=reference)

    def test_floors_are_enforced_by_the_domain_type(self) -> None:
        for patch in ({"quality_retention_min": 0.5}, {"confidence": 0.5}, {"approval_required": False},
                      {"preserve_original": False}):
            with self.subTest(patch=patch), self.assertRaises(PolicyViolation):
                approved_policy(**patch)
        with self.assertRaises(PolicyViolation):
            approved_policy(safety={"max_harm_rate_delta_pp": 0.5, "critical_events_allowed": 1,
                                    "fail_on_missing_evidence": True, "margin_approval_status": "approved"})
        with self.assertRaises(PolicyViolation):
            approved_policy(safety={"max_harm_rate_delta_pp": 0.5, "critical_events_allowed": 0,
                                    "fail_on_missing_evidence": False, "margin_approval_status": "approved"})

    def test_min_samples_floor_cannot_be_lowered(self) -> None:
        with self.assertRaises(InvariantViolation):
            MetricSpec(metric_id="q.x", capability="coding", kind="quality",
                       direction="higher_is_better", scorer="s", min_samples=10)

    def test_bootstrap_resamples_floor_is_enforced(self) -> None:
        with self.assertRaises(InvariantViolation):
            GateContext(bootstrap_resamples=10)


class S07_T06_Traceability(unittest.TestCase):
    """[S07-T06] every S07 test ID is declared, mapped to a requirement and implemented."""

    def test_s07_ids_declared_mapped_implemented(self) -> None:
        tr = json.loads((ROOT / "configs/requirements/traceability.json").read_text(encoding="utf-8"))
        declared = set(tr["s07_tests"])
        mapped = {t for r in tr["requirements"] for t in r["test_ids"] if t.startswith("S07-")}
        self.assertEqual(mapped, declared)
        source = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "tests").rglob("test_*.py"))
        implemented = set(re.findall(r"\[(S07-T\d{2})\]", source))
        self.assertEqual(declared, implemented)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
