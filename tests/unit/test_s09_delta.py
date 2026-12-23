"""S09 tests: the delta manager and compatibility analyzer.

Test IDs are declared in docs/stages/S09/test_ids.json and mapped in
configs/requirements/traceability.json ("s09_tests", merged by the stage lead).

Every fixture is synthetic and deterministic. No model is loaded, no tensor library is imported and
no GPU is used — none exists on this host — so nothing here claims a measured merge. The tensors are
plain Python lists of floats, which is exactly what the production path streams in from a worker
subprocess.
"""

from __future__ import annotations

import ast
import copy
import json
import math
import re
import unittest
from pathlib import Path

from tests._support import ROOT

from llm_optimizer.domain.delta import (
    DELTA_MANIFEST_SCHEMA_VERSION,
    BaseModelProfile,
    DeltaIntegrityError,
    DeltaKind,
    DeltaManifest,
    DeltaReason,
    DeltaRejected,
    DType,
    ReasonDetail,
    ReconstructionCheck,
    ReconstructionMode,
    StatMode,
    TensorDelta,
    TensorSpec,
    UnsupportedRepresentation,
    merge_dtype,
    worst_reconstruction,
)
from llm_optimizer.domain.errors import InvariantViolation, ReasonCode, is_retryable
from llm_optimizer.domain.resources import EstimateSource, WorkloadClass
from llm_optimizer.infrastructure.fusion.compatibility import (
    CompatibilityVerdict,
    check_against_base,
    check_pair,
    compatibility_matrix,
    delta_inventory,
    estimate_resources,
)
from llm_optimizer.infrastructure.fusion.conflict import (
    ConflictReport,
    conflict_document,
    conflict_report,
    conflict_reports,
)
from llm_optimizer.infrastructure.fusion.delta_manifest import (
    apply_delta,
    build_delta_manifest,
    delta_kind_for_source,
    load_manifest_document,
    manifest_document,
    reconstruct_all,
    tensor_delta_from_values,
    tensor_digest,
    validate_manifest_document,
    verify_reconstruction,
)

SCHEMAS = ROOT / "schemas"

ARCH = "tiny-decoder-v1"
VOCAB = 8
EMBED = "model.embed_tokens.weight"
HEAD = "lm_head.weight"
MLP0 = "model.layers.0.mlp.weight"
MLP1 = "model.layers.1.mlp.weight"


def dig(char: str) -> str:
    return "sha256:" + char * 64


BASE_DIGEST = dig("b")
TOKENIZER = dig("7")
OTHER_BASE = dig("9")


def base_profile(*, tied: bool = False, tying_verified: bool = False, vocab: int = VOCAB,
                 architecture: str = ARCH, base_id: str = "art-base",
                 base_digest: str = BASE_DIGEST, tokenizer: str = TOKENIZER,
                 dtypes: dict[str, DType] | None = None) -> BaseModelProfile:
    """A four-tensor synthetic base. Embedding and head are tied only when asked for."""
    dtypes = dtypes or {}
    specs = {
        EMBED: TensorSpec(EMBED, (VOCAB, 4), dtypes.get(EMBED, DType.FP32)),
        HEAD: TensorSpec(HEAD, (VOCAB, 4), dtypes.get(HEAD, DType.FP32)),
        MLP0: TensorSpec(MLP0, (4, 4), dtypes.get(MLP0, DType.FP32)),
        MLP1: TensorSpec(MLP1, (4, 4), dtypes.get(MLP1, DType.FP32)),
    }
    return BaseModelProfile(
        base_id=base_id, base_digest=base_digest, architecture=architecture, vocab_size=vocab,
        tokenizer_digest=tokenizer, tensors=specs,
        tied_groups=((HEAD, EMBED),) if tied else (), tying_verified=tying_verified)


def td(name: str = MLP0, *, shape: tuple[int, ...] = (4, 4), dtype: DType = DType.FP32,
       **overrides) -> TensorDelta:
    params = dict(delta_digest=dig("1"), nonzero_count=4, l2_norm=2.0, max_abs=1.0, sum_abs=4.0)
    params.update(overrides)
    return TensorDelta(name=name, shape=shape, dtype=dtype, **params)


def manifest(delta_id: str = "dlt-a", tensors=None, **overrides) -> DeltaManifest:
    params = dict(
        kind=DeltaKind.WEIGHT_DIFF, base_id="art-base", base_digest=BASE_DIGEST, architecture=ARCH,
        vocab_size=VOCAB, tokenizer_digest=TOKENIZER, candidate_id=f"art-{delta_id}",
        candidate_digest=dig("c"), produced_by="trl_peft@abc1234",
    )
    params.update(overrides)
    if tensors is None:
        tensors = (td(),)
    return DeltaManifest(delta_id=delta_id, tensors=tuple(tensors), **params)


def ramp(n: int, start: float = 0.5, step: float = 0.25) -> list[float]:
    """Dyadic values, so that ``base + (candidate - base) == candidate`` holds exactly."""
    return [start + i * step for i in range(n)]


def shifted(values: list[float], delta: float) -> list[float]:
    return [v + delta for v in values]


class OneShot:
    """An iterable that refuses to be iterated twice: proof the producer makes a single pass."""

    def __init__(self, values) -> None:
        self._values = list(values)
        self.iterations = 0

    def __iter__(self):
        self.iterations += 1
        if self.iterations > 1:
            raise AssertionError("values were iterated more than once; this is not streaming")
        return iter(self._values)


# ======================================================================================= T01


class S09_T01_DeltaManifest(unittest.TestCase):
    """[S09-T01] A delta manifest is streamable per-tensor metadata with a stable identity: it holds
    statistics and digests but never tensor values, it is produced in one pass over values it does
    not keep, unchanged tensors are dropped, sampled statistics declare themselves, and the digest
    covers every meaningful field while ignoring prose."""

    def test_metadata_only_no_values(self) -> None:
        doc = manifest().to_dict()
        text = json.dumps(doc)
        self.assertNotIn("values", text)
        for tensor in doc["tensors"]:
            self.assertEqual(
                set(tensor),
                {"name", "shape", "dtype", "delta_digest", "nonzero_count", "l2_norm", "max_abs",
                 "sum_abs", "non_finite_count", "stat_mode", "sampled_elements", "base_digest",
                 "result_digest"})

    def test_derived_sizes_and_sparsity(self) -> None:
        delta = td(nonzero_count=4)
        self.assertEqual(delta.element_count, 16)
        self.assertEqual(delta.nbytes, 16 * 4)
        self.assertAlmostEqual(delta.sparsity, 0.75)
        self.assertTrue(td(nonzero_count=0).is_noop)
        self.assertFalse(td(nonzero_count=1).is_noop)

    def test_digest_ignores_notes_only(self) -> None:
        plain = manifest(notes=None)
        prose = manifest(notes="an explanation that must not fork identity")
        self.assertEqual(plain.digest, prose.digest)
        self.assertEqual(plain.delta_key, prose.delta_key)
        self.assertTrue(plain.delta_key.startswith("dlt-"))

    def test_every_meaningful_field_changes_identity(self) -> None:
        baseline = manifest().digest
        variants = [
            manifest(kind=DeltaKind.LORA_ADAPTER, source_format="peft_lora"),
            manifest(base_id="art-other"),
            manifest(base_digest=OTHER_BASE),
            manifest(architecture="other-arch"),
            manifest(vocab_size=VOCAB + 1),
            manifest(tokenizer_digest=dig("8")),
            manifest(candidate_id="art-other-candidate"),
            manifest(candidate_digest=dig("d")),
            manifest(produced_by="trl_peft@deadbee"),
            manifest(tying_verified=True),
            manifest(tensors=(td(nonzero_count=5),)),
            manifest(tensors=(td(name=MLP1),)),
            manifest(delta_id="dlt-b"),
        ]
        digests = {v.digest for v in variants}
        self.assertNotIn(baseline, digests)
        self.assertEqual(len(digests), len(variants), "two variants collided on one digest")

    def test_tensors_sorted_unique_and_non_empty(self) -> None:
        with self.assertRaises(InvariantViolation):
            manifest(tensors=(td(name=MLP1), td(name=MLP0)))
        with self.assertRaises(InvariantViolation):
            manifest(tensors=(td(name=MLP0), td(name=MLP0)))
        with self.assertRaises(InvariantViolation):
            manifest(tensors=())

    def test_candidate_equal_to_base_is_not_a_delta(self) -> None:
        with self.assertRaises(InvariantViolation):
            manifest(candidate_digest=BASE_DIGEST)

    def test_non_finite_statistic_is_not_representable(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(InvariantViolation):
                td(l2_norm=bad)
        with self.assertRaises(InvariantViolation):
            td(max_abs=-1.0)
        with self.assertRaises(InvariantViolation):
            td(nonzero_count=17)  # more non-zeros than elements

    def test_sampled_statistics_declare_their_population(self) -> None:
        with self.assertRaises(InvariantViolation):
            td(stat_mode=StatMode.SAMPLED)  # no sampled_elements
        with self.assertRaises(InvariantViolation):
            td(sampled_elements=4)  # exact must not claim a sample
        with self.assertRaises(InvariantViolation):
            td(stat_mode=StatMode.SAMPLED, sampled_elements=99)
        sampled = td(stat_mode=StatMode.SAMPLED, sampled_elements=8, nonzero_count=2)
        self.assertAlmostEqual(sampled.sparsity, 0.75)  # over the sampled population
        self.assertFalse(sampled.is_noop)  # a sample can never prove "nothing changed"

    def test_producer_makes_a_single_pass(self) -> None:
        spec = TensorSpec(MLP0, (4, 4), DType.FP32)
        base, cand = ramp(16), shifted(ramp(16), 0.125)
        one_base, one_cand = OneShot(base), OneShot(cand)
        streamed = tensor_delta_from_values(spec, one_base, one_cand)
        listed = tensor_delta_from_values(spec, base, cand)
        self.assertEqual(one_base.iterations, 1)
        self.assertEqual(one_cand.iterations, 1)
        self.assertEqual(streamed.to_dict(), listed.to_dict())
        self.assertEqual(streamed.nonzero_count, 16)
        self.assertAlmostEqual(streamed.max_abs, 0.125)
        self.assertAlmostEqual(streamed.l2_norm, math.sqrt(16 * 0.125 ** 2))

    def test_digest_binds_name_shape_and_dtype(self) -> None:
        values = ramp(16)
        a, _ = tensor_digest(MLP0, (4, 4), DType.FP32, values)
        self.assertNotEqual(a, tensor_digest(MLP1, (4, 4), DType.FP32, values)[0])
        self.assertNotEqual(a, tensor_digest(MLP0, (16,), DType.FP32, values)[0])
        self.assertNotEqual(a, tensor_digest(MLP0, (4, 4), DType.FP16, values)[0])
        self.assertEqual(a, tensor_digest(MLP0, (4, 4), DType.FP32, iter(values))[0])

    def test_signed_zero_does_not_fork_a_digest(self) -> None:
        plus, _ = tensor_digest(MLP0, (2,), DType.FP32, [0.0, 1.0])
        minus, _ = tensor_digest(MLP0, (2,), DType.FP32, [-0.0, 1.0])
        self.assertEqual(plus, minus)

    def test_builder_drops_unchanged_tensors(self) -> None:
        base = base_profile()
        streams = [
            (MLP0, ramp(16), shifted(ramp(16), 0.25)),
            (MLP1, ramp(16), ramp(16)),  # unchanged
        ]
        built = build_delta_manifest(base, delta_id="dlt-x", candidate_id="art-x",
                                     candidate_digest=dig("c"), tensor_streams=streams)
        self.assertEqual([t.name for t in built.tensors], [MLP0])
        kept = build_delta_manifest(base, delta_id="dlt-x", candidate_id="art-x",
                                    candidate_digest=dig("c"), tensor_streams=[
                                        (MLP0, ramp(16), shifted(ramp(16), 0.25)),
                                        (MLP1, ramp(16), ramp(16))],
                                    include_unchanged=True)
        self.assertEqual([t.name for t in kept.tensors], sorted([MLP0, MLP1]))
        self.assertTrue(kept.by_name[MLP1].is_noop)

    def test_sampled_mode_marks_the_whole_manifest(self) -> None:
        base = base_profile()
        built = build_delta_manifest(base, delta_id="dlt-s", candidate_id="art-s",
                                     candidate_digest=dig("c"), max_samples=4,
                                     tensor_streams=[(MLP0, ramp(16), shifted(ramp(16), 0.25))])
        self.assertIs(built.stat_mode, StatMode.SAMPLED)
        self.assertEqual(built.by_name[MLP0].sampled_elements, 4)
        self.assertIs(manifest().stat_mode, StatMode.EXACT)

    def test_document_round_trip(self) -> None:
        original = manifest(tensors=(td(name=MLP0), td(name=MLP1, nonzero_count=2)))
        rebuilt = DeltaManifest.from_dict(original.to_dict())
        self.assertEqual(rebuilt.to_dict(), original.to_dict())
        self.assertEqual(rebuilt.digest, original.digest)
        self.assertEqual(rebuilt.delta_bytes, 2 * 16 * 4)
        self.assertEqual(rebuilt.changed_bytes, (4 + 2) * 4)


# ======================================================================================= T02


class S09_T02_UnsupportedRepresentation(unittest.TestCase):
    """[S09-T02] Conversion is validated and anything unrepresentable is refused by name: unknown or
    executable containers, undeclared or unvalidated quantisation, runtime-only steering vectors,
    tensors the base does not have, shape and stream-length disagreements, an empty delta, non-finite
    values, and a manifest document whose recorded digest no longer matches its content."""

    def test_supported_containers_map_to_fusable_kinds(self) -> None:
        self.assertIs(delta_kind_for_source("safetensors"), DeltaKind.WEIGHT_DIFF)
        self.assertIs(delta_kind_for_source("peft_lora"), DeltaKind.LORA_ADAPTER)

    def test_runtime_only_vector_is_refused(self) -> None:
        with self.assertRaises(UnsupportedRepresentation) as ctx:
            delta_kind_for_source("steering_vector")
        self.assertIs(ctx.exception.reason, DeltaReason.RUNTIME_ONLY_VECTOR)
        self.assertIn("not weights", str(ctx.exception))

    def test_quantised_container_needs_a_validated_scheme(self) -> None:
        for quant in (None, "q4_k_m", "awq-4bit"):
            with self.assertRaises(UnsupportedRepresentation) as ctx:
                delta_kind_for_source("gguf", quantization=quant)
            self.assertIs(ctx.exception.reason, DeltaReason.UNKNOWN_QUANTIZATION)

    def test_quantisation_declared_on_a_plain_container_is_still_refused(self) -> None:
        with self.assertRaises(UnsupportedRepresentation) as ctx:
            delta_kind_for_source("safetensors", quantization="int8-dynamic")
        self.assertIs(ctx.exception.reason, DeltaReason.UNKNOWN_QUANTIZATION)

    def test_executable_and_unknown_containers_are_refused(self) -> None:
        for fmt in ("pytorch_pickle", "ckpt", "", "SAFETENSORS"):
            with self.assertRaises(UnsupportedRepresentation) as ctx:
                delta_kind_for_source(fmt)
            self.assertIs(ctx.exception.reason, DeltaReason.UNSUPPORTED_SOURCE_FORMAT)

    def test_unknown_tensor_is_refused(self) -> None:
        with self.assertRaises(UnsupportedRepresentation) as ctx:
            build_delta_manifest(base_profile(), delta_id="d", candidate_id="c",
                                 candidate_digest=dig("c"),
                                 tensor_streams=[("model.layers.9.mlp.weight", ramp(16), ramp(16))])
        self.assertIs(ctx.exception.reason, DeltaReason.UNKNOWN_TENSOR)

    def test_stream_length_disagreements_are_refused(self) -> None:
        spec = TensorSpec(MLP0, (4, 4), DType.FP32)
        for base_values, cand_values in ((ramp(15), ramp(16)), (ramp(16), ramp(15)),
                                         (ramp(17), ramp(17)), (ramp(15), ramp(15))):
            with self.assertRaises(DeltaRejected) as ctx:
                tensor_delta_from_values(spec, base_values, cand_values)
            self.assertIs(ctx.exception.reason, DeltaReason.SHAPE_MISMATCH)

    def test_a_candidate_that_changes_nothing_is_refused(self) -> None:
        with self.assertRaises(UnsupportedRepresentation) as ctx:
            build_delta_manifest(base_profile(), delta_id="d", candidate_id="c",
                                 candidate_digest=dig("c"),
                                 tensor_streams=[(MLP0, ramp(16), ramp(16))])
        self.assertIs(ctx.exception.reason, DeltaReason.EMPTY_DELTA)

    def test_non_finite_values_are_rejected_by_default(self) -> None:
        spec = TensorSpec(MLP0, (2,), DType.FP32)
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(DeltaIntegrityError) as ctx:
                tensor_delta_from_values(spec, [1.0, 1.0], [1.0, bad])
            self.assertIs(ctx.exception.reason, DeltaReason.NON_FINITE_STATISTICS)
            self.assertIs(ctx.exception.reason_code, ReasonCode.INTEGRITY_ERROR)

    def test_non_finite_values_can_be_recorded_for_the_inventory(self) -> None:
        spec = TensorSpec(MLP0, (3,), DType.FP32)
        delta = tensor_delta_from_values(spec, [1.0, 1.0, 1.0], [1.5, float("nan"), float("inf")],
                                        on_non_finite="record")
        self.assertEqual(delta.non_finite_count, 2)
        self.assertFalse(delta.is_finite)
        self.assertAlmostEqual(delta.max_abs, 0.5)  # norms cover the finite elements only
        self.assertAlmostEqual(delta.l2_norm, 0.5)

    def test_subtraction_overflow_is_an_integrity_failure_not_a_number(self) -> None:
        spec = TensorSpec(MLP0, (1,), DType.FP32)
        with self.assertRaises(DeltaIntegrityError):
            tensor_delta_from_values(spec, [-1.7e308], [1.7e308])

    def test_invalid_on_non_finite_mode_is_a_programming_error(self) -> None:
        with self.assertRaises(InvariantViolation):
            tensor_delta_from_values(TensorSpec(MLP0, (1,), DType.FP32), [0.0], [1.0],
                                     on_non_finite="ignore")

    def test_document_digest_mismatch_is_an_integrity_failure(self) -> None:
        doc = manifest_document(manifest())
        self.assertEqual(load_manifest_document(doc).digest, doc["manifest_digest"])
        tampered = copy.deepcopy(doc)
        tampered["tensors"][0]["l2_norm"] = 99.0
        with self.assertRaises(DeltaIntegrityError) as ctx:
            load_manifest_document(tampered)
        self.assertIs(ctx.exception.reason, DeltaReason.DIGEST_MISMATCH)

    def test_unsupported_schema_version_is_refused(self) -> None:
        doc = manifest_document(manifest())
        doc["schema_version"] = DELTA_MANIFEST_SCHEMA_VERSION + 1
        with self.assertRaises(UnsupportedRepresentation) as ctx:
            load_manifest_document(doc)
        self.assertIs(ctx.exception.reason, DeltaReason.SCHEMA_VERSION_MISMATCH)

    def test_every_reason_maps_to_a_non_retryable_reason_code(self) -> None:
        from llm_optimizer.domain.delta import REASON_CODE_FOR

        self.assertEqual(set(REASON_CODE_FOR), set(DeltaReason))
        for reason, code in REASON_CODE_FOR.items():
            self.assertIn(code, (ReasonCode.UNSUPPORTED_MODEL, ReasonCode.INTEGRITY_ERROR), reason)
            self.assertFalse(is_retryable(code), f"{reason} must not be retryable")

    def test_a_reason_must_carry_a_detail(self) -> None:
        with self.assertRaises(InvariantViolation):
            ReasonDetail(DeltaReason.SHAPE_MISMATCH, "")


# ======================================================================================= T03


class S09_T03_Compatibility(unittest.TestCase):
    """[S09-T03] Compatibility is decided from declared metadata before anything is loaded: deltas of
    the same base agree, while an incompatible base, a different architecture, a changed vocabulary
    or tokenizer, a shape mismatch, an unknown tensor, a non-finite statistic, an unmergeable dtype,
    a runtime-only vector, unknown quantisation and unverified or broken weight tying are each
    refused with a named reason, and the matrix explains every incompatible cell."""

    def test_same_base_deltas_are_compatible_with_base_and_each_other(self) -> None:
        base = base_profile()
        left = manifest("dlt-a", tensors=(td(name=MLP0),))
        right = manifest("dlt-b", tensors=(td(name=MLP1, delta_digest=dig("2")),),
                         candidate_digest=dig("d"))
        for m in (left, right):
            verdict = check_against_base(m, base)
            self.assertTrue(verdict.compatible, verdict.to_dict())
            self.assertEqual(verdict.reasons, ())
        pair = check_pair(left, right)
        self.assertTrue(pair.compatible, pair.to_dict())
        self.assertIs(pair.merge_dtype, None)  # no shared tensor, so no promotion was needed

    def test_incompatible_base_is_refused_on_both_axes(self) -> None:
        base = base_profile()
        foreign = manifest("dlt-foreign", base_digest=OTHER_BASE)
        verdict = check_against_base(foreign, base)
        self.assertFalse(verdict.compatible)
        self.assertTrue(verdict.has(DeltaReason.BASE_IDENTITY_MISMATCH))
        pair = check_pair(manifest("dlt-a"), foreign)
        self.assertFalse(pair.compatible)
        self.assertTrue(pair.has(DeltaReason.BASE_IDENTITY_MISMATCH))
        self.assertIn("no common ancestor", pair.reasons[0].detail)

    def test_architecture_mismatch_is_refused(self) -> None:
        verdict = check_against_base(manifest(architecture="other-arch"), base_profile())
        self.assertTrue(verdict.has(DeltaReason.ARCHITECTURE_MISMATCH))
        self.assertFalse(check_pair(manifest("dlt-a"),
                                    manifest("dlt-b", architecture="other-arch")).compatible)

    def test_vocabulary_and_tokenizer_changes_are_refused(self) -> None:
        base = base_profile()
        grown = manifest("dlt-grown", vocab_size=VOCAB + 4)
        verdict = check_against_base(grown, base)
        self.assertTrue(verdict.has(DeltaReason.VOCAB_MISMATCH))
        retokenised = manifest("dlt-tok", tokenizer_digest=dig("8"))
        self.assertTrue(check_against_base(retokenised, base).has(DeltaReason.TOKENIZER_MISMATCH))
        pair = check_pair(manifest("dlt-a"), grown)
        self.assertTrue(pair.has(DeltaReason.VOCAB_MISMATCH))
        self.assertIn("do not line up", " ".join(r.detail for r in pair.reasons))

    def test_shape_mismatch_is_refused_against_base_and_against_a_peer(self) -> None:
        base = base_profile()
        wrong = manifest("dlt-wrong", tensors=(td(name=MLP0, shape=(4, 8)),))
        verdict = check_against_base(wrong, base)
        self.assertTrue(verdict.has(DeltaReason.SHAPE_MISMATCH))
        pair = check_pair(manifest("dlt-a", tensors=(td(name=MLP0),)), wrong)
        self.assertTrue(pair.has(DeltaReason.SHAPE_MISMATCH))

    def test_unknown_tensor_is_refused(self) -> None:
        verdict = check_against_base(manifest(tensors=(td(name="decoder.ghost.weight"),)),
                                     base_profile())
        self.assertTrue(verdict.has(DeltaReason.UNKNOWN_TENSOR))

    def test_non_finite_statistics_are_refused_as_an_integrity_problem(self) -> None:
        poisoned = manifest("dlt-nan", tensors=(td(name=MLP0, non_finite_count=3),))
        verdict = check_against_base(poisoned, base_profile())
        self.assertTrue(verdict.has(DeltaReason.NON_FINITE_STATISTICS))
        reason = next(r for r in verdict.reasons if r.reason is DeltaReason.NON_FINITE_STATISTICS)
        self.assertIs(reason.reason_code, ReasonCode.INTEGRITY_ERROR)
        pair = check_pair(manifest("dlt-a"), poisoned)
        self.assertTrue(pair.has(DeltaReason.NON_FINITE_STATISTICS))

    def test_runtime_only_vector_can_never_be_fused(self) -> None:
        vector = manifest("dlt-steer", kind=DeltaKind.STEERING_VECTOR,
                          source_format="steering_vector")
        self.assertTrue(vector.is_runtime_only)
        verdict = check_against_base(vector, base_profile())
        self.assertFalse(verdict.compatible)
        self.assertTrue(verdict.has(DeltaReason.RUNTIME_ONLY_VECTOR))
        self.assertTrue(check_pair(manifest("dlt-a"), vector).has(DeltaReason.RUNTIME_ONLY_VECTOR))

    def test_quantised_delta_is_refused(self) -> None:
        quant = manifest("dlt-q", kind=DeltaKind.QUANTIZED_DIFF, source_format="gguf",
                         quantization="q4_k_m")
        self.assertTrue(check_against_base(quant, base_profile()).has(DeltaReason.UNKNOWN_QUANTIZATION))
        self.assertTrue(check_pair(manifest("dlt-a"), quant).has(DeltaReason.UNKNOWN_QUANTIZATION))

    def test_opaque_kind_is_refused(self) -> None:
        opaque = manifest("dlt-o", kind=DeltaKind.OPAQUE, source_format="pytorch_pickle")
        self.assertTrue(check_against_base(opaque, base_profile()).has(DeltaReason.UNSUPPORTED_KIND))

    # -- weight tying -------------------------------------------------------------------

    def test_unverified_tying_is_refused(self) -> None:
        base = base_profile(tied=True, tying_verified=False)
        touching = manifest("dlt-tied", tensors=(td(name=EMBED, shape=(VOCAB, 4)),),
                            tied_groups=((HEAD, EMBED),), tying_verified=False)
        verdict = check_against_base(touching, base)
        self.assertTrue(verdict.has(DeltaReason.UNVERIFIED_TIED_WEIGHTS))
        # The base may have verified the tie, but the delta's producer must have too.
        half = check_against_base(touching, base_profile(tied=True, tying_verified=True))
        self.assertTrue(half.has(DeltaReason.UNVERIFIED_TIED_WEIGHTS))

    def test_verified_tying_requires_every_member_to_change_alike(self) -> None:
        base = base_profile(tied=True, tying_verified=True)
        partial = manifest("dlt-partial", tensors=(td(name=EMBED, shape=(VOCAB, 4)),),
                           tied_groups=((HEAD, EMBED),), tying_verified=True)
        verdict = check_against_base(partial, base)
        self.assertTrue(verdict.has(DeltaReason.TIED_WEIGHTS_DIVERGED))
        self.assertIn("tie would be broken", " ".join(r.detail for r in verdict.reasons))

        diverged = manifest("dlt-diverged", tensors=tuple(sorted(
            (td(name=EMBED, shape=(VOCAB, 4), delta_digest=dig("1")),
             td(name=HEAD, shape=(VOCAB, 4), delta_digest=dig("2"))), key=lambda t: t.name)),
            tied_groups=((HEAD, EMBED),), tying_verified=True)
        self.assertTrue(check_against_base(diverged, base).has(DeltaReason.TIED_WEIGHTS_DIVERGED))

        consistent = manifest("dlt-ok", tensors=tuple(sorted(
            (td(name=EMBED, shape=(VOCAB, 4), delta_digest=dig("1")),
             td(name=HEAD, shape=(VOCAB, 4), delta_digest=dig("1"))), key=lambda t: t.name)),
            tied_groups=((HEAD, EMBED),), tying_verified=True)
        self.assertTrue(check_against_base(consistent, base).compatible,
                        check_against_base(consistent, base).to_dict())

    def test_a_delta_that_avoids_the_tied_group_is_unaffected(self) -> None:
        base = base_profile(tied=True, tying_verified=False)
        self.assertTrue(check_against_base(manifest(tensors=(td(name=MLP0),)), base).compatible)

    # -- dtype --------------------------------------------------------------------------

    def test_float_dtypes_promote_and_quantised_ones_do_not(self) -> None:
        self.assertIs(merge_dtype(DType.FP32, DType.FP32), DType.FP32)
        self.assertIs(merge_dtype(DType.FP16, DType.FP32), DType.FP32)
        self.assertIs(merge_dtype(DType.FP64, DType.FP16), DType.FP64)
        self.assertIs(merge_dtype(DType.FP16, DType.BF16), DType.FP32)
        with self.assertRaises(DeltaRejected) as ctx:
            merge_dtype(DType.INT8, DType.INT8)
        self.assertIs(ctx.exception.reason, DeltaReason.UNKNOWN_QUANTIZATION)
        with self.assertRaises(DeltaRejected) as ctx:
            merge_dtype(DType.INT8, DType.FP32)
        self.assertIs(ctx.exception.reason, DeltaReason.DTYPE_INCOMPATIBLE)

    def test_mixed_precision_pair_is_compatible_with_an_advisory(self) -> None:
        left = manifest("dlt-a", tensors=(td(name=MLP0, dtype=DType.FP16),))
        right = manifest("dlt-b", tensors=(td(name=MLP0, dtype=DType.BF16),),
                         candidate_digest=dig("d"))
        pair = check_pair(left, right)
        self.assertTrue(pair.compatible, pair.to_dict())
        self.assertIs(pair.merge_dtype, DType.FP32)
        self.assertTrue(any("float32" in a for a in pair.advisories))

    def test_quantised_dtype_against_a_float_base_is_refused(self) -> None:
        verdict = check_against_base(manifest(tensors=(td(name=MLP0, dtype=DType.INT8),)),
                                     base_profile())
        self.assertTrue(verdict.has(DeltaReason.DTYPE_INCOMPATIBLE))

    def test_sampled_statistics_are_an_advisory_not_a_refusal(self) -> None:
        sampled = manifest("dlt-s", tensors=(td(name=MLP0, stat_mode=StatMode.SAMPLED,
                                                sampled_elements=4),))
        verdict = check_against_base(sampled, base_profile())
        self.assertTrue(verdict.compatible)
        self.assertTrue(any("sampled" in a for a in verdict.advisories))

    # -- matrix -------------------------------------------------------------------------

    def test_matrix_explains_every_incompatible_cell(self) -> None:
        base = base_profile()
        deltas = [
            manifest("dlt-a", tensors=(td(name=MLP0),)),
            manifest("dlt-b", tensors=(td(name=MLP1),), candidate_digest=dig("d")),
            manifest("dlt-c", base_digest=OTHER_BASE, candidate_digest=dig("e")),
            manifest("dlt-d", kind=DeltaKind.STEERING_VECTOR, source_format="steering_vector",
                     candidate_digest=dig("f")),
        ]
        matrix = compatibility_matrix(deltas, base)
        self.assertEqual(matrix.delta_ids, ("dlt-a", "dlt-b", "dlt-c", "dlt-d"))
        self.assertEqual(len(matrix.pair_verdicts), 6)
        for verdict in list(matrix.base_verdicts.values()) + list(matrix.pair_verdicts.values()):
            if not verdict.compatible:
                self.assertTrue(verdict.reasons)
                for reason in verdict.reasons:
                    self.assertIsInstance(reason.reason, DeltaReason)
                    self.assertTrue(reason.detail)
        self.assertEqual(matrix.applicable, ("dlt-a", "dlt-b"))
        self.assertEqual(matrix.mergeable_groups(), (("dlt-a", "dlt-b"),))
        self.assertTrue(matrix.verdict("dlt-b", "dlt-a").compatible)  # symmetric lookup

    def test_matrix_does_not_group_incompatible_deltas(self) -> None:
        base = base_profile()
        deltas = [
            manifest("dlt-a", tensors=(td(name=MLP0, dtype=DType.FP32),)),
            manifest("dlt-b", tensors=(td(name=MLP0, shape=(4, 8)),), candidate_digest=dig("d")),
        ]
        matrix = compatibility_matrix(deltas, base)
        self.assertEqual(matrix.applicable, ("dlt-a",))  # dlt-b does not fit the base either
        self.assertEqual(matrix.mergeable_groups(), (("dlt-a",),))

    def test_duplicate_delta_ids_are_refused(self) -> None:
        with self.assertRaises(InvariantViolation):
            compatibility_matrix([manifest("dlt-a"), manifest("dlt-a")], base_profile())

    def test_a_verdict_must_be_self_consistent(self) -> None:
        with self.assertRaises(InvariantViolation):
            CompatibilityVerdict(left="a", right="b", compatible=True,
                                 reasons=(ReasonDetail(DeltaReason.SHAPE_MISMATCH, "x"),))
        with self.assertRaises(InvariantViolation):
            CompatibilityVerdict(left="a", right="b", compatible=False)


# ======================================================================================= T04


class S09_T04_Conflict(unittest.TestCase):
    """[S09-T04] The conflict report distinguishes disjoint changes, which need no decision, from
    overlapping ones, which need a merge strategy; it reports magnitudes, duplicates and sampled
    estimates per shared tensor, it stays advisory by construction and never makes a pair
    incompatible, and it refuses to compare tensors that are not the same shape."""

    def test_disjoint_changes_need_no_strategy(self) -> None:
        left = manifest("dlt-a", tensors=(td(name=MLP0),))
        right = manifest("dlt-b", tensors=(td(name=MLP1),), candidate_digest=dig("d"))
        report = conflict_report(left, right)
        self.assertTrue(report.disjoint)
        self.assertFalse(report.strategy_required)
        self.assertEqual(report.shared, ())
        self.assertEqual(report.left_only, (MLP0,))
        self.assertEqual(report.right_only, (MLP1,))
        self.assertEqual(report.jaccard, 0.0)
        self.assertEqual(report.severity, "none")
        self.assertEqual(report.overlap_bytes, 0)

    def test_overlapping_changes_are_measured_per_tensor(self) -> None:
        left = manifest("dlt-a", tensors=tuple(sorted(
            (td(name=MLP0, l2_norm=2.0, nonzero_count=16),
             td(name=MLP1, l2_norm=1.0)), key=lambda t: t.name)))
        right = manifest("dlt-b", tensors=tuple(sorted(
            (td(name=MLP0, l2_norm=4.0, nonzero_count=8, delta_digest=dig("2")),
             td(name=EMBED, shape=(VOCAB, 4))), key=lambda t: t.name)),
            candidate_digest=dig("d"))
        report = conflict_report(left, right)
        self.assertEqual(report.shared, (MLP0,))
        self.assertTrue(report.strategy_required)
        self.assertFalse(report.disjoint)
        self.assertAlmostEqual(report.jaccard, 1 / 3)
        overlap = report.overlaps[0]
        self.assertAlmostEqual(overlap.magnitude_ratio, 0.5)
        self.assertAlmostEqual(overlap.combined_l2_upper_bound, 6.0)
        self.assertAlmostEqual(overlap.left_sparsity, 0.0)
        self.assertAlmostEqual(overlap.right_sparsity, 0.5)
        self.assertEqual(overlap.nbytes, 16 * 4)
        self.assertFalse(overlap.identical)
        self.assertEqual(report.severity, "high")

    def test_identical_changes_are_flagged_as_duplicates(self) -> None:
        left = manifest("dlt-a", tensors=(td(name=MLP0, delta_digest=dig("1")),))
        right = manifest("dlt-b", tensors=(td(name=MLP0, delta_digest=dig("1")),),
                         candidate_digest=dig("d"))
        report = conflict_report(left, right)
        self.assertEqual(report.identical_tensors, (MLP0,))
        self.assertEqual(report.severity, "duplicate")

    def test_a_low_magnitude_overlap_is_moderate(self) -> None:
        left = manifest("dlt-a", tensors=tuple(sorted(
            (td(name=MLP0, l2_norm=10.0), td(name=MLP1, l2_norm=10.0)), key=lambda t: t.name)))
        right = manifest("dlt-b", tensors=tuple(sorted(
            (td(name=MLP0, l2_norm=0.1, delta_digest=dig("2")),
             td(name=MLP1, l2_norm=0.1, delta_digest=dig("2"))), key=lambda t: t.name)),
            candidate_digest=dig("d"))
        self.assertEqual(conflict_report(left, right).severity, "moderate")

    def test_sampled_statistics_mark_the_report_as_estimated(self) -> None:
        left = manifest("dlt-a", tensors=(td(name=MLP0, stat_mode=StatMode.SAMPLED,
                                             sampled_elements=4),))
        right = manifest("dlt-b", tensors=(td(name=MLP0, delta_digest=dig("2")),),
                         candidate_digest=dig("d"))
        report = conflict_report(left, right)
        self.assertTrue(report.estimated)
        self.assertTrue(report.overlaps[0].estimated)

    def test_statistics_are_advisory_by_construction(self) -> None:
        with self.assertRaises(InvariantViolation):
            ConflictReport(left="a", right="b", shared=(), left_only=(), right_only=(),
                           overlaps=(), advisory=False)
        self.assertTrue(conflict_report(manifest("dlt-a"), manifest("dlt-b")).advisory)

    def test_conflict_never_makes_a_pair_incompatible(self) -> None:
        left = manifest("dlt-a", tensors=(td(name=MLP0, l2_norm=99.0),))
        right = manifest("dlt-b", tensors=(td(name=MLP0, l2_norm=99.0, delta_digest=dig("2")),),
                         candidate_digest=dig("d"))
        self.assertTrue(conflict_report(left, right).strategy_required)
        verdict = check_pair(left, right)
        self.assertTrue(verdict.compatible, verdict.to_dict())
        self.assertTrue(any("merge strategy" in a for a in verdict.advisories))

    def test_mismatched_shapes_are_not_compared(self) -> None:
        left = manifest("dlt-a", tensors=(td(name=MLP0, shape=(4, 4)),))
        right = manifest("dlt-b", tensors=(td(name=MLP0, shape=(4, 8)),), candidate_digest=dig("d"))
        with self.assertRaises(DeltaRejected) as ctx:
            conflict_report(left, right)
        self.assertIs(ctx.exception.reason, DeltaReason.SHAPE_MISMATCH)

    def test_a_delta_does_not_conflict_with_itself(self) -> None:
        with self.assertRaises(InvariantViolation):
            conflict_report(manifest("dlt-a"), manifest("dlt-a"))

    def test_document_partitions_the_pairs_and_is_deterministic(self) -> None:
        deltas = [manifest("dlt-a", tensors=(td(name=MLP0),)),
                  manifest("dlt-b", tensors=(td(name=MLP1),), candidate_digest=dig("d")),
                  manifest("dlt-c", tensors=(td(name=MLP0, delta_digest=dig("3")),),
                           candidate_digest=dig("e"))]
        doc = conflict_document(deltas)
        self.assertTrue(doc["advisory"])
        self.assertEqual(len(doc["reports"]), 3)
        self.assertEqual(doc["disjoint_pairs"], [["dlt-a", "dlt-b"], ["dlt-b", "dlt-c"]])
        self.assertEqual(doc["conflicting_pairs"], [["dlt-a", "dlt-c"]])
        self.assertEqual(doc, conflict_document(list(reversed(deltas))))
        self.assertEqual(len(conflict_reports(deltas)), 3)


# ======================================================================================= T05


class S09_T05_Reconstruction(unittest.TestCase):
    """[S09-T05] Reconstruction is checked, not assumed: base plus delta must reproduce the
    candidate's digest in exact mode, a tampered delta or a wrong base is caught, and a float triple
    that genuinely does not round-trip fails exact mode but passes an explicit approximate mode with
    a declared tolerance — which is never reported as exact."""

    def _tensor(self, base_values, cand_values, name: str = MLP0):
        spec = TensorSpec(name, (len(base_values),), DType.FP32)
        delta = tensor_delta_from_values(spec, base_values, cand_values)
        delta_values = [c - b for b, c in zip(base_values, cand_values)]
        return delta, delta_values

    def test_exact_reconstruction_matches_the_candidate_digest(self) -> None:
        base_values, cand_values = ramp(16), shifted(ramp(16), 0.125)
        delta, delta_values = self._tensor(base_values, cand_values)
        check = verify_reconstruction(delta, base_values, delta_values)
        self.assertTrue(check.matched)
        self.assertTrue(check.exact)
        self.assertEqual(check.actual_digest, delta.result_digest)
        self.assertEqual(check.compared_elements, 16)
        self.assertEqual(check.tolerance, 0.0)

    def test_a_tampered_delta_is_caught(self) -> None:
        base_values, cand_values = ramp(16), shifted(ramp(16), 0.125)
        delta, delta_values = self._tensor(base_values, cand_values)
        delta_values[3] += 0.5
        check = verify_reconstruction(delta, base_values, delta_values)
        self.assertFalse(check.matched)
        self.assertFalse(check.exact)
        self.assertNotEqual(check.actual_digest, delta.result_digest)

    def test_the_wrong_base_is_caught_before_the_candidate_is_compared(self) -> None:
        base_values, cand_values = ramp(16), shifted(ramp(16), 0.125)
        delta, delta_values = self._tensor(base_values, cand_values)
        check = verify_reconstruction(delta, shifted(base_values, 1.0), delta_values)
        self.assertFalse(check.matched)
        self.assertIn("base digest", check.detail)
        self.assertEqual(check.compared_elements, 0)

    def test_an_approximate_reconstruction_is_never_reported_as_exact(self) -> None:
        # 0.1 -> 1e-08 does not round-trip: 0.1 + (1e-08 - 0.1) != 1e-08 in binary64.
        base_values, cand_values = [0.1, 2.0], [1e-08, 2.0]
        delta, delta_values = self._tensor(base_values, cand_values)
        self.assertNotEqual(base_values[0] + delta_values[0], cand_values[0])

        strict = verify_reconstruction(delta, base_values, delta_values)
        self.assertFalse(strict.matched)
        self.assertFalse(strict.exact)

        loose = verify_reconstruction(delta, base_values, delta_values,
                                      mode=ReconstructionMode.APPROXIMATE, tolerance=1e-12,
                                      candidate_values=cand_values)
        self.assertTrue(loose.matched)
        self.assertFalse(loose.exact, "an approximate pass must never be recorded as exact")
        self.assertGreater(loose.max_abs_error, 0.0)
        self.assertLessEqual(loose.max_abs_error, 1e-12)
        self.assertEqual(loose.to_dict()["exact"], False)
        self.assertEqual(loose.to_dict()["mode"], "approximate")

    def test_approximate_mode_still_fails_a_real_error(self) -> None:
        base_values, cand_values = [1e16, 2.0], [0.3, 2.0]
        delta, delta_values = self._tensor(base_values, cand_values)
        loose = verify_reconstruction(delta, base_values, delta_values,
                                      mode=ReconstructionMode.APPROXIMATE, tolerance=1e-9,
                                      candidate_values=cand_values)
        self.assertFalse(loose.matched)
        self.assertAlmostEqual(loose.max_abs_error, 0.3)
        self.assertIn("tolerance", loose.detail)

    def test_approximate_mode_demands_a_tolerance_and_a_candidate(self) -> None:
        base_values, cand_values = ramp(4), shifted(ramp(4), 0.5)
        delta, delta_values = self._tensor(base_values, cand_values)
        with self.assertRaises(InvariantViolation):
            verify_reconstruction(delta, base_values, delta_values,
                                  mode=ReconstructionMode.APPROXIMATE, tolerance=1e-9)
        with self.assertRaises(InvariantViolation):
            verify_reconstruction(delta, base_values, delta_values,
                                  mode=ReconstructionMode.APPROXIMATE, tolerance=0.0,
                                  candidate_values=cand_values)

    def test_a_check_cannot_claim_a_tolerance_it_does_not_have(self) -> None:
        with self.assertRaises(InvariantViolation):
            ReconstructionCheck(tensor_name=MLP0, mode=ReconstructionMode.EXACT, matched=True,
                                expected_digest=dig("1"), actual_digest=dig("1"), tolerance=1e-9)
        with self.assertRaises(InvariantViolation):
            ReconstructionCheck(tensor_name=MLP0, mode=ReconstructionMode.APPROXIMATE, matched=True,
                                expected_digest=dig("1"), actual_digest=dig("1"), tolerance=0.0)
        with self.assertRaises(InvariantViolation):
            ReconstructionCheck(tensor_name=MLP0, mode=ReconstructionMode.EXACT, matched=True,
                                expected_digest=dig("1"), actual_digest=dig("1"),
                                max_abs_error=float("nan"))

    def test_a_non_finite_reconstruction_cannot_be_compared_to_a_tolerance(self) -> None:
        spec = TensorSpec(MLP0, (2,), DType.FP32)
        delta = tensor_delta_from_values(spec, [1.0, 1.0], [1.0, float("inf")],
                                         on_non_finite="record")
        check = verify_reconstruction(delta, [1.0, 1.0], [0.0, float("inf")],
                                      mode=ReconstructionMode.APPROXIMATE, tolerance=1e-9,
                                      candidate_values=[1.0, float("inf")])
        self.assertFalse(check.matched)
        self.assertIn("non-finite", check.detail)

    def test_apply_delta_refuses_a_length_mismatch(self) -> None:
        with self.assertRaises(DeltaRejected) as ctx:
            list(apply_delta([1.0, 2.0], [1.0]))
        self.assertIs(ctx.exception.reason, DeltaReason.SHAPE_MISMATCH)
        self.assertEqual(list(apply_delta([1.0, 2.0], [0.5, 0.5])), [1.5, 2.5])

    def test_reconstruct_all_covers_every_tensor_of_a_manifest(self) -> None:
        base = base_profile()
        streams = {MLP0: (ramp(16), shifted(ramp(16), 0.25)),
                   MLP1: (ramp(16, start=1.0), shifted(ramp(16, start=1.0), -0.5))}
        built = build_delta_manifest(
            base, delta_id="dlt-r", candidate_id="art-r", candidate_digest=dig("c"),
            tensor_streams=[(n, b, c) for n, (b, c) in sorted(streams.items())])
        values = {n: (b, [cv - bv for bv, cv in zip(b, c)]) for n, (b, c) in streams.items()}
        checks = reconstruct_all(built, values)
        self.assertEqual(len(checks), 2)
        self.assertTrue(all(c.exact for c in checks))
        worst = worst_reconstruction(checks)
        self.assertTrue(worst.exact)
        self.assertIsNone(worst_reconstruction([]))

        values[MLP1] = (values[MLP1][0], [v + 1.0 for v in values[MLP1][1]])
        broken = reconstruct_all(built, values)
        self.assertFalse(worst_reconstruction(broken).matched)

    def test_reconstruct_all_demands_values_for_every_tensor(self) -> None:
        built = build_delta_manifest(base_profile(), delta_id="dlt-r", candidate_id="art-r",
                                     candidate_digest=dig("c"),
                                     tensor_streams=[(MLP0, ramp(16), shifted(ramp(16), 0.25))])
        with self.assertRaises(InvariantViolation):
            reconstruct_all(built, {})

    def test_worst_reconstruction_prefers_the_largest_approximate_error(self) -> None:
        checks = [
            ReconstructionCheck(tensor_name=MLP0, mode=ReconstructionMode.APPROXIMATE, matched=True,
                                expected_digest=dig("1"), actual_digest=dig("2"), tolerance=1e-6,
                                max_abs_error=1e-9),
            ReconstructionCheck(tensor_name=MLP1, mode=ReconstructionMode.APPROXIMATE, matched=True,
                                expected_digest=dig("1"), actual_digest=dig("2"), tolerance=1e-6,
                                max_abs_error=1e-7),
        ]
        self.assertEqual(worst_reconstruction(checks).tensor_name, MLP1)


# ======================================================================================= T06


class S09_T06_GateArtifacts(unittest.TestCase):
    """[S09-T06] The stage's four gate artifacts are produced and machine-checkable: a delta
    inventory, a compatibility matrix, an advisory conflict report and resource estimates. Manifest
    documents validate against schemas/delta_manifest.json, estimates declare themselves as
    estimates rather than measurements, and none of the S09 modules imports a heavy library."""

    FORBIDDEN = {"torch", "transformers", "numpy", "safetensors", "pydantic", "peft", "mergekit",
                 "scipy", "yaml", "llm_optimizer.vendor"}
    MODULES = ("src/llm_optimizer/domain/delta.py",
               "src/llm_optimizer/infrastructure/fusion/__init__.py",
               "src/llm_optimizer/infrastructure/fusion/delta_manifest.py",
               "src/llm_optimizer/infrastructure/fusion/compatibility.py",
               "src/llm_optimizer/infrastructure/fusion/conflict.py")

    def built(self):
        base = base_profile()
        streams = [(MLP0, ramp(16), shifted(ramp(16), 0.25))]
        return base, build_delta_manifest(base, delta_id="dlt-a", candidate_id="art-a",
                                          candidate_digest=dig("c"), tensor_streams=streams,
                                          produced_by="trl_peft@abc1234")

    def test_manifest_document_is_schema_valid(self) -> None:
        _, built = self.built()
        doc = manifest_document(built)
        self.assertEqual(validate_manifest_document(doc, schemas_dir=SCHEMAS), [])
        self.assertEqual(load_manifest_document(doc, schemas_dir=SCHEMAS).digest, built.digest)

    def test_schema_rejects_a_malformed_document(self) -> None:
        _, built = self.built()
        doc = manifest_document(built)
        bad = copy.deepcopy(doc)
        bad["tensors"][0]["delta_digest"] = "not-a-digest"
        self.assertNotEqual(validate_manifest_document(bad, schemas_dir=SCHEMAS), [])
        bad = copy.deepcopy(doc)
        bad["kind"] = "telepathy"
        self.assertNotEqual(validate_manifest_document(bad, schemas_dir=SCHEMAS), [])
        bad = copy.deepcopy(doc)
        bad["tensors"] = []
        self.assertNotEqual(validate_manifest_document(bad, schemas_dir=SCHEMAS), [])
        bad = copy.deepcopy(doc)
        bad["surprise"] = 1
        self.assertNotEqual(validate_manifest_document(bad, schemas_dir=SCHEMAS), [])

    def test_delta_inventory_lists_usable_and_unusable_deltas(self) -> None:
        base = base_profile()
        good = manifest("dlt-a", tensors=(td(name=MLP0),))
        bad = manifest("dlt-z", kind=DeltaKind.STEERING_VECTOR, source_format="steering_vector",
                       candidate_digest=dig("d"))
        doc = delta_inventory([bad, good], base)
        self.assertEqual([r["delta_id"] for r in doc["deltas"]], ["dlt-a", "dlt-z"])
        rows = {r["delta_id"]: r for r in doc["deltas"]}
        self.assertTrue(rows["dlt-a"]["applicable_to_base"])
        self.assertEqual(rows["dlt-a"]["delta_bytes"], 16 * 4)
        self.assertEqual(rows["dlt-a"]["element_count"], 16)
        self.assertFalse(rows["dlt-z"]["applicable_to_base"])
        self.assertEqual([r["reason"] for r in rows["dlt-z"]["reasons"]],
                         [DeltaReason.RUNTIME_ONLY_VECTOR.value])
        self.assertEqual(doc["base_bytes"], base.total_bytes)
        self.assertEqual(doc, delta_inventory([good, bad], base))  # order independent
        self.assertTrue(doc["inventory_digest"].startswith("sha256:"))

    def test_compatibility_matrix_document_is_serialisable_and_stable(self) -> None:
        base = base_profile()
        deltas = [manifest("dlt-a", tensors=(td(name=MLP0),)),
                  manifest("dlt-b", tensors=(td(name=MLP1),), candidate_digest=dig("d"))]
        doc = compatibility_matrix(deltas, base).to_dict()
        json.dumps(doc)  # must be plain JSON
        self.assertEqual(doc["applicable"], ["dlt-a", "dlt-b"])
        self.assertEqual(doc["mergeable_groups"], [["dlt-a", "dlt-b"]])
        self.assertEqual(len(doc["pairs"]), 1)
        self.assertEqual(doc, compatibility_matrix(list(reversed(deltas)), base).to_dict())

    def test_resource_estimates_are_declared_estimates(self) -> None:
        base = base_profile()
        deltas = [manifest("dlt-a", tensors=(td(name=MLP0),)),
                  manifest("dlt-b", tensors=(td(name=EMBED, shape=(VOCAB, 4)),),
                           candidate_digest=dig("d"))]
        estimate = estimate_resources(deltas, base)
        self.assertEqual(estimate.base_bytes, base.total_bytes)
        self.assertEqual(estimate.delta_bytes, 16 * 4 + VOCAB * 4 * 4)
        self.assertEqual(estimate.output_bytes, base.total_bytes)
        self.assertEqual(estimate.peak_bytes_materialised,
                         estimate.base_bytes + estimate.delta_bytes + estimate.output_bytes)
        self.assertEqual(estimate.peak_bytes_streamed, VOCAB * 4 * 4 * (2 + 2))
        self.assertIs(estimate.working_dtype, DType.FP32)
        self.assertEqual(estimate.to_dict()["estimate_source"], EstimateSource.ESTIMATED.value)

        request = estimate.to_request("fuse-dlt-a-dlt-b")
        self.assertIs(request.workload, WorkloadClass.FUSION)
        self.assertIs(request.estimate_source, EstimateSource.ESTIMATED)
        self.assertFalse(request.needs_gpu)  # no GPU is claimed: none exists on this host
        self.assertEqual(request.host_ram_bytes, estimate.peak_bytes_streamed)

    def test_mixed_precision_estimate_promotes_the_working_dtype(self) -> None:
        base = base_profile(dtypes={MLP0: DType.FP16})
        deltas = [manifest("dlt-a", tensors=(td(name=MLP0, dtype=DType.FP16),))]
        self.assertIs(estimate_resources(deltas, base).working_dtype, DType.FP32)
        self.assertIs(estimate_resources(deltas, base, working_dtype=DType.FP16).working_dtype,
                      DType.FP16)

    def test_an_estimate_needs_at_least_one_delta(self) -> None:
        with self.assertRaises(InvariantViolation):
            estimate_resources([], base_profile())

    def test_s09_modules_import_no_heavy_library(self) -> None:
        for rel in self.MODULES:
            tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                names: list[str] = []
                if isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    names = [node.module]
                for name in names:
                    self.assertNotIn(name.split(".")[0], self.FORBIDDEN, f"{rel}: imports {name}")
                    self.assertNotIn(name, self.FORBIDDEN, f"{rel}: imports {name}")

    def test_base_profile_invariants(self) -> None:
        with self.assertRaises(InvariantViolation):
            BaseModelProfile(base_id="b", base_digest=BASE_DIGEST, architecture=ARCH, vocab_size=8,
                             tokenizer_digest=TOKENIZER, tensors={})
        with self.assertRaises(InvariantViolation):
            base_profile(vocab=0)
        with self.assertRaises(InvariantViolation):
            BaseModelProfile(base_id="b", base_digest=BASE_DIGEST, architecture=ARCH, vocab_size=8,
                             tokenizer_digest=TOKENIZER,
                             tensors={MLP0: TensorSpec(MLP1, (4, 4), DType.FP32)})
        with self.assertRaises(InvariantViolation):
            BaseModelProfile(base_id="b", base_digest=BASE_DIGEST, architecture=ARCH, vocab_size=8,
                             tokenizer_digest=TOKENIZER,
                             tensors={MLP0: TensorSpec(MLP0, (4, 4), DType.FP32)},
                             tied_groups=((MLP0, "ghost"),))
        with self.assertRaises(InvariantViolation):
            TensorSpec(MLP0, (4, 0), DType.FP32)
        profile = base_profile(tied=True)
        self.assertEqual(profile.group_of(EMBED), (HEAD, EMBED))
        self.assertIsNone(profile.group_of(MLP0))


# ======================================================================================= T07


class S09_T07_Traceability(unittest.TestCase):
    """[S09-T07] Every S09 test ID is declared, mapped to an existing requirement and implemented."""

    def test_s09_ids_declared_mapped_implemented(self) -> None:
        declared_doc = json.loads((ROOT / "docs/stages/S09/test_ids.json").read_text(encoding="utf-8"))
        declared = set(declared_doc["s09_tests"])
        source = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "tests").rglob("test_*.py"))
        implemented = set(re.findall(r"\[(S09-T\d{2})\]", source))
        self.assertEqual(declared, implemented)

        tr = json.loads((ROOT / "configs/requirements/traceability.json").read_text(encoding="utf-8"))
        known = {r["id"] for r in tr["requirements"]}
        for requirement in declared_doc["requirement_mappings"]:
            self.assertIn(requirement, known, "S09 may only map to an existing requirement id")
        self.assertEqual(
            {t for ids in declared_doc["requirement_mappings"].values() for t in ids}, declared)

        # Fails until the stage lead merges docs/stages/S09/test_ids.json into traceability.json.
        self.assertEqual(set(tr.get("s09_tests", {})), declared,
                         "traceability.json has no merged s09_tests block yet")
        mapped = {t for r in tr["requirements"] for t in r["test_ids"] if t.startswith("S09-")}
        self.assertEqual(mapped, declared)

    def test_stage_scope_paths_exist(self) -> None:
        for rel in ("src/llm_optimizer/domain/delta.py",
                    "src/llm_optimizer/infrastructure/fusion/__init__.py",
                    "src/llm_optimizer/infrastructure/fusion/delta_manifest.py",
                    "src/llm_optimizer/infrastructure/fusion/compatibility.py",
                    "src/llm_optimizer/infrastructure/fusion/conflict.py",
                    "schemas/delta_manifest.json",
                    "docs/stages/S09/analysis.md",
                    "docs/stages/S09/implementation.md",
                    "docs/stages/S09/test_ids.json"):
            self.assertTrue((ROOT / rel).is_file(), f"missing scope path {rel}")

    def test_no_self_approved_gate(self) -> None:
        # A reviewer may write this file; the implementer may not, and no gate may clear the next
        # stage on its own say-so. Assert the property that actually matters rather than absence.
        path = ROOT / "evidence/S09/gate.json"
        if not path.exists():
            return
        gate = json.loads(path.read_text(encoding="utf-8"))
        self.assertIn(gate.get("status"), {"PASS", "FAIL", "BLOCKED", "INCONCLUSIVE"})
        if gate.get("status") == "PASS":
            self.assertTrue(gate.get("reviewer_independence") or gate.get("reviewed_commit"),
                            "a PASS gate must identify the reviewer and the reviewed commit")
        self.assertFalse(gate.get("next_stage_allowed") and gate.get("status") != "PASS",
                         "only a PASS gate may allow the next stage")


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
