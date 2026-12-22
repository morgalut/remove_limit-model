"""Building and verifying delta manifests (stage S09).

This module turns values into *metadata*: it streams a base tensor and a candidate tensor side by
side, computes the statistics :class:`~llm_optimizer.domain.delta.TensorDelta` records, and keeps a
rolling SHA-256 of the values it passes over — so a manifest can be produced for a model far larger
than memory without ever holding a whole tensor.

It is deliberately **not** a merging backend. It answers three questions and nothing else:

1. *Can this artifact be converted into a delta at all?* (:func:`delta_kind_for_source`)
2. *What does the change look like?* (:func:`tensor_delta_from_values`, :func:`build_delta_manifest`)
3. *Does ``base + delta`` reproduce the candidate?* (:func:`verify_reconstruction`)

Values arrive as plain Python floats from the caller — in production from a worker subprocess that
owns safetensors/torch, in tests from lists. Core imports neither (ADR-001, ADR-008).
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

from ...domain.canonical import DIGEST_PREFIX, canonical_json
from ...domain.delta import (
    DELTA_MANIFEST_SCHEMA_VERSION,
    BaseModelProfile,
    DeltaKind,
    DeltaManifest,
    DeltaReason,
    DType,
    ReconstructionCheck,
    ReconstructionMode,
    StatMode,
    TensorDelta,
    TensorSpec,
    element_count,
    reject,
)
from ...domain.errors import InvariantViolation
from ..schema_validation import load_schema, validate

#: Source containers this project will read. Everything else is refused by name rather than guessed.
#: ``pytorch_pickle`` is refused for the same reason S03's importer refuses pickles: it executes code.
SOURCE_FORMAT_KINDS: Mapping[str, DeltaKind] = {
    "safetensors": DeltaKind.WEIGHT_DIFF,
    "peft_lora": DeltaKind.LORA_ADAPTER,
    "gguf": DeltaKind.QUANTIZED_DIFF,
    "steering_vector": DeltaKind.STEERING_VECTOR,
    "pytorch_pickle": DeltaKind.OPAQUE,
}

#: Quantisation schemes whose arithmetic this project understands well enough to plan a merge.
#: Empty on purpose: no scheme has been validated on this host, so every quantised delta is refused.
SUPPORTED_QUANTIZATION: frozenset[str] = frozenset()


# ------------------------------------------------------------------------------ value encoding


def _encode_value(value: float) -> bytes:
    """Exact, order-stable encoding of one float for digesting.

    ``float.hex()`` round-trips a binary64 value without loss, so the digest is a function of the
    bits rather than of a decimal rendering. Negative zero is normalised to ``+0.0`` so a signed
    zero cannot make a numerically identical reconstruction look like a digest mismatch.
    """
    f = float(value)
    if f != f:
        return b"nan"
    if f == math.inf:
        return b"inf"
    if f == -math.inf:
        return b"-inf"
    if f == 0.0:
        f = 0.0
    return f.hex().encode("ascii")


def tensor_digest(name: str, shape: Sequence[int], dtype: DType, values: Iterable[float]) -> tuple[str, int]:
    """Stream ``values`` into a SHA-256 and return ``(digest, count)``.

    The header binds the digest to the tensor's identity, so two tensors with the same numbers but
    different names or shapes never collide.
    """
    hasher = hashlib.sha256()
    header = canonical_json({"name": name, "shape": [int(d) for d in shape], "dtype": DType(dtype).value})
    hasher.update(header.encode("utf-8"))
    count = 0
    for value in values:
        hasher.update(b"\n")
        hasher.update(_encode_value(value))
        count += 1
    return DIGEST_PREFIX + hasher.hexdigest(), count


# -------------------------------------------------------------------------- source conversion


def delta_kind_for_source(source_format: str, *, quantization: str | None = None) -> DeltaKind:
    """Map a declared container onto a delta kind, refusing anything unrepresentable.

    Raises :class:`~llm_optimizer.domain.delta.UnsupportedRepresentation` with a named reason for an
    unknown format, a pickle container, an unvalidated quantisation scheme or a runtime-only vector.
    """
    kind = SOURCE_FORMAT_KINDS.get(source_format)
    if kind is None:
        raise reject(DeltaReason.UNSUPPORTED_SOURCE_FORMAT,
                     f"{source_format!r} is not a container this project reads")
    if kind is DeltaKind.OPAQUE:
        raise reject(DeltaReason.UNSUPPORTED_SOURCE_FORMAT,
                     f"{source_format!r} is an executable container and is never loaded")
    if kind is DeltaKind.STEERING_VECTOR:
        raise reject(DeltaReason.RUNTIME_ONLY_VECTOR,
                     f"{source_format!r} describes a runtime activation edit, not weights; "
                     "it cannot be merged and is not applied here")
    if kind is DeltaKind.QUANTIZED_DIFF:
        scheme = quantization or "undeclared"
        if scheme not in SUPPORTED_QUANTIZATION:
            raise reject(DeltaReason.UNKNOWN_QUANTIZATION,
                         f"quantisation scheme {scheme!r} in {source_format!r} has not been validated")
    if quantization is not None and quantization not in SUPPORTED_QUANTIZATION:
        raise reject(DeltaReason.UNKNOWN_QUANTIZATION,
                     f"quantisation scheme {quantization!r} has not been validated")
    return kind


# --------------------------------------------------------------------------- streamed statistics


def _sample_positions(total: int, max_samples: int) -> int:
    """Deterministic stride for sampling ``max_samples`` of ``total`` elements."""
    if max_samples <= 0:
        raise InvariantViolation("max_samples must be positive")
    return max(1, -(-total // max_samples))  # ceil division


def tensor_delta_from_values(
    spec: TensorSpec,
    base_values: Iterable[float],
    candidate_values: Iterable[float],
    *,
    max_samples: int | None = None,
    on_non_finite: str = "reject",
) -> TensorDelta:
    """Compute one :class:`TensorDelta` in a single pass over both tensors.

    ``max_samples`` switches the *statistics* (not the digests) to a deterministic stride sample and
    records :class:`StatMode.SAMPLED`; digests always cover every element, because a digest of part
    of a tensor would be a lie about the whole.

    ``on_non_finite`` is ``"reject"`` (raise an integrity error at the first NaN/inf, the default) or
    ``"record"`` (count them and compute the norms over the finite elements only, so a poisoned
    candidate can be inventoried and refused later instead of crashing the producer).
    """
    if on_non_finite not in ("reject", "record"):
        raise InvariantViolation("on_non_finite must be 'reject' or 'record'")
    expected = spec.element_count
    stride = _sample_positions(expected, max_samples) if max_samples else 1

    base_hasher = hashlib.sha256()
    delta_hasher = hashlib.sha256()
    result_hasher = hashlib.sha256()
    header = canonical_json({"name": spec.name, "shape": [int(d) for d in spec.shape],
                             "dtype": spec.dtype.value}).encode("utf-8")
    for hasher in (base_hasher, delta_hasher, result_hasher):
        hasher.update(header)

    nonzero = 0
    non_finite = 0
    sampled = 0
    sum_squares = 0.0
    max_abs = 0.0
    sum_abs = 0.0
    index = 0

    base_iter = iter(base_values)
    cand_iter = iter(candidate_values)
    while True:
        base_next = next(base_iter, _SENTINEL)
        cand_next = next(cand_iter, _SENTINEL)
        if base_next is _SENTINEL and cand_next is _SENTINEL:
            break
        if base_next is _SENTINEL or cand_next is _SENTINEL:
            raise reject(DeltaReason.SHAPE_MISMATCH,
                         f"{spec.name}: base and candidate streams have different lengths")
        if index >= expected:
            raise reject(DeltaReason.SHAPE_MISMATCH,
                         f"{spec.name}: stream is longer than the declared shape {list(spec.shape)}")
        b = float(base_next)
        c = float(cand_next)
        d = c - b
        base_hasher.update(b"\n"); base_hasher.update(_encode_value(b))
        result_hasher.update(b"\n"); result_hasher.update(_encode_value(c))
        delta_hasher.update(b"\n"); delta_hasher.update(_encode_value(d))
        finite = math.isfinite(b) and math.isfinite(c) and math.isfinite(d)
        if not finite:
            if on_non_finite == "reject":
                raise reject(DeltaReason.NON_FINITE_STATISTICS,
                             f"{spec.name}: element {index} is not finite "
                             f"(base={b!r}, candidate={c!r}, delta={d!r})")
            non_finite += 1
        if index % stride == 0:
            sampled += 1
            if finite:
                if d != 0.0:
                    nonzero += 1
                magnitude = abs(d)
                sum_squares += magnitude * magnitude
                sum_abs += magnitude
                if magnitude > max_abs:
                    max_abs = magnitude
        index += 1

    if index != expected:
        raise reject(DeltaReason.SHAPE_MISMATCH,
                     f"{spec.name}: streamed {index} elements, shape {list(spec.shape)} declares {expected}")

    l2 = math.sqrt(sum_squares)
    if not math.isfinite(l2) or not math.isfinite(sum_abs) or not math.isfinite(max_abs):
        # Overflow while accumulating is itself an integrity problem, not a number to publish.
        raise reject(DeltaReason.NON_FINITE_STATISTICS,
                     f"{spec.name}: norm accumulation overflowed to a non-finite value")

    return TensorDelta(
        name=spec.name, shape=spec.shape, dtype=spec.dtype,
        delta_digest=DIGEST_PREFIX + delta_hasher.hexdigest(),
        base_digest=DIGEST_PREFIX + base_hasher.hexdigest(),
        result_digest=DIGEST_PREFIX + result_hasher.hexdigest(),
        nonzero_count=nonzero, l2_norm=l2, max_abs=max_abs, sum_abs=sum_abs,
        non_finite_count=non_finite,
        stat_mode=StatMode.SAMPLED if max_samples else StatMode.EXACT,
        sampled_elements=sampled if max_samples else None,
    )


class _Sentinel:
    __slots__ = ()


_SENTINEL = _Sentinel()


# ------------------------------------------------------------------------------ manifest builder


def build_delta_manifest(
    base: BaseModelProfile,
    *,
    delta_id: str,
    candidate_id: str,
    candidate_digest: str,
    tensor_streams: Iterable[tuple[str, Iterable[float], Iterable[float]]],
    source_format: str = "safetensors",
    quantization: str | None = None,
    vocab_size: int | None = None,
    tokenizer_digest: str | None = None,
    produced_by: str = "",
    max_samples: int | None = None,
    on_non_finite: str = "reject",
    include_unchanged: bool = False,
    notes: str | None = None,
) -> DeltaManifest:
    """Stream ``tensor_streams`` against ``base`` and return a validated manifest.

    Every tensor named must exist in the base profile with the same shape and dtype; an unknown
    tensor, a shape mismatch or an unreadable container is a named refusal, never a warning.
    Unchanged tensors are dropped unless ``include_unchanged`` is set, so the manifest lists the
    tensors a merge actually has to reason about.
    """
    kind = delta_kind_for_source(source_format, quantization=quantization)
    deltas: list[TensorDelta] = []
    seen: set[str] = set()
    for name, base_values, candidate_values in tensor_streams:
        if name in seen:
            raise InvariantViolation(f"tensor {name!r} streamed twice")
        seen.add(name)
        spec = base.tensors.get(name)
        if spec is None:
            raise reject(DeltaReason.UNKNOWN_TENSOR,
                         f"{name!r} is not a tensor of base {base.base_id}")
        delta = tensor_delta_from_values(spec, base_values, candidate_values,
                                        max_samples=max_samples, on_non_finite=on_non_finite)
        if delta.is_noop and not include_unchanged:
            continue
        deltas.append(delta)
    if not deltas:
        raise reject(DeltaReason.EMPTY_DELTA,
                     f"{candidate_id} changes nothing in base {base.base_id}")

    tied = tuple(g for g in base.tied_groups if any(n in seen for n in g))
    return DeltaManifest(
        delta_id=delta_id, kind=kind, base_id=base.base_id, base_digest=base.base_digest,
        architecture=base.architecture,
        vocab_size=base.vocab_size if vocab_size is None else vocab_size,
        tokenizer_digest=base.tokenizer_digest if tokenizer_digest is None else tokenizer_digest,
        candidate_id=candidate_id, candidate_digest=candidate_digest,
        tensors=tuple(sorted(deltas, key=lambda t: t.name)),
        source_format=source_format, quantization=quantization,
        tied_groups=tied, tying_verified=base.tying_verified,
        produced_by=produced_by, schema_version=DELTA_MANIFEST_SCHEMA_VERSION, notes=notes,
    )


# ---------------------------------------------------------------------------------- persistence


def manifest_document(manifest: DeltaManifest) -> dict[str, Any]:
    """The serialisable form, with its own digest recorded alongside."""
    doc = manifest.to_dict()
    doc["manifest_digest"] = manifest.digest
    return doc


def validate_manifest_document(doc: Mapping[str, Any], *, schemas_dir: Path) -> list[str]:
    """Validate against ``schemas/delta_manifest.json``; returns a list of errors (empty = valid)."""
    return validate(dict(doc), load_schema(Path(schemas_dir), "delta_manifest"))


def load_manifest_document(doc: Mapping[str, Any], *, schemas_dir: Path | None = None) -> DeltaManifest:
    """Rebuild a manifest from its document, checking the schema and the recorded digest.

    A document whose ``manifest_digest`` does not match what the content hashes to is an integrity
    failure: the metadata was edited after it was signed off.
    """
    if schemas_dir is not None:
        errors = validate_manifest_document(doc, schemas_dir=schemas_dir)
        if errors:
            raise reject(DeltaReason.SCHEMA_VERSION_MISMATCH, "; ".join(errors))
    if doc.get("schema_version") != DELTA_MANIFEST_SCHEMA_VERSION:
        raise reject(DeltaReason.SCHEMA_VERSION_MISMATCH,
                     f"delta manifest schema_version {doc.get('schema_version')!r} is not supported")
    manifest = DeltaManifest.from_dict(doc)
    recorded = doc.get("manifest_digest")
    if recorded is not None and recorded != manifest.digest:
        raise reject(DeltaReason.DIGEST_MISMATCH,
                     f"{doc.get('delta_id')}: manifest_digest {recorded} != computed {manifest.digest}")
    return manifest


# -------------------------------------------------------------------------------- reconstruction


def apply_delta(base_values: Iterable[float], delta_values: Iterable[float]) -> Iterator[float]:
    """Stream ``base + delta``. Raises on a length mismatch rather than truncating."""
    base_iter = iter(base_values)
    delta_iter = iter(delta_values)
    while True:
        b = next(base_iter, _SENTINEL)
        d = next(delta_iter, _SENTINEL)
        if b is _SENTINEL and d is _SENTINEL:
            return
        if b is _SENTINEL or d is _SENTINEL:
            raise reject(DeltaReason.SHAPE_MISMATCH, "base and delta have different element counts")
        yield float(b) + float(d)


def verify_reconstruction(
    delta: TensorDelta,
    base_values: Sequence[float],
    delta_values: Sequence[float],
    *,
    mode: ReconstructionMode = ReconstructionMode.EXACT,
    tolerance: float = 0.0,
    candidate_values: Sequence[float] | None = None,
) -> ReconstructionCheck:
    """Check that ``base + delta`` reproduces the tensor ``delta`` describes.

    In :attr:`ReconstructionMode.EXACT` the reconstructed digest must equal ``delta.result_digest``;
    nothing else counts. In :attr:`ReconstructionMode.APPROXIMATE` a digest mismatch is tolerated
    when the largest absolute elementwise error is within ``tolerance`` — and the resulting check
    still reports ``exact == False``, so an approximate pass can never be read as an exact one.

    Approximate mode needs the candidate values to measure an error against; without them the only
    honest answer is the digest comparison, so they are required.
    """
    mode = ReconstructionMode(mode)
    if delta.result_digest is None:
        raise InvariantViolation(f"{delta.name}: no result_digest to reconstruct against")
    if delta.base_digest is not None:
        actual_base, _ = tensor_digest(delta.name, delta.shape, delta.dtype, base_values)
        if actual_base != delta.base_digest:
            return ReconstructionCheck(
                tensor_name=delta.name, mode=mode, matched=False,
                expected_digest=delta.result_digest, actual_digest=actual_base,
                tolerance=tolerance if mode is ReconstructionMode.APPROXIMATE else 0.0,
                compared_elements=0,
                detail="base values do not match the base digest recorded in the manifest")
    reconstructed = list(apply_delta(base_values, delta_values))
    actual, count = tensor_digest(delta.name, delta.shape, delta.dtype, reconstructed)
    if count != delta.element_count:
        raise reject(DeltaReason.SHAPE_MISMATCH,
                     f"{delta.name}: reconstructed {count} elements, shape declares {delta.element_count}")
    digest_match = actual == delta.result_digest

    if mode is ReconstructionMode.EXACT:
        return ReconstructionCheck(
            tensor_name=delta.name, mode=mode, matched=digest_match,
            expected_digest=delta.result_digest, actual_digest=actual,
            tolerance=0.0, max_abs_error=0.0, compared_elements=count,
            detail="digest identical" if digest_match else "reconstructed digest differs from the candidate")

    if candidate_values is None:
        raise InvariantViolation("approximate reconstruction requires the candidate values to compare")
    if not tolerance > 0.0:
        raise InvariantViolation("approximate reconstruction requires a positive tolerance")
    if len(candidate_values) != count:
        raise reject(DeltaReason.SHAPE_MISMATCH,
                     f"{delta.name}: candidate has {len(candidate_values)} elements, expected {count}")
    max_error = 0.0
    for got, want in zip(reconstructed, candidate_values):
        if not math.isfinite(got) or not math.isfinite(want):
            return ReconstructionCheck(
                tensor_name=delta.name, mode=mode, matched=False,
                expected_digest=delta.result_digest, actual_digest=actual, tolerance=tolerance,
                max_abs_error=0.0, compared_elements=count,
                detail="a non-finite value cannot be compared against a tolerance")
        max_error = max(max_error, abs(got - want))
    return ReconstructionCheck(
        tensor_name=delta.name, mode=mode, matched=max_error <= tolerance,
        expected_digest=delta.result_digest, actual_digest=actual, tolerance=tolerance,
        max_abs_error=max_error, compared_elements=count,
        detail=("within tolerance (digest identical)" if digest_match
                else f"max |error| {max_error:.3e} vs tolerance {tolerance:.3e}"))


def reconstruct_all(
    manifest: DeltaManifest,
    tensors: Mapping[str, tuple[Sequence[float], Sequence[float]]],
    *,
    mode: ReconstructionMode = ReconstructionMode.EXACT,
    tolerance: float = 0.0,
    candidates: Mapping[str, Sequence[float]] | None = None,
) -> tuple[ReconstructionCheck, ...]:
    """Verify every tensor the manifest describes. ``tensors`` maps name -> (base, delta) values."""
    checks: list[ReconstructionCheck] = []
    for delta in manifest.tensors:
        if delta.name not in tensors:
            raise InvariantViolation(f"no values supplied for tensor {delta.name!r}")
        base_values, delta_values = tensors[delta.name]
        checks.append(verify_reconstruction(
            delta, base_values, delta_values, mode=mode, tolerance=tolerance,
            candidate_values=None if candidates is None else candidates.get(delta.name)))
    return tuple(checks)


def total_elements(base: BaseModelProfile) -> int:
    return sum(element_count(spec.shape) for spec in base.tensors.values())
