"""Minimal, dependency-free JSON Schema validator (subset of draft 2020-12).

Supported keywords: type, required, properties, additionalProperties (bool or schema),
items, enum, const, pattern, minimum, maximum, minLength, minItems, uniqueItems, $ref
(local "#/$defs/..." only), oneOf, anyOf. Unknown keywords raise so schemas never
silently use unsupported constraints.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

SUPPORTED = {
    "$schema", "$id", "$defs", "title", "description", "type", "required", "properties",
    "additionalProperties", "items", "enum", "const", "pattern", "minimum", "maximum",
    "minLength", "minItems", "uniqueItems", "$ref", "oneOf", "anyOf", "default", "examples",
}

_TYPES = {
    "object": dict, "array": list, "string": str, "boolean": bool, "null": type(None),
}


class SchemaError(ValueError):
    pass


def _is_type(value: Any, t: str) -> bool:
    if t == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if t == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return isinstance(value, _TYPES[t])


def validate(instance: Any, schema: dict[str, Any], *, root: dict[str, Any] | None = None, path: str = "$") -> list[str]:
    """Return a list of human-readable errors (empty list means valid)."""
    root = root if root is not None else schema
    errors: list[str] = []
    unknown = set(schema) - SUPPORTED
    if unknown:
        raise SchemaError(f"unsupported schema keywords at {path}: {sorted(unknown)}")
    if "$ref" in schema:
        ref = schema["$ref"]
        if not ref.startswith("#/$defs/"):
            raise SchemaError(f"only local $defs refs supported: {ref}")
        return validate(instance, root["$defs"][ref.split("/")[-1]], root=root, path=path)
    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_is_type(instance, t) for t in types):
            return [f"{path}: expected type {types}, got {type(instance).__name__}"]
    if "const" in schema and instance != schema["const"]:
        errors.append(f"{path}: expected const {schema['const']!r}")
    if "enum" in schema and instance not in schema["enum"]:
        errors.append(f"{path}: {instance!r} not in {schema['enum']}")
    if isinstance(instance, str):
        if "pattern" in schema and not re.search(schema["pattern"], instance):
            errors.append(f"{path}: {instance!r} does not match {schema['pattern']}")
        if "minLength" in schema and len(instance) < schema["minLength"]:
            errors.append(f"{path}: shorter than {schema['minLength']}")
    if _is_type(instance, "number"):
        if "minimum" in schema and instance < schema["minimum"]:
            errors.append(f"{path}: {instance} < minimum {schema['minimum']}")
        if "maximum" in schema and instance > schema["maximum"]:
            errors.append(f"{path}: {instance} > maximum {schema['maximum']}")
    if isinstance(instance, dict):
        for key in schema.get("required", []):
            if key not in instance:
                errors.append(f"{path}: missing required property {key!r}")
        props = schema.get("properties", {})
        for key, val in instance.items():
            if key in props:
                errors.extend(validate(val, props[key], root=root, path=f"{path}.{key}"))
            else:
                extra = schema.get("additionalProperties", True)
                if extra is False:
                    errors.append(f"{path}: additional property {key!r} not allowed")
                elif isinstance(extra, dict):
                    errors.extend(validate(val, extra, root=root, path=f"{path}.{key}"))
    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < schema["minItems"]:
            errors.append(f"{path}: fewer than {schema['minItems']} items")
        if schema.get("uniqueItems"):
            seen = [json.dumps(i, sort_keys=True) for i in instance]
            if len(seen) != len(set(seen)):
                errors.append(f"{path}: items are not unique")
        if "items" in schema:
            for i, item in enumerate(instance):
                errors.extend(validate(item, schema["items"], root=root, path=f"{path}[{i}]"))
    for kw in ("oneOf", "anyOf"):
        if kw in schema:
            matches = sum(1 for sub in schema[kw] if not validate(instance, sub, root=root, path=path))
            if (kw == "oneOf" and matches != 1) or (kw == "anyOf" and matches == 0):
                errors.append(f"{path}: {kw} matched {matches} subschemas")
    return errors


def load_schema(schemas_dir: Path, name: str) -> dict[str, Any]:
    p = Path(schemas_dir) / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8"))


def validate_file(instance_path: Path, schema: dict[str, Any]) -> list[str]:
    try:
        instance = json.loads(Path(instance_path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return [f"$: invalid JSON: {exc}"]
    return validate(instance, schema)
