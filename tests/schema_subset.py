"""Tiny JSON Schema subset checker used by offline manifest tests.

The runtime validator stays dependency-free. These tests still check
``manifest_json`` against the committed schema file without adding
``jsonschema`` to the package or CI install set.
"""

from __future__ import annotations


def _resolve(schema, root):
    if isinstance(schema, dict) and "$ref" in schema:
        ref = schema["$ref"]
        if not ref.startswith("#/"):
            raise AssertionError(f"unsupported schema ref: {ref}")
        node = root
        for part in ref[2:].split("/"):
            node = node[part]
        return _resolve(node, root)
    return schema


def _matches_type(instance, expected) -> bool:
    mapping = {
        "object": dict,
        "array": list,
        "string": str,
        "boolean": bool,
        "null": type(None),
    }
    if expected == "number":
        return type(instance) in (int, float) and not isinstance(instance, bool)
    if expected == "integer":
        return type(instance) is int and not isinstance(instance, bool)
    python_type = mapping.get(expected)
    if python_type is None:
        raise AssertionError(f"unsupported schema type: {expected}")
    if expected == "boolean":
        return type(instance) is bool
    return isinstance(instance, python_type)


def schema_errors(instance, schema, root=None, path="$") -> list[str]:
    """Return human-readable violations of the supported schema subset."""
    root = schema if root is None else root
    schema = _resolve(schema, root)
    errors: list[str] = []

    if "const" in schema and instance != schema["const"]:
        errors.append(f"{path}: expected const {schema['const']!r}")
    if "enum" in schema and instance not in schema["enum"]:
        errors.append(f"{path}: {instance!r} is not in enum")

    expected_type = schema.get("type")
    if expected_type is not None:
        types = expected_type if isinstance(expected_type, list) else [expected_type]
        if not any(_matches_type(instance, item) for item in types):
            errors.append(f"{path}: expected type {expected_type!r}")
            return errors

    if "oneOf" in schema:
        matches = [
            not schema_errors(instance, option, root, path) for option in schema["oneOf"]
        ]
        if sum(matches) != 1:
            errors.append(f"{path}: expected exactly one oneOf match")
        return errors

    if isinstance(instance, dict):
        for key in schema.get("required", ()):
            if key not in instance:
                errors.append(f"{path}: missing required key {key}")
        properties = schema.get("properties", {})
        additional = schema.get("additionalProperties", True)
        for key, value in instance.items():
            child = f"{path}.{key}"
            if key in properties:
                errors.extend(schema_errors(value, properties[key], root, child))
            elif additional is False:
                errors.append(f"{child}: additional property")
            elif isinstance(additional, dict):
                errors.extend(schema_errors(value, additional, root, child))

    if isinstance(instance, list):
        if schema.get("uniqueItems") and len(instance) != len({repr(item) for item in instance}):
            errors.append(f"{path}: items must be unique")
        if "minItems" in schema and len(instance) < schema["minItems"]:
            errors.append(f"{path}: expected at least {schema['minItems']} items")
        if "maxItems" in schema and len(instance) > schema["maxItems"]:
            errors.append(f"{path}: expected at most {schema['maxItems']} items")
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for index, item in enumerate(instance):
                errors.extend(schema_errors(item, item_schema, root, f"{path}[{index}]"))

    if isinstance(instance, str) and "minLength" in schema and len(instance) < schema["minLength"]:
        errors.append(f"{path}: shorter than minLength {schema['minLength']}")

    if type(instance) in (int, float) and not isinstance(instance, bool):
        if "minimum" in schema and instance < schema["minimum"]:
            errors.append(f"{path}: below minimum {schema['minimum']}")
        if "maximum" in schema and instance > schema["maximum"]:
            errors.append(f"{path}: above maximum {schema['maximum']}")
        if "exclusiveMinimum" in schema and instance <= schema["exclusiveMinimum"]:
            errors.append(f"{path}: not above exclusiveMinimum {schema['exclusiveMinimum']}")
        if "exclusiveMaximum" in schema and instance >= schema["exclusiveMaximum"]:
            errors.append(f"{path}: not below exclusiveMaximum {schema['exclusiveMaximum']}")

    return errors


def assert_schema_valid(instance, schema) -> None:
    errors = schema_errors(instance, schema)
    assert not errors, errors


def assert_schema_invalid(instance, schema) -> None:
    errors = schema_errors(instance, schema)
    assert errors, "expected schema validation to fail"
