"""Frozen v7 taxonomy, deterministic overrides and validation."""
import re
import json
import copy

SCHEMA_VERSION = "v7"
OTHER_DESCRIPTION_MIN_WORDS = 5
OTHER_DESCRIPTION_MAX_WORDS = 10

LEVEL_1_VALUES = ["primary_data", "citation", "background", "other"]
LEVEL_2_VALUES = ["experimental", "computational", "clinical_study", "other"]
DIM_A_VALUES = ["loss_of_function", "gain_of_function", "drug_treatment", "observational", "other"]
DIM_B_VALUES = [
    "targeted_assay",
    "protein_interaction",
    "expression_analysis",
    "phenotypic_assay",
    "chromatin",
    "imaging",
    "omics_scale",
    "other",
]
OMICS_VALUES = ["transcriptomics", "proteomics", "genomics", "epigenomics"]
CONFIDENCE_VALUES = ["high", "medium", "low"]

CLASSIFICATION_FIELDS = {
    "level_1": {"values": LEVEL_1_VALUES, "nullable": False},
    "level_2": {"values": LEVEL_2_VALUES, "nullable": True},
    "level_3_dim_a": {"values": DIM_A_VALUES, "nullable": True},
    "level_3_dim_b": {"values": DIM_B_VALUES, "nullable": True},
}


def other_field(field_name):
    return f"{field_name}_other"


def nullable_enum(values):
    return {"anyOf": [{"type": "null"}, {"type": "string", "enum": values}]}


def word_count(text):
    return len(re.findall(r"\b\S+\b", text or ""))


def clean_description(text):
    if text is None:
        return None
    cleaned = re.sub(r"\s+", " ", str(text)).strip()
    return cleaned or None


def fits_other_description_rule(text):
    if text is None:
        return False
    return OTHER_DESCRIPTION_MIN_WORDS <= word_count(text) <= OTHER_DESCRIPTION_MAX_WORDS



_CITATION_MARKER_PATTERNS = [
    re.compile(r"\[\s*\d+\s*\]"),
    re.compile(r"\[\s*\d+\s*,\s*\d+"),
    re.compile(r"\[\s*\d+\s*-\s*\d+\s*\]"),
    re.compile(r"XREF_BIBR", re.IGNORECASE),
    re.compile(r"\(\s*[A-Z][a-z]+\s+et\s+al\.?,?\s*\d{4}\s*\)"),
    re.compile(r"\(\s*[A-Z][a-z]+\s+and\s+[A-Z][a-z]+,?\s*\d{4}\s*\)"),
]

_SELF_CITATION_PATTERNS = [
    re.compile(r"\b(we|our)\s+(previously|earlier)\s+(showed|reported|demonstrated|found|observed)", re.IGNORECASE),
    re.compile(r"\bour\s+previous\s+(studies?|work|results?|findings?)", re.IGNORECASE),
    re.compile(r"\b(we|our)\s+group\s+(has|have)\s+(previously|earlier)", re.IGNORECASE),
    re.compile(r"\bas\s+we\s+(previously|earlier)\s+(reported|showed|described)", re.IGNORECASE),
]

_EXPLICIT_LOF_METHOD_PATTERNS = [
    re.compile(r"\bknockdown\b", re.IGNORECASE),
    re.compile(r"\bknockout\b", re.IGNORECASE),
    re.compile(r"\bsiRNA\b"),
    re.compile(r"\bshRNA\b"),
    re.compile(r"\bCRISPR\b"),
    re.compile(r"\bRNAi\b"),
    re.compile(r"\bgene\s+silencing\b", re.IGNORECASE),
    re.compile(r"\b[A-Z][A-Za-z0-9_-]*\s+KD\b"),
    re.compile(r"\bKO\s+mice\b", re.IGNORECASE),
    re.compile(r"\b[A-Z][A-Za-z0-9_-]*-KO\b"),
]

_PRIMARY_DATA_PATTERNS = [
    re.compile(r"\bwe\s+(found|show|demonstrate|report|identify|detect|observe|describe)\b", re.IGNORECASE),
    re.compile(r"\bour\s+(results?|data|findings?|experiments?|analysis)\b", re.IGNORECASE),
    re.compile(r"\bthis\s+study\b", re.IGNORECASE),
    re.compile(r"\bhere,?\s+we\b", re.IGNORECASE),
    re.compile(r"\bXREF_FIG\b"),
    re.compile(r"\bFig\.?\s*\d", re.IGNORECASE),
    re.compile(r"\bFigure\s+\d", re.IGNORECASE),
    re.compile(r"\bXREF_SUPPLEMENTARY\b"),
]

_FIGURE_REF_PATTERNS = [
    re.compile(r"\(\s*xref\s*\)"),
    re.compile(r"\(\s*xref\s*,\s*xref\s*\)"),
    re.compile(r"Fig\.?\s*xref", re.IGNORECASE),
    re.compile(r"XREF_FIG"),
    re.compile(r"XREF_SUPPLEMENTARY"),
]


def extract_deterministic_features(evidence_text):
    text = evidence_text or ""

    has_citation_marker = any(p.search(text) for p in _CITATION_MARKER_PATTERNS)
    has_self_citation_marker = any(p.search(text) for p in _SELF_CITATION_PATTERNS)
    has_primary_data_marker = any(p.search(text) for p in _PRIMARY_DATA_PATTERNS)
    has_figure_ref = any(p.search(text) for p in _FIGURE_REF_PATTERNS)

    has_numbered_citation = bool(re.search(r"\[\s*\d+\s*[\],\-]", text))
    has_xref_bibr = bool(re.search(r"XREF_BIBR", text, re.IGNORECASE))
    has_author_year = bool(
        re.search(r"\(\s*[A-Z][a-z]+\s+et\s+al\.?,?\s*\d{4}\s*\)", text)
        or re.search(r"\(\s*[A-Z][a-z]+\s+and\s+[A-Z][a-z]+,?\s*\d{4}\s*\)", text)
    )

    return {
        "has_citation_marker": has_citation_marker,
        "has_strong_citation_marker": has_numbered_citation or has_xref_bibr or has_author_year,
        "has_self_citation_marker": has_self_citation_marker,
        "has_primary_data_marker": has_primary_data_marker,
        "has_figure_ref": has_figure_ref,
        "has_explicit_lof_method": any(p.search(text) for p in _EXPLICIT_LOF_METHOD_PATTERNS),
    }



def set_field(cls, field_name, value, desc=None):
    cls[field_name] = value
    extra_field = other_field(field_name)
    if desc is None:
        cls.pop(extra_field, None)
    else:
        cls[extra_field] = desc


def clear_field(cls, field_name):
    set_field(cls, field_name, None, None)


def force_other(cls, field_name, desc, overrides, reason):
    desc = clean_description(desc)
    set_field(cls, field_name, "other", desc)
    overrides.append(reason)


def normalize_other_fields(cls, overrides):
    fallback_descriptions = {
        "level_1": "evidence provenance type not represented here",
        "level_2": "primary data type not represented here",
        "level_3_dim_a": "experimental perturbation type not represented here",
        "level_3_dim_b": "experimental measurement type not represented here",
    }

    for field_name in CLASSIFICATION_FIELDS:
        desc_name = other_field(field_name)
        value = cls.get(field_name)
        desc = clean_description(cls.get(desc_name))

        if value == "other":
            if not fits_other_description_rule(desc):
                replacement = fallback_descriptions[field_name]
                overrides.append(f"fill_other_field: {desc_name} -> {replacement}")
                cls[desc_name] = replacement
            else:
                cls[desc_name] = desc
        else:
            if desc is not None:
                overrides.append(f"drop_other_field: {desc_name} removed ({field_name}={value})")
            cls.pop(desc_name, None)


def apply_deterministic_overrides(cls, features):
    overrides = []

    if features["has_self_citation_marker"] and cls.get("level_1") != "citation":
        overrides.append(f"self_citation_override: {cls.get('level_1')} -> citation")
        set_field(cls, "level_1", "citation", None)

    elif features["has_strong_citation_marker"] and cls.get("level_1") == "background":
        overrides.append("citation_marker_override: background -> citation")
        set_field(cls, "level_1", "citation", None)

    if features["has_explicit_lof_method"] and cls.get("level_3_dim_a") == "observational":
        overrides.append("explicit_lof_override: observational -> loss_of_function")
        set_field(cls, "level_3_dim_a", "loss_of_function", None)

    level_1 = cls.get("level_1")
    level_2 = cls.get("level_2")

    if level_1 != "primary_data":
        for field_name in ("level_2", "level_3_dim_a", "level_3_dim_b"):
            if cls.get(field_name) is not None or cls.get(other_field(field_name)) is not None:
                overrides.append(f"nulling: {field_name} -> null (level_1={level_1})")
            clear_field(cls, field_name)
        if cls.get("omics_subtype") is not None:
            overrides.append("nulling: omics_subtype -> null")
        cls["omics_subtype"] = None

    elif level_2 != "experimental":
        for field_name in ("level_3_dim_a", "level_3_dim_b"):
            if cls.get(field_name) is not None or cls.get(other_field(field_name)) is not None:
                overrides.append(f"nulling: {field_name} -> null (level_2={level_2})")
            clear_field(cls, field_name)
        if cls.get("omics_subtype") is not None:
            overrides.append("nulling: omics_subtype -> null")
        cls["omics_subtype"] = None

    if cls.get("level_3_dim_b") != "omics_scale" and cls.get("omics_subtype") is not None:
        overrides.append(f"nulling: omics_subtype -> null (level_3_dim_b={cls.get('level_3_dim_b')})")
        cls["omics_subtype"] = None

    if cls.get("level_1") == "primary_data" and cls.get("level_2") == "experimental":
        if cls.get("level_3_dim_a") is None:
            force_other(
                cls,
                "level_3_dim_a",
                "experimental perturbation type not represented here",
                overrides,
                "fill: level_3_dim_a -> other",
            )
        if cls.get("level_3_dim_b") is None:
            force_other(
                cls,
                "level_3_dim_b",
                "experimental measurement type not represented here",
                overrides,
                "fill: level_3_dim_b -> other",
            )

    if cls.get("level_3_dim_b") == "omics_scale" and cls.get("omics_subtype") is None:
        force_other(
            cls,
            "level_3_dim_b",
            "unspecified high-throughput omics assay subtype",
            overrides,
            "omics_consistency: level_3_dim_b omics_scale -> other",
        )

    normalize_other_fields(cls, overrides)
    return cls, overrides



CLASSIFICATION_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "evidence_classifications_v7",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "classifications": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "evidence_index": {"type": "integer"},
                            "level_1": {"type": "string", "enum": LEVEL_1_VALUES},
                            "level_1_other": {"anyOf": [{"type": "null"}, {"type": "string"}]},
                            "level_1_confidence": {"type": "string", "enum": CONFIDENCE_VALUES},
                            "level_2": nullable_enum(LEVEL_2_VALUES),
                            "level_2_other": {"anyOf": [{"type": "null"}, {"type": "string"}]},
                            "level_3_dim_a": nullable_enum(DIM_A_VALUES),
                            "level_3_dim_a_other": {"anyOf": [{"type": "null"}, {"type": "string"}]},
                            "level_3_dim_b": nullable_enum(DIM_B_VALUES),
                            "level_3_dim_b_other": {"anyOf": [{"type": "null"}, {"type": "string"}]},
                            "omics_subtype": nullable_enum(OMICS_VALUES),
                            "reasoning": {"type": "string"},
                        },
                        "required": [
                            "evidence_index",
                            "level_1",
                            "level_1_other",
                            "level_1_confidence",
                            "level_2",
                            "level_2_other",
                            "level_3_dim_a",
                            "level_3_dim_a_other",
                            "level_3_dim_b",
                            "level_3_dim_b_other",
                            "omics_subtype",
                            "reasoning",
                        ],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["classifications"],
            "additionalProperties": False,
        },
    },
}


def validate_classification(cls):
    violations = []

    for field_name, config in CLASSIFICATION_FIELDS.items():
        value = cls.get(field_name)
        desc_name = other_field(field_name)
        desc_value = cls.get(desc_name)

        if value is None and not config["nullable"]:
            violations.append(f"{field_name}=None")
        elif value is not None and value not in config["values"]:
            violations.append(f"{field_name}={value}")

        if value == "other":
            if not fits_other_description_rule(desc_value):
                violations.append(f"{desc_name} invalid for other")
        elif desc_value is not None:
            violations.append(f"{desc_name} present when {field_name}={value}")

    level_1 = cls.get("level_1")
    level_2 = cls.get("level_2")
    dim_a = cls.get("level_3_dim_a")
    dim_b = cls.get("level_3_dim_b")
    omics = cls.get("omics_subtype")

    if level_1 != "primary_data":
        if level_2 is not None:
            violations.append(f"level_1={level_1} but level_2={level_2}")
        if dim_a is not None:
            violations.append(f"level_1={level_1} but level_3_dim_a={dim_a}")
        if dim_b is not None:
            violations.append(f"level_1={level_1} but level_3_dim_b={dim_b}")
        if omics is not None:
            violations.append(f"level_1={level_1} but omics_subtype={omics}")

    elif level_2 != "experimental":
        if dim_a is not None:
            violations.append(f"level_2={level_2} but level_3_dim_a={dim_a}")
        if dim_b is not None:
            violations.append(f"level_2={level_2} but level_3_dim_b={dim_b}")
        if omics is not None:
            violations.append(f"level_2={level_2} but omics_subtype={omics}")

    else:
        if dim_a is None:
            violations.append("experimental but level_3_dim_a=None")
        if dim_b is None:
            violations.append("experimental but level_3_dim_b=None")

    if dim_b != "omics_scale" and omics is not None:
        violations.append(f"level_3_dim_b={dim_b} but omics_subtype={omics}")
    if dim_b == "omics_scale" and omics is None:
        violations.append("level_3_dim_b=omics_scale but omics_subtype=None")
    if omics is not None and omics not in OMICS_VALUES:
        violations.append(f"omics_subtype={omics}")

    return len(violations) == 0, violations


def validate_all_classifications(classifications):
    all_valid = True
    total_violations = 0
    details = []
    for cls in classifications:
        valid, violations = validate_classification(cls)
        if not valid:
            all_valid = False
            total_violations += len(violations)
            details.append({"evidence_index": cls.get("evidence_index"), "violations": violations})
    return all_valid, total_violations, details

SCHEMA = CLASSIFICATION_SCHEMA["json_schema"]["schema"]
FIELDS = ["level_1", "level_2", "level_3_dim_a", "level_3_dim_b", "omics_subtype"]

def check_schema(value, schema):
    """Validate the small JSON-schema subset used by the original classifier."""
    if 'anyOf' in schema:
        for option in schema['anyOf']:
            try:
                check_schema(value, option)
                return
            except ValueError:
                pass
        raise ValueError('No matching anyOf type')
    kind = schema.get('type')
    valid_type = {'object': isinstance(value, dict), 'array': isinstance(value, list),
                  'string': isinstance(value, str), 'integer': type(value) is int,
                  'null': value is None}
    if kind and not valid_type[kind]:
        raise ValueError(f'Expected {kind}')
    if 'enum' in schema and value not in schema['enum']:
        raise ValueError('Invalid enum value')
    if kind == 'object':
        if not set(schema.get('required', [])) <= value.keys():
            raise ValueError('Missing required keys')
        properties = schema.get('properties', {})
        if schema.get('additionalProperties') is False and value.keys() - properties.keys():
            raise ValueError('Unexpected keys')
        for key, child in value.items():
            if key in properties:
                check_schema(child, properties[key])
    if kind == 'array':
        for child in value:
            check_schema(child, schema['items'])


def parse_response(response, statement):
    if response.get('done_reason') == 'length':
        raise ValueError('Response reached output-token limit')
    result = json.loads(response['message']['content'])
    check_schema(result, SCHEMA)
    rows = result['classifications']
    if sorted(r['evidence_index'] for r in rows) != list(range(len(statement['evidences']))):
        raise ValueError('Evidence indices missing or duplicated')
    rows.sort(key=lambda r: r['evidence_index'])
    raw = copy.deepcopy(rows)
    overrides = []
    for row, evidence in zip(rows, statement['evidences']):
        _, changes = apply_deterministic_overrides(
            row, extract_deterministic_features(evidence['evidence_text']))
        overrides.append(changes)
    valid, _, details = validate_all_classifications(rows)
    if not valid:
        raise ValueError(f'Taxonomy violations: {details}')
    return raw, rows, overrides
