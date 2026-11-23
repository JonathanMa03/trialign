"""Consolidate exact repeated records without merging distinct atomic concepts."""

import json

# Source prose alone is not identity: pregnancy and lactation may share a sentence.
FIELDS = (
    "entity",
    "source",
    "criterion_type",
    "parent_statement",
    "governing_context",
    "comparator",
    "value",
    "unit",
    "lower_bound",
    "lower_inclusive",
    "upper_bound",
    "upper_inclusive",
    "negated",
    "qualifier",
    "temporal",
    "repetition",
    "logical_operator",
)


def canonical_records(rows):
    groups = {}
    for row in sorted(rows, key=lambda r: r["criterion_id"]):
        signature = json.dumps({k: row.get(k) for k in FIELDS}, sort_keys=True, ensure_ascii=False)
        groups.setdefault(signature, []).append(row)
    records, aliases = [], {}
    for group in groups.values():
        canonical = group[0]
        records.append(canonical)
        for row in group:
            aliases[row["criterion_id"]] = canonical["criterion_id"]
    return records, aliases
