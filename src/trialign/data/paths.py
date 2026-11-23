"""Current data locations and aliases for immutable, historically recorded paths."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CORPUS = Path("data/current/corpus/trial100_v1.parquet")
SOURCE_WORKBOOK = Path("data/current/corpus/trial100_v1.xlsx")
FAMILY_AUDIT = Path("data/current/support/family_audit_v1")
PARTITIONS = Path("data/current/support/partitions_v1")
IMPORTANCE_WORKBOOK = Path("data/current/reviews/criterion_importance_review.xlsx")
PAIR_WORKBOOK = Path("data/current/reviews/pair_relationship_review.xlsx")
IMPORTANCE_PROPOSALS = Path("data/working/importance_proposals_v1")
PAIR_ARCHIVE = Path("data/archive/pair_pilot_v1")

# Most specific aliases must precede their containing historical directories.
# Frozen JSON manifests retain these original names and original byte hashes.
DATA_MOVES = (
    (
        "data/processed/pair_pilot_v1/trialign_scoring_review_template_v1.xlsx",
        str(IMPORTANCE_WORKBOOK),
    ),
    ("data/processed/pair_pilot_v1/trial100_v1_pair_labeling.xlsx", str(PAIR_WORKBOOK)),
    ("data/processed/pair_pilot_v1/importance_proposals_v1", str(IMPORTANCE_PROPOSALS)),
    ("data/processed/pair_pilot_v1/full_data_pilot_v1", "data/archive/training/full_data_pilot_v1"),
    ("data/processed/trial100_v1.parquet.manifest.json", str(CORPUS) + ".manifest.json"),
    ("data/processed/trial100_v1.parquet", str(CORPUS)),
    ("data/processed/family_audit_v1", str(FAMILY_AUDIT)),
    ("data/processed/partitions_v1", str(PARTITIONS)),
    ("data/processed/pair_pilot_v1", str(PAIR_ARCHIVE)),
    ("data/trial100_notreviewed.xlsx", "data/archive/extractions/trial100_notreviewed.xlsx"),
    ("data/trial100_v1.xlsx", str(SOURCE_WORKBOOK)),
    ("data/processed", "data/working"),
)


def _translate(relative, pairs):
    text = Path(relative).as_posix()
    for old, new in pairs:
        if text == old or text.startswith(old + "/"):
            return Path(new + text[len(old) :])
    return Path(relative)


def current_data_path(relative):
    return _translate(relative, DATA_MOVES)


def recorded_data_path(relative):
    """Original identity used as a key by the frozen v1 manifests."""
    reverse = sorted(((new, old) for old, new in DATA_MOVES), key=lambda p: -len(p[0]))
    return _translate(relative, reverse)


def data_path(root, path):
    """Resolve old inputs without modifying their frozen provenance records.

    Canonical files win. An old path is still readable in an unmigrated fixture
    or checkout. Paths outside this repository are left alone.
    """
    root, path = Path(root).absolute(), Path(path)
    if path.is_absolute():
        try:
            relative = path.relative_to(root)
        except ValueError:
            return path
    else:
        relative = path
    candidate = root / current_data_path(relative)
    original = root / relative
    return candidate if candidate.exists() or not original.exists() else original
