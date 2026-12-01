"""MatSciBERT NER helpers (Matscholar BIO tags)."""

MATSCHOLAR_LABELS = [
    "B-APL",
    "B-CMT",
    "B-DSC",
    "B-MAT",
    "B-PRO",
    "B-SMT",
    "B-SPL",
    "I-APL",
    "I-CMT",
    "I-DSC",
    "I-MAT",
    "I-PRO",
    "I-SMT",
    "I-SPL",
    "O",
]

ENTITY_TYPES = ["APL", "CMT", "DSC", "MAT", "PRO", "SMT", "SPL"]
MAX_SEQ_LEN = 512
