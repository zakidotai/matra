"""MatSciBERT relation classification (synthesis-procedure labels)."""

RELATION_LABELS = [
    "Amount_Of",
    "Apparatus_Attr_Of",
    "Apparatus_Of",
    "Atmospheric_Material",
    "Brand_Of",
    "Condition_Of",
    "Coref_Of",
    "Descriptor_Of",
    "Next_Operation",
    "Number_Of",
    "Participant_Material",
    "Property_Of",
    "Recipe_Precursor",
    "Recipe_Target",
    "Solvent_Material",
    "Type_Of",
]

MAX_SEQ_LEN = 512
MARKER_TOKENS = ["[E1]", "[/E1]", "[E2]", "[/E2]"]
