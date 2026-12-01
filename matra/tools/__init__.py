"""Import tools so they register themselves."""

from . import keywords  # noqa: F401
from . import crossref  # noqa: F401
from . import download  # noqa: F401
from . import prepare_xml  # noqa: F401
from . import prepare_tables  # noqa: F401
from . import extract_composition  # noqa: F401
from . import extract_property  # noqa: F401
from . import build_kb  # noqa: F401
from . import slurm_submit  # noqa: F401
from . import periodic_table  # noqa: F401
from . import extract_paper_keywords  # noqa: F401
from . import extract_abstract_ner  # noqa: F401
from . import plot_ner_graph  # noqa: F401
from . import classify_relations  # noqa: F401
