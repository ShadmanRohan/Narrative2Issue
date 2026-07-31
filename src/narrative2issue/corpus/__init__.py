"""Legal corpus construction from official Bangladesh labour-law sources."""

from narrative2issue.corpus.legal_sources import SourceUnit, load_source_units, segment_documents
from narrative2issue.corpus.segmentation import segment_text

__all__ = ["SourceUnit", "load_source_units", "segment_documents", "segment_text"]
