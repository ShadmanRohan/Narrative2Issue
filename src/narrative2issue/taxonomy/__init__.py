"""Source-grounded taxonomy extraction and merging."""

from narrative2issue.taxonomy.extract import extract_taxonomy_proposals
from narrative2issue.taxonomy.merge import merge_taxonomy_proposals, load_taxonomy

__all__ = ["extract_taxonomy_proposals", "merge_taxonomy_proposals", "load_taxonomy"]
