# Data directory

The full Narrative2Issue corpus is **not included in this repository**. The complete dataset (5,060 accepted narratives across train/dev/test partitions, 542 legal source units, and scenario-disjoint splits) will be released separately or added in a future update.

## Expected layout (after release)

```
data/
├── legal_sources/
│   ├── source_units.jsonl      # 542 segmented units with metadata
│   └── manifest.json           # document URLs, effective dates, version IDs
├── taxonomy/
│   └── issue_taxonomy.json     # 11 merged issue classes with anchors
├── narratives/
│   ├── train.jsonl             # 3,300 in-scope training narratives
│   ├── dev.jsonl               # 330 in-scope + 110 OOS development narratives
│   └── test.jsonl              # 1,100 in-scope + 220 OOS test narratives
├── splits/
│   └── scenario_partitions.json
└── sample/
    └── sample_narrative.jsonl  # example record (included now)
```

## Rebuilding from official sources

Statutory text from the Government of Bangladesh is not redistributed here when licensing terms are uncertain. To rebuild the legal corpus:

1. Download the Bangladesh Labour Act, 2006 (as amended), Labour Rules, 2015 (2022 amendment), and DIFE guidance from the official URLs listed in `configs/default.yaml`.
2. Run `scripts/build_corpus.py` to segment documents into source units.
3. Run `scripts/extract_taxonomy.py` and `scripts/generate_narratives.py` (requires OpenAI API key).

See Table II in the paper for the full artifact linkage required to reproduce predictions.

## Sample datapoint

A single illustrative record is provided in `data/sample/sample_narrative.jsonl` to document the JSON schema. It is **not** part of the published train/dev/test splits.

## Corpus statistics (from paper, Table I)

| Partition   | In-scope | OOS | Generated | Accepted |
|-------------|----------|-----|-----------|----------|
| Training    | 3,300    | 0   | 3,900     | 3,300    |
| Development | 330      | 110 | 520       | 440      |
| Test        | 1,100    | 220 | 1,560     | 1,320    |
| **Total**   | **4,730**| **330** | **5,980** | **5,060** |

Of 5,980 generated narratives, 920 (15.4%) were rejected by consistency and leakage filters.
