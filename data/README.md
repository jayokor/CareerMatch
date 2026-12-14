# Dataset description

CareerMatch uses 4,096 public job postings collected from 13 Greenhouse employer boards. The project defined its own labeling task and curated its own test set. Nine development boards supplied candidates for training and validation. Four separate boards supplied the held-out candidates. Public listings change over time. The evaluation used the saved collection snapshot.

## From a posting to a labeled example

The collector recorded source metadata and employer-supplied job content. Normalization extracted readable descriptions from HTML, canonicalized URLs, fingerprinted descriptions and assigned related postings to duplicate groups. The split checks compared job IDs, duplicate groups, canonical URLs and description fingerprints. A specific job was required for labeling. For example, one conference contact form was excluded from the expansion. The final test sample contained 50 postings drawn from four held-out employers (13, 13, 12 and 12).

The applicant assigned each posting an ordered relevance grade and a separate eligibility status. Development annotations used AI drafts and candidate review/approval. Relevance approval and eligibility approval were recorded separately. The candidate independently labeled the test data without seeing predictions. A pre-scoring, AI-assisted factual audit changed nine test eligibility statuses. The original and audited labels were both evaluated with the same predictions. Relevance stayed fixed.

| Partition | Grade 0 | Grade 1 | Grade 2 | Grade 3 | Total | Purpose |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Training pool | 36 | 46 | 49 | 78 | 209 | Fixed nested sizes in learning curve |
| Original validation | 3 | 7 | 8 | 12 | 30 | Model and size selection |
| Supplemental validation | 3 | 10 | 7 | 10 | 30 | Post-selection development check |
| Held-out test | 16 | 11 | 11 | 12 | 50 | Final comparison |
| **Total** | **58** | **74** | **79** | **108** | **319** | Distinct labeled postings |

The selected 120 training examples are a subset of the first row (13, 26, 32, 49 by grade). The eligibility classifier used the 200 rows in the 209 with separately approved eligibility. All 50 test postings had both judgments. Audited eligibility counts were 10 eligible, 7 uncertain and 33 ineligible. Original counts were 11, 3 and 36. In the audited pool, 8 postings were both relevant and eligible and 5 were relevant and uncertain.

## Fields and access

Each private record links a stable posting ID and split-group ID to title, employer, location, canonical URL, normalized description and fingerprint. Review records add relevance (0–3), eligibility (eligible/uncertain/ineligible), approval status and rubric/profile version. Evidence snippets, rationales and applicant details remain private. Raw employer text, personal profile, model artifacts and row-level labels/predictions are excluded from this distribution. This page is the confidential-data description. The [rubric](../docs/annotation_rubric.md), [collector](../src/collect/greenhouse.py), [synthetic fixtures](../tests/) and [aggregate results](../results/final_metrics.json) are included for inspection.
