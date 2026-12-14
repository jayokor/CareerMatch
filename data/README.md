# CareerMatch data

I collected 4,096 job postings from 13 employer boards using the Greenhouse Job Board API. I cleaned up the text and grouped repeated postings so copies of the same job stayed together.

## How I split the data

I labeled 319 postings. Nine employer boards supplied the training and validation jobs. Four other boards supplied the test jobs.

| Set | Jobs |
| --- | ---: |
| Training pool | 209 |
| Original validation | 30 |
| Supplemental validation | 30 |
| Final test | 50 |

I used the validation sets to choose and check the models. The final ranking models trained on 120 jobs. The eligibility classifier used 200 jobs with approved eligibility labels.

## How I labeled jobs

I gave each job a relevance grade from 0 to 3 and an eligibility label of eligible, uncertain, or ineligible. Of the 50 test jobs, 23 were worth reviewing or high priority. See the [labeling rubric](../docs/annotation_rubric.md) for what each label means.

I reviewed AI-assisted drafts for the development data. I labeled the test jobs myself before seeing any predictions. Before testing, an AI-assisted review changed nine eligibility labels. The relevance grades stayed the same. I kept both sets of eligibility labels and reported results for both.

## What’s public

The repository includes [sample tests](../tests/) and [results for all five rankers](../results/final_metrics.json). My candidate profile, the full posting text, individual labels and predictions, and trained models are private.