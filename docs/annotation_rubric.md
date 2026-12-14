
## `docs/annotation_rubric.md`

```markdown
# How I labeled jobs

I gave each job two labels. Relevance answers “Would I want to review this job?” Eligibility answers “Do I meet the requirements listed in the posting?” A job can be interesting even if I don’t qualify for it.

Rubric version: `pilot_v1.1`

## Relevance

| Grade | Meaning |
| --- | --- |
| 0 — Irrelevant | The job is outside my interests or background. |
| 1 — Low priority | There is some overlap, but I probably wouldn’t pursue it. |
| 2 — Worth reviewing | The job matches enough of my interests or skills to take a closer look. |
| 3 — High priority | The work, skills, and role level are a strong match for me. |

Grades 2 and 3 count as relevant when evaluating the top ten results.

## Eligibility

| Label | Meaning |
| --- | --- |
| Eligible | I found no conflict between the stated requirements and my profile. |
| Uncertain | The posting or my profile was missing a detail I needed to decide. |
| Ineligible | A mandatory requirement clearly conflicted with my profile or the kind of role I could take. |

I used the posting’s exact wording to explain each decision. Missing a preferred skill did not make me ineligible. For example, “must have an active clearance” and “must be able to obtain a clearance” are different requirements. If I couldn’t verify a required detail, I used **uncertain**.

## Review process

- I labeled specific openings and excluded general applications and talent pools. I kept a specific opening if it only mentioned a talent pool in the company description.
- For development data, I reviewed AI-assisted drafts and tracked approval for each label separately. A new assessment needed human approval before it counted as an approved label.
- I labeled all 50 test jobs myself before seeing predictions. Before testing, an AI-assisted review changed nine eligibility labels. The relevance grades stayed the same. I kept both sets of eligibility labels and used the test jobs only for final evaluation.

See the [data description](../data/README.md) for the sources, split sizes, and label counts.