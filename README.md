# CareerMatch

I built CareerMatch to help me decide which jobs to review first. It ranks postings based on my interests and background. It also flags job requirements I may need to check before applying.

## Results

I collected 4,096 postings, labeled 319, and tested five ranking methods on 50 jobs. Three methods put 10 relevant jobs in their top 10. The hybrid model, which averages the TF-IDF and MLP scores, did the best job of putting high-priority roles first (NDCG@10 of 0.9225).

I labeled the test jobs before seeing any predictions. An AI-assisted review changed nine eligibility labels before testing. All relevance grades stayed the same. The eligibility model scored 54% accuracy on my original labels and 64% on the reviewed labels. It flagged four of ten eligible jobs as ineligible on the reviewed labels, so CareerMatch shows all jobs by default.

## Explore the project

- [See the test results](notebooks/07_final_evaluation.ipynb). Run the first code cell to display the [saved results](results/final_metrics.json). This works without private data.
- [See how jobs are ranked](notebooks/06_recommendations.ipynb). The demo includes fictional postings. Running it requires the private profile, saved models and reports, and the same text encoder used during training.
- [Explore notebooks 01–05](notebooks/) for data preparation, model training, and experiments.

[Data description](data/README.md) · [Labeling rubric](docs/annotation_rubric.md) · [Sources and credits](docs/REFERENCES.md)

## Run locally

From the project folder, use Python 3.12 and `uv` to run the tests or open the notebooks. The tests use sample data.

```sh
uv sync --locked --group dev
uv run --locked python -m pytest -q
uv run --locked jupyter lab notebooks/