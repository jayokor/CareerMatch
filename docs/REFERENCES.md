# Sources and implementation credits

## External resources

- The Greenhouse Job Board API supplied the postings. [Greenhouse API](https://developers.greenhouse.io/job-board.html)
- Beautiful Soup extracted readable text from employer HTML. [Beautiful Soup](https://www.crummy.com/software/BeautifulSoup/bs4/doc/)
- Sentence Transformers supplied the frozen 384-dimensional all-MiniLM-L6-v2 encoder. [Pinned model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) · [Sentence Transformers](https://sbert.net/)
- Scikit-learn supplied TF-IDF, logistic regression, StandardScaler, MLPRegressor and classification metrics. NumPy handled feature arrays, pandas tabulated results, Matplotlib drew the experimental plots and joblib serialized the trusted private model bundles. [Scikit-learn](https://scikit-learn.org/stable/user_guide.html) · [Joblib](https://joblib.readthedocs.io/)
- The project implements Precision@K and graded NDCG@K with exponential gain and stable job-ID tie breaking. [Ranking implementation](../src/evaluation/ranking.py)

### Other readings
- TF-IDF and cosine similarity for job recommendations. [bidhayak/job-recommendation-system](https://github.com/bidhayak/job-recommendation-system)
- Semantic resume–job matching. [jackvandervall/resume-job-matcher](https://github.com/jackvandervall/resume-job-matcher)
- Comparison of semantic and lexical matching. [Himajreddy/Intelligent-Resume-Matcher](https://github.com/Himajreddy/Intelligent-Resume-Matcher)

## Course materials

The CS 441 homework notebooks and tips, the Lecture 15 MLP example, and the breast cancer dataset example helped me organize the CareerMatch notebooks and apply logistic regression, MLPs, frozen features, and cosine similarity.

## AI assistance

I used AI for implementation assistance, debugging, development annotation drafts, and the pre-scoring eligibility audit. See the [data description](../data/README.md) for how the development and test labels were created.