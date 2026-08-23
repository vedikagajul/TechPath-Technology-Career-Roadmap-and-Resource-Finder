# TechPath 🚀
## Technology Career Roadmap & Resource Finder

TechPath is a simple, beginner-friendly college demonstration built with Python and Streamlit. It helps students explore six technology careers, follow a practical roadmap, discover curated learning links, and receive three educational career matches from a small machine-learning model.

## Objective and Problem Statement

Many students either know the technology career they want but do not know what to learn next, or they are unsure which direction fits their interests. TechPath addresses both situations without accounts, APIs, databases, or personal information.

## Features

- Home page with six career cards
- Data-driven career exploration and career detail pages
- Visual beginner/intermediate/advanced roadmaps
- Searchable and filterable resources
- Manually curated real GitHub repositories, with no GitHub API
- Free and paid courses
- Free and paid certifications
- Beginner, intermediate, and advanced project ideas
- Questionnaire with a Random Forest career recommender
- Top three career matches with dynamic explanations
- Dataset inspection, quality checks, model metrics, and two visualizations
- About page with limitations and extension guidance

## Technology Stack

Python, Streamlit, JSON, CSV, pandas, NumPy, Matplotlib, Seaborn, and scikit-learn.

## Folder Structure

```text
TechPath/
├── app.py
├── data/
│   ├── careers.json
│   ├── resources.json
│   ├── courses.json
│   ├── certifications.json
│   ├── projects.json
│   ├── videos.json
│   └── career_dataset.csv
├── ml/
│   ├── preprocess.py
│   ├── train_model.py
│   └── recommend.py
├── utils/
│   ├── data_loader.py
│   └── helpers.py
├── requirements.txt
└── README.md
```

`assets/logo.png` is optional. The interface uses an emoji logo, so the application works without an image file.

## Installation and Running

From the `TechPath` folder:

```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

## Data Science Component

The Data Insights page demonstrates:

1. Data collection: the sample questionnaire dataset is stored in `data/career_dataset.csv`.
2. Data cleaning: duplicate rows and rows with missing required values are removed before training.
3. Exploratory analysis: row count, feature count, missing values, duplicates, sample rows, and group averages are shown.
4. Visualization: a career distribution bar chart and a career-by-feature average heatmap use Seaborn and Matplotlib.
5. Feature analysis: the heatmap helps compare the interest and skill patterns used by the model.

## Machine Learning Component

The recommender uses the following flow:

1. Select the 13 questionnaire features shared with the CSV.
2. Remove duplicate or incomplete records.
3. Split the data into training and test sets with `random_state=42`.
4. Train Random Forest, Decision Tree, and Logistic Regression for comparison.
5. Calculate accuracy, precision, recall, and F1 score on the held-out test set.
6. Retrain the final Random Forest on the cleaned dataset.
7. Convert questionnaire answers into one row with the same feature order.
8. Return the top three careers from the model's predicted class probabilities.

This is a demonstration model trained on a synthetic sample dataset. It should not be considered a scientifically validated career assessment.

## Dataset Explanation

Each row is one sample student profile. Columns such as `AI`, `Data`, `Python`, and `ProblemSolving` contain ratings from 1 to 5. `Career` is the target label. The examples are balanced across six careers and illustrate plausible patterns, not real survey results.

## Extending the Project

### Add a career

Add an object to `data/careers.json` with a unique `id`, display `name`, skills, roadmap stages, and difficulty. Add matching resource, course, certification, and project objects using that ID. To use the ML recommender for the new label, also add balanced rows to `career_dataset.csv` using the same feature columns.

### Add resources

Add an object to `data/resources.json` with its title, description, career ID or `all`, skill, type, difficulty, access flag, provider, and real URL. GitHub resources can use the `github` field. Prompt Engineering resources use the `Prompt Engineering` or `Prompt Evaluation` skill labels.

### Add courses

Add a course object to `data/courses.json`. Use `free_or_paid` as `Free` or `Paid`, and avoid inventing an exact price when it changes by region or subscription.

### Add certifications

Add a certification object to `data/certifications.json` with an official provider URL. Use a descriptive price such as `Exam fee varies by region` when appropriate.

### Add projects

Add a project object to `data/projects.json` with a matching career ID, difficulty, problem statement, skills, technologies, outcome, and suggested resources.

Projects can also include `github_reference`, `tutorial_url`, `additional_resources`, and optional links are omitted from the buttons when unavailable. The Projects page guides learners from understanding the problem, through studying a reference and tutorial, to building and improving their own portfolio version.

### Add videos

Add video objects to `data/videos.json` with a title, description, career ID, skill, difficulty, platform, real URL, and `free_or_paid`. The Videos page provides the Watch Video button and simple filters.

## Limitations

- The dataset is small, synthetic, and designed for teaching.
- A probability is a model score, not a guarantee or aptitude measurement.
- Resource links and prices can change over time and should be checked before use.
- Version 1 intentionally has no accounts, database, external APIs, or personalization history.

## Future Improvements

A larger validated survey dataset, richer evaluation, user-selectable learning plans, link health checks, and optional progress tracking could be added later without changing the basic data-driven structure.
