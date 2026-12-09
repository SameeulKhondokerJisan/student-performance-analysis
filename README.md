# Student Performance Analysis and Prediction

[![CI](https://github.com/SameeulKhondokerJisan/student-performance-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/SameeulKhondokerJisan/student-performance-analysis/actions/workflows/ci.yml)

A machine learning pipeline and Flask web app that predicts a student's math score from gender, race/ethnicity group, parental education, lunch type, test preparation and the reading and writing scores.

## Data

`Notebook_Experiments/Data/stud.csv`: 1,000 students with `gender`, `race_ethnicity`, `parental_level_of_education`, `lunch`, `test_preparation_course` and `math_score`, `reading_score`, `writing_score`. The exploratory analysis is in `Notebook_Experiments/Exploratory_Data_Analysis.ipynb` and the model comparison in `Notebook_Experiments/Model_Training.ipynb`.

## How it works

1. `src/components/Data_ingestion.py` reads the data and makes an 800/200 train/test split (`Artifacts/Train_Data.csv`, `Artifacts/Test_Data.csv`).
2. `src/components/Data_transformation.py` builds the preprocessor: median imputation and scaling for the two scores, most-frequent imputation, one-hot encoding and scaling for the five categories (`Artifacts/Preprocessor.pkl`).
3. `src/components/Model_trainer.py` tunes six regressors with grid search (Random Forest, Decision Tree, Gradient Boosting, Linear Regression, CatBoost, AdaBoost) and saves the one with the best R² on the 200-row test split (`Artifacts/Model.pkl`), provided it reaches 0.6. The saved model is a Linear Regression with a test R² of 0.88.
4. `app.py` serves a form at `/` and a JSON endpoint at `/api/predict`, both through `src/pipeline/Prediction_pipeline.py`.

Retrain with `python -m src.pipeline.Training_pipeline` from the repository root. It rewrites the files in `Artifacts/`.

## Run it

Use Python 3.12: the saved model was made with scikit-learn 1.3.2, which has no wheels for newer Python versions, so the versions in `requirements.txt` are pinned.

```bash
git clone https://github.com/SameeulKhondokerJisan/student-performance-analysis.git
cd student-performance-analysis
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open `http://localhost:8080`. The JSON endpoint takes the same fields:

```bash
curl -X POST http://localhost:8080/api/predict -H "Content-Type: application/json" \
  -d '{"gender": "female", "race_ethnicity": "group B", "parental_level_of_education": "bachelor'"'"'s degree", "lunch": "standard", "test_preparation_course": "none", "reading_score": 72, "writing_score": 74}'
```

Scores must be numbers from 0 to 100; missing or invalid input returns HTTP 400 with a message.

## Docker

```bash
docker build -t student-performance .
docker run -p 8080:8080 student-performance
```

The image runs the app with gunicorn as a non-root user.

## Tests

```bash
pip install -r requirements-dev.txt
ruff check .
python -m pytest -q
```

The tests load the saved model, check that reading and writing scores reach the model in the right columns, and cover the form, the JSON endpoint and invalid input. GitHub Actions runs them, builds the Docker image and requests the home page on every push and pull request.

## Project structure

```text
Artifacts/              train/test data, preprocessor and model (pickles)
Notebook_Experiments/   EDA and model comparison notebooks, raw data
src/components/         ingestion, transformation, training
src/pipeline/           prediction pipeline
templates/, static/     web form
tests/                  pytest tests
app.py                  Flask app
```

## Credits

This project started from code by Kalyan, who is named as the author in `setup.py`.

## License

GPL-3.0. See [LICENSE](LICENSE).
