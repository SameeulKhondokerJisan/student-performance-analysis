"""Tests for the Flask app and the saved model. They load Artifacts/Model.pkl and Artifacts/Preprocessor.pkl."""
import re
import shutil
from pathlib import Path

import pandas as pd
import pytest

import app as app_module
from src.pipeline.Prediction_pipeline import CustomData, PredictPipeline

FORM = {
    "gender": "female",
    "ethnicity": "group B",
    "parental_level_of_education": "bachelor's degree",
    "lunch": "standard",
    "test_preparation_course": "none",
    "reading_score": "72",
    "writing_score": "74",
}


@pytest.fixture
def client():
    app_module.app.config["TESTING"] = True
    return app_module.app.test_client()


def test_saved_model_predicts_a_score_in_range():
    data = CustomData("female", "group B", "bachelor's degree", "standard", "none", 72, 74).get_data_as_data_frame()
    pred = PredictPipeline().predict(data)
    assert len(pred) == 1
    assert 0 <= float(pred[0]) <= 110


def test_home_page_loads(client):
    response = client.get("/")
    assert response.status_code == 200
    assert b"Predicted math score" not in response.data


def test_form_prediction_is_shown(client):
    response = client.post("/", data=FORM)
    assert response.status_code == 200
    assert b"Predicted math score" in response.data


def test_reading_and_writing_scores_reach_the_model_in_the_right_columns(client, monkeypatch):
    seen = {}

    def fake_predict(self, features: pd.DataFrame):
        seen.update(features.iloc[0].to_dict())
        return [50.0]

    monkeypatch.setattr(PredictPipeline, "predict", fake_predict)
    client.post("/", data={**FORM, "reading_score": "61", "writing_score": "88"})
    assert seen["reading_score"] == 61
    assert seen["writing_score"] == 88


@pytest.mark.parametrize("field,value", [("reading_score", "abc"), ("writing_score", "150"), ("gender", "")])
def test_invalid_form_input_returns_400(client, field, value):
    response = client.post("/", data={**FORM, field: value})
    assert response.status_code == 400


def test_json_api(client):
    payload = {**FORM, "race_ethnicity": FORM["ethnicity"], "reading_score": 72, "writing_score": 74}
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 200
    assert isinstance(response.get_json()["math_score"], float)
    assert client.post("/api/predict", json={}).status_code == 400


def test_form_labels_match_the_score_fields():
    html = Path("templates/home.html").read_text(encoding="utf-8")
    labels = dict((field, text) for field, text in re.findall(r'<label[^>]*for="(\w+)"[^>]*>([^<]+)</label>', html))
    assert labels["reading_score"].startswith("Reading Score")
    assert labels["writing_score"].startswith("Writing Score")
    for field in ("reading_score", "writing_score"):
        assert re.search(rf'<input[^>]*id="{field}"[^>]*name="{field}"', html)


@pytest.mark.parametrize("field,value", [("gender", "other"), ("lunch", "premium")])
def test_unknown_category_returns_400(client, field, value):
    response = client.post("/", data={**FORM, field: value})
    assert response.status_code == 400
    assert b"must be one of" in response.data


@pytest.mark.parametrize("payload", [[1, 2], "text", 5])
def test_json_api_rejects_non_objects(client, payload):
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 400


def test_ingestion_returns_train_then_test(tmp_path, monkeypatch):
    from src.components.Data_ingestion import DataIngestion

    data_dir = tmp_path / "Notebook_Experiments" / "Data"
    data_dir.mkdir(parents=True)
    shutil.copy(Path("Notebook_Experiments/Data/stud.csv"), data_dir / "stud.csv")
    monkeypatch.chdir(tmp_path)
    train_path, test_path = DataIngestion().initiate_data_ingestion()
    assert len(pd.read_csv(train_path)) == 800
    assert len(pd.read_csv(test_path)) == 200
