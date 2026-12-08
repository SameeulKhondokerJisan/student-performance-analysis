"""Tests for the Flask app and the saved model. They load Artifacts/Model.pkl and Artifacts/Preprocessor.pkl."""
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
