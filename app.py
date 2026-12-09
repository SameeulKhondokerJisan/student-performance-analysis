"""Flask app that predicts a student's math score from the form on the home page or from JSON."""
from functools import lru_cache

from flask import Flask, jsonify, render_template, request

from src.pipeline.Prediction_pipeline import CustomData, PredictPipeline, load_artifacts

application = Flask(__name__)
app = application

CATEGORICAL = {
    "gender": "gender",
    "race_ethnicity": "ethnicity",
    "parental_level_of_education": "parental_level_of_education",
    "lunch": "lunch",
    "test_preparation_course": "test_preparation_course",
}
SCORES = ("reading_score", "writing_score")


@lru_cache(maxsize=1)
def known_categories():
    """Category values the saved preprocessor was fitted on; anything else would make the encoder fail."""
    _, preprocessor = load_artifacts()
    for name, transformer, columns in preprocessor.transformers_:
        if name == "cat_pipelines":
            encoder = transformer.named_steps["one_hot_encoder"]
            return {col: {str(v) for v in cats} for col, cats in zip(columns, encoder.categories_)}
    return {}


def parse_inputs(source):
    """Read the five categories and two scores; return (fields, error message)."""
    fields = {}
    for key, form_name in CATEGORICAL.items():
        value = source.get(form_name) or source.get(key)
        if not value:
            return None, f"Missing value for {form_name}."
        allowed = known_categories().get(key)
        if allowed and value not in allowed:
            return None, f"{form_name} must be one of: {', '.join(sorted(allowed))}."
        fields[key] = value
    for key in SCORES:
        try:
            score = float(source.get(key))
        except (TypeError, ValueError):
            return None, f"{key} must be a number."
        if not 0 <= score <= 100:
            return None, f"{key} must be between 0 and 100."
        fields[key] = score
    return fields, None


def predict_math_score(fields):
    data = CustomData(**fields).get_data_as_data_frame()
    return float(PredictPipeline().predict(data)[0])


@app.route("/", methods=["GET", "POST"])
def predict_datapoint():
    if request.method == "GET":
        return render_template("home.html")
    fields, error = parse_inputs(request.form)
    if error:
        return render_template("home.html", error=error), 400
    return render_template("home.html", results=round(predict_math_score(fields), 2))


@app.post("/api/predict")
def predict_api():
    """JSON version of the form: {"gender": ..., "race_ethnicity": ..., ..., "reading_score": 72, "writing_score": 74}."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error="Send a JSON object with the seven fields."), 400
    fields, error = parse_inputs(payload)
    if error:
        return jsonify(error=error), 400
    return jsonify(math_score=round(predict_math_score(fields), 2))


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080)
