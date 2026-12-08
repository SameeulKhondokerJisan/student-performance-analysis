"""Flask app that predicts a student's math score from the form on the home page or from JSON."""
from flask import Flask, jsonify, render_template, request

from src.pipeline.Prediction_pipeline import CustomData, PredictPipeline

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


def parse_inputs(source):
    """Read the five categories and two scores; return (fields, error message)."""
    fields = {}
    for key, form_name in CATEGORICAL.items():
        value = source.get(form_name) or source.get(key)
        if not value:
            return None, f"Missing value for {form_name}."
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
    fields, error = parse_inputs(request.get_json(silent=True) or {})
    if error:
        return jsonify(error=error), 400
    return jsonify(math_score=round(predict_math_score(fields), 2))


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080)
