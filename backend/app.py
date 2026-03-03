import io
import os
from typing import Tuple

from flask import Flask, jsonify, request
from flask_cors import CORS
from werkzeug.utils import secure_filename

from model_tabular import TabularRiskModel, interpret_risk
from model_cnn import BreastCancerImageModel


MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_IMAGE_EXTENSIONS = {"png", "jpg", "jpeg"}
ALLOWED_REPORT_EXTENSIONS = {"pdf", "docx", "png", "jpg", "jpeg"}


def create_app() -> Flask:
    app = Flask(__name__)

    # Security: limit request size
    app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE_BYTES

    # CORS - adjust origins as needed for production
    CORS(
        app,
        resources={r"/api/*": {"origins": "*"}},
        methods=["POST", "OPTIONS"],
    )

    # Load models once at startup (no training here)
    tabular_model = TabularRiskModel()
    image_model = BreastCancerImageModel()

    @app.after_request
    def add_security_headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    def _file_extension(filename: str) -> str:
        return filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

    def _validate_file(file) -> Tuple[bool, str]:
        if file is None or file.filename == "":
            return False, "No file provided."

        filename = secure_filename(file.filename)
        ext = _file_extension(filename)
        if ext not in ALLOWED_REPORT_EXTENSIONS:
            return False, "Unsupported file type. Allowed: PDF, DOCX, PNG, JPG, JPEG."

        # Peek at content size without storing on disk
        file.stream.seek(0, io.SEEK_END)
        size = file.stream.tell()
        file.stream.seek(0)
        if size > MAX_FILE_SIZE_BYTES:
            return False, "File too large. Maximum allowed size is 10MB."

        return True, ""

    @app.route("/api/health", methods=["GET"])
    def health_check():
        return jsonify({"status": "ok"}), 200

    @app.route("/api/analyze/image", methods=["POST"])
    def analyze_image():
        """
        Handle breast scan image uploads (mammogram / ultrasound / MRI).
        The file is processed entirely in-memory and discarded after use.
        """
        if "file" not in request.files:
            return jsonify({"error": "No file part in request."}), 400
        file = request.files["file"]

        is_valid, msg = _validate_file(file)
        if not is_valid:
            return jsonify({"error": msg}), 400

        filename = secure_filename(file.filename)
        ext = _file_extension(filename)
        if ext not in ALLOWED_IMAGE_EXTENSIONS:
            return jsonify({
                "error": "Currently only image formats (PNG, JPG, JPEG) are supported for scan analysis."
            }), 400

        # Read into memory, then immediately drop the file handle
        image_bytes = file.read()
        file.close()
        del file

        result = image_model.predict(image_bytes)
        risk_level, recommendation = interpret_risk(result.prediction, result.confidence)

        confidence_pct = round(result.confidence * 100.0, 2)

        response = {
            "prediction": result.prediction,
            "confidence": f"{confidence_pct}%",
            "risk_level": risk_level,
            "recommendation": recommendation,
            "explanation": (
                "Prediction is based on an AI image model analyzing global patterns in the uploaded breast scan. "
                "This is a supportive tool and must be interpreted alongside clinical findings."
            ),
            "disclaimer": (
                "This tool is for educational purposes only and does not replace professional medical diagnosis."
            ),
        }

        # Explicitly drop image bytes from memory
        del image_bytes

        return jsonify(response), 200

    @app.route("/api/analyze/tabular", methods=["POST"])
    def analyze_tabular():
        """
        Perform prediction using numeric features from the Breast Cancer Wisconsin dataset.
        Expects JSON with an array of 30 feature values in the key 'features'.
        """
        payload = request.get_json(silent=True) or {}
        features = payload.get("features")
        if not isinstance(features, list) or len(features) == 0:
            return jsonify({"error": "Request must include a non-empty 'features' list."}), 400

        try:
            import numpy as np  # local import to keep global namespace small
            arr = np.asarray(features, dtype=float)
        except Exception:
            return jsonify({"error": "Features must be numeric."}), 400

        result = tabular_model.predict(arr)
        risk_level, recommendation = interpret_risk(result.prediction, result.confidence)
        confidence_pct = round(result.confidence * 100.0, 2)

        response = {
            "prediction": result.prediction,
            "confidence": f"{confidence_pct}%",
            "risk_level": risk_level,
            "recommendation": recommendation,
            "explanation": (
                "Prediction is generated from a tabular machine learning model trained on the Breast Cancer Wisconsin dataset."
            ),
            "probabilities": result.probabilities,
            "disclaimer": (
                "This tool is for educational purposes only and does not replace professional medical diagnosis."
            ),
        }
        return jsonify(response), 200

    return app


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app = create_app()
    # In production, run behind a proper WSGI server and HTTPS terminator.
    app.run(host="0.0.0.0", port=port, debug=True)

