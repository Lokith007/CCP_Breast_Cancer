import React from "react";

function ResultCard({ result }) {
  if (!result) {
    return (
      <div className="result-card empty">
        <h3>Awaiting Analysis</h3>
        <p>
          Upload a breast scan image or report and click <strong>Analyze</strong> to see AI-assisted
          risk assessment here.
        </p>
      </div>
    );
  }

  const { prediction, confidence, risk_level, recommendation, explanation } = result;

  const riskClass =
    risk_level === "High" ? "risk-high" : risk_level === "Medium" ? "risk-medium" : "risk-low";

  return (
    <div className="result-card">
      <h3>AI Diagnosis Summary</h3>

      <div className="result-grid">
        <div className="result-pill">
          <span className="label">Prediction</span>
          <span className={`value prediction ${prediction === "Malignant" ? "malignant" : "benign"}`}>
            {prediction || "N/A"}
          </span>
        </div>

        <div className="result-pill">
          <span className="label">Confidence</span>
          <span className="value">{confidence || "N/A"}</span>
        </div>

        <div className={`result-pill ${riskClass}`}>
          <span className="label">Risk Level</span>
          <span className="value">{risk_level || "N/A"}</span>
        </div>
      </div>

      <div className="result-details">
        <h4>Interpretation</h4>
        <p>{explanation}</p>

        <h4>Medical Recommendation</h4>
        <p>{recommendation}</p>
      </div>
    </div>
  );
}

export default ResultCard;

