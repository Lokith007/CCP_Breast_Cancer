import React, { useState } from "react";
import axios from "axios";
import ResultCard from "./components/ResultCard.jsx";

const API_BASE_URL = "http://localhost:5000";

function App() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [isDragging, setIsDragging] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");

  const resetState = () => {
    setResult(null);
    setError("");
  };

  const handleFileChange = (event) => {
    const file = event.target.files?.[0];
    if (!file) return;
    handleNewFile(file);
  };

  const handleNewFile = (file) => {
    resetState();
    setSelectedFile(file);

    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
      setPreviewUrl(null);
    }

    if (file.type.startsWith("image/")) {
      const url = URL.createObjectURL(file);
      setPreviewUrl(url);
    } else {
      setPreviewUrl(null);
    }
  };

  const handleDragOver = (event) => {
    event.preventDefault();
    event.stopPropagation();
    setIsDragging(true);
  };

  const handleDragLeave = (event) => {
    event.preventDefault();
    event.stopPropagation();
    setIsDragging(false);
  };

  const handleDrop = (event) => {
    event.preventDefault();
    event.stopPropagation();
    setIsDragging(false);
    const file = event.dataTransfer.files?.[0];
    if (!file) return;
    handleNewFile(file);
  };

  const handleAnalyze = async () => {
    if (!selectedFile) {
      setError("Please upload a breast scan image or report first.");
      return;
    }

    setIsLoading(true);
    setError("");
    setResult(null);

    try {
      const formData = new FormData();
      formData.append("file", selectedFile);

      const isImage = selectedFile.type.startsWith("image/");
      const endpoint = isImage ? "/api/analyze/image" : "/api/analyze/image";

      const response = await axios.post(`${API_BASE_URL}${endpoint}`, formData, {
        headers: {
          "Content-Type": "multipart/form-data",
        },
      });

      setResult(response.data);
    } catch (err) {
      const message =
        err.response?.data?.error ||
        "An unexpected error occurred while analyzing the file.";
      setError(message);
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="app-root">
      <header className="app-header">
        <div className="brand">
          <span className="brand-badge">AI</span>
          <h1>Breast Cancer Diagnosis System</h1>
        </div>
        <p className="subtitle">
          AI-powered decision support tool for breast cancer risk assessment.
        </p>
      </header>

      <main className="app-main">
        <section className="upload-section">
          <div
            className={`upload-dropzone ${isDragging ? "dragging" : ""}`}
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
          >
            <div className="upload-icon">⬆</div>
            <h2>Upload Breast Scan or Report</h2>
            <p>
              Drag and drop a mammogram, ultrasound, MRI image, or medical report
              (PDF / DOCX / image), or click to browse.
            </p>
            <input
              id="file-input"
              type="file"
              accept=".png,.jpg,.jpeg,.pdf,.docx"
              onChange={handleFileChange}
            />
            <label htmlFor="file-input" className="upload-button">
              Choose File
            </label>
            {selectedFile && (
              <div className="file-info">
                <span className="file-name">{selectedFile.name}</span>
                <span className="file-size">
                  {(selectedFile.size / (1024 * 1024)).toFixed(2)} MB
                </span>
              </div>
            )}
          </div>

          {previewUrl && (
            <div className="preview-card">
              <h3>Image Preview</h3>
              <img src={previewUrl} alt="Preview" />
            </div>
          )}

          <button
            className="primary-button"
            onClick={handleAnalyze}
            disabled={!selectedFile || isLoading}
          >
            {isLoading ? "Analyzing..." : "Analyze"}
          </button>

          {error && <div className="error-banner">{error}</div>}
        </section>

        <section className="result-section">
          <ResultCard result={result} />
          <div className="disclaimer-card">
            <h3>Medical Disclaimer</h3>
            <p>
              This tool is for educational purposes only and does not replace
              professional medical diagnosis, advice, or treatment. Always
              consult a qualified healthcare provider for clinical decisions.
            </p>
          </div>
        </section>
      </main>

      {isLoading && (
        <div className="loading-overlay">
          <div className="spinner" />
          <p>Analyzing scan with AI model...</p>
        </div>
      )}
    </div>
  );
}

export default App;

