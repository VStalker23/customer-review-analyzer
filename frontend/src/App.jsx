import { useRef, useState } from "react";
import "./App.css";
function App() {
  const [review, setReview] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [csvFile, setCsvFile] = useState(null);
  const [csvResult, setCsvResult] = useState(null);
  const [csvLoading, setCsvLoading] = useState(false);
  const [csvError, setCsvError] = useState("");
  const fileInputRef = useRef(null);
  const API_URL = (
  import.meta.env.VITE_API_URL || "http://127.0.0.1:8000"
).replace(/\/+$/, "");

  async function analyzeReview(event) {
    event.preventDefault();

    const text = review.trim();
    if (!text) return;

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const response = await fetch(`${API_URL}/predict`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ review: text }),
      });

      if (!response.ok) {
        throw new Error(
          `Analysis failed (HTTP ${response.status}). Please try again.`,
        );
      }

      const data = await response.json();
      setResult(data);
    } catch (err) {
      setError(
        err instanceof TypeError
          ? "Cannot reach the API. Check that FastAPI is running."
          : err.message,
      );
    } finally {
      setLoading(false);
    }
  }
  async function analyzeCsv(event) {
    event.preventDefault();

    if (!csvFile) return;

    setCsvLoading(true);
    setCsvError("");
    setCsvResult(null);

    const formData = new FormData();
    formData.append("file", csvFile);

    try {
      const response = await fetch(`${API_URL}/predict-csv`, {
        method: "POST",
        body: formData,
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          typeof data.detail === "string"
            ? data.detail
            : `Upload failed (HTTP ${response.status}).`,
        );
      }

      setCsvResult(data);
    } catch (err) {
      setCsvError(
        err instanceof TypeError
          ? "Cannot reach the API. Check that FastAPI is running."
          : err.message,
      );
    } finally {
      setCsvLoading(false);
    }
  }

  function downloadResults() {
    if (!csvResult) return;

    function escapeCell(value) {
      let text = String(value);

      // Prevent spreadsheet apps from treating review text as a formula.
      if (/^\s*[=+\-@]/.test(text)) {
        text = "'" + text;
      }

      return `"${text.replaceAll('"', '""')}"`;
    }

    const rows = [
      ["review", "sentiment"],
      ...csvResult.results.map((item) => [item.review, item.sentiment]),
    ];

    const csv = rows.map((row) => row.map(escapeCell).join(",")).join("\r\n");

    const blob = new Blob(["\uFEFF", csv], {
      type: "text/csv;charset=utf-8;",
    });

    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");

    link.href = url;
    link.download = "review_results.csv";

    document.body.appendChild(link);
    link.click();
    link.remove();

    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  return (
    <main>
      <h1>Customer Review Analyzer</h1>
      <p>Analyze the sentiment of an English product review.</p>

      <form onSubmit={analyzeReview}>
        <label htmlFor="review">Your review</label>
        <br />

        <textarea
          id="review"
          rows={6}
          maxLength={5000}
          placeholder="The headphones are comfortable and sound great."
          value={review}
          onChange={(event) => {
            setReview(event.target.value);
            setResult(null);
            setError("");
          }}
          disabled={loading}
          required
        />

        <br />

        <button type="submit" disabled={loading || !review.trim()}>
          {loading ? "Analyzing..." : "Analyze"}
        </button>
      </form>

      {error && <p role="alert">{error}</p>}

      <div aria-live="polite">
        {result && (
          <section>
            <h2>Sentiment: {result.sentiment}</h2>
            <p>{result.review}</p>
          </section>
        )}
      </div>

      <p>
        This model predicts positive or negative sentiment. It does not
        recognize a neutral category.
      </p>

      <section>
        <h2>Analyze a CSV file</h2>
        <p>
          Upload a CSV with a column named <code>review</code>. Maximum: 1,000
          reviews and 2 MB.
        </p>

        <form onSubmit={analyzeCsv}>
          <label htmlFor="csv-file">Reviews CSV</label>
          <br />

          <input
            id="csv-file"
            ref={fileInputRef}
            type="file"
            accept=".csv"
            disabled={csvLoading}
            onChange={() => {
              setCsvFile(fileInputRef.current?.files?.[0] ?? null);
              setCsvResult(null);
              setCsvError("");
            }}
          />

          <button type="submit" disabled={!csvFile || csvLoading}>
            {csvLoading ? "Analyzing..." : "Analyze CSV"}
          </button>
        </form>

        {csvError && <p role="alert">{csvError}</p>}

        <div aria-live="polite">
          {csvResult && (
            <>
              <p>
                Total: {csvResult.total}
                {" | "}Positive: {csvResult.positive}
                {" | "}Negative: {csvResult.negative}
              </p>
              <button type="button" onClick={downloadResults}>
                Download results
              </button>
              <table>
                <thead>
                  <tr>
                    <th scope="col">Review</th>
                    <th scope="col">Sentiment</th>
                  </tr>
                </thead>

                <tbody>
                  {csvResult.results.map((item, index) => (
                    <tr key={index}>
                      <td>{item.review}</td>
                      <td>{item.sentiment}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </>
          )}
        </div>
      </section>
    </main>
  );
}

export default App;
