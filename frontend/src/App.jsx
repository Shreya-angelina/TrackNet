import { useEffect, useRef, useState } from "react";
import "./App.css";

// Placeholder threshold; not yet calibrated against a held-out dataset.
const INCONCLUSIVE_THRESHOLD = 75;
const MAX_IMAGE_BYTES = 10 * 1024 * 1024;

const examples = [
  {
    image: "/images/real-portrait.jpg",
    label: "Real",
    source: "True source · Real",
    title: "A moment, as it happened.",
    description: "Natural light, human detail, and a story behind the frame.",
    alt: "A woman reading a book in natural light",
  },
  {
    image: "/images/ai-landscape.jpg",
    label: "AI",
    source: "True source · AI-generated",
    title: "A world that never was.",
    description: "Dreamlike scenery, built entirely from a prompt.",
    alt: "A surreal, pink mountain landscape with a floating glass sphere",
  },
  {
    image: "/images/real-pumpkins.jpg",
    label: "Real",
    source: "True source · Real",
    title: "The beauty of ordinary.",
    description: "An everyday scene, full of real-world texture.",
    alt: "A sunlit collection of pumpkins in a garden",
  },
  {
    image: "/images/ai-street.jpg",
    label: "AI",
    source: "True source · AI-generated",
    title: "Patterns with a strange rhythm.",
    description: "A stone walkway with the uncanny repetition of a generated scene.",
    alt: "A surreal, AI-generated walkway made of irregular stone-like tiles",
  },
];

function ArrowIcon() {
  return (
    <svg aria-hidden="true" viewBox="0 0 20 20" fill="none">
      <path d="M4.25 10h11.5M10 4.25 15.75 10 10 15.75" />
    </svg>
  );
}

function ProbabilityBreakdown({ result, confidence }) {
  const aiProbability = Number(
    result.probabilities?.["AI-generated"] ??
      (result.prediction === "AI-generated" ? confidence : 100 - confidence),
  );
  const realProbability = Number(
    result.probabilities?.Real ??
      (result.prediction === "Real" ? confidence : 100 - confidence),
  );
  const margin = Math.abs(aiProbability - realProbability);
  const aiShare = Math.min(1, Math.max(0, aiProbability / 100));
  const realShare = Math.min(1, Math.max(0, realProbability / 100));
  const entropy =
    aiShare === 0 || realShare === 0
      ? 0
      : -((aiShare * Math.log2(aiShare) + realShare * Math.log2(realShare)) * 100);

  return (
    <div className="probability-breakdown" aria-label="Model class probabilities">
      <div className="probability-heading">
        <span>Model score split</span>
        <span>Softmax probabilities</span>
      </div>
      <div
        className="probability-stack"
        role="img"
        aria-label={`AI-generated ${aiProbability.toFixed(2)} percent, Real ${realProbability.toFixed(2)} percent`}
      >
        <span className="probability-ai" style={{ width: `${aiProbability}%` }} />
        <span className="probability-real" style={{ width: `${realProbability}%` }} />
      </div>
      <div className="probability-values">
        <span><i className="probability-key ai-key" />AI <strong>{aiProbability.toFixed(2)}%</strong></span>
        <span><i className="probability-key real-key" />Real <strong>{realProbability.toFixed(2)}%</strong></span>
      </div>
      <div className="model-metrics">
        <div><span>Top score</span><strong>{confidence.toFixed(2)}%</strong></div>
        <div><span>Score margin</span><strong>{margin.toFixed(2)} pts</strong></div>
        <div><span>Uncertainty</span><strong>{entropy.toFixed(1)}%</strong></div>
      </div>
      <p className="metric-note">These values summarize the model’s two-class softmax output. They are not calibrated certainty or separate visual cues.</p>
    </div>
  );
}

function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [dragging, setDragging] = useState(false);
  const [history, setHistory] = useState([]);
  const [exampleResults, setExampleResults] = useState({});
  const [heroExampleIndex, setHeroExampleIndex] = useState(1);
  const fileInputRef = useRef(null);
  const heroExample = examples[heroExampleIndex];

  const selectFile = (selectedFile) => {
    if (!selectedFile) return;

    if (!["image/jpeg", "image/png", "image/webp"].includes(selectedFile.type)) {
      setError("This file type is not supported. Choose a JPG, PNG, or WebP image.");
      setFile(null);
      setPreview("");
      setResult(null);
      return;
    }

    if (selectedFile.size > MAX_IMAGE_BYTES) {
      setError("This image is larger than 10 MB. Choose a smaller original image and try again.");
      setFile(null);
      setPreview("");
      setResult(null);
      return;
    }

    setFile(selectedFile);
    const reader = new FileReader();
    reader.onload = () => setPreview(String(reader.result));
    reader.onerror = () =>
      setError("The image preview could not be read. Choose another file and try again.");
    reader.readAsDataURL(selectedFile);
    setResult(null);
    setError("");
  };

  const readClipboard = async () => {
    if (!navigator.clipboard?.read) {
      setError("Clipboard images are not supported by this browser. Choose a file instead.");
      return;
    }

    try {
      const clipboardItems = await navigator.clipboard.read();
      for (const item of clipboardItems) {
        const imageType = item.types.find((type) =>
          ["image/png", "image/jpeg", "image/webp"].includes(type),
        );
        if (!imageType) continue;

        const blob = await item.getType(imageType);
        const extension = imageType === "image/jpeg" ? "jpg" : imageType.split("/")[1];
        selectFile(new File([blob], `clipboard-image.${extension}`, { type: imageType }));
        return;
      }
      setError("No image was found on the clipboard. Copy an image, then try again.");
    } catch {
      setError("Clipboard access was not allowed. Choose a file instead or allow clipboard access and retry.");
    }
  };

  useEffect(() => {
    const handlePaste = (event) => {
      const image = Array.from(event.clipboardData?.items || []).find(
        (item) => item.kind === "file" && item.type.startsWith("image/"),
      );
      if (!image) return;

      const pastedFile = image.getAsFile();
      if (pastedFile) {
        event.preventDefault();
        selectFile(pastedFile);
      }
    };

    window.addEventListener("paste", handlePaste);
    return () => window.removeEventListener("paste", handlePaste);
  }, []);

  const removeImage = () => {
    setFile(null);
    setPreview("");
    setResult(null);
    setError("");
    if (fileInputRef.current) fileInputRef.current.value = "";
  };

  const retry = () => {
    if (file) {
      analyzeImage();
    } else {
      fileInputRef.current?.click();
    }
  };

  const analyzeImage = async (imageFile = file, imagePreview = preview) => {
    if (!imageFile || loading) return;

    setLoading(true);
    setResult(null);
    setError("");

    const formData = new FormData();
    formData.append("file", imageFile);

    try {
      const response = await fetch("http://localhost:8000/predict", {
        method: "POST",
        body: formData,
      });
      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "The server could not inspect the image.");
      }

      setResult(data);
      setHistory((previous) =>
        [
          {
            id: `${Date.now()}-${imageFile.name}`,
            name: imageFile.name,
            preview: imagePreview,
            prediction: data.prediction,
            confidence: data.confidence,
            probabilities: data.probabilities,
          },
          ...previous,
        ].slice(0, 10),
      );
      return data;
    } catch (requestError) {
      setError(
        requestError.message ||
          "The image could not be inspected. Check that TrackNet is running, then retry.",
      );
      return null;
    } finally {
      setLoading(false);
    }
  };

  const tryExample = async (example) => {
    if (loading) return;

    try {
      const response = await fetch(example.image);
      if (!response.ok) {
        throw new Error("The example image could not be loaded. Choose an image file and retry.");
      }

      const blob = await response.blob();
      const fileName = example.title.replaceAll(" ", "-").toLowerCase() + ".jpg";
      const exampleFile = new File([blob], fileName, {
        type: blob.type || "image/jpeg",
      });

      setFile(exampleFile);
      setPreview(example.image);
      setResult(null);
      setError("");
      const prediction = await analyzeImage(exampleFile, example.image);
      if (prediction) {
        setExampleResults((previous) => ({
          ...previous,
          [example.title]: prediction.prediction,
        }));
      }
    } catch (requestError) {
      setLoading(false);
      setError(
        requestError.message ||
          "The example could not be checked. Choose an image file and retry.",
      );
    }
  };

  const confidence = Math.min(
    100,
    Math.max(0, Number(result?.confidence) || 0),
  );
  const inconclusive = Boolean(result) && confidence < INCONCLUSIVE_THRESHOLD;
  const verdict = inconclusive
    ? "Inconclusive"
    : result?.prediction === "AI-generated"
      ? "Likely AI-generated"
      : "Likely real";
  const verdictClass = inconclusive
    ? "verdict-inconclusive"
    : verdict === "Likely AI-generated"
      ? "verdict-ai"
      : "verdict-real";

  return (
    <div className="app">
      <header className="topbar">
        <a className="brand" href="#top" aria-label="TrackNet home">
          <span className="brand-mark" aria-hidden="true"><span>t</span><i>.</i></span>
          <span>TrackNet</span>
        </a>
        <nav aria-label="Primary navigation" className="nav-links">
          <a href="#checker">Checker</a>
          <a href="#examples">Examples</a>
          <a href="#about">About</a>
        </nav>
      </header>

      <main id="top">
        <section className="hero-section" aria-labelledby="hero-title">
          <div className="hero-copy">
            <p className="hero-kicker"><span className="live-dot" /> A little more clarity in a visual world</p>
            <h1 id="hero-title">
              Real <span className="hero-or">or</span>
              <br />
              <span>rendered?</span>
            </h1>
            <p className="hero-description">
              One image, two possibilities. Get an estimate of whether it was
              generated by AI or captured in the real world.
            </p>
            <a className="hero-cta" href="#checker">
              Check an image <ArrowIcon />
            </a>
          </div>
        </section>

        <section className="checker-section" id="checker" aria-labelledby="checker-title">
          <div className="checker-heading">
            <h1 id="checker-title">Check whether an image is AI-generated or real.</h1>
            <p>Upload, paste, or drop an image to get an estimate.</p>
          </div>

          <div className="checker-grid">
            <section className="upload-card" aria-label="Image upload and preview">
              <div
                className={`upload-stage${dragging ? " dragging" : ""}${preview ? " has-preview" : ""}${loading ? " is-checking" : ""}`}
                onDragOver={(event) => {
                  event.preventDefault();
                  setDragging(true);
                }}
                onDragLeave={() => setDragging(false)}
                onDrop={(event) => {
                  event.preventDefault();
                  setDragging(false);
                  selectFile(event.dataTransfer.files[0]);
                }}
              >
                <input
                  ref={fileInputRef}
                  accept="image/jpeg,image/png,image/webp"
                  aria-label="Choose an image"
                  className="file-input"
                  id="image-upload"
                  type="file"
                  onChange={(event) => {
                    selectFile(event.target.files[0]);
                    event.target.value = "";
                  }}
                />

                {preview ? (
                  <img
                    className="preview-image"
                    src={preview}
                    alt={`Preview of ${file?.name || "uploaded image"}`}
                  />
                ) : (
                  <div className="empty-upload">
                    <label className="choose-file" htmlFor="image-upload">
                      Choose an image
                    </label>
                    <button className="paste-button" type="button" onClick={readClipboard}>
                      Paste from clipboard
                    </button>
                    <span>JPG, PNG, or WebP · 10 MB maximum</span>
                  </div>
                )}

                {loading && <span className="scan-line" aria-hidden="true" />}
              </div>

              {file && (
                <div className="file-info" aria-live="polite">
                  <div>
                    <strong>{file.name}</strong>
                    <span>{(file.size / 1024 / 1024).toFixed(2)} MB</span>
                  </div>
                  <button
                    className="change-button"
                    type="button"
                    onClick={() => fileInputRef.current?.click()}
                  >
                    Change
                  </button>
                  <button
                    className="remove-button"
                    type="button"
                    onClick={removeImage}
                  >
                    Remove
                  </button>
                </div>
              )}
            </section>

            <section className="result-card" aria-live="polite" aria-labelledby="result-title">
              <p className="result-kicker">Result</p>

              {!result && !loading && !error && (
                <div className="result-empty">
                  <h2 id="result-title">Ready for an image</h2>
                  <p>Choose or paste an image, then select Inspect image.</p>
                </div>
              )}

              {loading && (
                <div className="result-checking" role="status">
                  <h2 id="result-title">Checking image…</h2>
                  <p>Reading visual patterns.</p>
                </div>
              )}

              {error && (
                <div className="result-error" role="alert">
                  <h2 id="result-title">Could not inspect this image</h2>
                  <p>{error}</p>
                  <button className="retry-button" type="button" onClick={retry}>
                    Retry
                  </button>
                </div>
              )}

              {result && (
                <div className="result-success">
                  <h2 id="result-title" className={verdictClass}>{verdict}</h2>
                  <div className={`confidence-display ${verdictClass}`}>
                    <div
                      className="confidence-ring"
                      role="img"
                      aria-label={`Model top score ${confidence.toFixed(2)} percent`}
                      style={{ "--confidence": `${confidence}%` }}
                    >
                      <span><strong>{confidence.toFixed(0)}%</strong><small>top score</small></span>
                    </div>
                    <p>
                      {inconclusive
                        ? "The model's two class scores are close, so this result is uncertain."
                        : `The model leans ${result.prediction === "AI-generated" ? "AI-generated" : "real"} based on its learned image patterns.`}
                      {" "}Treat it as a signal, not proof of an image's origin.
                    </p>
                  </div>
                  <ProbabilityBreakdown result={result} confidence={confidence} />
                  <p className="original-note">
                    Try the original file, not a screenshot.
                  </p>
                </div>
              )}

              {!error && (
                <button
                  className="primary-button"
                  type="button"
                  disabled={!file || loading}
                  onClick={result ? removeImage : analyzeImage}
                >
                  {loading
                    ? "Checking…"
                    : result
                      ? "Check another image"
                      : "Inspect image"}
                  <ArrowIcon />
                </button>
              )}
            </section>
          </div>

          <section className="recent-section" aria-labelledby="recent-title">
            <h2 id="recent-title">Recent checks</h2>
            {history.length === 0 ? (
              <p className="recent-empty">No recent checks.</p>
            ) : (
              <div className="history-row">
                {history.map((item) => (
                  <button
                    className="history-item"
                    type="button"
                    key={item.id}
                    title={`${item.name}: ${item.prediction}`}
                    onClick={() =>
                      setResult({
                        prediction: item.prediction,
                        confidence: item.confidence,
                        probabilities: item.probabilities,
                      })
                    }
                  >
                    {item.preview ? (
                      <img src={item.preview} alt="" />
                    ) : (
                      <span aria-hidden="true">IMG</span>
                    )}
                  </button>
                ))}
              </div>
            )}
          </section>
        </section>

        <section className="examples-section" id="examples" aria-labelledby="examples-title">
          <div className="section-heading">
            <p className="section-kicker">A SMALL FIELD GUIDE</p>
            <h2 id="examples-title">Try one.</h2>
            <p>See how TrackNet reads a few different kinds of images.</p>
          </div>
          <div className="example-grid">
            {examples.map((example) => (
              <article className={`example-card example-${example.label.toLowerCase()}`} key={example.title}>
                <button
                  className="example-try"
                  type="button"
                  onClick={() => tryExample(example)}
                  disabled={loading}
                  aria-label={`Try ${example.title}; true source: ${example.label}`}
                >
                  <img src={example.image} alt="" loading="lazy" />
                  <span className="try-overlay">Try one <ArrowIcon /></span>
                </button>
                <div className="example-copy">
                  <span className="example-source">
                    {example.source}
                  </span>
                  {exampleResults[example.title] && (
                    <span className="example-prediction">
                      TrackNet result · {exampleResults[example.title]}
                    </span>
                  )}
                  <h3>{example.title}</h3>
                  <p>{example.description}</p>
                </div>
              </article>
            ))}
          </div>
        </section>

        <section className="how-section" id="about" aria-labelledby="how-title">
          <h2 id="how-title">How it works</h2>
          <p>
            TrackNet uses a ResNet18 model to estimate whether an image resembles
            AI-generated or real examples from its training data. It can fail on
            unfamiliar cameras, editing, generation methods, compression, and
            screenshots. The result is an estimate, not proof of origin.
          </p>
        </section>
      </main>
      <footer className="site-footer">
        <div className="footer-inner">
          <a className="brand footer-brand" href="#top" aria-label="TrackNet home">
            <span className="brand-mark" aria-hidden="true"><span>t</span><i>.</i></span>
            <span>TrackNet</span>
          </a>
          <div className="footer-copy">
            <section aria-labelledby="footer-about-title">
              <h2 id="footer-about-title">About</h2>
              <p>TrackNet estimates whether an image resembles real or AI-generated examples it learned from.</p>
            </section>
            <section id="model-limitations" aria-labelledby="footer-limits-title">
              <h2 id="footer-limits-title">Model limitations</h2>
              <p>Results can be wrong, especially for unfamiliar image styles, edits, compression, or generation methods. Scores are estimates, not proof.</p>
            </section>
          </div>
          <nav className="footer-links" aria-label="Footer navigation">
            <a href="#about">About</a>
            <a href="#model-limitations">Model limitations</a>
          </nav>
        </div>
      </footer>
    </div>
  );
}

export default App;
