import { useEffect, useRef, useState } from "react";
import "./App.css";

const aiLandscape = "/images/ai-landscape.jpg";
const aiStreet = "/images/ai-street.jpg";
const realPortrait = "/images/real-portrait.jpg";
const realGathering = "/images/real-gathering.jpg";
const realPumpkins = "/images/real-pumpkins.jpg";

const examples = [
  {
    image: realPortrait,
    category: "REAL PHOTO",
    title: "A moment, as it happened.",
    description: "Natural light, human detail, and a story behind the frame.",
    kind: "real",
    alt: "A woman reading a book in natural light",
  },
  {
    image: aiLandscape,
    category: "AI GENERATED",
    title: "A world that never was.",
    description: "Dreamlike scenery, built entirely from a prompt.",
    kind: "generated",
    alt: "A surreal, pink mountain landscape with a floating glass sphere",
  },
  {
    image: realPumpkins,
    category: "REAL PHOTO",
    title: "The beauty of ordinary.",
    description: "An everyday scene, full of real-world texture.",
    kind: "real",
    alt: "A sunlit collection of pumpkins in a garden",
  },
];

const slides = [
  {
    image: aiStreet,
    category: "AI GENERATED",
    title: "Details that feel almost real.",
    alt: "A fantastical cobblestone street made of smooth, sculpted shapes",
  },
  {
    image: realGathering,
    category: "REAL PHOTO",
    title: "People, captured in a moment.",
    alt: "A group of friends smiling together outdoors",
  },
  {
    image: aiLandscape,
    category: "AI GENERATED",
    title: "A place made from imagination.",
    alt: "Pink mountains under a pastel sky",
  },
  {
    image: realPortrait,
    category: "REAL PHOTO",
    title: "A little closer to the truth.",
    alt: "A woman with a book in a softly lit room",
  },
];

const highlights = [
  {
    number: "01",
    title: "Look a little closer",
    description:
      "TrackNet looks for visual patterns that can be easy to miss at a glance.",
  },
  {
    number: "02",
    title: "A clear answer",
    description:
      "See an AI-generated or real classification, alongside the model's confidence.",
  },
  {
    number: "03",
    title: "Made for real images",
    description:
      "Start with a JPEG, PNG, or WebP. Images up to 10 MB are supported.",
  },
  {
    number: "04",
    title: "Confidence, not certainty",
    description:
      "AI detection is an estimate—not proof. Keep the image's wider context in mind.",
  },
];

function ArrowIcon({ diagonal = false }) {
  return (
    <svg
      aria-hidden="true"
      className={diagonal ? "arrow-icon arrow-icon-diagonal" : "arrow-icon"}
      viewBox="0 0 20 20"
      fill="none"
    >
      <path d="M4.25 10h11.5M10 4.25 15.75 10 10 15.75" />
    </svg>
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
  const [isScrolled, setIsScrolled] = useState(false);
  const [activeSlide, setActiveSlide] = useState(0);
  const [selectedExample, setSelectedExample] = useState(null);
  const heroArtRef = useRef(null);
  const galleryRef = useRef(null);
  const exampleTriggerRef = useRef(null);
  const dialogCloseRef = useRef(null);

  useEffect(() => {
    if (!file) {
      setPreview("");
      return undefined;
    }

    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  useEffect(() => {
    const updateNav = () => setIsScrolled(window.scrollY > 20);
    updateNav();
    window.addEventListener("scroll", updateNav, { passive: true });
    return () => window.removeEventListener("scroll", updateNav);
  }, []);

  useEffect(() => {
    const elements = document.querySelectorAll("[data-reveal]");
    if (!("IntersectionObserver" in window)) {
      elements.forEach((element) => element.classList.add("is-visible"));
      return undefined;
    }

    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add("is-visible");
            observer.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.12 },
    );

    elements.forEach((element) => observer.observe(element));
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    if (!selectedExample) return undefined;

    dialogCloseRef.current?.focus();
    const closeOnEscape = (event) => {
      if (event.key === "Escape") {
        setSelectedExample(null);
        exampleTriggerRef.current?.focus();
      }
    };
    document.addEventListener("keydown", closeOnEscape);
    return () => document.removeEventListener("keydown", closeOnEscape);
  }, [selectedExample]);

  const closeExample = () => {
    setSelectedExample(null);
    exampleTriggerRef.current?.focus();
  };

  const selectFile = (selectedFile) => {
    if (!selectedFile) return;

    if (!["image/jpeg", "image/png", "image/webp"].includes(selectedFile.type)) {
      setError("Please upload a JPG, PNG, or WEBP image.");
      return;
    }

    if (selectedFile.size > 10 * 1024 * 1024) {
      setError("Image must be smaller than 10 MB.");
      return;
    }

    setFile(selectedFile);
    setResult(null);
    setError("");
  };

  const removeImage = () => {
    setFile(null);
    setResult(null);
    setError("");
  };

  const analyzeImage = async () => {
    if (!file || loading) return;

    setLoading(true);
    setResult(null);
    setError("");

    const formData = new FormData();
    formData.append("file", file);

    try {
      const response = await fetch("http://localhost:8000/predict", {
        method: "POST",
        body: formData,
      });
      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Prediction failed.");
      }

      setResult(data);
      setHistory((previous) =>
        [
          {
            id: Date.now(),
            name: file.name,
            prediction: data.prediction,
            confidence: data.confidence,
          },
          ...previous,
        ].slice(0, 10),
      );
    } catch (requestError) {
      setError(
        requestError.message || "Unable to connect to the TrackNet API.",
      );
    } finally {
      setLoading(false);
    }
  };

  const moveGallery = (direction) => {
    const gallery = galleryRef.current;
    if (!gallery) return;
    const reduceMotion = window.matchMedia(
      "(prefers-reduced-motion: reduce)",
    ).matches;
    gallery.scrollBy({
      left: gallery.clientWidth * 0.78 * direction,
      behavior: reduceMotion ? "auto" : "smooth",
    });
  };

  const updateActiveSlide = () => {
    const gallery = galleryRef.current;
    if (!gallery) return;
    const galleryLeft = gallery.getBoundingClientRect().left;
    let closestIndex = 0;
    let closestDistance = Infinity;

    Array.from(gallery.children).forEach((slide, index) => {
      const distance = Math.abs(slide.getBoundingClientRect().left - galleryLeft);
      if (distance < closestDistance) {
        closestDistance = distance;
        closestIndex = index;
      }
    });
    setActiveSlide(closestIndex);
  };

  const handleHeroPointerMove = (event) => {
    if (
      !heroArtRef.current ||
      event.pointerType === "touch" ||
      window.matchMedia("(prefers-reduced-motion: reduce)").matches
    ) {
      return;
    }
    const bounds = event.currentTarget.getBoundingClientRect();
    const x = (event.clientX - bounds.left) / bounds.width - 0.5;
    const y = (event.clientY - bounds.top) / bounds.height - 0.5;
    heroArtRef.current.style.transform = `translate3d(${x * 12}px, ${y * 12}px, 0) rotate(${x * 1.2}deg)`;
  };

  const resetHeroPointer = () => {
    if (heroArtRef.current) heroArtRef.current.style.transform = "";
  };

  const isAI = result?.prediction === "AI-generated";
  const confidence = Math.min(
    100,
    Math.max(0, Number(result?.confidence) || 0),
  );

  return (
    <main className="app">
      <nav
        aria-label="Main navigation"
        className={`navbar${isScrolled ? " navbar-scrolled" : ""}`}
      >
        <a className="brand" href="#home" aria-label="TrackNet home">
          <span className="brand-mark" aria-hidden="true">
            t<span>.</span>
          </span>
          <span>tracknet</span>
        </a>
        <div className="nav-links">
          <a href="#analyzer">The scanner</a>
          <a href="#gallery">Explore</a>
          <a href="#highlights">Our approach</a>
        </div>
        <a className="nav-cta" href="#analyzer">
          Try it free <ArrowIcon diagonal />
        </a>
      </nav>

      <section
        aria-labelledby="hero-title"
        className="hero"
        id="home"
        onPointerLeave={resetHeroPointer}
        onPointerMove={handleHeroPointerMove}
      >
        <div className="hero-content">
          <p className="eyebrow hero-eyebrow">
            <span className="eyebrow-dot" /> A clearer way to see images
          </p>
          <h1 id="hero-title">
            <span className="hero-title-line">Looks real.</span>
            <span className="hero-title-line hero-title-accent">
              Think again.
            </span>
          </h1>
          <p className="hero-description">
            One image, two possibilities. Find out if what you’re looking at was
            made by AI or captured in the real world.
          </p>
          <div className="hero-actions">
            <a className="button-primary" href="#analyzer">
              Check an image <ArrowIcon />
            </a>
            <a className="text-link" href="#how-it-works">
              How it works <span aria-hidden="true">↓</span>
            </a>
          </div>
          <div className="hero-note">
            <span className="note-sparkle" aria-hidden="true">
              ✳
            </span>
            A second opinion for the things you see.
          </div>
        </div>

        <div
          aria-label="An example of a visually convincing AI-generated image"
          className="hero-art"
          role="group"
        >
          <div className="hero-image-wrap" ref={heroArtRef}>
            <img
              className="hero-image"
              src={aiLandscape}
              alt="A surreal, pastel mountain landscape"
            />
            <div className="hero-image-topline">
              <span className="image-indicator" />
              THE UNREAL, BEAUTIFULLY MADE
            </div>
            <div className="hero-image-caption">
              <span className="caption-kicker">A little help looking closer</span>
              <strong>Not everything is what it seems.</strong>
            </div>
          </div>
          <div className="floating-stamp" aria-hidden="true">
            <span>REAL</span>
            <i />
            <span>OR AI?</span>
          </div>
          <div className="hero-image-peek" aria-hidden="true">
            <img src={realPortrait} alt="" />
            <span>THE OTHER SIDE OF THE STORY</span>
          </div>
        </div>

        <a className="hero-scroll" href="#analyzer">
          <span /> Scroll to explore
        </a>
        <div className="hero-index" aria-hidden="true">
          T / 01
        </div>
      </section>

      <section aria-labelledby="analyzer-title" className="analyzer-section" id="analyzer">
        <div className="section-intro analyzer-intro" data-reveal>
          <p className="eyebrow section-eyebrow">THE TRACKNET SCANNER</p>
          <h2 id="analyzer-title">
            Let’s find out
            <br />
            <span>what we’re looking at.</span>
          </h2>
          <p>
            Drop in a photo. TrackNet will look for the details you can’t always
            see at first glance.
          </p>
        </div>

        <div className="workspace" data-reveal>
          <section aria-labelledby="upload-title" className="panel upload-panel">
            <div className="panel-heading">
              <div>
                <span className="step-label">01 / YOUR IMAGE</span>
                <h3 id="upload-title">Bring us a picture.</h3>
              </div>
              <span className="file-limit">UP TO 10 MB</span>
            </div>

            {!file ? (
              <div
                className={`upload-area${dragging ? " dragging" : ""}`}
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
                  accept="image/jpeg,image/png,image/webp"
                  aria-label="Choose an image to analyze"
                  className="file-input"
                  id="image-upload"
                  type="file"
                  onChange={(event) => {
                    selectFile(event.target.files[0]);
                    event.target.value = "";
                  }}
                />
                <label className="upload-label" htmlFor="image-upload">
                  <span className="upload-icon" aria-hidden="true">
                    <svg viewBox="0 0 24 24" fill="none">
                      <path d="M12 16V4m0 0L7.5 8.5M12 4l4.5 4.5M5 15v4a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1v-4" />
                    </svg>
                  </span>
                  <strong>Drop an image to get started</strong>
                  <span className="browse-link">or browse your files</span>
                  <span className="upload-formats">JPG · PNG · WEBP</span>
                </label>
              </div>
            ) : (
              <div className="preview-container">
                <img src={preview} alt={`Preview of ${file.name}`} />
                <div className="preview-overlay">
                  <span>READY TO LOOK CLOSER</span>
                  <button className="remove-btn" onClick={removeImage} type="button">
                    Remove <span aria-hidden="true">×</span>
                  </button>
                </div>
              </div>
            )}

            {file && (
              <div className="file-info" aria-live="polite">
                <span aria-hidden="true" className="file-icon">
                  IMG
                </span>
                <span className="file-details">
                  <strong>{file.name}</strong>
                  <span>{(file.size / 1024 / 1024).toFixed(2)} MB</span>
                </span>
                <span aria-label="Image ready" className="check-mark">
                  ✓
                </span>
              </div>
            )}

            {error && (
              <p className="error-message" role="alert">
                {error}
              </p>
            )}

            <button
              className="analyze-btn"
              disabled={!file || loading}
              onClick={analyzeImage}
              type="button"
            >
              {loading ? (
                <>
                  Taking a closer look <span className="spinner" />
                </>
              ) : (
                <>
                  Analyze this image <ArrowIcon diagonal />
                </>
              )}
            </button>
            <p className="privacy-note">
              Images are sent to your TrackNet API for analysis.
            </p>
          </section>

          <section aria-labelledby="result-title" className="panel result-panel">
            <div className="panel-heading">
              <div>
                <span className="step-label">02 / WHAT WE FOUND</span>
                <h3 id="result-title">The first impression.</h3>
              </div>
              <span className="live-label">
                <span /> READY
              </span>
            </div>

            {!result && !loading && (
              <div className="empty-state">
                <div aria-hidden="true" className="empty-mark">
                  <span />
                  <span />
                </div>
                <h4>There’s more to every image.</h4>
                <p>Your result will show up here once your image has been analyzed.</p>
                <div aria-hidden="true" className="empty-decoration">
                  <i />
                  <i />
                  <i />
                  <i />
                </div>
              </div>
            )}

            {loading && (
              <div aria-live="polite" className="scanning-state" role="status">
                <div aria-hidden="true" className="scan-visual">
                  <span className="scan-ring" />
                  <span className="scan-symbol">✳</span>
                  <span className="scan-line" />
                </div>
                <h4>Looking a little closer...</h4>
                <p>Reading the visual details and patterns.</p>
                <div aria-hidden="true" className="loading-track">
                  <span />
                </div>
              </div>
            )}

            {result && (
              <div aria-live="polite" className="result-content">
                <div
                  aria-hidden="true"
                  className={`result-symbol ${isAI ? "ai" : "real"}`}
                >
                  {isAI ? "✳" : "✓"}
                </div>
                <span className="result-caption">YOUR TRACKNET RESULT</span>
                <h4 className={isAI ? "ai-text" : "real-text"}>
                  {result.prediction}
                </h4>
                <div className="confidence-section">
                  <div className="confidence-heading">
                    <span>Model confidence</span>
                    <strong>{result.confidence}%</strong>
                  </div>
                  <div
                    aria-label={`Model confidence: ${result.confidence}%`}
                    className="confidence-track"
                    role="img"
                  >
                    <span
                      className={`confidence-fill ${isAI ? "ai-fill" : "real-fill"}`}
                      style={{ width: `${confidence}%` }}
                    />
                  </div>
                </div>
                <p className="result-footnote">
                  A useful signal, not the whole story. Context matters.
                </p>
                <button className="reset-btn" onClick={removeImage} type="button">
                  Try another image <ArrowIcon diagonal />
                </button>
              </div>
            )}

            <div className="panel-footer">
              <span>TRACKNET ENGINE</span>
              <span>AI IMAGE CLASSIFICATION</span>
            </div>
          </section>
        </div>

        <div aria-live="polite" className="history-panel" data-reveal>
          <div className="history-heading">
            <div>
              <span className="step-label">YOUR RECENT LOOKS</span>
              <h3>Recently analyzed</h3>
            </div>
            {history.length > 0 && (
              <button
                className="clear-btn"
                onClick={() => setHistory([])}
                type="button"
              >
                Clear history
              </button>
            )}
          </div>
          {history.length === 0 ? (
            <p className="history-empty">
              Your images will appear here while you explore.
            </p>
          ) : (
            <div className="history-list">
              {history.map((item) => (
                <button
                  className="history-item"
                  key={item.id}
                  onClick={() =>
                    setResult({
                      prediction: item.prediction,
                      confidence: item.confidence,
                    })
                  }
                  type="button"
                >
                  <span className="history-copy">
                    <strong>{item.name}</strong>
                    <span>{item.prediction}</span>
                  </span>
                  <span className="history-confidence">{item.confidence}%</span>
                </button>
              ))}
            </div>
          )}
        </div>
      </section>

      <section aria-labelledby="examples-title" className="examples-section" id="how-it-works">
        <div className="section-heading" data-reveal>
          <div>
            <p className="eyebrow section-eyebrow">A FEW THINGS TO LOOK AT</p>
            <h2 id="examples-title">
              Familiar at first glance.
              <br />
              <span>Different beneath the surface.</span>
            </h2>
          </div>
          <p className="section-aside">
            Real moments. Imagined worlds. The difference isn’t always obvious.
          </p>
        </div>

        <div className="example-grid">
          {examples.map((example, index) => (
            <button
              aria-label={`Explore ${example.category.toLowerCase()}: ${example.title}`}
              className="example-card"
              data-reveal
              key={example.title}
              onClick={(event) => {
                exampleTriggerRef.current = event.currentTarget;
                setSelectedExample(example);
              }}
              style={{ "--card-delay": `${index * 90}ms` }}
              type="button"
            >
              <span className="example-image-wrap">
                <img alt={example.alt} loading="lazy" src={example.image} />
                <span className={`image-tag ${example.kind}`}>
                  <i /> {example.category}
                </span>
                <span aria-hidden="true" className="example-open">
                  <ArrowIcon diagonal />
                </span>
              </span>
              <span className="example-copy">
                <strong>{example.title}</strong>
                <span>{example.description}</span>
              </span>
            </button>
          ))}
        </div>
      </section>

      <section aria-labelledby="gallery-title" className="gallery-section" id="gallery">
        <div className="gallery-heading" data-reveal>
          <div>
            <p className="eyebrow section-eyebrow">THE VISUAL DIARY</p>
            <h2 id="gallery-title">
              Take a closer <span>look.</span>
            </h2>
          </div>
          <div className="gallery-controls">
            <button
              aria-label="Show previous gallery image"
              className="gallery-arrow gallery-arrow-prev"
              onClick={() => moveGallery(-1)}
              type="button"
            >
              <ArrowIcon />
            </button>
            <button
              aria-label="Show next gallery image"
              className="gallery-arrow"
              onClick={() => moveGallery(1)}
              type="button"
            >
              <ArrowIcon />
            </button>
          </div>
        </div>

        <div
          aria-label="Gallery of real and AI-generated images"
          className="gallery-track"
          onScroll={updateActiveSlide}
          ref={galleryRef}
          role="region"
          tabIndex={0}
        >
          {slides.map((slide) => (
            <article className="gallery-slide" key={slide.title}>
              <img alt={slide.alt} loading="lazy" src={slide.image} />
              <div className="slide-overlay">
                <span className="slide-category">
                  <i
                    className={
                      slide.category === "AI GENERATED" ? "generated-dot" : ""
                    }
                  />
                  {slide.category}
                </span>
                <h3>{slide.title}</h3>
              </div>
            </article>
          ))}
        </div>
        <div aria-label="Choose a gallery slide" className="gallery-pagination">
          {slides.map((slide, index) => (
            <button
              aria-current={activeSlide === index ? "true" : undefined}
              aria-label={`Show slide ${index + 1}: ${slide.title}`}
              className={`gallery-dot${activeSlide === index ? " active" : ""}`}
              key={slide.title}
              onClick={() => {
                galleryRef.current?.children[index]?.scrollIntoView({
                  behavior: window.matchMedia(
                    "(prefers-reduced-motion: reduce)",
                  ).matches
                    ? "auto"
                    : "smooth",
                  block: "nearest",
                  inline: "start",
                });
              }}
              type="button"
            />
          ))}
          <span className="gallery-count">
            0{activeSlide + 1} <i>/</i> 0{slides.length}
          </span>
        </div>
      </section>

      <section aria-labelledby="highlights-title" className="highlights-section" id="highlights">
        <div className="highlights-heading" data-reveal>
          <p className="eyebrow section-eyebrow">OUR APPROACH</p>
          <h2 id="highlights-title">
            More than a label.
            <br />
            <span>A way of looking.</span>
          </h2>
        </div>
        <div className="highlights-grid">
          {highlights.map((highlight, index) => (
            <article
              className={`highlight-card${index === 0 ? " highlight-card-featured" : ""}`}
              data-reveal
              key={highlight.number}
              style={{ "--card-delay": `${index * 75}ms` }}
            >
              <span className="highlight-number">{highlight.number}</span>
              <div className="highlight-bottom">
                <h3>{highlight.title}</h3>
                <p>{highlight.description}</p>
              </div>
              <span aria-hidden="true" className="highlight-mark">
                {index === 0 ? "✳" : <ArrowIcon diagonal />}
              </span>
            </article>
          ))}
        </div>
        <div className="closing-cta" data-reveal>
          <span className="closing-star" aria-hidden="true">
            ✳
          </span>
          <p>Curious about that image?</p>
          <a href="#analyzer">
            Bring it to TrackNet <ArrowIcon />
          </a>
        </div>
      </section>

      <footer className="footer">
        <a className="brand footer-brand" href="#home" aria-label="TrackNet home">
          <span className="brand-mark" aria-hidden="true">
            t<span>.</span>
          </span>
          <span>tracknet</span>
        </a>
        <p>A little more clarity in a very visual world.</p>
        <div className="footer-meta">
          <a href="#highlights">Our approach</a>
          <span>© {new Date().getFullYear()} TRACKNET</span>
        </div>
      </footer>

      {selectedExample && (
        <div
          className="example-dialog-backdrop"
          onClick={closeExample}
        >
          <section
            aria-labelledby="example-dialog-title"
            aria-modal="true"
            className="example-dialog"
            onClick={(event) => event.stopPropagation()}
            role="dialog"
          >
            <button
              aria-label="Close image details"
              className="dialog-close"
              onClick={closeExample}
              ref={dialogCloseRef}
              type="button"
            >
              ×
            </button>
            <img alt={selectedExample.alt} src={selectedExample.image} />
            <div className="dialog-copy">
              <span
                className={`image-tag ${selectedExample.kind}`}
              >
                <i /> {selectedExample.category}
              </span>
              <h2 id="example-dialog-title">{selectedExample.title}</h2>
              <p>{selectedExample.description}</p>
              <a href="#analyzer" onClick={closeExample}>
                Try an image of your own <ArrowIcon />
              </a>
            </div>
          </section>
        </div>
      )}
    </main>
  );
}

export default App;
