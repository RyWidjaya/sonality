<p align="center">
  <img src="assets/sonality-lockup.png" alt="Sonality" width="380">
</p>

<h1 align="center">Sonality</h1>
<p align="center">
  <strong>What's your sound? Unsupervised Music Taste Profiler & Full-Stack ML Engine</strong>
</p>

<p align="center">
  <a href="https://app.sonality.workers.dev"><strong>🌐 Try the Live Web App (app.sonality.workers.dev) »</strong></a>
</p>

<p align="center">
  <a href="https://app.sonality.workers.dev"><img src="https://img.shields.io/badge/CDN-Cloudflare%20Edge-F38020.svg?style=flat&logo=cloudflare" alt="Cloudflare Edge"></a>
  <a href="https://sonality-165122969919.australia-southeast1.run.app"><img src="https://img.shields.io/badge/Origin-Google%20Cloud%20Run-4285F4.svg?style=flat&logo=googlecloud" alt="Google Cloud Run"></a>
  <a href="https://github.com/RyWidjaya/sonality"><img src="https://img.shields.io/badge/Python-3.11%2B-blue.svg" alt="Python"></a>
  <a href="https://scikit-learn.org/"><img src="https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-orange.svg" alt="Scikit-Learn"></a>
  <a href="https://fastapi.tiangolo.com/"><img src="https://img.shields.io/badge/FastAPI-Backend%20API-teal.svg" alt="FastAPI"></a>
  <a href="https://www.docker.com/"><img src="https://img.shields.io/badge/Docker-Containerized-2496ED.svg" alt="Docker"></a>
  <a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License"></a>
</p>

---

## ✨ What is Sonality?

**Sonality** is an applied machine learning web application that analyzes a listener's music taste independent of canned, human-assigned genre tags (e.g., "Rock" vs. "Pop"). 

By evaluating continuous acoustic audio features across **127,900+ curated tracks**, Sonality groups music into **7 Universal Sound Personas** using unsupervised learning ($k$-Means + Yeo-Johnson PowerTransform + PCA), benchmarks listener habits against the global listening population, and delivers within-cluster recommendations with instant audio previews.

### Key Interactive Features
* 🗺️ **Interactive 2D Sound Map**: Projects your selected songs in real-time onto a 2D PCA landscape alongside 127,900 background tracks.
* 🧭 **Acoustic Radar & Trait Percentiles**: Compares your acoustic traits (*tempo, danceability, valence, and intensity*) against the entire catalog using empirical percentiles.
* ⚖️ **Shannon Diversity Metric**: Quantifies how focused vs. eclectic your music taste is using normalized Shannon information entropy:
  $$H = -\frac{\sum p_i \ln(p_i)}{\ln(7)}$$
* 🎧 **Intelligent Recommendations & Audio Previews**: Discovers nearest-neighbor tracks within your primary persona cluster, complete with integrated 30-second audio previews powered by Apple Music.
* 📱 **Editorial 4:5 Persona Share Card**: High-resolution, container-query responsive shareable graphic rendered entirely client-side using `html-to-image` for one-click downloading and social sharing.

---

## 🔄 Architecture Versions: `v1` (Curated CSV) vs. `v2` (Live ReccoBeats API)

Sonality is maintained across two Git branches representing two distinct ML serving paradigms:

| Capability | **`v1` Branch (Offline Batch / Curated CSV)** | **`v2` Branch (Live ReccoBeats API — *Live in Prod*)** |
| :--- | :--- | :--- |
| **Track Search (`/api/search`)** | In-memory tiered regex & substring search over `spotify_tracks_modeled.csv` (127,900 curated tracks). | Live queries to **ReccoBeats API** (`/v1/track/search`) with automatic fallback to the local catalog for niche B-sides. |
| **Audio Feature Source** | Pre-computed & curated in `03_data_augmentation.ipynb` and stored statically in CSV. | Batch-fetched in real time via `GET /v1/audio-features?ids=...` (9 raw acoustic traits). |
| **ML Inference Mode** | **Offline Batch:** Clusters, scaled traits, and 2D PCA coordinates pre-calculated once during training (`04_ml_pipeline.ipynb`). | **Online Inference (`backend/reccobeats.py`):** Raw API features are transformed at request time through the frozen `PowerTransformer` $\rightarrow$ `1D PCA` $\rightarrow$ `KMeans` $\rightarrow$ `2D PCA` pipeline (zero train–serve skew). |
| **Role of `spotify_tracks_modeled.csv`** | Primary database for all track lookups, stats, and recommendations. | **Reference Manifold Only:** Provides the 127,900-track empirical distribution for `percentileofscore()`, 7D nearest-neighbor recommendations, 3,500-point Sound Map background, and niche-track fallback. |
| **Latency & Caching** | `< 5 ms` pure RAM lookups; zero external API dependency. | Batch-fetched in chunks of 40 and cached in `reccobeats_cache` so `/api/taste-profile` answers in `< 5 ms`. |

### How `v2` Prevents Train–Serve Skew
When `v2` scores a newly searched song from ReccoBeats, it **never** fits a new scaler on the user's small playlist. Instead, `score_audio_features()` applies the exact serialized training transformers (`power_transformer.joblib`, `pca_intensity.joblib`, `kmeans_model.joblib`, `pca_2d.joblib`) in strict `feature_names_in_` order—ensuring live ReccoBeats tracks sit in the exact same 7D standardized space as the 127,900 reference tracks.

---

## 📌 Why This Project?

Most music recommendation projects build supervised classifiers to predict existing `track_genre` labels. That is simply classification wearing a clustering costume.

Sonality takes a **strictly unsupervised approach**: rather than relying on noisy, subjective marketing labels, it lets **$k$-Means discover its own sound categories** directly from continuous acoustic features. The result is a system that evaluates a real listener's taste profile based on sound physics, tempo, and timbre rather than artist branding.

```
                  ┌─────────────────────────────────────────┐
                  │    Spotify Audio Data (127,900 Tracks)  │
                  └────────────────────┬────────────────────┘
                                       │
                    ┌──────────────────┴──────────────────┐
                    ▼                                     ▼
        ┌───────────────────────┐             ┌───────────────────────┐
        │ Yeo-Johnson Transform │             │    1D PCA Intensity   │
        │   (PowerTransformer)  │             │(Energy/Loud/Acoustic) │
        └───────────┬───────────┘             └───────────┬───────────┘
                    │                                     │
                    └──────────────────┬──────────────────┘
                                       │
                                       ▼
                       ┌───────────────────────────────┐
                       │     7-D Standardized Space    │
                       │   (Dance, Speech, Valence...) │
                       └───────────────┬───────────────┘
                                       │
                      ┌────────────────┴────────────────┐
                      ▼                                 ▼
          ┌───────────────────────┐         ┌───────────────────────┐
          │  k-Means Clustering   │         │    2D PCA Projector   │
          │    (k = 7 Personas)   │         │  (Interactive Sound)  │
          └───────────┬───────────┘         └───────────┬───────────┘
                      │                                 │
                      └────────────────┬────────────────┘
                                       │
                                       ▼
                  ┌─────────────────────────────────────────┐
                  │         Serialized Model Brain          │
                  │   (Joblib weights & Persona Metadata)   │
                  └────────────────────┬────────────────────┘
                                       │
                                       ▼
                  ┌─────────────────────────────────────────┐
                  │      FastAPI High-Speed REST API        │
                  │  (/api/taste-profile & /api/search)     │
                  └────────────────────┬────────────────────┘
                                       │
                                       ▼
                  ┌─────────────────────────────────────────┐
                  │        Sonality Web Dashboard           │
                  │  (Sound Map, Radar, Diversity, 4:5 Card)│
                  └─────────────────────────────────────────┘
```

---

## 🔬 Machine Learning Pipeline & Engineering Decisions

### 1. Data Cleaning & Modern Catalog Augmentation
* **Deduplication of Baseline Data**: The raw 114k Spotify dataset contained ~24,000 duplicate tracks due to cross-genre tagging (e.g., the same song labeled as both "pop" and "dance"). Retaining duplicates would have silently pulled cluster centroids toward over-represented commercial tracks. Cleaned strictly down to **89,583 unique baseline songs**.
* **Incremental Ingestion & Catalog Modernization**: Curated recent high-popularity releases from warehouse audio feature datasets to modernize representation with 0 nulls across **127,900 unique tracks**.

### 2. Distribution Correction (Yeo-Johnson)
* Features like `speechiness`, `instrumentalness`, and `liveness` exhibit heavy positive skew and zero-inflation.
* Replaced standard linear scaling with the **Yeo-Johnson PowerTransformer** to stabilize variance and normalize feature distributions without clipping or data loss.

### 3. Collinearity Resolution (1D PCA Intensity Triad)
* Exploratory data analysis revealed high pairwise collinearity between `energy`, `loudness`, and `acousticness` ($|r| > 0.70$).
* Clustering on these separately would cause $k$-Means distance metrics to over-index on loudness/volume at the expense of rhythmic and structural features.
* Applied **Principal Component Analysis (PCA)** to collapse this triad into a single composite feature: **`intensity`** (capturing ~78% of shared variance).

### 4. Model Selection: Why $k = 7$?
* Evaluated clusters across $k \in [2, 10]$ using **Elbow inertia** and **Silhouette analysis**.
* While $k=5$ yielded a marginally higher silhouette score ($0.173$ vs $0.166$), inspecting cluster composition revealed severe semantic over-compression: ambient sleep tracks were lumped with acoustic ballads, and techno was grouped with death metal.
* **$k = 7$ was chosen** because it cleanly separated distinct acoustic genres while retaining statistical coherence and high domain interpretability.

---

## 🎧 The 7 Universal Sound Personas

| Cluster | Sound Persona | Distinguishing Acoustic Signature | Common Genres / Representative Tracks |
| :---: | :--- | :--- | :--- |
| **0** | **Dark Pulse & Synth** | Ultra-high instrumentalness (+1.88), High intensity (+0.80), Low valence (-0.48) | Techno, House, EDM, Breakbeat, Trance, Synthwave |
| **1** | **Vocal & Rhythmic** | High speechiness (+1.58), High danceability (+0.77) | Hip-Hop, Rap, Dancehall, Trap, R&B |
| **2** | **Bright & Groovy** | High valence (+0.73), High danceability (+0.67), Low liveness (-0.84) | Dance-Pop, Disco, Salsa, Funk, Upbeat Pop |
| **3** | **Unplugged & Intimate** | Low intensity (-1.38), Low speechiness (-0.75), Acoustic vocal | Acoustic, Folk, Singer-Songwriter, Ballads |
| **4** | **Upbeat & Anthemic** | High liveness (+1.17), High valence (+0.64), High intensity (+0.64) | Arena Rock, Pop-Rock, Live Anthems, Festival Pop |
| **5** | **Ambient & Cinematic** | Ultra-low intensity (-2.70), High instrumentalness (+1.90), Low valence (-1.08) | Ambient, Classical, Cinematic Score, Sleep, Drone |
| **6** | **Fast & Intense** | Ultra-high intensity (+1.60), High tempo (+0.86), Low danceability (-0.69) | Alternative Rock, Metal, Punk, Hardcore, High-BPM Electronic |

---

## 📂 Repository Structure

```
├── assets/                         # Brand visual assets & README media
│   ├── sonality-lockup.png         # Primary logo lockup
│   └── sonality-mark.png           # 7-persona palette brand icon
├── backend/                        # FastAPI backend & ML inference pipeline
│   ├── main.py                     # API routes, static file serving & Apple preview streaming
│   ├── engine.py                   # Taste profile math, entropy, percentiles & 7D recommendations
│   ├── reccobeats.py               # (v2) Live ReccoBeats API client, batching & online ML scorer
│   └── schemas.py                  # Pydantic request/response validation schemas
├── data/
│   └── spotify_tracks_modeled.csv  # Production catalog (127.9k modeled tracks with personas & 2D PCA)
├── frontend/                       # Vanilla editorial frontend (zero heavy runtime frameworks)
│   ├── index.html                  # Semantic layout, modal structures & accessible controls
│   ├── styles.css                  # Custom dark editorial design & 4:5 CSS container queries
│   ├── app.js                      # Canvas 2D sound map, radar chart, Apple preview player & state
│   ├── html-to-image.js            # Vendored client-side 4:5 card PNG export library
│   ├── sonality-mark.svg           # Brand vector glyph
│   └── favicon.svg                 # Browser favicon
├── models/                         # Serialized ML model weights & metadata
│   ├── kmeans_model.joblib         # Fitted 7-cluster K-Means model
│   ├── power_transformer.joblib    # Fitted Yeo-Johnson transformer
│   ├── pca_intensity.joblib        # 1D PCA intensity triad model (energy/loudness/acousticness)
│   ├── pca_2d.joblib               # 2D PCA sound-map projector
│   └── persona_metadata.json       # Persona labels, colors, descriptions, and feature schemas
├── notebooks/                      # End-to-end data science research & exploration
│   ├── 01_cleaning.ipynb           # Baseline data audit, deduplication & null handling
│   ├── 02_eda.ipynb                # Exploratory analysis, distributions & multicollinearity diagnostics
│   ├── 03_data_augmentation.ipynb  # Catalog modernization & feature alignment
│   └── 04_ml_pipeline.ipynb        # Production Yeo-Johnson, 1D PCA, KMeans & model serialization
├── Dockerfile                      # Production container configuration (Google Cloud Run / Render)
├── .dockerignore                   # Container build exclusions
├── .gitignore                      # Git tracking exclusions (pycache, intermediate CSVs, logs)
├── requirements.txt                # Python dependencies
└── README.md                       # Project documentation
```

---

## 🚀 Quickstart (Local Development)

> **Deploying as a live website?** You do not need to install Python locally. The web app is fully containerized via `Dockerfile` and deploys in one click to **Google Cloud Run** or **Render**.

If you want to run the project locally on your machine:

### 1. Clone & Setup
```bash
git clone https://github.com/RyWidjaya/sonality.git
cd sonality

# Choose version: v2 (live ReccoBeats API, default) or v1 (offline curated CSV)
git checkout v2   # or: git checkout v1

python -m venv venv

# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Launch the Application
```bash
uvicorn backend.main:app --reload
```
Open **`http://localhost:8000`** in your browser.

### 3. Run with Docker (Alternative)
```bash
docker build -t sonality .
docker run -p 8000:8000 sonality
```

### 4. Explore the Jupyter Notebooks (Optional)
```bash
jupyter notebook notebooks/01_cleaning.ipynb
```

---

## 🛠️ Tech Stack

* **Language & Modeling:** Python 3.11+, Scikit-Learn (K-Means, PCA, PowerTransformer), NumPy, Pandas, Scipy
* **Model Serialization:** Joblib
* **Backend API:** FastAPI, Uvicorn, Pydantic, HTTPX
* **Frontend:** Vanilla ES6+, CSS Container Queries, HTML5 Canvas 2D Visualizers, `html-to-image`
* **Audio Integration:** ReccoBeats API (Live Audio Features), Apple Music / iTunes Search API (30s Previews)
* **Cloud & Containerization:** Docker, Google Cloud Run, Cloudflare

---

## 📜 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
