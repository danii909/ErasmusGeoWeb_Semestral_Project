# Erasmus Automated Syllabus Correlation System 🎓🗺️

An interactive **3-tier Web Map Application (Leaflet GIS + FastAPI REST + RFC 7946 GeoJSON + OGC WMS + OSM Nominatim)** built on top of an AI-powered syllabus correlation engine for global **Erasmus+** academic mobility.

The system ingests a student's Home University study plan (PDF or manual input), allows interactive spatial exploration and global geocoding of partner universities on a **thematic Web GIS map**, discovers and verifies official course syllabi across international university portals, computes optimal course equivalences using a **Two-Stage Semantic & LLM Reranking + Bounded Subset-Sum ECTS Optimization Engine**, and visualizes/exports the resulting **Origin–Destination Mobility Corridor** (`RFC 7946 GeoJSON`, official A4 `Learning Agreement PDF`, `CSV`, and `JSON`).

> 📄 **GeoWeb Semestral Project Documentation (4 A4 Pages, English):**
> - Markdown source: [`01_Documentation_and_Demo/GEOWEB_SEMESTRAL_PROJECT_DOCUMENTATION.md`](01_Documentation_and_Demo/GEOWEB_SEMESTRAL_PROJECT_DOCUMENTATION.md)
> - Printable A4 PDF: [`01_Documentation_and_Demo/GEOWEB_SEMESTRAL_PROJECT_DOCUMENTATION.pdf`](01_Documentation_and_Demo/GEOWEB_SEMESTRAL_PROJECT_DOCUMENTATION.pdf)
> - Presentation deck & speech: [`erasmus_geoweb_presentation.html`](erasmus_geoweb_presentation.html) · [`speech_en.md`](speech_en.md)

---

## 🏛️ 3-Tier System Architecture

```mermaid
flowchart TD
    subgraph Tier1 ["Tier 1: Web GIS Presentation (web/index.html, app.js, styles.css)"]
        M1["Leaflet 1.9.4 Split-Pane Map<br/>Proportional Symbols + Flow Arcs"]
        M2["OGC WMS (Terrestris SRTM30) +<br/>OSM / Esri Light Gray / OpenTopoMap XYZ"]
        M3["5-Step Mobility Workflow UI &<br/>Synchronized Cartographic Legend"]
    end

    subgraph Tier2 ["Tier 2: Spatial REST API & Core Engine (web_api.py + src/)"]
        A1["FastAPI REST & GeoJSON Endpoints<br/>(/api/geo/*, /api/correlate, /docs)"]
        A2["PDF Study Plan Ingestion<br/>(PyMuPDF + Structured LLM + MD5 Cache)"]
        A3["Hybrid Domain-Bounded Harvester &<br/>Live Page Verifier (src/catalog_harvester.py)"]
        A4["Two-Stage Matching Engine:<br/>Embeddings + 95% LLM Reranker + Subset-Sum DP"]
        A5["A4 Learning Agreement PDF &<br/>RFC 7946 Corridor GeoJSON Exporter"]
    end

    subgraph Tier3 ["Tier 3: Spatial Datasets, Caches & External Services"]
        D1["data/universities.geojson (WGS 84)<br/>+ Country Summary Aggregation"]
        D2["OSM Nominatim Geocoding REST API"]
        D3["data/catalogs/*.json & data/cache/*"]
    end

    M2 --> M1
    M1 <-->|application/geo+json & JSON| A1
    M3 <-->|REST HTTP/1.1| A1
    A1 <--> D1
    A1 <--> D2
    A1 --> A2 --> A3 --> A4 --> A5
    A3 <--> D3
```

*(A full-featured **Streamlit** companion dashboard is also preserved in [`app.py`](app.py), sharing the exact same `src/` core pipeline).*

---

## 🗺️ Web GIS & Cartographic Features (`KGM/GW`)

- **Multi-Source Spatial Data Mashup (`EPSG:4326` / `EPSG:3857`):**
  - **File-Based Vector Dataset:** [`data/universities.geojson`](data/universities.geojson) (pre-loaded global partner universities, dynamically extensible via live geocoding) enriched at runtime with cached syllabus statistics (`GET /api/geo/universities.geojson`).
  - **National Aggregation Layer:** Server-computed country centroids and proportional summary badges (`GET /api/geo/countries.geojson`).
  - **Standard OGC WMS Overlay:** Live `SRTM30-Colored-Hillshade` relief raster layer served via OGC Web Map Service (`https://ows.terrestris.de/osm/service?`).
  - **Multi-Theme Tile Services (XYZ):** OpenStreetMap Standard, Esri Light Gray (thematic base), and OpenTopoMap (contour relief).
  - **Hybrid Spatial Geocoding:** Local GeoJSON lookup + live **OpenStreetMap Nominatim** REST search (`GET /api/geo/geocode`) with persistent GeoJSON write-back (`POST /api/geo/universities`).
- **Thematic Cartographic Methods:**
  - **Nominal Color Classification:** Distinct visual hues for *Home Institution* (`#f43f5e`), *Host Institution* (`#f59e0b`), *Cached Catalog* (`#22d3a5`), and *Partner University* (`#3b82f6`).
  - **Proportional Point Symbols:** Marker radius scaled by square root of cached courses ($r = \min(18, 7 + 2.1\sqrt{N})$) plus country-level proportional badges.
  - **Bivariate Origin–Destination Flow Arcs:** Cartographic curved `LineString` corridors (25-point arc in `web_api.py`) with **stroke width proportional to validated ECTS** and **color classified by average syllabus equivalence** ($\ge 75\%$ green, $40\text{--}74\%$ orange, $< 40\%$ blue / dashed preview), annotated with spherical **Haversine** distance in km.
  - **Complete Map Composition:** Synchronized cartographic legend, metric graphic scale bar, live `EPSG:4326` cursor coordinate readout, dark-mode layer switcher, and spatial provenance bar.

---

## 📐 Mathematical Formulation

### 1. Credit Constraint & Plan-Wide Subset-Sum Optimization
Given selected Home Courses $H_1, \dots, H_k$ with credits $E(H_j)$ and configurable tolerance $\tau$ (default $\tau = 9$ ECTS across the plan), the engine evaluates candidate Host subsets $S_j \subseteq \mathcal{C}_{\text{host}}$ of cardinality $|S_j| \in \{1, 2, 3\}$ (single modules or multi-course credit bundles) and selects a disjoint global assignment minimizing total ECTS discrepancy while maximizing academic equivalence within $\left|\sum_j E(S_j) - \sum_j E(H_j)\right| \le \tau$.

### 2. Two-Stage Multi-Course Semantic & Academic Alignment
For multi-course bundles $S = \{C_1, \dots, C_m\}$, the Stage-1 vector representation is the **ECTS-weighted normalized centroid**:
$$\mathbf{v}_{\text{bundle}} = \frac{\sum_{i=1}^m w_i \mathbf{v}_{C_i}}{\left\|\sum_{i=1}^m w_i \mathbf{v}_{C_i}\right\|}, \quad w_i = \frac{E(C_i)}{\sum_{r=1}^m E(C_r)}$$

Top vector candidates are re-scored in Stage 2 by a structured **LLM Academic Judge** ($95\%$ syllabus overlap judgment $+ 5\%$ vector cosine similarity) generating transparent academic rationales.

---

## 📂 Project Directory Structure

```text
ErasmusGeoWeb_KGM-GW_A26N0011PI/
├── web/                                   # Tier 1: Leaflet Web GIS Frontend
│   ├── index.html                         # Split-pane Web Map & 5-step workflow markup
│   ├── styles.css                         # Dark UI & cartographic legend styles
│   └── app.js                             # Leaflet layers, OGC WMS, geocoding & REST client
├── web_api.py                             # Tier 2: FastAPI REST & GeoJSON Web Server
├── app.py                                 # Companion Streamlit dashboard sharing src/
├── erasmus_geoweb_presentation.html       # KGM/GW Interactive HTML Presentation (9 slides)
├── speech_en.md / script.md / script_it.md# Presentation speeches & speaker scripts
├── data/                                  # Tier 3: Geospatial & Catalog Persistence
│   ├── universities.geojson               # RFC 7946 partner university points (WGS 84)
│   ├── university_registry.json           # Domain, portal & credit terminology metadata
│   ├── catalogs/                          # Cached verified university course catalogs (*.json)
│   └── cache/                             # Embeddings, parsed PDF plans & Home syllabi cache
├── 01_Documentation_and_Demo/
│   ├── GEOWEB_SEMESTRAL_PROJECT_DOCUMENTATION.md   # 4-page English GeoWeb report
│   ├── GEOWEB_SEMESTRAL_PROJECT_DOCUMENTATION.pdf  # Printable A4 PDF submission
│   └── GEOWEB_SEMESTRAL_PROJECT_DOCUMENTATION.tex  # LaTeX source
├── src/                                   # Shared Thematic Project Core Pipeline
│   ├── models.py                          # Pydantic v2 schemas
│   ├── config.py                          # Provider & pipeline configuration
│   ├── ingestion.py                       # PDF parsing & Home cache hydration
│   ├── catalog_harvester.py               # Targeted syllabus discovery & catalog caching
│   ├── scraper.py                         # HTTP verification, DOM cleaning & extraction
│   ├── frontier_crawler.py                # Opt-in Selenium/httpx BFS domain crawler
│   ├── embeddings.py                      # Dense embeddings, cosine math & centroids
│   ├── matcher.py                         # Stage-2 LLM reranker & Subset-Sum DP solver
│   ├── pipeline.py                        # Unified 4-step correlation orchestrator
│   ├── registry.py                        # Institution/domain resolution helpers
│   ├── sample_data.py                     # Sample transcript & mock fixture data
│   └── exporter.py                        # Official A4 Learning Agreement PDF generator
└── tests/                                 # Automated Unit & FastAPI Integration Suite
    └── test_web_api.py                    # GeoJSON, geocoding, correlation & PDF API tests
```

---

## 🚀 Quick Start & Running the Demo

### 1. Set Up Virtual Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure `.env` Credentials
```bash
cp .env.example .env
```
Supports **Google Gemini** (`LLM_PROVIDER=gemini` + `GEMINI_API_KEY`), **OpenAI** (`LLM_PROVIDER=openai` + `OPENAI_API_KEY`), or local **Ollama** (`LLM_PROVIDER=ollama`), configurable either in `.env` or live inside the Web GIS **AI & Matching Setup** drawer.

### 3. Launch the GeoWeb Web Map Application (Recommended)
```bash
uvicorn web_api:app --host 127.0.0.1 --port 8000 --reload
```
- **Web Map Application:** `http://127.0.0.1:8000/`
- **Interactive REST / GeoJSON API Docs (Swagger):** `http://127.0.0.1:8000/docs`

*(Optional: to launch the classic Streamlit UI instead, run `streamlit run app.py`).*

### 4. Run Automated Tests
```bash
python -m pytest tests/ -v
```
