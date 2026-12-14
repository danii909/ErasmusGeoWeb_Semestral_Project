# Erasmus Automated Syllabus Correlation System: 3-Tier Web Map Application for Global Academic Mobility

**Course:** KGM/GW — GeoWeb (Semestral Project Documentation)  
**Institution:** University of West Bohemia in Pilsen (ZČU), Faculty of Applied Sciences, Department of Geomatics  
**Author:** Daniele Barbagallo  
**Academic Year:** 2025/2026  

> **Note on Deployment & Demo Video:** The application is not yet publicly deployed online because the underlying syllabus-matching engine relies on paid external LLM and web-search APIs, which are currently being used in local development to finalize non-GeoWeb backend optimizations ahead of the *Thematic Project* deadline. However, all Web GIS and cartographic components (`web/`, `web_api.py`, GeoJSON, OGC WMS, and Nominatim geocoding) are fully operational locally. Should running the AI correlation pipeline be inconvenient without API credentials, a complete **video demonstration** of the live application is attached alongside this documentation.

---

## 1. Project Context and Problem Statement

*Erasmus Automated Syllabus Correlation System* (*ErasmusGeoWeb*) originated within the **Thematic Project** course as an automated backend engine for Erasmus+ academic mobility planning—handling PDF transcript ingestion, syllabus harvesting, semantic course matching, and ECTS credit optimization. While that core engine solved the text-analysis and credit-balancing problem, it operated purely in a tabular/analytical mode without a spatial interface, standardized geospatial data services, or a decoupled multi-tier web architecture.

Choosing a mobility destination is inherently a **geospatial decision**: students need to explore partner universities (both across the pre-loaded European/Erasmus+ network and worldwide), see at a glance where verified course catalogs are already available, locate new institutions on demand, and inspect mobility corridors and distances directly on an interactive map.

**GeoWeb Integration Goal:** This semestral project extends the existing *Thematic Project* engine by designing and implementing a complete **3-tier Web Map Application (Web GIS)**. It introduces a stateless **FastAPI REST & GeoJSON** service layer (`web_api.py`) and an interactive **Leaflet** cartographic client (`web/`) integrating local RFC 7946 GeoJSON datasets, OGC WMS overlays, XYZ tile services, and OpenStreetMap Nominatim geocoding—turning the standalone correlation logic into a unified, end-to-end Web GIS infrastructure.

---

## 2. System Architecture and Technologies Used

Following the client–server Web GIS design principles established in the GeoWeb curriculum, *ErasmusGeoWeb* implements a decoupled **three-tier architecture** where spatial presentation, RESTful application logic, and geospatial/catalog persistence communicate exclusively via standardized HTTP methods and IANA media types (`application/json`, `application/geo+json`, `application/pdf`).

```
+-----------------------------------------------------------------------------------+
| TIER 1: PRESENTATION & WEB GIS CLIENT (web/index.html, web/styles.css, web/app.js)|
|  • HTML5 / CSS3 Responsive Split-Pane Dark UI + Vanilla ES6+ JavaScript           |
|  • Leaflet 1.9.4 Map Engine: Vector Layers, Popups, Scale, Coordinate Readout     |
|  • Interactive Cartographic Legend, Spatial Filters, Live Results & GeoJSON Export|
+-----------------------------------------+-----------------------------------------+
                                          |  HTTP/1.1 REST API (JSON & GeoJSON)
                                          v
+-----------------------------------------------------------------------------------+
| TIER 2: APPLICATION & SPATIAL REST SERVER (web_api.py + src/*)                    |
|  • Python 3.11 + FastAPI + Uvicorn ASGI + OpenAPI 3.1 / Swagger UI (/docs)        |
|  • Dynamic GeoJSON Enrichment, Country Centroid Aggregation & Haversine Geodesics |
|  • PDF Transcript Parser (PyMuPDF), Hybrid Domain-Bounded Syllabus Harvester      |
|  • Dense Vector Embeddings + Stage-2 LLM Academic Reranker + Subset-Sum ECTS DP   |
+--------------------+-----------------------------------------+--------------------+
                     | Local File I/O                          | External Web Services
                     v                                         v
+----------------------------------------+   +--------------------------------------+
| TIER 3A: FILE-BASED SPATIAL & DATA     |   | TIER 3B: REMOTE OGC & REST SERVICES  |
|  • data/universities.geojson (RFC 7946)|   |  • OGC WMS 1.1.1/1.3.0 (Terrestris)  |
|  • data/university_registry.json       |   |  • OSM / Esri Light Gray / OpenTopo  |
|  • data/catalogs/*.json (Course Cache) |   |  • OSM Nominatim Geocoding REST API  |
|  • data/cache/*.json (Embeddings/Plans)|   |  • Tavily / OpenAI / Gemini / Ollama |
+----------------------------------------+   +--------------------------------------+
```

### 2.1 Technology Stack Summary
* **Frontend Web Mapping & Markup (`web/`):** Semantic **HTML5** (`web/index.html`), modular **CSS3** custom-property design system (`web/styles.css`), and dependency-free **ES6+ JavaScript** (`web/app.js`) powered by the open-source **Leaflet 1.9.4** library (OSGeo ecosystem).
* **Backend Web Server & REST API (`web_api.py`):** **FastAPI** running on **Uvicorn**, providing strict **Pydantic v2** JSON Schema validation, stateless REST endpoints, automatic **OpenAPI 3.1** interactive documentation (`/docs`), and static asset serving (`/static`).
* **Core Processing & Document Generation (`src/`):** **PyMuPDF** (`pymupdf`) for both incoming study-plan PDF parsing (`src/ingestion.py`) and outgoing A4 Learning Agreement PDF typesetting (`src/exporter.py`); **httpx** and **BeautifulSoup4** for HTTP verification and DOM sanitization (`src/scraper.py`); **NumPy**-compatible vector cosine math (`src/embeddings.py`) and bounded Subset-Sum combinatorial optimization (`src/matcher.py`).
* **Quality Assurance (`tests/`):** **Pytest** suite (`tests/test_web_api.py` and unit suites) validating all GeoJSON endpoints, offline Nominatim fallback, correlation pipeline execution, and A4 PDF generation via `fastapi.testclient`.

---

## 3. Spatial Data Sets and Web Service Interoperability

A core requirement of modern Web GIS mashups is integrating spatial data from multiple independent file and service sources under a consistent Coordinate Reference System (**WGS 84 / `EPSG:4326`** for geographic data exchange, projected on the client into **Web Mercator / `EPSG:3857`** for slippy-map rendering). *ErasmusGeoWeb* integrates six distinct spatial sources:

| Spatial Source | Type & Format | Standard / Protocol | Role in Application |
| :--- | :--- | :--- | :--- |
| **Partner Universities** | Local Vector File (`data/universities.geojson`) | **IETF RFC 7946 GeoJSON** (`EPSG:4326` `Point`) | Pre-loaded spatial inventory of 37 European/Erasmus+ universities (coordinates, city, country, ISO code, domain), dynamically joined with cached catalogs (`GET /api/geo/universities.geojson`) and extensible globally. |
| **Country Mobility Aggregations** | Dynamic Server Vector Service | **RFC 7946 GeoJSON** (`application/geo+json`) | Computes national geographic centroids and aggregates partner counts, cached catalogs, and verified course totals per country (`GET /api/geo/countries.geojson`). |
| **Terrestris SRTM30 Relief** | Remote Raster OGC Web Service | **OGC WMS** (ISO 19128, `GetMap`, `image/png`) | True OGC Web Map Service overlay (`https://ows.terrestris.de/osm/service?`, layer `SRTM30-Colored-Hillshade`) rendered semi-transparently via `L.tileLayer.wms` for global physical terrain relief. |
| **Multi-Theme Basemap Tiles** | Remote Tiled Web Services | **REST XYZ / TMS** (`image/png`) | Three user-selectable global basemaps: *OpenStreetMap Standard*, *Esri Light Gray* (low-saturation thematic backdrop), and *OpenTopoMap* (SRTM contour relief). |
| **OSM Nominatim Geocoder** | Remote Spatial Search API + Local Cache | **REST JSON** (`GET /api/geo/geocode`) | Queries local GeoJSON features first and augments them with live global OpenStreetMap Nominatim (`nominatim.openstreetmap.org/search`) to geocode any university worldwide on demand and persist new `Point` features via `POST /api/geo/universities`. |
| **Computed Mobility Corridor** | Generated Vector Flow Dataset | **RFC 7946 GeoJSON** (`Point` + `LineString`) | Generated after syllabus correlation (`POST /api/correlate`), encoding Sending/Receiving institution points, Haversine geodesic distance (km), ECTS totals, and a 25-vertex curved flow arc exportable to desktop GIS (QGIS). |

All custom geospatial REST endpoints explicitly declare the IANA-registered media type `application/geo+json` and adhere to RFC 7946 `[longitude, latitude]` coordinate ordering in WGS 84.

---

## 4. Cartographic Methods and Map Composition

In accordance with digital and web cartography principles (Bertin's visual variables, thematic symbolization, and map composition rules), *ErasmusGeoWeb* employs multiple coordinated cartographic methods rather than generic default map pins:

### 4.1 Qualitative Point Symbology (Nominal Role Classification)
University `Point` features are rendered as crisp SVG circle markers (`L.circleMarker`) using **color hue** as a nominal visual variable to communicate institutional status at a glance:
* **Rose Red (`#f43f5e`):** Active *Home (Sending) Institution* selected by the student.
* **Amber Gold (`#f59e0b`):** Active *Host (Receiving) Institution* targeted for mobility evaluation.
* **Emerald Teal (`#22d3a5`):** Partner institution with a *locally cached, verified syllabus catalog* ready for sub-second correlation.
* **Cobalt Blue (`#3b82f6`):** Registered *Partner University* requiring live web syllabus discovery on first execution.

### 4.2 Quantitative Proportional Symbols and Multi-Scale Aggregation
To represent quantitative catalog richness without cluttering the continental view, *ErasmusGeoWeb* applies **root-scaled proportional symbolization** (Flannery/mathematical area scaling, where perceived circle area scales linearly with the data value $N$, i.e., radius $r \propto \sqrt{N}$):
$$r_{\text{uni}}(N) = \min\!\left(18,\; 7 + 2.1\sqrt{N_{\text{courses}}}\right) \text{ px}$$
Furthermore, users can toggle the **Country Summary Diagrams** overlay (`countries.geojson`), which aggregates individual universities into country-level proportional badges displaying `<ISO>·<Count>` (with diameter $d = \min(44, 24 + 5\sqrt{N_{\text{partners}}})$ px) and interactive popups summarizing national catalog coverage.

### 4.3 Origin–Destination Flow Map (Diagram Visualization of Mobility Corridors)
To visualize academic mobility between Home and Host cities, the backend computes the exact spherical **Haversine distance** (km) and interpolates a smooth 25-vertex northward-offset curved arc (`_great_circle_arc_coords` in `web_api.py`), preventing visual overlap with underlying road/border lines. On the map, the corridor (`LineString`) encodes **two simultaneous thematic variables**:
1. **Line Thickness (Proportional Flow Width):** Stroke weight scales dynamically with the volume of validated academic credits ($w = \min(8, \max(3, 2.5 + 0.14 \cdot \text{ECTS}))$ px), visually distinguishing single-course exchanges (6 ECTS) from full-semester Learning Agreements (30–36 ECTS).
2. **Chorochromatic Equivalence Classification:** Arc color reflects the mean academic similarity across the selected study plan:
   * **High Equivalence ($\ge 75\%$ default threshold):** Solid Emerald (`#22d3a5`).
   * **Partial Equivalence ($40\% \text{--} 74\%$):** Solid Amber (`#f59e0b`).
   * **Low Equivalence ($< 40\%$) or Pre-Run Preview:** Cyan (`#38bdf8`) or dashed Slate preview (`dashArray: "7 6"`) drawn immediately upon selecting Home and Host pins on the map.

### 4.4 Map Composition Elements
Every essential cartographic map element is permanently integrated into the left-hand map viewport:
* **Synchronized Cartographic Legend** (bottom-right) documenting all four nominal point classes, proportional circle scaling ($\propto \sqrt{\text{Courses}}$), and flow-arc width/color thresholds.
* **Metric Graphic Scale Bar** (`L.control.scale`, bottom-left) adapting dynamically to zoom level and latitude.
* **Live CRS & Coordinate Readout** (`EPSG:4326 | Lat, Lon`, stacked cleanly above the scale bar) updating continuously on `mousemove`.
* **Layer Control Switcher** (top-right, styled for high-contrast dark mode) managing base maps, GeoJSON vector overlays, flow corridors, and the Terrestris OGC WMS layer.
* **Spatial Metadata & Attribution Bar** citing data provenance, OGC services, and WGS 84 reference system.

---

## 5. Interactive Features and Application Workflow

The user interface adopts a **responsive split-pane layout**: a sticky Web GIS viewport on the left (56% width on desktop, stacked 420 px height on mobile screens `< 900 px`) paired with a progressive **5-Step Mobility Workflow** on the right.

1. **Interactive Spatial Exploration & Live Geocoding:**
   * **Attribute & Spatial Filtering:** Users filter map markers in real time by **Country** dropdown or **Cached Catalogs Only** toggle, and reset the continental extent (`[47.2° N, 10.5° E]`, zoom 4) with a single click.
   * **Geocoding & Dynamic GeoJSON Persistence:** Searching any university or city worldwide triggers `/api/geo/geocode`. Clicking a Nominatim result flies the map to the institution (`zoom 10`), opens an interactive popup, and persists the newly discovered `Point` directly into `data/universities.geojson`.
   * **Bidirectional Map–Form Coupling:** Clicking any marker opens a rich HTML popup displaying city, domain, cached course count, sample courses, and one-click **`Set as Host`** / **`Set as Home`** actions. Selecting both institutions immediately renders a dashed provisional mobility arc and auto-hydrates any cached Home syllabi (`/api/study-plan/hydrate-home`).

2. **Study Plan Ingestion & Symmetrical Syllabus Management (Steps 01–03):**
   * Students upload an official transcript PDF (`POST /api/study-plan/upload`), load the built-in sample study plan (`POST /api/study-plan/load-test`), or add courses manually.
   * Up to 6 courses per run are selected via interactive credit-summing checkboxes. Both Home and Host panels support domain-restricted live web scraping as well as manual syllabus editing or `.pdf`/`.md`/`.txt` upload (`POST /api/syllabus/extract-text`) with instant catalog persistence (`POST /api/catalogs/manual-course`).

3. **Two-Stage Semantic Matching & Subset-Sum Optimization (Step 04):**
   * Pressing **Run Syllabus Correlation Pipeline** (`POST /api/correlate`) invokes the shared engine (`src/pipeline.py`). Candidate Host courses (single modules and $2\times$ or $3\times$ credit bundles, represented via ECTS-weighted normalized vector centroids) are filtered by cosine similarity, re-evaluated by a **Stage-2 LLM Academic Judge** (95% academic overlap score + 5% vector similarity) producing concise rationale notes, and globally balanced across the study plan via **Dynamic Programming Subset-Sum** within the user's configured ECTS tolerance ($\pm 9$ ECTS default).
   * Upon completion, the map automatically zooms (`fitBounds`) to the newly rendered color- and width-encoded mobility corridor, and updates the Host university marker to emerald (`Cached Catalog`).

4. **Interactive Result Filtering & Multi-Format Geospatial Export (Step 05):**
   * KPI metric cards summarize matched courses, average similarity, Host/Home ECTS delta, and Haversine **Mobility Distance (km)**. Users filter result cards live via a course-name search bar and a **Minimum Similarity (%)** range slider, and inspect full execution diagnostics (`logs/latest_run.log`).
   * One-click export generates four deliverables: (1) **Official A4 Learning Agreement (`PDF`)**, (2) **Mobility Corridor (`GeoJSON`)** ready for QGIS/ArcGIS inspection, (3) **Course Equivalences (`CSV`)**, and (4) **Full Structured Report (`JSON`)**.

---

## 6. Deployment, Verification, and Conclusion

### 6.1 Running the Demo Application
```bash
# 1. Activate Python 3.11+ virtual environment & install dependencies
source .venv/bin/activate
pip install -r requirements.txt

# 2. Configure LLM provider credentials in .env (Gemini, OpenAI, or local Ollama)
cp .env.example .env

# 3. Start the FastAPI + Leaflet GeoWeb server
uvicorn web_api:app --host 127.0.0.1 --port 8000 --reload
```
* **Interactive Web Map Application:** `http://127.0.0.1:8000/`
* **OpenAPI / Swagger REST Specification:** `http://127.0.0.1:8000/docs`

### 6.2 Conclusion
*ErasmusGeoWeb* fulfills all functional, cartographic, and architectural requirements of the KGM/GW semestral project. By uniting open geospatial standards (**RFC 7946 GeoJSON**, **OGC WMS**, **RESTful Geo-APIs**, **OSM Nominatim**, and **Leaflet** thematic cartography) with semantic syllabus analysis and combinatorial ECTS optimization, the application transforms global academic mobility planning into an intuitive, spatially grounded, and reproducible Web GIS workflow.
