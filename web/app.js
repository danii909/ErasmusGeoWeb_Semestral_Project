/* Erasmus GeoWeb Interactive Frontend (Leaflet GIS + FastAPI Pipeline) */

const state = {
  defaults: null,
  homeCourses: [],
  manualHostCourses: [],
  catalogs: [],
  universitiesFC: null,
  countriesFC: null,
  selectedHomeCoords: null, // [lon, lat]
  selectedHostCoords: null, // [lon, lat]
  lastCorrelationResponse: null,
  map: null,
  layers: {
    universities: null,
    countries: null,
    flows: null,
    wmsOverlay: null,
  },
};

function esc(str) {
  return String(str || "")
    .replace(/\u0000/g, "")
    .replace(/\ufffd/g, "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function cleanDisplay(str) {
  return String(str || "").replace(/\u0000/g, "").replace(/\ufffd/g, "").trim();
}

function inferFieldLocal(courses) {
  const txt = courses.map((c) => c.course_name.toLowerCase()).join(" ");
  if (/neural|nlp|machine|deep learning|algorithm|database|software|graphics|informatic/.test(txt)) {
    return "Computer Science / Informatics";
  }
  if (/circuit|electronic|signal|telecommunication/.test(txt)) return "Electronic & Electrical Engineering";
  if (/economy|finance|marketing|management/.test(txt)) return "Economics & Management";
  return "Computer Science / Informatics";
}

function readAIConfig() {
  return {
    provider: document.getElementById("cfg-provider").value,
    api_key: document.getElementById("cfg-api-key").value.trim(),
    tavily_api_key: document.getElementById("cfg-tavily-key").value.trim(),
    chat_model: document.getElementById("cfg-chat-model").value.trim(),
    embedding_model: document.getElementById("cfg-embedding-model").value.trim(),
    ollama_base_url: document.getElementById("cfg-ollama-url").value.trim(),
    ects_tolerance: parseInt(document.getElementById("cfg-ects-tol").value || "9", 10),
    max_combination_size: parseInt(document.getElementById("cfg-max-combo").value || "2", 10),
    top_k_matches: parseInt(document.getElementById("cfg-top-k").value || "3", 10),
    similarity_green_threshold: parseFloat(document.getElementById("cfg-green-thresh").value || "75"),
    enable_llm_reranker: document.getElementById("cfg-llm-rerank").checked,
    restrict_to_official_domain: document.getElementById("cfg-restrict-domain").checked,
  };
}

// ---------------------------------------------------------------------------
// Leaflet Web Map Initialization (Layers, OGC WMS, Scale, Legend, Handlers)
// ---------------------------------------------------------------------------

function initMap() {
  const osm = L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 19,
    attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>',
  });

  const esriLightGray = L.tileLayer(
    "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
    {
      maxZoom: 16,
      attribution: "Tiles &copy; Esri &mdash; Esri, DeLorme, NAVTEQ",
    }
  );

  const openTopo = L.tileLayer("https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png", {
    maxZoom: 17,
    attribution: "&copy; OpenStreetMap, SRTM &copy; OpenTopoMap",
  });

  // Real OGC WMS Layer (KGM-GW requirement)
  const wmsOverlay = L.tileLayer.wms("https://ows.terrestris.de/osm/service?", {
    layers: "SRTM30-Colored-Hillshade",
    format: "image/png",
    transparent: true,
    opacity: 0.65,
    attribution: "&copy; terrestris OGC WMS (SRTM30)",
  });

  const map = L.map("erasmus-map", {
    center: [47.2, 10.5],
    zoom: 4,
    layers: [osm],
  });

  L.control.scale({ metric: true, imperial: false, position: "bottomleft" }).addTo(map);

  state.layers.universities = L.layerGroup().addTo(map);
  state.layers.countries = L.layerGroup();
  state.layers.flows = L.layerGroup().addTo(map);
  state.layers.wmsOverlay = wmsOverlay;

  L.control.layers(
    {
      "OpenStreetMap (REST XYZ)": osm,
      "Esri Light Gray (Thematic Base)": esriLightGray,
      "OpenTopoMap (Relief)": openTopo,
    },
    {
      "Partner Universities (GeoJSON)": state.layers.universities,
      "Country Summary Diagrams (GeoJSON)": state.layers.countries,
      "Mobility Flow Corridors (Arcs)": state.layers.flows,
      "OGC WMS Overlay (Terrestris SRTM30)": wmsOverlay,
    },
    { collapsed: true }
  ).addTo(map);

  map.on("mousemove", (e) => {
    const el = document.getElementById("coord-readout");
    el.textContent = `EPSG:4326 | Lat: ${e.latlng.lat.toFixed(4)}, Lon: ${e.latlng.lng.toFixed(4)}`;
  });

  state.map = map;
}

function getMarkerStyle(props) {
  const homeVal = document.getElementById("home-uni-input").value.trim().toLowerCase();
  const hostVal = document.getElementById("host-uni-input").value.trim().toLowerCase();
  const name = (props.university_name || "").toLowerCase();
  const dom = (props.official_domain || "").toLowerCase();

  const isHome = homeVal && (name === homeVal || (dom && homeVal.includes(dom)) || name.includes(homeVal));
  const isHost = hostVal && (name === hostVal || (dom && hostVal.includes(dom)) || name.includes(hostVal));

  const courses = Number(props.cached_courses || 0);
  const radius = courses > 0 ? Math.min(18, 7 + Math.sqrt(courses) * 2.1) : 6.5;

  if (isHost) {
    return { radius: Math.max(radius, 10), fillColor: "#f59e0b", color: "#fff", weight: 2.5, fillOpacity: 0.95 };
  }
  if (isHome) {
    return { radius: Math.max(radius, 10), fillColor: "#f43f5e", color: "#fff", weight: 2.5, fillOpacity: 0.95 };
  }
  if (props.cached) {
    return { radius, fillColor: "#22d3a5", color: "#fff", weight: 2, fillOpacity: 0.9 };
  }
  return { radius: 6, fillColor: "#3b82f6", color: "#fff", weight: 1.5, fillOpacity: 0.85 };
}

function renderUniversityLayer() {
  if (!state.map || !state.universitiesFC) return;
  const layer = state.layers.universities;
  layer.clearLayers();

  const cachedOnly = document.getElementById("filter-cached-only").checked;
  const countryFilter = document.getElementById("filter-country").value;

  for (const feat of state.universitiesFC.features || []) {
    const props = feat.properties || {};
    const coords = (feat.geometry && feat.geometry.coordinates) || [];
    if (coords.length !== 2) continue;
    if (cachedOnly && !props.cached) continue;
    if (countryFilter && props.country !== countryFilter) continue;

    const [lon, lat] = coords;
    const style = getMarkerStyle(props);
    const marker = L.circleMarker([lat, lon], style);

    const badge = props.cached
      ? `<span style="background:#dcfce7;color:#166534;padding:2px 6px;border-radius:10px;font-weight:700;font-size:11px;">🟢 ${props.cached_courses} courses cached</span>`
      : `<span style="background:#e2e8f0;color:#334155;padding:2px 6px;border-radius:10px;font-weight:600;font-size:11px;">Live Web Search on run</span>`;

    const sampleHtml =
      props.sample_courses && props.sample_courses.length
        ? `<div style="margin-top:5px;font-size:11px;color:#475569;"><strong>Sample:</strong> ${props.sample_courses.slice(0, 3).map(esc).join(", ")}</div>`
        : "";

    const popupHtml = `
      <div style="min-width:210px;">
        <strong>${esc(props.university_name)}</strong><br/>
        <span style="color:#475569;font-size:12px;">${esc(props.city || "")}, ${esc(props.country || "")} &bull; <code>${esc(props.official_domain)}</code></span>
        <div style="margin-top:5px;">${badge}</div>
        ${sampleHtml}
        <div class="popup-actions">
          <button class="popup-btn popup-btn-host" onclick="window.selectMapUniversity('host', '${esc(props.university_name)}', '${esc(props.official_domain)}', ${lon}, ${lat})">🌍 Set as Host</button>
          <button class="popup-btn popup-btn-home" onclick="window.selectMapUniversity('home', '${esc(props.university_name)}', '${esc(props.official_domain)}', ${lon}, ${lat})">🏛️ Set as Home</button>
        </div>
      </div>
    `;
    marker.bindPopup(popupHtml);
    marker.bindTooltip(`${props.university_name}${props.cached ? ` (${props.cached_courses} courses)` : ""}`);
    marker.addTo(layer);
  }
}

function renderCountryLayer() {
  if (!state.map || !state.countriesFC) return;
  const layer = state.layers.countries;
  layer.clearLayers();

  for (const feat of state.countriesFC.features || []) {
    const p = feat.properties || {};
    const c = (feat.geometry && feat.geometry.coordinates) || [];
    if (c.length !== 2) continue;
    const size = Math.min(44, 24 + Math.sqrt(p.university_count || 1) * 5);
    const icon = L.divIcon({
      className: "country-badge",
      html: `<span>${esc(p.country_code || p.country)}·${p.university_count}</span>`,
      iconSize: [size, size],
    });
    const m = L.marker([c[1], c[0]], { icon });
    m.bindPopup(
      `<strong>${esc(p.country)}</strong><br/>Partners in GeoJSON: <strong>${p.university_count}</strong><br/>Cached Catalogs: <strong>${p.cached_universities}</strong> (${p.total_cached_courses} courses)`
    );
    m.addTo(layer);
  }
}

function renderMobilityFlow(corridorGeoJSON) {
  const layer = state.layers.flows;
  layer.clearLayers();
  if (!corridorGeoJSON || !corridorGeoJSON.features) return;

  for (const feat of corridorGeoJSON.features) {
    if (feat.geometry && feat.geometry.type === "LineString") {
      const p = feat.properties || {};
      const latlngs = feat.geometry.coordinates.map(([lon, lat]) => [lat, lon]);
      const avg = Number(p.average_similarity_pct || 0);
      const ects = Number(p.total_matched_host_ects || p.total_home_ects || 0);
      const greenThresh = parseFloat((document.getElementById("cfg-green-thresh") || {}).value || "75");
      const color = avg >= greenThresh ? "#22d3a5" : avg >= 40 ? "#f59e0b" : avg > 0 ? "#38bdf8" : "#94a3b8";
      const weight = avg > 0 ? Math.min(8, Math.max(3, 2.5 + ects * 0.14)) : 3;
      const line = L.polyline(latlngs, {
        color,
        weight,
        opacity: 0.92,
        dashArray: avg > 0 ? null : "7 6",
      });
      line.bindTooltip(
        `${esc(p.from)} → ${esc(p.to)} | ${p.distance_km || "?"} km` +
          (avg > 0 ? ` | Avg Match: ${avg}% (${p.total_matched_host_ects}/${p.total_home_ects} ECTS)` : "")
      );
      line.addTo(layer);
      state.map.fitBounds(line.getBounds().pad(0.25));
    }
  }
}

window.selectMapUniversity = function (role, name, domain, lon, lat) {
  if (role === "host") {
    document.getElementById("host-uni-input").value = name;
    document.getElementById("host-domain-input").value = domain || "";
    state.selectedHostCoords = [lon, lat];
    updateHostStatus();
  } else {
    document.getElementById("home-uni-input").value = name;
    document.getElementById("home-domain-input").value = domain || "";
    state.selectedHomeCoords = [lon, lat];
    updateHomeStatus();
    hydrateHomeFromCache();
  }
  renderUniversityLayer();
  if (state.map) state.map.closePopup();

  // Preview provisional dashed line if both Home and Host have coordinates
  if (state.selectedHomeCoords && state.selectedHostCoords && !state.lastCorrelationResponse) {
    const [lon1, lat1] = state.selectedHomeCoords;
    const [lon2, lat2] = state.selectedHostCoords;
    const midLat = (lat1 + lat2) / 2 + Math.abs(lon2 - lon1) * 0.08;
    const midLon = (lon1 + lon2) / 2;
    renderMobilityFlow({
      features: [
        {
          geometry: { type: "LineString", coordinates: [[lon1, lat1], [midLon, midLat], [lon2, lat2]] },
          properties: {
            from: document.getElementById("home-uni-input").value || "Home",
            to: document.getElementById("host-uni-input").value || "Host",
            average_similarity_pct: 0,
          },
        },
      ],
    });
  }
};

// ---------------------------------------------------------------------------
// Data Loading & Sync
// ---------------------------------------------------------------------------

async function loadInitialData() {
  const [cfgRes, uniRes, ctryRes, catRes] = await Promise.all([
    fetch("/api/config/defaults").then((r) => r.json()),
    fetch("/api/geo/universities.geojson").then((r) => r.json()),
    fetch("/api/geo/countries.geojson").then((r) => r.json()),
    fetch("/api/catalogs").then((r) => r.json()),
  ]);

  state.defaults = cfgRes;
  state.universitiesFC = uniRes;
  state.countriesFC = ctryRes;
  state.catalogs = catRes.catalogs || [];

  document.getElementById("cfg-provider").value = cfgRes.provider || "openai";
  document.getElementById("cfg-chat-model").value = cfgRes.chat_model || "";
  document.getElementById("cfg-embedding-model").value = cfgRes.embedding_model || "";
  document.getElementById("cfg-ects-tol").value = cfgRes.ects_tolerance ?? 9;
  document.getElementById("cfg-max-combo").value = String(cfgRes.max_combination_size ?? 2);
  document.getElementById("cfg-top-k").value = cfgRes.top_k_matches ?? 3;
  document.getElementById("cfg-green-thresh").value = cfgRes.similarity_green_threshold ?? 75;
  syncProviderFields();

  // Populate country filter
  const countrySelect = document.getElementById("filter-country");
  const countries = Array.from(new Set((uniRes.features || []).map((f) => f.properties.country).filter(Boolean))).sort();
  for (const c of countries) {
    const opt = document.createElement("option");
    opt.value = c;
    opt.textContent = c;
    countrySelect.appendChild(opt);
  }

  renderUniversityLayer();
  renderCountryLayer();
  updateHomeStatus();
  updateHostStatus();
}

function syncProviderFields() {
  if (!state.defaults) return;
  const prov = document.getElementById("cfg-provider").value;
  const keyPill = document.getElementById("key-status-pill");
  const tavPill = document.getElementById("tavily-status-pill");
  const isOllama = prov === "ollama";
  document.getElementById("lbl-api-key").classList.toggle("hidden", isOllama);
  document.getElementById("lbl-ollama-url").classList.toggle("hidden", !isOllama);

  const hasKey =
    (prov === "openai" && state.defaults.has_server_openai_key) ||
    (prov === "gemini" && state.defaults.has_server_gemini_key);
  keyPill.textContent = isOllama ? "Local" : hasKey ? "✓ Server .env ready" : "Enter key";
  tavPill.textContent = state.defaults.has_server_tavily_key ? "✓ Server .env ready" : "Optional";
}

function getMaxSelectableCourses() {
  return Number((state.defaults && state.defaults.max_selectable_home_courses) || 6);
}

function enforceSelectionLimit(courses) {
  const maxSel = getMaxSelectableCourses();
  let count = 0;
  for (const c of courses) {
    if (c.selected) {
      if (count < maxSel) {
        count += 1;
      } else {
        c.selected = false;
      }
    }
  }
  return courses;
}

function renderHomeCourses() {
  const sec2 = document.getElementById("step2-section");
  const sec4 = document.getElementById("step4-section");
  const grid = document.getElementById("home-courses-grid");
  grid.innerHTML = "";

  if (!state.homeCourses.length) {
    sec2.classList.add("hidden");
    sec4.classList.add("hidden");
    return;
  }
  sec2.classList.remove("hidden");
  enforceSelectionLimit(state.homeCourses);

  const maxSel = getMaxSelectableCourses();
  const selCount = getSelectedHomeCourses().length;
  const selAllBtn = document.getElementById("btn-select-all");
  if (selAllBtn) selAllBtn.textContent = `Select Max (${maxSel})`;

  state.homeCourses.forEach((c) => {
    const isChecked = Boolean(c.selected);
    const isDisabled = !isChecked && selCount >= maxSel;
    const label = document.createElement("label");
    label.className = isDisabled ? "course-check-item disabled" : "course-check-item";
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = isChecked;
    cb.disabled = isDisabled;
    cb.addEventListener("change", () => {
      if (cb.checked && getSelectedHomeCourses().length >= maxSel) {
        cb.checked = false;
        c.selected = false;
        return;
      }
      c.selected = cb.checked;
      renderHomeCourses();
    });
    const codeHtml = c.course_code ? ` <span class="pill-muted">${esc(c.course_code)}</span>` : "";
    const span = document.createElement("span");
    span.innerHTML = `<strong>${esc(c.course_name)}</strong> (${c.ects} ECTS)${codeHtml}`;
    label.appendChild(cb);
    label.appendChild(span);
    grid.appendChild(label);
  });

  updateSelectionSummary();
}

function getSelectedHomeCourses() {
  return state.homeCourses.filter((c) => c.selected);
}

function updateSelectionSummary() {
  const sel = getSelectedHomeCourses();
  const maxSel = getMaxSelectableCourses();
  const totEcts = sel.reduce((acc, c) => acc + Number(c.ects || 0), 0);
  const banner = document.getElementById("selection-summary");
  const sec4 = document.getElementById("step4-section");
  const btnRun = document.getElementById("btn-run-pipeline");

  if (sel.length) {
    const capNote = sel.length >= maxSel ? ` · Limit of ${maxSel} reached (uncheck one to swap)` : "";
    banner.textContent = `📋 ${sel.length} / ${maxSel} courses selected | Total credits to validate abroad: ${totEcts} ECTS${capNote}`;
    sec4.classList.remove("hidden");
    btnRun.textContent = `🚀 Run Syllabus Correlation Pipeline (${sel.length} Courses • ${totEcts} ECTS)`;
  } else {
    banner.textContent = `⚠️ Select 1 to ${maxSel} courses to unlock Step 4.`;
    sec4.classList.add("hidden");
  }

  refreshManualHomeDropdown();
  updateHomeStatus();
}

function refreshManualHomeDropdown() {
  const sel = document.getElementById("manual-home-select");
  const courses = getSelectedHomeCourses();
  sel.innerHTML = "";
  courses.forEach((c, i) => {
    const opt = document.createElement("option");
    opt.value = String(i);
    opt.textContent = `${i + 1}. ${c.course_name} (${c.ects} ECTS)`;
    sel.appendChild(opt);
  });
  syncManualHomeFields();
}

function syncManualHomeFields() {
  const courses = getSelectedHomeCourses();
  const idx = parseInt(document.getElementById("manual-home-select").value || "0", 10);
  const c = courses[idx];
  document.getElementById("manual-home-url").value = (c && c.source_url) || "";
  document.getElementById("manual-home-text").value = (c && c.learning_outcomes) || "";
}

function findMatchingCatalog(uniName, fieldName) {
  const u = (uniName || "").trim().toLowerCase();
  if (!u) return null;
  const f = (fieldName || "").trim().toLowerCase();
  const matches = state.catalogs.filter(
    (c) =>
      c.university_name.toLowerCase() === u ||
      c.official_domain.toLowerCase() === u ||
      c.university_name.toLowerCase().includes(u) ||
      u.includes(c.university_name.toLowerCase())
  );
  if (!matches.length) return null;
  if (f) {
    const qToks = f.split(/[^a-z0-9à-ÿ]+/i).filter((t) => t.length >= 4);
    const fm = matches.find((c) => {
      const cf = (c.department_or_field || "").toLowerCase().trim();
      if (!cf) return true;
      if (cf.includes(f) || f.includes(cf)) return true;
      return qToks.some((t) => cf.includes(t));
    });
    return fm || null;
  }
  return matches[0];
}

function updateHomeStatus() {
  const uni = document.getElementById("home-uni-input").value.trim();
  const dom = document.getElementById("home-domain-input").value.trim();
  const cap = document.getElementById("home-status-caption");
  const sel = getSelectedHomeCourses();
  if (!uni) {
    cap.textContent = "🟡 Optional: Enter Home University or click a pin on the map.";
    return;
  }
  const ready = sel.filter((c) => (c.learning_outcomes || "").trim().length >= 20).length;
  const domPart = dom ? `${dom} • ` : "";
  if (sel.length && ready === sel.length) {
    cap.textContent = `🟢 Home syllabi ready: ${ready}/${sel.length} courses (${domPart}PDF / cached)`;
  } else {
    cap.textContent = `🟡 Home syllabi: ${ready}/${sel.length} in PDF / cache (${domPart}missing fetched online)`;
  }
}

async function hydrateHomeFromCache() {
  const uni = document.getElementById("home-uni-input").value.trim();
  if (!uni || !state.homeCourses.length) return;
  try {
    const res = await fetch("/api/study-plan/hydrate-home", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ home_university: uni, home_courses: state.homeCourses }),
    });
    if (!res.ok) return;
    const data = await res.json();
    if (data.hydrated > 0 && Array.isArray(data.courses)) {
      const selFlags = state.homeCourses.map((c) => Boolean(c.selected));
      state.homeCourses = enforceSelectionLimit(data.courses.map((c, i) => ({ ...c, selected: Boolean(selFlags[i]) })));
      renderHomeCourses();
    }
  } catch {
    // Non-blocking cache hydration
  }
}

function updateHostStatus() {
  const uni = document.getElementById("host-uni-input").value.trim();
  const field = document.getElementById("host-field-input").value.trim();
  const cap = document.getElementById("host-status-caption");
  const cat = findMatchingCatalog(uni, field);

  if (!uni) {
    cap.textContent = "🟡 Click any university marker on the map or type a university name.";
  } else if (cat && cat.courses && cat.courses.length) {
    cap.textContent = `🟢 Local catalog ready: ${cat.courses.length} courses (${cat.official_domain} • source: ${cat.source})`;
    if (!document.getElementById("host-domain-input").value.trim()) {
      document.getElementById("host-domain-input").value = cat.official_domain;
    }
  } else {
    cap.textContent = "🟡 New university / field: Will discover courses & syllabi on first run and save locally.";
  }

  // Update manual Host summary & Edit Existing selectbox
  const normU = uni.toLowerCase();
  const manualList = state.manualHostCourses.filter(
    (m) => !normU || m.university.toLowerCase() === normU || m.university === "Manual Host University"
  );
  document.getElementById("lbl-manual-host-only").classList.toggle("hidden", manualList.length === 0);
  const manCap = document.getElementById("manual-host-count-caption");
  if (manualList.length) {
    manCap.textContent = `✍️ Manual Host syllabi ready: ${manualList.length} course(s) in session.`;
    manCap.classList.remove("hidden");
  } else {
    manCap.classList.add("hidden");
  }

  refreshManualHostEditSelect(cat, manualList);
}

function refreshManualHostEditSelect(cat, manualList) {
  const sel = document.getElementById("manual-host-edit-select");
  sel.innerHTML = "";
  const mapByName = new Map();
  if (cat && cat.courses) {
    for (const hc of cat.courses) mapByName.set(hc.course_name.toLowerCase(), hc);
  }
  for (const mc of manualList) {
    mapByName.set(mc.course_name.toLowerCase(), mc);
  }
  const entries = Array.from(mapByName.values());
  if (!entries.length) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = "No Host courses loaded yet";
    sel.appendChild(opt);
    document.getElementById("manual-host-edit-url").value = "";
    document.getElementById("manual-host-edit-text").value = "";
    return;
  }
  entries.forEach((hc, idx) => {
    const opt = document.createElement("option");
    opt.value = JSON.stringify(hc);
    opt.textContent = `${hc.course_name} (${hc.ects} ECTS)`;
    sel.appendChild(opt);
    if (idx === 0) {
      document.getElementById("manual-host-edit-url").value = hc.source_url || "";
      document.getElementById("manual-host-edit-text").value = hc.learning_outcomes || "";
    }
  });
}

// ---------------------------------------------------------------------------
// Results Rendering (mirrors app.py clean sub-div cards + <details> note)
// ---------------------------------------------------------------------------

function compactLlmNote(rationale, maxChars = 160) {
  if (!rationale) return "";
  let note = cleanDisplay(rationale.split(" (LLM Judge:", 1)[0]);
  if (note.length > maxChars) {
    note = note.slice(0, maxChars).replace(/\s+\S*$/, "").replace(/[ ,;:-]+$/, "") + "…";
  }
  return note;
}

function renderResults(respData) {
  state.lastCorrelationResponse = respData;
  const sec5 = document.getElementById("step5-section");
  sec5.classList.remove("hidden");

  const rep = respData.report;
  const greenThresh = parseFloat(document.getElementById("cfg-green-thresh").value || "75");

  // Metrics
  const avgPct = Math.round((rep.average_similarity || 0) * 1000) / 10;
  const totalHostEcts = rep.total_matched_host_ects || 0;
  const totalHomeEcts = rep.total_home_ects || 0;
  const delta = totalHostEcts - totalHomeEcts;
  const deltaSign = delta >= 0 ? `+${delta}` : `${delta}`;
  const distCard =
    respData.distance_km !== null && respData.distance_km !== undefined
      ? `<div class="metric-card"><div class="metric-value">${respData.distance_km} km</div><div class="metric-label">Mobility Distance</div></div>`
      : "";

  document.getElementById("metrics-row").innerHTML = `
    <div class="metric-card"><div class="metric-value">${rep.total_home_courses}</div><div class="metric-label">Home Courses</div></div>
    <div class="metric-card"><div class="metric-value">${rep.matched_courses_count} / ${rep.total_home_courses}</div><div class="metric-label">Successfully Matched</div></div>
    <div class="metric-card"><div class="metric-value">${avgPct}%</div><div class="metric-label">Avg. Similarity</div></div>
    <div class="metric-card"><div class="metric-value">${totalHostEcts} / ${totalHomeEcts}</div><div class="metric-label">Host / Home ECTS (${deltaSign})</div></div>
    ${distCard}
  `;

  const warnBox = document.getElementById("plan-warning-box");
  if (!rep.plan_ects_within_tolerance && rep.plan_diagnostic_note) {
    warnBox.textContent = `⚠️ Study Plan ECTS Tolerance Exceeded: ${rep.plan_diagnostic_note}`;
    warnBox.classList.remove("hidden");
  } else {
    warnBox.classList.add("hidden");
  }

  const titleOnlyCourses = (rep.results || [])
    .map((r) => r.home_course)
    .filter((hc) => (hc.learning_outcomes || "").trim().length < 20);
  const adviceBox = document.getElementById("title-only-advice-box");
  if (adviceBox) {
    if (titleOnlyCourses.length) {
      const names = titleOnlyCourses.map((c) => c.course_name).join(", ");
      adviceBox.textContent =
        `⚠️ Title-only evaluation for ${titleOnlyCourses.length} Home course(s) (${names}): ` +
        `no syllabus text was extracted, so scores rely solely on course titles and may be inaccurate. ` +
        `We strongly recommend pasting or uploading the official syllabus in Step 3 → "Add / Edit Home Syllabi" and re-running.`;
      adviceBox.classList.remove("hidden");
    } else {
      adviceBox.classList.add("hidden");
    }
  }

  document.getElementById("trace-log-pre").textContent = (respData.trace_lines || []).join("\n");

  if (respData.mobility_geojson) {
    renderMobilityFlow(respData.mobility_geojson);
  }

  filterAndRenderCards();
  sec5.scrollIntoView({ behavior: "smooth" });
}

const TOPIC_DETAIL_RE =
  /(?:course\s+content|topics?\s*(?:covered|include)|learning\s+outcomes|upon\s+completion|knowledge:|skills:|obiettivi\s+formativi|programma|contenuti|conte[uú]dos|modules?:|(?:^|\s)1[\.\)]\s)/i;

function isThinOverviewSyllabus(text, sourceUrl) {
  const clean = (text || "").trim();
  if (!clean) return true;
  if ((sourceUrl || "").toLowerCase().includes("/courseware/") && clean.length < 650) {
    return true;
  }
  const sepCount = (clean.match(/[,;\n]/g) || []).length;
  const hasStructuredList = TOPIC_DETAIL_RE.test(clean) && (sepCount >= 3 || clean.length >= 260);
  return clean.length < 450 && !hasStructuredList;
}

function filterAndRenderCards() {
  if (!state.lastCorrelationResponse) return;
  const rep = state.lastCorrelationResponse.report;
  const q = document.getElementById("filter-results-name").value.trim().toLowerCase();
  const minSim = parseInt(document.getElementById("filter-results-sim").value || "0", 10);
  const greenThresh = parseFloat(document.getElementById("cfg-green-thresh").value || "75");

  const grid = document.getElementById("results-cards-grid");
  grid.innerHTML = "";

  const filtered = (rep.results || []).filter((r) => {
    if (q && !r.home_course.course_name.toLowerCase().includes(q)) return false;
    const bestPct = r.top_matches && r.top_matches.length ? r.top_matches[0].similarity_percentage : 0;
    return bestPct >= minSim;
  });

  if (!filtered.length) {
    grid.innerHTML = `<p class="muted">No courses match the active filter.</p>`;
    return;
  }

  for (const res of filtered) {
    const hc = res.home_course;
    const hasSyl = (hc.learning_outcomes || "").trim().length >= 20;
    const best = res.has_valid_match && res.top_matches.length ? res.top_matches[0] : null;
    const icon = best ? (best.similarity_percentage >= greenThresh && hasSyl ? "🟢" : "🟡") : "🔴";

    const homeLink = hc.source_url
      ? `<a class="host-link" href="${esc(hc.source_url)}" target="_blank">🔗 Home Syllabus</a>`
      : "";
    const codePill = hc.course_code ? `<span class="pill-muted">${esc(hc.course_code)}</span>` : "";
    const titleWarn = hasSyl ? "" : `<span class="pill-warn">⚠️ Title-only</span>`;
    const titleOnlyTip = hasSyl
      ? ""
      : `<div class="warn-banner" style="margin-bottom:8px">⚠️ <strong>No Home syllabus extracted (Title-only):</strong> score is based only on the course title. Strongly recommended: paste the real syllabus in <em>Step 3 → Add / Edit Home Syllabi</em> and re-run.</div>`;

    let bodyHtml = "";
    if (!best) {
      bodyHtml = `${titleOnlyTip}<div class="warn-banner">${esc(res.diagnostic_note || "No matching host courses found.")}</div>`;
    } else {
      bodyHtml = titleOnlyTip + res.top_matches
        .map((cand, idx) => {
          const rank = idx + 1;
          const subCls = rank === 1 ? "match-subcard match-subcard-best" : "match-subcard";
          const ectsDiff = cand.ects_difference >= 0 ? `+${cand.ects_difference}` : `${cand.ects_difference}`;
          const bundlePill =
            cand.match_type !== "single"
              ? `<span class="pill-bundle">${cand.host_courses.length}x Bundle</span>`
              : "";

          const hostsHtml = cand.host_courses
            .map((h, hIdx) => {
              const rowCls = hIdx === 0 ? "host-item first" : "host-item";
              const isSearch = (h.source_url || "").includes("google.com/search");
              const unverified = ["catalog_summary", "checked_summary_only", "unverified_summary"].includes(
                h.syllabus_source || ""
              );
              const thinOverview =
                !unverified &&
                h.syllabus_source !== "manual_input" &&
                isThinOverviewSyllabus(h.learning_outcomes || "", h.source_url || "");
              const linkLbl = isSearch ? "🔍 Search" : "🔗 Syllabus";
              const warn = unverified
                ? ` <span class="pill-warn">⚠️ summary</span>`
                : thinOverview
                ? ` <span class="pill-warn">⚠️ brief overview</span>`
                : "";
              const linkEl = h.source_url
                ? `<a class="host-link" href="${esc(h.source_url)}" target="_blank">${linkLbl}</a>`
                : "";
              return `<div class="${rowCls}"><div><strong>${esc(h.course_name)}</strong> (${h.ects} ECTS)${warn}</div>${linkEl}</div>`;
            })
            .join("");

          let llmNoteHtml = "";
          if (rank === 1 && cand.llm_equivalence_score !== null && cand.llm_equivalence_score !== undefined) {
            const note = compactLlmNote(cand.rationale);
            if (note) {
              const llmPct = Math.round(cand.llm_equivalence_score * 1000) / 10;
              llmNoteHtml = `
                <details class="llm-note-details">
                  <summary class="llm-note-summary">💡 Why chosen (LLM ${llmPct}%)</summary>
                  <div class="llm-note-body">${esc(note)}</div>
                </details>`;
            }
          }

          return `
            <div class="${subCls}">
              <div class="match-subcard-top">
                <span class="match-rank-score">#${rank} · ${cand.similarity_percentage}%</span>
                <span class="match-meta-pills">
                  <span class="pill-ects">${cand.total_host_ects} ECTS (${ectsDiff})</span>
                  ${bundlePill}
                </span>
              </div>
              ${hostsHtml}
              ${llmNoteHtml}
            </div>`;
        })
        .join("");
    }

    const card = document.createElement("div");
    card.className = "home-result-card";
    card.innerHTML = `
      <div class="home-header">
        <div class="home-title">${icon} ${esc(hc.course_name)}</div>
        <div class="home-meta">
          <span class="pill-ects">🏛️ ${hc.ects} ECTS</span>
          ${codePill}
          ${homeLink}
          ${titleWarn}
        </div>
      </div>
      ${bodyHtml}
    `;
    grid.appendChild(card);
  }
}

// ---------------------------------------------------------------------------
// Event Wiring
// ---------------------------------------------------------------------------

function wireEvents() {
  document.getElementById("btn-toggle-settings").addEventListener("click", () => {
    document.getElementById("settings-drawer").classList.toggle("hidden");
  });

  document.getElementById("cfg-provider").addEventListener("change", syncProviderFields);

  document.getElementById("btn-load-test").addEventListener("click", async () => {
    try {
      const res = await fetch("/api/study-plan/load-test", { method: "POST" });
      if (!res.ok) throw new Error((await res.json()).detail || "Failed loading test PDF");
      const data = await res.json();
      state.homeCourses = data.courses || [];
      document.getElementById("plan-source-badge").textContent = `✅ ${data.pdf_source_name} (${state.homeCourses.length} courses)`;
      document.getElementById("plan-source-badge").classList.remove("hidden");
      if (!document.getElementById("home-uni-input").value.trim()) {
        document.getElementById("home-uni-input").value = data.home_university_default || "";
        document.getElementById("home-domain-input").value = "unict.it";
        state.selectedHomeCoords = [15.0866, 37.5038];
      }
      document.getElementById("home-field-input").value = data.inferred_field || "";
      document.getElementById("host-field-input").value = data.inferred_field || "";
      renderHomeCourses();
      renderUniversityLayer();
    } catch (err) {
      alert(`Error: ${err.message}`);
    }
  });

  document.getElementById("btn-upload-pdf").addEventListener("click", async () => {
    const inp = document.getElementById("pdf-upload-input");
    if (!inp.files || !inp.files[0]) {
      alert("Select a PDF file first.");
      return;
    }
    const cfg = readAIConfig();
    const fd = new FormData();
    fd.append("file", inp.files[0]);
    fd.append("provider", cfg.provider);
    fd.append("api_key", cfg.api_key);
    fd.append("chat_model", cfg.chat_model);
    fd.append("ollama_base_url", cfg.ollama_base_url);

    try {
      const res = await fetch("/api/study-plan/upload", { method: "POST", body: fd });
      if (!res.ok) throw new Error((await res.json()).detail || "PDF upload failed");
      const data = await res.json();
      state.homeCourses = data.courses || [];
      document.getElementById("plan-source-badge").textContent = `✅ ${data.pdf_source_name} (${state.homeCourses.length} courses)`;
      document.getElementById("plan-source-badge").classList.remove("hidden");
      document.getElementById("home-field-input").value = data.inferred_field || "";
      document.getElementById("host-field-input").value = data.inferred_field || "";
      renderHomeCourses();
      await hydrateHomeFromCache();
    } catch (err) {
      alert(`Upload Error: ${err.message}`);
    }
  });

  document.getElementById("btn-quick-add-home").addEventListener("click", () => {
    const title = document.getElementById("quick-home-title").value.trim();
    const ects = parseInt(document.getElementById("quick-home-ects").value || "6", 10);
    const syl = document.getElementById("quick-home-syl").value.trim();
    if (title.length < 2) return alert("Enter a course title (min 2 chars).");
    state.homeCourses.push({
      course_name: title,
      ects,
      learning_outcomes: syl,
      syllabus_source: syl.length >= 20 ? "manual_input" : "not_found",
      selected: getSelectedHomeCourses().length < getMaxSelectableCourses(),
    });
    document.getElementById("quick-home-title").value = "";
    document.getElementById("quick-home-syl").value = "";
    document.getElementById("plan-source-badge").textContent = `✅ Manual Plan (${state.homeCourses.length} courses)`;
    document.getElementById("plan-source-badge").classList.remove("hidden");
    const inferred = inferFieldLocal(state.homeCourses);
    if (!document.getElementById("home-field-input").value) document.getElementById("home-field-input").value = inferred;
    if (!document.getElementById("host-field-input").value) document.getElementById("host-field-input").value = inferred;
    renderHomeCourses();
  });

  document.getElementById("btn-select-all").addEventListener("click", () => {
    const maxSel = getMaxSelectableCourses();
    state.homeCourses.forEach((c, idx) => (c.selected = idx < maxSel));
    renderHomeCourses();
  });
  document.getElementById("btn-deselect-all").addEventListener("click", () => {
    state.homeCourses.forEach((c) => (c.selected = false));
    renderHomeCourses();
  });
  document.getElementById("btn-reset-plan").addEventListener("click", () => {
    state.homeCourses = [];
    document.getElementById("plan-source-badge").classList.add("hidden");
    renderHomeCourses();
  });

  // Geocode / Map search
  document.getElementById("btn-map-search").addEventListener("click", async () => {
    const q = document.getElementById("map-search-input").value.trim();
    if (q.length < 2) return;
    const box = document.getElementById("geocode-results");
    box.innerHTML = "<span class='muted small'>Searching geospatial services...</span>";
    box.classList.remove("hidden");
    try {
      const res = await fetch(`/api/geo/geocode?q=${encodeURIComponent(q)}`);
      const data = await res.json();
      box.innerHTML = "";
      if (!data.results || !data.results.length) {
        box.innerHTML = "<span class='muted small'>No matching location found.</span>";
        return;
      }
      for (const item of data.results) {
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = "geocode-chip";
        const tag = item.source === "local_geojson" ? "📍 GeoJSON" : "🌐 Nominatim";
        chip.textContent = `${tag}: ${item.display_name}`;
        chip.addEventListener("click", async () => {
          state.map.setView([item.lat, item.lon], 10);
          const tempMarker = L.circleMarker([item.lat, item.lon], {
            radius: 10,
            fillColor: "#f59e0b",
            color: "#fff",
            weight: 2,
            fillOpacity: 0.95,
          }).addTo(state.map);
          tempMarker
            .bindPopup(
              `<strong>${esc(item.university_name)}</strong><br/>${esc(item.city)} ${esc(item.country)}<br/>` +
                `<div class="popup-actions">` +
                `<button class="popup-btn popup-btn-host" onclick="window.selectMapUniversity('host', '${esc(item.university_name)}', '${esc(item.official_domain)}', ${item.lon}, ${item.lat})">🌍 Select as Host</button>` +
                `<button class="popup-btn popup-btn-home" onclick="window.selectMapUniversity('home', '${esc(item.university_name)}', '${esc(item.official_domain)}', ${item.lon}, ${item.lat})">🏛️ Select as Home</button>` +
                `</div>`
            )
            .openPopup();
          window.selectMapUniversity("host", item.university_name, item.official_domain, item.lon, item.lat);
          box.classList.add("hidden");
          if (item.source === "nominatim_osm") {
            await fetch("/api/geo/universities", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                university_name: item.university_name,
                city: item.city,
                country: item.country,
                official_domain: item.official_domain,
                lat: item.lat,
                lon: item.lon,
              }),
            });
            state.universitiesFC = await fetch("/api/geo/universities.geojson").then((r) => r.json());
            renderUniversityLayer();
          }
        });
        box.appendChild(chip);
      }
    } catch (err) {
      box.innerHTML = `<span class="muted small">Geocoding error: ${esc(err.message)}</span>`;
    }
  });

  document.getElementById("map-search-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      document.getElementById("btn-map-search").click();
    }
  });
  document.getElementById("filter-cached-only").addEventListener("change", renderUniversityLayer);
  document.getElementById("filter-country").addEventListener("change", renderUniversityLayer);
  document.getElementById("btn-fit-europe").addEventListener("click", () => {
    document.getElementById("geocode-results").classList.add("hidden");
    state.map.setView([47.2, 10.5], 4);
  });

  let homeHydrateTimer = null;
  document.getElementById("home-uni-input").addEventListener("input", () => {
    updateHomeStatus();
    renderUniversityLayer();
    clearTimeout(homeHydrateTimer);
    homeHydrateTimer = setTimeout(hydrateHomeFromCache, 250);
  });
  document.getElementById("host-uni-input").addEventListener("input", () => {
    updateHostStatus();
    renderUniversityLayer();
  });
  document.getElementById("host-field-input").addEventListener("input", updateHostStatus);

  // Manual Home Syllabus save + file read
  document.getElementById("manual-home-select").addEventListener("change", syncManualHomeFields);
  document.getElementById("manual-home-file").addEventListener("change", async (e) => {
    const f = e.target.files[0];
    if (!f) return;
    const fd = new FormData();
    fd.append("file", f);
    const res = await fetch("/api/syllabus/extract-text", { method: "POST", body: fd });
    const data = await res.json();
    document.getElementById("manual-home-text").value = data.text || "";
  });
  document.getElementById("btn-save-manual-home").addEventListener("click", () => {
    const sel = getSelectedHomeCourses();
    const idx = parseInt(document.getElementById("manual-home-select").value || "0", 10);
    const c = sel[idx];
    if (!c) return;
    const txt = document.getElementById("manual-home-text").value.trim();
    if (txt.length < 20) return alert("Provide at least 20 characters.");
    c.learning_outcomes = txt;
    c.source_url = document.getElementById("manual-home-url").value.trim() || c.source_url;
    c.syllabus_source = "manual_input";
    document.getElementById("manual-home-feedback").textContent = "Saved!";
    updateHomeStatus();
  });

  // Manual Host Tabs + Add / Edit
  document.getElementById("tab-host-add").addEventListener("click", () => {
    document.getElementById("tab-host-add").classList.add("active");
    document.getElementById("tab-host-edit").classList.remove("active");
    document.getElementById("pane-host-add").classList.remove("hidden");
    document.getElementById("pane-host-edit").classList.add("hidden");
  });
  document.getElementById("tab-host-edit").addEventListener("click", () => {
    document.getElementById("tab-host-edit").classList.add("active");
    document.getElementById("tab-host-add").classList.remove("active");
    document.getElementById("pane-host-edit").classList.remove("hidden");
    document.getElementById("pane-host-add").classList.add("hidden");
  });

  document.getElementById("manual-host-file").addEventListener("change", async (e) => {
    const f = e.target.files[0];
    if (!f) return;
    const fd = new FormData();
    fd.append("file", f);
    const res = await fetch("/api/syllabus/extract-text", { method: "POST", body: fd });
    const data = await res.json();
    document.getElementById("manual-host-text").value = data.text || "";
  });
  document.getElementById("manual-host-edit-file").addEventListener("change", async (e) => {
    const f = e.target.files[0];
    if (!f) return;
    const fd = new FormData();
    fd.append("file", f);
    const res = await fetch("/api/syllabus/extract-text", { method: "POST", body: fd });
    const data = await res.json();
    document.getElementById("manual-host-edit-text").value = data.text || "";
  });

  document.getElementById("manual-host-edit-select").addEventListener("change", (e) => {
    if (!e.target.value) return;
    const hc = JSON.parse(e.target.value);
    document.getElementById("manual-host-edit-url").value = hc.source_url || "";
    document.getElementById("manual-host-edit-text").value = hc.learning_outcomes || "";
  });

  async function saveManualHostCourse(title, ects, url, text, persistToCatalog, feedbackId) {
    const uni = document.getElementById("host-uni-input").value.trim() || "Manual Host University";
    const dom = document.getElementById("host-domain-input").value.trim();
    const field = document.getElementById("host-field-input").value.trim() || "Computer Science / Informatics";
    const courseObj = {
      course_name: title,
      ects,
      learning_outcomes: text,
      source_url: url,
      university: uni,
      status: "success",
      syllabus_source: "manual_input",
    };
    state.manualHostCourses = state.manualHostCourses.filter(
      (m) => !(m.course_name.toLowerCase() === title.toLowerCase() && m.university.toLowerCase() === uni.toLowerCase())
    );
    state.manualHostCourses.push(courseObj);

    if (persistToCatalog && document.getElementById("host-uni-input").value.trim()) {
      await fetch("/api/catalogs/manual-course", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          university_name: uni,
          official_domain: dom,
          study_field: field,
          course: courseObj,
          persist_to_catalog: true,
        }),
      });
      const [catRes, uniRes] = await Promise.all([
        fetch("/api/catalogs").then((r) => r.json()),
        fetch("/api/geo/universities.geojson").then((r) => r.json()),
      ]);
      state.catalogs = catRes.catalogs || [];
      state.universitiesFC = uniRes;
      renderUniversityLayer();
    }
    document.getElementById(feedbackId).textContent = `Saved '${title}'!`;
    updateHostStatus();
  }

  document.getElementById("btn-add-manual-host").addEventListener("click", async () => {
    const title = document.getElementById("manual-host-title").value.trim();
    const ects = parseInt(document.getElementById("manual-host-ects").value || "6", 10);
    const url = document.getElementById("manual-host-url").value.trim();
    const txt = document.getElementById("manual-host-text").value.trim();
    const persist = document.getElementById("manual-host-save-cat").checked;
    if (title.length < 2) return alert("Enter a Host course title.");
    if (txt.length < 20) return alert("Provide at least 20 characters of syllabus text.");
    await saveManualHostCourse(title, ects, url, txt, persist, "manual-host-feedback");
  });

  document.getElementById("btn-update-manual-host").addEventListener("click", async () => {
    const raw = document.getElementById("manual-host-edit-select").value;
    if (!raw) return;
    const orig = JSON.parse(raw);
    const url = document.getElementById("manual-host-edit-url").value.trim();
    const txt = document.getElementById("manual-host-edit-text").value.trim();
    if (txt.length < 20) return alert("Provide at least 20 characters of syllabus text.");
    await saveManualHostCourse(orig.course_name, orig.ects, url, txt, true, "manual-host-edit-feedback");
  });

  // Run Pipeline
  document.getElementById("btn-run-pipeline").addEventListener("click", async () => {
    const sel = getSelectedHomeCourses();
    const hostUni = document.getElementById("host-uni-input").value.trim();
    if (!sel.length) return alert("Select at least one Home course.");
    if (!hostUni) return alert("Select a Host university from the map or enter its name.");

    const progBox = document.getElementById("run-progress-box");
    const errBox = document.getElementById("run-error-box");
    const runBtn = document.getElementById("btn-run-pipeline");
    errBox.classList.add("hidden");
    progBox.classList.remove("hidden");
    runBtn.disabled = true;

    try {
      const payload = {
        config: readAIConfig(),
        home_courses: sel,
        home_university: document.getElementById("home-uni-input").value.trim(),
        home_study_field: document.getElementById("home-field-input").value.trim(),
        home_domain_override: document.getElementById("home-domain-input").value.trim(),
        enrich_home_live: document.getElementById("chk-enrich-home").checked,
        force_refresh_home: document.getElementById("chk-refresh-home").checked,
        target_university: hostUni,
        study_field: document.getElementById("host-field-input").value.trim(),
        target_domain_override: document.getElementById("host-domain-input").value.trim(),
        force_refresh_catalog: document.getElementById("chk-refresh-catalog").checked,
        manual_host_courses: state.manualHostCourses,
        manual_host_only: document.getElementById("chk-manual-host-only").checked,
        home_coords: state.selectedHomeCoords,
        host_coords: state.selectedHostCoords,
      };

      const res = await fetch("/api/correlate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) {
        const msg = Array.isArray(data.detail)
          ? data.detail.map((d) => `${(d.loc || []).slice(-1)[0] || "field"}: ${d.msg}`).join("; ")
          : (typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail || "Correlation failed"));
        throw new Error(msg);
      }

      if (Array.isArray(data.evaluated_home_courses)) {
        const byName = new Map(
          data.evaluated_home_courses.map((hc) => [String(hc.course_name || "").toLowerCase().trim(), hc])
        );
        state.homeCourses = state.homeCourses.map((hc) => {
          const updated = byName.get(String(hc.course_name || "").toLowerCase().trim());
          if (updated && (updated.learning_outcomes || "").trim().length >= 20) {
            return { ...hc, ...updated, selected: hc.selected };
          }
          return hc;
        });
        renderHomeCourses();
      }

      renderResults(data);

      // Refresh map layers so newly cached university appears green immediately
      const [catRes, uniRes] = await Promise.all([
        fetch("/api/catalogs").then((r) => r.json()),
        fetch("/api/geo/universities.geojson").then((r) => r.json()),
      ]);
      state.catalogs = catRes.catalogs || [];
      state.universitiesFC = uniRes;
      renderUniversityLayer();
      updateHostStatus();
    } catch (err) {
      errBox.textContent = `❌ ${err.message}`;
      errBox.classList.remove("hidden");
    } finally {
      progBox.classList.add("hidden");
      runBtn.disabled = false;
    }
  });

  // Filters & Exports
  document.getElementById("filter-results-name").addEventListener("input", filterAndRenderCards);
  document.getElementById("filter-results-sim").addEventListener("input", (e) => {
    document.getElementById("lbl-min-sim").textContent = `${e.target.value}%`;
    filterAndRenderCards();
  });

  document.getElementById("btn-export-pdf").addEventListener("click", async () => {
    if (!state.lastCorrelationResponse) return;
    const res = await fetch("/api/export/pdf", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        report: state.lastCorrelationResponse.report,
        student_name: document.getElementById("export-student-name").value.trim() || "Student Candidate",
        sending_institution: document.getElementById("home-uni-input").value.trim() || "Home University",
        academic_year: document.getElementById("export-academic-year").value.trim() || "2025/2026",
      }),
    });
    const blob = await res.blob();
    triggerDownload(blob, "Learning_Agreement.pdf");
  });

  document.getElementById("btn-export-csv").addEventListener("click", () => {
    if (!state.lastCorrelationResponse) return;
    const rows = [["Home Course", "Home ECTS", "Host Course(s)", "Host ECTS", "ECTS Delta", "Similarity (%)"]];
    for (const r of state.lastCorrelationResponse.report.results) {
      const hc = r.home_course;
      const top = r.has_valid_match && r.top_matches.length ? r.top_matches[0] : null;
      rows.push([
        `"${hc.course_name.replace(/"/g, '""')}"`,
        hc.ects,
        top ? `"${top.host_courses.map((c) => c.course_name).join(" + ").replace(/"/g, '""')}"` : "UNMATCHED",
        top ? top.total_host_ects : 0,
        top ? top.ects_difference : -hc.ects,
        top ? top.similarity_percentage : 0,
      ]);
    }
    triggerDownload(new Blob([rows.map((r) => r.join(",")).join("\n")], { type: "text/csv" }), "Learning_Agreement.csv");
  });

  document.getElementById("btn-export-geojson").addEventListener("click", () => {
    if (!state.lastCorrelationResponse || !state.lastCorrelationResponse.mobility_geojson) return;
    const txt = JSON.stringify(state.lastCorrelationResponse.mobility_geojson, null, 2);
    triggerDownload(new Blob([txt], { type: "application/geo+json" }), "erasmus_mobility_corridor.geojson");
  });

  document.getElementById("btn-export-json").addEventListener("click", () => {
    if (!state.lastCorrelationResponse) return;
    const txt = JSON.stringify(state.lastCorrelationResponse.report, null, 2);
    triggerDownload(new Blob([txt], { type: "application/json" }), "erasmus_correlation_report.json");
  });
}

function triggerDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

window.addEventListener("DOMContentLoaded", async () => {
  initMap();
  wireEvents();
  await loadInitialData();
});
