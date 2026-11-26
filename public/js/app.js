/**
 * FireGuard — Product-Grade Application Logic
 * Single-Location Auto-Evacuation · Any-Uttarakhand Geocoding · Live Satellite Risk
 */

const PRESETS = {
  cool_wet: { temp: 18, humidity: 82, wind: 10, rain: 25 },
  normal:   { temp: 26, humidity: 55, wind: 15, rain:  2 },
  dry_hot:  { temp: 37, humidity: 22, wind: 26, rain:  0 },
  extreme:  { temp: 42, humidity: 12, wind: 40, rain:  0 }
};

const FALLBACK_TILES = {
  voyager: "https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png",
  dark:    "https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png",
  light:   "https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
};

const appState = {
  map: null,
  activeMode: "routing",
  basemaps: { ...FALLBACK_TILES },
  currentTileLayer: null,
  fireLayer: null,
  roadNetworkLayer: null,
  routeShortestLayer: null,
  routeSafestLayer: null,
  routeMarkersLayer: null,
  shelterLayer: null,
  networkData: null,
  blockedEdges: new Set(),
  lastAutoPayload: { query: "Rishikesh" },
  lastAutoResponse: null,
  selectedTargetOverride: null,
  riskDebounceTimer: null
};

document.addEventListener("DOMContentLoaded", async () => {
  registerServiceWorker();
  await loadClientConfig();
  initMap();
  initThemeSwitcher();
  initMobilePanel();
  initPanelModes();
  initLayerToggles();
  initRoutingControls();
  initMLSliders();
  initTestModal();

  await Promise.all([loadHotspots(), loadNetwork()]);
  applyUrlParams();
  await calculateAutoEvacuation();
  evaluateRisk();
  fetchTestResults();
});

function registerServiceWorker() {
  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("/sw.js").catch(() => {});
  }
}

async function loadClientConfig() {
  try {
    const res = await fetch("/api/config/client");
    if (res.ok) {
      const data = await res.json();
      if (data.basemaps) appState.basemaps = data.basemaps;
    }
  } catch {
    // Fallback OpenStreetMap tiles already set
  }
}

/* ── Toast Helper ────────────────────────────────── */
function showToast(message) {
  const container = document.getElementById("toastContainer");
  const el = document.createElement("div");
  el.className = "toast";
  el.textContent = message;
  container.appendChild(el);
  setTimeout(() => el.remove(), 3000);
}

/* ── Map Setup ───────────────────────────────────── */
function initMap() {
  const center = [30.15, 78.90];
  appState.map = L.map("map", { center, zoom: 8, zoomControl: false });
  L.control.zoom({ position: "topright" }).addTo(appState.map);

  appState.currentTileLayer = L.tileLayer(appState.basemaps.voyager, {
    attribution: "&copy; CARTO &copy; OpenStreetMap",
    maxZoom: 19
  }).addTo(appState.map);

  appState.roadNetworkLayer   = L.layerGroup().addTo(appState.map);
  appState.fireLayer          = L.layerGroup().addTo(appState.map);
  appState.routeShortestLayer = L.layerGroup().addTo(appState.map);
  appState.routeSafestLayer   = L.layerGroup().addTo(appState.map);
  appState.routeMarkersLayer  = L.layerGroup().addTo(appState.map);
  appState.shelterLayer       = L.layerGroup().addTo(appState.map);

  document.getElementById("recenterBtn").addEventListener("click", () => {
    appState.map.setView(center, 8, { animate: true });
  });

  // Click anywhere on Uttarakhand map:
  // - In Evacuation mode: set your location & auto-compute safest shelter + path
  // - In Risk Model mode: inspect live weather & fire risk
  appState.map.on("click", e => {
    const { lat, lng } = e.latlng;
    if (appState.activeMode === "routing") {
      document.getElementById("userLocationInput").value = `${lat.toFixed(4)}, ${lng.toFixed(4)}`;
      appState.selectedTargetOverride = null;
      calculateAutoEvacuation({ lat, lon: lng });
    } else {
      inspectLocationRisk(lat, lng);
    }
  });
}

function initThemeSwitcher() {
  const btns = document.querySelectorAll("#mapThemeSwitch .segment-btn");
  btns.forEach(btn => {
    btn.addEventListener("click", () => {
      btns.forEach(b => b.classList.remove("active"));
      btn.classList.add("active");

      const theme = btn.dataset.theme || "voyager";
      document.body.dataset.theme = theme === "dark" ? "dark" : "light";

      const url = appState.basemaps[theme] || appState.basemaps.voyager;
      if (appState.currentTileLayer) appState.map.removeLayer(appState.currentTileLayer);
      appState.currentTileLayer = L.tileLayer(url, { maxZoom: 19 }).addTo(appState.map);
    });
  });
}

function initMobilePanel() {
  const panel = document.getElementById("floatingPanel");
  const btn = document.getElementById("panelCollapseBtn");
  btn.addEventListener("click", () => {
    const collapsed = panel.classList.toggle("collapsed");
    btn.setAttribute("aria-expanded", String(!collapsed));
  });
}

function initPanelModes() {
  const tabs = document.querySelectorAll(".mode-tab");
  tabs.forEach(tab => {
    tab.addEventListener("click", () => switchPanelMode(tab.dataset.mode));
  });
}

function switchPanelMode(mode) {
  appState.activeMode = mode;
  document.querySelectorAll(".mode-tab").forEach(t => {
    const active = t.dataset.mode === mode;
    t.classList.toggle("active", active);
    t.setAttribute("aria-selected", String(active));
  });
  document.getElementById("modeRouting").classList.toggle("active", mode === "routing");
  document.getElementById("modePredict").classList.toggle("active", mode === "predict");
}

function initLayerToggles() {
  const layerMap = {
    fires: () => appState.fireLayer,
    roads: () => appState.roadNetworkLayer,
    shelters: () => appState.shelterLayer
  };
  document.querySelectorAll(".layer-chip").forEach(chip => {
    chip.addEventListener("click", () => {
      const layer = layerMap[chip.dataset.layer]?.();
      if (!layer) return;
      const active = chip.classList.toggle("active");
      if (active) appState.map.addLayer(layer);
      else appState.map.removeLayer(layer);
    });
  });
}

/* ── NASA FIRMS Hotspots ─────────────────────────── */
async function loadHotspots() {
  const days = document.getElementById("hotspotDaysSelect").value || 5;
  const label = document.getElementById("activeFiresCountText");
  label.textContent = "Syncing satellite feed...";

  try {
    const res = await fetch(`/api/hotspots?days=${encodeURIComponent(days)}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();

    if (data.status === "success") {
      const modeTag = data.live ? "Live" : "Cached";
      label.textContent = `${data.count.toLocaleString()} Active Fires (${modeTag})`;

      appState.fireLayer.clearLayers();
      data.hotspots.forEach(h => {
        const radius = Math.min(14, Math.max(4, Math.sqrt(h.frp || 1) * 2.2));
        const marker = L.circleMarker([h.lat, h.lon], {
          radius,
          fillColor: "#ef4444",
          color: "#b91c1c",
          weight: 1,
          opacity: 0.9,
          fillOpacity: h.confidence === "High" ? 0.85 : 0.6
        });
        marker.bindPopup(`
          <div style="font-size:12px;font-family:sans-serif;">
            <strong style="color:#b91c1c;">VIIRS Fire Hotspot</strong><br>
            <strong>FRP:</strong> ${Number(h.frp).toFixed(2)} MW<br>
            <strong>Brightness:</strong> ${Number(h.brightness).toFixed(1)} K<br>
            <strong>Confidence:</strong> ${h.confidence}<br>
            <strong>Detected:</strong> ${h.date || "Recent"}
          </div>
        `);
        appState.fireLayer.addLayer(marker);
      });
    }
  } catch (err) {
    console.error("Hotspots fetch error:", err);
    label.textContent = "Satellite feed unavailable";
    showToast("Could not refresh NASA FIRMS hotspots.");
  }
}

/* ── Road Network & Shelters ─────────────────────── */
async function loadNetwork() {
  try {
    const useLive = document.getElementById("liveHotspotWeightToggle").checked;
    const res = await fetch(`/api/network?live=${useLive}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    appState.networkData = data;

    populateLocationSuggestions(data.nodes || []);
    renderRoadNetworkLayer(data);
    renderShelterMarkers(data.shelters || []);
    document.getElementById("activeSheltersCountText").textContent = `${(data.shelters || []).length} Safe Shelters`;
  } catch (err) {
    console.error("Network fetch error:", err);
    showToast("Failed to load road network.");
  }
}

function populateLocationSuggestions(nodes) {
  const datalist = document.getElementById("ukLocationSuggestions");
  const sorted = [...nodes].sort((a, b) => a.name.localeCompare(b.name));
  datalist.innerHTML = sorted.map(n => `<option value="${n.name}">`).join("");
}

function renderRoadNetworkLayer(data) {
  appState.roadNetworkLayer.clearLayers();
  const nodesById = Object.fromEntries((data.nodes || []).map(n => [n.id, n]));
  const dynamicHazards = data.dynamic_hazards || {};

  (data.edges || []).forEach(edge => {
    const u = nodesById[edge.u];
    const v = nodesById[edge.v];
    if (!u || !v) return;

    const isBlocked = appState.blockedEdges.has(edge.id);
    const hazard = dynamicHazards[edge.id] ?? edge.base_hazard ?? 0.1;

    let color = "#94a3b8";
    if (isBlocked) color = "#ef4444";
    else if (hazard >= 0.65) color = "#f97316";
    else if (hazard >= 0.30) color = "#eab308";

    const line = L.polyline([[u.lat, u.lon], [v.lat, v.lon]], {
      color,
      weight: isBlocked ? 3.5 : 2.2,
      opacity: isBlocked ? 0.9 : 0.45,
      dashArray: isBlocked ? "4, 6" : null
    });

    line.bindTooltip(
      `${edge.road_name} · ${edge.distance_km} km · Hazard ${(hazard * 100).toFixed(0)}%${isBlocked ? " [BLOCKED]" : " (Click to block)"}`
    );

    line.on("click", e => {
      L.DomEvent.stopPropagation(e);
      toggleBlockedEdge(edge.id, edge.road_name);
    });

    appState.roadNetworkLayer.addLayer(line);
  });
}

function renderShelterMarkers(shelters) {
  appState.shelterLayer.clearLayers();
  shelters.forEach(s => {
    const marker = L.circleMarker([s.lat, s.lon], {
      radius: 7,
      fillColor: "#0284c7",
      color: "#0369a1",
      weight: 2,
      fillOpacity: 0.9
    });
    marker.bindPopup(`
      <div style="font-size:12px;font-family:sans-serif;">
        <strong style="color:#0284c7;">${s.name}</strong><br>
        <strong>Type:</strong> ${s.type}<br>
        <strong>Capacity:</strong> ${s.capacity.toLocaleString()} persons
      </div>
    `);
    appState.shelterLayer.addLayer(marker);
  });
}

/* ── Single-Location Auto-Evacuation Controls ────── */
function initRoutingControls() {
  const input = document.getElementById("userLocationInput");

  document.getElementById("calculateRouteBtn").addEventListener("click", () => {
    appState.selectedTargetOverride = null;
    calculateAutoEvacuation({ query: input.value.trim() });
  });

  document.getElementById("retryRouteBtn").addEventListener("click", () => {
    calculateAutoEvacuation(appState.lastAutoPayload);
  });

  input.addEventListener("keydown", e => {
    if (e.key === "Enter") {
      e.preventDefault();
      appState.selectedTargetOverride = null;
      calculateAutoEvacuation({ query: input.value.trim() });
    }
  });

  input.addEventListener("change", () => {
    const val = input.value.trim();
    if (appState.networkData?.nodes.some(n => n.name.toLowerCase() === val.toLowerCase())) {
      appState.selectedTargetOverride = null;
      calculateAutoEvacuation({ query: val });
    }
  });

  document.getElementById("liveHotspotWeightToggle").addEventListener("change", async () => {
    await loadNetwork();
    calculateAutoEvacuation(appState.lastAutoPayload);
  });

  document.getElementById("hotspotDaysSelect").addEventListener("change", async () => {
    await loadHotspots();
    await loadNetwork();
    calculateAutoEvacuation(appState.lastAutoPayload);
  });

  document.getElementById("clearBlockedBtn").addEventListener("click", () => {
    appState.blockedEdges.clear();
    renderBlockedChips();
    if (appState.networkData) renderRoadNetworkLayer(appState.networkData);
    calculateAutoEvacuation(appState.lastAutoPayload);
  });

  document.getElementById("locateEvacuateBtn").addEventListener("click", locateWithGPS);
  document.getElementById("shareRouteBtn").addEventListener("click", shareRouteLink);
  document.getElementById("copySmsBtn").addEventListener("click", copySmsPlan);
}

function toggleBlockedEdge(edgeId, roadName) {
  if (appState.blockedEdges.has(edgeId)) {
    appState.blockedEdges.delete(edgeId);
    showToast(`Reopened: ${roadName || edgeId}`);
  } else {
    appState.blockedEdges.add(edgeId);
    showToast(`Blocked: ${roadName || edgeId}`);
  }
  renderBlockedChips();
  if (appState.networkData) renderRoadNetworkLayer(appState.networkData);
  calculateAutoEvacuation(appState.lastAutoPayload);
}

function renderBlockedChips() {
  const container = document.getElementById("blockedEdgesList");
  const clearBtn = document.getElementById("clearBlockedBtn");
  const edgesById = Object.fromEntries((appState.networkData?.edges || []).map(e => [e.id, e]));

  clearBtn.style.display = appState.blockedEdges.size > 0 ? "inline-block" : "none";
  container.innerHTML = Array.from(appState.blockedEdges).map(id => {
    const label = edgesById[id]?.road_name || id;
    return `<button type="button" class="blocked-chip" data-edge-id="${id}" title="Click to unblock">${label} &times;</button>`;
  }).join("");

  container.querySelectorAll(".blocked-chip").forEach(chip => {
    chip.addEventListener("click", () => toggleBlockedEdge(chip.dataset.edgeId));
  });
}

function locateWithGPS() {
  const btn = document.getElementById("locateEvacuateBtn");
  if (!("geolocation" in navigator)) {
    showToast("GPS not supported in this browser.");
    return;
  }
  btn.disabled = true;
  navigator.geolocation.getCurrentPosition(
    pos => {
      btn.disabled = false;
      const { latitude, longitude } = pos.coords;
      document.getElementById("userLocationInput").value = `${latitude.toFixed(4)}, ${longitude.toFixed(4)}`;
      appState.selectedTargetOverride = null;
      calculateAutoEvacuation({ lat: latitude, lon: longitude });
    },
    () => {
      btn.disabled = false;
      showToast("GPS permission denied or unavailable.");
    },
    { timeout: 6000 }
  );
}

async function calculateAutoEvacuation(overridePayload = null) {
  const inputVal = document.getElementById("userLocationInput").value.trim();
  const locationPayload = overridePayload || (inputVal ? { query: inputVal } : { query: "Rishikesh" });
  appState.lastAutoPayload = locationPayload;

  const btn = document.getElementById("calculateRouteBtn");
  const errBanner = document.getElementById("routeErrorBanner");
  errBanner.style.display = "none";
  btn.textContent = "Finding safest path...";
  btn.disabled = true;

  try {
    const useLive = document.getElementById("liveHotspotWeightToggle").checked;
    const res = await fetch("/api/evacuate-auto", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        ...locationPayload,
        target_id: appState.selectedTargetOverride,
        blocked_edges: Array.from(appState.blockedEdges),
        use_live_hotspots: useLive
      })
    });
    const data = await res.json();
    if (res.ok && data.success) {
      appState.lastAutoResponse = data;
      renderAutoEvacuation(data);
    } else {
      showRouteError(data.error || data.detail || "No reachable safe shelter found.");
    }
  } catch (err) {
    console.error("Auto evacuation error:", err);
    showRouteError("Unable to reach routing server. Check connection and retry.");
  } finally {
    btn.textContent = "Find Safest Path & Shelter";
    btn.disabled = false;
  }
}

function showRouteError(message) {
  document.getElementById("routeResultsCard").style.display = "none";
  document.getElementById("routeErrorText").textContent = message;
  document.getElementById("routeErrorBanner").style.display = "flex";
  appState.routeShortestLayer.clearLayers();
  appState.routeSafestLayer.clearLayers();
  appState.routeMarkersLayer.clearLayers();
}

function renderAutoEvacuation(payload) {
  const card = document.getElementById("routeResultsCard");
  card.style.display = "block";

  const shelter = payload.selected_shelter;
  const data = payload.route_data;
  const s = data.shortest_route;
  const safe = data.safest_route;
  const comp = data.comparison;

  // Auto-selected destination banner
  document.getElementById("autoDestName").textContent = shelter.name;
  const snapNote = payload.snapped_distance_km > 0.5
    ? `From "${payload.user_location.name}" via ${payload.nearest_hub.name} (+${payload.snapped_distance_km} km to road hub)`
    : `From ${payload.nearest_hub.name}`;
  document.getElementById("autoDestMeta").textContent =
    `${snapNote} · Cap ${shelter.capacity.toLocaleString()}`;

  document.getElementById("shortestDist").textContent = `${s.total_distance_km} km`;
  const shortDestHint = data.shortest_destination_name ? ` · To ${data.shortest_destination_name.split(" ")[0]}` : "";
  document.getElementById("shortestEta").textContent = `~${s.estimated_travel_minutes} min${shortDestHint}`;
  document.getElementById("safestDist").textContent = `${safe.total_distance_km} km`;
  document.getElementById("safestEta").textContent = `~${safe.estimated_travel_minutes} min`;

  const sHaz = document.getElementById("shortestHazard");
  sHaz.textContent = `Hazard: ${s.average_hazard > 0.5 ? "High" : "Low"} (${s.average_hazard})`;
  sHaz.className = `metric-hazard ${s.average_hazard > 0.5 ? "hazard-danger" : "hazard-safe"}`;

  const safeHaz = document.getElementById("safestHazard");
  safeHaz.textContent = `Hazard: ${safe.average_hazard > 0.5 ? "High" : "Low"} (${safe.average_hazard})`;
  safeHaz.className = `metric-hazard ${safe.average_hazard > 0.5 ? "hazard-danger" : "hazard-safe"}`;

  const reductionPill = document.getElementById("hazardReductionPill");
  const thesisBadge = document.getElementById("thesisBadge");
  const thesisText = document.getElementById("thesisText");

  if (comp.thesis_verified) {
    thesisBadge.textContent = "AI Safe Detour";
    reductionPill.textContent = `-${comp.hazard_exposure_reduction_pct}% Risk`;
    thesisText.innerHTML = `
      <strong>Principle:</strong> "The shortest route is not necessarily the safest route."
      AI detour (+${comp.distance_difference_km} km) reduced fire exposure by <strong>${comp.hazard_exposure_reduction_pct}%</strong>.
    `;
  } else {
    thesisBadge.textContent = "Direct Route Safe";
    reductionPill.textContent = "";
    thesisText.textContent = comp.recommendation;
  }

  document.getElementById("pathNodesList").innerHTML = safe.path_names.map((n, i) => `
    <span class="trail-chip">${n}</span>
    ${i < safe.path_names.length - 1 ? '<span style="color:#94a3b8;">→</span>' : ""}
  `).join("");

  // Alternative safe shelters pills
  const alts = payload.alternatives || [];
  const altWrap = document.getElementById("alternativeSheltersWrap");
  const altList = document.getElementById("alternativeSheltersList");
  if (alts.length > 1) {
    altWrap.style.display = "block";
    altList.innerHTML = alts.map(a => `
      <button type="button" class="alt-shelter-pill ${a.target_node_id === shelter.target_node_id ? "active" : ""}" data-target="${a.target_node_id}">
        ${a.name.split(" ")[0]} · ${a.total_distance_km} km · Haz ${a.average_hazard}
      </button>
    `).join("");
    altList.querySelectorAll(".alt-shelter-pill").forEach(pill => {
      pill.addEventListener("click", () => {
        appState.selectedTargetOverride = pill.dataset.target;
        calculateAutoEvacuation(appState.lastAutoPayload);
      });
    });
  } else {
    altWrap.style.display = "none";
  }

  document.getElementById("segmentBreakdown").innerHTML = (safe.segments || []).map(seg => `
    <div class="segment-row">
      <span class="segment-road">${seg.road_name}</span>
      <span class="segment-meta">${seg.distance_km} km · Haz ${seg.hazard_level}</span>
    </div>
  `).join("");

  // Map lines & endpoint markers
  appState.routeShortestLayer.clearLayers();
  appState.routeSafestLayer.clearLayers();
  appState.routeMarkersLayer.clearLayers();

  // Always draw both Safest (green) and Shortest (orange dashed) routes
  const safeLine = L.polyline(safe.coordinates, {
    color: "#10b981",
    weight: 5,
    opacity: 0.92
  });
  safeLine.bindTooltip(comp.paths_are_identical ? "Safest & Shortest Route (Same Corridor)" : `Safest Path → ${shelter.name}`);
  appState.routeSafestLayer.addLayer(safeLine);

  const directLine = L.polyline(s.coordinates, {
    color: "#ea580c",
    dashArray: "6, 8",
    weight: 3,
    opacity: comp.paths_are_identical ? 0.7 : 0.88
  });
  directLine.bindTooltip(
    data.shortest_destination_name
      ? `Shortest Path → ${data.shortest_destination_name} (Hazard ${s.average_hazard})`
      : `Shortest Path (Hazard ${s.average_hazard})`
  );
  appState.routeShortestLayer.addLayer(directLine);

  const boundsCoords = [...safe.coordinates];

  // If user entered an off-node location in Uttarakhand, show exact pin + connector to hub
  const uLoc = payload.user_location;
  if (uLoc && payload.snapped_distance_km > 0.5) {
    const connector = L.polyline([[uLoc.lat, uLoc.lon], [payload.nearest_hub.lat, payload.nearest_hub.lon]], {
      color: "#0284c7",
      dashArray: "4, 6",
      weight: 2.5,
      opacity: 0.85
    });
    connector.bindTooltip(`Access to ${payload.nearest_hub.name} (${payload.snapped_distance_km} km)`);
    appState.routeMarkersLayer.addLayer(connector);

    L.circleMarker([uLoc.lat, uLoc.lon], { radius: 7, fillColor: "#f59e0b", color: "#fff", weight: 2.5, fillOpacity: 1 })
      .bindTooltip(`Your Location: ${uLoc.name}`).addTo(appState.routeMarkersLayer);
    boundsCoords.push([uLoc.lat, uLoc.lon]);
  } else if (safe.coordinates.length >= 1) {
    L.circleMarker(safe.coordinates[0], { radius: 6, fillColor: "#f59e0b", color: "#fff", weight: 2, fillOpacity: 1 })
      .bindTooltip(`Your Location: ${data.source.name}`).addTo(appState.routeMarkersLayer);
  }

  if (safe.coordinates.length >= 2) {
    const endPt = safe.coordinates[safe.coordinates.length - 1];
    L.circleMarker(endPt, { radius: 7, fillColor: "#10b981", color: "#fff", weight: 2, fillOpacity: 1 })
      .bindTooltip(`Safest Destination: ${shelter.name}`).addTo(appState.routeMarkersLayer);
  }

  if (boundsCoords.length > 0) {
    appState.map.fitBounds(L.latLngBounds(boundsCoords), { padding: [60, 60] });
  }
}

/* ── Share & URL State ───────────────────────────── */
function applyUrlParams() {
  const params = new URLSearchParams(window.location.search);
  const loc = params.get("loc") || params.get("from");
  const blocked = params.get("blocked");
  if (loc) {
    document.getElementById("userLocationInput").value = loc;
    appState.lastAutoPayload = { query: loc };
  }
  if (blocked) {
    blocked.split(",").filter(Boolean).forEach(id => appState.blockedEdges.add(id));
    renderBlockedChips();
    if (appState.networkData) renderRoadNetworkLayer(appState.networkData);
  }
}

function shareRouteLink() {
  const url = new URL(window.location.href);
  const loc = document.getElementById("userLocationInput").value.trim();
  if (loc) url.searchParams.set("loc", loc);
  url.searchParams.delete("from");
  url.searchParams.delete("to");
  if (appState.blockedEdges.size > 0) {
    url.searchParams.set("blocked", Array.from(appState.blockedEdges).join(","));
  } else {
    url.searchParams.delete("blocked");
  }
  navigator.clipboard?.writeText(url.toString())
    .then(() => showToast("Shareable route link copied!"))
    .catch(() => showToast("Copy failed — use address bar URL."));
}

function copySmsPlan() {
  const resp = appState.lastAutoResponse;
  if (!resp) return;
  const safe = resp.route_data.safest_route;
  const text = `FireGuard Safe Evacuation: From ${resp.user_location.name} -> Safest Shelter: ${resp.selected_shelter.name} | ${safe.total_distance_km} km (~${safe.estimated_travel_minutes} min) | Via: ${safe.path_names.join(" -> ")} | Avg Hazard: ${safe.average_hazard}`;
  navigator.clipboard?.writeText(text)
    .then(() => showToast("SMS evacuation plan copied!"))
    .catch(() => showToast("Could not copy SMS plan."));
}

/* ── Map Click -> Live Location Risk ─────────────── */
async function inspectLocationRisk(lat, lon) {
  try {
    const res = await fetch(`/api/location-risk?lat=${lat.toFixed(4)}&lon=${lon.toFixed(4)}`);
    if (!res.ok) return;
    const data = await res.json();

    const w = data.weather;
    document.getElementById("tempInput").value = w.temperature;
    document.getElementById("humidityInput").value = w.relative_humidity;
    document.getElementById("windInput").value = w.wind_speed;
    document.getElementById("rainInput").value = w.rainfall;
    document.getElementById("hotspotsNearbyInput").value = data.nearby_hotspots_15km;

    syncSliderLabelsOnly();
    updateRiskUI(data.prediction);

    const banner = document.getElementById("riskLocationBanner");
    banner.style.display = "flex";
    document.getElementById("riskLocationText").textContent =
      `Near ${data.nearest_hub} (${data.distance_to_hub_km} km) · ${data.nearby_hotspots_15km} fires within 15 km`;
    document.getElementById("riskWeatherSource").textContent = data.weather_source;

    switchPanelMode("predict");
    showToast(`Evaluated risk near ${data.nearest_hub}`);
  } catch {
    showToast("Could not inspect location risk.");
  }
}

/* ── ML Risk Predictor ───────────────────────────── */
function syncSliderLabelsOnly() {
  document.getElementById("tempValue").textContent = `${document.getElementById("tempInput").value}°C`;
  document.getElementById("humidityValue").textContent = `${document.getElementById("humidityInput").value}%`;
  document.getElementById("windValue").textContent = `${document.getElementById("windInput").value} km/h`;
  document.getElementById("rainValue").textContent = `${document.getElementById("rainInput").value} mm`;
  document.getElementById("ndviValue").textContent = Number(document.getElementById("ndviInput").value).toFixed(2);
  document.getElementById("hotspotsNearbyValue").textContent = document.getElementById("hotspotsNearbyInput").value;
  document.getElementById("settlementDistValue").textContent = `${document.getElementById("settlementDistInput").value} km`;
}

function initMLSliders() {
  const inputs = [
    "tempInput", "humidityInput", "windInput", "rainInput",
    "ndviInput", "hotspotsNearbyInput", "settlementDistInput"
  ].map(id => document.getElementById(id));

  const onSliderChange = () => {
    syncSliderLabelsOnly();
    clearTimeout(appState.riskDebounceTimer);
    appState.riskDebounceTimer = setTimeout(evaluateRisk, 200);
  };

  inputs.forEach(el => el.addEventListener("input", onSliderChange));

  document.querySelectorAll(".preset-chip").forEach(chip => {
    chip.addEventListener("click", () => {
      const p = PRESETS[chip.dataset.preset];
      if (!p) return;
      document.getElementById("tempInput").value = p.temp;
      document.getElementById("humidityInput").value = p.humidity;
      document.getElementById("windInput").value = p.wind;
      document.getElementById("rainInput").value = p.rain;
      syncSliderLabelsOnly();
      evaluateRisk();
    });
  });
}

async function evaluateRisk() {
  const payload = {
    temperature: parseFloat(document.getElementById("tempInput").value),
    relative_humidity: parseFloat(document.getElementById("humidityInput").value),
    wind_speed: parseFloat(document.getElementById("windInput").value),
    rainfall: parseFloat(document.getElementById("rainInput").value),
    ndvi: parseFloat(document.getElementById("ndviInput").value),
    active_hotspots_nearby: parseInt(document.getElementById("hotspotsNearbyInput").value, 10),
    distance_to_settlement_km: parseFloat(document.getElementById("settlementDistInput").value)
  };

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    const data = await res.json();
    if (res.ok && data.status === "success") {
      updateRiskUI(data);
    }
  } catch (err) {
    console.error("Prediction error:", err);
  }
}

function updateRiskUI(data) {
  const score = Number(data.risk_score);
  document.getElementById("riskScoreNumber").textContent = score.toFixed(2);
  const tag = document.getElementById("riskCategoryText");
  tag.textContent = `${data.risk_level.toUpperCase()} RISK`;
  tag.style.color = data.risk_color;
  document.getElementById("riskGuidanceText").textContent = data.guidance;

  // Update SVG semicircular gauge (total arc length ~220)
  const arc = document.getElementById("riskGaugeArc");
  if (arc) {
    const clamped = Math.max(0, Math.min(1, score));
    arc.style.strokeDashoffset = String(220 * (1 - clamped));
    arc.style.stroke = data.risk_color;
  }

  const f = data.contributing_factors;
  if (f) {
    document.getElementById("factorTemp").textContent = `${f["Temperature Impact"]}%`;
    document.getElementById("barTemp").style.width = `${f["Temperature Impact"]}%`;
    document.getElementById("factorDry").textContent = `${f["Dryness (Low Humidity)"]}%`;
    document.getElementById("barDry").style.width = `${f["Dryness (Low Humidity)"]}%`;
    document.getElementById("factorWind").textContent = `${f["Wind Spread Potential"]}%`;
    document.getElementById("barWind").style.width = `${f["Wind Spread Potential"]}%`;
  }
}

/* ── Test Cases Modal ────────────────────────────── */
function initTestModal() {
  const modal = document.getElementById("testModal");
  const openBtn = document.getElementById("openTestsBtn");
  const closeBtn = document.getElementById("closeTestsBtn");

  openBtn.addEventListener("click", () => modal.classList.add("active"));
  closeBtn.addEventListener("click", () => modal.classList.remove("active"));
  modal.addEventListener("click", e => { if (e.target === modal) modal.classList.remove("active"); });
  document.addEventListener("keydown", e => {
    if (e.key === "Escape" && modal.classList.contains("active")) {
      modal.classList.remove("active");
    }
  });
}

async function fetchTestResults() {
  try {
    const res = await fetch("/api/test-cases");
    const data = await res.json();

    document.getElementById("modalPassedCount").textContent = data.passed;
    document.getElementById("modalFailedCount").textContent = data.failed;

    const list = document.getElementById("modalTestList");
    list.innerHTML = data.test_results.map(tc => `
      <div class="modal-test-item">
        <div class="mtest-top">
          <span><strong>${tc.test_id}:</strong> ${tc.name}</span>
          <span style="color:${tc.status === "PASSED" ? "#10b981" : "#ef4444"};font-weight:800;">
            ${tc.status === "PASSED" ? "✓ PASSED" : "✗ FAILED"}
          </span>
        </div>
        <p class="mtest-desc">${tc.details}</p>
      </div>
    `).join("");
  } catch (err) {
    console.error("Test fetch error:", err);
    document.getElementById("modalTestList").innerHTML =
      '<p style="font-size:0.78rem;color:#ef4444;text-align:center;padding:1rem 0;">Could not load test results.</p>';
  }
}
