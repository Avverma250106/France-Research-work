(() => {
  "use strict";

  const $ = id => document.getElementById(id);
  const emptyFeatureCollection = () => ({ type: "FeatureCollection", features: [] });
  const unavailable = "Unavailable";
  const clamp = (value, min, max) => Math.min(Math.max(value, min), max);
  const validCoordinates = (lon, lat) => (
    lon !== undefined && lon !== null && lon !== ""
    && lat !== undefined && lat !== null && lat !== ""
    && Number.isFinite(Number(lon)) && Number.isFinite(Number(lat))
  );

  const state = {
    connectionState: "connecting",
    hasEverConnected: false,
    initializationReceived: false,
    synchronizedFrameReceived: false,
    positionFrameReceived: false,
    hourFrameReceived: false,
    hourlySyncRequired: false,
    receivedData: false,
    socketError: false,
    simulationError: false,
    hello: null,
    stations: [],
    sites: [],
    infrastructure: null,
    portStatus: {},
    stationCapacityKw: {},
    stationCapacitySource: {},
    infrastructureVisible: true,
    hour: null,
    energyData: null,
    completedStatus: null,
    awaitingStrategyFrame: false,
    energyVisible: true,
    selectedStationId: null,
    selectionChangedAt: 0,
    hoveredStationId: null,
    chargingStationIds: new Set(),
    stationActivityAvailable: false,
    vehicleStates: new Map(),
    lastPositionReceivedAt: null,
    positionInterval: 100,
    positionStreamInterrupted: false,
    lastRenderAt: 0,
    socket: null,
    reconnectTimer: null,
    mapFallbackTimer: null,
    mapBasemapContentLoaded: false,
    mapReady: false,
    hasFitBounds: false,
    animationFrame: null,
    destroyed: false,
    canvasScale: 0,
    stationPopup: null,
    routeFeatures: emptyFeatureCollection(),
    stationFeatures: emptyFeatureCollection(),
    siteFeatures: emptyFeatureCollection(),
    infrastructureFeatures: emptyFeatureCollection()
  };

  const map = new maplibregl.Map({
    container: "map",
    center: [2.317, 48.866],
    zoom: 10.9,
    pitch: 38,
    bearing: -12,
    attributionControl: { compact: true },
    style: {
      version: 8,
      glyphs: "https://tiles.openfreemap.org/fonts/{fontstack}/{range}.pbf",
      sources: {
        osm: {
          type: "raster",
          tiles: ["https://tile.openstreetmap.org/{z}/{x}/{y}.png"],
          tileSize: 256,
          maxzoom: 19,
          attribution: "© OpenStreetMap contributors"
        },
        ign: {
          type: "raster",
          tiles: [
            "https://data.geopf.fr/wmts?SERVICE=WMTS&VERSION=1.0.0&REQUEST=GetTile"
              + "&LAYER=GEOGRAPHICALGRIDSYSTEMS.PLANIGNV2&STYLE=normal&TILEMATRIXSET=PM"
              + "&TILEMATRIX={z}&TILEROW={y}&TILECOL={x}&FORMAT=image/png"
          ],
          tileSize: 256,
          maxzoom: 19,
          attribution: "IGN Géoplateforme"
        },
        openmaptiles: {
          type: "vector",
          url: "https://tiles.openfreemap.org/planet",
          attribution: "© OpenStreetMap contributors · OpenFreeMap"
        }
      },
      layers: [
        { id: "background", type: "background", paint: { "background-color": "#0b171c" } },
        {
          id: "osm",
          type: "raster",
          source: "osm",
          paint: {
            "raster-saturation": -0.75,
            "raster-contrast": 0.08,
            "raster-brightness-min": 0.08,
            "raster-brightness-max": 0.28,
            "raster-fade-duration": 180
          }
        },
        {
          id: "ign",
          type: "raster",
          source: "ign",
          paint: {
            "raster-opacity": 0.07,
            "raster-saturation": -0.8,
            "raster-contrast": 0.1,
            "raster-fade-duration": 180
          }
        },
        {
          id: "vector-water",
          type: "fill",
          source: "openmaptiles",
          "source-layer": "water",
          minzoom: 7,
          paint: {
            "fill-color": "#0b3140",
            "fill-opacity": 0.84,
            "fill-outline-color": "#175065"
          }
        },
        {
          id: "vector-neighborhoods",
          type: "fill",
          source: "openmaptiles",
          "source-layer": "landuse",
          minzoom: 9,
          filter: ["==", ["get", "class"], "residential"],
          paint: {
            "fill-color": "#10242b",
            "fill-opacity": 0.48
          }
        },
        {
          id: "vector-parks",
          type: "fill",
          source: "openmaptiles",
          "source-layer": "landuse",
          minzoom: 8,
          filter: ["match", ["get", "class"], ["park", "garden", "golf"], true, false],
          paint: {
            "fill-color": "#103b32",
            "fill-opacity": 0.78,
            "fill-outline-color": "#1c5848"
          }
        },
        {
          id: "vector-woodland",
          type: "fill",
          source: "openmaptiles",
          "source-layer": "landcover",
          minzoom: 9,
          filter: ["==", ["get", "class"], "wood"],
          paint: {
            "fill-color": "#12372f",
            "fill-opacity": 0.72
          }
        },
        {
          id: "vector-waterways",
          type: "line",
          source: "openmaptiles",
          "source-layer": "waterway",
          minzoom: 8,
          paint: {
            "line-color": "#26718a",
            "line-opacity": 0.72,
            "line-width": ["interpolate", ["linear"], ["zoom"], 8, 0.5, 15, 2.2]
          }
        },
        {
          id: "vector-buildings",
          type: "fill-extrusion",
          source: "openmaptiles",
          "source-layer": "building",
          minzoom: 13,
          filter: ["match", ["geometry-type"], ["Polygon", "MultiPolygon"], true, false],
          paint: {
            "fill-extrusion-color": "#17313b",
            "fill-extrusion-opacity": 0.82,
            "fill-extrusion-base": [
              "coalesce",
              ["to-number", ["get", "render_min_height"]],
              ["to-number", ["get", "min_height"]],
              0
            ],
            "fill-extrusion-height": [
              "coalesce",
              ["to-number", ["get", "render_height"]],
              ["to-number", ["get", "height"]],
              4
            ],
            "fill-extrusion-vertical-gradient": true
          }
        },
        {
          id: "vector-major-road-casing",
          type: "line",
          source: "openmaptiles",
          "source-layer": "transportation",
          minzoom: 9,
          filter: ["match", ["get", "class"], ["motorway", "trunk", "primary", "secondary"], true, false],
          layout: { "line-cap": "round", "line-join": "round" },
          paint: {
            "line-color": "#0b1c23",
            "line-opacity": 0.94,
            "line-width": ["interpolate", ["linear"], ["zoom"], 9, 1.5, 13, 5, 17, 15]
          }
        },
        {
          id: "vector-major-roads",
          type: "line",
          source: "openmaptiles",
          "source-layer": "transportation",
          minzoom: 9,
          filter: ["match", ["get", "class"], ["motorway", "trunk", "primary", "secondary"], true, false],
          layout: { "line-cap": "round", "line-join": "round" },
          paint: {
            "line-color": ["match", ["get", "class"], "motorway", "#397d8d", "trunk", "#326b7b", "primary", "#2c5968", "#254653"],
            "line-opacity": 0.94,
            "line-width": ["interpolate", ["linear"], ["zoom"], 9, 0.7, 13, 2.4, 17, 8]
          }
        },
        {
          id: "vector-local-roads",
          type: "line",
          source: "openmaptiles",
          "source-layer": "transportation",
          minzoom: 12,
          filter: ["match", ["get", "class"], ["tertiary", "minor", "service", "residential", "living_street", "track"], true, false],
          layout: { "line-cap": "round", "line-join": "round" },
          paint: {
            "line-color": "#34515b",
            "line-opacity": 0.62,
            "line-width": ["interpolate", ["linear"], ["zoom"], 12, 0.45, 16, 2.1]
          }
        },
        {
          id: "vector-railways",
          type: "line",
          source: "openmaptiles",
          "source-layer": "transportation",
          minzoom: 12,
          filter: ["==", ["get", "class"], "rail"],
          paint: {
            "line-color": "#6b7780",
            "line-opacity": 0.56,
            "line-dasharray": [2, 2],
            "line-width": ["interpolate", ["linear"], ["zoom"], 12, 0.8, 16, 2.2]
          }
        },
        {
          id: "vector-place-labels",
          type: "symbol",
          source: "openmaptiles",
          "source-layer": "place",
          minzoom: 11,
          filter: ["match", ["get", "class"], ["suburb", "neighbourhood", "quarter"], true, false],
          layout: {
            "text-field": ["coalesce", ["get", "name:en"], ["get", "name"]],
            "text-font": ["Noto Sans Regular"],
            "text-size": ["interpolate", ["linear"], ["zoom"], 11, 10, 15, 13],
            "text-letter-spacing": 0.12,
            "text-transform": "uppercase",
            "text-max-width": 9,
            "text-allow-overlap": false
          },
          paint: {
            "text-color": "#9ab2b8",
            "text-halo-color": "#0b171c",
            "text-halo-width": 1.5,
            "text-opacity": 0.72
          }
        }
      ]
    }
  });
  map.addControl(new maplibregl.NavigationControl({ showCompass: false }), "top-right");

  const externalBasemapSources = new Set(["osm", "ign", "openmaptiles"]);
  function setMapFallback(enabled) {
    const stage = document.querySelector(".map-stage");
    stage.dataset.mapFallback = String(enabled);
    $("map-fallback-note").hidden = !enabled;
  }

  function scheduleMapFallbackCheck(delay) {
    if (state.mapFallbackTimer !== null) {
      window.clearTimeout(state.mapFallbackTimer);
    }
    state.mapFallbackTimer = window.setTimeout(() => {
      state.mapFallbackTimer = null;
      if (!state.mapBasemapContentLoaded) setMapFallback(true);
    }, delay);
  }

  map.on("sourcedata", event => {
    if (externalBasemapSources.has(event.sourceId) && event.sourceDataType === "content") {
      state.mapBasemapContentLoaded = true;
      setMapFallback(false);
      if (state.mapFallbackTimer !== null) {
        window.clearTimeout(state.mapFallbackTimer);
        state.mapFallbackTimer = null;
      }
    }
  });
  map.on("error", event => {
    if (externalBasemapSources.has(event.sourceId)) {
      state.mapBasemapContentLoaded = false;
      scheduleMapFallbackCheck(2500);
    }
  });
  map.on("moveend", () => scheduleMapFallbackCheck(3500));
  scheduleMapFallbackCheck(6000);

  function makePlugIcon() {
    const canvas = document.createElement("canvas");
    canvas.width = 48;
    canvas.height = 48;
    const context = canvas.getContext("2d");
    context.strokeStyle = "#ffffff";
    context.fillStyle = "#ffffff";
    context.lineWidth = 4;
    context.lineCap = "round";
    context.lineJoin = "round";
    context.beginPath();
    context.roundRect(11, 16, 26, 19, 7);
    context.fill();
    context.beginPath();
    context.moveTo(18, 8);
    context.lineTo(18, 17);
    context.moveTo(30, 8);
    context.lineTo(30, 17);
    context.stroke();
    context.beginPath();
    context.moveTo(24, 35);
    context.lineTo(24, 39);
    context.quadraticCurveTo(24, 43, 29, 43);
    context.lineTo(32, 43);
    context.stroke();
    return context.getImageData(0, 0, canvas.width, canvas.height);
  }

  function makeVehicleIcon(bodyColor, glassColor) {
    const canvas = document.createElement("canvas");
    canvas.width = 44;
    canvas.height = 64;
    const context = canvas.getContext("2d");
    context.shadowColor = `${bodyColor}bb`;
    context.shadowBlur = 7;
    context.fillStyle = "#071219";
    [[5, 14], [33, 14], [5, 43], [33, 43]].forEach(([x, y]) => {
      context.beginPath();
      context.roundRect(x, y, 6, 12, 2);
      context.fill();
    });
    context.beginPath();
    context.moveTo(22, 4);
    context.bezierCurveTo(29, 4, 33, 10, 34, 17);
    context.lineTo(38, 42);
    context.quadraticCurveTo(39, 49, 32, 53);
    context.lineTo(28, 57);
    context.quadraticCurveTo(22, 60, 16, 57);
    context.lineTo(12, 53);
    context.quadraticCurveTo(5, 49, 6, 42);
    context.lineTo(10, 17);
    context.bezierCurveTo(11, 10, 15, 4, 22, 4);
    context.closePath();
    context.fillStyle = bodyColor;
    context.fill();
    context.shadowBlur = 0;
    context.strokeStyle = "#e8fbff";
    context.lineWidth = 2;
    context.stroke();
    context.beginPath();
    context.moveTo(13, 19);
    context.quadraticCurveTo(14, 14, 19, 13);
    context.lineTo(25, 13);
    context.quadraticCurveTo(30, 14, 31, 19);
    context.lineTo(33, 28);
    context.lineTo(11, 28);
    context.closePath();
    context.fillStyle = glassColor;
    context.fill();
    context.beginPath();
    context.moveTo(10, 33);
    context.lineTo(34, 33);
    context.lineTo(32, 43);
    context.quadraticCurveTo(31, 47, 27, 48);
    context.lineTo(17, 48);
    context.quadraticCurveTo(13, 47, 12, 43);
    context.closePath();
    context.fillStyle = glassColor;
    context.fill();
    context.fillStyle = "#f4ffff";
    context.fillRect(19, 7, 6, 2);
    return context.getImageData(0, 0, canvas.width, canvas.height);
  }

  function installIcons() {
    if (!map.hasImage("twin-charge-icon")) {
      map.addImage("twin-charge-icon", makePlugIcon(), { sdf: true, pixelRatio: 2 });
    }
    if (!map.hasImage("twin-ev-in")) {
      map.addImage("twin-ev-in", makeVehicleIcon("#3caec8", "#153441"), { pixelRatio: 2 });
    }
    if (!map.hasImage("twin-ev-out")) {
      map.addImage("twin-ev-out", makeVehicleIcon("#df9d58", "#3c3024"), { pixelRatio: 2 });
    }
    if (!map.hasImage("twin-ev-charge")) {
      map.addImage("twin-ev-charge", makeVehicleIcon("#73d997", "#183c2b"), { pixelRatio: 2 });
    }
  }

  function initializeLayers() {
    if (state.mapReady || state.destroyed) return;
    state.mapReady = true;
    installIcons();
    map.addSource("twin-stations", { type: "geojson", data: emptyFeatureCollection() });
    map.addSource("twin-sites", { type: "geojson", data: emptyFeatureCollection() });
    map.addSource("twin-infrastructure", { type: "geojson", data: emptyFeatureCollection() });
    map.addSource("twin-routes", { type: "geojson", data: emptyFeatureCollection(), lineMetrics: true });
    map.addSource("twin-vehicles", { type: "geojson", data: emptyFeatureCollection() });
    map.addSource("twin-charging", { type: "geojson", data: emptyFeatureCollection() });

    map.addLayer({
      id: "twin-infrastructure-feeders",
      type: "line",
      source: "twin-infrastructure",
      filter: ["==", ["geometry-type"], "LineString"],
      layout: { visibility: state.infrastructureVisible ? "visible" : "none" },
      paint: {
        "line-color": "#748b91",
        "line-width": ["interpolate", ["linear"], ["zoom"], 8, 1.1, 13, 1.8, 16, 2],
        "line-opacity": 0.68,
        "line-dasharray": [2, 2.8]
      }
    });
    map.addLayer({
      id: "twin-infrastructure-generation",
      type: "line",
      source: "twin-infrastructure",
      filter: ["==", ["get", "flow_state"], "generation"],
      layout: { visibility: state.infrastructureVisible ? "visible" : "none" },
      paint: {
        "line-color": ["match", ["get", "flow_type"],
          "solar", "#e5bf74", "wind", "#a4d5ed", "#9aa9ad"],
        "line-width": ["interpolate", ["linear"], ["get", "flow_kwh"], 0, 0.8, 60, 3.2],
        "line-opacity": 0.8,
        "line-dasharray": [2, 2]
      }
    });
    map.addLayer({
      id: "twin-infrastructure-flow",
      type: "line",
      source: "twin-infrastructure",
      filter: ["==", ["get", "flow_state"], "completed"],
      layout: { visibility: state.infrastructureVisible ? "visible" : "none" },
      paint: {
        "line-color": ["match", ["get", "flow_type"],
          "renewable", "#72dca0", "grid", "#e5a262", "#a7bdc0"],
        "line-width": ["interpolate", ["linear"], ["get", "flow_kwh"], 0, 0.8, 50, 3.5],
        "line-opacity": 0.9
      }
    });
    map.addLayer({
      id: "twin-infrastructure-assets",
      type: "circle",
      source: "twin-infrastructure",
      filter: ["==", ["geometry-type"], "Point"],
      layout: { visibility: state.infrastructureVisible ? "visible" : "none" },
      paint: {
        "circle-radius": ["match", ["get", "asset_type"],
          "substation", 7, "solar", 6, "wind", 6, 4],
        "circle-color": ["match", ["get", "asset_type"],
          "substation", "#ed9c70", "solar", "#e5bf74", "wind", "#a4d5ed", "#96a5a9"],
        "circle-opacity": 0.95,
        "circle-stroke-width": 1.5,
        "circle-stroke-color": "#0b171c"
      }
    });
    map.addLayer({
      id: "twin-route-inactive",
      type: "line",
      source: "twin-routes",
      filter: ["==", ["get", "route_status"], "inactive"],
      paint: {
        "line-color": "#8bb4c0",
        "line-width": 0.85,
        "line-opacity": 0.2,
        "line-dasharray": [1.5, 3]
      }
    });
    map.addLayer({
      id: "twin-route-glow",
      type: "line",
      source: "twin-routes",
      filter: ["==", ["get", "route_status"], "active"],
      paint: {
        "line-color": ["match", ["get", "kind"], "out", "#e7a65e", "in", "#51d5e6", "#a8bdc2"],
        "line-width": 2.6,
        "line-opacity": 0.08,
        "line-blur": 1
      }
    });
    map.addLayer({
      id: "twin-route-active",
      type: "line",
      source: "twin-routes",
      filter: ["==", ["get", "route_status"], "active"],
      paint: {
        "line-color": ["match", ["get", "kind"], "out", "#edb269", "in", "#84e5ef", "#a8bdc2"],
        "line-width": ["interpolate", ["linear"], ["zoom"], 8, 0.9, 13, 1.2, 16, 1.5],
        "line-opacity": 0.72
      }
    });
    map.addLayer({
      id: "twin-sites-halo",
      type: "circle",
      source: "twin-sites",
      paint: {
        "circle-radius": 18,
        "circle-color": "#f0bf75",
        "circle-opacity": 0.11,
        "circle-blur": 0.55
      }
    });
    map.addLayer({
      id: "twin-sites",
      type: "circle",
      source: "twin-sites",
      paint: {
        "circle-radius": 5,
        "circle-color": "#16242a",
        "circle-stroke-width": 1.5,
        "circle-stroke-color": "#f0bf75"
      }
    });
    map.addLayer({
      id: "twin-station-glow",
      type: "circle",
      source: "twin-stations",
      paint: {
        "circle-radius": ["case", ["get", "selected"], 24, ["get", "hovered"], 20, 14],
        "circle-color": ["case", ["get", "charging"], "#73e6a5", "#67e0c2"],
        "circle-opacity": ["case", ["get", "selected"], 0.3, ["get", "hovered"], 0.24, 0.15],
        "circle-blur": 0.7
      }
    });
    map.addLayer({
      id: "twin-station-active-ring",
      type: "circle",
      source: "twin-stations",
      filter: ["==", ["get", "charging"], true],
      paint: {
        "circle-radius": 13,
        "circle-color": "rgba(0,0,0,0)",
        "circle-stroke-width": 1.6,
        "circle-stroke-color": "#8ff2b3",
        "circle-stroke-opacity": 0.92
      }
    });
    map.addLayer({
      id: "twin-stations",
      type: "circle",
      source: "twin-stations",
      paint: {
        "circle-radius": ["case", ["get", "selected"], 8, ["get", "hovered"], 7, 5.5],
        "circle-color": ["case", ["get", "charging"], "#a2f5bb", ["get", "selected"], "#e6fff6", "#67e0c2"],
        "circle-opacity": 0.98,
        "circle-stroke-width": ["case", ["get", "selected"], 2.2, 1.5],
        "circle-stroke-color": ["case", ["get", "charging"], "#b9ffd0", "#3cb99f"]
      }
    });
    map.addLayer({
      id: "twin-station-symbols",
      type: "symbol",
      source: "twin-stations",
      layout: {
        "icon-image": "twin-charge-icon",
        "icon-size": 0.62,
        "icon-allow-overlap": true,
        "icon-ignore-placement": true,
        "text-field": ["get", "label"],
        "text-font": ["Noto Sans Regular"],
        "text-size": ["interpolate", ["linear"], ["zoom"], 10, 9, 14, 11],
        "text-anchor": "top",
        "text-offset": [0, 1.08],
        "text-max-width": 10,
        "text-padding": 5,
        "text-optional": true,
        "symbol-sort-key": ["case", ["get", "selected"], 0, 1]
      },
      paint: {
        "icon-color": ["case", ["get", "selected"], "#effffb", "#78e9db"],
        "icon-halo-color": "#59dcca",
        "icon-halo-width": 1.2,
        "icon-halo-blur": 1,
        "text-color": "#e4f7f3",
        "text-halo-color": "#0a1920",
        "text-halo-width": 1.5,
        "text-halo-blur": 0.5
      }
    });
    map.addLayer({
      id: "twin-charging-halo",
      type: "circle",
      source: "twin-charging",
      paint: {
        "circle-radius": 13,
        "circle-color": "#72e5a5",
        "circle-opacity": 0.2,
        "circle-blur": 0.55
      }
    });
    map.addLayer({
      id: "twin-charging",
      type: "circle",
      source: "twin-charging",
      paint: {
        "circle-radius": 4,
        "circle-color": "#72e5a5",
        "circle-stroke-width": 1.5,
        "circle-stroke-color": "#e4fff0"
      }
    });
    map.addLayer({
      id: "twin-vehicle-glow",
      type: "circle",
      source: "twin-vehicles",
      paint: {
        "circle-radius": 11,
        "circle-color": [
          "match", ["get", "state"],
          "charging", "#73d997",
          "departing", "#df9d58",
          "#70b9ee"
        ],
        "circle-opacity": 0.18,
        "circle-blur": 0.65
      }
    });
    map.addLayer({
      id: "twin-vehicle-icons",
      type: "symbol",
      source: "twin-vehicles",
      layout: {
        "icon-image": [
          "case",
          ["==", ["get", "state"], "charging"], "twin-ev-charge",
          ["match", ["get", "kind"], "out", "twin-ev-out", "twin-ev-in"]
        ],
        "icon-size": ["interpolate", ["linear"], ["zoom"], 9, 0.25, 13, 0.48, 16, 0.68],
        "icon-rotate": ["get", "bearing"],
        "icon-rotation-alignment": "map",
        "icon-pitch-alignment": "map",
        "icon-allow-overlap": true,
        "icon-ignore-placement": true
      }
    });

    map.on("click", event => {
      const features = map.queryRenderedFeatures(event.point, {
        layers: ["twin-station-symbols", "twin-stations"]
      });
      const stationId = features[0] && features[0].properties
        && features[0].properties.station_id;
      if (stationId) selectStation(String(stationId));
    });
    map.on("mousemove", event => {
      const features = map.queryRenderedFeatures(event.point, {
        layers: ["twin-station-symbols", "twin-stations"]
      });
      const feature = features[0];
      const stationId = feature && feature.properties && feature.properties.station_id
        ? String(feature.properties.station_id) : null;
      map.getCanvas().style.cursor = stationId ? "pointer" : "";
      if (stationId !== state.hoveredStationId) {
        setHoveredStation(stationId, stationId ? event.lngLat : null);
      }
    });
    map.on("click", "twin-sites", event => {
      const feature = event.features && event.features[0];
      const label = feature && feature.properties && feature.properties.label;
      if (label) $("map-message").textContent = `Demand site · ${label}`;
    });

    map.getSource("twin-stations").setData(state.stationFeatures);
    map.getSource("twin-sites").setData(state.siteFeatures);
    map.getSource("twin-infrastructure").setData(state.infrastructureFeatures);
    map.getSource("twin-routes").setData(state.routeFeatures);
    map.resize();
    if (state.stations.length) fitToStations();
    startAnimationLoop();
  }

  map.on("style.load", initializeLayers);
  const handleResize = () => map.resize();
  window.addEventListener("resize", handleResize);

  function setText(id, value) {
    const element = $(id);
    if (element) element.textContent = value === undefined || value === null || value === ""
      ? unavailable
      : String(value);
  }

  function formatNumber(value, digits = 1) {
    const number = Number(value);
    return Number.isFinite(number) ? number.toFixed(digits) : unavailable;
  }

  function isRecord(value) {
    return value !== null && typeof value === "object" && !Array.isArray(value);
  }

  function energyValue(value) {
    if (value === undefined || value === null || value === "") return null;
    const number = Number(value);
    return Number.isFinite(number) && number >= 0 ? number : null;
  }

  function formatEnergy(value) {
    return value === null || value === undefined
      ? unavailable : `${formatNumber(value)} kWh`;
  }

  function strategyLabel(strategy) {
    return String(strategy).toLowerCase() === "mappo" ? "MAPPO" : strategy;
  }

  function sumComplete(values) {
    if (!values.length || values.some(value => value === null)) return null;
    return values.reduce((total, value) => total + value, 0);
  }

  function readStationMetric(record, stationId, property) {
    if (!isRecord(record)) return null;
    const value = record[String(stationId)];
    return property ? energyValue(isRecord(value) ? value[property] : null) : energyValue(value);
  }

  function readPlannedMetric(mappo, sourceKey, stationId, property) {
    const direct = readStationMetric(mappo[sourceKey], stationId);
    if (direct !== null) return direct;
    return readStationMetric(mappo.next_hour_plan, stationId, property);
  }

  function extractEnergyData(frame) {
    const mappo = isRecord(frame.mappo) ? frame.mappo : {};
    const allocation = isRecord(frame.allocation) ? frame.allocation : {};
    const completedStatus = isRecord(frame.completed_status)
      ? frame.completed_status
      : (isRecord(allocation.completed_status) ? allocation.completed_status : null);
    const completed = isRecord(allocation.metrics)
      ? allocation.metrics
      : (isRecord(mappo.completed_step) ? mappo.completed_step : null);
    const stationIds = state.stations.map(station => String(station.id));
    const hasAllocationRows = completed
      && isRecord(completed.allocations)
      && stationIds.length > 0
      && stationIds.every(stationId => isRecord(completed.allocations[stationId]));
    const completedStep = Boolean(
      completedStatus && completedStatus.available === true && hasAllocationRows
    );
    const completedAllocations = completedStep ? completed.allocations : null;
    const stationMetrics = completedStep && isRecord(completed.station_energy)
      ? completed.station_energy : null;
    const completedByStation = new Map();
    const plannedByStation = new Map();
    const currentDemandByStation = new Map();
    const stationEnergyByStation = new Map();
    const stationCapacityByStation = new Map();

    stationIds.forEach(stationId => {
      const completedRow = completedAllocations && completedAllocations[stationId];
      const actualRow = stationMetrics && stationMetrics[stationId];
      stationCapacityByStation.set(
        stationId,
        readStationMetric(mappo.capacity_kwh, stationId)
          ?? energyValue(actualRow && actualRow.capacity_kw)
      );
      const renewable = energyValue(completedRow && completedRow.renewable);
      const grid = energyValue(completedRow && completedRow.grid);
      const explicitTotal = energyValue(completedRow && completedRow.allocated_energy);
      completedByStation.set(stationId, {
        renewable,
        grid,
        total: explicitTotal !== null ? explicitTotal
          : renewable !== null && grid !== null ? renewable + grid : null
      });
      plannedByStation.set(stationId, {
        renewable: readPlannedMetric(
          mappo, "planned_renewable_request", stationId, "renewable"
        ),
        grid: readPlannedMetric(mappo, "planned_grid_request", stationId, "grid")
      });
      currentDemandByStation.set(
        stationId,
        energyValue(actualRow && actualRow.actual_demand)
          ?? (completedStep ? readStationMetric(mappo.current_demand, stationId) : null)
      );
      stationEnergyByStation.set(stationId, {
        actualDemand: energyValue(actualRow && actualRow.actual_demand),
        served: energyValue(actualRow && actualRow.energy_served),
        unserved: energyValue(actualRow && actualRow.unserved_energy),
        renewableUsed: energyValue(actualRow && actualRow.renewable_used),
        gridUsed: energyValue(actualRow && actualRow.grid_used)
      });
    });

    const completedRows = stationIds.map(stationId => completedByStation.get(stationId));
    const plannedRows = stationIds.map(stationId => plannedByStation.get(stationId));
    const completedTotal = completedAllocations
      ? sumComplete(completedRows.map(row => row.total)) : null;
    const plannedTotal = sumComplete(plannedRows.map(row => (
      row.renewable !== null && row.grid !== null
        ? row.renewable + row.grid : null
    )));
    const totalDemand = completedStep
      ? sumComplete(stationIds.map(stationId => (
        stationEnergyByStation.get(stationId).actualDemand
      )))
      : null;
    const generation = isRecord(mappo.generation) ? mappo.generation : null;
    const gridCapacity = energyValue(mappo.grid_capacity_kwh);
    const gridUsed = completedStep ? energyValue(completed.grid_used) : null;
    const renewableGeneration = sumComplete([
      energyValue(generation && generation.solar_kwh),
      energyValue(generation && generation.wind_kwh)
    ]);
    const completedStepNumber = completedStep
      ? energyValue(completedStatus && completedStatus.time_step)
        ?? energyValue(completed.time_step)
      : null;
    const feederFlows = completedStep && isRecord(completed.feeder_flows)
      ? completed.feeder_flows : null;

    return {
      completedStep,
      completedStepNumber,
      completedStatus,
      completedByStation,
      plannedByStation,
      currentDemandByStation,
      stationEnergyByStation,
      stationCapacityByStation,
      completedTotal,
      plannedTotal,
      renewableAvailability: energyValue(mappo.renewable_availability_kwh),
      gridCapacity,
      availableGridCapacity: completedStep && gridCapacity !== null && gridUsed !== null
        ? Math.max(0, gridCapacity - gridUsed) : null,
      totalDemand,
      renewableGeneration,
      renewableUsed: completedStep ? energyValue(completed.renewable_used) : null,
      gridUsed,
      actualServed: completedStep ? energyValue(completed.actual_energy_served) : null,
      actualUnserved: completedStep ? energyValue(completed.actual_unserved) : null,
      solarGeneration: energyValue(generation && generation.solar_kwh),
      windGeneration: energyValue(generation && generation.wind_kwh),
      generation,
      feederFlows,
      forecastHour: mappo.forecast_hour || frame.forecast_timestamp || null,
      simulatedHour: frame.sim_hour || null
    };
  }

  const connectionLabels = {
    connecting: "Connecting",
    connected: "Connected",
    reconnecting: "Reconnecting",
    disconnected: "Disconnected",
    error: "Error"
  };

  function setConnectionState(status) {
    if (!Object.prototype.hasOwnProperty.call(connectionLabels, status)) return;
    const changed = state.connectionState !== status;
    state.connectionState = status;
    document.querySelector(".app").dataset.connectionState = status;
    const indicator = $("connection-indicator");
    const badge = $("simulation-status");
    indicator.dataset.state = status;
    badge.dataset.state = status;
    if (changed) {
      setText("connection-label", connectionLabels[status]);
      badge.replaceChildren();
      const dot = document.createElement("i");
      const label = document.createElement("span");
      label.textContent = connectionLabels[status];
      badge.append(dot, label);
    }

    const freshness = $("data-freshness");
    if (status === "connected") {
      freshness.hidden = true;
    } else if (state.hasEverConnected) {
      freshness.textContent = "Last synchronized metrics are stale.";
      freshness.hidden = false;
    } else if (status === "error") {
      freshness.textContent = "Simulation data is unavailable.";
      freshness.hidden = false;
    } else if (state.receivedData) {
      freshness.textContent = "Synchronizing simulation state.";
      freshness.hidden = false;
    } else {
      freshness.hidden = true;
    }
  }

  function clearLiveMapData() {
    state.vehicleStates.clear();
    state.chargingStationIds.clear();
    state.stationActivityAvailable = false;
    state.routeFeatures = emptyFeatureCollection();
    state.lastPositionReceivedAt = null;
    state.positionStreamInterrupted = true;
    state.infrastructureFeatures.features = state.infrastructureFeatures.features.filter(feature => (
      feature.geometry.type === "Point"
      || (feature.properties && feature.properties.flow_state === "base")
    ));
    setFeatureSource("twin-vehicles", emptyFeatureCollection());
    setFeatureSource("twin-routes", state.routeFeatures);
    setFeatureSource("twin-charging", emptyFeatureCollection());
    setFeatureSource("twin-infrastructure", state.infrastructureFeatures);
    state.stationFeatures = stationFeatureCollection();
    setFeatureSource("twin-stations", state.stationFeatures);
    renderStationList();
    updateStationDetails();
  }

  function markCurrentSocketSynchronized() {
    state.synchronizedFrameReceived = state.initializationReceived
      && state.positionFrameReceived
      && (!state.hourlySyncRequired || state.hourFrameReceived);
    if (state.initializationReceived
      && state.socket
      && state.socket.readyState === WebSocket.OPEN
      && !state.socketError
      && !state.simulationError) {
      state.hasEverConnected = true;
      setConnectionState("connected");
    } else {
      setConnectionState(state.connectionState);
    }
  }

  function setFeatureSource(sourceId, data) {
    if (!state.mapReady || !map.isStyleLoaded()) return;
    const source = map.getSource(sourceId);
    if (source) source.setData(data);
  }

  function setHoveredStation(stationId, coordinates) {
    state.hoveredStationId = stationId;
    state.stationFeatures = stationFeatureCollection();
    setFeatureSource("twin-stations", state.stationFeatures);
    document.querySelectorAll(".station-row").forEach(row => {
      row.dataset.hovered = String(row.dataset.stationId === stationId);
    });

    if (state.stationPopup) {
      state.stationPopup.remove();
      state.stationPopup = null;
    }
    if (!stationId || !coordinates) return;
    const station = state.stations.find(item => String(item.id) === stationId);
    if (!station) return;

    const content = document.createElement("div");
    content.className = "station-popup";
    const title = document.createElement("strong");
    title.textContent = station.label || stationId;
    const ratedPower = document.createElement("span");
    ratedPower.textContent = formatPower(station);
    const activity = document.createElement("span");
    activity.textContent = !state.stationActivityAvailable
      ? "Charging activity unavailable"
      : state.chargingStationIds.has(stationId)
        ? "Active charging session"
        : "No active session reported";
    content.append(title, ratedPower, activity);
    state.stationPopup = new maplibregl.Popup({
      closeButton: false,
      closeOnClick: false,
      offset: 16,
      className: "twin-popup"
    }).setLngLat(coordinates).setDOMContent(content).addTo(map);
  }

  function stationFeatureCollection() {
    return {
      type: "FeatureCollection",
      features: state.stations.filter(station => (
        validCoordinates(station.lon, station.lat)
      )).map(station => ({
        id: String(station.id),
        type: "Feature",
        properties: {
          station_id: String(station.id),
          label: String(station.label || station.id),
          selected: String(station.id) === state.selectedStationId,
          hovered: String(station.id) === state.hoveredStationId,
          charging: state.chargingStationIds.has(String(station.id))
        },
        geometry: {
          type: "Point",
          coordinates: [Number(station.lon), Number(station.lat)]
        }
      }))
    };
  }

  function siteFeatureCollection() {
    return {
      type: "FeatureCollection",
      features: state.sites.filter(site => (
        validCoordinates(site.lon, site.lat)
      )).map(site => ({
        type: "Feature",
        properties: {
          entity_id: String(site.entity_id || ""),
          label: String(site.label || site.entity_id || "Demand site")
        },
        geometry: {
          type: "Point",
          coordinates: [Number(site.lon), Number(site.lat)]
        }
      }))
    };
  }

  function infrastructureFeatureCollection() {
    const infrastructure = state.infrastructure;
    if (!isRecord(infrastructure)) return emptyFeatureCollection();
    const features = [];
    const hasFreshEnergyFrame = state.connectionState === "connected"
      || state.hourFrameReceived;
    const feederFlows = hasFreshEnergyFrame && state.energyData
      ? state.energyData.feederFlows : null;
    (Array.isArray(infrastructure.feeders) ? infrastructure.feeders : [])
      .forEach(feeder => {
        if (!Array.isArray(feeder.coordinates) || feeder.coordinates.length < 2) return;
        const baseProperties = {
          id: String(feeder.id || ""),
          source_kind: String(feeder.source_kind || "grid"),
          station_id: feeder.station_id == null ? "" : String(feeder.station_id)
        };
        features.push({
          type: "Feature",
          properties: { ...baseProperties, flow_state: "base" },
          geometry: { type: "LineString", coordinates: feeder.coordinates }
        });
        if (feeder.source_kind === "solar" || feeder.source_kind === "wind") {
          const generation = hasFreshEnergyFrame && state.energyData
            ? state.energyData.generation : null;
          const flow = generation
            ? Number(feeder.source_kind === "solar" ? generation.solar_kwh : generation.wind_kwh)
            : 0;
          if (flow > 0) features.push({
            type: "Feature",
            properties: {
              ...baseProperties,
              flow_state: "generation",
              flow_type: feeder.source_kind,
              flow_kwh: flow
            },
            geometry: { type: "LineString", coordinates: feeder.coordinates }
          });
        }
        const completedFlow = feederFlows && feederFlows[String(feeder.id)];
        if (feeder.station_id && completedFlow) {
          [["renewable", Number(completedFlow.renewable_kwh) || 0],
            ["grid", Number(completedFlow.grid_kwh) || 0]]
            .filter(([, amount]) => amount > 0)
            .forEach(([flowType, amount]) => features.push({
              type: "Feature",
              properties: {
                ...baseProperties,
                flow_state: "completed",
                flow_type: flowType,
                flow_kwh: amount
              },
              geometry: { type: "LineString", coordinates: feeder.coordinates }
            }));
        }
      });
    (Array.isArray(infrastructure.assets) ? infrastructure.assets : [])
      .forEach(asset => {
        if (asset.asset_type === "charging_station"
          || !validCoordinates(asset.lon, asset.lat)) return;
        features.push({
          type: "Feature",
          properties: {
            id: String(asset.id || ""),
            label: String(asset.label || asset.id || ""),
            asset_type: String(asset.asset_type || "unknown"),
            rated_kw: Number(asset.rated_kw) || 0,
            synthetic: asset.synthetic === true
          },
          geometry: {
            type: "Point",
            coordinates: [Number(asset.lon), Number(asset.lat)]
          }
        });
      });
    return { type: "FeatureCollection", features };
  }

  function renderStationList() {
    const list = $("station-list");
    list.replaceChildren();
    if (!state.stations.length) {
      const empty = document.createElement("p");
      empty.className = "empty-state";
      empty.textContent = "Station data is unavailable.";
      list.append(empty);
      return;
    }
    state.stations.forEach((station, index) => {
      const button = document.createElement("button");
      button.className = "station-row";
      button.type = "button";
      button.dataset.stationId = String(station.id);
      button.dataset.hovered = String(String(station.id) === state.hoveredStationId);
      button.dataset.charging = String(state.chargingStationIds.has(String(station.id)));
      button.setAttribute("aria-current", String(String(station.id) === state.selectedStationId));
      button.setAttribute("aria-label", `Select ${station.label || station.id}`);
      button.addEventListener("mouseenter", () => {
        if (validCoordinates(station.lon, station.lat)) {
          setHoveredStation(String(station.id), [Number(station.lon), Number(station.lat)]);
        }
      });
      button.addEventListener("mouseleave", () => {
        if (state.hoveredStationId === String(station.id)) setHoveredStation(null, null);
      });

      const number = document.createElement("span");
      number.className = "station-number";
      number.textContent = String(index + 1).padStart(2, "0");

      const copy = document.createElement("span");
      copy.className = "station-row-copy";
      const name = document.createElement("strong");
      name.textContent = station.label || String(station.id);
      const id = document.createElement("small");
      id.textContent = String(station.id);
      copy.append(name, id);

      const energySummary = document.createElement("small");
      energySummary.className = "station-energy-summary";
      const stationDemand = state.energyData
        && state.energyData.currentDemandByStation.get(String(station.id));
      const actualStationEnergy = state.energyData
        && state.energyData.stationEnergyByStation.get(String(station.id));
      const ports = state.portStatus[String(station.id)];
      energySummary.textContent = `SERVED ${formatEnergy(actualStationEnergy && actualStationEnergy.served)}`
        + ` · DEMAND ${formatEnergy(stationDemand)}`
        + (ports ? ` · PORTS ${ports.occupied_ports}/${ports.port_count}` : "");

      const activity = document.createElement("span");
      activity.className = "station-activity";
      activity.title = !state.stationActivityAvailable
        ? "Charging activity unavailable"
        : state.chargingStationIds.has(String(station.id))
          ? "Active charging session"
          : "No active session reported";
      activity.setAttribute("aria-label", activity.title);

      const chevron = document.createElement("span");
      chevron.className = "station-chevron";
      chevron.setAttribute("aria-hidden", "true");
      chevron.textContent = "›";
      button.append(number, copy, activity, chevron, energySummary);
      button.addEventListener("click", () => selectStation(String(station.id)));
      list.append(button);
    });
  }

  function formatPower(station) {
    if (station.rated_kw === undefined || station.rated_kw === null || station.rated_kw === "") {
      return unavailable;
    }
    return `${formatNumber(station.rated_kw, 1)} kW`;
  }

  function matchingSite(station) {
    return state.sites.find(site => String(site.entity_id) === String(station.entity_id));
  }

  function matchingHourlySite(station) {
    const site = matchingSite(station);
    const entityId = site ? site.entity_id : station.entity_id;
    return state.hour && Array.isArray(state.hour.sites)
      ? state.hour.sites.find(item => String(item.entity_id) === String(entityId))
      : null;
  }

  function renderStationEnergy(station) {
    const energy = state.energyData;
    const stationId = station ? String(station.id) : null;
    const completed = energy && stationId
      ? energy.completedByStation.get(stationId) : null;
    const planned = energy && stationId
      ? energy.plannedByStation.get(stationId) : null;
    const demand = energy && stationId
      ? energy.currentDemandByStation.get(stationId) : null;
    const actual = energy && stationId
      ? energy.stationEnergyByStation.get(stationId) : null;
    setText("detail-completed-renewable", formatEnergy(completed && completed.renewable));
    setText("detail-completed-grid", formatEnergy(completed && completed.grid));
    setText("detail-completed-total", formatEnergy(completed && completed.total));
    setText("detail-current-demand", formatEnergy(demand));
    setText("detail-served", formatEnergy(actual && actual.served));
    setText("detail-unserved", formatEnergy(actual && actual.unserved));
    setText("detail-renewable-used", formatEnergy(actual && actual.renewableUsed));
    setText("detail-grid-used", formatEnergy(actual && actual.gridUsed));
    setText("detail-planned-renewable", formatEnergy(planned && planned.renewable));
    setText("detail-planned-grid", formatEnergy(planned && planned.grid));
  }

  function renderEnergySummary() {
    const energy = state.energyData;
    setText("renewable-availability", formatEnergy(energy && energy.renewableAvailability));
    setText("solar-generation", formatEnergy(energy && energy.solarGeneration));
    setText("wind-generation", formatEnergy(energy && energy.windGeneration));
    setText("renewable-used", formatEnergy(energy && energy.renewableUsed));
    setText("grid-capacity", formatEnergy(energy && energy.gridCapacity));
    setText("grid-used", formatEnergy(energy && energy.gridUsed));
    setText("system-grid-available", formatEnergy(energy && energy.availableGridCapacity));
    setText("system-grid-load", formatEnergy(energy && energy.gridUsed));
    setText("system-renewable-generation", formatEnergy(energy && energy.renewableGeneration));
    setText("system-renewable-utilized", formatEnergy(energy && energy.renewableUsed));
    setText("system-total-demand", formatEnergy(energy && energy.totalDemand));
    setText("system-energy-served", formatEnergy(energy && energy.actualServed));
    setText("system-energy-unserved", formatEnergy(energy && energy.actualUnserved));
    const portRows = Object.values(state.portStatus);
    const occupiedPorts = portRows.reduce(
      (total, row) => total + (Number(row.occupied_ports) || 0), 0
    );
    const totalPorts = portRows.reduce(
      (total, row) => total + (Number(row.port_count) || 0), 0
    );
    setText("system-port-occupancy", portRows.length && totalPorts > 0
      ? `${formatNumber(occupiedPorts / totalPorts * 100, 0)}% · ${occupiedPorts}/${totalPorts} ports`
      : unavailable);
    const status = (energy && energy.completedStatus) || state.completedStatus;
    setText("energy-step-label", !energy || !energy.completedStep
      ? status && status.strategy
        ? `Waiting for a completed ${status.strategy.toUpperCase()} step`
        : "Waiting for the first completed step"
      : (energy.completedStepNumber === null
        ? "Completed allocation results"
        : `Completed step ${energy.completedStepNumber}`)
        + (energy.simulatedHour ? ` · ${energy.simulatedHour}` : ""));
  }

  function updateStationDetails() {
    const station = state.stations.find(item => String(item.id) === state.selectedStationId);
    if (!station) {
      setText("detail-label", "Select a station");
      setText("detail-id", "Station details will appear here.");
      ["detail-power", "detail-points", "detail-capacity-source", "detail-access",
        "detail-operator", "detail-activity", "detail-actual", "detail-forecast", "detail-error",
        "detail-sessions", "detail-occupied-ports", "detail-queued-vehicles",
        "detail-capacity-available"].forEach(id => setText(id, unavailable));
      renderStationEnergy(null);
      setText("demand-scope", "Data is unavailable until an hourly frame arrives.");
      return;
    }

    setText("detail-label", station.label || String(station.id));
    setText("detail-id", `${station.id} · ${station.entity_id || "Entity unavailable"}`);
    setText("detail-power", formatPower(station));
    setText("detail-points", station.n_points == null ? unavailable : station.n_points);
    const ports = state.portStatus[String(station.id)];
    setText("detail-occupied-ports", ports
      ? `${ports.occupied_ports} / ${ports.port_count}` : unavailable);
    setText("detail-queued-vehicles", ports ? ports.queued_vehicles : unavailable);
    const capacityKw = state.energyData
      && state.energyData.stationCapacityByStation.get(String(station.id));
    const configuredCapacity = capacityKw ?? energyValue(
      state.stationCapacityKw[String(station.id)]
    );
    setText("detail-capacity-available", capacityKw === null || capacityKw === undefined
      && configuredCapacity === null
      ? unavailable
      : `${formatNumber(configuredCapacity, 1)} kW · ${
        ports ? `${formatNumber(ports.available_power_kw, 1)} kW available` : unavailable
      }`);
    setText("detail-capacity-source",
      station.capacity_source || station.n_points_source
        || state.stationCapacitySource[String(station.id)]);
    setText("detail-access", station.access);
    setText("detail-operator", station.operator);
    setText("detail-activity", !state.stationActivityAvailable
      ? unavailable
      : state.chargingStationIds.has(String(station.id))
        ? "Active charging"
        : "No active session");
    renderStationEnergy(station);

    const site = matchingSite(station);
    const hourlySite = matchingHourlySite(station);
    if (!hourlySite) {
      setText("demand-scope", "Unavailable until an hourly frame arrives.");
      ["detail-actual", "detail-forecast", "detail-error", "detail-sessions"]
        .forEach(id => setText(id, unavailable));
      return;
    }
    const profileLabel = site && site.profile_source
      ? `${site.profile_source} · ${site.label || station.entity_id}`
      : `${site && site.label ? site.label : station.entity_id} · hourly site data`;
    setText("demand-scope", profileLabel);
    setText("detail-actual", hourlySite.kwh_actual == null
      ? unavailable : `${formatNumber(hourlySite.kwh_actual)} kWh`);
    setText("detail-forecast", hourlySite.kwh_pred == null
      ? unavailable : `${formatNumber(hourlySite.kwh_pred)} kWh`);
    setText("detail-error", hourlySite.abs_err == null
      ? unavailable : `${formatNumber(hourlySite.abs_err)} kWh`);
    setText("detail-sessions", hourlySite.sessions_started);
  }

  function selectStation(stationId) {
    if (!state.stations.some(station => String(station.id) === stationId)) return;
    state.selectedStationId = stationId;
    state.selectionChangedAt = performance.now();
    state.stationFeatures = stationFeatureCollection();
    setFeatureSource("twin-stations", state.stationFeatures);
    renderStationList();
    updateStationDetails();
    const station = state.stations.find(item => String(item.id) === stationId);
    if (station && Number.isFinite(Number(station.lon)) && Number.isFinite(Number(station.lat))) {
      map.flyTo({ center: [Number(station.lon), Number(station.lat)], zoom: Math.max(map.getZoom(), 12), duration: 650 });
    }
  }

  function fitToStations() {
    if (state.hasFitBounds || !state.stations.length) return;
    const valid = state.stations.filter(station => validCoordinates(station.lon, station.lat));
    if (!valid.length) return;
    if (valid.length === 1) {
      map.flyTo({ center: [Number(valid[0].lon), Number(valid[0].lat)], zoom: 12, duration: 700 });
    } else {
      const bounds = valid.reduce(
        (result, station) => result.extend([Number(station.lon), Number(station.lat)]),
        new maplibregl.LngLatBounds()
      );
      map.fitBounds(bounds, { padding: { top: 90, right: 75, bottom: 95, left: 75 }, maxZoom: 12, duration: 700 });
    }
    state.hasFitBounds = true;
  }

  function onHello(frame) {
    const previousGeography = state.hello && state.hello.geography;
    const previousCompletedStatus = state.completedStatus;
    const nextGeography = frame.geography || {};
    const geographyChanged = previousGeography
      && (previousGeography.dataset !== nextGeography.dataset
        || previousGeography.station_mode !== nextGeography.station_mode);
    state.hello = frame;
    state.receivedData = true;
    state.completedStatus = isRecord(frame.completed_status)
      ? frame.completed_status : null;
    state.synchronizedFrameReceived = false;
    state.positionFrameReceived = false;
    state.hourFrameReceived = false;
    state.hourlySyncRequired = Boolean(
      state.completedStatus && state.completedStatus.available === true
    );
    if (state.connectionState === "connected") {
      setConnectionState("reconnecting");
    }
    state.awaitingStrategyFrame = false;
    state.stations = Array.isArray(frame.stations) ? frame.stations : [];
    state.sites = Array.isArray(frame.sites) ? frame.sites : [];
    state.infrastructure = isRecord(frame.infrastructure) ? frame.infrastructure : null;
    state.infrastructureFeatures = infrastructureFeatureCollection();
    state.portStatus = isRecord(frame.port_status) ? frame.port_status : {};
    state.stationCapacityKw = isRecord(frame.station_capacity_kw)
      ? frame.station_capacity_kw : {};
    state.stationCapacitySource = isRecord(frame.station_capacity_source)
      ? frame.station_capacity_source : {};
    state.chargingStationIds.clear();
    state.stationActivityAvailable = false;
    const helloStrategy = frame.allocation_strategy || frame.strategy || frame.controller;
    state.initializationReceived = frame.simulation_status === "running"
      && Array.isArray(frame.stations) && frame.stations.length === 6
      && Array.isArray(frame.agent_ids) && frame.agent_ids.length === 6
      && isRecord(frame.geography) && Boolean(helloStrategy);
    state.simulationError = frame.simulation_status === "degraded"
      || frame.simulation_status === "failed";
    const completedStrategy = state.energyData
      && state.energyData.completedStatus
      && state.energyData.completedStatus.strategy;
    if (geographyChanged
      || (previousCompletedStatus
        && previousCompletedStatus.available === true
        && state.completedStatus
        && state.completedStatus.available !== true)
      || (helloStrategy && completedStrategy && helloStrategy !== completedStrategy)) {
      state.vehicleStates.clear();
      state.hour = null;
      state.energyData = null;
      state.routeFeatures = emptyFeatureCollection();
      setFeatureSource("twin-vehicles", emptyFeatureCollection());
      setFeatureSource("twin-routes", state.routeFeatures);
    }

    if (!state.stations.some(station => String(station.id) === state.selectedStationId)) {
      state.selectedStationId = state.stations.length ? String(state.stations[0].id) : null;
      state.selectionChangedAt = performance.now();
    }
    state.stationFeatures = stationFeatureCollection();
    state.siteFeatures = siteFeatureCollection();
    setFeatureSource("twin-stations", state.stationFeatures);
    setFeatureSource("twin-sites", state.siteFeatures);
    setFeatureSource("twin-infrastructure", state.infrastructureFeatures);
    setFeatureSource("twin-routes", state.routeFeatures);
    renderStationList();
    updateStationDetails();
    renderEnergySummary();

    const geography = frame.geography || {};
    setText("station-count", state.stations.length);
    setText("station-badge", state.stations.length);
    setText("dataset-name", geography.dataset_label || geography.dataset);
    setText("geography-mode", geography.station_mode
      ? "Paris urban network" : unavailable);
    setText("station-data-source", geography.station_source
      ? "Charging network" : unavailable);
    setText("demand-data-source", geography.demand_source
      ? "Demand model" : unavailable);
    setText("routing-mode", frame.routing_mode || frame.routed !== undefined
      ? "Connected road network" : unavailable);
    const strategy = frame.allocation_strategy || frame.strategy || frame.controller;
    setText("strategy-name", strategyLabel(strategy));
    setText("top-strategy", strategyLabel(strategy));
    updateForecastMetadata(frame.model_metadata);
    $("strategy-control").value = frame.allocation_strategy || frame.strategy || "mappo";
    $("strategy-control").disabled = false;
    $("map-message").textContent = state.stations.length
      ? `${state.stations.length} station${state.stations.length === 1 ? "" : "s"} from simulation`
      : "Station data unavailable";
    if (state.simulationError || !state.initializationReceived) {
      onError({
        message: frame.error || (state.simulationError
          ? "MAPPO simulation is unavailable."
          : "Simulation initialization is incomplete.")
      });
    } else {
      setConnectionState(state.connectionState);
    }
    if (!state.hasFitBounds && state.mapReady) fitToStations();
  }

  function updateForecastMetadata(metadata) {
    if (!isRecord(metadata)) {
      setText("forecast-model", unavailable);
      setText("forecast-status", unavailable);
      return;
    }
    setText("forecast-model", metadata.model_name);
    const contract = metadata.target_contract_status || "unknown";
    const validated = metadata.operating_mode === "validated_forecast"
      && contract === "verified";
    setText("forecast-status", validated
      ? "Validated forecast"
      : `Exploratory · contract ${contract}`);
    const status = $("forecast-status");
    if (status) status.title = metadata.domain_shift_warning || "";
  }

  function onPositions(frame) {
    if (state.simulationError) return;
    const vehicles = Array.isArray(frame.vehicles) ? frame.vehicles : null;
    const charging = Array.isArray(frame.charging) ? frame.charging : [];
    const queuedCount = Number.isFinite(Number(frame.n_queued))
      ? Number(frame.n_queued)
      : (Array.isArray(frame.queued)
        ? frame.queued.reduce((total, row) => total + (Number(row.count) || 0), 0)
        : 0);
    const previousPortStatus = JSON.stringify(state.portStatus);
    state.portStatus = isRecord(frame.port_status) ? frame.port_status : {};
    const receivedAt = performance.now();
    let movingCount = null;
    if (state.lastPositionReceivedAt !== null) {
      state.positionInterval = clamp(receivedAt - state.lastPositionReceivedAt, 50, 200);
    }
    state.lastPositionReceivedAt = receivedAt;
    let alignedRoutes = null;
    if (Array.isArray(frame.routes)) {
      if (Array.isArray(frame.route_vehicle_ids)
        && frame.route_vehicle_ids.length === frame.routes.length) {
        const routesByVehicle = new Map(frame.route_vehicle_ids.map((id, index) => (
          [String(id), frame.routes[index]]
        )));
        alignedRoutes = Array.isArray(vehicles)
          ? vehicles.map(vehicle => (
            vehicle && vehicle.id != null
              ? routesByVehicle.get(String(vehicle.id)) || null
              : null
          ))
          : frame.routes;
      } else if (Array.isArray(vehicles) && frame.routes.length === vehicles.length) {
        alignedRoutes = frame.routes;
      }
    }

    if (vehicles) {
      const currentIds = new Set();
      vehicles.forEach((vehicle, index) => {
        const id = vehicle && vehicle.id != null ? String(vehicle.id) : null;
        const lon = Number(vehicle && vehicle.lon);
        const lat = Number(vehicle && vehicle.lat);
        if (!id || !validCoordinates(vehicle.lon, vehicle.lat) || !Number.isFinite(lon) || !Number.isFinite(lat)) return;
        currentIds.add(id);
        const existing = state.vehicleStates.get(id);
        const routeVersion = Number.isFinite(Number(vehicle.route_version))
          ? Number(vehicle.route_version)
          : existing ? existing.routeVersion : 0;
        const sameRoute = Boolean(existing && existing.routeVersion === routeVersion);
        const route = alignedRoutes
          ? routeCoordinates(alignedRoutes[index])
          : sameRoute ? existing.route : null;
        const from = existing ? positionAt(existing, receivedAt) : [lon, lat];
        const progressFraction = Number.isFinite(Number(vehicle.progress_fraction))
          ? clamp(Number(vehicle.progress_fraction), 0, 1)
          : null;
        const fromProgressFraction = sameRoute
          ? progressAt(existing, receivedAt)
          : progressFraction === null ? null : 0;
        const duration = existing
          ? state.positionStreamInterrupted
            ? Math.max(300, state.positionInterval)
            : state.positionInterval
          : 0;
        state.vehicleStates.set(id, {
          id,
          from,
          to: [lon, lat],
          startedAt: receivedAt,
          duration,
          entity: vehicle.e == null ? "" : String(vehicle.e),
          kind: vehicle.k || "in",
          state: String(vehicle.state || "approaching"),
          stationId: vehicle.station_id == null ? null : String(vehicle.station_id),
          route,
          routeVersion,
          fromProgressFraction,
          toProgressFraction: progressFraction,
          bearing: Number.isFinite(Number(vehicle.bearing))
            ? Number(vehicle.bearing) : 0,
          sequence: index
        });
      });
      for (const id of state.vehicleStates.keys()) {
        if (!currentIds.has(id)) state.vehicleStates.delete(id);
      }
      movingCount = Number.isFinite(Number(frame.n_moving))
        ? Number(frame.n_moving)
        : vehicles.filter(vehicle => !["charging", "queued"].includes(vehicle.state)).length;
      setText("moving-count", movingCount);
      setText("activity-summary",
        `${movingCount} moving · ${charging.length} charging · ${queuedCount} queued`);
    } else {
      state.vehicleStates.clear();
      setText("moving-count", unavailable);
      setText("activity-summary", unavailable);
    }
    state.positionStreamInterrupted = false;

    const chargingCount = frame.n_charging != null
      ? frame.n_charging
      : (Array.isArray(frame.charging) ? frame.charging.length : null);
    setText("charging-count", chargingCount);

    if (Array.isArray(frame.charging)) {
      const nextChargingStations = new Set();
      charging.forEach(point => {
        const matchingStation = state.stations.find(station => (
          (point.station_id != null
            && String(station.id) === String(point.station_id))
          || (point.e != null && (
            String(station.entity_id) === String(point.e)
            || String(station.id) === String(point.e)
          ))
          || (validCoordinates(point.lon, point.lat)
            && validCoordinates(station.lon, station.lat)
            && Math.abs(Number(point.lon) - Number(station.lon)) <= 0.00001
            && Math.abs(Number(point.lat) - Number(station.lat)) <= 0.00001)
        ));
        if (matchingStation) nextChargingStations.add(String(matchingStation.id));
      });
      const activityChanged = !state.stationActivityAvailable
        || nextChargingStations.size !== state.chargingStationIds.size
        || [...nextChargingStations].some(id => !state.chargingStationIds.has(id));
      state.stationActivityAvailable = true;
      state.chargingStationIds = nextChargingStations;
      if (activityChanged) {
        state.stationFeatures = stationFeatureCollection();
        setFeatureSource("twin-stations", state.stationFeatures);
        renderStationList();
        updateStationDetails();
      }

      if (previousPortStatus !== JSON.stringify(state.portStatus)) {
        renderStationList();
        updateStationDetails();
        renderEnergySummary();
      }
    } else {
      const hadActivity = state.stationActivityAvailable || state.chargingStationIds.size > 0;
      state.stationActivityAvailable = false;
      state.chargingStationIds.clear();
      if (hadActivity) {
        state.stationFeatures = stationFeatureCollection();
        setFeatureSource("twin-stations", state.stationFeatures);
        renderStationList();
        updateStationDetails();
      }
    }

    const routeVehicles = Array.from(state.vehicleStates.values())
      .filter(vehicle => vehicle.route);
    state.routeFeatures = routeFeatureCollection(
      routeVehicles.map(vehicle => vehicle.route),
      routeVehicles,
      receivedAt
    );
    setFeatureSource("twin-routes", state.routeFeatures);
    setFeatureSource("twin-charging", {
      type: "FeatureCollection",
      features: charging.filter(point => (
        validCoordinates(point.lon, point.lat)
      )).map(point => ({
        type: "Feature",
        properties: { entity: point.e == null ? "" : String(point.e) },
        geometry: { type: "Point", coordinates: [Number(point.lon), Number(point.lat)] }
      }))
    });

    if (frame.sim_time) updateSimulationClock(frame.sim_time);
    $("map-message").textContent = vehicles === null
      ? "Position details unavailable in latest frame"
      : `${movingCount} moving · ${charging.length} charging · ${queuedCount} queued`;
    state.receivedData = true;
    state.positionFrameReceived = true;
    markCurrentSocketSynchronized();
  }

  function positionAt(vehicle, now) {
    return poseAt(vehicle, now).position;
  }

  function progressAt(vehicle, now) {
    if (!vehicle || vehicle.fromProgressFraction === null
      || vehicle.toProgressFraction === null) return null;
    if (!vehicle.duration) return vehicle.toProgressFraction;
    const progress = clamp((now - vehicle.startedAt) / vehicle.duration, 0, 1);
    return vehicle.fromProgressFraction
      + (vehicle.toProgressFraction - vehicle.fromProgressFraction) * progress;
  }

  function poseAt(vehicle, now) {
    if (vehicle.state === "charging" || vehicle.state === "queued") {
      return { position: vehicle.to, bearing: vehicle.bearing };
    }
    const fraction = progressAt(vehicle, now);
    if (vehicle.route && fraction !== null) {
      return routePoseAt(vehicle.route, fraction);
    }
    if (!vehicle.duration) {
      return { position: vehicle.to, bearing: vehicle.bearing };
    }
    const progress = clamp((now - vehicle.startedAt) / vehicle.duration, 0, 1);
    const position = [
      vehicle.from[0] + (vehicle.to[0] - vehicle.from[0]) * progress,
      vehicle.from[1] + (vehicle.to[1] - vehicle.from[1]) * progress
    ];
    return {
      position,
      bearing: bearingBetween(vehicle.from, vehicle.to)
    };
  }

  function routePoseAt(route, fraction) {
    if (!route || route.length < 2) {
      return { position: route && route[0] ? route[0] : [0, 0], bearing: 0 };
    }
    const segmentLengths = [];
    let totalLength = 0;
    for (let index = 0; index < route.length - 1; index += 1) {
      const length = distanceMeters(route[index], route[index + 1]);
      segmentLengths.push(length);
      totalLength += length;
    }
    if (totalLength <= 0) return { position: route[0], bearing: 0 };
    let remaining = clamp(fraction, 0, 1) * totalLength;
    for (let index = 0; index < segmentLengths.length; index += 1) {
      const length = segmentLengths[index];
      if (length <= 0) continue;
      if (remaining <= length || index === segmentLengths.length - 1) {
        const ratio = clamp(remaining / length, 0, 1);
        const start = route[index];
        const end = route[index + 1];
        return {
          position: [
            start[0] + (end[0] - start[0]) * ratio,
            start[1] + (end[1] - start[1]) * ratio
          ],
          bearing: bearingBetween(start, end)
        };
      }
      remaining -= length;
    }
    return {
      position: route[route.length - 1],
      bearing: bearingBetween(route[route.length - 2], route[route.length - 1])
    };
  }

  function distanceMeters(start, end) {
    const radius = 6371000;
    const radians = Math.PI / 180;
    const latitude1 = start[1] * radians;
    const latitude2 = end[1] * radians;
    const deltaLatitude = latitude2 - latitude1;
    const deltaLongitude = (end[0] - start[0]) * radians;
    const haversine = Math.sin(deltaLatitude / 2) ** 2
      + Math.cos(latitude1) * Math.cos(latitude2)
        * Math.sin(deltaLongitude / 2) ** 2;
    return 2 * radius * Math.asin(Math.min(1, Math.sqrt(haversine)));
  }

  function bearingBetween(from, to) {
    const radians = Math.PI / 180;
    const lat1 = from[1] * radians;
    const lat2 = to[1] * radians;
    const deltaLon = (to[0] - from[0]) * radians;
    const y = Math.sin(deltaLon) * Math.cos(lat2);
    const x = Math.cos(lat1) * Math.sin(lat2)
      - Math.sin(lat1) * Math.cos(lat2) * Math.cos(deltaLon);
    return (Math.atan2(y, x) * 180 / Math.PI + 360) % 360;
  }

  function routeCoordinates(route) {
    if (!Array.isArray(route) || route.length < 2) return null;
    const coordinates = route.filter(point => (
      Array.isArray(point) && point.length >= 2
      && validCoordinates(point[0], point[1])
    )).map(point => [Number(point[0]), Number(point[1])]);
    return coordinates.length >= 2 ? coordinates : null;
  }

  function routeFeatureCollection(routes, vehicles, now) {
    const features = [];
    const routesMatchVehicles = Array.isArray(vehicles) && routes.length === vehicles.length;
    routes.forEach((route, index) => {
      const coordinates = routeCoordinates(route);
      if (!coordinates) return;
      const vehicle = routesMatchVehicles ? vehicles[index] : null;
      const id = vehicle && vehicle.id != null ? String(vehicle.id) : null;
      const movingVehicle = id ? state.vehicleStates.get(id) : null;
      if (!movingVehicle || ["charging", "queued"].includes(movingVehicle.state)) return;

      const position = positionAt(movingVehicle, now);
      const nearestIndex = coordinates.reduce((bestIndex, coordinate, coordinateIndex) => {
        const best = coordinates[bestIndex];
        const candidateDistance = (coordinate[0] - position[0]) ** 2
          + (coordinate[1] - position[1]) ** 2;
        const bestDistance = (best[0] - position[0]) ** 2
          + (best[1] - position[1]) ** 2;
        return candidateDistance < bestDistance ? coordinateIndex : bestIndex;
      }, 0);
      const properties = {
        vehicle_id: id,
        kind: movingVehicle.kind === "out" ? "out" : "in",
        state: movingVehicle.state
      };
      const progressed = coordinates.slice(0, nearestIndex + 1);
      const remaining = coordinates.slice(nearestIndex);
      if (progressed.length >= 2) {
        features.push({
          type: "Feature",
          properties: { ...properties, route_status: "active" },
          geometry: { type: "LineString", coordinates: progressed }
        });
      }
      if (remaining.length >= 2) {
        features.push({
          type: "Feature",
          properties: { ...properties, route_status: "inactive" },
          geometry: { type: "LineString", coordinates: remaining }
        });
      }
    });
    return { type: "FeatureCollection", features };
  }

  function updateVehicleSource(now) {
    const features = [];
    state.vehicleStates.forEach(vehicle => {
      const pose = poseAt(vehicle, now);
      const [lon, lat] = pose.position;
      features.push({
        type: "Feature",
        id: vehicle.id,
        properties: {
          id: vehicle.id,
          entity: vehicle.entity,
          kind: vehicle.kind === "out" ? "out" : "in",
          state: vehicle.state,
          station_id: vehicle.stationId,
          bearing: pose.bearing
        },
        geometry: { type: "Point", coordinates: [lon, lat] }
      });
    });
    setFeatureSource("twin-vehicles", { type: "FeatureCollection", features });
  }

  function canvasAnchor(elementId, stageRect) {
    const element = $(elementId);
    if (!element) return null;
    const rect = element.getBoundingClientRect();
    return [
      rect.left - stageRect.left + rect.width / 2,
      rect.top - stageRect.top + rect.height / 2
    ];
  }

  function quadraticPoint(start, control, end, progress) {
    const inverse = 1 - progress;
    return [
      inverse * inverse * start[0] + 2 * inverse * progress * control[0]
        + progress * progress * end[0],
      inverse * inverse * start[1] + 2 * inverse * progress * control[1]
        + progress * progress * end[1]
    ];
  }

  function drawEnergyLink(context, start, control, end, color, width, opacity, dash, glow = 0) {
    context.beginPath();
    context.moveTo(start[0], start[1]);
    context.quadraticCurveTo(control[0], control[1], end[0], end[1]);
    context.strokeStyle = color;
    context.lineWidth = width;
    context.globalAlpha = opacity;
    context.setLineDash(dash);
    context.shadowColor = color;
    context.shadowBlur = glow;
    context.stroke();
    context.shadowBlur = 0;
  }

  function resizeEnergyCanvas(stageRect) {
    const canvas = $("energy-flow-canvas");
    const scale = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.max(0, Math.round(stageRect.width * scale));
    const height = Math.max(0, Math.round(stageRect.height * scale));
    if (canvas.width !== width || canvas.height !== height || state.canvasScale !== scale) {
      canvas.width = width;
      canvas.height = height;
      state.canvasScale = scale;
    }
    return canvas.getContext("2d");
  }

  function drawEnergyParticles(context, start, control, end, amount, phase, speed, opacity, color, now) {
    if (!(amount > 0)) return;
    const count = Math.min(5, Math.max(1, Math.ceil(amount / 20)));
    context.setLineDash([]);
    context.fillStyle = color;
    context.shadowColor = color;
    context.shadowBlur = 8;
    context.globalAlpha = opacity;
    for (let index = 0; index < count; index += 1) {
      const progress = (now / 1000 * speed + phase + index / count) % 1;
      const [x, y] = quadraticPoint(start, control, end, progress);
      context.beginPath();
      context.arc(x, y, 2.2 + Math.min(1.4, amount / 100), 0, Math.PI * 2);
      context.fill();
    }
    context.shadowBlur = 0;
  }

  function drawEnergyNetwork(now) {
    if (!state.mapReady || !state.energyVisible || document.hidden) return;
    const stage = $("map");
    const stageRect = stage.getBoundingClientRect();
    if (!stageRect.width || !stageRect.height) return;
    const context = resizeEnergyCanvas(stageRect);
    if (!context) return;
    const scale = state.canvasScale;
    context.setTransform(scale, 0, 0, scale, 0, 0);
    context.clearRect(0, 0, stageRect.width, stageRect.height);
    if (state.connectionState !== "connected") return;

    const networkStageRect = $("map").parentElement.getBoundingClientRect();
    const renewableAnchor = canvasAnchor("renewable-source", networkStageRect);
    const gridAnchor = canvasAnchor("grid-source", networkStageRect);
    if (!renewableAnchor || !gridAnchor) return;

    const mapRect = map.getContainer().getBoundingClientRect();
    const mapOffset = [mapRect.left - networkStageRect.left, mapRect.top - networkStageRect.top];
    const energy = state.energyData;
    const selectedId = state.selectedStationId;
    const hasSelection = selectedId !== null;
    const selectedBlend = clamp((now - state.selectionChangedAt) / 320, 0, 1);
    const sources = [
      { key: "renewable", anchor: renewableAnchor, color: "#77e4a4", selectedColor: "#a6f2bf" },
      { key: "grid", anchor: gridAnchor, color: "#e5a15e", selectedColor: "#ffd09a" }
    ];

    state.stations.forEach((station, stationIndex) => {
      if (!validCoordinates(station.lon, station.lat)) return;
      const projected = map.project([Number(station.lon), Number(station.lat)]);
      const endpoint = [projected.x + mapOffset[0], projected.y + mapOffset[1]];
      const stationId = String(station.id);
      const isSelected = stationId === selectedId;
      const selectionOpacity = hasSelection
        ? (isSelected ? 0.28 + 0.72 * selectedBlend : 0.08)
        : 0.72;
      sources.forEach((source, sourceIndex) => {
        const start = source.anchor;
        const bend = ((stationIndex % 3) - 1) * 13 + (sourceIndex === 0 ? -12 : 12);
        const control = [
          (start[0] + endpoint[0]) / 2 + (sourceIndex === 0 ? -9 : 9),
          (start[1] + endpoint[1]) / 2 + bend
        ];
        const actualRow = energy && energy.completedStep
          ? energy.stationEnergyByStation.get(stationId) : null;
        const plannedRow = energy && energy.plannedByStation.get(stationId);
        const amount = actualRow
          ? (source.key === "renewable" ? actualRow.renewableUsed : actualRow.gridUsed)
          : null;
        const plannedAmount = plannedRow ? plannedRow[source.key] : null;
        const color = isSelected ? source.selectedColor : source.color;

        drawEnergyLink(
          context, start, control, endpoint, source.color, 0.85,
          hasSelection ? (isSelected ? 0.2 : 0.045) : 0.11, [2, 6]
        );
        if (plannedAmount !== null && plannedAmount > 0) {
          drawEnergyLink(
            context, start, control, endpoint, color,
            isSelected ? 2 : 1.1,
            (isSelected ? 0.72 : hasSelection ? 0.1 : 0.34) * selectionOpacity,
            [5, 5]
          );
        }
        if (amount !== null && amount > 0) {
          const opacity = (isSelected ? 0.94 : hasSelection ? 0.12 : 0.62)
            * selectionOpacity;
          drawEnergyLink(
            context, start, control, endpoint, color,
            isSelected ? 2.7 : 1.45, opacity, [], isSelected ? 9 : 5
          );
          const speed = 0.14 + 0.44 * amount / (amount + 35);
          const phase = stationIndex * 0.137 + sourceIndex * 0.29;
          drawEnergyParticles(
            context, start, control, endpoint, amount, phase, speed,
            opacity, color, now
          );
        }
      });
      context.globalAlpha = 1;
      context.beginPath();
      context.arc(endpoint[0], endpoint[1], isSelected ? 3.6 : 2.7, 0, Math.PI * 2);
      context.fillStyle = isSelected ? "#eafff5" : "#75d9bd";
      context.strokeStyle = "#0a1920";
      context.lineWidth = 1.5;
      context.fill();
      context.stroke();
    });
    context.globalAlpha = 1;
    context.setLineDash([]);
  }

  function animationFrame(now) {
    state.animationFrame = null;
    if (state.destroyed || document.hidden) return;
    if (now - state.lastRenderAt >= 33) {
      state.lastRenderAt = now;
      updateVehicleSource(now);
      drawEnergyNetwork(now);
    }
    state.animationFrame = window.requestAnimationFrame(animationFrame);
  }

  function startAnimationLoop() {
    if (!state.mapReady || state.destroyed || document.hidden
      || state.animationFrame !== null) return;
    state.animationFrame = window.requestAnimationFrame(animationFrame);
  }

  function onHour(frame) {
    if (state.simulationError) return;
    const incomingStatus = isRecord(frame.completed_status) ? frame.completed_status : null;
    const incomingStrategy = incomingStatus && incomingStatus.strategy
      || frame.strategy || frame.controller
      || (frame.allocation && frame.allocation.strategy);
    if (state.awaitingStrategyFrame) {
      if (!incomingStatus || incomingStatus.available !== false
        || (state.completedStatus && incomingStrategy !== state.completedStatus.strategy)) {
        return;
      }
      state.awaitingStrategyFrame = false;
    } else if (state.completedStatus && incomingStrategy
      && incomingStrategy !== state.completedStatus.strategy) {
      return;
    }
    state.hour = frame;
    state.portStatus = isRecord(frame.port_status) ? frame.port_status : state.portStatus;
    if (incomingStatus) state.completedStatus = incomingStatus;
    state.energyData = extractEnergyData(frame);
    state.hourFrameReceived = true;
    state.infrastructureFeatures = infrastructureFeatureCollection();
    setFeatureSource("twin-infrastructure", state.infrastructureFeatures);
    updateForecastMetadata(frame.model_metadata);
    const strategy = frame.strategy || frame.controller
      || (frame.allocation && frame.allocation.strategy);
    if (strategy) {
      setText("strategy-name", strategyLabel(strategy));
      setText("top-strategy", strategyLabel(strategy));
      $("strategy-control").value = strategy;
    }
    const hourSiteByEntity = new Map(
      (Array.isArray(frame.sites) ? frame.sites : [])
        .map(site => [String(site.entity_id), site])
    );
    state.siteFeatures = {
      type: "FeatureCollection",
      features: state.sites.filter(site => (
        validCoordinates(site.lon, site.lat)
      )).map(site => {
        const hourly = hourSiteByEntity.get(String(site.entity_id));
        return {
          type: "Feature",
          properties: {
            entity_id: String(site.entity_id || ""),
            label: String(site.label || site.entity_id || "Demand site"),
            actual: hourly && Number.isFinite(Number(hourly.kwh_actual))
              ? Number(hourly.kwh_actual) : null,
            forecast: hourly && Number.isFinite(Number(hourly.kwh_pred))
              ? Number(hourly.kwh_pred) : null
          },
          geometry: { type: "Point", coordinates: [Number(site.lon), Number(site.lat)] }
        };
      })
    };
    setFeatureSource("twin-sites", state.siteFeatures);
    renderEnergySummary();
    renderStationList();
    updateStationDetails();
    if (frame.sim_hour) updateSimulationClock(frame.sim_hour);
    state.receivedData = true;
    markCurrentSocketSynchronized();
  }

  function updateSimulationClock(timestamp) {
    const date = new Date(timestamp);
    if (!Number.isFinite(date.getTime())) return;
    const value = date.toISOString().replace("T", "  ").replace(/\.\d{3}Z$/, " UTC");
    setText("top-clock", value);
    setText("timeline-clock", value);
    setText("timeline-hour-label", `Hour ${date.toISOString().slice(11, 16)} UTC`);
    const progress = ((date.getUTCMinutes() * 60 + date.getUTCSeconds()) / 3600) * 100;
    $("timeline-progress").style.width = `${progress}%`;
    $("timeline-track").setAttribute("aria-valuenow", String(Math.round(progress)));
  }

  function onStrategy(frame) {
    const strategy = frame.strategy || frame.allocation_strategy || frame.controller;
    if (!strategy) return;
    state.completedStatus = isRecord(frame.completed_status)
      ? frame.completed_status
      : { available: false, state: "waiting", strategy, time_step: null };
    state.hour = null;
    state.energyData = null;
    state.awaitingStrategyFrame = true;
    $("strategy-control").value = strategy;
    setText("strategy-name", strategyLabel(strategy));
    setText("top-strategy", strategyLabel(strategy));
    renderStationList();
    updateStationDetails();
    renderEnergySummary();
  }

  function onError(frame) {
    const message = frame.message || "Simulation reported an error.";
    state.simulationError = true;
    state.synchronizedFrameReceived = false;
    state.positionFrameReceived = false;
    state.hourFrameReceived = false;
    setConnectionState("error");
    clearLiveMapData();
    $("map-message").textContent = message;
  }

  function onStatus(frame) {
    if (frame.status !== "running") return;
    state.simulationError = false;
    if (state.initializationReceived && state.synchronizedFrameReceived
      && !state.socketError
      && state.socket && state.socket.readyState === WebSocket.OPEN) {
      state.hasEverConnected = true;
      setConnectionState("connected");
    }
    $("map-message").textContent = "Simulation recovered · MAPPO active";
  }

  function handleMessage(event) {
    let frame;
    try {
      frame = JSON.parse(event.data);
    } catch (error) {
      console.error("Could not parse simulation WebSocket message:", error);
      state.simulationError = true;
      state.synchronizedFrameReceived = false;
      state.positionFrameReceived = false;
      state.hourFrameReceived = false;
      setConnectionState("error");
      clearLiveMapData();
      if (state.socket) {
        state.socketError = true;
        state.socket.close();
      }
      return;
    }
    if (!frame || typeof frame.type !== "string") return;
    switch (frame.type) {
      case "hello":
        onHello(frame);
        break;
      case "positions":
        onPositions(frame);
        break;
      case "hour":
        onHour(frame);
        break;
      case "strategy":
        onStrategy(frame);
        break;
      case "error":
        onError(frame);
        break;
      case "status":
        onStatus(frame);
        break;
      default:
        break;
    }
  }

  function connect() {
    if (state.destroyed) return;
    if (state.socket && (
      state.socket.readyState === WebSocket.CONNECTING
      || state.socket.readyState === WebSocket.OPEN
    )) return;
    if (state.reconnectTimer !== null) {
      window.clearTimeout(state.reconnectTimer);
      state.reconnectTimer = null;
    }
    state.initializationReceived = false;
    state.synchronizedFrameReceived = false;
    state.positionFrameReceived = false;
    state.hourFrameReceived = false;
    state.hourlySyncRequired = false;
    state.socketError = false;
    const scheme = window.location.protocol === "https:" ? "wss:" : "ws:";
    const socket = new WebSocket(`${scheme}//${window.location.host}/ws`);
    state.socket = socket;
    setConnectionState(state.hasEverConnected ? "reconnecting" : "connecting");

    socket.onopen = () => {
      if (state.socket !== socket) return;
      if (state.reconnectTimer !== null) {
        window.clearTimeout(state.reconnectTimer);
        state.reconnectTimer = null;
      }
    };
    socket.onmessage = event => {
      if (state.socket === socket) handleMessage(event);
    };
    socket.onerror = () => {
      if (state.socket !== socket) return;
      state.socketError = true;
      setConnectionState("error");
      socket.close();
    };
    socket.onclose = () => {
      if (state.socket !== socket) return;
      state.socket = null;
      state.initializationReceived = false;
      state.synchronizedFrameReceived = false;
      state.positionFrameReceived = false;
      state.hourFrameReceived = false;
      state.hourlySyncRequired = false;
      clearLiveMapData();
      setConnectionState(state.hasEverConnected
        ? "reconnecting"
        : state.socketError ? "error" : "disconnected");
      $("map-message").textContent = state.hasEverConnected
        ? "Connection lost · waiting for fresh positions"
        : "Waiting for simulation connection";
      if (!state.destroyed && state.reconnectTimer === null) {
        state.reconnectTimer = window.setTimeout(() => {
          state.reconnectTimer = null;
          connect();
        }, 1500);
      }
    };
  }

  async function changeStrategy() {
    const select = $("strategy-control");
    const strategy = select.value;
    select.disabled = true;
    try {
      const response = await fetch("/api/allocation-strategy", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ strategy })
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.detail || `HTTP ${response.status}`);
      onStrategy(result);
    } catch (error) {
      $("map-message").textContent = `Could not change strategy: ${error.message}`;
      const current = state.hello
        && (state.hello.allocation_strategy || state.hello.strategy);
      if (current) select.value = current;
    } finally {
      select.disabled = false;
    }
  }

  const toggleEnergyNetwork = () => {
    state.energyVisible = !state.energyVisible;
    $("energy-network").dataset.visible = String(state.energyVisible);
    $("energy-toggle").setAttribute("aria-pressed", String(state.energyVisible));
    $("energy-toggle").textContent = state.energyVisible ? "Links on" : "Links off";
  };
  const toggleInfrastructure = () => {
    state.infrastructureVisible = !state.infrastructureVisible;
    ["twin-infrastructure-feeders", "twin-infrastructure-generation",
      "twin-infrastructure-flow", "twin-infrastructure-assets"].forEach(layerId => {
      if (map.getLayer(layerId)) {
        map.setLayoutProperty(
          layerId,
          "visibility",
          state.infrastructureVisible ? "visible" : "none"
        );
      }
    });
    $("infrastructure-toggle").setAttribute(
      "aria-pressed", String(state.infrastructureVisible)
    );
    $("infrastructure-toggle").textContent = state.infrastructureVisible
      ? "Infrastructure on" : "Infrastructure off";
  };
  const handleVisibilityChange = () => {
    if (document.hidden) {
      if (state.animationFrame !== null) {
        window.cancelAnimationFrame(state.animationFrame);
        state.animationFrame = null;
      }
    } else {
      startAnimationLoop();
    }
  };

  $("strategy-control").addEventListener("change", changeStrategy);
  $("energy-toggle").addEventListener("click", toggleEnergyNetwork);
  $("infrastructure-toggle").addEventListener("click", toggleInfrastructure);
  document.addEventListener("visibilitychange", handleVisibilityChange);
  window.addEventListener("beforeunload", () => {
    state.destroyed = true;
    if (state.reconnectTimer !== null) window.clearTimeout(state.reconnectTimer);
    if (state.mapFallbackTimer !== null) window.clearTimeout(state.mapFallbackTimer);
    if (state.animationFrame !== null) window.cancelAnimationFrame(state.animationFrame);
    window.removeEventListener("resize", handleResize);
    document.removeEventListener("visibilitychange", handleVisibilityChange);
    $("energy-toggle").removeEventListener("click", toggleEnergyNetwork);
    $("infrastructure-toggle").removeEventListener("click", toggleInfrastructure);
    if (state.stationPopup) state.stationPopup.remove();
    if (state.socket) state.socket.close();
    if (state.mapReady) map.remove();
  });
  connect();
})();
