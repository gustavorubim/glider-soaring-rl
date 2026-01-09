/**
 * Florida Soaring - Flight Viewer
 * Interactive Three.js visualization for flight tracks and thermal detection
 */

// Global state
let flightData = null;
let mapScene, mapCamera, mapRenderer;
let profileCtx;
let selectedThermal = null;
let currentTimeIndex = null;

// Map interaction state
let mapState = {
    zoom: 1,
    panX: 0,
    panY: 0,
    isDragging: false,
    lastMouseX: 0,
    lastMouseY: 0,
    baseRange: 10000,
    centerX: 0,
    centerY: 0
};

// Colors
const COLORS = {
    track: 0x4fc3f7,
    thermal: 0xff9800,
    circle: 0x4caf50,
    circleOutline: 0x2e7d32,
    center: 0xff5722,
    radiusLine: 0xffeb3b,
    glider: 0xffffff,
    grid: 0x333344,
    task: 0xe91e63,
    taskFill: 0xe91e63,
    climb: '#4caf50',
    sink: '#f44336',
    neutral: '#4fc3f7'
};

// Coordinate conversion
function latLonToLocal(lat, lon, origin) {
    const R = 6371000;
    const x = (lon - origin.lon) * Math.PI / 180 * R * Math.cos(origin.lat * Math.PI / 180);
    const y = (lat - origin.lat) * Math.PI / 180 * R;
    return { x, y };
}

// Initialize Three.js scene for map view
function initMapView() {
    const container = document.getElementById('map-view');
    const width = container.clientWidth;
    const height = container.clientHeight;

    mapScene = new THREE.Scene();
    mapScene.background = new THREE.Color(0x0f0f1a);

    // Orthographic camera for top-down view
    const aspect = width / height;
    const frustumSize = 10000;
    mapCamera = new THREE.OrthographicCamera(
        -frustumSize * aspect / 2, frustumSize * aspect / 2,
        frustumSize / 2, -frustumSize / 2,
        0.1, 100000
    );
    mapCamera.position.set(0, 0, 1000);
    mapCamera.lookAt(0, 0, 0);

    mapRenderer = new THREE.WebGLRenderer({
        canvas: document.getElementById('map-canvas'),
        antialias: true
    });
    mapRenderer.setSize(width, height);
    mapRenderer.setPixelRatio(window.devicePixelRatio);

    // Setup map interaction handlers
    setupMapInteraction();
}

// Setup mouse interaction for zoom/pan
function setupMapInteraction() {
    const canvas = document.getElementById('map-canvas');

    // Mouse wheel zoom
    canvas.addEventListener('wheel', (e) => {
        e.preventDefault();
        const zoomFactor = e.deltaY > 0 ? 1.1 : 0.9;
        mapState.zoom *= zoomFactor;
        mapState.zoom = Math.max(0.1, Math.min(10, mapState.zoom));
        updateMapCamera();
        renderTrack();
    }, { passive: false });

    // Mouse drag pan
    canvas.addEventListener('mousedown', (e) => {
        if (e.button === 0) {
            mapState.isDragging = true;
            mapState.lastMouseX = e.clientX;
            mapState.lastMouseY = e.clientY;
            canvas.style.cursor = 'grabbing';
        }
    });

    canvas.addEventListener('mousemove', (e) => {
        if (mapState.isDragging) {
            const dx = e.clientX - mapState.lastMouseX;
            const dy = e.clientY - mapState.lastMouseY;

            // Convert pixel movement to world coordinates
            const container = document.getElementById('map-view');
            const scale = (mapState.baseRange * mapState.zoom) / container.clientWidth;

            mapState.panX -= dx * scale;
            mapState.panY += dy * scale;

            mapState.lastMouseX = e.clientX;
            mapState.lastMouseY = e.clientY;

            updateMapCamera();
            renderTrack();
        }
    });

    canvas.addEventListener('mouseup', () => {
        mapState.isDragging = false;
        canvas.style.cursor = 'grab';
    });

    canvas.addEventListener('mouseleave', () => {
        mapState.isDragging = false;
        canvas.style.cursor = 'grab';
    });

    // Set initial cursor
    canvas.style.cursor = 'grab';

    // Double-click to reset view
    canvas.addEventListener('dblclick', () => {
        mapState.zoom = 1;
        mapState.panX = 0;
        mapState.panY = 0;
        updateMapCamera();
        renderTrack();
    });
}

// Update camera based on pan/zoom state
function updateMapCamera() {
    const container = document.getElementById('map-view');
    const aspect = container.clientWidth / container.clientHeight;
    const range = mapState.baseRange * mapState.zoom;

    mapCamera.left = -range * aspect / 2;
    mapCamera.right = range * aspect / 2;
    mapCamera.top = range / 2;
    mapCamera.bottom = -range / 2;

    const camX = mapState.centerX + mapState.panX;
    const camY = mapState.centerY + mapState.panY;
    mapCamera.position.set(camX, camY, 1000);
    mapCamera.lookAt(camX, camY, 0);
    mapCamera.updateProjectionMatrix();
}

// Initialize 2D canvas for profile view
function initProfileView() {
    const canvas = document.getElementById('profile-canvas');
    const container = document.getElementById('profile-view');
    canvas.width = container.clientWidth;
    canvas.height = container.clientHeight;
    profileCtx = canvas.getContext('2d');
}

// Clear the map scene (keep grid)
function clearMapScene() {
    const toRemove = [];
    mapScene.traverse(obj => {
        if (obj.type !== 'Scene' && obj.type !== 'GridHelper') {
            toRemove.push(obj);
        }
    });
    toRemove.forEach(obj => {
        if (obj.parent) obj.parent.remove(obj);
        if (obj.geometry) obj.geometry.dispose();
        if (obj.material) {
            if (Array.isArray(obj.material)) {
                obj.material.forEach(m => m.dispose());
            } else {
                obj.material.dispose();
            }
        }
    });
}

// Create a circle with center point and radius line
function createThermalCircle(centerX, centerY, radius, isSelected, idx) {
    const group = new THREE.Group();

    // Circle outline (ring)
    const segments = 64;
    const circlePoints = [];
    for (let i = 0; i <= segments; i++) {
        const theta = (i / segments) * Math.PI * 2;
        circlePoints.push(new THREE.Vector3(
            centerX + radius * Math.cos(theta),
            centerY + radius * Math.sin(theta),
            0
        ));
    }
    const circleGeom = new THREE.BufferGeometry().setFromPoints(circlePoints);
    const circleMat = new THREE.LineBasicMaterial({
        color: isSelected ? 0xffffff : COLORS.circle,
        linewidth: 2
    });
    const circleLine = new THREE.Line(circleGeom, circleMat);
    group.add(circleLine);

    // Semi-transparent fill
    const fillGeom = new THREE.CircleGeometry(radius, segments);
    const fillMat = new THREE.MeshBasicMaterial({
        color: isSelected ? 0xffffff : COLORS.circle,
        transparent: true,
        opacity: 0.15,
        side: THREE.DoubleSide
    });
    const fillMesh = new THREE.Mesh(fillGeom, fillMat);
    fillMesh.position.set(centerX, centerY, -0.5);
    group.add(fillMesh);

    // Center point (larger, distinct)
    const centerGeom = new THREE.CircleGeometry(Math.max(30, radius * 0.1), 16);
    const centerMat = new THREE.MeshBasicMaterial({
        color: isSelected ? 0xffffff : COLORS.center
    });
    const centerMesh = new THREE.Mesh(centerGeom, centerMat);
    centerMesh.position.set(centerX, centerY, 1);
    group.add(centerMesh);

    // Radius line from center to edge
    const radiusPoints = [
        new THREE.Vector3(centerX, centerY, 0.5),
        new THREE.Vector3(centerX + radius, centerY, 0.5)
    ];
    const radiusGeom = new THREE.BufferGeometry().setFromPoints(radiusPoints);
    const radiusMat = new THREE.LineDashedMaterial({
        color: isSelected ? 0xffffff : COLORS.radiusLine,
        dashSize: 20,
        gapSize: 10
    });
    const radiusLine = new THREE.Line(radiusGeom, radiusMat);
    radiusLine.computeLineDistances();
    group.add(radiusLine);

    // Radius label (as a small marker at the end)
    const endMarkerGeom = new THREE.CircleGeometry(15, 8);
    const endMarkerMat = new THREE.MeshBasicMaterial({
        color: isSelected ? 0xffffff : COLORS.radiusLine
    });
    const endMarker = new THREE.Mesh(endMarkerGeom, endMarkerMat);
    endMarker.position.set(centerX + radius, centerY, 0.5);
    group.add(endMarker);

    return group;
}

// Draw task triangle/polygon
function drawTaskPolygon(taskWaypoints, origin) {
    if (!taskWaypoints || taskWaypoints.length < 2) return null;

    const group = new THREE.Group();

    // Convert waypoints to local coordinates
    const points = taskWaypoints.map(wp => {
        const local = latLonToLocal(wp.lat, wp.lon, origin);
        return new THREE.Vector3(local.x, local.y, 0);
    });

    // Close the polygon if it has 3+ points
    if (points.length >= 3) {
        points.push(points[0].clone());
    }

    // Draw polygon outline
    const lineGeom = new THREE.BufferGeometry().setFromPoints(points);
    const lineMat = new THREE.LineBasicMaterial({
        color: COLORS.task,
        linewidth: 3
    });
    const line = new THREE.Line(lineGeom, lineMat);
    line.position.z = 0.2;
    group.add(line);

    // Draw waypoint markers and labels
    taskWaypoints.forEach((wp, idx) => {
        const local = latLonToLocal(wp.lat, wp.lon, origin);

        // Waypoint marker (triangle or circle)
        const markerSize = 80;
        let markerGeom;
        if (idx === 0) {
            // Start - use triangle pointing up
            markerGeom = new THREE.CircleGeometry(markerSize, 3);
        } else if (idx === taskWaypoints.length - 1) {
            // Finish - use square (approximated with circle)
            markerGeom = new THREE.CircleGeometry(markerSize, 4);
        } else {
            // Turnpoint - use circle
            markerGeom = new THREE.CircleGeometry(markerSize, 16);
        }

        const markerMat = new THREE.MeshBasicMaterial({
            color: COLORS.task,
            transparent: true,
            opacity: 0.8
        });
        const marker = new THREE.Mesh(markerGeom, markerMat);
        marker.position.set(local.x, local.y, 0.3);
        group.add(marker);

        // Outer ring for visibility
        const ringGeom = new THREE.RingGeometry(markerSize * 1.2, markerSize * 1.4, 16);
        const ringMat = new THREE.MeshBasicMaterial({
            color: COLORS.task,
            side: THREE.DoubleSide
        });
        const ring = new THREE.Mesh(ringGeom, ringMat);
        ring.position.set(local.x, local.y, 0.3);
        group.add(ring);
    });

    return group;
}

// Render flight track
function renderTrack() {
    if (!flightData || !flightData.fixes || flightData.fixes.length === 0) return;

    clearMapScene();

    const fixes = flightData.fixes;
    const thermals = flightData.thermals || [];
    const taskWaypoints = flightData.task || [];

    // Compute origin (first fix)
    const origin = { lat: fixes[0].lat, lon: fixes[0].lon };

    // Convert all points to local coordinates
    const points = fixes.map(f => {
        const local = latLonToLocal(f.lat, f.lon, origin);
        return new THREE.Vector3(local.x, local.y, 0);
    });

    // Compute bounds for camera (only on first load)
    if (mapState.baseRange === 10000 || mapState.panX === 0 && mapState.panY === 0 && mapState.zoom === 1) {
        let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
        points.forEach(p => {
            minX = Math.min(minX, p.x);
            maxX = Math.max(maxX, p.x);
            minY = Math.min(minY, p.y);
            maxY = Math.max(maxY, p.y);
        });
        mapState.centerX = (minX + maxX) / 2;
        mapState.centerY = (minY + maxY) / 2;
        const rangeX = maxX - minX;
        const rangeY = maxY - minY;
        mapState.baseRange = Math.max(rangeX, rangeY) * 1.2;
        mapState.panX = 0;
        mapState.panY = 0;
        mapState.zoom = 1;
    }

    updateMapCamera();

    // Add grid
    const gridSize = mapState.baseRange * 2;
    const gridDivisions = 20;
    const gridHelper = new THREE.GridHelper(gridSize, gridDivisions, COLORS.grid, COLORS.grid);
    gridHelper.rotation.x = Math.PI / 2;
    gridHelper.position.set(mapState.centerX, mapState.centerY, -1);
    mapScene.add(gridHelper);

    // Draw task polygon first (underneath everything)
    if (document.getElementById('show-task') && document.getElementById('show-task').checked) {
        const taskGroup = drawTaskPolygon(taskWaypoints, origin);
        if (taskGroup) {
            mapScene.add(taskGroup);
        }
    }

    // Draw full track if enabled
    if (document.getElementById('show-track').checked) {
        const trackGeom = new THREE.BufferGeometry().setFromPoints(points);
        const trackMat = new THREE.LineBasicMaterial({ color: COLORS.track, linewidth: 1 });
        const trackLine = new THREE.Line(trackGeom, trackMat);
        mapScene.add(trackLine);
    }

    // Draw thermal segments
    if (document.getElementById('show-thermals').checked) {
        thermals.forEach((th, idx) => {
            const startIdx = findFixIndexByTime(th.start_t);
            const endIdx = findFixIndexByTime(th.end_t);
            if (startIdx >= 0 && endIdx >= 0) {
                const thermalPoints = points.slice(startIdx, endIdx + 1);
                if (thermalPoints.length > 1) {
                    const thermalGeom = new THREE.BufferGeometry().setFromPoints(thermalPoints);
                    const thermalMat = new THREE.LineBasicMaterial({
                        color: selectedThermal === idx ? 0xffffff : COLORS.thermal,
                        linewidth: 2
                    });
                    const thermalLine = new THREE.Line(thermalGeom, thermalMat);
                    thermalLine.position.z = 0.1;
                    mapScene.add(thermalLine);
                }
            }
        });
    }

    // Draw thermal circles with center and radius
    if (document.getElementById('show-circles').checked) {
        thermals.forEach((th, idx) => {
            const circleLocal = latLonToLocal(th.center_lat, th.center_lon, origin);
            const thermalCircle = createThermalCircle(
                circleLocal.x, circleLocal.y, th.radius_m,
                selectedThermal === idx, idx
            );
            mapScene.add(thermalCircle);
        });
    }

    // Draw glider position if time slider is used
    if (currentTimeIndex !== null && currentTimeIndex < points.length) {
        const gliderSize = Math.max(50, mapState.baseRange * 0.01);
        const gliderGeom = new THREE.CircleGeometry(gliderSize, 16);
        const gliderMat = new THREE.MeshBasicMaterial({ color: COLORS.glider });
        const gliderMesh = new THREE.Mesh(gliderGeom, gliderMat);
        gliderMesh.position.copy(points[currentTimeIndex]);
        gliderMesh.position.z = 2;
        mapScene.add(gliderMesh);

        // Glider trail (last 50 points)
        const trailStart = Math.max(0, currentTimeIndex - 50);
        const trailPoints = points.slice(trailStart, currentTimeIndex + 1);
        if (trailPoints.length > 1) {
            const trailGeom = new THREE.BufferGeometry().setFromPoints(trailPoints);
            const trailMat = new THREE.LineBasicMaterial({ color: 0xffffff, linewidth: 2 });
            const trailLine = new THREE.Line(trailGeom, trailMat);
            trailLine.position.z = 1.5;
            mapScene.add(trailLine);
        }
    }

    mapRenderer.render(mapScene, mapCamera);
}

// Find fix index by time
function findFixIndexByTime(t) {
    if (!flightData || !flightData.fixes) return -1;
    for (let i = 0; i < flightData.fixes.length; i++) {
        if (flightData.fixes[i].t >= t) return i;
    }
    return flightData.fixes.length - 1;
}

// Render altitude profile
function renderProfile() {
    if (!profileCtx || !flightData || !flightData.fixes) return;

    const canvas = profileCtx.canvas;
    const width = canvas.width;
    const height = canvas.height;
    const fixes = flightData.fixes;
    const thermals = flightData.thermals || [];

    // Clear canvas
    profileCtx.fillStyle = '#0f0f1a';
    profileCtx.fillRect(0, 0, width, height);

    if (fixes.length === 0) return;

    // Compute ranges
    const times = fixes.map(f => f.t);
    const alts = fixes.map(f => f.alt_m);
    const minT = Math.min(...times);
    const maxT = Math.max(...times);
    const minAlt = Math.min(...alts);
    const maxAlt = Math.max(...alts);

    const margin = { top: 20, right: 20, bottom: 30, left: 50 };
    const plotWidth = width - margin.left - margin.right;
    const plotHeight = height - margin.top - margin.bottom;

    const scaleX = t => margin.left + (t - minT) / (maxT - minT) * plotWidth;
    const scaleY = alt => height - margin.bottom - (alt - minAlt) / (maxAlt - minAlt + 1) * plotHeight;

    // Draw thermal bands
    profileCtx.globalAlpha = 0.3;
    thermals.forEach((th, idx) => {
        const x1 = scaleX(th.start_t);
        const x2 = scaleX(th.end_t);
        profileCtx.fillStyle = selectedThermal === idx ? '#ffffff' : '#ff9800';
        profileCtx.fillRect(x1, margin.top, x2 - x1, plotHeight);
    });
    profileCtx.globalAlpha = 1.0;

    // Draw grid
    profileCtx.strokeStyle = '#333344';
    profileCtx.lineWidth = 1;
    profileCtx.beginPath();
    for (let i = 0; i <= 5; i++) {
        const y = margin.top + (plotHeight / 5) * i;
        profileCtx.moveTo(margin.left, y);
        profileCtx.lineTo(width - margin.right, y);
    }
    profileCtx.stroke();

    // Draw altitude line colored by climb rate
    for (let i = 1; i < fixes.length; i++) {
        const climb = fixes[i].climb_rate || 0;
        if (climb > 0.5) {
            profileCtx.strokeStyle = COLORS.climb;
        } else if (climb < -0.5) {
            profileCtx.strokeStyle = COLORS.sink;
        } else {
            profileCtx.strokeStyle = COLORS.neutral;
        }
        profileCtx.lineWidth = 2;
        profileCtx.beginPath();
        profileCtx.moveTo(scaleX(fixes[i - 1].t), scaleY(fixes[i - 1].alt_m));
        profileCtx.lineTo(scaleX(fixes[i].t), scaleY(fixes[i].alt_m));
        profileCtx.stroke();
    }

    // Draw axes
    profileCtx.strokeStyle = '#666';
    profileCtx.lineWidth = 1;
    profileCtx.beginPath();
    profileCtx.moveTo(margin.left, margin.top);
    profileCtx.lineTo(margin.left, height - margin.bottom);
    profileCtx.lineTo(width - margin.right, height - margin.bottom);
    profileCtx.stroke();

    // Labels
    profileCtx.fillStyle = '#aaa';
    profileCtx.font = '11px sans-serif';
    profileCtx.textAlign = 'right';
    for (let i = 0; i <= 5; i++) {
        const alt = minAlt + (maxAlt - minAlt) * (5 - i) / 5;
        const y = margin.top + (plotHeight / 5) * i;
        profileCtx.fillText(Math.round(alt) + 'm', margin.left - 5, y + 4);
    }

    profileCtx.textAlign = 'center';
    const duration = maxT - minT;
    for (let i = 0; i <= 4; i++) {
        const t = minT + (duration / 4) * i;
        const x = scaleX(t);
        const mins = Math.floor(t / 60);
        const secs = Math.floor(t % 60);
        profileCtx.fillText(`${mins}:${secs.toString().padStart(2, '0')}`, x, height - 10);
    }

    // Draw current time marker
    if (currentTimeIndex !== null && currentTimeIndex < fixes.length) {
        const x = scaleX(fixes[currentTimeIndex].t);
        profileCtx.strokeStyle = '#ffffff';
        profileCtx.lineWidth = 2;
        profileCtx.beginPath();
        profileCtx.moveTo(x, margin.top);
        profileCtx.lineTo(x, height - margin.bottom);
        profileCtx.stroke();
    }
}

// Update flight info panel
function updateFlightInfo() {
    if (!flightData || !flightData.flight) return;

    const f = flightData.flight;
    const fixes = flightData.fixes || [];
    const thermals = flightData.thermals || [];
    const taskWaypoints = flightData.task || [];
    const contest = flightData.contest || null;

    document.getElementById('flight-info').style.display = 'block';
    document.getElementById('thermals-section').style.display = 'block';

    const duration = fixes.length > 0 ? fixes[fixes.length - 1].t : 0;
    const maxAlt = fixes.length > 0 ? Math.max(...fixes.map(f => f.alt_m)) : 0;

    let contestInfo = '';
    if (contest) {
        contestInfo = `
            <div style="margin-top: 8px; padding: 8px; background: #1a2744; border-radius: 4px;">
                <div><strong>${contest.name.toUpperCase()}</strong></div>
                <div><span>Distance:</span> ${contest.distance.toFixed(1)} km</div>
                <div><span>Speed:</span> ${contest.speed.toFixed(1)} km/h</div>
                <div><span>Points:</span> ${contest.points.toFixed(1)}</div>
            </div>
        `;
    }

    document.getElementById('flight-details').innerHTML = `
        <div><span>Date:</span> ${f.date || 'Unknown'}</div>
        <div><span>Pilot:</span> ${f.pilot || 'Unknown'}</div>
        <div><span>Duration:</span> ${Math.floor(duration / 60)} min</div>
        <div><span>Max altitude:</span> ${Math.round(maxAlt)} m</div>
        <div><span>Fixes:</span> ${fixes.length}</div>
        <div><span>Thermals:</span> ${thermals.length}</div>
        ${contestInfo}
    `;

    // Thermal list
    const thermalList = document.getElementById('thermal-list');
    thermalList.innerHTML = '';
    thermals.forEach((th, idx) => {
        const div = document.createElement('div');
        div.className = 'thermal-item' + (selectedThermal === idx ? ' selected' : '');
        const climbClass = th.avg_climb > 0 ? 'climb' : 'sink';
        div.innerHTML = `
            <div><strong>Thermal ${idx + 1}</strong> (${th.direction > 0 ? 'R' : 'L'})</div>
            <div>Climb: <span class="${climbClass}">${th.avg_climb.toFixed(1)} m/s</span></div>
            <div>Gain: ${Math.round(th.net_gain)}m | Radius: ${Math.round(th.radius_m)}m</div>
            <div>Turns: ${th.turns.toFixed(1)}</div>
        `;
        div.addEventListener('click', () => {
            selectedThermal = selectedThermal === idx ? null : idx;
            updateFlightInfo();
            renderTrack();
            renderProfile();
        });
        thermalList.appendChild(div);
    });

    updateStatus(`Loaded: ${fixes.length} fixes, ${thermals.length} thermals`);
}

// Update status bar
function updateStatus(msg) {
    document.getElementById('status').textContent = msg;
}

// Load flight JSON
function loadFlightJSON(jsonData) {
    try {
        flightData = JSON.parse(jsonData);
        selectedThermal = null;
        currentTimeIndex = null;

        // Reset map state for new flight
        mapState.baseRange = 10000;
        mapState.panX = 0;
        mapState.panY = 0;
        mapState.zoom = 1;

        document.getElementById('time-slider').value = 100;
        updateFlightInfo();
        renderTrack();
        renderProfile();
    } catch (e) {
        updateStatus('Error loading JSON: ' + e.message);
    }
}

// Event handlers
function setupEventHandlers() {
    // File input
    document.getElementById('file-input').addEventListener('change', e => {
        const file = e.target.files[0];
        if (file) {
            const reader = new FileReader();
            reader.onload = ev => loadFlightJSON(ev.target.result);
            reader.readAsText(file);
        }
    });

    // Random flight button
    document.getElementById('random-btn').addEventListener('click', async () => {
        const statusEl = document.getElementById('status');
        statusEl.textContent = 'Loading flight list...';

        try {
            // Fetch list of available flights
            const resp = await fetch('/api/flights');
            const data = await resp.json();

            if (!data.flights || data.flights.length === 0) {
                statusEl.textContent = 'No flights available. Run export first.';
                return;
            }

            // Pick a random flight
            const randomFlight = data.flights[Math.floor(Math.random() * data.flights.length)];
            statusEl.textContent = `Loading flight ${randomFlight.id}...`;

            // Fetch and load the flight
            const flightResp = await fetch(randomFlight.path);
            const flightJson = await flightResp.text();
            loadFlightJSON(flightJson);

        } catch (err) {
            statusEl.textContent = `Error: ${err.message}`;
        }
    });

    // Checkboxes
    ['show-track', 'show-thermals', 'show-circles', 'show-task'].forEach(id => {
        const el = document.getElementById(id);
        if (el) {
            el.addEventListener('change', () => {
                renderTrack();
            });
        }
    });

    // Time slider
    document.getElementById('time-slider').addEventListener('input', e => {
        if (!flightData || !flightData.fixes) return;
        const pct = parseInt(e.target.value);
        if (pct >= 100) {
            currentTimeIndex = null;
        } else {
            currentTimeIndex = Math.floor((pct / 100) * flightData.fixes.length);
        }
        renderTrack();
        renderProfile();
    });

    // Window resize
    window.addEventListener('resize', () => {
        const mapContainer = document.getElementById('map-view');
        mapRenderer.setSize(mapContainer.clientWidth, mapContainer.clientHeight);
        initProfileView();
        updateMapCamera();
        renderTrack();
        renderProfile();
    });

    // Profile canvas click - jump to time
    document.getElementById('profile-canvas').addEventListener('click', e => {
        if (!flightData || !flightData.fixes) return;
        const canvas = e.target;
        const rect = canvas.getBoundingClientRect();
        const x = e.clientX - rect.left;
        const margin = 50;
        const plotWidth = canvas.width - margin - 20;

        if (x < margin || x > margin + plotWidth) return;

        const pct = (x - margin) / plotWidth;
        currentTimeIndex = Math.floor(pct * flightData.fixes.length);
        document.getElementById('time-slider').value = Math.floor(pct * 100);
        renderTrack();
        renderProfile();
    });
}

// Initialize
function init() {
    initMapView();
    initProfileView();
    setupEventHandlers();
    updateStatus('Ready. Load a flight JSON file to begin.');
}

// Start when DOM is ready
if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
} else {
    init();
}
