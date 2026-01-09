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

// Colors
const COLORS = {
    track: 0x4fc3f7,
    thermal: 0xff9800,
    circle: 0x4caf50,
    center: 0xff5722,
    glider: 0xffffff,
    grid: 0x333344,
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

    // Add grid
    const gridHelper = new THREE.GridHelper(20000, 40, COLORS.grid, COLORS.grid);
    gridHelper.rotation.x = Math.PI / 2;
    mapScene.add(gridHelper);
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

// Render flight track
function renderTrack() {
    if (!flightData || !flightData.fixes || flightData.fixes.length === 0) return;

    clearMapScene();

    const fixes = flightData.fixes;
    const thermals = flightData.thermals || [];

    // Compute origin (first fix)
    const origin = { lat: fixes[0].lat, lon: fixes[0].lon };

    // Convert all points to local coordinates
    const points = fixes.map(f => {
        const local = latLonToLocal(f.lat, f.lon, origin);
        return new THREE.Vector3(local.x, local.y, 0);
    });

    // Compute bounds for camera
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    points.forEach(p => {
        minX = Math.min(minX, p.x);
        maxX = Math.max(maxX, p.x);
        minY = Math.min(minY, p.y);
        maxY = Math.max(maxY, p.y);
    });
    const centerX = (minX + maxX) / 2;
    const centerY = (minY + maxY) / 2;
    const rangeX = maxX - minX;
    const rangeY = maxY - minY;
    const range = Math.max(rangeX, rangeY) * 1.2;

    // Update camera
    const container = document.getElementById('map-view');
    const aspect = container.clientWidth / container.clientHeight;
    mapCamera.left = -range * aspect / 2;
    mapCamera.right = range * aspect / 2;
    mapCamera.top = range / 2;
    mapCamera.bottom = -range / 2;
    mapCamera.position.set(centerX, centerY, 1000);
    mapCamera.lookAt(centerX, centerY, 0);
    mapCamera.updateProjectionMatrix();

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
                    mapScene.add(thermalLine);
                }
            }
        });
    }

    // Draw thermal circles
    if (document.getElementById('show-circles').checked) {
        thermals.forEach((th, idx) => {
            const circleLocal = latLonToLocal(th.center_lat, th.center_lon, origin);
            const circleGeom = new THREE.RingGeometry(th.radius_m * 0.95, th.radius_m * 1.05, 64);
            const circleMat = new THREE.MeshBasicMaterial({
                color: selectedThermal === idx ? 0xffffff : COLORS.circle,
                side: THREE.DoubleSide,
                transparent: true,
                opacity: 0.5
            });
            const circleMesh = new THREE.Mesh(circleGeom, circleMat);
            circleMesh.position.set(circleLocal.x, circleLocal.y, 0);
            mapScene.add(circleMesh);
        });
    }

    // Draw thermal centers
    if (document.getElementById('show-centers').checked) {
        thermals.forEach((th, idx) => {
            const centerLocal = latLonToLocal(th.center_lat, th.center_lon, origin);
            const centerGeom = new THREE.CircleGeometry(50, 16);
            const centerMat = new THREE.MeshBasicMaterial({
                color: selectedThermal === idx ? 0xffffff : COLORS.center
            });
            const centerMesh = new THREE.Mesh(centerGeom, centerMat);
            centerMesh.position.set(centerLocal.x, centerLocal.y, 1);
            mapScene.add(centerMesh);
        });
    }

    // Draw glider position if time slider is used
    if (currentTimeIndex !== null && currentTimeIndex < points.length) {
        const gliderGeom = new THREE.CircleGeometry(80, 16);
        const gliderMat = new THREE.MeshBasicMaterial({ color: COLORS.glider });
        const gliderMesh = new THREE.Mesh(gliderGeom, gliderMat);
        gliderMesh.position.copy(points[currentTimeIndex]);
        gliderMesh.position.z = 2;
        mapScene.add(gliderMesh);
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

    document.getElementById('flight-info').style.display = 'block';
    document.getElementById('thermals-section').style.display = 'block';

    const duration = fixes.length > 0 ? fixes[fixes.length - 1].t : 0;
    const maxAlt = fixes.length > 0 ? Math.max(...fixes.map(f => f.alt_m)) : 0;

    document.getElementById('flight-details').innerHTML = `
        <div><span>Date:</span> ${f.date || 'Unknown'}</div>
        <div><span>Pilot:</span> ${f.pilot || 'Unknown'}</div>
        <div><span>Duration:</span> ${Math.floor(duration / 60)} min</div>
        <div><span>Max altitude:</span> ${Math.round(maxAlt)} m</div>
        <div><span>Fixes:</span> ${fixes.length}</div>
        <div><span>Thermals:</span> ${thermals.length}</div>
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

    // Checkboxes
    ['show-track', 'show-thermals', 'show-circles', 'show-centers'].forEach(id => {
        document.getElementById(id).addEventListener('change', () => {
            renderTrack();
        });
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

    // Altitude scale (for future 3D view)
    document.getElementById('alt-scale').addEventListener('input', () => {
        renderTrack();
    });

    // Window resize
    window.addEventListener('resize', () => {
        const mapContainer = document.getElementById('map-view');
        mapRenderer.setSize(mapContainer.clientWidth, mapContainer.clientHeight);
        initProfileView();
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
