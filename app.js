// ===== Hand Draw App - Main Application =====
// Uses MediaPipe Tasks Vision for hand landmark detection

// ------- Constants -------
const COLORS = [
    '#FFFFFF', '#F87171', '#FB923C', '#FBBF24', '#A3E635',
    '#34D399', '#22D3EE', '#60A5FA', '#A78BFA', '#F472B6',
    '#000000', '#DC2626', '#EA580C', '#D97706', '#65A30D',
    '#059669', '#0891B2', '#2563EB', '#7C3AED', '#DB2777',
    '#374151', '#991B1B', '#9A3412', '#92400E', '#3F6212',
    '#065F46', '#155E75', '#1E40AF', '#5B21B6', '#9D174D',
];

// Hand landmark indices
const INDEX_FINGER_TIP = 8;
const INDEX_FINGER_DIP = 7;
const THUMB_TIP = 4;
const MIDDLE_FINGER_TIP = 12;
const RING_FINGER_TIP = 16;
const PINKY_TIP = 20;
const WRIST = 0;

const TOOL_CONFIGS = {
    brush: {
        // Soft, semi-transparent brush with blurred edges
        sizeMultiplier: 1.5,
        opacityMultiplier: 0.6,
        lineCap: 'round',
        lineJoin: 'round',
        smooth: true,
        jitter: 0,
        shadowBlur: 8,
    },
    pen: {
        // Sharp, clean, solid ink
        sizeMultiplier: 0.4,
        opacityMultiplier: 1,
        lineCap: 'round',
        lineJoin: 'round',
        smooth: true,
        jitter: 0,
        shadowBlur: 0,
    },
    pencil: {
        // Thin, scratchy, semi-transparent
        sizeMultiplier: 0.3,
        opacityMultiplier: 0.5,
        lineCap: 'round',
        lineJoin: 'round',
        smooth: false,
        jitter: 1.2,
        shadowBlur: 0,
    },
    crayon: {
        // Thick, textured, rough edges
        sizeMultiplier: 2,
        opacityMultiplier: 0.7,
        lineCap: 'round',
        lineJoin: 'round',
        smooth: false,
        jitter: 4,
        shadowBlur: 0,
    },
    eraser: {
        sizeMultiplier: 3,
        opacityMultiplier: 1,
        lineCap: 'round',
        lineJoin: 'round',
        smooth: true,
        jitter: 0,
        shadowBlur: 0,
    },
};

// ------- State -------
let handLandmarker = null;
let camera = null;
let drawingCtx = null;
let cursorCtx = null;
let isDrawing = false;
let lastPoint = null;
let currentColor = '#000000'; // Default to black for light theme
let currentTool = 'brush';
let brushSize = 8;
let brushOpacity = 100;
let drawMode = 'pinch'; // Default to pinch which is more reliable
let undoStack = [];
let redoStack = [];
let animFrameId = null;
let videoReady = false;
let handDetected = false;
let smoothPoints = [];

// ------- DOM Elements -------
const loadingScreen = document.getElementById('loading-screen');
const loadingBarFill = document.getElementById('loading-bar-fill');
const loadingStatus = document.getElementById('loading-status');
const appEl = document.getElementById('app');
const videoEl = document.getElementById('camera-feed');
const drawingCanvas = document.getElementById('drawing-canvas');
const cursorCanvas = document.getElementById('cursor-canvas');
const handIndicator = document.getElementById('hand-indicator');
const handCursor = document.getElementById('hand-cursor');
const gestureHint = document.getElementById('gesture-hint');
const statusDot = document.querySelector('.status-dot');
const statusText = document.getElementById('status-text');
const sizeSlider = document.getElementById('brush-size');
const sizePreview = document.getElementById('size-preview');
const opacitySlider = document.getElementById('brush-opacity');
const colorGrid = document.getElementById('color-grid');
const customColorInput = document.getElementById('custom-color');

// ------- Initialize -------
async function init() {
    updateLoading(10, 'กำลังเตรียม AI...');
    
    try {
        // Load MediaPipe
        await loadMediaPipe();
        updateLoading(60, 'กำลังเปิดกล้อง...');
        
        // Setup camera
        await setupCamera();
        updateLoading(80, 'กำลังตั้งค่า Canvas...');
        
        // Setup canvases
        setupCanvases();
        
        // Setup UI
        setupUI();
        
        updateLoading(100, 'พร้อมแล้ว!');
        
        // Show app
        setTimeout(() => {
            loadingScreen.classList.add('hidden');
            appEl.classList.remove('hidden');
            
            // Fix canvas size (since it was 0x0 when display: none)
            window.dispatchEvent(new Event('resize'));
            
            gestureHint.classList.remove('hidden');
            
            // Auto-hide gesture hint after 6 seconds
            setTimeout(() => {
                gestureHint.style.opacity = '0';
                gestureHint.style.transition = 'opacity 0.5s ease';
                setTimeout(() => gestureHint.classList.add('hidden'), 500);
            }, 6000);
            
            // Start detection loop
            detectHands();
        }, 600);
        
    } catch (error) {
        console.error('Initialization error:', error);
        updateLoading(0, `ข้อผิดพลาด: ${error.message}`);
        loadingBarFill.style.background = 'var(--danger)';
    }
}

function updateLoading(percent, status) {
    loadingBarFill.style.width = percent + '%';
    loadingStatus.textContent = status;
}

// ------- MediaPipe Loading -------
async function loadMediaPipe() {
    updateLoading(15, 'กำลังโหลด MediaPipe Vision...');
    
    const { FilesetResolver, HandLandmarker } = await import(
        'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/vision_bundle.mjs'
    );
    
    updateLoading(30, 'กำลังโหลดโมเดล AI...');
    
    const vision = await FilesetResolver.forVisionTasks(
        'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm'
    );
    
    updateLoading(45, 'กำลังสร้าง Hand Landmarker...');
    
    handLandmarker = await HandLandmarker.createFromOptions(vision, {
        baseOptions: {
            modelAssetPath: 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
            delegate: 'GPU',
        },
        runningMode: 'VIDEO',
        numHands: 1,
        minHandDetectionConfidence: 0.6,
        minHandPresenceConfidence: 0.6,
        minTrackingConfidence: 0.5,
    });
    
    updateLoading(55, 'โมเดลพร้อมใช้งาน!');
}

// ------- Camera -------
async function setupCamera() {
    const stream = await navigator.mediaDevices.getUserMedia({
        video: {
            facingMode: 'user',
            width: { ideal: 1280 },
            height: { ideal: 720 },
        },
        audio: false,
    });
    
    videoEl.srcObject = stream;
    
    return new Promise((resolve) => {
        videoEl.onloadedmetadata = () => {
            videoEl.play();
            videoReady = true;
            updateStatus('connected', 'กล้องพร้อมใช้งาน');
            resolve();
        };
    });
}

function updateStatus(state, text) {
    statusDot.className = 'status-dot ' + state;
    statusText.textContent = text;
}

// ------- Canvas -------
function setupCanvases() {
    const resize = () => {
        const area = document.getElementById('canvas-area');
        const w = area.clientWidth;
        const h = area.clientHeight;
        
        if (w === 0 || h === 0) return;
        
        // Only resize cursor canvas (it's redrawn every frame)
        cursorCanvas.width = w;
        cursorCanvas.height = h;
        
        // For drawing canvas, we need to preserve content
        if (drawingCanvas.width !== w || drawingCanvas.height !== h) {
            let hasContent = drawingCanvas.width > 0 && drawingCanvas.height > 0;
            let tempCanvas = null;
            
            if (hasContent) {
                tempCanvas = document.createElement('canvas');
                tempCanvas.width = drawingCanvas.width;
                tempCanvas.height = drawingCanvas.height;
                const tempCtx = tempCanvas.getContext('2d');
                tempCtx.drawImage(drawingCanvas, 0, 0);
            }
            
            drawingCanvas.width = w;
            drawingCanvas.height = h;
            drawingCtx = drawingCanvas.getContext('2d', { willReadFrequently: true });
            
            if (hasContent && tempCanvas) {
                drawingCtx.drawImage(tempCanvas, 0, 0, tempCanvas.width, tempCanvas.height, 0, 0, w, h);
            }
        }
    };
    
    drawingCanvas.width = document.getElementById('canvas-area').clientWidth || window.innerWidth;
    drawingCanvas.height = document.getElementById('canvas-area').clientHeight || window.innerHeight;
    cursorCanvas.width = drawingCanvas.width;
    cursorCanvas.height = drawingCanvas.height;
    
    drawingCtx = drawingCanvas.getContext('2d', { willReadFrequently: true });
    cursorCtx = cursorCanvas.getContext('2d');
    
    window.addEventListener('resize', resize);
    
    // Save initial blank state
    saveToUndoStack();
}

// ------- Hand Detection Loop -------
let lastTimestamp = 0;

function detectHands() {
    if (!handLandmarker || !videoReady) {
        animFrameId = requestAnimationFrame(detectHands);
        return;
    }
    
    const now = performance.now();
    
    // Throttle to avoid duplicate timestamps
    if (now <= lastTimestamp) {
        animFrameId = requestAnimationFrame(detectHands);
        return;
    }
    lastTimestamp = now;
    
    try {
        const results = handLandmarker.detectForVideo(videoEl, now);
        processResults(results);
    } catch (e) {
        // Silently handle detection errors
    }
    
    animFrameId = requestAnimationFrame(detectHands);
}

function processResults(results) {
    // Clear cursor canvas
    cursorCtx.clearRect(0, 0, cursorCanvas.width, cursorCanvas.height);
    
    if (!results.landmarks || results.landmarks.length === 0) {
        if (handDetected) {
            handDetected = false;
            updateStatus('connected', 'ไม่พบมือ - ยกมือขึ้น');
            endStroke();
        }
        handIndicator.classList.add('hidden');
        return;
    }
    
    handDetected = true;
    handIndicator.classList.remove('hidden');
    
    const landmarks = results.landmarks[0];
    const canvasW = cursorCanvas.width;
    const canvasH = cursorCanvas.height;
    
    // Get index finger tip position (mirrored because camera is flipped)
    const indexTip = landmarks[INDEX_FINGER_TIP];
    const x = (1 - indexTip.x) * canvasW;
    const y = indexTip.y * canvasH;
    
    // Draw hand skeleton on cursor canvas
    drawHandSkeleton(landmarks, canvasW, canvasH);
    
    // Check drawing gesture
    const shouldDraw = checkDrawGesture(landmarks);
    
    // Update cursor position
    handCursor.style.left = x + 'px';
    handCursor.style.top = y + 'px';
    
    const config = TOOL_CONFIGS[currentTool];
    const cursorSize = brushSize * config.sizeMultiplier;
    handCursor.style.width = Math.max(cursorSize + 10, 20) + 'px';
    handCursor.style.height = Math.max(cursorSize + 10, 20) + 'px';
    
    if (shouldDraw) {
        handCursor.classList.add('drawing');
        updateStatus('connected', currentTool === 'eraser' ? '🧹 กำลังลบ...' : '🎨 กำลังวาด...');
        
        if (!isDrawing) {
            startStroke(x, y);
        } else {
            continueStroke(x, y);
        }
    } else {
        handCursor.classList.remove('drawing');
        if (isDrawing) {
            endStroke();
        }
        updateStatus('connected', '✋ พร้อมวาด');
    }
}

function checkDrawGesture(landmarks) {
    if (drawMode === 'finger') {
        const getDist = (p1, p2) => Math.hypot(p1.x - p2.x, p1.y - p2.y);
        
        // Index finger extended: distance from tip to wrist > MCP to wrist
        const indexDist = getDist(landmarks[INDEX_FINGER_TIP], landmarks[WRIST]);
        const indexMcpDist = getDist(landmarks[5], landmarks[WRIST]);
        const indexExtended = indexDist > indexMcpDist * 1.2;
        
        // Middle finger curled: distance from tip to wrist < MCP to wrist * 1.2
        const middleDist = getDist(landmarks[MIDDLE_FINGER_TIP], landmarks[WRIST]);
        const middleMcpDist = getDist(landmarks[9], landmarks[WRIST]);
        const middleCurled = middleDist < middleMcpDist * 1.3;
        
        // Draw when index finger is extended and middle finger is curled
        return indexExtended && middleCurled;
        
    } else {
        // Pinch mode: draw when thumb and index finger are close together
        const thumbTip = landmarks[THUMB_TIP];
        const indexTip = landmarks[INDEX_FINGER_TIP];
        
        const distance = Math.sqrt(
            Math.pow(thumbTip.x - indexTip.x, 2) +
            Math.pow(thumbTip.y - indexTip.y, 2)
        );
        
        return distance < 0.05; // Threshold for pinch
    }
}

// ------- Draw Hand Skeleton -------
function drawHandSkeleton(landmarks, w, h) {
    const connections = [
        // Thumb
        [0, 1], [1, 2], [2, 3], [3, 4],
        // Index
        [0, 5], [5, 6], [6, 7], [7, 8],
        // Middle
        [0, 9], [9, 10], [10, 11], [11, 12],
        // Ring
        [0, 13], [13, 14], [14, 15], [15, 16],
        // Pinky
        [0, 17], [17, 18], [18, 19], [19, 20],
        // Palm
        [5, 9], [9, 13], [13, 17],
    ];
    
    cursorCtx.strokeStyle = 'rgba(139, 92, 246, 0.35)';
    cursorCtx.lineWidth = 1.5;
    
    for (const [i, j] of connections) {
        const x1 = (1 - landmarks[i].x) * w;
        const y1 = landmarks[i].y * h;
        const x2 = (1 - landmarks[j].x) * w;
        const y2 = landmarks[j].y * h;
        
        cursorCtx.beginPath();
        cursorCtx.moveTo(x1, y1);
        cursorCtx.lineTo(x2, y2);
        cursorCtx.stroke();
    }
    
    // Draw joints
    for (let i = 0; i < landmarks.length; i++) {
        const x = (1 - landmarks[i].x) * w;
        const y = landmarks[i].y * h;
        
        cursorCtx.beginPath();
        cursorCtx.arc(x, y, i === INDEX_FINGER_TIP ? 5 : 3, 0, Math.PI * 2);
        cursorCtx.fillStyle = i === INDEX_FINGER_TIP
            ? 'rgba(139, 92, 246, 0.8)'
            : 'rgba(139, 92, 246, 0.4)';
        cursorCtx.fill();
    }
}

// ------- Drawing Engine -------
function startStroke(x, y) {
    isDrawing = true;
    lastPoint = { x, y };
    smoothPoints = [{ x, y }];
    
    // วาดจุดทันทีที่เริ่ม เพื่อให้แค่แตะสั้นๆ ก็ติด
    const config = TOOL_CONFIGS[currentTool];
    const size = brushSize * config.sizeMultiplier;
    const alpha = (brushOpacity / 100) * config.opacityMultiplier;
    
    drawingCtx.save();
    drawingCtx.globalCompositeOperation = currentTool === 'eraser' ? 'destination-out' : 'source-over';
    drawingCtx.globalAlpha = currentTool === 'eraser' ? 1 : alpha;
    drawingCtx.fillStyle = currentColor;
    drawingCtx.beginPath();
    drawingCtx.arc(x, y, size / 2, 0, Math.PI * 2);
    drawingCtx.fill();
    drawingCtx.restore();
}

function continueStroke(x, y) {
    if (!lastPoint) return;
    
    const config = TOOL_CONFIGS[currentTool];
    const size = brushSize * config.sizeMultiplier;
    const alpha = (brushOpacity / 100) * config.opacityMultiplier;
    
    // Apply heavy smoothing (StreamLine effect)
    if (config.smooth) {
        smoothPoints.push({ x, y });
        // Increase buffer for more stability
        if (smoothPoints.length > 8) smoothPoints.shift();
        
        // Weighted average (give slightly more weight to recent points)
        let sumX = 0, sumY = 0, weightSum = 0;
        for (let i = 0; i < smoothPoints.length; i++) {
            const weight = i + 1;
            sumX += smoothPoints[i].x * weight;
            sumY += smoothPoints[i].y * weight;
            weightSum += weight;
        }
        x = sumX / weightSum;
        y = sumY / weightSum;
    }
    
    // Apply jitter for pencil/crayon texture
    let jx = x, jy = y;
    if (config.jitter > 0) {
        jx += (Math.random() - 0.5) * config.jitter * 2;
        jy += (Math.random() - 0.5) * config.jitter * 2;
    }
    
    drawingCtx.save();
    
    if (currentTool === 'eraser') {
        drawingCtx.globalCompositeOperation = 'destination-out';
        drawingCtx.globalAlpha = 1;
    } else {
        drawingCtx.globalCompositeOperation = 'source-over';
        drawingCtx.globalAlpha = alpha;
    }
    
    drawingCtx.strokeStyle = currentColor;
    drawingCtx.lineWidth = size;
    drawingCtx.lineCap = config.lineCap;
    drawingCtx.lineJoin = config.lineJoin;
    
    if (config.shadowBlur > 0 && currentTool !== 'eraser') {
        drawingCtx.shadowColor = currentColor;
        drawingCtx.shadowBlur = config.shadowBlur;
    }
    
    // Draw smooth curve using quadraticCurveTo
    const midPointX = (lastPoint.x + jx) / 2;
    const midPointY = (lastPoint.y + jy) / 2;
    
    drawingCtx.beginPath();
    drawingCtx.moveTo(lastPoint.x, lastPoint.y);
    // Control point is lastPoint, end point is midPoint
    drawingCtx.quadraticCurveTo(lastPoint.x, lastPoint.y, midPointX, midPointY);
    drawingCtx.lineTo(jx, jy);
    
    drawingCtx.stroke();
    
    // Crayon texture: add random scattered dots around the path
    if (currentTool === 'crayon' || currentTool === 'pencil') {
        const dist = Math.hypot(jx - lastPoint.x, jy - lastPoint.y);
        // More dots for crayon, fewer for pencil
        const dots = currentTool === 'crayon' ? Math.floor(dist * 1.5) : Math.floor(dist * 0.5);
        
        for (let i = 0; i < dots; i++) {
            const t = Math.random();
            const dotX = lastPoint.x + (jx - lastPoint.x) * t + (Math.random() - 0.5) * size;
            const dotY = lastPoint.y + (jy - lastPoint.y) * t + (Math.random() - 0.5) * size;
            const dotSize = Math.random() * (currentTool === 'crayon' ? size * 0.4 : size * 0.8);
            
            drawingCtx.beginPath();
            drawingCtx.arc(dotX, dotY, dotSize, 0, Math.PI * 2);
            drawingCtx.fillStyle = currentColor;
            drawingCtx.globalAlpha = alpha * (currentTool === 'crayon' ? (0.2 + Math.random() * 0.4) : (0.4 + Math.random() * 0.5));
            drawingCtx.fill();
        }
    }
    
    drawingCtx.restore();
    
    lastPoint = { x: jx, y: jy };
}

function endStroke() {
    if (isDrawing) {
        isDrawing = false;
        lastPoint = null;
        smoothPoints = [];
        saveToUndoStack();
    }
}

// ------- Undo/Redo -------
function saveToUndoStack() {
    undoStack.push(drawingCanvas.toDataURL());
    if (undoStack.length > 30) undoStack.shift();
    redoStack = [];
}

function undo() {
    if (undoStack.length <= 1) return;
    redoStack.push(undoStack.pop());
    restoreCanvas(undoStack[undoStack.length - 1]);
}

function redo() {
    if (redoStack.length === 0) return;
    const state = redoStack.pop();
    undoStack.push(state);
    restoreCanvas(state);
}

function restoreCanvas(dataUrl) {
    const img = new Image();
    img.onload = () => {
        drawingCtx.clearRect(0, 0, drawingCanvas.width, drawingCanvas.height);
        drawingCtx.drawImage(img, 0, 0);
    };
    img.src = dataUrl;
}

function clearCanvas() {
    drawingCtx.clearRect(0, 0, drawingCanvas.width, drawingCanvas.height);
    saveToUndoStack();
}

function saveImage() {
    // Composite: camera + drawing
    const tempCanvas = document.createElement('canvas');
    tempCanvas.width = drawingCanvas.width;
    tempCanvas.height = drawingCanvas.height;
    const tempCtx = tempCanvas.getContext('2d');
    
    // Draw camera frame (flipped)
    tempCtx.save();
    tempCtx.translate(tempCanvas.width, 0);
    tempCtx.scale(-1, 1);
    tempCtx.drawImage(videoEl, 0, 0, tempCanvas.width, tempCanvas.height);
    tempCtx.restore();
    
    // Draw the drawing on top
    tempCtx.drawImage(drawingCanvas, 0, 0);
    
    // Download
    const link = document.createElement('a');
    link.download = `hand-draw-${Date.now()}.png`;
    link.href = tempCanvas.toDataURL('image/png');
    link.click();
}

// ------- UI Setup -------
function setupUI() {
    // Color palette
    COLORS.forEach((color, i) => {
        const swatch = document.createElement('button');
        swatch.className = 'color-swatch' + (i === 0 ? ' active' : '');
        swatch.style.background = color;
        swatch.dataset.color = color;
        swatch.title = color;
        swatch.addEventListener('click', () => selectColor(color, swatch));
        colorGrid.appendChild(swatch);
    });
    
    // Custom color
    customColorInput.addEventListener('input', (e) => {
        selectColor(e.target.value, null);
    });
    
    // Size slider
    sizeSlider.addEventListener('input', (e) => {
        brushSize = parseInt(e.target.value);
        const previewSize = Math.max(4, Math.min(36, brushSize));
        sizePreview.style.width = previewSize + 'px';
        sizePreview.style.height = previewSize + 'px';
    });
    
    // Opacity slider
    opacitySlider.addEventListener('input', (e) => {
        brushOpacity = parseInt(e.target.value);
    });
    
    // Tool buttons
    document.querySelectorAll('.tool-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            document.querySelectorAll('.tool-btn').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            currentTool = btn.dataset.tool;
        });
    });
    
    // Mode buttons
    document.querySelectorAll('.mode-btn:not(.frame-btn)').forEach(btn => {
        btn.addEventListener('click', () => {
            document.querySelectorAll('.mode-btn:not(.frame-btn)').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            drawMode = btn.dataset.mode;
        });
    });
    
    // Frame buttons
    document.querySelectorAll('.frame-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            document.querySelectorAll('.frame-btn').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            document.getElementById('frame-overlay').className = btn.dataset.frame;
        });
    });
    
    // Header buttons
    document.getElementById('btn-undo').addEventListener('click', undo);
    document.getElementById('btn-redo').addEventListener('click', redo);
    document.getElementById('btn-clear').addEventListener('click', clearCanvas);
    document.getElementById('btn-save').addEventListener('click', saveImage);
    document.getElementById('btn-toggle-camera').addEventListener('click', toggleCameraOpacity);
    
    // Keyboard shortcuts
    document.addEventListener('keydown', (e) => {
        if (e.ctrlKey && e.key === 'z') { e.preventDefault(); undo(); }
        if (e.ctrlKey && e.key === 'y') { e.preventDefault(); redo(); }
        if (e.key === 'Delete') clearCanvas();
    });
}

function selectColor(color, swatchEl) {
    currentColor = color;
    document.querySelectorAll('.color-swatch').forEach(s => s.classList.remove('active'));
    if (swatchEl) swatchEl.classList.add('active');
    
    // Update size preview color
    sizePreview.style.background = color;
    sizePreview.style.boxShadow = `0 0 8px ${color}40`;
    
    // If eraser was selected, switch to brush
    if (currentTool === 'eraser') {
        currentTool = 'brush';
        document.querySelectorAll('.tool-btn').forEach(b => b.classList.remove('active'));
        document.getElementById('tool-brush').classList.add('active');
    }
}

let cameraOpacity = 0.65;
function toggleCameraOpacity() {
    cameraOpacity = cameraOpacity === 0.65 ? 0.3 : cameraOpacity === 0.3 ? 0 : 0.65;
    videoEl.style.opacity = cameraOpacity;
}

// ------- Start -------
init();
