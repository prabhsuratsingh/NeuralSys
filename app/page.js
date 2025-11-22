'use client';

import React, { useState, useEffect, useRef, useMemo, useCallback } from 'react';
import * as THREE from 'three';
import { 
  Settings, ZoomIn, ZoomOut, Move, Layers, Activity, Eye, Code, 
  Play, Maximize, GitBranch, Box, Cpu, ArrowRight, X, 
  Aperture, Scan, Wifi, Battery, Radio, MousePointer, Keyboard,
  Terminal, Plus, Save, Trash2, AlertTriangle, Scaling, BoxSelect,
  Hand, Grab
} from 'lucide-react';

// --- Constants & Presets ---

const LAYER_TYPES = {
  DENSE: 'Dense',
  CONV2D: 'Conv2D',
  LSTM: 'LSTM',
  DROPOUT: 'Dropout',
  FLATTEN: 'Flatten',
  OUTPUT: 'Output'
};

const LAYER_TEMPLATES = {
  DENSE: { type: 'Dense', units: 64, activation: 'relu' },
  CONV2D: { type: 'Conv2D', filters: 32, kernel: 3, activation: 'relu' },
  LSTM: { type: 'LSTM', units: 32, return_sequences: true },
  DROPOUT: { type: 'Dropout', rate: 0.5 },
  FLATTEN: { type: 'Flatten' },
  OUTPUT: { type: 'Output', units: 10, activation: 'softmax' }
};

const PRESETS = {
  SIMPLE_ANN: [
    { type: 'Input', units: 4, activation: 'none' },
    { type: 'Dense', units: 8, activation: 'relu' },
    { type: 'Dense', units: 8, activation: 'relu' },
    { type: 'Output', units: 2, activation: 'softmax' }
  ],
  CNN: [
    { type: 'Input', shape: [28, 28, 1], activation: 'none' },
    { type: 'Conv2D', filters: 32, kernel: 3, activation: 'relu' },
    { type: 'MaxPool', pool_size: 2 },
    { type: 'Flatten' },
    { type: 'Dense', units: 64, activation: 'relu' },
    { type: 'Output', units: 10, activation: 'softmax' }
  ],
  LSTM_RNN: [
    { type: 'Input', units: 10, activation: 'none' },
    { type: 'LSTM', units: 32, return_sequences: true },
    { type: 'LSTM', units: 16, return_sequences: false },
    { type: 'Dense', units: 1, activation: 'sigmoid' }
  ],
  GAN_GENERATOR: [
    { type: 'Input', units: 100, note: 'Latent Vector' },
    { type: 'Dense', units: 128, activation: 'leaky_relu' },
    { type: 'Dense', units: 256, activation: 'leaky_relu' },
    { type: 'Dense', units: 512, activation: 'leaky_relu' },
    { type: 'Output', units: 784, activation: 'tanh' }
  ]
};

// --- Helper Functions ---

const generateRandomWeights = (rows, cols) => {
  return Array.from({ length: rows }, () => 
    Array.from({ length: cols }, () => Math.random() * 2 - 1)
  );
};

// Map layer types to 3D Colors (Hex)
const getLayerColorHex = (type) => {
  switch (type.toLowerCase()) {
    case 'input': return 0x06b6d4; // Cyan
    case 'dense': return 0x10b981; // Emerald
    case 'conv2d': return 0xd946ef; // Fuchsia
    case 'lstm': return 0xf59e0b; // Amber
    case 'output': return 0xf43f5e; // Rose
    case 'flatten': return 0x94a3b8; // Slate
    default: return 0x6366f1; // Indigo
  }
};

const getLayerColor = (type) => {
  switch (type.toLowerCase()) {
    case 'input': return 'text-cyan-500 border-cyan-400';
    case 'dense': return 'text-emerald-500 border-emerald-400';
    case 'conv2d': return 'text-fuchsia-500 border-fuchsia-400';
    case 'lstm': return 'text-amber-500 border-amber-400';
    case 'output': return 'text-rose-500 border-rose-400';
    case 'flatten': return 'text-slate-400 border-slate-300';
    default: return 'text-indigo-500 border-indigo-400';
  }
};

// --- Gesture Logic (MediaPipe) ---

const useHandTracking = (videoRef, canvasRef, onCursorMove, onGrab, onZoom) => {
  const [isLoaded, setIsLoaded] = useState(false);
  const [error, setError] = useState(null);
  const landmarkerRef = useRef(null);
  const requestRef = useRef(null);
  const lastZoomDist = useRef(null);

  useEffect(() => {
    const loadMediaPipe = async () => {
      try {
        const { FilesetResolver, HandLandmarker } = await import("@mediapipe/tasks-vision");

        const visionGen = await FilesetResolver.forVisionTasks(
          "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.0/wasm"
        );
        landmarkerRef.current = await HandLandmarker.createFromOptions(visionGen, {
          baseOptions: {
            modelAssetPath: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
            delegate: "GPU"
          },
          runningMode: "VIDEO",
          numHands: 2 
        });
        setIsLoaded(true);
      } catch (err) {
        console.error("MediaPipe Load Error:", err);
        setError("Failed to load gesture engine. Please use mouse.");
      }
    };

    loadMediaPipe();
  }, []);

  const detect = useCallback(() => {
    if (!landmarkerRef.current || !videoRef.current || !canvasRef.current) return;
    
    const video = videoRef.current;
    if (video.videoWidth === 0) return;

    const startTimeMs = performance.now();
    const results = landmarkerRef.current.detectForVideo(video, startTimeMs);
    
    const ctx = canvasRef.current.getContext("2d");
    ctx.clearRect(0, 0, canvasRef.current.width, canvasRef.current.height);
    const width = canvasRef.current.width;
    const height = canvasRef.current.height;

    if (results.landmarks && results.landmarks.length === 2) {
      // --- TWO HANDS: ZOOM ---
      const h1 = results.landmarks[0][8];
      const h2 = results.landmarks[1][8];
      const dist = Math.hypot(h1.x - h2.x, h1.y - h2.y);
      
      ctx.strokeStyle = "#f472b6";
      ctx.lineWidth = 2;
      ctx.setLineDash([5, 5]);
      ctx.beginPath();
      ctx.moveTo(h1.x * width, h1.y * height);
      ctx.lineTo(h2.x * width, h2.y * height);
      ctx.stroke();
      ctx.setLineDash([]);

      if (lastZoomDist.current !== null) {
        const delta = dist - lastZoomDist.current;
        if (Math.abs(delta) > 0.002) onZoom(delta);
      }
      lastZoomDist.current = dist;
      results.landmarks.forEach(l => drawSkeleton(ctx, l, width, height, "#f472b6"));
      // Reset Grab when using two hands to avoid conflict
      onGrab(false); 

    } else {
      lastZoomDist.current = null;
      
      if (results.landmarks && results.landmarks.length === 1) {
        // --- ONE HAND: CURSOR & GRAB ---
        const landmarks = results.landmarks[0];
        
        // Heuristic for "Grab/Fist": 
        // Check if tips of Index(8), Middle(12), Ring(16) are closer to wrist(0) than their PIP joints(6, 10, 14)
        const isCurled = (tip, pip) => {
           const dTip = Math.hypot(landmarks[tip].x - landmarks[0].x, landmarks[tip].y - landmarks[0].y);
           const dPip = Math.hypot(landmarks[pip].x - landmarks[0].x, landmarks[pip].y - landmarks[0].y);
           return dTip < dPip;
        };

        // If Index, Middle, and Ring are curled -> Fist/Grab
        const isGrabbing = isCurled(8, 6) && isCurled(12, 10) && isCurled(16, 14);

        // Visuals
        const color = isGrabbing ? "#ff0055" : "#00ffcc";
        drawSkeleton(ctx, landmarks, width, height, color);

        // Cursor Position (Use Index knuckle (5) if grabbing, else Index Tip (8))
        // Using Knuckle (5) when grabbing feels more stable
        const cursorPoint = isGrabbing ? landmarks[5] : landmarks[8];

        onCursorMove({ x: (1 - cursorPoint.x), y: cursorPoint.y });
        onGrab(isGrabbing);

        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(cursorPoint.x * width, cursorPoint.y * height, 8, 0, 2 * Math.PI);
        ctx.fill();
      }
    }
    requestRef.current = requestAnimationFrame(detect);
  }, [onCursorMove, onGrab, onZoom]);

  const drawSkeleton = (ctx, landmarks, w, h, color) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    const connections = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[13,14],[14,15],[15,16],[0,17],[17,18],[18,19],[19,20],[5,9],[9,13],[13,17]];
    connections.forEach(([i, j]) => {
      ctx.moveTo(landmarks[i].x * w, landmarks[i].y * h);
      ctx.lineTo(landmarks[j].x * w, landmarks[j].y * h);
    });
    ctx.stroke();
  };

  useEffect(() => {
    if (isLoaded && videoRef.current) {
      navigator.mediaDevices.getUserMedia({ video: true })
        .then((stream) => {
          videoRef.current.srcObject = stream;
          videoRef.current.addEventListener("loadeddata", () => detect());
        })
        .catch(err => setError("Camera permission denied."));
    }
    return () => cancelAnimationFrame(requestRef.current);
  }, [isLoaded, detect]);

  return { isLoaded, error };
};

// --- 3D Scene Component ---

const ThreeScene = ({ layers, onSelectLayer, gestureState, manualOverride }) => {
  const mountRef = useRef(null);
  const sceneRef = useRef(null);
  const cameraRef = useRef(null);
  const rendererRef = useRef(null);
  const objectsRef = useRef([]); // Store meshes for animation/cleanup
  const particlesRef = useRef([]);
  const labelsRef = useRef([]); // DOM elements for labels
  const frameIdRef = useRef(null);

  // Use refs for animation loop access to prevent re-renders
  const gestureStateRef = useRef(gestureState);
  const manualOverrideRef = useRef(manualOverride);

  useEffect(() => { gestureStateRef.current = gestureState; }, [gestureState]);
  useEffect(() => { manualOverrideRef.current = manualOverride; }, [manualOverride]);

  // Interaction State
  const cameraState = useRef({ theta: 0, phi: Math.PI / 3, radius: 400 });
  const dragRef = useRef(null);

  // --- 1. Init Scene ---
  useEffect(() => {
    if (!mountRef.current) return;

    // Scene
    const scene = new THREE.Scene();
    scene.fog = new THREE.FogExp2(0x000000, 0.0015);
    sceneRef.current = scene;

    // Camera
    const camera = new THREE.PerspectiveCamera(60, mountRef.current.clientWidth / mountRef.current.clientHeight, 0.1, 2000);
    camera.position.set(0, 100, 400);
    cameraRef.current = camera;

    // Renderer
    const renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true });
    renderer.setSize(mountRef.current.clientWidth, mountRef.current.clientHeight);
    renderer.setPixelRatio(window.devicePixelRatio);
    mountRef.current.appendChild(renderer.domElement);
    rendererRef.current = renderer;

    // Lights
    const ambientLight = new THREE.AmbientLight(0x444444);
    scene.add(ambientLight);
    const pointLight = new THREE.PointLight(0xffffff, 1.5);
    pointLight.position.set(200, 300, 400);
    scene.add(pointLight);

    // Grid Floor
    const gridHelper = new THREE.GridHelper(2000, 50, 0x1a1a1a, 0x111111);
    gridHelper.position.y = -100;
    scene.add(gridHelper);

    // Start Animation Loop
    const animate = () => {
      if (!rendererRef.current || !sceneRef.current || !cameraRef.current) return;
      
      const scene = sceneRef.current;
      const camera = cameraRef.current;
      const currentGesture = gestureStateRef.current;
      const isManual = manualOverrideRef.current;

      // --- Gesture / Interaction Logic ---
      
      // Gesture: Grab (Fist) to Rotate
      if (!isManual && currentGesture.isGrabbing) {
        if (!dragRef.current) {
          dragRef.current = { 
            x: currentGesture.cursor.x, 
            y: currentGesture.cursor.y,
            theta: cameraState.current.theta, 
            phi: cameraState.current.phi 
          };
        } else {
          const dx = currentGesture.cursor.x - dragRef.current.x;
          const dy = currentGesture.cursor.y - dragRef.current.y;
          
          // Sensitivity
          cameraState.current.theta = dragRef.current.theta + dx * 4; // Rotate Y
          cameraState.current.phi = Math.max(0.1, Math.min(Math.PI - 0.1, dragRef.current.phi + dy * 4)); // Rotate X (clamp)
        }
      } else {
        if (!isManual) dragRef.current = null;
      }

      // Gesture: Zoom
      if (!isManual && currentGesture.zoomDelta !== 0) {
        // Increased zoom sensitivity multiplier from 10 to 300
        cameraState.current.radius = Math.max(50, Math.min(1000, cameraState.current.radius - currentGesture.zoomDelta * 300));
      }

      // --- Update Camera Position (Spherical coords) ---
      const { radius, theta, phi } = cameraState.current;
      camera.position.x = radius * Math.sin(phi) * Math.sin(theta);
      camera.position.y = radius * Math.cos(phi);
      camera.position.z = radius * Math.sin(phi) * Math.cos(theta);
      camera.lookAt(0, 0, 0);

      // --- Animate Nodes (Pulse) ---
      const time = Date.now() * 0.002;
      objectsRef.current.forEach(obj => {
        if (obj instanceof THREE.Mesh) {
           const scale = 1 + Math.sin(time + obj.userData.pulseOffset) * 0.1;
           obj.scale.set(scale, scale, scale);
        }
      });

      // --- Update HTML Labels ---
      labelsRef.current.forEach(label => {
        // Project 3D to 2D
        const vector = label.position.clone();
        vector.project(camera);

        const x = (vector.x * .5 + .5) * mountRef.current.clientWidth;
        const y = (-(vector.y * .5) + .5) * mountRef.current.clientHeight;

        // Only show if in front of camera
        if (vector.z < 1) {
            label.element.style.display = 'block';
            label.element.style.opacity = '1';
            label.element.style.transform = `translate(-50%, -50%) translate(${x}px, ${y}px)`;
        } else {
            label.element.style.opacity = '0';
        }
      });

      rendererRef.current.render(scene, camera);
      frameIdRef.current = requestAnimationFrame(animate);
    };

    frameIdRef.current = requestAnimationFrame(animate);

    // Cleanup
    return () => {
      cancelAnimationFrame(frameIdRef.current);
      if (mountRef.current && rendererRef.current) {
        mountRef.current.removeChild(rendererRef.current.domElement);
      }
      // Clean labels
      labelsRef.current.forEach(l => l.element.remove());
      labelsRef.current = [];
    };
  }, []); // Empty dependency array ensures Scene only created ONCE

  // --- 2. Build Neural Network Meshes (Updates when layers change) ---
  useEffect(() => {
    if (!sceneRef.current) return;
    const scene = sceneRef.current;

    // Clear previous meshes
    objectsRef.current.forEach(obj => scene.remove(obj));
    objectsRef.current = [];
    particlesRef.current = [];
    
    // Clear HTML labels
    labelsRef.current.forEach(l => l.element.remove());
    labelsRef.current = [];

    const layerSpacingX = 150;
    const totalWidth = (layers.length - 1) * layerSpacingX;
    const startX = -totalWidth / 2;

    // Geometries
    const nodeGeo = new THREE.IcosahedronGeometry(4, 1);

    layers.forEach((layer, i) => {
      const count = layer.units || layer.filters || 1;
      const visualCount = Math.min(count, 16);
      const nodeSpacingY = 25;
      const nodeSpacingZ = 25;
      
      const cols = Math.ceil(Math.sqrt(visualCount));
      const rows = Math.ceil(visualCount / cols);
      
      const layerColor = getLayerColorHex(layer.type);
      const material = new THREE.MeshStandardMaterial({ 
        color: layerColor, 
        emissive: layerColor,
        emissiveIntensity: 0.5,
        roughness: 0.2,
        metalness: 0.8
      });

      const layerNodes = [];

      for (let n = 0; n < visualCount; n++) {
        const r = n % rows;
        const c = Math.floor(n / rows);
        
        const x = startX + i * layerSpacingX;
        const y = (r - rows/2) * nodeSpacingY;
        const z = (c - cols/2) * nodeSpacingZ;

        const mesh = new THREE.Mesh(nodeGeo, material);
        mesh.position.set(x, y, z);
        mesh.userData = { layerIndex: i, nodeIndex: n };
        
        scene.add(mesh);
        objectsRef.current.push(mesh);
        layerNodes.push(mesh.position);

        // Pulse Animation Data
        mesh.userData.pulseOffset = Math.random() * Math.PI * 2;
      }

      // Connections to previous layer
      if (i > 0) {
        const prevLayerNodes = objectsRef.current.filter(o => o.userData.layerIndex === i - 1).map(o => o.position);
        
        const lineMaterial = new THREE.LineBasicMaterial({ 
          color: 0x4b5563, 
          transparent: true, 
          opacity: 0.15,
          blending: THREE.AdditiveBlending
        });

        const positions = [];
        layerNodes.forEach(currPos => {
          prevLayerNodes.forEach(prevPos => {
            if (Math.random() > 0.8) return; 
            positions.push(currPos.x, currPos.y, currPos.z);
            positions.push(prevPos.x, prevPos.y, prevPos.z);
          });
        });

        const lineGeo = new THREE.BufferGeometry();
        lineGeo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
        const lines = new THREE.LineSegments(lineGeo, lineMaterial);
        scene.add(lines);
        objectsRef.current.push(lines);
      }

      // Create HTML Label
      const div = document.createElement('div');
      div.className = `absolute text-[10px] font-mono font-bold px-2 py-1 bg-black/60 border backdrop-blur-sm rounded select-none pointer-events-none transition-opacity duration-200 ${getLayerColor(layer.type)}`;
      div.textContent = layer.type.toUpperCase();
      div.style.opacity = '0'; 
      
      const labelPos = new THREE.Vector3(startX + i * layerSpacingX, rows * nodeSpacingY / 2 + 20, 0);
      labelsRef.current.push({ element: div, position: labelPos });
      if(mountRef.current) mountRef.current.parentElement.appendChild(div);
    });

  }, [layers]);

  // --- 4. Mouse Interaction Handlers (Manual Override) ---
  const handleMouseDown = (e) => {
    if (!manualOverride) return;
    dragRef.current = { x: e.clientX, y: e.clientY, theta: cameraState.current.theta, phi: cameraState.current.phi };
  };

  const handleMouseMove = (e) => {
    if (!manualOverride || !dragRef.current) return;
    const dx = (e.clientX - dragRef.current.x) / window.innerWidth;
    const dy = (e.clientY - dragRef.current.y) / window.innerHeight;
    
    cameraState.current.theta = dragRef.current.theta - dx * 4;
    cameraState.current.phi = Math.max(0.1, Math.min(Math.PI - 0.1, dragRef.current.phi - dy * 4));
  };

  const handleMouseUp = () => { dragRef.current = null; };

  const handleWheel = (e) => {
     if (!manualOverride) return;
     cameraState.current.radius = Math.max(50, Math.min(1000, cameraState.current.radius + e.deltaY * 0.5));
  };

  return (
    <div 
      ref={mountRef} 
      className={`absolute inset-0 ${manualOverride ? 'cursor-move' : 'cursor-crosshair'}`}
      onMouseDown={handleMouseDown}
      onMouseMove={handleMouseMove}
      onMouseUp={handleMouseUp}
      onMouseLeave={handleMouseUp}
      onWheel={handleWheel}
    />
  );
};

// --- Main HUD Component ---

// New Component: Architecture Terminal Editor (Same as before)
const ArchitectureTerminal = ({ currentLayers, onSave, onClose }) => {
  const [jsonText, setJsonText] = useState(JSON.stringify(currentLayers, null, 2));
  const [error, setError] = useState(null);

  const handleSave = () => {
    try {
      const parsed = JSON.parse(jsonText);
      if (!Array.isArray(parsed)) throw new Error("Root must be an array of layers");
      onSave(parsed);
      onClose();
    } catch (err) {
      setError(err.message);
    }
  };

  const addTemplate = (template) => {
    try {
      const current = JSON.parse(jsonText);
      if (!Array.isArray(current)) {
         setJsonText(JSON.stringify([template], null, 2));
      } else {
         setJsonText(JSON.stringify([...current, template], null, 2));
      }
      setError(null);
    } catch (err) {
      setError("Fix JSON syntax before adding layers");
    }
  };

  return (
    <div className="absolute inset-0 z-[60] bg-black/90 backdrop-blur-lg flex flex-col animate-in fade-in duration-300">
      <div className="flex items-center justify-between p-4 border-b border-cyan-800 bg-black">
        <div className="flex items-center gap-3">
          <Terminal className="text-cyan-400" size={20} />
          <h2 className="text-cyan-400 font-mono tracking-widest text-lg">NEURAL_TERMINAL // EDITOR</h2>
        </div>
        <div className="flex gap-2">
          <button onClick={onClose} className="px-4 py-1 border border-cyan-800 text-cyan-600 hover:border-cyan-400 hover:text-cyan-400 transition-colors text-xs font-mono">[ESC] CANCEL</button>
          <button onClick={handleSave} className="px-4 py-1 bg-cyan-900/50 border border-cyan-500 text-cyan-300 hover:bg-cyan-500 hover:text-black transition-all text-xs font-mono flex items-center gap-2"><Save size={14} /> [CTRL+S] COMPILE</button>
        </div>
      </div>
      <div className="flex-1 flex overflow-hidden">
        <div className="flex-1 relative p-4">
          <textarea value={jsonText} onChange={(e) => { setJsonText(e.target.value); setError(null); }} className="w-full h-full bg-black border border-cyan-900/50 p-4 font-mono text-sm text-emerald-400 focus:outline-none focus:border-cyan-500 resize-none custom-scrollbar selection:bg-cyan-900 selection:text-white" spellCheck="false"/>
          {error && <div className="absolute bottom-8 left-8 right-8 bg-red-900/90 border border-red-500 p-3 text-red-200 text-xs font-mono flex items-center gap-2 shadow-lg animate-in slide-in-from-bottom-2"><AlertTriangle size={16} />ERROR: {error}</div>}
        </div>
        <div className="w-64 border-l border-cyan-900/30 bg-black/50 p-4 flex flex-col gap-4 overflow-y-auto">
          <div className="text-xs text-cyan-600 font-mono border-b border-cyan-900 pb-1">QUICK_INJECT</div>
          <div className="flex flex-col gap-2">
            {Object.entries(LAYER_TEMPLATES).map(([name, template]) => (
              <button key={name} onClick={() => addTemplate(template)} className="text-left px-3 py-2 border border-cyan-900/50 hover:border-cyan-500 hover:bg-cyan-900/20 text-cyan-400 text-xs font-mono transition-all flex items-center justify-between group">{name}<Plus size={12} className="opacity-0 group-hover:opacity-100" /></button>
            ))}
          </div>
          <div className="mt-auto pt-4 border-t border-cyan-900">
             <button onClick={() => setJsonText('[]')} className="w-full px-3 py-2 border border-red-900/50 hover:bg-red-900/20 text-red-400 text-xs font-mono transition-all flex items-center justify-center gap-2"><Trash2 size={14} /> CLEAR_BUFFER</button>
          </div>
        </div>
      </div>
    </div>
  );
};

const WeightHeatmap = ({ weights, onClose }) => {
  if (!weights || weights.length === 0) return null;
  const displayRows = weights.slice(0, 20);
  const displayCols = weights[0].slice(0, 20);
  return (
    <div className="absolute top-20 right-8 z-50 bg-black/80 backdrop-blur-md border border-cyan-500/50 p-4 rounded-none shadow-[0_0_30px_rgba(6,182,212,0.2)] w-80 animate-in fade-in slide-in-from-right-10">
      <div className="absolute -top-1 -left-1 w-3 h-3 border-t-2 border-l-2 border-cyan-400"></div>
      <div className="absolute -bottom-1 -right-1 w-3 h-3 border-b-2 border-r-2 border-cyan-400"></div>
      <div className="flex justify-between items-center mb-4 border-b border-cyan-900/50 pb-2">
        <h3 className="text-cyan-400 font-mono text-sm tracking-widest flex items-center gap-2 uppercase"><Activity size={14} />Synaptic Weights</h3>
        <button onClick={onClose} className="text-cyan-700 hover:text-cyan-400"><X size={16} /></button>
      </div>
      <div className="grid gap-px bg-cyan-900/30 p-1 border border-cyan-800 mb-2" style={{ gridTemplateColumns: `repeat(${displayCols.length}, 1fr)` }}>
        {displayRows.map((row, i) => row.map((val, j) => (
            <div key={`${i}-${j}`} className="aspect-square transition-colors duration-300" style={{ backgroundColor: val > 0 ? `rgba(6, 182, 212, ${Math.abs(val)})` : `rgba(244, 63, 94, ${Math.abs(val)})` }}/>
        )))}
      </div>
      <div className="flex justify-between text-cyan-600/80 text-[10px] font-mono">
        <span>TENSOR: [{weights.length}, {weights[0].length}]</span>
        <span>MEAN: {(weights.flat().reduce((a,b)=>a+b,0) / (weights.length * weights[0].length)).toFixed(3)}</span>
      </div>
    </div>
  );
};

export default function NeuralHUD() {
  const [layers, setLayers] = useState(PRESETS.SIMPLE_ANN);
  const [selectedLayer, setSelectedLayer] = useState(null);
  const [weights, setWeights] = useState(null);
  const [manualOverride, setManualOverride] = useState(false);
  const [showTerminal, setShowTerminal] = useState(false);
  
  useEffect(() => { if (showTerminal) setManualOverride(true); }, [showTerminal]);
  
  const manualOverrideRef = useRef(manualOverride);
  useEffect(() => { manualOverrideRef.current = manualOverride; }, [manualOverride]);
  
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const [gestureState, setGestureState] = useState({ cursor: {x:0.5, y:0.5}, isGrabbing: false, zoomDelta: 0 });
  
  const onCursorMove = useCallback((pos) => { if (!manualOverrideRef.current) setGestureState(prev => ({ ...prev, cursor: pos, zoomDelta: 0 })); }, []);
  const onGrab = useCallback((grabbing) => { if (!manualOverrideRef.current) setGestureState(prev => ({ ...prev, isGrabbing: grabbing })); }, []);
  const onZoom = useCallback((delta) => { if (!manualOverrideRef.current) setGestureState(prev => ({ ...prev, zoomDelta: delta })); }, []);

  const { isLoaded, error } = useHandTracking(videoRef, canvasRef, onCursorMove, onGrab, onZoom);

  const handleLayerSelect = (layer, index) => {
    if (index === 0) return; 
    const prevLayer = layers[index - 1];
    const prevSize = prevLayer.units || prevLayer.filters || 10;
    const currentSize = layer.units || layer.filters || 10;
    setWeights(generateRandomWeights(currentSize, prevSize));
    setSelectedLayer({ ...layer, index });
  };

  return (
    <div className="flex h-screen w-full bg-black text-cyan-100 font-mono overflow-hidden relative select-none">
      
      {/* CRT & Vignette */}
      <div className="absolute inset-0 z-50 pointer-events-none bg-[linear-gradient(rgba(18,16,16,0)_50%,rgba(0,0,0,0.25)_50%),linear-gradient(90deg,rgba(255,0,0,0.06),rgba(0,255,0,0.02),rgba(0,0,255,0.06))] bg-[length:100%_2px,3px_100%] pointer-events-none"></div>
      <div className="absolute inset-0 z-40 pointer-events-none opacity-40 bg-[radial-gradient(circle,transparent_40%,#000_120%)]"></div>

      {/* 3D Canvas */}
      <div className="absolute inset-0 z-0">
        <ThreeScene 
          layers={layers} 
          onSelectLayer={handleLayerSelect} 
          gestureState={gestureState}
          manualOverride={manualOverride}
        />
      </div>

      {/* Terminal */}
      {showTerminal && <ArchitectureTerminal currentLayers={layers} onSave={(newLayers) => setLayers(newLayers)} onClose={() => setShowTerminal(false)} />}

      {/* HUD Header */}
      <div className="absolute top-0 left-0 right-0 p-4 flex justify-between items-start z-10 bg-gradient-to-b from-black via-black/50 to-transparent">
        <div className="flex gap-4">
          <div className="border border-cyan-500/30 p-2 bg-cyan-950/20 backdrop-blur-md rounded-br-xl flex items-center gap-3 shadow-[0_0_15px_rgba(6,182,212,0.2)]">
            <Aperture className="text-cyan-400 animate-spin-slow" size={24} />
            <div>
              <h1 className="text-lg font-bold tracking-[0.2em] text-cyan-300">NEURAL.SYS_3D</h1>
              <div className="text-[10px] text-cyan-600 flex gap-2"><span>V.3.1.0</span><span className="animate-pulse text-emerald-500">VOLUMETRIC_MODE</span></div>
            </div>
          </div>
        </div>
        <div className="flex gap-2">
           {Object.keys(PRESETS).map(key => (
             <button key={key} onClick={() => setLayers(PRESETS[key])} className="px-3 py-1 border border-cyan-800 text-[10px] hover:bg-cyan-500/20 hover:border-cyan-400 transition-all bg-black/40">{key}</button>
           ))}
           <button onClick={() => setShowTerminal(true)} className="ml-2 px-3 py-1 border border-emerald-500/50 text-emerald-400 hover:bg-emerald-500/20 text-[10px] flex items-center gap-2 font-bold animate-pulse bg-black/40"><Terminal size={12} /> TERMINAL</button>
        </div>
      </div>

      {/* HUD Footer */}
      <div className="absolute bottom-0 left-0 w-full p-6 flex justify-between items-end z-10 bg-gradient-to-t from-black via-black/80 to-transparent pointer-events-none">
        <div className="flex flex-col gap-1">
          <div className="flex items-center gap-2 text-cyan-600 text-xs"><Wifi size={14} /> SIGNAL_STRENGTH_100%</div>
          <div className="mt-2 border-l-2 border-cyan-500 pl-3"><p className="text-sm text-white font-bold">{layers.reduce((a,b) => a + (b.units||b.filters||0), 0)} PARAMETERS</p><p className="text-xs text-cyan-500">RENDER_ENGINE: THREE.JS</p></div>
        </div>
        <div className="text-right pointer-events-auto">
          <button onClick={() => setManualOverride(!manualOverride)} className={`group flex flex-col items-end cursor-pointer transition-all ${manualOverride ? 'opacity-100' : 'opacity-70 hover:opacity-100'}`}>
            <div className="flex items-center gap-2 mb-1 border-b border-cyan-800 pb-1">
              <span className={`text-xs tracking-widest font-bold ${manualOverride ? 'text-red-500' : 'text-cyan-400'}`}>MANUAL_OVERRIDE</span>
              <div className={`w-3 h-3 rounded-full ${manualOverride ? 'bg-red-500 animate-pulse' : 'bg-cyan-900 border border-cyan-500'}`}></div>
            </div>
            <div className="text-[10px] text-cyan-600 flex flex-col items-end gap-1">
              {manualOverride ? (<><div className="flex items-center gap-1 text-red-400"><MousePointer size={12}/> DRAG_TO_ORBIT</div></>) : (<><div className="flex items-center gap-1 text-cyan-400"><Grab size={12}/> GRAB_TO_ORBIT</div><div className="flex items-center gap-1 text-fuchsia-400"><Scaling size={12}/> 2_HANDS_ZOOM</div></>)}
            </div>
          </button>
        </div>
      </div>

      {/* Webcam Widget */}
      <div className={`absolute bottom-24 right-6 w-48 h-36 z-20 border bg-black overflow-hidden rounded-lg shadow-[0_0_20px_rgba(6,182,212,0.3)] group transition-colors ${manualOverride ? 'border-red-900 opacity-50' : 'border-cyan-600 opacity-100'}`}>
        <div className="absolute top-0 left-0 w-2 h-2 border-t border-l border-cyan-400"></div><div className="absolute top-0 right-0 w-2 h-2 border-t border-r border-cyan-400"></div><div className="absolute bottom-0 left-0 w-2 h-2 border-b border-l border-cyan-400"></div><div className="absolute bottom-0 right-0 w-2 h-2 border-b border-r border-cyan-400"></div>
        <video ref={videoRef} autoPlay muted className={`w-full h-full object-cover transition-all ${manualOverride ? 'opacity-20 grayscale blur-sm' : 'opacity-50 grayscale group-hover:opacity-80'}`}/>
        <canvas ref={canvasRef} className={`absolute inset-0 w-full h-full ${manualOverride ? 'hidden' : 'block'}`} width={320} height={240}/>
        <div className="absolute top-1 left-2 text-[8px] font-bold bg-black/50 px-1">
          {manualOverride ? <span className="text-red-500">SENSOR_PAUSED</span> : <span className="text-cyan-400">{isLoaded ? "SENSOR_ACTIVE" : "INITIALIZING..."}</span>}
          {error && <span className="text-red-500 ml-1">ERR</span>}
        </div>
        <div className="absolute inset-0 flex items-center justify-center pointer-events-none"><Scan size={32} className={manualOverride ? "text-red-900" : "text-cyan-500/30"} /></div>
      </div>

      {/* Virtual Cursor (2D Overlay for 3D manipulation feedback) */}
      {isLoaded && !manualOverride && !showTerminal && (
        <div className="fixed pointer-events-none z-[100] transition-transform duration-75 ease-out" style={{ left: 0, top: 0, transform: `translate(${gestureState.cursor.x * window.innerWidth}px, ${gestureState.cursor.y * window.innerHeight}px)`}}>
          <div className={`relative -translate-x-1/2 -translate-y-1/2 ${gestureState.isGrabbing ? 'scale-75' : 'scale-100'} transition-transform`}>
             <div className={`w-8 h-8 rounded-full border-2 ${gestureState.isGrabbing ? 'border-red-500 bg-red-500/20' : 'border-cyan-400 bg-cyan-400/10'} shadow-[0_0_15px_currentColor] flex items-center justify-center`}>
                {gestureState.isGrabbing ? <div className="w-3 h-3 bg-red-500 rounded-full animate-pulse"></div> : <div className="w-1 h-1 bg-white rounded-full"></div>}
             </div>
             <div className="absolute top-1/2 left-full w-4 h-px bg-cyan-400/50"></div><div className="absolute top-1/2 right-full w-4 h-px bg-cyan-400/50"></div><div className="absolute left-1/2 top-full w-px h-4 bg-cyan-400/50"></div><div className="absolute left-1/2 bottom-full w-px h-4 bg-cyan-400/50"></div>
             <div className="absolute left-6 top-6 text-[8px] font-mono text-cyan-400 whitespace-nowrap">X:{(gestureState.cursor.x * 100).toFixed(0)} Y:{(gestureState.cursor.y * 100).toFixed(0)}</div>
          </div>
        </div>
      )}

      {selectedLayer && weights && <WeightHeatmap weights={weights} onClose={() => setSelectedLayer(null)} />}
      {error && <div className="absolute top-20 left-1/2 -translate-x-1/2 bg-red-900/80 text-white px-4 py-2 rounded border border-red-500 text-xs">{error} - Mouse control fallback enabled.</div>}
    </div>
  );
}