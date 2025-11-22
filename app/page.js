'use client';

import React, { useState, useEffect, useRef, useMemo, useCallback } from 'react';
import {
  Settings, ZoomIn, ZoomOut, Move, Layers, Activity, Eye, Code,
  Play, Maximize, GitBranch, Box, Cpu, ArrowRight, X,
  Aperture, Scan, Wifi, Battery, Radio, MousePointer, Keyboard,
  Terminal, Plus, Save, Trash2, AlertTriangle, Scaling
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

const getLayerColor = (type) => {
  // Neon/Cyberpunk Palette
  switch (type.toLowerCase()) {
    case 'input': return 'bg-cyan-500 border-cyan-400 shadow-[0_0_15px_rgba(6,182,212,0.6)]';
    case 'dense': return 'bg-emerald-500 border-emerald-400 shadow-[0_0_15px_rgba(16,185,129,0.6)]';
    case 'conv2d': return 'bg-fuchsia-500 border-fuchsia-400 shadow-[0_0_15px_rgba(217,70,239,0.6)]';
    case 'lstm': return 'bg-amber-500 border-amber-400 shadow-[0_0_15px_rgba(245,158,11,0.6)]';
    case 'output': return 'bg-rose-500 border-rose-400 shadow-[0_0_15px_rgba(244,63,94,0.6)]';
    case 'flatten': return 'bg-slate-400 border-slate-300 shadow-[0_0_15px_rgba(148,163,184,0.6)]';
    default: return 'bg-indigo-500 border-indigo-400 shadow-[0_0_15px_rgba(99,102,241,0.6)]';
  }
};

// --- Gesture Logic (MediaPipe) ---

const useHandTracking = (videoRef, canvasRef, onCursorMove, onPinch, onZoom) => {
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
          numHands: 2 // Enable 2 hands for Zoom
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

    // --- TWO HAND ZOOM LOGIC ---
    if (results.landmarks && results.landmarks.length === 2) {
      const h1 = results.landmarks[0][8]; // Index tip hand 1
      const h2 = results.landmarks[1][8]; // Index tip hand 2

      // Calculate distance between hands
      const dist = Math.hypot(h1.x - h2.x, h1.y - h2.y);

      // Visuals: Draw line connecting hands
      ctx.strokeStyle = "#f472b6"; // Pink for zoom
      ctx.lineWidth = 2;
      ctx.setLineDash([5, 5]);
      ctx.beginPath();
      ctx.moveTo(h1.x * width, h1.y * height);
      ctx.lineTo(h2.x * width, h2.y * height);
      ctx.stroke();
      ctx.setLineDash([]);

      if (lastZoomDist.current !== null) {
        const delta = dist - lastZoomDist.current;
        if (Math.abs(delta) > 0.002) { // Sensitivity threshold
          onZoom(delta);
        }
      }
      lastZoomDist.current = dist;

      // Also draw skeletons (optional, for feedback)
      results.landmarks.forEach(landmarks => drawSkeleton(ctx, landmarks, width, height, "#f472b6"));

    } else {
      lastZoomDist.current = null; // Reset zoom tracking

      // --- ONE HAND CURSOR/PINCH LOGIC ---
      if (results.landmarks && results.landmarks.length === 1) {
        const landmarks = results.landmarks[0];
        drawSkeleton(ctx, landmarks, width, height, "#00ffcc");

        const indexTip = landmarks[8];
        const thumbTip = landmarks[4];

        const dx = indexTip.x - thumbTip.x;
        const dy = indexTip.y - thumbTip.y;
        const distance = Math.sqrt(dx * dx + dy * dy);
        const isPinching = distance < 0.05;

        // Invert X for mirror effect
        onCursorMove({ x: (1 - indexTip.x), y: indexTip.y });
        onPinch(isPinching);

        // Draw Cursor on Mini Map
        ctx.fillStyle = isPinching ? "#ff0055" : "#00ffcc";
        ctx.beginPath();
        ctx.arc(indexTip.x * width, indexTip.y * height, 5, 0, 2 * Math.PI);
        ctx.fill();
      }
    }

    requestRef.current = requestAnimationFrame(detect);
  }, [onCursorMove, onPinch, onZoom]);

  // Helper to draw skeleton
  const drawSkeleton = (ctx, landmarks, w, h, color) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    const connections = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12]];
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
          videoRef.current.addEventListener("loadeddata", () => {
            detect();
          });
        })
        .catch(err => setError("Camera permission denied."));
    }
    return () => cancelAnimationFrame(requestRef.current);
  }, [isLoaded, detect]);

  return { isLoaded, error };
};


// --- Components ---

// New Component: Architecture Terminal Editor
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
    <div className="absolute inset-0 z-60 bg-black/90 backdrop-blur-lg flex flex-col animate-in fade-in duration-300">
      {/* Terminal Header */}
      <div className="flex items-center justify-between p-4 border-b border-cyan-800 bg-black">
        <div className="flex items-center gap-3">
          <Terminal className="text-cyan-400" size={20} />
          <h2 className="text-cyan-400 font-mono tracking-widest text-lg">NEURAL_TERMINAL // EDITOR</h2>
        </div>
        <div className="flex gap-2">
          <button
            onClick={onClose}
            className="px-4 py-1 border border-cyan-800 text-cyan-600 hover:border-cyan-400 hover:text-cyan-400 transition-colors text-xs font-mono"
          >
            [ESC] CANCEL
          </button>
          <button
            onClick={handleSave}
            className="px-4 py-1 bg-cyan-900/50 border border-cyan-500 text-cyan-300 hover:bg-cyan-500 hover:text-black transition-all text-xs font-mono flex items-center gap-2"
          >
            <Save size={14} /> [CTRL+S] COMPILE
          </button>
        </div>
      </div>

      {/* Main Editor Area */}
      <div className="flex-1 flex overflow-hidden">
        {/* Text Area */}
        <div className="flex-1 relative p-4">
          <textarea
            value={jsonText}
            onChange={(e) => { setJsonText(e.target.value); setError(null); }}
            className="w-full h-full bg-black border border-cyan-900/50 p-4 font-mono text-sm text-emerald-400 focus:outline-none focus:border-cyan-500 resize-none custom-scrollbar selection:bg-cyan-900 selection:text-white"
            spellCheck="false"
          />
          {error && (
            <div className="absolute bottom-8 left-8 right-8 bg-red-900/90 border border-red-500 p-3 text-red-200 text-xs font-mono flex items-center gap-2 shadow-lg animate-in slide-in-from-bottom-2">
              <AlertTriangle size={16} />
              ERROR: {error}
            </div>
          )}
        </div>

        {/* Sidebar Tools */}
        <div className="w-64 border-l border-cyan-900/30 bg-black/50 p-4 flex flex-col gap-4 overflow-y-auto">
          <div className="text-xs text-cyan-600 font-mono border-b border-cyan-900 pb-1">QUICK_INJECT</div>
          <div className="flex flex-col gap-2">
            {Object.entries(LAYER_TEMPLATES).map(([name, template]) => (
              <button
                key={name}
                onClick={() => addTemplate(template)}
                className="text-left px-3 py-2 border border-cyan-900/50 hover:border-cyan-500 hover:bg-cyan-900/20 text-cyan-400 text-xs font-mono transition-all flex items-center justify-between group"
              >
                {name}
                <Plus size={12} className="opacity-0 group-hover:opacity-100" />
              </button>
            ))}
          </div>

          <div className="mt-auto pt-4 border-t border-cyan-900">
            <button
              onClick={() => setJsonText('[]')}
              className="w-full px-3 py-2 border border-red-900/50 hover:bg-red-900/20 text-red-400 text-xs font-mono transition-all flex items-center justify-center gap-2"
            >
              <Trash2 size={14} /> CLEAR_BUFFER
            </button>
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
        <h3 className="text-cyan-400 font-mono text-sm tracking-widest flex items-center gap-2 uppercase">
          <Activity size={14} />
          Synaptic Weights
        </h3>
        <button onClick={onClose} className="text-cyan-700 hover:text-cyan-400">
          <X size={16} />
        </button>
      </div>

      <div className="grid gap-px bg-cyan-900/30 p-1 border border-cyan-800 mb-2"
        style={{ gridTemplateColumns: `repeat(${displayCols.length}, 1fr)` }}>
        {displayRows.map((row, i) =>
          row.map((val, j) => (
            <div
              key={`${i}-${j}`}
              className="aspect-square transition-colors duration-300"
              style={{
                backgroundColor: val > 0
                  ? `rgba(6, 182, 212, ${Math.abs(val)})` // Cyan for positive
                  : `rgba(244, 63, 94, ${Math.abs(val)})`  // Red for negative
              }}
            />
          ))
        )}
      </div>

      <div className="flex justify-between text-cyan-600/80 text-[10px] font-mono">
        <span>TENSOR_SHAPE: [{weights.length}, {weights[0].length}]</span>
        <span>MEAN_VAL: {(weights.flat().reduce((a, b) => a + b, 0) / (weights.length * weights[0].length)).toFixed(3)}</span>
      </div>
    </div>
  );
};

const InteractiveCanvas = ({ layers, onSelectLayer, gestureState, manualOverride }) => {
  const [transform, setTransform] = useState({ x: 0, y: 0, k: 1 });
  const [dragStart, setDragStart] = useState(null);
  const containerRef = useRef(null);

  // Keyboard Navigation
  useEffect(() => {
    if (!manualOverride) return;

    const handleKeyDown = (e) => {
      const step = 40;
      switch (e.key) {
        case 'ArrowUp':
          setTransform(p => ({ ...p, y: p.y + step }));
          break;
        case 'ArrowDown':
          setTransform(p => ({ ...p, y: p.y - step }));
          break;
        case 'ArrowLeft':
          setTransform(p => ({ ...p, x: p.x + step }));
          break;
        case 'ArrowRight':
          setTransform(p => ({ ...p, x: p.x - step }));
          break;
        case '+':
        case '=':
          setTransform(p => ({ ...p, k: Math.min(p.k * 1.1, 5) }));
          break;
        case '-':
        case '_':
          setTransform(p => ({ ...p, k: Math.max(p.k / 1.1, 0.2) }));
          break;
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [manualOverride]);

  // Mouse/Trackpad Interaction
  const handleWheel = useCallback((e) => {
    if (e.ctrlKey || e.metaKey) {
      const newK = Math.min(Math.max(0.2, transform.k - e.deltaY * 0.01), 5);
      setTransform(p => ({ ...p, k: newK }));
    } else {
      setTransform(p => ({ ...p, x: p.x - e.deltaX, y: p.y - e.deltaY }));
    }
  }, [transform]);

  // Gesture Interaction
  useEffect(() => {
    // Disable gesture response if manual override is active
    if (manualOverride) return;

    const { cursor, isPinching, zoomDelta } = gestureState;
    if (!containerRef.current) return;

    const screenX = cursor.x * window.innerWidth;
    const screenY = cursor.y * window.innerHeight;

    // --- ZOOM LOGIC ---
    if (zoomDelta !== 0) {
      setTransform(prev => {
        // Adjust zoom sensitivity here
        const multiplier = 3.0;
        const newK = Math.min(Math.max(0.2, prev.k + zoomDelta * multiplier), 5);
        return { ...prev, k: newK };
      });
      return; // Skip drag if zooming
    }

    // --- PAN/DRAG LOGIC ---
    if (isPinching) {
      if (!dragStart) {
        setDragStart({
          mx: screenX,
          my: screenY,
          tx: transform.x,
          ty: transform.y
        });
      } else {
        const dx = screenX - dragStart.mx;
        const dy = screenY - dragStart.my;
        setTransform(prev => ({
          ...prev,
          x: dragStart.tx + dx,
          y: dragStart.ty + dy
        }));
      }
    } else {
      if (dragStart) setDragStart(null);
    }
  }, [gestureState, dragStart, manualOverride]);

  // Mouse Handlers (Fallback/Override)
  const handleMouseDown = (e) => {
    if (e.button === 0) setDragStart({ mx: e.clientX, my: e.clientY, tx: transform.x, ty: transform.y });
  };
  const handleMouseMove = (e) => {
    if (dragStart && manualOverride) { // Standard mouse drag mainly for manual mode
      setTransform({
        ...transform,
        x: dragStart.tx + (e.clientX - dragStart.mx),
        y: dragStart.ty + (e.clientY - dragStart.my)
      });
    }
  };
  const handleMouseUp = () => setDragStart(null);

  // Layout Calculation
  const layout = useMemo(() => {
    const nodes = [];
    const layerSpacing = 300;
    const nodeSpacing = 60;

    layers.forEach((layer, layerIndex) => {
      const count = layer.units || layer.filters || 1;
      const visualCount = Math.min(count, 16);
      const startY = -(visualCount * nodeSpacing) / 2;

      const layerNodes = [];
      for (let i = 0; i < visualCount; i++) {
        layerNodes.push({
          id: `l${layerIndex}-n${i}`,
          x: layerIndex * layerSpacing,
          y: startY + i * nodeSpacing,
          isPlaceholder: i === 15 && count > 16
        });
      }
      nodes.push({ ...layer, visualNodes: layerNodes, totalUnits: count });
    });
    return nodes;
  }, [layers]);

  // Center Initial View
  useEffect(() => {
    if (containerRef.current && layout.length > 0) {
      const centerX = containerRef.current.clientWidth / 2;
      const centerY = containerRef.current.clientHeight / 2;
      const totalWidth = (layout.length - 1) * 300;
      setTransform({ x: centerX - totalWidth / 2, y: centerY, k: 0.8 });
    }
  }, [layers]);

  return (
    <div
      ref={containerRef}
      className={`absolute inset-0 overflow-hidden ${manualOverride ? 'cursor-move' : 'cursor-crosshair'}`}
      onWheel={handleWheel}
      onMouseDown={handleMouseDown}
      onMouseMove={handleMouseMove}
      onMouseUp={handleMouseUp}
      onMouseLeave={handleMouseUp}
    >
      {/* Isometric Grid Floor */}
      <div
        className="absolute inset-0 pointer-events-none opacity-20"
        style={{
          backgroundImage: `
            linear-gradient(rgba(6, 182, 212, 0.3) 1px, transparent 1px),
            linear-gradient(90deg, rgba(6, 182, 212, 0.3) 1px, transparent 1px)
          `,
          backgroundSize: `${50 * transform.k}px ${50 * transform.k}px`,
          backgroundPosition: `${transform.x}px ${transform.y}px`,
          transform: 'perspective(500px) rotateX(20deg)', // Slight 3D effect
          transformOrigin: 'center 80%'
        }}
      />

      <div
        style={{
          transform: `translate(${transform.x}px, ${transform.y}px) scale(${transform.k})`,
          transformOrigin: '0 0',
          transition: dragStart ? 'none' : 'transform 0.1s ease-out' // Smooth drift
        }}
        className="absolute top-0 left-0"
      >
        <svg className="overflow-visible pointer-events-none">
          {layout.map((layer, i) => {
            if (i === layout.length - 1) return null;
            const nextLayer = layout[i + 1];
            return layer.visualNodes.map(startNode =>
              nextLayer.visualNodes.map(endNode => (
                <line
                  key={`${startNode.id}-${endNode.id}`}
                  x1={startNode.x} y1={startNode.y} x2={endNode.x} y2={endNode.y}
                  stroke="#06b6d4"
                  strokeWidth={1}
                  strokeOpacity={0.15}
                />
              ))
            );
          })}
        </svg>

        {layout.map((layer, i) => (
          <div key={i} className="absolute" style={{ left: i * 300, top: 0 }}>
            {/* Layer HUD Label */}
            <div
              className="absolute -top-24 left-1/2 -translate-x-1/2 flex flex-col items-center pointer-events-auto cursor-pointer group"
              onClick={(e) => { e.stopPropagation(); onSelectLayer(layer, i); }}
            >
              <div className="text-[10px] text-cyan-500 font-mono mb-1 tracking-widest opacity-70">LAYER_{i}</div>
              <div className={`px-4 py-2 bg-black/80 border backdrop-blur-sm text-xs font-bold text-white shadow-[0_0_10px_rgba(0,0,0,0.5)] transition-all group-hover:scale-110 group-hover:shadow-[0_0_20px_rgba(6,182,212,0.4)] ${getLayerColor(layer.type)}`}>
                {layer.type.toUpperCase()}
              </div>
              <div className="w-px h-8 bg-linear-to-b from-cyan-500 to-transparent"></div>
            </div>

            {/* Nodes */}
            {layer.visualNodes.map((node) => (
              <div
                key={node.id}
                className={`absolute rounded-full border transition-all duration-500 ${getLayerColor(layer.type)}`}
                style={{
                  width: 20, height: 20, left: -10, top: node.y - 10,
                  boxShadow: `0 0 ${10 + Math.random() * 10}px currentColor` // Pulsing glow
                }}
              />
            ))}
          </div>
        ))}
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

  // Auto-switch manual override when terminal is open (user needs keyboard)
  useEffect(() => {
    if (showTerminal) {
      setManualOverride(true);
    }
  }, [showTerminal]);

  // Ref to access state inside callbacks without recreating them
  const manualOverrideRef = useRef(manualOverride);
  useEffect(() => { manualOverrideRef.current = manualOverride; }, [manualOverride]);

  // Gesture State
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const [gestureState, setGestureState] = useState({
    cursor: { x: 0.5, y: 0.5 },
    isPinching: false,
    zoomDelta: 0
  });

  const onCursorMove = useCallback((pos) => {
    if (!manualOverrideRef.current) {
      setGestureState(prev => ({ ...prev, cursor: pos, zoomDelta: 0 })); // Reset zoom when moving cursor
    }
  }, []);

  const onPinch = useCallback((pinching) => {
    if (!manualOverrideRef.current) {
      setGestureState(prev => ({ ...prev, isPinching: pinching }));
    }
  }, []);

  const onZoom = useCallback((delta) => {
    if (!manualOverrideRef.current) {
      setGestureState(prev => ({ ...prev, zoomDelta: delta }));
    }
  }, []);

  const { isLoaded, error } = useHandTracking(videoRef, canvasRef, onCursorMove, onPinch, onZoom);

  // Handle Layer Click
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

      {/* --- CRT Scanline Overlay --- */}
      <div className="absolute inset-0 z-50 bg-[linear-gradient(rgba(18,16,16,0)_50%,rgba(0,0,0,0.25)_50%),linear-gradient(90deg,rgba(255,0,0,0.06),rgba(0,255,0,0.02),rgba(0,0,255,0.06))] bg-size-[100%_2px,3px_100%] pointer-events-none"></div>
      <div className="absolute inset-0 z-40 pointer-events-none opacity-10 bg-[radial-gradient(circle,transparent_50%,#000_150%)]"></div>

      {/* --- Main 3D Canvas --- */}
      <div className="absolute inset-0 z-0">
        <InteractiveCanvas
          layers={layers}
          onSelectLayer={handleLayerSelect}
          gestureState={gestureState}
          manualOverride={manualOverride}
        />
      </div>

      {/* --- Terminal Modal --- */}
      {showTerminal && (
        <ArchitectureTerminal
          currentLayers={layers}
          onSave={(newLayers) => setLayers(newLayers)}
          onClose={() => setShowTerminal(false)}
        />
      )}

      {/* --- HUD Interface --- */}

      {/* Top Bar */}
      <div className="absolute top-0 left-0 right-0 p-4 flex justify-between items-start z-10 bg-linear-to-b from-black via-black/50 to-transparent">
        <div className="flex gap-4">
          <div className="border border-cyan-500/30 p-2 bg-cyan-950/20 backdrop-blur-md rounded-br-xl flex items-center gap-3 shadow-[0_0_15px_rgba(6,182,212,0.2)]">
            <Aperture className="text-cyan-400 animate-spin-slow" size={24} />
            <div>
              <h1 className="text-lg font-bold tracking-[0.2em] text-cyan-300">NEURAL.SYS</h1>
              <div className="text-[10px] text-cyan-600 flex gap-2">
                <span>V.2.5.0</span>
                <span className="animate-pulse text-emerald-500">ONLINE</span>
              </div>
            </div>
          </div>
        </div>

        <div className="flex gap-2">
          {Object.keys(PRESETS).map(key => (
            <button
              key={key}
              onClick={() => setLayers(PRESETS[key])}
              className="px-3 py-1 border border-cyan-800 text-[10px] hover:bg-cyan-500/20 hover:border-cyan-400 transition-all bg-black/40"
            >
              {key}
            </button>
          ))}
          {/* Terminal Toggle */}
          <button
            onClick={() => setShowTerminal(true)}
            className="ml-2 px-3 py-1 border border-emerald-500/50 text-emerald-400 hover:bg-emerald-500/20 text-[10px] flex items-center gap-2 font-bold animate-pulse bg-black/40"
          >
            <Terminal size={12} /> TERMINAL_ACCESS
          </button>
        </div>
      </div>

      {/* Bottom HUD Stats */}
      <div className="absolute bottom-0 left-0 w-full p-6 flex justify-between items-end z-10 bg-linear-to-t from-black via-black/80 to-transparent pointer-events-none">
        <div className="flex flex-col gap-1">
          <div className="flex items-center gap-2 text-cyan-600 text-xs">
            <Wifi size={14} /> SIGNAL_STRENGTH_100%
          </div>
          <div className="flex items-center gap-2 text-cyan-600 text-xs">
            <Battery size={14} /> SYS_POWER_OPTIMAL
          </div>
          <div className="mt-2 border-l-2 border-cyan-500 pl-3">
            <p className="text-sm text-white font-bold">{layers.reduce((a, b) => a + (b.units || b.filters || 0), 0)} PARAMETERS</p>
            <p className="text-xs text-cyan-500">ARCHITECTURE_LOADED</p>
          </div>
        </div>

        {/* Control Mode Switch */}
        <div className="text-right pointer-events-auto">
          <button
            onClick={() => setManualOverride(!manualOverride)}
            className={`group flex flex-col items-end cursor-pointer transition-all ${manualOverride ? 'opacity-100' : 'opacity-70 hover:opacity-100'}`}
          >
            <div className="flex items-center gap-2 mb-1 border-b border-cyan-800 pb-1">
              <span className={`text-xs tracking-widest font-bold ${manualOverride ? 'text-red-500' : 'text-cyan-400'}`}>
                MANUAL_OVERRIDE
              </span>
              <div className={`w-3 h-3 rounded-full ${manualOverride ? 'bg-red-500 animate-pulse' : 'bg-cyan-900 border border-cyan-500'}`}></div>
            </div>

            <div className="text-[10px] text-cyan-600 flex flex-col items-end gap-1">
              {manualOverride ? (
                <>
                  <div className="flex items-center gap-1 text-red-400"><MousePointer size={12} /> MOUSE_ENABLED</div>
                  <div className="flex items-center gap-1 text-red-400"><Keyboard size={12} /> KEYBOARD_ENABLED</div>
                </>
              ) : (
                <>
                  <div className="flex items-center gap-1 text-cyan-400"><Scan size={12} /> GESTURE_ACTIVE</div>
                  <div className="flex items-center gap-1 opacity-50">MOUSE_DISABLED</div>
                </>
              )}
            </div>
          </button>
        </div>
      </div>

      {/* --- Webcam Widget (Bottom Right) --- */}
      <div className={`absolute bottom-24 right-6 w-48 h-36 z-20 border bg-black overflow-hidden rounded-lg shadow-[0_0_20px_rgba(6,182,212,0.3)] group transition-colors ${manualOverride ? 'border-red-900 opacity-50' : 'border-cyan-600 opacity-100'}`}>
        {/* Corner Markers */}
        <div className="absolute top-0 left-0 w-2 h-2 border-t border-l border-cyan-400"></div>
        <div className="absolute top-0 right-0 w-2 h-2 border-t border-r border-cyan-400"></div>
        <div className="absolute bottom-0 left-0 w-2 h-2 border-b border-l border-cyan-400"></div>
        <div className="absolute bottom-0 right-0 w-2 h-2 border-b border-r border-cyan-400"></div>

        <video
          ref={videoRef}
          autoPlay
          muted
          className={`w-full h-full object-cover transition-all ${manualOverride ? 'opacity-20 grayscale blur-sm' : 'opacity-50 grayscale group-hover:opacity-80'}`}
        />
        <canvas
          ref={canvasRef}
          className={`absolute inset-0 w-full h-full ${manualOverride ? 'hidden' : 'block'}`}
          width={320} height={240}
        />

        {/* Status Label */}
        <div className="absolute top-1 left-2 text-[8px] font-bold bg-black/50 px-1">
          {manualOverride ? (
            <span className="text-red-500">SENSOR_PAUSED</span>
          ) : (
            <span className="text-cyan-400">{isLoaded ? "SENSOR_ACTIVE" : "INITIALIZING..."}</span>
          )}
          {error && <span className="text-red-500 ml-1">ERR</span>}
          {gestureState.zoomDelta !== 0 && !manualOverride && <span className="text-fuchsia-400 ml-2 animate-pulse">ZOOM_LINK_ESTABLISHED</span>}
        </div>
        {/* Reticle Overlay */}
        <div className="absolute inset-0 flex items-center justify-center pointer-events-none">
          <Scan size={32} className={manualOverride ? "text-red-900" : "text-cyan-500/30"} />
        </div>
      </div>

      {/* --- Virtual Cursor --- */}
      {isLoaded && !manualOverride && !showTerminal && (
        <div
          className="fixed pointer-events-none z-100 transition-transform duration-75 ease-out"
          style={{
            left: 0, top: 0,
            transform: `translate(${gestureState.cursor.x * window.innerWidth}px, ${gestureState.cursor.y * window.innerHeight}px)`
          }}
        >
          <div className={`relative -translate-x-1/2 -translate-y-1/2 ${gestureState.isPinching ? 'scale-75' : 'scale-100'} transition-transform`}>
            {/* Cursor Ring */}
            <div className={`w-8 h-8 rounded-full border-2 ${gestureState.isPinching ? 'border-red-500 bg-red-500/20' : 'border-cyan-400 bg-cyan-400/10'} shadow-[0_0_15px_currentColor] flex items-center justify-center`}>
              <div className="w-1 h-1 bg-white rounded-full"></div>
            </div>
            {/* Crosshairs */}
            <div className="absolute top-1/2 left-full w-4 h-px bg-cyan-400/50"></div>
            <div className="absolute top-1/2 right-full w-4 h-px bg-cyan-400/50"></div>
            <div className="absolute left-1/2 top-full w-px h-4 bg-cyan-400/50"></div>
            <div className="absolute left-1/2 bottom-full w-px h-4 bg-cyan-400/50"></div>
            {/* Coordinates */}
            <div className="absolute left-6 top-6 text-[8px] font-mono text-cyan-400 whitespace-nowrap">
              X:{(gestureState.cursor.x * 100).toFixed(0)} Y:{(gestureState.cursor.y * 100).toFixed(0)}
            </div>
          </div>
        </div>
      )}

      {/* Weight Modal */}
      {selectedLayer && weights && (
        <WeightHeatmap weights={weights} onClose={() => setSelectedLayer(null)} />
      )}

      {error && (
        <div className="absolute top-20 left-1/2 -translate-x-1/2 bg-red-900/80 text-white px-4 py-2 rounded border border-red-500 text-xs">
          {error} - Mouse control fallback enabled.
        </div>
      )}

    </div>
  );
}