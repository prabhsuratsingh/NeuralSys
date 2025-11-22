# 🧠 neural.sys — 3D Neural Network Visualizer with Gesture Control

**neural.sys** is an interactive **3D neural network architecture visualizer** built with **React**, **Three.js**, and **MediaPipe hand tracking**.
It enables users to explore neural network structures in real time using **gesture control** or **manual mouse/keyboard override**, and supports **custom architecture editing** through an integrated terminal.

---

## ✨ Features

### 🕹 Interaction Modes

* **Gesture-based control** using **MediaPipe Hand Landmarker**

  * **Grab (closed fist)** → Orbit / rotate the camera
  * **Two-hand pinch** → Zoom in/out
* **Manual override mode** (mouse + wheel zoom) for traditional control

### 🧱 Network Rendering

* Real-time **volumetric 3D rendering** of NN layers
* Supports common layers like Dense, Conv2D, LSTM, Flatten, Dropout, Output
* Animated node pulsing & visualized inter-layer connections
* Dynamic auto-generated **labels** and clean responsive layout
* Built-in presets:

  * Simple ANN
  * CNN
  * LSTM RNN
  * GAN Generator

### 💻 Custom Architecture Editor

* Built-in **terminal-style JSON editor**
* Inject layer templates with one click
* Live re-render of updated networks

### 🔍 Weight Visualization

* Random weight matrix generator
* Heatmap viewer (per layer connection)

---

## 🛠 Tech Stack

| Technology                            | Purpose                        |
| ------------------------------------- | ------------------------------ |
| **React (Next.js Client Components)** | UI and state orchestration     |
| **Three.js**                          | 3D rendering engine            |
| **MediaPipe HandLandmarker**          | Gesture recognition & tracking |
| **TailwindCSS**                       | Styling & layout               |
| **Lucide-React**                      | Icon set                       |

---

## 🚀 Getting Started

### **Installation**

```bash
git clone https://github.com/prabhsuratsingh/NeuralSys
cd NeuralSys
npm install
```

### **Run Development Server**

```bash
npm run dev
```

### **Build for Production**

```bash
npm run build
npm start
```

---

## 🎮 Controls

### **Gesture Mode**

| Action         | Gesture                    |
| -------------- | -------------------------- |
| Orbit Camera   | Closed fist & move hand    |
| Zoom           | Two-hand spacing           |
| Hover Cursor   | Single-hand index movement |
| Pause Gestures | Enable MANUAL_OVERRIDE     |

### **Manual Mode**

| Action        | Input                 |
| ------------- | --------------------- |
| Orbit Camera  | Mouse drag            |
| Zoom          | Mouse wheel           |
| Toggle Manual | HUD > MANUAL_OVERRIDE |

---

## 🧪 Quick Start with Presets

Click the preset buttons in the header to load:

```
SIMPLE_ANN | CNN | LSTM_RNN | GAN_GENERATOR
```

---

## 🧱 Custom JSON Example

```json
[
  { "type": "Input", "units": 4 },
  { "type": "Dense", "units": 64, "activation": "relu" },
  { "type": "Output", "units": 2, "activation": "softmax" }
]
```

---

## 🧩 Roadmap

* [ ] Layer-to-layer animated feed-forward simulation
* [ ] Model training / weight streaming from TensorFlow.js
* [ ] Import/export .json / .onnx files
* [ ] VR / AR mode support

---

## 🤝 Contributing

Pull requests welcome!
Open an issue to discuss new features or bug fixes.

---

## 📄 License

MIT License • © 2025 Prabhsurat Singh

---

## ⭐ Support

If you like this project, consider star ⭐ the repository!

