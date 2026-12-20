# Camera-Based Unmarked Road Segmentation & APF Path Planning

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.7%2B-green.svg)](https://opencv.org/)
[![NumPy](https://img.shields.io/badge/NumPy-1.23%2B-013243.svg)](https://numpy.org/)
[![Platform](https://img.shields.io/badge/Tested%20On-Raspberry%20Pi%204%20%7C%20Laptop%20CPU-lightgrey.svg)](#hardware-testbed-2022-field-trials)

A lightweight, CPU-only monocular vision pipeline for **unmarked road segmentation** and **Artificial Potential Field (APF) local path planning**, designed for unstructured Indian campus roads under harsh shadows, low light, and monsoon rain—originally developed and field-tested on an electric golf cart powered by an overclocked **Raspberry Pi 4 (no GPU/NPU)** as part of an MSc Computer Science thesis (IIITM-K / CUSAT, 2022).

<p align="center">
  <img src="docs/images/demo_dashboard.png" alt="4-panel demo showing input image, HSV shadow suppression, APF vector field, and projected trajectory" width="90%">
  <br>
  <em>End-to-end CPU output from <code>run_demo.py</code>: Input RGB &rarr; HSV shadow suppression &amp; seeds &rarr; 16&times;9 APF vector field &rarr; segmented drivable area with projected trajectory.</em>
</p>

---

## Why This Project?

Deep semantic segmentation models (such as Cityscapes-trained DeepLabV3) struggle on unmarked interlocking-paver roads, puddle reflections, and tree shadows—and run too slowly on bare edge CPUs without neural accelerators. This project tackles both constraints using two classical, interpretable computer vision modules:

1. **HSV Achromatic-Filtered Multi-Seed Region Growing (`src/road_segmentation.py`):** Normalizes HSV channels independently, suppresses unstable hue in low-saturation, deep-shadow, and specular-glare zones, and grows the drivable road directly from automatic seeds ahead of the vehicle.
2. **Coarse-Grid Artificial Potential Field Local Planner (`src/path_planner.py`):** Downsamples the segmented road mask onto a `16×9` grid, places an attractive target at the farthest visible drivable row, assigns distance-scaled repulsive forces to road edges/obstacles, and integrates a smooth trajectory back into image coordinates.

> **Repository Scope:** The full 2022 MSc report also benchmarked off-the-shelf TensorFlow Lite models (**EfficientDet-Lite1** for bounding-box obstacle detection and **MiDaS v2.1 small** for monocular depth). This repository isolates the two original algorithmic contributions—road segmentation and APF path planning—with zero heavy ML dependencies so anyone can clone and test the pipeline on a laptop in seconds.

---

## Quickstart (Run on Any Laptop)

Only `numpy`, `opencv-python`, and `matplotlib` are required.

```bash
git clone [https://github.com/KishanKartha/unmarked-road-segmentation-apf.git](https://github.com/KishanKartha/unmarked-road-segmentation-apf.git)
cd unmarked-road-segmentation-apf

pip install -r requirements.txt

# Dry / sunny / shadowed road
python run_demo.py --image samples/dry_road.jpg --save outputs/dry_result.png

# Wet / water-logged road after rain
python run_demo.py --image samples/wet_road.jpg --rain --save outputs/wet_result.png
```

### CLI Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--image` | *(required)* | Path to an input road image (`.jpg`, `.png`) |
| `--rain` | `False` | Disables the dry-weather bright-surface boost (`B,G,R > 165 -> V = 255`) to handle puddle glare |
| `--roi-lower-half` | `False` | Processes only the bottom 50% of the frame for faster edge execution |
| `--scale` | `0.2` | Downscale factor before HSV filtering and region growing (`0.2` = 1/5 resolution) |
| `--tolerance` | `4` | Intensity difference threshold (`±tol`) for 8-connected neighbor acceptance |
| `--save` | `None` | Saves the 4-panel diagnostic plot to disk |
| `--no-show` | `False` | Runs headless without opening a Matplotlib window |

---

## Pipeline Overview

```text
Monocular RGB Frame
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│ 1. HSV Shadow & Glare Preprocessing (1/5 Resolution)     │
│    • Min-max stretch H, S, V channels to [0, 255]        │
│    • Clamp red hue wrap-around (H > 240 or H < 10 → 255) │
│    • Zero unstable hue: S < 40, V < 30, or V > 230       │
│    • Project to uniform grayscale intensity map          │
└───────────────────────────┬──────────────────────────────┘
                            ▼
┌──────────────────────────────────────────────────────────┐
│ 2. Multi-Seed 8-Neighbor Region Growing                  │
│    • 7 automatic seeds across lower road strip           │
│    • 8-connected BFS flood fill (|ΔI| < tolerance)       │
│    • Dual 5×5 median filter + morphological cleanup      │
└───────────────────────────┬──────────────────────────────┘
                            ▼
┌──────────────────────────────────────────────────────────┐
│ 3. Coarse-Grid Artificial Potential Field (16×9)         │
│    • Extract outer road boundaries / internal obstacles  │
│    • Attractive goal at farthest visible road center     │
│    • Row-scaled curb/obstacle repulsion (near > far)     │
│    • RK2 trajectory integration → project to RGB frame   │
└──────────────────────────────────────────────────────────┘
```

---

## Field Results (2022 Campus Trials)

### 1. Shadow & Rainwater Homogenization (HSV Preprocessing)

Applying the achromatic and extreme-value cutoffs flattens abrupt luminance shifts from tree shadows and standing rainwater across interlocking pavers into a homogeneous road surface before region growing:

<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/images/hsv_wet_road.png" alt="Wet road RGB, grayscale, and HSV-corrected views" width="100%">
      <br><sub><b>Wet road after rain:</b> Specular reflections along the curb and road surface are suppressed.</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/images/hsv_waterlogged.png" alt="Water-logged road RGB, grayscale, and HSV-corrected views" width="100%">
      <br><sub><b>Water-logged road:</b> Puddle reflection matches the surrounding paver intensity after HSV correction.</sub>
    </td>
  </tr>
</table>

### 2. Unmarked Road Segmentation Across Weather Conditions

Tested across bright sunlight, dusk, wet pavers, and standing rainwater on campus roads with no lane markings:

<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/images/seg_sunny.png" alt="Road segmentation during sunny weather" width="100%">
      <br><sub><b>Sunny weather</b> (strong curbs &amp; building shadows)</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/images/seg_dusk.png" alt="Road segmentation at dusk in low light" width="100%">
      <br><sub><b>Dusk / low light</b> (narrow street with pedestrians &amp; vehicles)</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="docs/images/seg_waterlogged.png" alt="Road segmentation on water-logged road" width="100%">
      <br><sub><b>Water-logged road</b> (standing water after heavy rain)</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/images/seg_wet.png" alt="Road segmentation on wet road after rain" width="100%">
      <br><sub><b>Wet pavers</b> (parked vehicle excluded from drivable mask)</sub>
    </td>
  </tr>
</table>

### 3. Artificial Potential Field (APF) Path Planning

<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/images/apf_vector_field.png" alt="Artificial Potential Field vector field visualization" width="100%">
      <br><sub><b>APF Force Field:</b> Repulsive road edges (magenta) steer the vector field toward the distant target (blue).</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/images/field_pi_path.png" alt="Live Raspberry Pi 4 path planning output on golf cart" width="100%">
      <br><sub><b>Live Raspberry Pi 4 Run:</b> Real-time frame capture and 16&times;9 planned curve on campus road.</sub>
    </td>
  </tr>
</table>

---

## Hardware Testbed (2022 Field Trials)

All real-world trials were carried out on an electric golf cart on the Digital University Kerala (Technopark) campus:

* **Compute:** Raspberry Pi 4 (4 GB RAM), overclocked to **1850 MHz** with aluminum heatsink & dual cooling fans (no GPU / no Coral TPU).
* **Camera:** Front-mounted **e-con Systems See3CAM_CU30** (3.4 MP USB monocular camera), angled to exclude the vehicle hood.
* **Power:** Tapped directly from the golf-cart battery bank and regulated to 5–6 V via a DC-to-DC buck converter.
* **2022 On-Device Speed:** ~**2.0 FPS** for road segmentation alone; ~**1.5 FPS** for combined segmentation + path planning.

<table>
  <tr>
    <td align="center" width="33%">
      <img src="docs/images/hw_pi_cooling.png" alt="Raspberry Pi 4 with heatsink and dual fans" width="100%">
      <br><sub>Overclocked Raspberry Pi 4 with active cooling</sub>
    </td>
    <td align="center" width="33%">
      <img src="docs/images/hw_power_buck.png" alt="Golf cart battery and DC-to-DC buck converter" width="100%">
      <br><sub>Golf-cart battery tap &amp; DC-to-DC buck converter</sub>
    </td>
    <td align="center" width="33%">
      <img src="docs/images/hw_golfcart_mount.png" alt="Camera mounted on golf cart and display wiring" width="100%">
      <br><sub>Dashboard display, Pi wiring &amp; front camera mount</sub>
    </td>
  </tr>
</table>

---

## Original 2022 Code vs. Refactored Pipeline

The untouched scripts from the 2022 Raspberry Pi deployment are archived in `legacy_2022/` for transparency. During curation for this repository, several implementation bottlenecks and numerical bugs in the original scripts were identified and fixed in `src/`:

| Component | Original 2022 Raspberry Pi Code (`legacy_2022/`) | Refactored Laptop/Edge Code (`src/`) |
| :--- | :--- | :--- |
| **HSV Filtering** | Nested Python pixel loops (`for x / for y`) | Vectorized NumPy boolean masking |
| **Region Growing BFS** | `list.pop(0)` + linear `p not in region_points` scan ($O(N^2)$) | `collections.deque` + boolean `visited` grid ($O(N)$) |
| **Mask Handoff** | Returned blended grayscale visualization directly | Returns clean binary mask + separate RGB overlay + small-hole cleanup |
| **APF Vector Precision** | `np.zeros_like(X)` inherited `int64`, silently truncating `cos`/`sin` forces | Explicit `float64` vector field |
| **APF Force Direction** | Typo (`np.cos(theta)` used for `dely` near goal/obstacles) caused sharp kinks | Corrected `np.sin(theta)` + balanced additive repulsion |
| **Grid & Visualization** | Hardcoded `1280×720` (`1/80` resize) + blocking Matplotlib `streamplot` | Resolution-independent grid + RK2 waypoint projection onto RGB |

> **Honest Limitations:** Like all purely color/intensity-based region-growing methods, segmentation can bleed into adjacent footpaths or walls if they share identical hue and luminance with the road. Likewise, single-frame 2D APF planning operates in image space without temporal smoothing or vehicle kinematic constraints (steering-rate limits), and can still encounter local minima if a wide obstacle spans the full lane width.

---

## Repository Structure

```text
unmarked-road-segmentation-apf/
├── README.md
├── requirements.txt
├── run_demo.py                  # One-command CLI demo & 4-panel visualizer
├── src/
│   ├── __init__.py
│   ├── road_segmentation.py     # Vectorized HSV preprocessing + multi-seed BFS region growing
│   └── path_planner.py          # Coarse-grid APF planner + RK2 trajectory overlay
├── samples/                     # Sample dry, shadowed, and wet campus road images
├── docs/
│   ├── Kishankartha_Projectreport_finalsem.pdf
│   └── images/                  # Figures from 2022 field trials & demo outputs
└── legacy_2022/                 # Archived original 2022 MSc scripts
    ├── region_growing_golfcart.py
    └── pathplanner_for_pi.py
```

---

## Thesis Reference & Acknowledgments

* **Project Title:** *Camera Based Perception and Path Planning for Autonomous Vehicles* (MSc Computer Science Final Semester Project, January–July 2022)
* **Author:** Kishan Kartha
* **Institution:** Indian Institute of Information Technology and Management–Kerala (IIITM-K), Cochin University of Science and Technology (CUSAT)
* **Supervisor:** Dr. Alex Pappachan James, Professor, IIITM-K
* **Full Report:** [`docs/Kishankartha_Projectreport_finalsem.pdf`](docs/Kishankartha_Projectreport_finalsem.pdf)  
