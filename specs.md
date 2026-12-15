# MorphCore: Low-Level Universal UI/UX Framework Specification

**Target Audience:** Autonomous Coding Agents & Systems Engineers  
**Architecture:** Data-Oriented, GPU-First, Zero-Allocation Render Loop, C-ABI Core with First-Class Python Bindings  
**Performance Target:** $\ge 120\text{ FPS}$ ($< 8.33\text{ ms}$ frame budget), $< 1\text{ ms}$ CPU frame overhead for $10,000$ dynamic elements.

---

## 1. Core Architectural Philosophy

MorphCore is built from scratch without legacy UI toolkits (no Qt, GTK, HTML/DOM, or Skia). It treats every UI element not as a rigid rectangle, but as a **continuous, morphable mathematical field** rendered directly on the GPU.

### Non-Negotiable Constraints

1. **Zero-Allocation Hot Path:** No heap allocations (`malloc`/`Box`/`Vec::push`) during the render, layout, or hit-test phases. Use pre-allocated frame arenas and generational pools.
2. **Decoupled Compositor Thread:** Animations, physics, video playback, and shape/color morphs run on a dedicated native thread at display refresh rate, completely independent of high-level language (e.g., Python) GIL or GC pauses.
3. **Data-Oriented Design (SoA):** Scene nodes are stored in Structure-of-Arrays (SoA) tables for CPU cache locality and direct GPU Storage Buffer (SSBO) uploads.
4. **C-ABI Boundary:** The core exposes a minimal, flat C-ABI (`morphcore.h`) using opaque generational handles (`uint64_t`), enabling zero-overhead bindings to Python, C#, Lua, JS, or Go.

---

## 2. Technology Stack & Foundation

* **Core Language:** **Rust** (Edition 2024) for memory safety, SIMD intrinsics, zero-cost abstractions, and seamless C-ABI + PyO3 compilation. *(Alternative: C++23 with C11 ABI).*
* **Graphics Backend (RHI):** `wgpu` (Vulkan, Metal, DX12) using **Compute-Shader-First** rendering (similar to Vello/Raph Levien's architecture) combined with analytical Signed Distance Field (SDF) fragment shaders.
* **Windowing & OS Integration:** Thin, custom platform layer (Win32, Cocoa, Wayland/X11) supporting transparent, borderless, shaped windows, high-DPI scaling, and native drag-and-drop.
* **Math & SIMD:** `glam` (SIMD-accelerated vectors/matrices).

---

## 3. Universal Shape & Seamless Morphing Engine

To allow *any* shape to seamlessly transition into *any* other shape and color without rectangle constraints, MorphCore uses a **Dual-Representation Geometry Engine**.

### 3.1. Shape Representation

Every element's geometry is defined as either:

1. **Analytical Primitives (SDFs):** Circles, squircles (superellipses), rounded polygons, stars, capsules, and boolean CSG combinations (union, subtraction, intersection, smooth-min).
2. **Arbitrary Vector Paths:** Closed or open cubic Bézier paths normalized into a canonical arc-length parameterization.

### 3.2. Seamless Shape-to-Shape Morphing

* **SDF-to-SDF Morphing:** Evaluated directly in the GPU shader via linear or smooth-minimum interpolation:
  $$d_{\text{morph}}(p, t) = (1 - t) \cdot d_A(p) + t \cdot d_B(p)$$
  where $t \in [0, 1]$ is driven by a spring-damper or easing curve.
* **Path-to-Path & SDF-to-Path Morphing:**
  * Both source and target shapes are converted to a unified **Normalized Point-Ring / Cubic Bézier** representation with matched vertex counts ($N$ control points) using optimal rotational alignment (minimizing $\sum \|P_i - Q_{(i+k) \bmod N}\|^2$ to prevent twisting).
  * Vertex interpolation occurs on the GPU via a compute shader, producing silky-smooth 120Hz topological morphs between arbitrary polygons, icons, and organic blobs.

### 3.3. Perceptual Color & Gradient Morphing

* **Color Space:** All internal color storage, blending, and transitions occur in **OKLab / OKLCH** (perceptually uniform) and convert to linear sRGB / Display-P3 only at final framebuffer output.
* **Eliminates Muddy Transitions:** Interpolating from blue to yellow in OKLCH maintains constant perceived lightness and chroma.
* **Fill Types:** Solid, Linear/Radial/Conic Gradients, Mesh Gradients, Procedural Shaders, and Live Media Textures—all cross-fadeable via shader uniforms.

---

## 4. Non-Transparent Area Tracking & Spatial Indexing

Tracking exact non-transparent areas is required for pixel-accurate hit-testing, occlusion culling, and OS-level click-through windows.

### 4.1. Exact Non-Transparent Geometry

* **Analytical Shapes:** Non-transparent region is mathematically defined as $\{p \mid \text{SDF}(p) \le 0 \land \alpha(p) > \epsilon_{\text{alpha}}\}$.
* **Vector Paths:** Evaluated via GPU winding-number / point-in-polygon tests or a cached low-res Signed Distance Atlas.
* **Raster / Video / Shader Elements:**
  * A lightweight GPU **Compute Shader Reduction Pass** computes:
    1. A tight **Opaque/Non-Transparent Axis-Aligned Bounding Box (AABB)** (ignoring transparent padding).
    2. A compact **Bitmask Grid** (e.g., $64 \times 64$ 1-bit alpha mask per dynamic media element, costing only 512 bytes) downloaded asynchronously for $O(1)$ CPU hit-testing.

### 4.2. Spatial Indexing & Hit-Testing

* **Dynamic BVH (Bounding Volume Hierarchy):** Maintained over all active elements' tight non-transparent AABBs.
* **Hit-Test Pipeline ($O(\log N)$):**
  1. Broad-phase: Traverse BVH using pointer coordinates $(x, y)$.
  2. Narrow-phase (front-to-back by z-index): Evaluate exact SDF, Bézier winding number, or alpha bitmask.
  3. **OS Click-Through Sync:** Aggregates the union of all non-transparent regions to update OS window input-shape masks (e.g., `wl_surface_set_input_region` on Wayland, `WS_EX_LAYERED` / hit-test hooks on Win32).

---

## 5. Relative Layout & Resolution-Independent Scaling

MorphCore discourages hardcoded pixels. All positioning and sizing default to relative, fluid units.

### 5.1. Unit System

| Unit | Meaning |
| :--- | :--- |
| `%` | Percentage of parent's inner content box |
| `vw` / `vh` | Percentage of viewport width / height |
| `vmin` / `vmax` | Percentage of smaller / larger viewport dimension |
| `fr` | Fractional share of remaining free space |
| `em` / `rem` | Relative to element / root font size |
| `dp` | Density-independent logical pixel (fallback only) |
| `calc()` | Compiled bytecode expression (e.g., `calc(50% - 2vmin)`) |

### 5.2. Layout Engine

* **Hybrid Solver:** Combines a fast two-pass **Flexbox + CSS-Grid-like** layout engine with **Relative Anchor Constraints** (e.g., `attach(A.right, B.left, offset=2vw)`).
* **Aspect-Ratio Locks & Min/Max Clamping:** First-class support for `clamp(min, preferred, max)` and aspect-ratio preservation during window resizing.
* **Subpixel Precision:** Layout computes in `f32` logical coordinates; GPU shaders apply analytical anti-aliasing (`fwidth` / coverage-based AA) so edges remain razor-sharp at any zoom level or fractional DPI (e.g., 125%, 175%).

---

## 6. Semantic Color Schemes & Theming Engine

### 6.1. Tokenized GPU Theme Tables

* Elements do not hardcode hex colors; they reference **Semantic Token IDs** (e.g., `Token::SurfacePrimary`, `Token::AccentHover`, `Token::TextOnAccent`).
* All tokens are stored in a single GPU Uniform Buffer (`ThemeUBO`).
* **Instant Theme Switching:** Changing a theme (Light $\leftrightarrow$ Dark $\leftrightarrow$ High-Contrast $\leftrightarrow$ Custom) updates a single 4KB buffer and interpolates all tokens in OKLCH over a configurable duration (e.g., $200\text{ ms}$) with **zero CPU scene-graph traversal**.

### 6.2. Automated UI/UX Contrast Enforcement

* Built-in **APCA (Accessible Perceptual Contrast Algorithm)** and **WCAG 2.2** validator.
* Optional `auto_contrast: true` flag on text/icon tokens automatically adjusts lightness ($L$ in OKLCH) against the resolved background color to guarantee legibility.

---

## 7. Event System, Dynamic Objects & Animation

### 7.1. Dynamic Object Management (Generational Arena)

* Every element is identified by a 64-bit `NodeId` (`32-bit index` + `32-bit generation`).
* Creating/destroying thousands of dynamic objects (e.g., particle-like UI lists, virtualized grids) is $O(1)$ with zero memory fragmentation.

### 7.2. Event Architecture

* **Lock-Free Ring Buffer:** OS input events (pointer, touch, pen/pressure, keyboard, gamepad, scroll) are pushed into a single-producer/single-consumer ring buffer with microsecond timestamps.
* **Propagation:** Standard Capture $\rightarrow$ Target $\rightarrow$ Bubble phases, plus **Pointer Capture** (essential for smooth dragging/sliders).
* **Built-in Gesture Recognizer:** Tap, Double-Tap, Long-Press, Pan, Pinch-to-Zoom, Rotate, and Swipe, with velocity tracking for momentum scrolling.

### 7.3. Physics & Animation Engine

* **Spring-Damper Solver:** Analytical critically/under-damped spring physics (`stiffness`, `damping`, `mass`, `initial_velocity`) as the default motion primitive.
* **Interruptible Transitions:** Re-targeting an active morph or move preserves current velocity seamlessly without snapping.
* **Reduced Motion:** Automatically queries OS `prefers-reduced-motion` and swaps spatial/morph transitions for gentle cross-fades.

---

## 8. Multimedia Pipeline

### 8.1. Hardware-Accelerated Video

* **Decoding:** Platform-native hardware decoders (VideoToolbox on macOS, MediaFoundation/DXVA on Windows, VA-API/NVDEC via FFmpeg on Linux).
* **Zero-Copy Texture Mapping:** Decoded frames (`NV12` / `P010` YUV) are imported directly as GPU textures (DMA-BUF / IOSurface / DXGI Shared Handle) and converted to RGB inside the element's fragment shader.
* **Arbitrary Video Masking:** Because video is just a fill source, a live 4K video can be seamlessly morphed from a circle into a star or custom Bézier logo at 120 FPS.

### 8.2. Low-Latency Audio Engine

* **Backend:** Lock-free audio callback (`cpal` / `miniaudio` architecture) running on a real-time OS thread.
* **Capabilities:** Streaming playback, UI sound-effect mixing, spatial panning, pitch/gain envelopes, and master clock synchronization with the video pipeline.

### 8.3. Text & Typography

* **Shaping:** `HarfBuzz` (or pure-Rust `rustybuzz`) + `ICU4X` for full Unicode, ligatures, kerning, emoji, and BiDi/RTL (Arabic, Hebrew) support.
* **Rendering:** Multi-channel Signed Distance Field (**MSDF**) glyph atlas for resolution-independent, crisp text even during 3D transforms, scaling, or morphing.

---

## 9. High-Level Language Bindings (Python First-Class)

To make MorphCore fast and effortless in Python without paying per-call FFI overhead:

### 9.1. Batched Command Buffer Protocol

* Python never mutates GPU state synchronously per property.
* Mutations are serialized into a compact binary **Command Buffer** (shared memory / zero-copy buffer) and flushed once per frame/tick to the Rust core via `PyO3`.
* Events are delivered back to Python as batched structs or routed to an `asyncio`-compatible event loop.

### 9.2. Ergonomic Python API Example

```python
import morphcore as mc

app = mc.App(theme=mc.themes.DARK_OKLCH)

# Create a circular button using relative units
btn = mc.Element(
    shape=mc.Shape.circle(),
    size=("12vmin", "12vmin"),
    pos=("50vw", "50vh"),
    anchor="center",
    fill=mc.Token.ACCENT_PRIMARY,
    aria_label="Play Video",
)

def on_click(event):
    # Seamlessly morph into a rounded video player rectangle
    btn.animate(
        shape=mc.Shape.squircle(radius="2vmin"),
        size=("60vw", "33.75vw"),
        fill=mc.Video("intro.mp4", autoplay=True, loop=True),
        spring=mc.Spring(stiffness=280, damping=24),
    )

btn.on("click", on_click)
app.root.add(btn)
app.run()
```

---

## 10. UI/UX Engineering Compliance Matrix

MorphCore enforces high-bar UI/UX standards natively at the engine level:

| Criterion | Native Engine Implementation |
| :--- | :--- |
| **Accessibility (a11y)** | Integrated `AccessKit` bridge exposing live semantic tree to VoiceOver (macOS), UIA (Windows), and AT-SPI (Linux). |
| **Keyboard & Focus** | Spatial 2D focus navigation (Tab, Shift+Tab, Arrow keys), focus traps for modals, and automatic high-visibility focus rings that conform to arbitrary element shapes. |
| **Touch & Ergonomics** | Automatic hit-slop expansion (minimum $44 \times 44\text{ dp}$ interactive target area even if visual shape is smaller). |
| **Visual Hierarchy** | GPU-accelerated elevation shadows (analytical SDF soft shadows) and real-time Kawase background blur (glassmorphism). |
| **Internationalization** | Full RTL layout mirroring (`start`/`end` instead of `left`/`right`) and HarfBuzz complex script shaping. |
| **Frame Pacing** | VSync / VRR (ProMotion/FreeSync) presentation timing with predictive input latency reduction. |

---

## 11. Phased Implementation Roadmap (Agent Execution Plan)

### Phase 1: Core Runtime & SDF Renderer

* **Deliverables:** Rust workspace, C-ABI header, `wgpu` window/surface setup, SoA scene graph, analytical SDF shader (circle, rect, squircle, polygon), OKLCH color uniform pipeline.
* **Acceptance:** Render $10,000$ animated morphing SDFs at $\ge 120\text{ FPS}$ with zero per-frame heap allocations.

### Phase 2: Arbitrary Paths, Morphing & Non-Transparent Tracking

* **Deliverables:** Cubic Bézier path normalizer, GPU path-to-path morphing compute shader, dynamic BVH, exact hit-testing, and OS transparent click-through region syncing.
* **Acceptance:** Morph arbitrary SVG paths into circles/stars while accurately hit-testing only non-transparent pixels.

### Phase 3: Relative Layout, Theming & Events

* **Deliverables:** Relative unit parser (`%`, `vw`, `vh`, `vmin`, `fr`, `calc`), Flexbox/Anchor layout solver, GPU `ThemeUBO` with APCA contrast check, lock-free event ring buffer, spring physics solver.
* **Acceptance:** Resize window dynamically from $320\times 480$ to $3840\times 2160$ with fluid scaling and smooth 120Hz theme crossfade.

### Phase 4: Multimedia & Typography

* **Deliverables:** HarfBuzz + MSDF text renderer, hardware-decoded zero-copy video texture pipeline, `cpal`/`miniaudio` audio graph with A/V sync.
* **Acceptance:** Play 4K 60fps video inside a live-morphing non-rectangular Bézier mask with synced audio and crisp scaled text overlay.

### Phase 5: Python Bindings & Accessibility

* **Deliverables:** `PyO3` module with batched command buffer, `asyncio` integration, `AccessKit` screen-reader bridge, and focus navigation.
* **Acceptance:** Full interactive Python demo passing automated screen-reader, keyboard-only navigation, and 120 FPS stress benchmarks.
