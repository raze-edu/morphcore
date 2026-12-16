# MorphCore Python Developer Guide

MorphCore provides a GPU-accelerated, 120Hz spring-driven UI engine (`morphcore`) backed by a Rust/WGPU SDF + MSDF + NV12 renderer (`_morphcore`). Every primitive—shapes, media surfaces, graphs, tables, math panels, and custom Python widget blocks—can be morphed, styled per-object or globally, reactive-bound, and synchronized to time-stretched audio.

---

## 1. Quickstart, Frameless & Shaped Windows

Create an `App`, compose `Element` or `Widget` (`Block`) instances into `app.root`, and run or render frames:

```python
import morphcore as mc

app = mc.App(
    theme=mc.themes.DARK_OKLCH,
    width=1280,
    height=720,
    frameless=True,
    transparent=True,
    window_shape=mc.Shape.squircle(radius="3vmin"),
)

drag_bar = mc.Element(
    shape=mc.Shape.capsule(),
    size=(420, 36),
    pos=("50vw", 36),
    fill=mc.Token.SURFACE_ELEVATED,
    window_role=mc.WindowRole.DRAG_MOVE,
    aria_label="Window Drag Handle",
)
close_btn = mc.Element(
    shape=mc.Shape.circle(),
    size=(24, 24),
    pos=("95vw", 36),
    fill=mc.Token.DANGER,
    window_role=mc.WindowRole.CLOSE,
    aria_label="Close Window",
)

app.root.add_many([drag_bar, close_btn])
app.tick()
```

### Window Chrome Roles (`WindowRole`)

Attach `window_role=mc.WindowRole.<ROLE>` to any `Element`:

- `DRAG_MOVE`, `RESIZE_N/S/E/W/NW/NE/SW/SE`
- `CLOSE`, `MINIMIZE`, `MAXIMIZE_TOGGLE`
- `TOGGLE_FRAMELESS`, `TOGGLE_ALWAYS_ON_TOP`

Set `click_through_cutout=True` on transparent hollow elements when building non-rectangular windows whose transparent regions should pass clicks through to underlying windows.

---

## 2. Fonts, Multiline `Paragraph`, and Interactive `TextField`

### System & Custom Fonts

Discover installed OS fonts or register custom `.ttf` / `.otf` / `.ttc` font files:

```python
fonts = app.list_fonts()             # e.g. ["Arial", "Consolas", "Segoe UI", ...]
loaded = app.register_font("C:/path/to/Inter-Regular.ttf")

w, h, lines = app.measure_paragraph(
    "MorphCore shapes text through GPU MSDF atlases.",
    font_family="Segoe UI",
    font_size=18.0,
    max_width=260.0,
    line_height=1.4,
    align="left",
)
```

### Multiline `Paragraph`

`Paragraph` wraps text automatically inside its container and binds to either a plain `str` or a reactive `State[str]`:

```python
bio = mc.State("First line.\nSecond wrapped paragraph line.")
para = mc.Paragraph(
    bio,
    pos=(320, 200),
    size=(280, 140),
    font_family="Consolas",
    font_size=16.0,
    bold=False,
    italic=False,
    line_height=1.4,
    align="left",
    color=mc.Token.TEXT_PRIMARY,
    fill=mc.Token.SURFACE_SECONDARY,
)
app.root.add(para)
bio.set("Updated text triggers layout automatically.")
```

### Interactive `TextField`

`TextField` supports keyboard focus, typing (`app.type_text(...)` / `app.inject_char(...)`), cursor navigation (`ArrowLeft`, `ArrowRight`, `Home`, `End`), `Backspace`, `Delete`, `Enter` (`"submit"`), `Escape` (`"cancel"`), password masking, multiline editing, and `State[str]` synchronization:

```python
query = mc.State("")
search = mc.TextField(
    query,
    placeholder="Type to search...",
    pos=(320, 320),
    size=(300, 44),
    password=False,
    multiline=False,
    sound="click",
)
search.on("change", lambda ev: print("Changed:", ev.data))
search.on("submit", lambda ev: print("Submitted:", ev.data))
app.root.add(search)

app.inject_click(320, 320)
app.type_text("morph")
app.inject_key("Enter")
```

---

## 3. Universal Morphing (SDFs, CSG, SVG Paths & Widgets)

Every `Element` and every `Widget` (via `widget.morph_to(...)` or `widget.animate(...)`) can morph continuously between any two shapes, sizes, positions, rotations, opacities, and colors:

- Analytical shapes: `Shape.circle()`, `Shape.rect(radius=...)`, `Shape.squircle(radius=..., exponent=4.0)`, `Shape.polygon(sides=6)`, `Shape.star(points=5, inner=0.45)`, `Shape.capsule()`
- Vector outlines: `Shape.path("M 0 -40 L 40 40 L -40 40 Z")`
- Constructive Solid Geometry: `shape.with_csg(mc.CsgOp.SMOOTH_MIN, smooth_k=16.0)` or `mc.Shape.csg(...)`

```python
card = mc.Element(shape=mc.Shape.circle(), size=(96, 96), pos=(200, 200), fill=mc.Token.ACCENT_PRIMARY)
app.root.add(card)

handle = card.morph_to(
    mc.Shape.star(points=6, inner=0.5),
    size=(220, 180),
    pos=(400, 240),
    duration_ms=300.0,
)
```

---

## 4. Image & Video Projection (Objects & Viewport Background)

Both individual shapes **and** the full viewport background support `Image` (`.png`, `.jpg`, `.bmp`, `.gif`, `.webp`, or raw RGBA8) and `Video` (NV12 frames / Windows Media Foundation or procedural fallback) with `fit` in `("cover", "contain", "fill")`:

### Viewport Background Projection

```python
bg_img = mc.Image.from_file("wallpaper.png", fit="cover", opacity=0.85)
app = mc.App(width=1280, height=720, background=bg_img)

# Or project video onto the full background dynamically:
app.set_background(mc.Video("ambient_loop.mp4", fit="cover", opacity=0.6))
```

### Per-Object Projection (Morphable Masking)

Project media onto any morphing SDF shape or `MediaSurface`:

```python
avatar = mc.MediaSurface(
    mc.Image.from_rgba(width=64, height=64, rgba=raw_rgba_bytes, fit="cover"),
    shape=mc.Shape.circle(),
    size=(160, 160),
    pos=(300, 300),
)
app.root.add(avatar)
avatar.morph_to(mc.Shape.squircle(radius="3vmin"), size=(320, 200), duration_ms=250.0)

# Or project video directly onto a morphing card:
video_card = mc.Element(
    shape=mc.Shape.star(points=5, inner=0.55),
    size=(260, 260),
    pos=(700, 300),
    fill=mc.Video("clip.mp4", fit="cover", opacity=1.0),
)
app.root.add(video_card)
```

---

## 5. Audio: Standalone Media & Time-Stretched Animation SFX

### Built-in UI Presets & WAV Files

Available synthesized presets: `"click"`, `"hover"`, `"whoosh"`, `"pop"`, `"chime"`, `"error"`, `"toggle"`, `"morph"`. External `.wav` files (8/16/24/32-bit PCM and 32-bit float) are loaded cleanly via `mc.Audio.from_file(path)`.

### Standalone Media Playback (`app.play_audio` & `AudioPlayer`)

```python
player = mc.AudioPlayer("theme_music.wav", pos=(200, 620), volume=0.8, rate=1.0, loop=True)
app.root.add(player)

player.play()
player.pause()
player.resume()
player.seek(0.25)
player.set_volume(0.6)
player.set_pan(-0.25)
player.set_rate(1.15)
print(player.voice_state)  # VoiceState(active, paused, looping, position_sec, ...)
```

### Animation-Synced Sound Effects (Automatic Time-Stretching)

Attach an `Audio` source directly to an animation (`sound=...`). MorphCore computes the spring duration, launches the sound time-stretched via a lock-free dual-grain OLA processor so it matches the animation duration, and dynamically updates playback rate whenever you call `handle.set_duration(...)` or `app.set_time_scale(...)`:

```python
box = mc.Element(shape=mc.Shape.rect(), size=(80, 80), pos=(200, 200), fill=mc.Token.ACCENT_PRIMARY)
app.root.add(box)

# Start 300ms morph with synced SFX (pitch preserved by default)
handle = box.animate(
    shape=mc.Shape.squircle(radius="2vmin"),
    size=(320, 180),
    duration_ms=300.0,
    sound=mc.Audio.from_file("transition.wav"),
    sync_sound_duration=True,
    preserve_pitch=True,
)

# Stretch the live animation to 1200ms -> audio slows down smoothly to match!
handle.set_duration(1200.0)

# Speed up the whole UI timeline 2x -> audio & springs accelerate together!
app.set_time_scale(2.0)

# Attach sound directly to UI events:
box.on_sound("click", "pop", duration_ms=180.0)
```

---

## 6. Math Equations, Dynamic Graphs & Editable Tables

### `MathEquation` (LaTeX Subset)

Supports fractions (`\frac{a}{b}`), roots (`\sqrt{x}`, `\sqrt[n]{x}`), subscripts/superscripts (`_`, `^`), Greek/math symbols (`\alpha`, `\pi`, `\sigma`, `\sum`, `\int`, `\partial`, `\nabla`, `\infty`, etc.), `\left...\right`, and matrices (`\begin{pmatrix}...\end{pmatrix}`):

```python
eq_state = mc.State(r"f(x) = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}")
eq = mc.MathEquation(eq_state, pos=(420, 120), size=(460, 110), font_size=26.0)
app.root.add(eq)

eq_state.set(r"A = \begin{pmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{pmatrix}")
```

### Dynamic `Graph` (`bar`, `line`, `scatter`, `network`)

All marks are morphable GPU nodes that update smoothly when data or chart type changes and emit `"point_click"` / `"node_click"`:

```python
chart = mc.Graph(
    kind="bar",
    title="Throughput (req/s)",
    series=[mc.DataSeries("Engine", [120, 240, 310, 480], color=mc.Token.ACCENT_PRIMARY)],
    pos=(420, 360),
    size=(500, 280),
)
chart.on("point_click", lambda ev: print("Clicked bar:", ev.data))
app.root.add(chart)

# Dynamically mutate values or morph chart type:
chart.update_point(0, 2, 520)
chart.set_kind("line")
```

### Dynamic `EditableTable`

Supports add/remove rows and columns, click-header sorting, row filtering, inline cell editing (`begin_edit` -> typing -> `Enter` commits / `Escape` cancels), events (`"cell_click"`, `"row_select"`, `"cell_edit"`, `"sort_change"`), and exports (`to_dicts()`, `to_csv()`):

```python
table = mc.EditableTable(
    columns=[
        mc.Column("name", "Metric", width=160, editable=True),
        mc.Column("value", "Value", width=120, editable=True, validator=float),
    ],
    rows=[
        {"name": "Frame Time (ms)", "value": 8.33},
        {"name": "Active Nodes", "value": 10000},
    ],
    pos=(900, 300),
    size=(360, 260),
)
table.on("cell_edit", lambda ev: print("Edited:", ev.data))
app.root.add(table)

table.add_row({"name": "Memory (MB)", "value": 42.0})
table.sort_by("value", descending=True)
table.filter_rows(lambda r: "Frame" in r["name"])
csv_str = table.to_csv()
```

---

## 7. Editable Color & Style Themes (Global & Scoped)

### Global Live Editing

Clone a built-in theme (`DARK_OKLCH`, `LIGHT_OKLCH`, `HIGH_CONTRAST`) and mutate OKLab/OKLCH/Hex tokens or `Style` properties live—automatically pushing updated colors to the 4KB GPU `ThemeUbo`:

```python
custom = mc.DARK_OKLCH.clone("Midnight")
custom.set_hex(mc.Token.SURFACE_PRIMARY, "#101422")
custom.set_oklch(mc.Token.ACCENT_PRIMARY, 0.65, 0.21, 310.0)
custom.set_style(font_family="Consolas", font_size=15.0, corner_radius=14.0, spring_duration_ms=180.0)
custom.enforce_auto_contrast(app._engine)

app.set_theme(custom, duration_ms=150.0)
```

### Per-Object / Subtree Scoped Themes & `ThemeEditor`

Override any `Element`, `Widget`, or container subtree independently from the global theme:

```python
sidebar_theme = mc.LIGHT_OKLCH.clone("SidebarAccent")
sidebar_theme.set_hex(mc.Token.SURFACE_ELEVATED, "#FFF7EC")

card = mc.Element(
    size=(240, 320),
    pos=(140, 360),
    fill=mc.Token.SURFACE_ELEVATED,
    theme=sidebar_theme,
    style=mc.Style(font_family="Georgia", font_size=18.0),
)
app.root.add(card)

editor = mc.ThemeEditor(sidebar_theme, target=card, pos=(140, 620))
editor.set_hex(mc.Token.SURFACE_ELEVATED, "#FFE8CC")  # updates `card` subtree immediately
```

---

## 8. Building Custom `Widget` / `Block` Components & Reactive State

Subclass `mc.Widget` (or `mc.Block`), combine `State`, `Computed`, and `Store`, compose child `Element`s and `Widget`s in `self.root`, and emit high-level Python events:

```python
class MetricCard(mc.Block):
    def __init__(self, store: mc.Store, *, pos=(300, 200)) -> None:
        self.store = store
        self.count_state = store.field("count")
        self.label_text = mc.Computed(lambda: f"Count: {self.count_state.value}", self.count_state)

        root = mc.Element(
            shape=mc.Shape.squircle(radius="1.5vmin"),
            size=(260, 130),
            pos=pos,
            fill=mc.Token.SURFACE_ELEVATED,
        )
        super().__init__(root)

        self.title = mc.Paragraph(self.label_text, pos=(pos[0], pos[1] - 24), size=(220, 40))
        self.inc_btn = mc.Button("+1", pos=(pos[0], pos[1] + 28), size=(120, 38), sound="click")
        self.inc_btn.on("click", lambda _ev: self._increment())

        self.add(self.title)
        self.add(self.inc_btn)

    def _increment(self) -> None:
        self.store.count += 1
        self.emit("incremented", self.store.count)

store = mc.Store(count=0)
card = MetricCard(store)
card.on("incremented", lambda ev: print("New count:", ev.data))
app.root.add(card)
```
