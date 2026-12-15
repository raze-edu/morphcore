"""LaTeX math parser, structured box layout, and `MathEquation` MorphCore widget."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .element import Element, FillLike, LenLike
from .state import State
from .themes import Style, Theme, Token
from .types import Oklab, Oklch, Shape
from .widgets import Widget

if TYPE_CHECKING:
    from .app import App

_GREEK_AND_SYMBOLS: dict[str, str] = {
    "alpha": "\u03b1",
    "beta": "\u03b2",
    "gamma": "\u03b3",
    "delta": "\u03b4",
    "epsilon": "\u03b5",
    "varepsilon": "\u03b5",
    "zeta": "\u03b6",
    "eta": "\u03b7",
    "theta": "\u03b8",
    "iota": "\u03b9",
    "kappa": "\u03ba",
    "lambda": "\u03bb",
    "mu": "\u03bc",
    "nu": "\u03bd",
    "xi": "\u03be",
    "pi": "\u03c0",
    "rho": "\u03c1",
    "sigma": "\u03c3",
    "tau": "\u03c4",
    "upsilon": "\u03c5",
    "phi": "\u03c6",
    "varphi": "\u03d5",
    "chi": "\u03c7",
    "psi": "\u03c8",
    "omega": "\u03c9",
    "Gamma": "\u0393",
    "Delta": "\u0394",
    "Theta": "\u0398",
    "Lambda": "\u039b",
    "Xi": "\u039e",
    "Pi": "\u03a0",
    "Sigma": "\u03a3",
    "Phi": "\u03a6",
    "Psi": "\u03a8",
    "Omega": "\u03a9",
    "sum": "\u2211",
    "prod": "\u220f",
    "int": "\u222b",
    "oint": "\u222e",
    "infty": "\u221e",
    "pm": "\u00b1",
    "mp": "\u2213",
    "times": "\u00d7",
    "div": "\u00f7",
    "cdot": "\u00b7",
    "le": "\u2264",
    "leq": "\u2264",
    "ge": "\u2265",
    "geq": "\u2265",
    "neq": "\u2260",
    "ne": "\u2260",
    "approx": "\u2248",
    "equiv": "\u2261",
    "to": "\u2192",
    "rightarrow": "\u2192",
    "leftarrow": "\u2190",
    "Rightarrow": "\u21d2",
    "mapsto": "\u21a6",
    "partial": "\u2202",
    "nabla": "\u2207",
    "forall": "\u2200",
    "exists": "\u2203",
    "in": "\u2208",
    "notin": "\u2209",
    "subset": "\u2282",
    "subseteq": "\u2286",
    "cup": "\u222a",
    "cap": "\u2229",
    "cdotp": "\u00b7",
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "log": "log",
    "ln": "ln",
    "exp": "exp",
    "lim": "lim",
    "det": "det",
    "max": "max",
    "min": "min",
    " ": " ",
}


@dataclass(frozen=True)
class MathTextNode:
    text: str


@dataclass(frozen=True)
class MathRowNode:
    items: list[Any]


@dataclass(frozen=True)
class MathFracNode:
    num: Any
    den: Any


@dataclass(frozen=True)
class MathSqrtNode:
    body: Any
    index: Any | None = None


@dataclass(frozen=True)
class MathScriptNode:
    base: Any
    sup: Any | None = None
    sub: Any | None = None


@dataclass(frozen=True)
class MathDelimNode:
    left: str
    right: str
    body: Any


@dataclass(frozen=True)
class MathMatrixNode:
    env: str
    rows: list[list[Any]]


class _Parser:
    def __init__(self, src: str) -> None:
        self.src = src
        self.pos = 0
        self.n = len(src)

    def _skip_ws(self) -> None:
        while self.pos < self.n and self.src[self.pos].isspace():
            self.pos += 1

    def _read_cmd(self) -> str:
        self.pos += 1  # skip '\'
        if self.pos >= self.n:
            return ""
        if not self.src[self.pos].isalpha():
            ch = self.src[self.pos]
            self.pos += 1
            return ch
        start = self.pos
        while self.pos < self.n and self.src[self.pos].isalpha():
            self.pos += 1
        return self.src[start:self.pos]

    def _read_braced(self) -> Any:
        self._skip_ws()
        if self.pos < self.n and self.src[self.pos] == "{":
            self.pos += 1
            node = self.parse_seq(stop_chars={"}"})
            if self.pos < self.n and self.src[self.pos] == "}":
                self.pos += 1
            return node
        return self._parse_atom()

    def _read_bracket(self) -> Any | None:
        self._skip_ws()
        if self.pos < self.n and self.src[self.pos] == "[":
            self.pos += 1
            node = self.parse_seq(stop_chars={"]"})
            if self.pos < self.n and self.src[self.pos] == "]":
                self.pos += 1
            return node
        return None

    def _parse_atom(self) -> Any:
        self._skip_ws()
        if self.pos >= self.n:
            return MathTextNode("")
        ch = self.src[self.pos]
        if ch == "{":
            self.pos += 1
            inner = self.parse_seq(stop_chars={"}"})
            if self.pos < self.n and self.src[self.pos] == "}":
                self.pos += 1
            return inner
        if ch == "\\":
            cmd = self._read_cmd()
            if cmd == "frac":
                num = self._read_braced()
                den = self._read_braced()
                return MathFracNode(num=num, den=den)
            if cmd == "sqrt":
                idx = self._read_bracket()
                body = self._read_braced()
                return MathSqrtNode(body=body, index=idx)
            if cmd == "left":
                self._skip_ws()
                ldelim = self.src[self.pos] if self.pos < self.n else "("
                self.pos += 1
                body = self.parse_seq(stop_cmds={"right"})
                rdelim = ")"
                if self.pos < self.n:
                    rdelim = self.src[self.pos]
                    if rdelim == ".":
                        rdelim = ""
                    self.pos += 1
                if ldelim == ".":
                    ldelim = ""
                return MathDelimNode(left=ldelim, right=rdelim, body=body)
            if cmd == "begin":
                env_node = self._read_braced()
                env = env_node.text if isinstance(env_node, MathTextNode) else "matrix"
                rows = self._parse_matrix_rows()
                return MathMatrixNode(env=env, rows=rows)
            if cmd in ("text", "mathrm", "mathbf", "mathit"):
                return self._read_braced()
            return MathTextNode(_GREEK_AND_SYMBOLS.get(cmd, cmd))

        # Plain run of non-control characters
        if ch in "^_{}[]&":
            self.pos += 1
            return MathTextNode(ch)
        start = self.pos
        while self.pos < self.n and self.src[self.pos] not in "\\^_{}[]&\n\r":
            if len(self.src) > self.pos and self.src[self.pos].isspace():
                break
            self.pos += 1
        return MathTextNode(self.src[start:self.pos])

    def _parse_matrix_rows(self) -> list[list[Any]]:
        rows: list[list[Any]] = [[]]
        while self.pos < self.n:
            self._skip_ws()
            if self.src.startswith("\\end", self.pos):
                self._read_cmd()
                self._read_braced()
                break
            cell = self.parse_seq(stop_chars={"&"}, stop_cmds={"\\", "end"})
            rows[-1].append(cell)
            self._skip_ws()
            if self.pos < self.n and self.src[self.pos] == "&":
                self.pos += 1
                continue
            if self.src.startswith("\\\\", self.pos):
                self.pos += 2
                rows.append([])
                continue
            if self.src.startswith("\\end", self.pos):
                self._read_cmd()
                self._read_braced()
                break
        return [r for r in rows if r]

    def parse_seq(
        self,
        stop_chars: set[str] | None = None,
        stop_cmds: set[str] | None = None,
    ) -> Any:
        stop_chars = stop_chars or set()
        stop_cmds = stop_cmds or set()
        items: list[Any] = []
        while self.pos < self.n:
            self._skip_ws()
            if self.pos >= self.n:
                break
            ch = self.src[self.pos]
            if ch in stop_chars:
                break
            if ch == "\\" and stop_cmds:
                save = self.pos
                cmd = self._read_cmd()
                if cmd in stop_cmds:
                    if cmd == "right":
                        self._skip_ws()
                        break
                    self.pos = save
                    break
                self.pos = save

            atom = self._parse_atom()
            sup = None
            sub = None
            while self.pos < self.n:
                self._skip_ws()
                if self.pos < self.n and self.src[self.pos] == "^":
                    self.pos += 1
                    sup = self._read_braced()
                elif self.pos < self.n and self.src[self.pos] == "_":
                    self.pos += 1
                    sub = self._read_braced()
                else:
                    break
            if sup is not None or sub is not None:
                items.append(MathScriptNode(base=atom, sup=sup, sub=sub))
            else:
                items.append(atom)

        if len(items) == 1:
            return items[0]
        return MathRowNode(items=items)


def parse_latex_math(expr: str) -> Any:
    """Parse a LaTeX mathematical expression into an AST."""
    cleaned = expr.strip()
    if cleaned.startswith("$$") and cleaned.endswith("$$") and len(cleaned) >= 4:
        cleaned = cleaned[2:-2]
    elif cleaned.startswith("$") and cleaned.endswith("$") and len(cleaned) >= 2:
        cleaned = cleaned[1:-1]
    return _Parser(cleaned).parse_seq()


@dataclass(frozen=True, slots=True)
class MathRun:
    text: str
    x: float
    y: float
    font_size: float


@dataclass(frozen=True, slots=True)
class MathRule:
    x: float
    y: float
    width: float
    height: float


@dataclass(slots=True)
class MathLayout:
    width: float
    height: float
    runs: list[MathRun]
    rules: list[MathRule]


def _layout_box(node: Any, font_size: float) -> tuple[float, float, float, list[MathRun], list[MathRule]]:
    """Returns `(width, ascent, descent, runs, rules)` relative to baseline `y=0`, left `x=0`."""
    if isinstance(node, MathTextNode):
        t = node.text
        w = max(len(t) * font_size * 0.54, font_size * 0.25 if t else 0.0)
        asc = font_size * 0.78
        desc = font_size * 0.22
        runs = [MathRun(text=t, x=0.0, y=0.0, font_size=font_size)] if t else []
        return (w, asc, desc, runs, [])

    if isinstance(node, MathRowNode):
        if not node.items:
            return (0.0, font_size * 0.6, font_size * 0.2, [], [])
        x = 0.0
        max_asc = font_size * 0.4
        max_desc = font_size * 0.15
        all_runs: list[MathRun] = []
        all_rules: list[MathRule] = []
        gap = font_size * 0.16
        for idx, item in enumerate(node.items):
            iw, iasc, idesc, iruns, irules = _layout_box(item, font_size)
            for r in iruns:
                all_runs.append(MathRun(r.text, x + r.x, r.y, r.font_size))
            for rl in irules:
                all_rules.append(MathRule(x + rl.x, rl.y, rl.width, rl.height))
            max_asc = max(max_asc, iasc)
            max_desc = max(max_desc, idesc)
            x += iw + (gap if idx + 1 < len(node.items) else 0.0)
        return (x, max_asc, max_desc, all_runs, all_rules)

    if isinstance(node, MathFracNode):
        sub_sz = max(font_size * 0.78, 10.0)
        nw, nasc, ndesc, nruns, nrules = _layout_box(node.num, sub_sz)
        dw, dasc, ddesc, druns, drules = _layout_box(node.den, sub_sz)
        w = max(nw, dw) + font_size * 0.35
        axis = -font_size * 0.28
        pad = font_size * 0.18
        num_y = axis - pad - ndesc
        den_y = axis + pad + dasc
        nx = 0.5 * (w - nw)
        dx = 0.5 * (w - dw)
        runs = [MathRun(r.text, nx + r.x, num_y + r.y, r.font_size) for r in nruns]
        runs += [MathRun(r.text, dx + r.x, den_y + r.y, r.font_size) for r in druns]
        rules = [MathRule(0.0, axis, w, max(font_size * 0.07, 1.5))]
        rules += [MathRule(nx + rl.x, num_y + rl.y, rl.width, rl.height) for rl in nrules]
        rules += [MathRule(dx + rl.x, den_y + rl.y, rl.width, rl.height) for rl in drules]
        asc = max(-(num_y - nasc), font_size * 0.85)
        desc = max(den_y + ddesc, font_size * 0.55)
        return (w, asc, desc, runs, rules)

    if isinstance(node, MathSqrtNode):
        bw, basc, bdesc, bruns, brules = _layout_box(node.body, font_size)
        rad_w = font_size * 0.55
        idx_w = 0.0
        runs: list[MathRun] = []
        rules: list[MathRule] = []
        if node.index is not None:
            isz = max(font_size * 0.55, 8.0)
            iw, _ia, _id, iruns, _ir = _layout_box(node.index, isz)
            idx_w = iw + 2.0
            for r in iruns:
                runs.append(MathRun(r.text, r.x, -basc * 0.65 + r.y, r.font_size))
        runs.append(MathRun("\u221a", idx_w, 0.0, font_size * 1.12))
        bx = idx_w + rad_w
        for r in bruns:
            runs.append(MathRun(r.text, bx + r.x, r.y, r.font_size))
        for rl in brules:
            rules.append(MathRule(bx + rl.x, rl.y, rl.width, rl.height))
        top_y = -(basc + font_size * 0.18)
        rules.append(MathRule(bx, top_y, bw + font_size * 0.12, max(font_size * 0.07, 1.5)))
        return (bx + bw + font_size * 0.15, basc + font_size * 0.25, bdesc, runs, rules)

    if isinstance(node, MathScriptNode):
        bw, basc, bdesc, bruns, brules = _layout_box(node.base, font_size)
        runs = list(bruns)
        rules = list(brules)
        sub_sz = max(font_size * 0.65, 9.0)
        extra_w = 0.0
        max_asc = basc
        max_desc = bdesc
        if node.sup is not None:
            sw, sasc, _sd, sruns, srules = _layout_box(node.sup, sub_sz)
            sy = -basc * 0.52
            for r in sruns:
                runs.append(MathRun(r.text, bw + 1.0 + r.x, sy + r.y, r.font_size))
            for rl in srules:
                rules.append(MathRule(bw + 1.0 + rl.x, sy + rl.y, rl.width, rl.height))
            extra_w = max(extra_w, sw + 2.0)
            max_asc = max(max_asc, -sy + sasc)
        if node.sub is not None:
            sw, _sa, sdesc, sruns, srules = _layout_box(node.sub, sub_sz)
            sy = font_size * 0.32
            for r in sruns:
                runs.append(MathRun(r.text, bw + 1.0 + r.x, sy + r.y, r.font_size))
            for rl in srules:
                rules.append(MathRule(bw + 1.0 + rl.x, sy + rl.y, rl.width, rl.height))
            extra_w = max(extra_w, sw + 2.0)
            max_desc = max(max_desc, sy + sdesc)
        return (bw + extra_w, max_asc, max_desc, runs, rules)

    if isinstance(node, MathDelimNode):
        bw, basc, bdesc, bruns, brules = _layout_box(node.body, font_size)
        dw = font_size * 0.42
        runs: list[MathRun] = []
        rules: list[MathRule] = []
        x = 0.0
        if node.left:
            runs.append(MathRun(node.left, 0.0, 0.0, font_size))
            x += dw
        for r in bruns:
            runs.append(MathRun(r.text, x + r.x, r.y, r.font_size))
        for rl in brules:
            rules.append(MathRule(x + rl.x, rl.y, rl.width, rl.height))
        x += bw
        if node.right:
            runs.append(MathRun(node.right, x + 2.0, 0.0, font_size))
            x += dw
        return (x, basc, bdesc, runs, rules)

    if isinstance(node, MathMatrixNode):
        if not node.rows:
            return (0.0, font_size * 0.7, font_size * 0.3, [], [])
        ncols = max(len(r) for r in node.rows)
        col_widths = [0.0] * ncols
        cells: list[list[tuple[float, float, float, list[MathRun], list[MathRule]]]] = []
        row_heights: list[tuple[float, float]] = []
        for row in node.rows:
            crow = []
            ra = font_size * 0.6
            rd = font_size * 0.2
            for ci in range(ncols):
                cnode = row[ci] if ci < len(row) else MathTextNode("")
                box = _layout_box(cnode, font_size * 0.85)
                col_widths[ci] = max(col_widths[ci], box[0])
                ra = max(ra, box[1])
                rd = max(rd, box[2])
                crow.append(box)
            cells.append(crow)
            row_heights.append((ra, rd))

        col_gap = font_size * 0.6
        row_gap = font_size * 0.35
        total_h = sum(ra + rd for ra, rd in row_heights) + row_gap * max(len(node.rows) - 1, 0)
        total_w = sum(col_widths) + col_gap * max(ncols - 1, 0) + font_size * 0.9
        y_cursor = -total_h * 0.5
        runs: list[MathRun] = []
        rules: list[MathRule] = [
            MathRule(2.0, 0.0, 2.0, total_h),
            MathRule(total_w - 4.0, 0.0, 2.0, total_h),
        ]
        for ri, crow in enumerate(cells):
            ra, rd = row_heights[ri]
            baseline = y_cursor + ra
            x_cursor = font_size * 0.45
            for ci, (cw, _ca, _cd, cruns, crules) in enumerate(crow):
                ox = x_cursor + 0.5 * (col_widths[ci] - cw)
                for r in cruns:
                    runs.append(MathRun(r.text, ox + r.x, baseline + r.y, r.font_size))
                for rl in crules:
                    rules.append(MathRule(ox + rl.x, baseline + rl.y, rl.width, rl.height))
                x_cursor += col_widths[ci] + col_gap
            y_cursor += ra + rd + row_gap
        return (total_w, total_h * 0.55, total_h * 0.45, runs, rules)

    return (0.0, font_size * 0.7, font_size * 0.2, [], [])


def layout_math(expr: str | Any, font_size: float = 24.0) -> MathLayout:
    """Parse (if `str`) and lay out a LaTeX math expression into runs and rules."""
    ast = parse_latex_math(expr) if isinstance(expr, str) else expr
    w, asc, desc, runs, rules = _layout_box(ast, font_size)
    return MathLayout(width=w, height=asc + desc, runs=runs, rules=rules)


class MathEquation(Widget):
    """Widget rendering structured LaTeX math equations via SDF bars + MSDF glyphs."""

    def __init__(
        self,
        latex: str | State[str] = r"E = mc^2",
        *,
        pos: tuple[LenLike, LenLike] = (0.0, 0.0),
        size: tuple[LenLike, LenLike] = (340.0, 96.0),
        anchor: str = "center",
        font_family: str = "Segoe UI",
        font_size: float = 24.0,
        color: Token | Oklab | Oklch | str = Token.TEXT_PRIMARY,
        fill: FillLike = Token.SURFACE_ELEVATED,
        shape: Shape | None = None,
        theme: Theme | None = None,
        style: Style | None = None,
    ) -> None:
        self.latex_state: State[str] = (
            latex if isinstance(latex, State) else State(str(latex), name="math_latex")
        )
        self.font_family = font_family
        self.font_size = float(font_size)
        self.color = color
        root = Element(
            shape=shape or Shape.squircle(radius="1.5vmin"),
            size=size,
            pos=pos,
            anchor=anchor,
            fill=fill,
            aria_label=f"Math equation: {self.latex_state.value}",
            role="math",
            interactive=False,
            focusable=False,
            theme=theme,
            style=style,
        )
        super().__init__(root)
        self._rule_pool: list[Element] = []
        self._last_layout: MathLayout = layout_math(self.latex_state.value, self.font_size)
        self.bind_state(self.latex_state, lambda _v: self._recompute_layout(), immediate=False)

    @property
    def latex(self) -> str:
        return self.latex_state.value

    @property
    def layout(self) -> MathLayout:
        return self._last_layout

    def set_latex(self, expr: str) -> MathEquation:
        self.latex_state.set(str(expr))
        self.root.set_aria_label(f"Math equation: {expr}")
        return self

    def on_mount(self, app: App) -> None:
        self._recompute_layout()

    def _recompute_layout(self) -> None:
        self._last_layout = layout_math(self.latex_state.value, self.font_size)
        if self._app is None:
            return
        cx, cy, _, _ = self._root_box(self._app)
        ox = cx - self._last_layout.width * 0.5
        oy = cy + self.font_size * 0.2
        rules = self._last_layout.rules

        while len(self._rule_pool) < len(rules):
            bar = Element(
                shape=Shape.rect(),
                size=(10.0, 2.0),
                pos=(cx, cy),
                fill=self.color if isinstance(self.color, Token) else Token.TEXT_PRIMARY,
                interactive=False,
                focusable=False,
                visible=False,
                z_index=self.root.z_index + 2,
            )
            self.root.add(bar)
            self._rule_pool.append(bar)

        for idx, bar in enumerate(self._rule_pool):
            if idx < len(rules):
                rl = rules[idx]
                bar.set_visible(True)
                bar.animate(
                    pos=(ox + rl.x + rl.width * 0.5, oy + rl.y),
                    size=(max(rl.width, 1.5), max(rl.height, 1.5)),
                    duration_ms=90.0,
                )
            else:
                bar.set_visible(False)

    def collect_text_overlays(self, app: App) -> None:
        self._last_layout = layout_math(self.latex_state.value, self.font_size)
        cx, cy, _, _ = self._root_box(app)
        ox = cx - self._last_layout.width * 0.5
        oy = cy + self.font_size * 0.2
        col = self._resolve_color(app, self.color, Token.TEXT_PRIMARY)
        for run in self._last_layout.runs:
            app._engine.add_text_overlay(
                run.text,
                x=ox + run.x,
                y=oy + run.y,
                font_family=self.font_family,
                font_size=run.font_size,
                color_oklab=col,
                layer=self.root.z_index + 3,
            )
