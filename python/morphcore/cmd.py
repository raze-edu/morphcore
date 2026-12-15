"""Compact little-endian binary CommandBuffer matching `morphcore_core::cmd` opcodes."""

from __future__ import annotations

import struct

from .types import CmdOpcode, CsgOp, FillKind, ShapeKind, SpringProperty

_CREATE_NODE = struct.Struct("<BQQiI")
_DESTROY_NODE = struct.Struct("<BQ")
_SET_TRANSFORM = struct.Struct("<BQfffffi")
_SET_SHAPE = struct.Struct("<BQBBfffff")
_SET_FILL = struct.Struct("<BQB17f")
_START_MORPH = struct.Struct("<BQB8f")
_START_SPRING = struct.Struct("<BQB4f")
_SET_THEME = struct.Struct("<BIf")
_SET_LAYOUT = struct.Struct("<BQffffI")
_SET_ARIA_LABEL_HDR = struct.Struct("<BQI")
_SET_VISIBILITY = struct.Struct("<BQB")
_SET_PARENT = struct.Struct("<BQQ")
_SET_NODE_TOKENS = struct.Struct("<BQHHB")


class CommandBuffer:
    """Appends binary `morphcore_core::cmd` opcodes into a shared `bytearray`."""

    __slots__ = ("buf",)

    def __init__(self, backing: bytearray | None = None) -> None:
        self.buf: bytearray = backing if backing is not None else bytearray()

    def __len__(self) -> int:
        return len(self.buf)

    def clear(self) -> None:
        self.buf.clear()

    def create_node(self, node_id: int, parent_id: int = 0, z_index: int = 0, flags: int = 1) -> None:
        self.buf.extend(_CREATE_NODE.pack(CmdOpcode.CREATE_NODE, node_id, parent_id, z_index, flags))

    def destroy_node(self, node_id: int) -> None:
        self.buf.extend(_DESTROY_NODE.pack(CmdOpcode.DESTROY_NODE, node_id))

    def set_transform(
        self,
        node_id: int,
        center_x: float,
        center_y: float,
        half_width: float,
        half_height: float,
        rotation_rad: float = 0.0,
        z_index: int = 0,
    ) -> None:
        self.buf.extend(
            _SET_TRANSFORM.pack(
                CmdOpcode.SET_TRANSFORM,
                node_id,
                center_x,
                center_y,
                half_width,
                half_height,
                rotation_rad,
                z_index,
            )
        )

    def set_shape(
        self,
        node_id: int,
        shape: ShapeKind | int,
        param0: float = 0.0,
        param1: float = 0.0,
        csg_op: CsgOp | int = CsgOp.NONE,
        smooth_k: float = 0.0,
        elevation_blur: float = 0.0,
        elevation_spread: float = 0.0,
    ) -> None:
        self.buf.extend(
            _SET_SHAPE.pack(
                CmdOpcode.SET_SHAPE,
                node_id,
                int(shape),
                int(csg_op),
                param0,
                param1,
                smooth_k,
                elevation_blur,
                elevation_spread,
            )
        )

    def set_fill(
        self,
        node_id: int,
        fill_kind: FillKind | int,
        color_a: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 1.0),
        color_b: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 1.0),
        grad_geom: tuple[float, float, float, float] = (-1.0, 0.0, 1.0, 0.0),
        uv_rect: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
        opacity: float = 1.0,
    ) -> None:
        self.buf.extend(
            _SET_FILL.pack(
                CmdOpcode.SET_FILL,
                node_id,
                int(fill_kind),
                color_a[0],
                color_a[1],
                color_a[2],
                color_a[3],
                color_b[0],
                color_b[1],
                color_b[2],
                color_b[3],
                grad_geom[0],
                grad_geom[1],
                grad_geom[2],
                grad_geom[3],
                uv_rect[0],
                uv_rect[1],
                uv_rect[2],
                uv_rect[3],
                opacity,
            )
        )

    def start_morph(
        self,
        node_id: int,
        target_shape: ShapeKind | int,
        target_param0: float = 0.0,
        target_color: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 1.0),
        stiffness: float = 280.0,
        damping: float = 24.0,
        mass: float = 1.0,
    ) -> None:
        self.buf.extend(
            _START_MORPH.pack(
                CmdOpcode.START_MORPH,
                node_id,
                int(target_shape),
                target_param0,
                target_color[0],
                target_color[1],
                target_color[2],
                target_color[3],
                stiffness,
                damping,
                mass,
            )
        )

    def start_spring(
        self,
        node_id: int,
        prop: SpringProperty | int,
        target: float,
        stiffness: float = 280.0,
        damping: float = 24.0,
        mass: float = 1.0,
    ) -> None:
        self.buf.extend(
            _START_SPRING.pack(
                CmdOpcode.START_SPRING,
                node_id,
                int(prop),
                target,
                stiffness,
                damping,
                mass,
            )
        )

    def set_theme(self, theme_id: int, transition_ms: float = 200.0) -> None:
        self.buf.extend(_SET_THEME.pack(CmdOpcode.SET_THEME, theme_id, transition_ms))

    def set_layout(
        self,
        node_id: int,
        pos_x: float,
        pos_y: float,
        half_width: float,
        half_height: float,
        unit_flags: int = 0,
    ) -> None:
        self.buf.extend(
            _SET_LAYOUT.pack(
                CmdOpcode.SET_LAYOUT,
                node_id,
                pos_x,
                pos_y,
                half_width,
                half_height,
                unit_flags,
            )
        )

    def set_aria_label(self, node_id: int, label: str) -> None:
        encoded = label.encode("utf-8")
        self.buf.extend(_SET_ARIA_LABEL_HDR.pack(CmdOpcode.SET_ARIA_LABEL, node_id, len(encoded)))
        self.buf.extend(encoded)

    def set_visibility(self, node_id: int, visible: bool) -> None:
        self.buf.extend(_SET_VISIBILITY.pack(CmdOpcode.SET_VISIBILITY, node_id, 1 if visible else 0))

    def set_parent(self, node_id: int, parent_id: int) -> None:
        self.buf.extend(_SET_PARENT.pack(CmdOpcode.SET_PARENT, node_id, parent_id))

    def set_node_tokens(
        self,
        node_id: int,
        token_a: int,
        token_b: int,
        use_token_a: bool = True,
        use_token_b: bool = False,
    ) -> None:
        flags = (1 if use_token_a else 0) | ((1 if use_token_b else 0) << 1)
        self.buf.extend(_SET_NODE_TOKENS.pack(CmdOpcode.SET_NODE_TOKENS, node_id, token_a, token_b, flags))
