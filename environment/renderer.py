"""A polished Pygame research dashboard, isolated from environment dynamics."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from environment.odor import OdorField


Color = tuple[int, int, int]
Point = tuple[int, int]


class FruitRenderer:
    """Render the navigation task as a compact experimental flight deck.

    All displayed telemetry is for the human observer. Nothing drawn here is
    returned to the agent or used by the environment's transition function.
    """

    BACKGROUND: Color = (6, 12, 24)
    PANEL: Color = (12, 24, 42)
    PANEL_ALT: Color = (16, 32, 53)
    BORDER: Color = (44, 67, 91)
    TEXT: Color = (224, 236, 244)
    MUTED: Color = (126, 151, 170)
    CYAN: Color = (71, 215, 214)
    LIME: Color = (157, 232, 89)
    ORANGE: Color = (255, 165, 72)
    FRUIT: Color = (246, 79, 91)
    POISON: Color = (150, 90, 220)

    def __init__(self, width: float, height: float, size: int, fps: int) -> None:
        self.width = width
        self.height = height
        self.size = size
        self.fps = fps
        self._pygame = None
        self._window = None
        self._clock = None
        self._user_closed = False
        self._show_heatmap = True
        self._show_sensors = True
        self._show_grid = True
        self._trail: list[NDArray[np.float64]] = []
        self._last_step = -1

    def render(
        self,
        agent_position: NDArray[np.float64],
        heading: float,
        fruit_position: NDArray[np.float64],
        fruit_radius: float,
        mode: Literal["human", "rgb_array"],
        *,
        steps: int,
        max_steps: int,
        odor_field: OdorField | None,
        poison_position: NDArray[np.float64] | None = None,
    ) -> NDArray[np.uint8] | None:
        """Draw one frame without mutating environment or observation state."""
        if self._user_closed:
            return None
        try:
            import pygame
        except ImportError as exc:  # pragma: no cover - depends on runtime state
            raise RuntimeError("Rendering requires pygame; install requirements.txt.") from exc

        self._pygame = pygame
        pygame.init()
        self._handle_episode_boundary(agent_position, steps)
        if mode == "human" and not self._handle_events(pygame):
            return None

        surface = pygame.Surface((self.size, self.size))
        surface.fill(self.BACKGROUND)
        compact = self.size < 320
        layout = self._layout(compact)
        arena_rect = layout["arena"]

        self._draw_backdrop(surface, pygame, compact)
        if not compact:
            self._draw_header(surface, pygame, steps, max_steps)
        self._draw_arena(
            surface,
            pygame,
            arena_rect,
            agent_position,
            heading,
            fruit_position,
            fruit_radius,
            odor_field,
            poison_position,
        )
        if not compact:
            self._draw_telemetry(
                surface,
                pygame,
                layout["sidebar"],
                agent_position,
                heading,
                fruit_position,
                steps,
                max_steps,
                odor_field,
            )
            self._draw_footer(surface, pygame)

        if mode == "rgb_array":
            pixels = pygame.surfarray.array3d(surface)
            return np.transpose(pixels, axes=(1, 0, 2)).copy()

        if self._window is None:
            self._window = pygame.display.set_mode((self.size, self.size))
            pygame.display.set_caption("Drosophila Navigation Lab")
        if self._clock is None:
            self._clock = pygame.time.Clock()
        self._window.blit(surface, (0, 0))
        pygame.display.flip()
        self._clock.tick(self.fps)
        return None

    def _layout(self, compact: bool) -> dict[str, object]:
        pygame = self._pygame
        assert pygame is not None
        if compact:
            return {
                "arena": pygame.Rect(6, 6, self.size - 12, self.size - 12),
                "sidebar": pygame.Rect(0, 0, 0, 0),
            }
        margin = max(14, self.size // 40)
        header_height = max(52, self.size // 11)
        footer_height = max(32, self.size // 20)
        sidebar_width = max(180, self.size * 27 // 100)
        content_top = header_height
        content_bottom = self.size - footer_height
        available_height = content_bottom - content_top - margin
        available_width = self.size - sidebar_width - 3 * margin
        arena_side = min(available_width, available_height)
        arena = pygame.Rect(margin, content_top, arena_side, arena_side)
        arena.centery = content_top + available_height // 2
        sidebar = pygame.Rect(
            arena.right + margin,
            content_top,
            self.size - arena.right - 2 * margin,
            available_height,
        )
        return {"arena": arena, "sidebar": sidebar}

    def _draw_backdrop(self, surface: object, pygame: object, compact: bool) -> None:
        if compact:
            return
        for index in range(32):
            x = (index * 83 + 29) % self.size
            y = (index * 47 + 71) % self.size
            brightness = 28 + (index % 4) * 8
            pygame.draw.circle(surface, (brightness, brightness + 7, brightness + 14), (x, y), 1)

    def _draw_header(self, surface: object, pygame: object, steps: int, max_steps: int) -> None:
        title_font = self._font(max(21, self.size // 29), bold=True)
        label_font = self._font(max(10, self.size // 58), bold=True)
        surface.blit(title_font.render("DROSOPHILA NAVIGATION LAB", True, self.TEXT), (20, 13))
        surface.blit(
            label_font.render("CONNECTOME RL  /  ENVIRONMENT MONITOR", True, self.MUTED),
            (22, 39),
        )
        pill = pygame.Rect(self.size - 126, 18, 102, 28)
        pygame.draw.rect(surface, (20, 55, 48), pill, border_radius=14)
        pygame.draw.circle(surface, self.LIME, (pill.x + 15, pill.centery), 4)
        status = label_font.render("EPISODE LIVE", True, (187, 244, 184))
        surface.blit(status, (pill.x + 26, pill.y + 7))

        progress = min(1.0, steps / max_steps)
        track = pygame.Rect(self.size - 126, 50, 102, 3)
        pygame.draw.rect(surface, (30, 46, 62), track, border_radius=2)
        pygame.draw.rect(
            surface,
            self.CYAN,
            (track.x, track.y, round(track.width * progress), 3),
            border_radius=2,
        )

    def _draw_arena(
        self,
        surface: object,
        pygame: object,
        rect: object,
        agent_position: NDArray[np.float64],
        heading: float,
        fruit_position: NDArray[np.float64],
        fruit_radius: float,
        odor_field: OdorField | None,
        poison_position: NDArray[np.float64] | None = None,
    ) -> None:
        pygame.draw.rect(surface, (8, 19, 31), rect, border_radius=12)
        inner = rect.inflate(-12, -12)
        pygame.draw.rect(surface, (10, 26, 39), inner, border_radius=8)

        if odor_field is not None and self._show_heatmap:
            self._draw_odor_heatmap(surface, pygame, inner, fruit_position, odor_field)
        if self._show_grid:
            self._draw_grid(surface, pygame, inner)

        pygame.draw.rect(surface, self.BORDER, rect, width=2, border_radius=12)
        self._draw_axis_labels(surface, inner)
        self._draw_trail(surface, pygame, inner)
        self._draw_fruit(surface, pygame, inner, fruit_position, fruit_radius)
        if poison_position is not None:
            self._draw_poison(surface, pygame, inner, poison_position, fruit_radius)
        if odor_field is not None and self._show_sensors:
            self._draw_sensors(surface, pygame, inner, agent_position, heading, odor_field)
        self._draw_fly(surface, pygame, inner, agent_position, heading)

    def _draw_odor_heatmap(
        self,
        surface: object,
        pygame: object,
        rect: object,
        fruit_position: NDArray[np.float64],
        odor_field: OdorField,
    ) -> None:
        cells = 24 if self.size >= 500 else 14
        overlay = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)
        for row in range(cells):
            for column in range(cells):
                world = np.array(
                    [
                        (column + 0.5) / cells * self.width,
                        (cells - row - 0.5) / cells * self.height,
                    ],
                    dtype=np.float64,
                )
                value = odor_field.concentration(world, fruit_position)
                alpha = round(8 + 92 * value**1.4)
                color = (39 + round(90 * value), 78 + round(80 * value), 100, alpha)
                cell = pygame.Rect(
                    round(column * rect.width / cells),
                    round(row * rect.height / cells),
                    math.ceil(rect.width / cells) + 1,
                    math.ceil(rect.height / cells) + 1,
                )
                pygame.draw.rect(overlay, color, cell)
        surface.blit(overlay, rect.topleft)

    def _draw_grid(self, surface: object, pygame: object, rect: object) -> None:
        color = (38, 65, 77)
        for index in range(1, 10):
            x = rect.x + round(index * rect.width / 10)
            y = rect.y + round(index * rect.height / 10)
            pygame.draw.line(surface, color, (x, rect.y), (x, rect.bottom), 1)
            pygame.draw.line(surface, color, (rect.x, y), (rect.right, y), 1)

    def _draw_axis_labels(self, surface: object, rect: object) -> None:
        if self.size < 420:
            return
        font = self._font(max(9, self.size // 68))
        surface.blit(font.render("N", True, self.MUTED), (rect.centerx - 4, rect.y + 6))
        surface.blit(font.render("0", True, self.MUTED), (rect.x + 6, rect.bottom - 18))

    def _draw_trail(self, surface: object, pygame: object, rect: object) -> None:
        if len(self._trail) < 2:
            return
        points = [self._to_screen(position, rect) for position in self._trail]
        overlay = pygame.Surface((self.size, self.size), pygame.SRCALPHA)
        for index in range(1, len(points)):
            alpha = round(20 + 120 * index / len(points))
            pygame.draw.line(overlay, (*self.CYAN, alpha), points[index - 1], points[index], 2)
        surface.blit(overlay, (0, 0))

    def _draw_poison(
        self,
        surface: object,
        pygame: object,
        rect: object,
        position: NDArray[np.float64],
        radius: float,
    ) -> None:
        center = self._to_screen(position, rect)
        scale = min(rect.width / self.width, rect.height / self.height)
        pixel_radius = max(5, round(radius * scale))
        pygame.draw.circle(surface, self.POISON, center, pixel_radius)
        arm = max(2, pixel_radius // 2)
        for dx in (-arm, arm):
            pygame.draw.line(surface, self.TEXT, (center[0] - arm, center[1] - dx), (center[0] + arm, center[1] + dx), 2)

    def _draw_fruit(
        self,
        surface: object,
        pygame: object,
        rect: object,
        position: NDArray[np.float64],
        radius: float,
    ) -> None:
        center = self._to_screen(position, rect)
        scale = min(rect.width / self.width, rect.height / self.height)
        pixel_radius = max(5, round(radius * scale))
        glow = pygame.Surface((self.size, self.size), pygame.SRCALPHA)
        for multiplier, alpha in ((2.3, 20), (1.7, 35), (1.25, 55)):
            pygame.draw.circle(glow, (*self.FRUIT, alpha), center, round(pixel_radius * multiplier))
        surface.blit(glow, (0, 0))
        pygame.draw.circle(surface, self.FRUIT, center, pixel_radius)
        pygame.draw.circle(
            surface,
            (255, 151, 143),
            (center[0] - pixel_radius // 3, center[1] - pixel_radius // 3),
            max(2, pixel_radius // 4),
        )
        stem_top = (center[0] + 1, center[1] - pixel_radius - max(2, pixel_radius // 3))
        pygame.draw.line(surface, (113, 180, 81), (center[0], center[1] - pixel_radius + 1), stem_top, 2)
        leaf = [
            stem_top,
            (stem_top[0] + pixel_radius, stem_top[1] - 2),
            (stem_top[0] + 3, stem_top[1] + 4),
        ]
        pygame.draw.polygon(surface, self.LIME, leaf)

    def _draw_sensors(
        self,
        surface: object,
        pygame: object,
        rect: object,
        agent_position: NDArray[np.float64],
        heading: float,
        odor_field: OdorField,
    ) -> None:
        left, right = odor_field.sensor_positions(agent_position, heading)
        center = self._to_screen(agent_position, rect)
        for sensor, color in ((left, self.CYAN), (right, self.ORANGE)):
            point = self._to_screen(sensor, rect)
            pygame.draw.line(surface, color, center, point, 1)
            pygame.draw.circle(surface, color, point, 3)

    def _draw_fly(
        self,
        surface: object,
        pygame: object,
        rect: object,
        position: NDArray[np.float64],
        heading: float,
    ) -> None:
        center = self._to_screen(position, rect)
        scale = max(0.7, self.size / 760)

        def rotate(local_x: float, local_y: float) -> Point:
            screen_angle = -heading
            x = center[0] + local_x * math.cos(screen_angle) - local_y * math.sin(screen_angle)
            y = center[1] + local_x * math.sin(screen_angle) + local_y * math.cos(screen_angle)
            return round(x), round(y)

        glow = pygame.Surface((self.size, self.size), pygame.SRCALPHA)
        pygame.draw.circle(glow, (*self.CYAN, 36), center, round(22 * scale))
        surface.blit(glow, (0, 0))

        wing_layer = pygame.Surface((self.size, self.size), pygame.SRCALPHA)
        left_wing = [
            rotate(-3 * scale, -3 * scale),
            rotate(-13 * scale, -17 * scale),
            rotate(6 * scale, -10 * scale),
        ]
        right_wing = [
            rotate(-3 * scale, 3 * scale),
            rotate(-13 * scale, 17 * scale),
            rotate(6 * scale, 10 * scale),
        ]
        pygame.draw.polygon(wing_layer, (167, 232, 244, 125), left_wing)
        pygame.draw.polygon(wing_layer, (167, 232, 244, 125), right_wing)
        surface.blit(wing_layer, (0, 0))

        body = [
            rotate(-10 * scale, 0),
            rotate(2 * scale, -6 * scale),
            rotate(12 * scale, 0),
            rotate(2 * scale, 6 * scale),
        ]
        pygame.draw.polygon(surface, (241, 195, 67), body)
        pygame.draw.circle(surface, (38, 30, 26), rotate(9 * scale, 0), max(3, round(5 * scale)))
        pygame.draw.circle(surface, self.CYAN, center, max(2, round(2 * scale)))
        pygame.draw.line(surface, self.CYAN, center, rotate(25 * scale, 0), 2)

    def _draw_telemetry(
        self,
        surface: object,
        pygame: object,
        rect: object,
        agent_position: NDArray[np.float64],
        heading: float,
        fruit_position: NDArray[np.float64],
        steps: int,
        max_steps: int,
        odor_field: OdorField | None,
    ) -> None:
        pygame.draw.rect(surface, self.PANEL, rect, border_radius=12)
        pygame.draw.rect(surface, self.BORDER, rect, width=1, border_radius=12)
        padding = max(12, rect.width // 12)
        x = rect.x + padding
        width = rect.width - 2 * padding
        label = self._font(max(10, self.size // 62), bold=True)
        value_font = self._font(max(17, self.size // 35), bold=True)
        small = self._font(max(9, self.size // 68))

        y = rect.y + padding
        surface.blit(label.render("FLIGHT TELEMETRY", True, self.CYAN), (x, y))
        y += 30
        distance = float(np.linalg.norm(agent_position - fruit_position))
        metrics = [
            ("STEP", f"{steps:03d} / {max_steps}"),
            ("HEADING", f"{math.degrees(heading):05.1f}°"),
            ("TARGET RANGE", f"{distance:04.2f} u"),
        ]
        for metric_label, metric_value in metrics:
            surface.blit(small.render(metric_label, True, self.MUTED), (x, y))
            y += 15
            surface.blit(value_font.render(metric_value, True, self.TEXT), (x, y))
            y += value_font.get_height() + 14

        pygame.draw.line(surface, self.BORDER, (x, y), (x + width, y), 1)
        y += 18
        surface.blit(label.render("CHEMOSENSORY ARRAY", True, self.CYAN), (x, y))
        y += 25

        if odor_field is None:
            surface.blit(small.render("ODOR SYSTEM OFFLINE", True, self.MUTED), (x, y))
        else:
            left, right = odor_field.sensor_positions(agent_position, heading)
            readings = (
                odor_field.concentration(left, fruit_position),
                odor_field.concentration(right, fruit_position),
            )
            for name, reading, color in zip(("LEFT", "RIGHT"), readings, (self.CYAN, self.ORANGE)):
                surface.blit(small.render(name, True, self.MUTED), (x, y))
                numeric = small.render(f"{reading:.3f}", True, self.TEXT)
                surface.blit(numeric, (x + width - numeric.get_width(), y))
                y += 15
                track = pygame.Rect(x, y, width, 8)
                pygame.draw.rect(surface, self.PANEL_ALT, track, border_radius=4)
                fill = pygame.Rect(x, y, round(width * reading), 8)
                pygame.draw.rect(surface, color, fill, border_radius=4)
                y += 23

        y = rect.bottom - 54
        surface.blit(small.render("OBSERVATION CHANNEL", True, self.MUTED), (x, y))
        y += 17
        channel = "BILATERAL ODOR" if odor_field is not None else "ZERO SIGNAL"
        channel_color = self.LIME if odor_field is not None else self.MUTED
        surface.blit(label.render(channel, True, channel_color), (x, y))

    def _draw_footer(self, surface: object, pygame: object) -> None:
        font = self._font(max(9, self.size // 70), bold=True)
        controls = [
            ("H", "HEATMAP", self._show_heatmap),
            ("S", "SENSORS", self._show_sensors),
            ("G", "GRID", self._show_grid),
        ]
        x = 20
        y = self.size - 27
        for key, name, active in controls:
            key_rect = pygame.Rect(x, y - 1, 20, 18)
            pygame.draw.rect(surface, self.CYAN if active else self.PANEL_ALT, key_rect, border_radius=4)
            key_color = self.BACKGROUND if active else self.MUTED
            key_text = font.render(key, True, key_color)
            surface.blit(key_text, key_text.get_rect(center=key_rect.center))
            x += 26
            rendered_label = font.render(name, True, self.TEXT if active else self.MUTED)
            surface.blit(rendered_label, (x, y + 1))
            x += rendered_label.get_width() + 18
        escape_label = font.render("ESC  CLOSE", True, self.MUTED)
        surface.blit(escape_label, (self.size - escape_label.get_width() - 20, y + 1))

    def _handle_episode_boundary(self, agent_position: NDArray[np.float64], steps: int) -> None:
        if steps == 0 or steps < self._last_step:
            self._trail.clear()
        if not self._trail or not np.array_equal(agent_position, self._trail[-1]):
            self._trail.append(agent_position.copy())
            self._trail = self._trail[-120:]
        self._last_step = steps

    def _handle_events(self, pygame: object) -> bool:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self._close_from_user(pygame)
                return False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self._close_from_user(pygame)
                    return False
                if event.key == pygame.K_h:
                    self._show_heatmap = not self._show_heatmap
                elif event.key == pygame.K_s:
                    self._show_sensors = not self._show_sensors
                elif event.key == pygame.K_g:
                    self._show_grid = not self._show_grid
        return True

    def _close_from_user(self, pygame: object) -> None:
        self._user_closed = True
        pygame.display.quit()
        self._window = None
        self._clock = None

    def _to_screen(self, position: NDArray[np.float64], rect: object) -> Point:
        x = rect.x + round(float(position[0]) / self.width * rect.width)
        y = rect.bottom - round(float(position[1]) / self.height * rect.height)
        return x, y

    def _font(self, size: int, *, bold: bool = False) -> object:
        assert self._pygame is not None
        return self._pygame.font.SysFont("segoeui", size, bold=bold)

    def close(self) -> None:
        """Release Pygame display resources."""
        if self._pygame is not None:
            self._pygame.display.quit()
        self._window = None
        self._clock = None

