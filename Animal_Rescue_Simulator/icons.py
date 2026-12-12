"""
Shared icons for the Animal Rescue Planner.

launcher.py and visualize.py both import from this module, so animals,
shelters and the base look the same on every screen.
"""

import math

# Animal colours. Each animal has a dark outline, so the colour stays readable
# on light road tiles and on the dark launcher preview.
SPECIES_COLORS = {"dog": "#b5651d", "cat": "#e8900c", "bird": "#2f8fd8"}
ICON_OUTLINE = "#0b1119"
OUTLINE_UNITS = 0.11            # thickness of the dark outline, in icon units

BASE_FILL = "#1f6fb8"
SHELTER_FILL = "#1f8a55"
OVERFLOW_FILL = "#6f42c1"

# Paw print: one pad and four toes, in unit coordinates with y pointing up
PAW_PAD = ((0.0, -0.2), 0.45)
PAW_TOES = (((-0.6, 0.35), 0.2), ((-0.2, 0.65), 0.2),
            ((0.2, 0.65), 0.2), ((0.6, 0.35), 0.2))

# House, with the roof apex at y = 1 and the base at y = -1
HOUSE_PTS = [(0, 1), (-1, 0.1), (-0.7, 0.1), (-0.7, -1),
             (0.7, -1), (0.7, 0.1), (1, 0.1)]


def _star_points(points=5, inner=0.4):
    """Outline of a regular star with one point up and outer radius 1."""
    out = []
    for i in range(2 * points):
        angle = math.pi / 2 + i * math.pi / points
        radius = 1.0 if i % 2 == 0 else inner
        out.append((radius * math.cos(angle), radius * math.sin(angle)))
    return out


STAR_PTS = _star_points()


def _scaled(points, cx, cy, s):
    """Unit points to canvas coordinates. The canvas y axis points down, so y is flipped."""
    out = []
    for x, y in points:
        out.append(cx + x * s)
        out.append(cy - y * s)
    return out


def draw_paw(canvas, cx, cy, s, color, tag=None):
    """Draws a paw print centred on (cx, cy). s is the size of one unit in pixels.

    The dark outline is drawn first as a slightly larger silhouette, so the
    whole paw gets one clean edge instead of a seam where the toes overlap."""
    tags = (tag,) if tag else ()
    circles = [PAW_PAD] + list(PAW_TOES)
    for fill, grow in ((ICON_OUTLINE, OUTLINE_UNITS), (color, 0.0)):
        for (x, y), r in circles:
            rr = (r + grow) * s
            px, py = cx + x * s, cy - y * s
            canvas.create_oval(px - rr, py - rr, px + rr, py + rr,
                               fill=fill, outline="", tags=tags)


def draw_house(canvas, cx, cy, s, fill, tag=None):
    """Draws a house centred on (cx, cy). s is the half-height in pixels."""
    tags = (tag,) if tag else ()
    canvas.create_polygon(*_scaled(HOUSE_PTS, cx, cy, s), fill=fill,
                          outline=ICON_OUTLINE, width=1, tags=tags)


def draw_star(canvas, cx, cy, s, fill, tag=None):
    """Draws the base star centred on (cx, cy). s is the outer radius in pixels."""
    tags = (tag,) if tag else ()
    canvas.create_polygon(*_scaled(STAR_PTS, cx, cy, s), fill=fill,
                          outline=ICON_OUTLINE, width=1, tags=tags)