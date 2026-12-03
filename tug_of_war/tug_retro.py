"""Retro pixel-art look for the tug-of-war window (drawing helpers only, no game logic).

Everything here is presentation: sprites, the pixel font, bevelled panels, the forest
backdrop and the rope. Nothing in this file touches the signal, the CI or the logs.

Assets live in ./assets (see assets/README.md for credits). If the folder is missing the
game still runs: text falls back to the default bold font and sprites to plain blocks.
"""

from __future__ import annotations

import colorsys
from pathlib import Path

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QFontDatabase, QImage, QPainter, QPixmap, QTransform

ASSETS = Path(__file__).resolve().parent / "assets"

# palette (dark arcade cabinet; green = you, red = computer, gold = warnings / highlights)
BG, PANEL, PANEL_OFF = QColor("#0b1020"), QColor("#131b2e"), QColor("#0f1526")
EDGE_HI, EDGE_LO, INK = QColor("#3a4a72"), QColor("#05070f"), QColor("#02030a")
FG, MUTED = QColor("#f5e9b8"), QColor("#8d9bb5")
YOU, CPU, WARN, BAD = QColor("#8fd07a"), QColor("#f0685c"), QColor("#f2c65a"), QColor("#ff4d4d")
ROPE_A, ROPE_B, ROPE_SHADE = QColor("#e0bb6a"), QColor("#a9813a"), QColor("#5e4128")

# sprite sheets: frame width, frame height, frames, ms per frame, x of the feet inside a frame
SHEETS = {"idle": ("roy-idle.png", 39, 92, 1, 0, 21),
          "wave": ("roy-wave.png", 55, 92, 3, 400, 21),
          "sit": ("roy-sit.png", 54, 90, 3, 500, 29)}
HAND_UP = 31         # the hands of the idle sprite are this many sprite pixels above the feet
HAND_OUT = 12        # ... and this many pixels in front of the feet (towards the opponent)
FOREST_GROUND = 139  # row of forest.png where the grass starts
FOREST_CROP = 30     # rows cut off the top of the forest (canopy) to keep the scene short


class Sprite:
    """One animation: a list of frames facing right and the same frames mirrored."""

    def __init__(self, frames: list[QPixmap], frame_ms: int, anchor_x: int):
        self.frames = frames
        self.mirrored = [f.transformed(QTransform().scale(-1, 1)) for f in frames]
        self.frame_ms = frame_ms
        self.anchor_x = anchor_x
        self.w, self.h = frames[0].width(), frames[0].height()

    def frame(self, t: float, mirror: bool) -> QPixmap:
        i = int(t * 1000 / self.frame_ms) % len(self.frames) if self.frame_ms else 0
        return (self.mirrored if mirror else self.frames)[i]


def _rival(img: QImage) -> QImage:
    """Palette swap for the computer: blue hoodie -> red, skin -> cold metal, hair -> black."""
    out = img.convertToFormat(QImage.Format.Format_ARGB32)
    for y in range(out.height()):
        for x in range(out.width()):
            c = out.pixelColor(x, y)
            if c.alpha() == 0:
                continue
            h, s, v = colorsys.rgb_to_hsv(c.redF(), c.greenF(), c.blueF())
            deg = h * 360
            if 180 <= deg <= 260 and s > 0.12:            # hoodie and shoes
                h, s, v = 0.0, min(1.0, s * 1.9 + 0.15), v * 0.95
            elif 8 <= deg <= 40 and s > 0.38 and v > 0.45:  # skin
                h, s, v = 0.50, 0.22, v * 0.92
            elif 8 <= deg <= 40 and s > 0.38:             # hair
                s, v = 0.15, v * 0.55
            else:                                         # trousers
                s, v = s * 0.4, v * 0.55
            r, g, b = colorsys.hsv_to_rgb(h, s, v)
            out.setPixelColor(x, y, QColor.fromRgbF(r, g, b, c.alphaF()))
    return out


class Art:
    """Loads the font and sprites once (needs a QApplication)."""

    def __init__(self):
        self.family = ""
        fid = QFontDatabase.addApplicationFont(str(ASSETS / "PressStart2P-Regular.ttf"))
        if fid >= 0:
            self.family = QFontDatabase.applicationFontFamilies(fid)[0]
        self.you: dict[str, Sprite] = {}
        self.cpu: dict[str, Sprite] = {}
        for name, (fn, fw, fh, n, ms, ax) in SHEETS.items():
            img = QImage(str(ASSETS / fn))
            if img.isNull():
                continue
            for dst, sheet in ((self.you, img), (self.cpu, _rival(img))):
                pm = QPixmap.fromImage(sheet)
                dst[name] = Sprite([pm.copy(i * fw, 0, fw, fh) for i in range(n)], ms, ax)
        face = QImage(str(ASSETS / "roy-face.png"))
        self.face_you = None if face.isNull() else QPixmap.fromImage(face)
        self.face_cpu = None if face.isNull() else QPixmap.fromImage(_rival(face))
        forest = QPixmap(str(ASSETS / "forest.png"))
        self.forest = None
        if not forest.isNull():
            f = forest.copy(0, FOREST_CROP, forest.width(), forest.height() - FOREST_CROP)
            self.forest = (f, f.transformed(QTransform().scale(-1, 1)))
        self._scan: QPixmap | None = None

    # ------------------------------------------------------------------ text
    def font(self, px: int) -> QFont:
        """The pixel font at a pixel size (use multiples of 8 for crisp glyphs)."""
        f = QFont(self.family) if self.family else QFont()
        f.setPixelSize(px)
        if self.family:
            f.setStyleStrategy(QFont.StyleStrategy.NoAntialias)
        else:
            f.setBold(True)
        return f

    def text(self, p: QPainter, rect: QRectF, s: str, px: int, color: QColor,
             align=Qt.AlignmentFlag.AlignHCenter, shadow: bool = True):
        """Pixel-font text with a hard drop shadow (ASCII only: the font has no Greek)."""
        p.setFont(self.font(px))
        d = max(1, px // 8)
        if shadow:
            p.setPen(INK)
            p.drawText(rect.translated(d, d), align, s)
        p.setPen(color)
        p.drawText(rect, align, s)

    # ------------------------------------------------------------------ boxes
    def panel(self, p: QPainter, rect: QRectF, fill: QColor = PANEL, b: int = 2):
        """Flat panel with a hard two-tone bevel, like an old console window."""
        p.setPen(Qt.PenStyle.NoPen)
        r = QRectF(round(rect.left()), round(rect.top()), round(rect.width()), round(rect.height()))
        p.fillRect(r.adjusted(-b, -b, b, b), EDGE_LO)
        p.fillRect(r, fill)
        p.fillRect(QRectF(r.left(), r.top(), r.width(), b), EDGE_HI)
        p.fillRect(QRectF(r.left(), r.top(), b, r.height()), EDGE_HI)
        p.fillRect(QRectF(r.left(), r.bottom() - b, r.width(), b), EDGE_LO)
        p.fillRect(QRectF(r.right() - b, r.top(), b, r.height()), EDGE_LO)

    def force_bar(self, p: QPainter, rect: QRectF, frac: float, color: QColor, grow_left: bool):
        """Segmented bar for a force in -1..+1 with zero in the middle.

        grow_left=False: positive fills to the right (you); True: positive fills to the left
        (computer), so each bar grows towards its owner's side when that side pulls harder."""
        self.panel(p, rect, INK)
        frac = max(-1.0, min(1.0, frac)) * (-1 if grow_left else 1)
        inner = rect.adjusted(3, 3, -3, -3)
        zero = inner.center().x()
        wpx = frac * inner.width() / 2
        p.fillRect(QRectF(min(zero, zero + wpx), inner.top(), abs(wpx), inner.height()), color)
        p.fillRect(QRectF(min(zero, zero + wpx), inner.top(), abs(wpx), 3), color.lighter(140))
        x = inner.left()
        while x < inner.right():                     # segment gaps
            p.fillRect(QRectF(round(x), inner.top(), 2, inner.height()), INK)
            x += inner.width() / 24
        p.fillRect(QRectF(round(zero) - 1, rect.top() - 3, 3, rect.height() + 6), FG)

    def portrait(self, p: QPainter, x: float, y: float, face: QPixmap | None, color: QColor,
                 mirror: bool = False) -> QRectF:
        """Framed 1x face for the HUD; returns the frame rectangle."""
        r = QRectF(x, y, 54, 56)
        self.panel(p, r, PANEL)
        if face is not None:
            pm = face.transformed(QTransform().scale(-1, 1)) if mirror else face
            p.drawPixmap(int(x + 4), int(y + 5), pm)
        else:
            p.fillRect(r.adjusted(10, 10, -10, -10), color)
        p.fillRect(QRectF(x, y + 54, 54, 3), color)
        return r

    def scanlines(self, p: QPainter, rect: QRectF):
        """Faint static CRT scanlines (static on purpose: nothing flickers)."""
        if self._scan is None:
            self._scan = QPixmap(4, 4)
            self._scan.fill(Qt.GlobalColor.transparent)
            q = QPainter(self._scan)
            q.fillRect(0, 3, 4, 1, QColor(0, 0, 0, 34))
            q.end()
        p.drawTiledPixmap(rect, self._scan)

    # ------------------------------------------------------------------ scene
    def forest_band(self, p: QPainter, x: float, y: float, w: float, s: int) -> float:
        """Forest backdrop across x..x+w, mirrored every other tile so the seams match.
        Returns the y of the ground line."""
        if self.forest is None:
            h = (154 - FOREST_CROP) * s
            p.fillRect(QRectF(x, y, w, h), QColor("#1a2e10"))
            p.fillRect(QRectF(x, y + (FOREST_GROUND - FOREST_CROP) * s, w, h), QColor("#5e4128"))
            return y + (FOREST_GROUND - FOREST_CROP) * s
        tw, th = self.forest[0].width() * s, self.forest[0].height() * s
        p.save()
        p.setClipRect(QRectF(x, y, w, th))
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        first = int(x + w / 2 - tw / 2)
        k = -((first - int(x)) // tw + 1)
        while first + k * tw < x + w:
            p.drawPixmap(QRectF(first + k * tw, y, tw, th), self.forest[k % 2],
                         QRectF(self.forest[0].rect()))
            k += 1
        p.restore()
        return y + (FOREST_GROUND - FOREST_CROP) * s

    def actor(self, p: QPainter, sprite: Sprite | None, color: QColor, foot_x: float, ground: float,
              s: int, t: float = 0.0, mirror: bool = False, lean: float = 0.0, dy: int = 0):
        """Draw a sprite standing at (foot_x, ground). lean shears it sideways row by row
        (top of the head moves by lean * height), which keeps the pixels square."""
        if sprite is None:
            p.fillRect(QRectF(foot_x - 12 * s, ground - 60 * s, 24 * s, 60 * s), color)
            return
        pm = sprite.frame(t, mirror)
        ax = sprite.w - sprite.anchor_x if mirror else sprite.anchor_x
        p.save()
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(0, 0, 0, 70))                       # ground shadow
        p.drawRect(QRectF(foot_x - 14 * s, ground - s, 28 * s, 2 * s))
        p.translate(round(foot_x), round(ground + dy))
        p.shear(-lean, 0)
        p.drawPixmap(QRectF(-ax * s, -sprite.h * s, sprite.w * s, sprite.h * s), pm, QRectF(pm.rect()))
        p.restore()

    @staticmethod
    def hand(foot_x: float, ground: float, s: int, facing: int, lean: float, dy: int = 0) -> QPointF:
        """Where the rope meets the hand of an idle sprite (facing: +1 looks right, -1 left)."""
        return QPointF(foot_x + facing * HAND_OUT * s + lean * HAND_UP * s, ground + dy - HAND_UP * s)

    def rope(self, p: QPainter, a: QPointF, b: QPointF, s: int, flag_x: float):
        """Twisted rope from hand a to hand b, drawn in sprite pixels, with a red flag."""
        n = max(1, int((b.x() - a.x()) / s))
        p.setPen(Qt.PenStyle.NoPen)
        for i in range(n):
            x = a.x() + i * s
            y = round((a.y() + (b.y() - a.y()) * i / n) / s) * s
            p.fillRect(QRectF(x, y, s, 2 * s), ROPE_A if (i // 3) % 2 else ROPE_B)
            p.fillRect(QRectF(x, y + 2 * s, s, s), ROPE_SHADE)
        y = round((a.y() + (b.y() - a.y()) * 0.5) / s) * s
        p.fillRect(QRectF(flag_x - s, y - s, 2 * s, 12 * s), BAD.darker(130))
        p.fillRect(QRectF(flag_x - s, y - s, 2 * s, 4 * s), BAD)
        p.fillRect(QRectF(flag_x - 2 * s, y + 9 * s, 4 * s, 2 * s), BAD)
