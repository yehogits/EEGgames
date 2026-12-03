"""Retro pixel-art look for the tug-of-war window (drawing helpers only, no game logic).

Everything here is presentation: sprites, the pixel font, bevelled panels, the forest
backdrop and the rope. Nothing in this file touches the signal, the CI or the logs.

Assets live in ./assets (see assets/README.md for credits). If the folder is missing the
game still runs: text falls back to the default bold font and sprites to plain blocks.
"""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QFontDatabase, QPainter, QPixmap, QTransform

ASSETS = Path(__file__).resolve().parent / "assets"

# palette (dark arcade cabinet; green = you, red = computer, gold = warnings / highlights)
BG, PANEL, PANEL_OFF = QColor("#0b1020"), QColor("#131b2e"), QColor("#0f1526")
EDGE_HI, EDGE_LO, INK = QColor("#3a4a72"), QColor("#05070f"), QColor("#02030a")
FG, MUTED = QColor("#f5e9b8"), QColor("#8d9bb5")
YOU, CPU, WARN, BAD = QColor("#8fd07a"), QColor("#f0685c"), QColor("#f2c65a"), QColor("#ff4d4d")
ROPE_A, ROPE_B, ROPE_SHADE = QColor("#e0bb6a"), QColor("#a9813a"), QColor("#5e4128")

# sprite sheets for the calibration screens: frame width, frame height, frames, ms per frame,
# x of the feet inside a frame
SHEETS = {"wave": ("roy-wave.png", 55, 92, 3, 400, 21),
          "sit": ("roy-sit.png", 54, 90, 3, 500, 29)}

# Arena poses, one PNG per frame, every image facing right (the player is drawn mirrored).
# name: (files, ms per frame, size, [(anchor x, hand x, hand y) per frame])
#   size:   on-screen size of one sprite pixel, relative to Roy's idle sprite (the source
#           images were drawn at different pixel densities; this keeps the bodies the same size);
#           one number for the whole animation, or a tuple with one number per frame
#   anchor: x of the body's centre over the feet; hand: where the rope is held (sprite pixels)
POSES = {
    "you": {
        "idle": (["roy-idle.png"], 0, 1.0, [(21, 33, 60)]),
        "pull": (["roy-pull-1.png", "roy-pull-2.png"], 260, 0.80, [(40, 68, 53), (40, 70, 52)]),
        "drag": (["roy-drag.png"], 0, 0.93, [(28, 56, 45)]),
        "down": (["roy-down.png"], 0, 0.97, [(23, 31, 59)]),
        "win": (["roy-win-1.png", "roy-win-2.png"], 400, (1.0, 0.78), [(28, 28, 50), (27, 27, 64)]),
    },
    "cpu": {
        "idle": (["robot-idle.png"], 0, 0.73, [(52, 92, 107)]),
        "pull": (["robot-pull-1.png", "robot-pull-2.png"], 260, 0.73, [(55, 99, 68), (50, 91, 68)]),
        "drag": (["robot-drag.png"], 0, 0.73, [(42, 91, 66)]),
        "win": (["robot-win.png"], 0, 0.73, [(54, 80, 100)]),
        "lose": (["robot-lose.png"], 0, 0.73, [(54, 54, 100)]),
    },
}
HI = 4               # non-integer sizes are drawn smoothly from a 4x nearest-neighbour copy
FOREST_GROUND = 139  # row of forest.png where the grass starts
FOREST_CROP = 30     # rows cut off the top of the forest (canopy) to keep the scene short


class Sprite:
    """One animation: frames facing right (they may differ in size), with per-frame anchors."""

    def __init__(self, frames: list[QPixmap], frame_ms: int, anchors: list[int],
                 hands: list[tuple[int, int]] | None = None, size: float | tuple = 1.0):
        self.frames = frames
        self.frame_ms = frame_ms
        self.anchors = anchors
        self.hands = hands
        self.sizes = list(size) if isinstance(size, (tuple, list)) else [size] * len(frames)
        self._cache: dict[tuple[int, bool, bool], QPixmap] = {}

    def index(self, t: float) -> int:
        return int(t * 1000 / self.frame_ms) % len(self.frames) if self.frame_ms else 0

    def pixmap(self, i: int, mirror: bool, hi: bool) -> QPixmap:
        """Frame i, optionally mirrored and/or enlarged HI x with nearest neighbour (cached)."""
        key = (i, mirror, hi)
        if key not in self._cache:
            pm = self.frames[i]
            if mirror:
                pm = pm.transformed(QTransform().scale(-1, 1))
            if hi:
                pm = pm.scaled(pm.width() * HI, pm.height() * HI, Qt.AspectRatioMode.IgnoreAspectRatio,
                               Qt.TransformationMode.FastTransformation)
            self._cache[key] = pm
        return self._cache[key]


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
            pm = QPixmap(str(ASSETS / fn))
            if not pm.isNull():
                self.you[name] = Sprite([pm.copy(i * fw, 0, fw, fh) for i in range(n)], ms, [ax] * n)
        for who, dst in (("you", self.you), ("cpu", self.cpu)):
            for name, (files, ms, size, marks) in POSES[who].items():
                frames = [QPixmap(str(ASSETS / fn)) for fn in files]
                if any(f.isNull() for f in frames):
                    continue                  # missing file: the game draws a plain block instead
                dst[name] = Sprite(frames, ms, [m[0] for m in marks], [(m[1], m[2]) for m in marks], size)
        self.face_you = self._image("roy-face.png")
        self.face_cpu = self._image("robot-face.png")
        forest = QPixmap(str(ASSETS / "forest.png"))
        self.forest = None
        if not forest.isNull():
            f = forest.copy(0, FOREST_CROP, forest.width(), forest.height() - FOREST_CROP)
            self.forest = (f, f.transformed(QTransform().scale(-1, 1)))
        self._scan: QPixmap | None = None

    @staticmethod
    def _image(fn: str) -> QPixmap | None:
        pm = QPixmap(str(ASSETS / fn))
        return None if pm.isNull() else pm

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
        (top of the head moves by lean * height), which keeps the pixels square.
        One sprite pixel is s * sprite.sizes[frame] screen pixels; when that is not a whole number the
        frame is drawn smoothly from a HI x nearest-neighbour copy, so the pixels stay sharp."""
        if sprite is None:
            p.fillRect(QRectF(foot_x - 12 * s, ground - 60 * s, 24 * s, 60 * s), color)
            return
        i = sprite.index(t)
        z = s * sprite.sizes[i]
        hi = abs(z - round(z)) > 1e-6
        pm = sprite.pixmap(i, mirror, hi)
        w, h = sprite.frames[i].width(), sprite.frames[i].height()
        ax = w - sprite.anchors[i] if mirror else sprite.anchors[i]
        p.save()
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, hi)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(0, 0, 0, 70))                       # ground shadow
        half = max(14 * s, 0.3 * w * z)
        p.drawRect(QRectF(foot_x - half, ground - s, 2 * half, 2 * s))
        p.translate(round(foot_x), round(ground + dy))
        p.shear(-lean, 0)
        p.drawPixmap(QRectF(-ax * z, -h * z, w * z, h * z), pm, QRectF(pm.rect()))
        p.restore()

    @staticmethod
    def hand(sprite: Sprite | None, foot_x: float, ground: float, s: int, t: float = 0.0,
             mirror: bool = False, dy: int = 0) -> QPointF:
        """Where the rope meets the hand of a pose drawn with actor() at the same arguments
        (mirror=True: the sprite looks left)."""
        sign = -1 if mirror else 1
        if sprite is None or not sprite.hands:
            return QPointF(foot_x + sign * 12 * s, ground + dy - 31 * s)
        i = sprite.index(t)
        hx, hy = sprite.hands[i]
        z = s * sprite.sizes[i]
        return QPointF(foot_x + sign * (hx - sprite.anchors[i]) * z,
                       ground + dy - (sprite.frames[i].height() - hy) * z)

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
