"""EEG Tug-of-War against the computer.

Your concentration index (CI) from 2 forehead EEG channels sets how hard you pull.
Stages: EE GAMES intro (any key skips) -> signal check -> calibration (57 s guided clench step, SPACE, then 90 s rest) -> rounds of up to 60 s.

Keys:  SPACE start / continue    B recalibrate    Q quit
       C signal check (between rounds)    L load a saved calibration
       Up / Down  level up / down (between rounds; levels 1-10)
       --sim only: M toggle rest/focus, J inject a 2-s EMG burst (20-95 Hz)

Every session folder gets raw_eeg.csv (all raw LSL samples + timestamps), events.csv
(markers on the same clock), windows.csv, rounds.csv and calibration.json.

Real Ganglion (OpenBCI GUI -> Networking -> LSL, TimeSeriesRaw):
    python tug_game.py
Without hardware:
    python tug_game.py --sim
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer, QUrl
from PyQt6.QtGui import QColor, QFont, QPainter, QPen
from PyQt6.QtWidgets import QApplication, QFileDialog, QWidget

import tug_common as tc
import tug_retro as tr
from tug_retro import BAD, BG, CPU, FG, MUTED, PANEL, WARN, YOU

HUD_H = 64          # height of the top bar with the portraits, force bars and timer
POSE_DEADBAND = 0.15  # force gap (player - computer) before the weaker side is drawn being dragged
COMPONENTS = (("z1 β/α", QColor("#5fb3f5")),
              ("z2 β/(α+θ)", QColor("#f5a25f")),
              ("z3 β/θ", QColor("#f06fb0")))
BANDS = (("θ theta 4-8", QColor("#7ec8e3")),
         ("α alpha 8-13", QColor("#aed581")),
         ("β beta", QColor("#e57373")))       # the band (--beta-band) is added to the legend when drawn
ART_COLOR = {"BLINK": WARN, "EMG": QColor("#c77dff"), "FLAT": BAD}
ART_MSG = {"BLINK": "blink / movement", "EMG": "relax face & jaw", "FLAT": "flat signal: check electrodes"}
MUSCLE_COLOR = ART_COLOR["EMG"]
# guided clench step: what the player is asked to do in each kind of phase
CLENCH_PROMPT = {"relax": ("RELAX YOUR FACE", "jaw loose, forehead smooth", YOU),
                 "clench": ("CLENCH YOUR JAW", "bite hard and hold", MUSCLE_COLOR),
                 "switch": ("NEXT: FROWN", "jaw part done - keep your face relaxed and get ready", WARN),
                 "frown": ("FROWN", "squeeze your forehead and eyebrows, and hold", MUSCLE_COLOR)}
# how a phase is named in the "next:" hint shown while relaxing
CLENCH_NEXT = {"clench": "clench your jaw", "frown": "frown", "switch": "switch to frowning"}
PLOT_S = 30.0
# EE GAMES intro: the sound (assets/ee-games-intro.wav) and when each part of the logo appears
# on it, in seconds from the start: the peak of the opening wind, "E.", "E.", "GAMES",
# "It's all...", "...in the brain", then the fade out under the closing wind
INTRO_SOUND = "ee-games-intro.wav"
INTRO_HIT, INTRO_E1, INTRO_E2, INTRO_GAMES = 0.6, 0.67, 1.07, 1.49
INTRO_TAG1, INTRO_TAG2, INTRO_FADE, INTRO_S = 2.79, 4.13, 5.9, 6.5


class Markers:
    """Event markers: always written to events.csv (LSL clock), optionally also as an LSL stream."""

    def __init__(self, enabled: bool, path: Path):
        self.f = open(path, "w", newline="")
        self.csv = csv.writer(self.f)
        self.csv.writerow(["lsl_time", "event"])
        self.outlet = None
        if enabled:
            try:
                from pylsl import StreamInfo, StreamOutlet, cf_string
                self.outlet = StreamOutlet(StreamInfo(tc.MARKER_STREAM, "Markers", 1, 0, cf_string,
                                                      "tug_markers_v2"))
            except Exception as e:
                print("LSL markers disabled:", e)

    def __call__(self, text: str):
        t = tc.now_lsl()
        print(f"[marker {t:.3f}]", text)
        self.csv.writerow([f"{t:.6f}", text])
        self.f.flush()
        if self.outlet:
            self.outlet.push_sample([text], t)

    def close(self):
        self.f.close()


class Game(QWidget):
    def __init__(self, a):
        super().__init__()
        self.a = a
        self.setWindowTitle("EEG Tug-of-War")
        self.resize(1150, 760)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.rng = np.random.default_rng(a.seed)
        self.art = tr.Art()                 # pixel font + sprites (presentation only)

        # source + processing
        if a.sim:
            self.src = tc.SimSource(seed=a.seed)
        else:
            self.src = tc.LSLSource(a.stream)
        self.channels = [c - 1 for c in a.channels]
        bad = [c + 1 for c in self.channels if not 0 <= c < self.src.n_channels]
        if bad:
            raise SystemExit(f"Channel(s) {bad} not in stream {self.src.name} "
                             f"({self.src.n_channels} channels)")
        self.emg_channels = [c - 1 for c in a.emg_channels]
        bad = [c + 1 for c in self.emg_channels if not 0 <= c < self.src.n_channels]
        if bad:
            raise SystemExit(f"--emg-channels {bad} not in stream {self.src.name} "
                             f"({self.src.n_channels} channels)")
        self.proc = tc.Processor(self.src.fs, self.channels, self.src.n_channels, self.emg_channels,
                                 tc.BETA_BANDS[a.beta_band])
        print(f"EEG: {self.src.name}, {self.src.fs:.0f} Hz, {self.src.n_channels} ch, "
              f"using channels {a.channels}, beta {a.beta_band} Hz")
        hf = self.proc.hf
        print(("WARNING: " if hf.weak else "") + f"Muscle meter: raw signal, {hf.label}, gate channels "
              f"{[c + 1 for c in self.proc.gate_channels]}")

        # session files
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.dir = Path(a.out) / f"session_{stamp}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.mark = Markers(not a.no_lsl, self.dir / "events.csv")
        # raw samples, all channels, unfiltered, with LSL timestamps (local LSL clock)
        self.raw_f = open(self.dir / "raw_eeg.csv", "w", newline="")
        self.raw_csv = csv.writer(self.raw_f)
        self.raw_csv.writerow(["lsl_time", *self.src.channel_labels])
        self._raw_flush = time.monotonic()
        self.win_f = open(self.dir / "windows.csv", "w", newline="")
        self.win_csv = csv.DictWriter(self.win_f, fieldnames=tc.WINDOW_FIELDS)
        self.win_csv.writeheader()
        self.rounds_path = self.dir / "rounds.csv"
        with open(self.rounds_path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=tc.ROUND_FIELDS).writeheader()

        # state: calibration is loaded automatically from the last run unless --fresh
        self.cal = None
        self.note = ""
        self.cal_source = ""
        latest = Path(a.out) / "calibration_latest.json"
        if a.calibration:
            self.set_calibration(Path(a.calibration))
        elif not a.fresh and latest.exists():
            self.set_calibration(latest)
        self.stage = "check"
        self.intro_t0: float | None = None         # set on the first tick of the intro
        self.intro_sound = None
        if not a.no_intro:
            self.stage = "intro"
            if not a.autoplay:                     # tests run silent
                self.intro_sound = load_sound(INTRO_SOUND, self)
        self.after_check = "ready" if self.cal else "cal_ready"
        self.msg = ""
        self.cal_windows: list[tc.WindowResult] = []
        self.cal_t0 = 0.0
        self.clench_raw: list[np.ndarray] = []     # raw samples of the guided clench step
        self.clench_n = 0                          # samples collected so far in that step
        self.clench_phase = -1
        self.clench_fit: dict | None = None
        self.round: tc.TugRound | None = None
        self.round_no = 0
        self.level = max(1, min(tc.N_LEVELS, a.start_level))
        self.last_result: dict | None = None
        self.last_w: tc.WindowResult | None = None
        self.live_ci_smooth = tc.CISmoother()      # for the signal-check display only
        self.hist = deque(maxlen=int(PLOT_S / tc.UPDATE_S))   # (ci_smooth, cpu, artifact, z1s, z2s, z3s, ln θ, ln α, ln β)
        self.t0 = time.monotonic()
        self.mark(f"session/start/source={self.src.name}/fs={self.src.fs:.0f}/channels={a.channels}")

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(30)
        self._auto_t = time.monotonic()

    # ----------------------------------------------------------- loop
    def tick(self):
        if self.stage == "intro":
            if self.intro_t0 is None:              # start the sound with the first frame
                self.intro_t0 = time.monotonic()
                if self.intro_sound is not None:
                    self.intro_sound.play()
            elif time.monotonic() - self.intro_t0 >= INTRO_S:
                self.end_intro()
        x, ts = self.src.pull()
        if len(x):
            self.raw_csv.writerows([[f"{t:.6f}", *(f"{v:.3f}" for v in row)] for t, row in zip(ts, x)])
            if time.monotonic() - self._raw_flush > 2.0:
                self.raw_f.flush()
                self.win_f.flush()
                self._raw_flush = time.monotonic()
        if self.stage == "clench" and len(x):
            self.clench_raw.append(x)
            self.clench_n += len(x)
        for w in self.proc.push(x, ts):
            self.last_w = w
            self.handle_window(w)
        if self.stage == "clench":
            self.step_clench()
        if self.stage == "cal" and time.monotonic() - self.cal_t0 >= self.a.cal_s:
            self.finish_calibration()
        if self.a.autoplay:
            self.autoplay()
        self.update()

    def handle_window(self, w: tc.WindowResult):
        row = dict(time=f"{w.time:.6f}", stage=self.stage, round=self.round_no if self.round else "",
                   theta=_f(w.theta), alpha=_f(w.alpha), beta=_f(w.beta), emg_ratio=_f(w.emg_ratio),
                   ptp=_f(w.ptp, 2), n_clean_segments=w.n_clean_segments, artifact=w.artifact or "none",
                   f1=_f(w.f1), f2=_f(w.f2), f3=_f(w.f3), CI="", CI_smooth="", player_force="",
                   computer_force="", rope="", ln_emg=_f(w.ln_emg), z_emg=_f(w.z_emg, 3), round_timer="",
                   beta_raw=_f(w.beta_raw), muscle=_f(w.muscle, 3), hf_gate=int(w.hf_gate),
                   **{f"ln_hf_{n}": _f(v) for n, v in zip("ab", w.ln_hf)})
        if self.stage == "cal":
            self.cal_windows.append(w)
        elif self.stage == "play" and self.round is not None:
            ci, ci_s = self.round.step(w, self.cal)
            s = self.round.s
            zs = self.round.z_smooth
            row.update(CI=_f(ci), CI_smooth=_f(ci_s), player_force=_f(s.player_force),
                       computer_force=_f(s.computer_force), rope=_f(s.rope), round_timer=_f(s.t, 2),
                       **{f"z{i + 1}": _f(v) for i, v in enumerate(self.round.z)},
                       **{f"z{i + 1}_smooth": _f(v) for i, v in enumerate(zs)})
            bands = [math.log(v) if w.clean and v > 0 else float("nan")
                     for v in (w.theta, w.alpha, w.beta)]
            self.hist.append((ci_s, s.computer_force, w.artifact, *zs, *bands))
            if self.round.over:
                self.end_round()
        elif self.cal is not None and w.clean:
            # outside play: show (and log) the live CI so you can see the index respond
            ci = self.cal.ci(w)
            row.update(CI=_f(ci), CI_smooth=_f(self.live_ci_smooth.update(ci)),
                       **{f"z{i + 1}": _f(v) for i, v in enumerate(self.cal.z(w))})
        self.win_csv.writerow(row)

    # ----------------------------------------------------------- stages
    def end_intro(self):
        """Leave the intro (at its end or on any key) for the signal check."""
        if self.intro_sound is not None:
            self.intro_sound.stop()
        self.stage = "check"

    def start_calibration(self):
        """Calibration part 1: the guided clench step (tc.CLENCH_PHASES), timed in samples."""
        self.round = None
        self.proc.use(None)                # new EMG baseline and muscle model come from this calibration
        self.clench_raw, self.clench_n, self.clench_phase, self.clench_fit = [], 0, -1, None
        self.stage = "clench"
        self.mark("calibration/start")
        self.mark("clench_cal/start")

    def step_clench(self):
        """Advance the clench step by the samples received so far; fit k when it is over."""
        t = self.clench_n / self.src.fs
        if t >= tc.CLENCH_S:
            raw = np.vstack(self.clench_raw)[:int(round(tc.CLENCH_S * self.src.fs)), self.proc.gate_channels]
            self.clench_fit = fit = tc.fit_clench(*self.proc.segment_features(raw))
            self.clench_raw = []
            self.mark("clench_cal/end/k=" + ",".join(f"{k:.2f}" for k in fit["k"])
                      + "/r2=" + ",".join(f"{r:.2f}" for r in fit["r2"]))
            for ch, note in zip(self.channels, fit["notes"]):
                if note:
                    print(f"Clench step, channel {ch + 1}: {note}")
            self.stage = "clench_done"          # stop: the rest baseline starts on SPACE
            return
        i, label, _ = tc.clench_phase_at(t)
        if i != self.clench_phase:
            self.clench_phase = i
            self.mark(f"clench_cal/phase/{i + 1}/{label}")
            if self.a.sim and label in tc.ACTIVE_PHASES:   # the simulated player clenches by itself
                self.src.inject_emg(tc.CLENCH_PHASES[i][1], rms_uv=25.0)

    def start_rest(self):
        """Calibration part 2: the REST baseline."""
        self.cal_windows = []
        self.cal_t0 = time.monotonic()
        self.stage = "cal"
        self.mark("calibration/rest/start")

    def finish_calibration(self):
        try:
            cal = tc.Calibration.from_windows(self.cal_windows, self.channels, self.clench_fit, self.proc)
        except RuntimeError as e:
            self.stage, self.msg = "cal_failed", str(e)
            self.mark("calibration/end/failed")
            self.proc.use(self.cal)           # keep using the previous calibration, if there is one
            return
        self.cal = cal
        self.proc.use(cal)
        self.note = ""
        cal.save(self.dir / "calibration.json")
        cal.save(Path(self.a.out) / "calibration_latest.json")       # auto-loaded next time
        lib = Path(self.a.out) / "calibrations"
        lib.mkdir(exist_ok=True)
        cal.save(lib / f"calibration_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        self.cal_source = "new calibration (saved; loads automatically next time)"
        self.live_ci_smooth.reset()
        self.stage = "cal_done"
        self.mark(f"calibration/end/ok/clean={cal.n_clean}/emg_rejected={cal.n_emg_rejected}"
                  f"/hf_rejected={cal.n_hf_rejected}")

    def set_calibration(self, path: Path) -> bool:
        try:
            cal = tc.Calibration.load(path)
        except Exception as e:
            self.note = f"could not load {path.name}: {e}"
            print("WARNING:", self.note)
            return False
        self.cal = cal
        has_muscle = self.proc.use(cal)
        self.cal_source = f"loaded {path.name} ({cal.created or 'unknown date'}, {cal.n_clean} clean windows)"
        warn = []
        if [c for c in cal.channels] != self.channels:
            warn.append(f"it was made on channels {[c + 1 for c in cal.channels]}, "
                        f"you are using {[c + 1 for c in self.channels]}")
        if cal.emg_baseline is None:
            warn.append("no EMG baseline in this file (old version): relative EMG gate off")
        if not has_muscle:
            warn.append("no muscle model for these channels / sampling rate in this file: "
                        "muscle gate and beta correction off")
        if [float(v) for v in cal.beta_band] != list(self.proc.beta_band):
            warn.append(f"it was made with beta {cal.beta_band[0]:g}-{cal.beta_band[1]:g} Hz")
        self.note = ("WARNING: " + "; ".join(warn) + ". Press B to recalibrate.") if warn else ""
        self.mark(f"calibration/loaded/{path.name}")
        print("Calibration:", self.cal_source, self.note)
        return True

    def load_calibration_dialog(self):
        start = str(Path(self.a.out).resolve())
        fn, _ = QFileDialog.getOpenFileName(self, "Load calibration", start, "Calibration (*.json)")
        if fn and self.set_calibration(Path(fn)):
            self.live_ci_smooth.reset()
            if self.stage in ("cal_ready", "cal_failed", "cal_done"):
                self.stage = "ready"

    @property
    def difficulty(self) -> float:
        return tc.level_force(self.level)

    def change_level(self, delta: int):
        self.level = max(1, min(tc.N_LEVELS, self.level + delta))
        self.mark(f"level/{self.level}/difficulty={self.difficulty:.2f}")

    def start_round(self):
        self.round_no += 1
        self.round = tc.TugRound(self.round_no, self.difficulty, self.level, self.rng)
        self.hist.clear()
        self.stage = "play"
        self.mark(f"round/start/{self.round_no}/level={self.level}/difficulty={self.difficulty:.2f}")

    def end_round(self, quit_: bool = False):
        s = self.round.s
        frac_clean = s.n_clean / s.n_windows if s.n_windows else 0.0
        level_up = (not quit_ and s.winner == "player" and s.end_reason == "rope"
                    and frac_clean >= tc.MIN_CLEAN_TIME_FRAC and self.level < tc.N_LEVELS)
        row = self.round.result_row(level_up)
        if quit_:
            row.update(winner="quit", end_reason="quit")
        with open(self.rounds_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=tc.ROUND_FIELDS).writerow(row)
        self.mark(f"round/end/{s.number}/{row['winner']}/{row['end_reason']}/timer={s.t:.2f}s/"
                  f"wall={s.wall_t:.2f}s/{'valid' if row['valid'] else 'INVALID'}")
        self.last_result = row
        if level_up:
            self.level += 1
        self.round = None
        self.stage = "result"

    def quit(self):
        if self.stage == "play" and self.round is not None:
            self.end_round(quit_=True)
        self.mark("session/end")
        self.mark.close()
        self.raw_f.close()
        self.win_f.close()
        print(f"Saved session to {self.dir}")
        self.timer.stop()
        self.close()

    # ----------------------------------------------------------- keys
    def keyPressEvent(self, e):
        k = e.key()
        if k == Qt.Key.Key_Q:
            self.quit()
        elif self.stage == "intro":                # any other key skips the intro
            self.end_intro()
        elif k == Qt.Key.Key_M and self.a.sim:
            self.src.toggle()
            self.mark(f"sim/mode/{self.src.mode}")
        elif k == Qt.Key.Key_J and self.a.sim:
            self.src.inject_emg(2.0)
            self.mark("sim/emg_burst/2s")
        elif k == Qt.Key.Key_B and self.stage not in ("cal", "clench"):
            if self.stage == "play" and self.round is not None:
                self.end_round(quit_=True)
            self.stage = "cal_ready"
        elif k == Qt.Key.Key_L and self.stage not in ("cal", "clench", "clench_done", "play"):
            self.load_calibration_dialog()
        elif k in (Qt.Key.Key_Up, Qt.Key.Key_Plus, Qt.Key.Key_Equal) and self.stage in ("ready", "result", "cal_done"):
            self.change_level(+1)
        elif k in (Qt.Key.Key_Down, Qt.Key.Key_Minus) and self.stage in ("ready", "result", "cal_done"):
            self.change_level(-1)
        elif k == Qt.Key.Key_C and self.stage in ("ready", "result", "cal_done", "cal_failed"):
            self.after_check = "ready" if self.cal else "cal_ready"
            self.stage = "check"
        elif k == Qt.Key.Key_Space:
            if self.stage == "check":
                self.stage = "ready" if self.cal else "cal_ready"
            elif self.stage in ("cal_ready", "cal_failed"):
                self.start_calibration()
            elif self.stage == "clench_done":
                self.start_rest()
            elif self.stage in ("cal_done", "ready", "result"):
                self.start_round()

    # ----------------------------------------------------------- autoplay (tests only)
    def autoplay(self):
        now = time.monotonic()
        if now - self._auto_t < 2.5:
            return
        self._auto_t = now
        st = self.stage
        if st == "play" and self.round is not None and getattr(self, "_auto_j", 0) < self.round_no \
                and self.round.s.wall_t > 6:
            self._auto_j = self.round_no                # test the J burst once per round
            self.keyPressEvent(_Key(Qt.Key.Key_J))
        if st in ("intro", "check", "cal_ready", "clench_done", "cal_done", "ready", "result", "cal_failed"):
            if st == "result" and self.round_no >= self.a.max_rounds:
                self.quit()
                return
            if st in ("cal_ready", "clench_done"):
                self.src.mode = "rest"
            if st in ("cal_done", "ready", "result"):
                self.src.mode = "focus" if self.round_no % 3 != 2 else "rest"
            self.keyPressEvent(_Key(Qt.Key.Key_Space))

    # ----------------------------------------------------------- drawing
    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), BG)
        W, H = self.width(), self.height()
        st = self.stage
        if st == "intro":
            self.draw_intro(p, W, H)
        elif st == "check":
            self.draw_check(p, W, H)
        elif st == "cal_ready":
            self.title(p, W, f"CALIBRATION  {tc.CLENCH_S:.0f} + {self.a.cal_s:.0f} S", 0.1 * H, WARN)
            self.art.actor(p, self.art.you.get("sit"), YOU, W / 2, 0.80 * H, 2, self.clock())
            lines = [
                f"1. Face muscles ({tc.CLENCH_S:.0f} s): follow the screen. Part 1: clench your jaw 3 times.",
                "    Part 2: frown twice. Hold each one 5 s, relax in between. This teaches the game what",
                "    your muscles look like, so they can't pull the rope.",
                "2. Then the game stops and waits for you: press SPACE when you are ready for part 3.",
                f"3. Rest ({self.a.cal_s:.0f} s): sit comfortably, eyes open, gaze on the dot in the middle of the screen.",
                "    Relax your face and jaw. Don't do anything special: this is your REST baseline.",
                "    Try not to blink much or move.",
                "", "SPACE to start    ·    Q to quit"]
            for i, s in enumerate(lines):
                self.line(p, W, s, 0.20 * H + i * 30, 14, FG if i < len(lines) - 2 else MUTED)
            self.press(p, W, "PRESS SPACE", 0.84 * H)
        elif st == "clench":
            self.draw_clench(p, W, H)
        elif st == "clench_done":
            self.draw_clench_done(p, W, H)
        elif st == "cal":
            left = max(0.0, self.a.cal_s - (time.monotonic() - self.cal_t0))
            n_clean = sum(w.clean for w in self.cal_windows)
            # nothing moves on this screen on purpose: it is the rest baseline
            self.title(p, W, f"REST   {left:3.0f} S LEFT", 0.1 * H, YOU)
            self.line(p, W, f"clean windows so far: {n_clean} (need {tc.CAL_MIN_CLEAN})", 0.17 * H, 13,
                      YOU if n_clean >= tc.CAL_MIN_CLEAN else MUTED)
            p.setBrush(FG)
            p.setPen(Qt.PenStyle.NoPen)
            p.drawRect(QRectF(W / 2 - 8, H / 2 - 8, 16, 16))
            if self.a.sim:
                self.line(p, W, f"sim: {self.src.mode.upper()}  (M rest/focus, J EMG burst)", 0.9 * H, 11, WARN)
            if self.last_w is not None and not self.last_w.clean:
                self.line(p, W, ART_MSG[self.last_w.artifact], 0.62 * H, 16,
                          ART_COLOR[self.last_w.artifact], True)
        elif st == "cal_failed":
            self.title(p, W, "CALIBRATION FAILED", 0.15 * H, BAD)
            self.line(p, W, self.msg, 0.3 * H, 14)
            self.line(p, W, "SPACE to calibrate again    ·    C signal check    ·    Q quit", 0.45 * H, 16)
        elif st == "cal_done":
            c = self.cal
            self.title(p, W, "CALIBRATION SAVED", 0.12 * H, YOU)
            self.art.actor(p, self.art.you.get("wave"), YOU, W / 2, 0.97 * H, 2, self.clock())
            self.line(p, W, f"{c.n_clean} of {c.n_windows} windows were clean "
                      f"({c.n_emg_rejected} dropped by the EMG z-gate, {c.n_hf_rejected} by the muscle gate).  "
                      f"Rest ln(EMG power): mean {c.emg_mu:.2f}, sd {c.emg_sd:.2f}", 0.22 * H, 14)
            for i, (n, m, s) in enumerate(zip(("f1 = ln(beta/alpha)", "f2 = ln(beta/(alpha+theta))",
                                                "f3 = ln(beta/theta)"), c.mu, c.sigma)):
                self.line(p, W, f"{n}:   mean {m:+.3f}   sd {s:.3f}", 0.28 * H + i * 26, 14, MUTED)
            m = c.muscle_model
            if m is not None:
                self.line(p, W, f"Muscle meter {self.proc.hf.label}:   " + "   ".join(
                    f"ch {ch + 1}: k {k:.2f} (R² {r2:.2f})"
                    for ch, k, r2 in zip(self.channels, m.k, m.r2)), 0.41 * H, 14,
                    WARN if self.proc.hf.weak else MUSCLE_COLOR)
                why = [f"ch {ch + 1}: {n}" for ch, n in zip(self.channels, m.notes) if n]
                self.line(p, W, "   ·   ".join(why) if why else
                          "beta is corrected with k before it enters the index; the gate freezes the rope",
                          0.455 * H, 10, WARN if why else MUTED)
            self.line(p, W, "Now focus to pull. CI 0 = your rest, +1 = one SD more focused than rest.",
                      0.55 * H, 16)
            self.line(p, W, "SPACE start round 1    ·    B recalibrate    ·    C signal check    ·    Q quit",
                      0.65 * H, 15, MUTED)
        elif st in ("ready", "play", "result"):
            self.draw_arena(p, W, H)
        self.art.scanlines(p, QRectF(self.rect()))
        p.end()

    def draw_intro(self, p, W, H):
        """EE GAMES splash, timed to the intro sound: a flash on the wind peak, the letters pop in as
        they are said over a brain-wave trace that spikes with each word, then the slogan."""
        t = 0.0 if self.intro_t0 is None else time.monotonic() - self.intro_t0
        px = max(32, 8 * int(W * 0.06 / 8))                  # logo glyph size, a multiple of 8
        y_logo = 0.36 * H
        # brain-wave trace behind the logo: flat, with a burst at each spoken word
        words = (INTRO_HIT, INTRO_E1, INTRO_E2, INTRO_GAMES, INTRO_TAG1, INTRO_TAG2)
        amp = sum(math.exp(-((t - w) / 0.35) ** 2) if t >= w else 0.0 for w in words)
        amp += sum(0.25 for w in words if t >= w)            # it never quite goes flat again
        y0 = y_logo + px * 1.9
        step = 6
        p.setPen(Qt.PenStyle.NoPen)
        for i in range(int(W / step)):
            x = i * step
            v = (math.sin(x * 0.045 + t * 9) + 0.6 * math.sin(x * 0.13 - t * 13)
                 + 0.35 * math.sin(x * 0.31 + t * 21))
            y = y0 + amp * 14 * v
            fade = 1.0 - abs(x - W / 2) / (W / 2)            # strongest in the middle
            col = QColor(YOU)
            col.setAlpha(int(40 + 200 * fade * min(1.0, 0.3 + amp)))
            p.fillRect(QRectF(x, round(y), step - 2, 4), col)
        # the logo, one glyph at a time, each dropping in with a white flash when it is said
        logo = (("E", INTRO_E1, YOU), ("E", INTRO_E2, YOU), (" ", 0, FG),
                *((c, INTRO_GAMES + 0.04 * j, FG) for j, c in enumerate("GAMES")))   # one by one
        adv = [px * (0.5 if ch == " " else 1.0) for ch, _, _ in logo]   # a half-width space
        width = sum(adv)
        x0 = W / 2 - width / 2
        for i, (ch, at, col) in enumerate(logo):
            if ch == " " or t < at:
                continue
            age = t - at
            dy = -px * 0.5 * max(0.0, 1 - age / 0.12)          # drops in over 120 ms
            c = QColor("#ffffff") if age < 0.08 else col
            self.art.text(p, QRectF(x0 + sum(adv[:i]), y_logo + dy, px, px * 1.3), ch, px, c)
        if t >= INTRO_GAMES:                                  # underline grows under the logo
            k = min(1.0, (t - INTRO_GAMES) / 0.5)
            p.fillRect(QRectF(W / 2 - k * width / 2, y_logo + px * 1.25, k * width, 4), WARN)
        tag = "IT'S ALL..." if t < INTRO_TAG2 else "IT'S ALL... IN THE BRAIN"
        if t >= INTRO_TAG1:
            self.art.text(p, QRectF(0, 0.66 * H, W, 56), tag, 24, WARN)
        self.line(p, W, "any key to skip", 0.92 * H, 11, MUTED)
        # a white flash at the peak of the wind; then a fade to black at the end
        if INTRO_HIT <= t < INTRO_HIT + 0.35:
            a = 1 - (t - INTRO_HIT) / 0.35
            p.fillRect(QRectF(0, 0, W, H), QColor(255, 255, 255, int(200 * a)))
        if t >= INTRO_FADE:
            a = min(1.0, (t - INTRO_FADE) / (INTRO_S - INTRO_FADE))
            p.fillRect(QRectF(0, 0, W, H), QColor(0, 0, 0, int(255 * a)))

    def draw_clench(self, p, W, H):
        """Guided clench step: one big instruction per phase with its countdown, what comes next
        while relaxing, and a progress bar grouped into the jaw part and the frown part."""
        t = self.clench_n / self.src.fs
        phases = tc.CLENCH_PHASES
        labels = [lab for lab, _ in phases]
        i, label, left = tc.clench_phase_at(t)
        i_sw = labels.index("switch")
        head, sub, color = CLENCH_PROMPT[label]
        if label in tc.ACTIVE_PHASES:                        # "CLENCH YOUR JAW 2/3"
            head += f"  {labels[:i + 1].count(label)}/{labels.count(label)}"
        part = "PART 1: JAW" if i < i_sw else "PART 2: FROWN" if i > i_sw else "SWITCHING"
        self.title(p, W, f"FACE MUSCLES - {part}   {max(0.0, tc.CLENCH_S - t):2.0f} S LEFT", 0.1 * H, WARN, 16)
        if label == "switch":                                # make the change of task impossible to miss
            p.fillRect(QRectF(0, 0.30 * H, W, 0.36 * H), QColor(242, 198, 90, 38))
            p.fillRect(QRectF(0, 0.30 * H, W, 3), WARN)
            p.fillRect(QRectF(0, 0.66 * H - 3, W, 3), WARN)
        self.title(p, W, head, 0.36 * H, color, 32)
        self.line(p, W, sub, 0.47 * H, 16, FG)
        self.title(p, W, f"{math.ceil(left):d}", 0.54 * H, color, 32)
        if label in ("relax", "switch"):                     # what comes after this pause
            nxt = next((j for j in range(i + 1, len(phases)) if labels[j] != "relax"), None)
            if nxt is None:
                hint = "last one - almost done"
            else:
                lab = labels[nxt]
                hint = "next: " + CLENCH_NEXT[lab]
                if lab in tc.ACTIVE_PHASES:
                    hint += f" ({labels[:nxt + 1].count(lab)} of {labels.count(lab)})"
            self.line(p, W, hint, 0.62 * H, 15, MUTED)
        # progress: one block per phase, tall = contract, low = relax; the switch is a gold marker
        n = len(phases)
        bw = min(40.0, W * 0.8 / n)
        x0 = W / 2 - n * bw / 2
        for j, lab in enumerate(labels):
            hgt = {"relax": 10, "switch": 30}.get(lab, 22)
            col = CLENCH_PROMPT[lab][2] if j <= i else MUTED
            x = x0 + j * bw + 2
            w = bw - 4 if lab != "switch" else 6
            if lab == "switch":
                x += (bw - 4) / 2 - 3
            p.fillRect(QRectF(x, 0.74 * H - hgt, w, hgt), FG if j == i else col)
        for name, a, b in (("JAW", 0, i_sw), ("FROWN", i_sw + 1, n)):
            cx = x0 + (a + b) * bw / 2
            self.art.text(p, QRectF(cx - 100, 0.75 * H, 200, 12), name, 8,
                          WARN if (a <= i < b) else MUTED)
        self.line(p, W, "tall blocks: contract and hold   ·   low blocks: let go completely", 0.78 * H, 11, MUTED)
        if self.a.sim:
            self.line(p, W, "sim: the muscle bursts are injected automatically", 0.9 * H, 11, WARN)

    def draw_clench_done(self, p, W, H):
        """Stop between the clench step and the rest baseline: waits for SPACE."""
        self.title(p, W, "FACE MUSCLES DONE", 0.1 * H, YOU)
        fit = self.clench_fit
        if fit is not None:
            self.line(p, W, f"muscle model {self.proc.hf.label}:   " + "   ".join(
                f"ch {ch + 1}: k {k:.2f} (R² {r2:.2f})" for ch, k, r2 in zip(self.channels, fit["k"], fit["r2"])),
                0.2 * H, 13, MUTED)
            why = [f"ch {ch + 1}: {n}" for ch, n in zip(self.channels, fit["notes"]) if n]
            if why:
                self.line(p, W, "   ·   ".join(why) + "   (B to do it again)", 0.25 * H, 11, WARN)
        self.title(p, W, f"NEXT: REST  {self.a.cal_s:.0f} S", 0.36 * H, FG)
        for k, s in enumerate(["Sit comfortably, eyes open, gaze on the dot in the middle of the screen.",
                               "Relax your face and jaw. Don't do anything special.",
                               "Try not to blink much or move."]):
            self.line(p, W, s, 0.46 * H + k * 30, 15, FG)
        self.press(p, W, "PRESS SPACE WHEN READY", 0.62 * H)
        self.line(p, W, "B start the calibration over    ·    Q quit", 0.68 * H, 13, MUTED)
        self.art.actor(p, self.art.you.get("sit"), YOU, W / 2, 0.97 * H, 2, self.clock())

    def clock(self) -> float:
        """Seconds since the window opened (drives the sprite animations only)."""
        return time.monotonic() - self.t0

    def title(self, p, W, s, y, color=FG, px=24):
        """Screen title in the pixel font (ASCII only)."""
        self.art.text(p, QRectF(0, y, W, px * 2), s, px, color)

    def press(self, p, W, s, y, color=WARN):
        """Slowly blinking 'press a key' prompt (never shown during calibration or play)."""
        if int(self.clock() * 1.6) % 2 == 0:
            self.art.text(p, QRectF(0, y, W, 32), s, 16, color)

    def line(self, p, W, s, y, size=16, color=FG, bold=False):
        f = QFont()
        f.setPointSize(size)
        f.setBold(bold)
        p.setFont(f)
        p.setPen(color)
        p.drawText(QRectF(0, y, W, size * 2.4), Qt.AlignmentFlag.AlignHCenter, s)

    def draw_check(self, p, W, H):
        if self.a.sim:
            self.title(p, W, "SIGNAL CHECK - SIMULATED DATA (--sim)", 14, WARN, 16)
        else:
            self.title(p, W, "SIGNAL CHECK", 14, FG, 16)
        since = self.proc.seconds_since_data()
        if since is None or since > 1.0:
            s = (f"NO DATA from {self.src.name}" if since is None else
                 f"NO DATA for {since:.0f} s: is OpenBCI GUI still streaming, with LSL started?")
            self.line(p, W, s, 50, 14, BAD, True)
        else:
            rate = self.proc.measured_rate()
            ok = abs(rate - self.src.fs) < 0.15 * self.src.fs
            self.line(p, W, f"Receiving '{self.src.name}': {rate:.0f} samples/s (expected {self.src.fs:.0f})"
                      + ("" if ok else "  <- check the stream"), 50, 14, YOU if ok else WARN)
        n = self.src.n_channels
        buf = self.proc.buf
        top0, bottom = 90, H * 0.74
        lane = (bottom - top0) / n
        x0, x1 = W * 0.05, W * 0.95
        disp = None
        if len(buf) >= self.src.fs * 2:
            disp = self.proc.filtered(buf[-int(tc.FILTER_S * self.src.fs):])
        for c in range(n):
            top = top0 + c * lane
            used = c in self.channels
            self.art.panel(p, QRectF(x0, top + 4, x1 - x0, lane - 8), PANEL if used else tr.PANEL_OFF)
            mid = top + lane / 2
            scale = (lane / 2 - 6) / 100.0
            p.setPen(QPen(MUTED, 1, Qt.PenStyle.DotLine))
            for uv in (-50, 50):
                p.drawLine(QPointF(x0, mid - uv * scale), QPointF(x1, mid - uv * scale))
            status, color = "no data", MUTED
            if disp is not None:
                y = disp[:, c]
                xs = np.linspace(x0, x1, len(y))
                step = max(1, len(y) // 1200)
                pts = [QPointF(float(a), float(mid - np.clip(b, -100, 100) * scale))
                       for a, b in zip(xs[::step], y[::step])]
                p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                p.setPen(QPen(YOU if used else MUTED, 1.3))
                p.drawPolyline(pts)
                p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
                status, color = channel_status(y, buf[-len(y):, c], self.src.fs)
            f = QFont()
            f.setPointSize(12)
            f.setBold(True)
            p.setFont(f)
            p.setPen(FG if used else MUTED)
            p.drawText(QRectF(x0 + 10, top + 10, 400, 20), Qt.AlignmentFlag.AlignLeft,
                       f"Channel {c + 1}" + ("  (used by the game)" if used else ""))
            p.setPen(color if used else MUTED)
            f.setBold(False)
            p.setFont(f)
            p.drawText(QRectF(x0 + 10, top + lane - 32, x1 - x0 - 20, 20), Qt.AlignmentFlag.AlignLeft, status)
        w = self.last_w
        if w is not None:
            art = w.artifact or "clean"
            txt = (f"Game window (ch {self.a.channels[0]} & {self.a.channels[1]}):  {art}   ·   "
                   f"ptp {w.ptp:.0f} uV   ·   clean segments {w.n_clean_segments}/5   ·   "
                   f"EMG ratio {_f(w.emg_ratio, 2) or '-'}")
            if w.clean:
                txt += f"   ·   theta {w.theta:.1f}  alpha {w.alpha:.1f}  beta {w.beta:.1f} uV²"
            if not math.isnan(w.z_emg):
                txt += f"   ·   z_EMG {w.z_emg:+.1f}"
            if not math.isnan(w.muscle):
                txt += f"   ·   muscle {w.muscle:.2f}"
            if self.cal is not None and w.clean:
                txt += f"   ·   CI {self.live_ci_smooth.value:+.2f}"
            self.line(p, W, txt, H * 0.76, 12, YOU if w.clean else ART_COLOR.get(w.artifact, WARN))
        self.line(p, W, "Dotted lines = ±50 uV, last 5 s, filtered 1-45 Hz + 50 Hz notch."
                  f"   Muscle meter: raw signal, {self.proc.hf.label}.", H * 0.81, 11, MUTED)
        self.line(p, W, "Test: blink 3 times (big bumps -> BLINK), clench your jaw (fuzz -> EMG), then relax (clean).",
                  H * 0.85, 13)
        if self.cal is not None:
            self.line(p, W, "Calibration: " + self.cal_source + "   ·   B recalibrate   ·   L load another",
                      H * 0.95, 11, WARN if self.note else MUTED)
            if self.note:
                self.line(p, W, self.note, H * 0.97, 10, WARN)
        else:
            self.line(p, W, "No saved calibration yet   ·   L load one from a file", H * 0.95, 11, MUTED)
        nxt = "play" if self.cal else "go to calibration"
        self.line(p, W, f"SPACE to {nxt}    ·    Q to quit" +
                  ("    ·    sim: M rest/focus, J EMG burst" if self.a.sim else ""),
                  H * 0.91, 15)

    def draw_arena(self, p, W, H):
        rs = self.round.s if self.round else None
        art, t = self.art, self.clock()
        AL, AR = Qt.AlignmentFlag.AlignLeft, Qt.AlignmentFlag.AlignRight
        left = tc.ROUND_S - rs.t if rs else tc.ROUND_S
        shown_round = self.round_no if rs else self.round_no + 1
        playing = self.stage == "play"
        paused = playing and self.last_w is not None and not self.last_w.clean
        pf = rs.player_force if rs else 0.0
        cf = rs.computer_force if rs else self.difficulty
        winner = self.last_result["winner"] if self.stage == "result" and self.last_result else ""

        # ---- scene: forest, the two pullers and the rope. +1 = your side (right).
        # The whole line-up slides with the rope; the loser ends up on the centre line.
        s = max(1, int((H * 0.42 - HUD_H) / (154 - tr.FOREST_CROP)))      # sprite pixel size
        scene_bot = HUD_H + (154 - tr.FOREST_CROP) * s
        ground = art.forest_band(p, 0, HUD_H, W, s)
        reach = W * 0.21
        if rs:
            self._rope_shown = rs.rope
        elif self.stage != "result":
            self._rope_shown = 0.0          # result screen keeps the final position of the round
        cx = W / 2 + getattr(self, "_rope_shown", 0.0) * reach
        p.fillRect(QRectF(W / 2 - s, ground, 2 * s, scene_bot - ground), FG)
        for i in range(8):
            p.fillRect(QRectF(W / 2 - s / 2, ground - (6 * i + 5) * s, s, 3 * s), QColor(245, 233, 184, 110))
        # poses: whoever pulls less is being dragged (the rope moves with player - computer force);
        # a small dead band keeps both pulling when the forces are close, so nothing flickers
        if winner == "player":
            pose_you, pose_cpu = "win", "lose"
        elif winner == "computer":
            pose_you, pose_cpu = "down", "win"
        elif playing:
            pose_you = "drag" if cf - pf > POSE_DEADBAND else "pull"
            pose_cpu = "drag" if pf - cf > POSE_DEADBAND else "pull"
        else:
            pose_you = pose_cpu = "idle"
        spr_you, spr_cpu = art.you.get(pose_you), art.cpu.get(pose_cpu)
        step = playing and not paused                           # frozen during artifacts, like the rope
        if step:
            self._anim_t = t                                    # animation clock, stops while paused
        ta = getattr(self, "_anim_t", 0.0)
        dy_you = -s if step and int(t * 4) % 2 else 0
        dy_cpu = -s if step and int(t * 4 + 1) % 2 else 0
        x_cpu, x_you = cx - reach, cx + reach
        if winner:                                              # round over: the rope lies on the ground
            art.rope(p, QPointF(x_cpu, ground - 3 * s), QPointF(x_you, ground - 3 * s), s, cx)
        # every pose faces right; the player stands on the right, so it is drawn mirrored
        art.actor(p, spr_cpu, CPU, x_cpu, ground, s, ta, dy=dy_cpu)
        art.actor(p, spr_you, YOU, x_you, ground, s, ta, mirror=True, dy=dy_you)
        if not winner:
            art.rope(p, art.hand(spr_cpu, x_cpu, ground, s, ta, dy=dy_cpu),
                     art.hand(spr_you, x_you, ground, s, ta, mirror=True, dy=dy_you), s, cx)

        # ---- HUD: portraits, force bars (-3..+3, zero in the middle), round timer
        p.fillRect(QRectF(0, 0, W, HUD_H), tr.INK)
        p.fillRect(QRectF(0, HUD_H - 2, W, 2), tr.EDGE_HI)
        bw = W * 0.30
        art.portrait(p, 8, 4, art.face_cpu, CPU)
        art.text(p, QRectF(72, 8, bw, 20), "CPU", 16, CPU, AL)
        art.text(p, QRectF(72, 8, bw, 20), f"{cf:+.2f}", 16, FG, AR)
        art.force_bar(p, QRectF(72, 34, bw, 20), cf / tc.FORCE_CLIP, CPU, grow_left=True)
        art.portrait(p, W - 62, 4, art.face_you, YOU, mirror=True)
        art.text(p, QRectF(W - 72 - bw, 8, bw, 20), "YOU", 16, YOU, AR)
        art.text(p, QRectF(W - 72 - bw, 8, bw, 20), f"{pf:+.2f}", 16, FG, AL)
        art.force_bar(p, QRectF(W - 72 - bw, 34, bw, 20), pf / tc.FORCE_CLIP, YOU, grow_left=False)
        art.text(p, QRectF(0, 8, W, 28), f"{left:.1f}", 24, WARN if paused else FG)
        art.text(p, QRectF(0, 42, W, 12), "TIMER PAUSED" if paused else
                 f"ROUND {shown_round}  LV {self.level}/{tc.N_LEVELS}", 8, WARN if paused else MUTED)

        info = f"level {self.level}: computer force {self.difficulty:+.2f}"
        if self.stage in ("ready", "result"):
            info += "   (Up / Down to change)"
        if self.a.sim:
            info += f"   ·   sim: {self.src.mode.upper()}   (M rest/focus, J EMG burst)"
        elif self.note:
            info += "   ·   " + self.note
        p.fillRect(QRectF(0, scene_bot, W, 24), tr.INK)
        self.line(p, W, info, scene_bot + 3, 10, WARN if self.a.sim or self.note else MUTED)
        # muscle meter (0-1) on the left of the strip; purple above MUSCLE_WARN
        muscle = self.last_w.muscle if self.last_w is not None else float("nan")
        tense = math.isfinite(muscle) and muscle > tc.MUSCLE_WARN
        if math.isfinite(muscle):
            f = QFont()
            f.setPointSize(9)
            p.setFont(f)
            p.setPen(MUSCLE_COLOR if tense else MUTED)
            p.drawText(QRectF(10, scene_bot + 4, 60, 16), AL, "face")
            p.fillRect(QRectF(46, scene_bot + 8, 90, 8), PANEL)
            p.fillRect(QRectF(46, scene_bot + 8, 90 * muscle, 8), MUSCLE_COLOR if tense else YOU)
            p.fillRect(QRectF(46 + 90 * tc.MUSCLE_WARN, scene_bot + 6, 1, 12), MUTED)

        # ---- banners inside the scene
        w = self.last_w
        banner_y = HUD_H + 12
        if paused:
            msg = ART_MSG[w.artifact].upper()
            p.fillRect(QRectF(W / 2 - len(msg) * 8 - 16, banner_y - 8, len(msg) * 16 + 32, 32), QColor(2, 3, 10, 200))
            art.text(p, QRectF(0, banner_y, W, 20), msg, 16, ART_COLOR[w.artifact])
        elif playing and tense:
            # not gated yet, but the muscle meter is rising: tell the player before the rope freezes
            msg = "RELAX YOUR FACE"
            p.fillRect(QRectF(W / 2 - len(msg) * 6 - 12, banner_y - 6, len(msg) * 12 + 24, 26), QColor(2, 3, 10, 200))
            art.text(p, QRectF(0, banner_y, W, 16), msg, 12, MUSCLE_COLOR)
        elif playing and rs.wall_t < 1.2:
            art.text(p, QRectF(0, banner_y, W, 40), "PULL!", 32, WARN)
        elif self.stage == "ready":
            art.text(p, QRectF(0, banner_y, W, 40), "READY?", 32, FG)
            self.press(p, W, "PRESS SPACE", banner_y + 48)
        elif winner:
            who = {"player": "YOU WIN!", "computer": "CPU WINS", "draw": "DRAW", "quit": "STOPPED"}[winner]
            art.text(p, QRectF(0, banner_y, W, 40), who, 32,
                     {"player": YOU, "computer": CPU}.get(winner, FG))
            if self.last_result["level_up"] and int(t * 3) % 2 == 0:
                art.text(p, QRectF(W * 0.5, banner_y + 48, W * 0.5, 20), "LEVEL UP!", 16, WARN)   # over your side

        # CI_smooth plot, last 30 s
        hist = list(self.hist)
        n = self.hist.maxlen
        self.plot(p, QRectF(W * 0.08, H * 0.485, W * 0.84, H * 0.195), hist, n,
                  [(1, CPU, 2, Qt.PenStyle.DashLine), (0, YOU, 2.5, Qt.PenStyle.SolidLine)],
                  ticks=(-2, -1, 0, 1, 2))
        f = QFont()
        f.setPointSize(10)
        p.setFont(f)
        p.setPen(MUTED)
        p.drawText(QRectF(0, H * 0.68 + 4, W, 18), Qt.AlignmentFlag.AlignHCenter,
                   "green: your CI (smoothed) = 0.45·z1 + 0.35·z2 + 0.20·z3   ·   red dashed: computer force   ·   "
                   "ticks: yellow blink, purple EMG, red flat   ·   last 30 s")

        # bottom left: the three weighted components (same smoothing as the green line)
        gap = W * 0.06
        cw = (W * 0.84 - gap) / 2
        cy0, ch = H * 0.745, H * 0.125
        self.plot(p, QRectF(W * 0.08, cy0, cw, ch), hist, n,
                  [(3 + i, col, 2, Qt.PenStyle.SolidLine) for i, (_, col) in enumerate(COMPONENTS)],
                  ticks=(-2, 0, 2), tick_h=6)
        cur = hist[-1][3:6] if hist else (0.0, 0.0, 0.0)
        self.legend(p, W * 0.08, cy0 - 21, cw,
                    [(f"{name} ×{wt:.2f} {z * wt:+.2f}", col)
                     for (name, col), wt, z in zip(COMPONENTS, tc.WEIGHTS, cur)])

        # bottom right: theta, alpha, beta band power (ln µV², per window, clean windows only)
        bx = W * 0.08 + cw + gap
        vals = [v for h in hist for v in h[6:9] if math.isfinite(v)]
        if vals:
            lo, hi = math.floor(min(vals) - 0.25), math.ceil(max(vals) + 0.25)
        else:
            lo, hi = 0.0, 4.0
        mid = (lo + hi) / 2
        self.plot(p, QRectF(bx, cy0, cw, ch), hist, n,
                  [(6 + i, col, 2, Qt.PenStyle.SolidLine) for i, (_, col) in enumerate(BANDS)],
                  ticks=(lo, mid, hi), tick_h=6, lo=lo, hi=hi, zero_line=False,
                  label=lambda v: f"{math.exp(v):.3g}")
        last = next((h[6:9] for h in reversed(hist) if math.isfinite(h[7])), None)
        self.legend(p, bx, cy0 - 21, cw,
                    [(f"{name}: {math.exp(v):.1f} µV²" if last else name, col)
                     for (name, col), v in zip(
                         (*BANDS[:2], (f"β beta {self.a.beta_band}", BANDS[2][1])), last or (0, 0, 0))])
        f.setPointSize(9)
        f.setBold(False)
        p.setFont(f)
        p.setPen(MUTED)
        p.drawText(QRectF(W * 0.08, cy0 + ch + 2, cw, 16), Qt.AlignmentFlag.AlignHCenter,
                   "components z (smoothed, as the green line); legend = weighted contribution")
        p.drawText(QRectF(bx, cy0 + ch + 2, cw, 16), Qt.AlignmentFlag.AlignHCenter,
                   "band power, log scale (µV², 3 s window); gaps = artifact")

        # messages
        if self.stage == "ready":
            if getattr(self, "cal_source", ""):
                self.line(p, W, "Calibration: " + self.cal_source, H * 0.95, 10, MUTED)
            self.line(p, W, "Focus to pull the rope to your side.   SPACE start   ·   B recalibrate   ·   "
                      "L load calibration   ·   C signal check   ·   Q quit", H * 0.9, 14)
        elif self.stage == "result" and self.last_result:
            r = self.last_result
            who = {"player": "You won!", "computer": "The computer won.", "draw": "Draw.",
                   "quit": "Stopped."}[r["winner"]]
            how = {"rope": "rope pulled all the way", "time": "time up", "quit": "stopped"}[r["end_reason"]]
            extra = "   Level up!" if r["level_up"] else ""
            if not r["valid"]:
                extra += f"   INVALID round: under {tc.MIN_CLEAN_TIME_FRAC:.0%} clean"
            mci = f"{r['mean_CI']:+.2f}" if r["mean_CI"] != "" else "-"
            self.line(p, W, f"{who}  ({how}, {r['duration_s']:.0f} s, mean CI {mci}, "
                      f"{r['pct_clean_windows']}% clean){extra}", H * 0.445, 13,
                      YOU if r["winner"] == "player" else CPU, True)
            self.line(p, W, "SPACE next round   ·   B recalibrate   ·   C signal check   ·   Q quit", H * 0.9, 14)
        elif self.stage == "play":
            self.line(p, W, "Focus!   ·   Q quit   ·   B recalibrate", H * 0.9, 13, MUTED)

    def plot(self, p, rect: QRectF, hist, n, series, ticks=(-2, -1, 0, 1, 2), tick_h=10,
             lo=-3.0, hi=3.0, zero_line=True, label=None):
        """Time plot of hist columns (y range lo..hi) with artifact ticks at the bottom.
        Non-finite values leave a gap in the line."""
        px0, px1, py0, py1 = rect.left(), rect.right(), rect.top(), rect.bottom()
        self.art.panel(p, rect)

        def ymap(v):
            return py1 - (min(hi, max(lo, v)) - lo) / (hi - lo) * (py1 - py0)
        f = QFont()
        f.setPointSize(9)
        p.setFont(f)
        for v in ticks:
            solid = zero_line and v == 0
            p.setPen(QPen(MUTED, 1, Qt.PenStyle.SolidLine if solid else Qt.PenStyle.DotLine))
            p.drawLine(QPointF(px0, ymap(v)), QPointF(px1, ymap(v)))
            p.setPen(MUTED)
            lab = label(v) if label else f"{v:+.0f}"
            p.drawText(QRectF(px0 - 36, ymap(v) - 8, 32, 16), Qt.AlignmentFlag.AlignRight, lab)
        if not hist:
            return
        xs = [px1 - (len(hist) - 1 - i) * (px1 - px0) / (n - 1) for i in range(len(hist))]
        for x, h in zip(xs, hist):
            if h[2]:
                p.setPen(QPen(ART_COLOR[h[2]], 3))
                p.drawLine(QPointF(x, py1 - tick_h), QPointF(x, py1))
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)      # data lines stay smooth
        for col_i, color, width, style in series:
            p.setPen(QPen(color, width, style))
            seg = []
            for x, h in zip(xs + [None], hist + [None]):
                if h is not None and math.isfinite(h[col_i]):
                    seg.append(QPointF(x, ymap(h[col_i])))
                    continue
                if len(seg) > 1:
                    p.drawPolyline(seg)
                seg = []
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)

    def legend(self, p, x, y, w, items):
        """Coloured labels in one row (bold, left to right)."""
        f = QFont()
        f.setPointSize(9)
        f.setBold(True)
        p.setFont(f)
        cell = w / len(items)
        for i, (text, col) in enumerate(items):
            p.setPen(col)
            p.drawText(QRectF(x + i * cell, y, cell, 18), Qt.AlignmentFlag.AlignLeft, text)

def channel_status(filt: np.ndarray, raw: np.ndarray, fs: float) -> tuple[str, QColor]:
    """Plain-language quality verdict for one channel on the signal-check screen."""
    ptp = float(np.ptp(filt))
    rms = float(np.sqrt(np.mean(filt ** 2)))
    r = raw - raw.mean()
    spec = np.abs(np.fft.rfft(r * np.hanning(len(r)))) ** 2
    fr = np.fft.rfftfreq(len(r), 1 / fs)
    mains = spec[(fr > 48) & (fr < 52)].sum() / (spec[(fr > 1) & (fr < 45)].sum() + 1e-12)
    detail = f"   (RMS {rms:.1f} uV, ptp {ptp:.0f} uV)"
    if ptp < tc.PTP_FLAT_UV:
        return "FLAT: channel off in OpenBCI GUI or electrode not connected" + detail, BAD
    if rms > 60:
        return "VERY NOISY: press the electrode, add gel, keep cables still" + detail, WARN
    if mains > 1.0:
        return "STRONG 50 Hz HUM: poor contact or loose REF/GND (unplug the laptop charger)" + detail, WARN
    return "OK" + detail, YOU


def load_sound(name: str, parent):
    """A QSoundEffect for a WAV in assets/, or None if the file or Qt Multimedia is missing
    (the game then runs silent)."""
    path = tr.ASSETS / name
    if not path.exists():
        return None
    try:
        from PyQt6.QtMultimedia import QSoundEffect
    except ImportError:
        return None
    s = QSoundEffect(parent)
    s.setSource(QUrl.fromLocalFile(str(path)))
    s.setVolume(0.9)
    return s


def _f(v, nd=5):
    return "" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{nd}f}"


class _Key:
    def __init__(self, k):
        self._k = k

    def key(self):
        return self._k


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--channels", type=int, nargs=2, default=[c + 1 for c in tc.DEFAULT_CHANNELS],
                    metavar=("CH_A", "CH_B"), help="Ganglion channels to use, 1-based (default: 2 4)")
    ap.add_argument("--emg-channels", type=int, nargs="*", default=[], metavar="CH",
                    help="extra channels (1-based) used only for the muscle gate, e.g. electrodes near "
                         "the jaw or behind the ears (default: none)")
    ap.add_argument("--beta-band", choices=list(tc.BETA_BANDS), default="13-25",
                    help="beta band in Hz (default 13-25; 13-20 stays further away from muscle activity)")
    ap.add_argument("--stream", default=None, help="LSL stream name (part of it is OK); default: first EEG stream")
    ap.add_argument("--calibration", default=None, help="load a saved calibration JSON instead of recalibrating")
    ap.add_argument("--start-level", type=int, default=1,
                    help=f"level to start at, 1-{tc.N_LEVELS} (default 1; Up/Down changes it between rounds)")
    ap.add_argument("--fresh", action="store_true",
                    help="don't auto-load the last calibration (sessions/calibration_latest.json)")
    ap.add_argument("--cal-s", type=float, default=tc.CAL_S, help=argparse.SUPPRESS)
    ap.add_argument("--out", default="sessions", help="folder for logs (default ./sessions)")
    ap.add_argument("--sim", action="store_true", help="simulated 4-channel EEG; M toggles rest/focus")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--no-lsl", action="store_true", help="don't publish the LSL marker stream")
    ap.add_argument("--no-intro", action="store_true", help="skip the EE GAMES intro (logo + sound)")
    ap.add_argument("--autoplay", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--max-rounds", type=int, default=6, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    app = QApplication(sys.argv[:1])
    g = Game(a)
    g.show()
    return app, g


if __name__ == "__main__":
    _app, _g = main()
    sys.exit(_app.exec())
