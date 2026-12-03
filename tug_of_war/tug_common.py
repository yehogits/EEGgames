"""Shared, GUI-free code for the EEG Tug-of-War game (v2, implements Yeho's spec exactly).

Pipeline, once every 0.25 s (4 Hz):
    raw 7 s buffer -> last 5 s of the 2 forehead channels -> remove mean
    -> zero-phase 4th-order Butterworth 1-45 Hz + 50 Hz notch (Q=30) (sosfiltfilt)
    -> last 3 s = analysis window -> five 1-s segments, 50 % overlap
    -> per segment: ptp = max over the 2 channels of (max - min);
       discard if ptp > 150 uV (blink/movement) or ptp < 0.5 uV (flat)
    -> PSD per clean segment (Hann, rfft, density scaling), mean of the 2 channels,
       then mean over clean segments (Welch-style)
    -> band powers by trapezoidal integration:
       theta 4-8, alpha 8-13, beta 13-25, EMG 30-45, total 1-45 Hz
    -> artifact if FLAT (largest ptp < 0.5 uV), BLINK (< 2 clean segments) or EMG (EMG/total > 0.35)
    -> f1 = ln(beta/alpha), f2 = ln(beta/(alpha+theta)), f3 = ln(beta/theta)
    -> z_i = (f_i - mu_i)/sigma_i from a 90 s rest baseline
    -> CI = 0.45 z1 + 0.35 z2 + 0.20 z3 ; EMA tau = 2 s on clean windows only
Game: player force = clip(CI_smooth, -3, 3); computer force = difficulty + OU wobble
(tau 4 s, sd ~0.15); rope += 0.07 * (player - computer) * dt; frozen during artifacts.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field

import numpy as np
from scipy import signal

# ---------------------------------------------------------------- spec constants (do not tune)
UPDATE_S = 0.25          # one analysis window every 0.25 s (4 Hz)
BUFFER_S = 7.0           # raw buffer length
FILTER_S = 5.0           # seconds filtered with sosfiltfilt
WINDOW_S = 3.0           # analysis window
SEG_S = 1.0              # segment length
SEG_OVERLAP = 0.5        # 50 % overlap -> 5 segments in 3 s
BANDPASS = (1.0, 45.0)
BP_ORDER = 4
NOTCH_HZ = 50.0
NOTCH_Q = 30.0
PTP_BLINK_UV = 150.0
PTP_FLAT_UV = 0.5
MIN_CLEAN_SEGMENTS = 2
EMG_RATIO_MAX = 0.35      # hard limit, always applied
EMG_Z_MAX = 2.5           # baseline-relative gate: z of ln(EMG 30-45 Hz power) vs REST calibration
MIN_CLEAN_TIME_FRAC = 0.60  # a round is valid only if >= 60 % of its windows were clean
THETA = (4.0, 8.0)
ALPHA = (8.0, 13.0)
BETA = (13.0, 25.0)
EMG = (30.0, 45.0)
TOTAL = (1.0, 45.0)
WEIGHTS = (0.45, 0.35, 0.20)
SIGMA_MIN = 0.001
CAL_S = 90.0
CAL_MIN_CLEAN = 60
EMA_TAU = 2.0
FORCE_CLIP = 3.0
ROPE_GAIN = 0.07
ROUND_S = 60.0
OU_TAU = 4.0
OU_SD = 0.15
# Levels: only the computer's force changes. Your force is clipped to +-FORCE_CLIP (3), so
# level 1 (computer -3.5) can't be lost and level 10 (computer +3.5) can't be won; the levels
# in between are evenly spaced (step 7/9 = 0.78).
N_LEVELS = 10
LEVEL1_FORCE = -3.5
LEVEL10_FORCE = 3.5


def level_force(level: int) -> float:
    """Computer force (mean, before the OU wobble) at level 1..N_LEVELS."""
    level = max(1, min(N_LEVELS, int(level)))
    return LEVEL1_FORCE + (level - 1) * (LEVEL10_FORCE - LEVEL1_FORCE) / (N_LEVELS - 1)


DEFAULT_CHANNELS = (1, 3)   # 0-based indices = Ganglion channels 2 and 4

MARKER_STREAM = "TugOfWar_Markers"

WINDOW_FIELDS = ["time", "stage", "round", "theta", "alpha", "beta", "emg_ratio", "ptp",
                 "n_clean_segments", "artifact", "f1", "f2", "f3", "CI", "CI_smooth",
                 "player_force", "computer_force", "rope", "ln_emg", "z_emg", "round_timer",
                 "z1", "z2", "z3", "z1_smooth", "z2_smooth", "z3_smooth"]
ROUND_FIELDS = ["round", "winner", "end_reason", "duration_s", "mean_CI", "mean_CI_smooth",
                "pct_clean_windows", "difficulty", "level", "level_up", "wall_duration_s", "valid"]

_trapz = getattr(np, "trapezoid", None) or np.trapz


# ---------------------------------------------------------------- sources
class LSLSource:
    """All channels of an LSL EEG stream (OpenBCI GUI 'obci_eeg1', TimeSeriesRaw)."""

    def __init__(self, name: str | None = None, timeout: float = 10.0):
        from pylsl import StreamInlet, resolve_byprop, resolve_streams

        infos = []
        if name:
            infos = [i for i in resolve_streams(wait_time=2.0) if name.lower() in i.name().lower()]
        if not infos:
            infos = resolve_byprop("type", "EEG", timeout=timeout)
        if not infos:
            raise RuntimeError(
                "No LSL EEG stream found. In OpenBCI GUI open the Networking widget, choose LSL, "
                "Data Type TimeSeriesRaw, and press Start LSL Stream.")
        info = infos[0]
        self.name = info.name()
        self.fs = float(info.nominal_srate()) or 200.0
        self.n_channels = int(info.channel_count())
        from pylsl import proc_clocksync, proc_dejitter
        # clocksync + dejitter: sample timestamps are converted to this computer's LSL clock,
        # the same clock used for the event markers (pylsl.local_clock())
        self.inlet = StreamInlet(info, max_buflen=10, recover=True,
                                 processing_flags=proc_clocksync | proc_dejitter)
        self.channel_labels = _channel_labels(info, self.n_channels)

    def pull(self) -> tuple[np.ndarray, np.ndarray]:
        data, ts = self.inlet.pull_chunk(timeout=0.0, max_samples=4096)
        if not ts:
            return np.empty((0, self.n_channels)), np.empty(0)
        return np.asarray(data, dtype=float), np.asarray(ts, dtype=float)


def _channel_labels(info, n):
    labels = []
    try:
        ch = info.desc().child("channels").child("channel")
        while not ch.empty() and len(labels) < n:
            labels.append(ch.child_value("label") or "")
            ch = ch.next_sibling()
    except Exception:
        pass
    return [lab or f"ch{i + 1}" for i, lab in enumerate(labels + [""] * (n - len(labels)))]


def now_lsl() -> float:
    """The clock used for raw-sample timestamps and event markers."""
    try:
        from pylsl import local_clock
        return local_clock()
    except Exception:
        return time.monotonic()


class SimSource:
    """--sim: 4 channels at 200 Hz, 1/f noise + theta + alpha + beta + random blinks.

    mode 'rest' or 'focus' (M toggles in the game). Focus: alpha drops, beta rises.
    Samples are produced in real time.
    """

    def __init__(self, fs: float = 200.0, n_channels: int = 4, seed: int | None = None,
                 realtime: bool = True):
        self.fs, self.n_channels, self.name = fs, n_channels, "SimEEG (--sim)"
        self.rng = np.random.default_rng(seed)
        self.mode = "rest"
        self.realtime = realtime
        self._t0 = time.monotonic()
        self._n = 0
        self._ph = self.rng.uniform(0, 2 * np.pi, (3, n_channels))
        self._blink_left = 0
        self._blink_len = int(0.3 * fs)
        # 1/f noise via a bank of AR(1) processes with log-spaced time constants
        self._ar = np.array([0.999, 0.99, 0.95, 0.8, 0.5])
        self._ar_state = np.zeros((len(self._ar), n_channels))
        self._ar_gain = np.sqrt(1 - self._ar ** 2) * np.array([3.0, 2.5, 2.0, 1.5, 1.0])
        self._amp = np.array([3.0, 6.0, 1.5])   # theta, alpha, beta amplitudes (uV), follow target
        self._emg = np.zeros((0, n_channels))   # pending EMG burst samples (J key)
        self.channel_labels = [f"ch{i + 1}" for i in range(n_channels)]
        self._t_start = now_lsl()

    def toggle(self):
        self.mode = "focus" if self.mode == "rest" else "rest"

    def inject_emg(self, seconds: float = 2.0, rms_uv: float = 10.0):
        """J key: 2-s broadband muscle burst, white noise band-passed to 20-60 Hz, on all channels."""
        n = int(seconds * self.fs)
        sos = signal.butter(4, [20.0, 60.0], btype="band", fs=self.fs, output="sos")
        b = signal.sosfiltfilt(sos, self.rng.normal(0, 1, (n + 400, self.n_channels)), axis=0)[200:-200]
        b *= rms_uv / b.std(axis=0)
        b *= np.hanning(n)[:, None] ** 0.25          # soft on/off ramps
        self._emg = b

    def generate(self, n: int) -> np.ndarray:
        out = np.empty((n, self.n_channels))
        dt = 1.0 / self.fs
        freqs = np.array([6.0, 10.0, 18.0])
        target = np.array([3.0, 6.0, 1.5]) if self.mode == "rest" else np.array([3.0, 5.3, 1.75])
        for i in range(n):
            self._amp += (target - self._amp) * (dt / 1.5)          # ~1.5 s transition
            self._ph += 2 * np.pi * freqs[:, None] * dt + self.rng.normal(0, 0.03, self._ph.shape)
            self._ar_state = self._ar[:, None] * self._ar_state + \
                self._ar_gain[:, None] * self.rng.normal(0, 1, self._ar_state.shape)
            x = self._ar_state.sum(0) + (self._amp[:, None] * np.sin(self._ph)).sum(0)
            if self._blink_left <= 0 and self.rng.random() < 15 / 60 / self.fs:   # ~15 blinks/min
                self._blink_left = self._blink_len
            if self._blink_left > 0:
                k = self._blink_len - self._blink_left
                x = x + 180.0 * np.sin(np.pi * k / self._blink_len)
                self._blink_left -= 1
            if len(self._emg):
                x = x + self._emg[0]
                self._emg = self._emg[1:]
            out[i] = x
        return out

    def pull(self) -> tuple[np.ndarray, np.ndarray]:
        if not self.realtime:
            return np.empty((0, self.n_channels)), np.empty(0)
        due = int((time.monotonic() - self._t0) * self.fs) - self._n
        if due <= 0:
            return np.empty((0, self.n_channels)), np.empty(0)
        ts = self._t_start + (self._n + np.arange(due)) / self.fs
        self._n += due
        return self.generate(due), ts


# ---------------------------------------------------------------- processing
@dataclass
class WindowResult:
    time: float
    theta: float = float("nan")
    alpha: float = float("nan")
    beta: float = float("nan")
    emg_ratio: float = float("nan")
    ln_emg: float = float("nan")           # ln(EMG 30-45 Hz band power)
    z_emg: float = float("nan")            # vs REST calibration (NaN until calibrated)
    ptp: float = float("nan")              # largest ptp over the window (both channels)
    n_clean_segments: int = 0
    artifact: str = ""                     # "", FLAT, BLINK, EMG
    f1: float = float("nan")
    f2: float = float("nan")
    f3: float = float("nan")

    @property
    def clean(self) -> bool:
        return self.artifact == ""


class Processor:
    """Implements the spec's preprocessing + spectrum. push() raw samples, get WindowResults."""

    def __init__(self, fs: float, channels=DEFAULT_CHANNELS, n_channels: int = 4):
        self.fs = float(fs)
        self.channels = list(channels)
        self.n_channels = n_channels
        self.buf_n = int(round(BUFFER_S * self.fs))
        self.filt_n = int(round(FILTER_S * self.fs))
        self.win_n = int(round(WINDOW_S * self.fs))
        self.seg_n = int(round(SEG_S * self.fs))
        self.hop_n = int(round(SEG_S * (1 - SEG_OVERLAP) * self.fs))
        self.step_n = int(round(UPDATE_S * self.fs))
        self.buf = np.zeros((0, n_channels))
        self.total_samples = 0
        self.since_step = 0
        nyq = self.fs / 2
        bp = signal.butter(BP_ORDER, [BANDPASS[0] / nyq, min(BANDPASS[1], 0.95 * nyq) / nyq],
                           btype="band", output="sos")
        if NOTCH_HZ < nyq:
            b, a = signal.iirnotch(NOTCH_HZ, NOTCH_Q, self.fs)
            self.sos = np.vstack([bp, signal.tf2sos(b, a)])
        else:
            self.sos = bp
        self.win_hann = np.hanning(self.seg_n)
        self.freqs = np.fft.rfftfreq(self.seg_n, 1 / self.fs)
        self.arrivals: list[tuple[float, int]] = []
        self.emg_baseline: tuple[float, float] | None = None   # (mean, sd) of ln EMG at rest

    # ---- input
    def push(self, x: np.ndarray, ts) -> list[WindowResult]:
        """Add raw samples (n, n_channels) with their timestamps (array, or the time of the last
        sample). Returns one WindowResult per 0.25 s of new data, timed at its newest sample."""
        out = []
        if len(x) == 0:
            return out
        now = time.monotonic()
        self.arrivals = [a for a in self.arrivals if now - a[0] < 5.0] + [(now, len(x))]
        # step through the new samples so a window is computed exactly every step_n samples
        i = 0
        while i < len(x):
            take = min(len(x) - i, self.step_n - self.since_step)
            self.buf = np.vstack([self.buf, x[i:i + take]])[-self.buf_n:]
            self.total_samples += take
            self.since_step += take
            i += take
            if self.since_step >= self.step_n:
                self.since_step = 0
                if len(self.buf) >= self.filt_n:
                    t = float(ts[i - 1]) if np.ndim(ts) else float(ts) - (len(x) - i) / self.fs
                    out.append(self.compute(self.buf[-self.filt_n:, self.channels], t))
        return out

    def filtered(self, data: np.ndarray) -> np.ndarray:
        """Spec step 2: remove mean, zero-phase band-pass + notch."""
        d = data - data.mean(axis=0)
        return signal.sosfiltfilt(self.sos, d, axis=0)

    # ---- spectrum + artifacts + features
    def compute(self, last5s: np.ndarray, t: float) -> WindowResult:
        y = self.filtered(last5s)[-self.win_n:]                    # 3-s analysis window
        r = WindowResult(time=t)
        r.ptp = float(np.ptp(y, axis=0).max())
        psds = []
        for s0 in range(0, self.win_n - self.seg_n + 1, self.hop_n):
            seg = y[s0:s0 + self.seg_n]
            ptp = float(np.ptp(seg, axis=0).max())
            if ptp > PTP_BLINK_UV or ptp < PTP_FLAT_UV:
                continue
            # PSD: Hann window, rfft, density scaling (one-sided, uV^2/Hz), mean of the 2 channels
            X = np.fft.rfft(seg * self.win_hann[:, None], axis=0)
            p = (np.abs(X) ** 2) / (self.fs * np.sum(self.win_hann ** 2))
            p[1:-1 if self.seg_n % 2 == 0 else None] *= 2
            psds.append(p.mean(axis=1))
        r.n_clean_segments = len(psds)
        if psds:
            psd = np.mean(psds, axis=0)
            bp = {name: self.band_power(psd, b) for name, b in
                  (("theta", THETA), ("alpha", ALPHA), ("beta", BETA), ("emg", EMG), ("total", TOTAL))}
            r.theta, r.alpha, r.beta = bp["theta"], bp["alpha"], bp["beta"]
            r.emg_ratio = bp["emg"] / bp["total"] if bp["total"] > 0 else float("nan")
            r.ln_emg = math.log(bp["emg"]) if bp["emg"] > 0 else float("nan")
            if self.emg_baseline is not None and not math.isnan(r.ln_emg):
                r.z_emg = (r.ln_emg - self.emg_baseline[0]) / self.emg_baseline[1]
        if r.ptp < PTP_FLAT_UV:
            r.artifact = "FLAT"
        elif r.n_clean_segments < MIN_CLEAN_SEGMENTS:
            r.artifact = "BLINK"
        elif not (r.emg_ratio <= EMG_RATIO_MAX):
            r.artifact = "EMG"                         # hard limit
        elif r.z_emg > EMG_Z_MAX:
            r.artifact = "EMG"                         # relative to the REST baseline
        if r.artifact == "" and min(r.theta, r.alpha, r.beta) > 0:
            r.f1 = math.log(r.beta / r.alpha)
            r.f2 = math.log(r.beta / (r.alpha + r.theta))
            r.f3 = math.log(r.beta / r.theta)
        elif r.artifact == "":
            r.artifact = "FLAT"
        return r

    def band_power(self, psd: np.ndarray, band) -> float:
        m = (self.freqs >= band[0]) & (self.freqs <= band[1])
        return float(_trapz(psd[m], self.freqs[m]))

    # ---- signal check
    def measured_rate(self) -> float:
        if len(self.arrivals) < 2:
            return 0.0
        span = self.arrivals[-1][0] - self.arrivals[0][0]
        return sum(n for _, n in self.arrivals[1:]) / span if span > 0.5 else 0.0

    def seconds_since_data(self) -> float | None:
        return time.monotonic() - self.arrivals[-1][0] if self.arrivals else None


# ---------------------------------------------------------------- calibration + CI
@dataclass
class Calibration:
    mu: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    sigma: list = field(default_factory=lambda: [1.0, 1.0, 1.0])
    n_clean: int = 0
    n_windows: int = 0
    channels: list = field(default_factory=lambda: list(DEFAULT_CHANNELS))
    created: str = ""
    emg_mu: float | None = None      # mean of ln(EMG 30-45 Hz power) at rest
    emg_sd: float | None = None      # its SD (ddof=1, floor 0.001)
    n_emg_rejected: int = 0          # calibration windows dropped by the z_EMG > 2.5 gate

    @classmethod
    def from_windows(cls, windows: list[WindowResult], channels) -> "Calibration":
        # pass 1: EMG baseline from windows that pass FLAT / BLINK / emg_ratio (no z gate yet)
        passed = [w for w in windows if w.clean and not math.isnan(w.ln_emg)]
        if len(passed) < CAL_MIN_CLEAN:
            raise RuntimeError(
                f"Only {len(passed)} clean windows out of {len(windows)} (need {CAL_MIN_CLEAN}). "
                "Check electrode contact and gel, relax your face and jaw, and calibrate again.")
        e = np.array([w.ln_emg for w in passed])
        emg_mu, emg_sd = float(e.mean()), float(max(e.std(ddof=1), SIGMA_MIN))
        # pass 2: apply the baseline-relative EMG gate to the calibration windows too
        clean = []
        for w in passed:
            w.z_emg = (w.ln_emg - emg_mu) / emg_sd
            if w.z_emg > EMG_Z_MAX:
                w.artifact = "EMG"
            else:
                clean.append(w)
        if len(clean) < CAL_MIN_CLEAN:
            raise RuntimeError(
                f"Only {len(clean)} clean windows out of {len(windows)} (need {CAL_MIN_CLEAN}). "
                "Check electrode contact and gel, relax your face and jaw, and calibrate again.")
        F = np.array([[w.f1, w.f2, w.f3] for w in clean])
        mu = F.mean(axis=0)
        sd = np.maximum(F.std(axis=0, ddof=1), SIGMA_MIN)
        return cls(mu=mu.tolist(), sigma=sd.tolist(), n_clean=len(clean), n_windows=len(windows),
                   channels=list(channels), created=time.strftime("%Y-%m-%d %H:%M:%S"),
                   emg_mu=emg_mu, emg_sd=emg_sd, n_emg_rejected=len(passed) - len(clean))

    @property
    def emg_baseline(self) -> tuple[float, float] | None:
        return None if self.emg_mu is None else (self.emg_mu, self.emg_sd)

    def z(self, w: WindowResult) -> list[float]:
        """[z1, z2, z3]: f1-f3 z-scored against the rest baseline."""
        return [(f - m) / s for f, m, s in zip((w.f1, w.f2, w.f3), self.mu, self.sigma)]

    def ci(self, w: WindowResult) -> float:
        return sum(wt * zi for wt, zi in zip(WEIGHTS, self.z(w)))

    def save(self, path):
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path) -> "Calibration":
        with open(path) as f:
            return cls(**json.load(f))


class CISmoother:
    """EMA, tau = 2 s, updated on clean windows only; reset to 0 each round."""

    a = 1 - math.exp(-UPDATE_S / EMA_TAU)

    def __init__(self):
        self.value = 0.0

    def reset(self):
        self.value = 0.0

    def update(self, ci: float) -> float:
        self.value += self.a * (ci - self.value)
        return self.value


# ---------------------------------------------------------------- game
class Computer:
    """Computer force = difficulty + Ornstein-Uhlenbeck wobble (tau 4 s, sd ~0.15)."""

    def __init__(self, difficulty: float, rng: np.random.Generator):
        self.difficulty = difficulty
        self.rng = rng
        self.w = 0.0

    def step(self, dt: float) -> float:
        # exact OU update with stationary standard deviation OU_SD
        k = math.exp(-dt / OU_TAU)
        self.w = k * self.w + OU_SD * math.sqrt(1 - k * k) * self.rng.normal()
        return self.difficulty + self.w


@dataclass
class RoundState:
    number: int
    difficulty: float
    level: int
    t: float = 0.0          # round timer: advances on clean windows only (paused during artifacts)
    wall_t: float = 0.0     # real elapsed time in the round
    rope: float = 0.0
    player_force: float = 0.0
    computer_force: float = 0.0
    n_windows: int = 0
    n_clean: int = 0
    ci_values: list = field(default_factory=list)
    ci_smooth_values: list = field(default_factory=list)
    winner: str = ""
    end_reason: str = ""


class TugRound:
    """One round. step() once per analysis window (dt = 0.25 s)."""

    def __init__(self, number: int, difficulty: float, level: int, rng):
        self.s = RoundState(number=number, difficulty=difficulty, level=level)
        self.computer = Computer(difficulty, rng)
        self.smoother = CISmoother()          # CI_smooth reset to 0 at round start
        # display only: the same EMA applied to each component. The EMA is linear, so
        # 0.45*z1_smooth + 0.35*z2_smooth + 0.20*z3_smooth == CI_smooth exactly.
        self.z_smoothers = [CISmoother() for _ in WEIGHTS]
        self.z = [float("nan")] * len(WEIGHTS)
        self.s.computer_force = difficulty

    def step(self, w: WindowResult, cal: Calibration, dt: float = UPDATE_S) -> tuple[float, float]:
        s = self.s
        s.wall_t += dt
        s.n_windows += 1
        s.computer_force = self.computer.step(dt)
        ci = float("nan")
        self.z = [float("nan")] * len(WEIGHTS)
        if w.clean:
            s.t += dt               # the round timer runs only while the window is valid
            self.z = cal.z(w)
            ci = sum(wt * zi for wt, zi in zip(WEIGHTS, self.z))
            self.smoother.update(ci)
            for sm, zi in zip(self.z_smoothers, self.z):
                sm.update(zi)
            s.n_clean += 1
            s.ci_values.append(ci)
            s.player_force = float(np.clip(self.smoother.value, -FORCE_CLIP, FORCE_CLIP))
            s.rope += ROPE_GAIN * (s.player_force - s.computer_force) * dt
            s.rope = max(-1.0, min(1.0, s.rope))
        # artifact: rope frozen, CI not computed or updated
        s.ci_smooth_values.append(self.smoother.value)
        if s.rope >= 1.0:
            s.winner, s.end_reason = "player", "rope"
        elif s.rope <= -1.0:
            s.winner, s.end_reason = "computer", "rope"
        elif s.t >= ROUND_S - 1e-9:
            s.end_reason = "time"
            s.winner = "player" if s.rope > 0 else "computer" if s.rope < 0 else "draw"
        return ci, self.smoother.value

    @property
    def z_smooth(self) -> list[float]:
        return [sm.value for sm in self.z_smoothers]

    @property
    def over(self) -> bool:
        return bool(self.s.end_reason)

    def result_row(self, level_up: bool) -> dict:
        s = self.s
        frac = s.n_clean / s.n_windows if s.n_windows else 0.0
        return dict(round=s.number, winner=s.winner or "quit", end_reason=s.end_reason or "quit",
                    duration_s=round(s.t, 2), wall_duration_s=round(s.wall_t, 2),
                    valid=frac >= MIN_CLEAN_TIME_FRAC,
                    mean_CI=round(float(np.mean(s.ci_values)), 4) if s.ci_values else "",
                    mean_CI_smooth=round(float(np.mean(s.ci_smooth_values)), 4) if s.ci_smooth_values else "",
                    pct_clean_windows=round(100.0 * s.n_clean / s.n_windows, 1) if s.n_windows else "",
                    difficulty=round(s.difficulty, 3), level=s.level, level_up=level_up)
