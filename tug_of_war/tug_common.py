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
    -> muscle correction (after a clench calibration): per channel
       ln beta_clean = ln beta - k * max(0, L_hf - median_hf_rest); beta = mean of the channels
    -> f1 = ln(beta/alpha), f2 = ln(beta/(alpha+theta)), f3 = ln(beta/theta)
    -> z_i = (f_i - mu_i)/sigma_i from a 90 s rest baseline
    -> CI = 0.45 z1 + 0.35 z2 + 0.20 z3 ; EMA tau = 2 s on clean windows only
Game: player force = clip(CI_smooth, -3, 3); computer force = difficulty + OU wobble
(tau 4 s, sd ~0.15); rope += 0.07 * (player - computer) * dt; frozen during artifacts.

Muscle meter (in parallel, same 3-s window and 1-s segments, causal):
    the same raw samples, mean removed only (NOT band-passed) -> Hann + rfft PSD per channel
    -> L_hf = ln power in a high band with almost no brain signal, chosen from fs (hf_band()):
       fs >= 250: 70-110 Hz without 97-103 Hz; 180 <= fs < 250 (Ganglion, 200 Hz): 60-95 Hz;
       fs < 180: 30-45 Hz (weak fallback, with a warning)
    -> EMG artifact if L_hf > median + 3 * 1.4826 * MAD of the REST calibration on any channel,
       released only after 1.0 s below the threshold
    -> muscle = clip((L_hf - median) / (threshold - median), 0, 1), max over channels
"""

from __future__ import annotations

import json
import math
import time
import warnings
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

# ---------------------------------------------------------------- muscle (EMG) meter + beta correction
BETA_BANDS = {"13-25": BETA, "13-20": (13.0, 20.0)}   # --beta-band; "13-25" is the default
HF_BAND_FAST = (70.0, 110.0)     # fs >= 250 (minus mains harmonics inside it: 97-103 Hz)
HF_BAND_200 = (60.0, 95.0)       # 180 <= fs < 250 (Ganglion, 200 Hz)
HF_BAND_WEAK = EMG               # fs < 180: no room above the EEG band, weak fallback
HF_MAINS_HALF_WIDTH = 3.0        # Hz removed on each side of a mains harmonic
MAD_SCALE = 1.4826               # MAD -> SD for a normal distribution
HF_THRESHOLD_SD = 3.0            # threshold_hf = median + 3 * 1.4826 * MAD (REST)
HF_MAD_MIN = 0.05                # floor for the MAD of L_hf (ln units)
HF_HOLD_S = 1.0                  # hysteresis: the gate opens only after 1.0 s below threshold
MUSCLE_WARN = 0.6                # "relax your face" indicator above this
K_MAX = 1.5                      # ln beta = a + k * L_hf: k is clamped to [0, K_MAX]
K_R2_MIN = 0.3                   # below this the fit is not trusted: k = 0 (gate only)
CLENCH_MIN_RISE_MAD = 2.0        # the clench must raise L_hf by >= 2 MAD, else k = 0
CLENCH_SETTLE_S = 0.5            # reaction time skipped at the start of a clench / frown phase
CLENCH_RELEASE_S = 1.0           # release time skipped at the start of a relax phase
# guided clench step, before REST (a key press separates the two): 6 s relaxed, 3 x (clench 5 s /
# relax 4 s), a 6 s "switch" announcing the frowns (face relaxed; left out of the fit, like the
# first moments of every phase), 2 x (frown 5 s / relax 4 s)
ACTIVE_PHASES = ("clench", "frown")      # phases where the player contracts (the sim injects EMG)
CLENCH_PHASES = ((("relax", 6.0),) + (("clench", 5.0), ("relax", 4.0)) * 3 + (("switch", 6.0),)
                 + (("frown", 5.0), ("relax", 4.0)) * 2)
CLENCH_S = sum(d for _, d in CLENCH_PHASES)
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
                 "z1", "z2", "z3", "z1_smooth", "z2_smooth", "z3_smooth",
                 "beta_raw", "ln_hf_a", "ln_hf_b", "muscle", "hf_gate"]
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
        """J key: 2-s broadband muscle burst on all channels: white noise band-passed to
        20-120 Hz (or up to 0.95 * Nyquist: 20-95 Hz at 200 Hz), like real EMG."""
        n = int(seconds * self.fs)
        sos = signal.butter(4, [20.0, min(120.0, 0.95 * self.fs / 2)], btype="band", fs=self.fs,
                            output="sos")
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
class HFBand:
    """High-frequency band of the muscle meter (almost no brain signal up there)."""
    lo: float
    hi: float
    exclude: tuple = ()        # (lo, hi) ranges removed around mains harmonics
    weak: bool = False         # True for the 30-45 Hz fallback (fs < 180)

    @property
    def label(self) -> str:
        s = f"{self.lo:g}-{self.hi:g} Hz"
        if self.exclude:
            s += " without " + ", ".join(f"{a:g}-{b:g}" for a, b in self.exclude)
        return s + (" (WEAK fallback)" if self.weak else "")


def hf_band(fs: float, mains: float = NOTCH_HZ) -> HFBand:
    """Muscle-meter band for a sampling rate. Nothing is hard-coded per device:
    fs >= 250 -> 70-110 Hz; 180 <= fs < 250 -> 60-95 Hz; fs < 180 -> 30-45 Hz (weak, warns).
    The top is kept under 0.95 * Nyquist and mains harmonics inside the band are cut out."""
    nyq = fs / 2.0
    if fs < 180.0:
        warnings.warn(f"fs = {fs:g} Hz is too low for a high-frequency muscle band: falling back to "
                      f"{HF_BAND_WEAK[0]:g}-{HF_BAND_WEAK[1]:g} Hz, which also contains brain signal "
                      "(weak muscle meter).", RuntimeWarning, stacklevel=2)
        return HFBand(HF_BAND_WEAK[0], min(HF_BAND_WEAK[1], 0.95 * nyq), (), True)
    lo, hi = HF_BAND_FAST if fs >= 250.0 else HF_BAND_200
    hi = min(hi, 0.95 * nyq)
    cut = []
    h = mains
    while mains > 0 and h < hi:
        if h > lo:
            cut.append((h - HF_MAINS_HALF_WIDTH, h + HF_MAINS_HALF_WIDTH))
        h += mains
    return HFBand(lo, hi, tuple(cut), False)


@dataclass
class WindowResult:
    time: float
    theta: float = float("nan")
    alpha: float = float("nan")
    beta: float = float("nan")             # after the muscle correction (= beta_raw without a model)
    emg_ratio: float = float("nan")
    ln_emg: float = float("nan")           # ln(EMG 30-45 Hz band power)
    z_emg: float = float("nan")            # vs REST calibration (NaN until calibrated)
    ptp: float = float("nan")              # largest ptp over the window (both channels)
    n_clean_segments: int = 0
    artifact: str = ""                     # "", FLAT, BLINK, EMG
    f1: float = float("nan")
    f2: float = float("nan")
    f3: float = float("nan")
    beta_raw: float = float("nan")         # beta before the muscle correction (mean of the channels)
    beta_ch: list = field(default_factory=list)   # uncorrected beta power of each game channel
    ln_hf: list = field(default_factory=list)     # L_hf of each gate channel (game channels first)
    muscle: float = float("nan")           # 0-1, max over the gate channels (NaN without a model)
    hf_over: bool = False                  # L_hf above threshold on some channel, this window
    hf_gate: bool = False                  # the same with hysteresis (HF_HOLD_S)

    @property
    def clean(self) -> bool:
        return self.artifact == ""

    def set_features(self) -> bool:
        """f1-f3 from theta, alpha and the (corrected) beta. False if a band power is not positive."""
        if not min(self.theta, self.alpha, self.beta) > 0:
            self.f1 = self.f2 = self.f3 = float("nan")
            return False
        self.f1, self.f2, self.f3 = band_features(self.theta, self.alpha, self.beta)
        return True


def band_features(theta: float, alpha: float, beta: float) -> tuple[float, float, float]:
    """f1 = ln(beta/alpha), f2 = ln(beta/(alpha+theta)), f3 = ln(beta/theta)."""
    return math.log(beta / alpha), math.log(beta / (alpha + theta)), math.log(beta / theta)


@dataclass
class MuscleModel:
    """Per-session muscle model: REST statistics of L_hf (gate) and the slope k of
    ln beta = a + k * L_hf from the clench step (correction). Lists are per channel:
    median / mad / threshold for every gate channel, k / a / r2 for the game channels only."""
    fs: float = 0.0
    band: list = field(default_factory=list)          # [lo, hi] of the HF band
    exclude: list = field(default_factory=list)       # [[lo, hi], ...] cut around mains harmonics
    weak: bool = False
    gate_channels: list = field(default_factory=list)  # 0-based stream channels, game channels first
    median: list = field(default_factory=list)
    mad: list = field(default_factory=list)            # raw MAD (not scaled), floored at HF_MAD_MIN
    threshold: list = field(default_factory=list)
    k: list = field(default_factory=list)
    a: list = field(default_factory=list)
    r2: list = field(default_factory=list)
    notes: list = field(default_factory=list)          # why k is 0 or clamped, per channel

    def excess(self, ln_hf) -> list[float]:
        """max(0, L_hf - median_hf_rest) per gate channel (0 where L_hf is missing)."""
        return [max(0.0, v - m) if math.isfinite(v) else 0.0 for v, m in zip(ln_hf, self.median)]

    def apply(self, w: WindowResult) -> None:
        """Fill w.beta (corrected), w.muscle and w.hf_over from w.beta_ch and w.ln_hf."""
        if len(w.ln_hf) != len(self.median):
            return
        ex = self.excess(w.ln_hf)
        if w.beta_ch:
            w.beta = float(np.mean([b * math.exp(-k * e) for b, k, e in zip(w.beta_ch, self.k, ex)]))
        w.muscle = max(min(e / (t - m), 1.0) for e, t, m in zip(ex, self.threshold, self.median))
        w.hf_over = any(math.isfinite(v) and v > t for v, t in zip(w.ln_hf, self.threshold))

    def matches(self, proc: "Processor") -> bool:
        """True if the model was made with this processor's gate channels and HF band."""
        return (list(self.gate_channels) == proc.gate_channels
                and [float(v) for v in self.band] == [proc.hf.lo, proc.hf.hi])


class Processor:
    """Implements the spec's preprocessing + spectrum. push() raw samples, get WindowResults.

    channels: the 2 game channels. emg_channels: optional extra channels (for example near the
    jaw or behind the ears) whose L_hf is only used for the muscle gate. beta_band: (lo, hi) Hz.
    """

    def __init__(self, fs: float, channels=DEFAULT_CHANNELS, n_channels: int = 4, emg_channels=(),
                 beta_band=BETA):
        self.fs = float(fs)
        self.channels = list(channels)
        self.gate_channels = self.channels + [c for c in emg_channels if c not in self.channels]
        self.beta_band = (float(beta_band[0]), float(beta_band[1]))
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
        # muscle meter: HF band from fs, model from the calibration, hysteresis state
        self.hf = hf_band(self.fs)
        self.hf_mask = (self.freqs >= self.hf.lo) & (self.freqs <= self.hf.hi)
        for lo, hi in self.hf.exclude:
            self.hf_mask &= ~((self.freqs >= lo) & (self.freqs <= hi))
        self.muscle: MuscleModel | None = None
        self._hf_on = False
        self._hf_quiet_s = 0.0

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
                    out.append(self.compute(self.buf[-self.filt_n:, self.gate_channels], t))
        return out

    def filtered(self, data: np.ndarray) -> np.ndarray:
        """Spec step 2: remove mean, zero-phase band-pass + notch."""
        d = data - data.mean(axis=0)
        return signal.sosfiltfilt(self.sos, d, axis=0)

    def psd(self, seg: np.ndarray) -> np.ndarray:
        """One-sided PSD (uV^2/Hz) of one segment, per channel: Hann window, rfft, density scaling."""
        X = np.fft.rfft(seg * self.win_hann[:, None], axis=0)
        p = (np.abs(X) ** 2) / (self.fs * np.sum(self.win_hann ** 2))
        p[1:-1 if self.seg_n % 2 == 0 else None] *= 2
        return p

    def hf_power(self, raw_seg: np.ndarray) -> np.ndarray:
        """Power of each channel in the HF band, from a RAW segment (mean removed only, no
        band-pass): the muscle meter must see what the 1-45 Hz filter throws away."""
        p = self.psd(raw_seg - raw_seg.mean(axis=0))
        return p[self.hf_mask].sum(axis=0) * (self.freqs[1] - self.freqs[0])

    # ---- spectrum + artifacts + features
    def compute(self, last5s: np.ndarray, t: float) -> WindowResult:
        """One analysis window. last5s: raw samples of the gate channels (game channels first)."""
        nf = len(self.channels)
        y = self.filtered(last5s[:, :nf])[-self.win_n:]            # 3-s analysis window
        raw = last5s[-self.win_n:]                                 # same samples, not band-passed
        r = WindowResult(time=t)
        r.ptp = float(np.ptp(y, axis=0).max())
        psds, hf, hf_all = [], [], []
        for s0 in range(0, self.win_n - self.seg_n + 1, self.hop_n):
            hf_all.append(self.hf_power(raw[s0:s0 + self.seg_n]))
            seg = y[s0:s0 + self.seg_n]
            ptp = float(np.ptp(seg, axis=0).max())
            if ptp > PTP_BLINK_UV or ptp < PTP_FLAT_UV:
                continue
            psds.append(self.psd(seg))                             # (n_freqs, 2): one column per channel
            hf.append(hf_all[-1])
        r.n_clean_segments = len(psds)
        # L_hf from the same segments as the band powers (all segments if none is clean, so the
        # meter still shows a clench that is strong enough to be rejected as movement)
        r.ln_hf = [math.log(v) if v > 0 else float("nan") for v in np.mean(hf or hf_all, axis=0)]
        if psds:
            psd_ch = np.mean(psds, axis=0)                         # mean over clean segments (Welch-style)
            psd = psd_ch.mean(axis=1)                              # mean of the 2 channels
            bp = {name: self.band_power(psd, b) for name, b in
                  (("theta", THETA), ("alpha", ALPHA), ("emg", EMG), ("total", TOTAL))}
            r.beta_ch = [self.band_power(psd_ch[:, c], self.beta_band) for c in range(nf)]
            r.theta, r.alpha = bp["theta"], bp["alpha"]
            r.beta = r.beta_raw = float(np.mean(r.beta_ch))
            r.emg_ratio = bp["emg"] / bp["total"] if bp["total"] > 0 else float("nan")
            r.ln_emg = math.log(bp["emg"]) if bp["emg"] > 0 else float("nan")
            if self.emg_baseline is not None and not math.isnan(r.ln_emg):
                r.z_emg = (r.ln_emg - self.emg_baseline[0]) / self.emg_baseline[1]
        if self.muscle is not None:
            self.muscle.apply(r)               # beta -> beta_clean, before it enters any formula
            r.hf_gate = self._hysteresis(r.hf_over)
        if r.ptp < PTP_FLAT_UV:
            r.artifact = "FLAT"
        elif r.n_clean_segments < MIN_CLEAN_SEGMENTS:
            r.artifact = "BLINK"
        elif not (r.emg_ratio <= EMG_RATIO_MAX):
            r.artifact = "EMG"                         # hard limit
        elif r.z_emg > EMG_Z_MAX:
            r.artifact = "EMG"                         # relative to the REST baseline
        elif r.hf_gate:
            r.artifact = "EMG"                         # muscle meter (raw HF band), with hysteresis
        if r.artifact == "" and not r.set_features():
            r.artifact = "FLAT"
        return r

    def _hysteresis(self, over: bool) -> bool:
        """Muscle gate: on at once, off only after HF_HOLD_S of windows below the threshold."""
        if over:
            self._hf_on, self._hf_quiet_s = True, 0.0
        elif self._hf_on:
            self._hf_quiet_s += UPDATE_S
            if self._hf_quiet_s >= HF_HOLD_S - 1e-9:
                self._hf_on = False
        return self._hf_on

    def set_muscle(self, model: MuscleModel | None) -> None:
        """Use (or drop) a muscle model and reset the gate's hysteresis."""
        self.muscle = model
        self._hf_on, self._hf_quiet_s = False, 0.0

    def use(self, cal: "Calibration | None") -> bool:
        """Take the EMG baseline and the muscle model of a calibration (None clears both).
        Returns False if the calibration has no muscle model for these channels / HF band."""
        self.emg_baseline = cal.emg_baseline if cal is not None else None
        model = cal.muscle_model if cal is not None else None
        ok = model is not None and model.matches(self)
        self.set_muscle(model if ok else None)
        return ok

    def band_power(self, psd: np.ndarray, band) -> float:
        m = (self.freqs >= band[0]) & (self.freqs <= band[1])
        return float(_trapz(psd[m], self.freqs[m]))

    def segment_features(self, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Offline, for the clench step: 1-s segments (50 % overlap) of a whole recording.
        raw: (n, n_gate) raw samples of the gate channels. Returns the segment start times (s),
        ln beta per game channel (band-passed signal, uncorrected) and L_hf per gate channel."""
        nf = len(self.channels)
        y = self.filtered(raw[:, :nf])
        starts, ln_beta, ln_hf = [], [], []
        with np.errstate(divide="ignore"):
            for s0 in range(0, len(raw) - self.seg_n + 1, self.hop_n):
                p = self.psd(y[s0:s0 + self.seg_n])
                starts.append(s0 / self.fs)
                ln_beta.append(np.log([self.band_power(p[:, c], self.beta_band) for c in range(nf)]))
                ln_hf.append(np.log(self.hf_power(raw[s0:s0 + self.seg_n])))
        return np.array(starts), np.array(ln_beta), np.array(ln_hf)

    # ---- signal check
    def measured_rate(self) -> float:
        if len(self.arrivals) < 2:
            return 0.0
        span = self.arrivals[-1][0] - self.arrivals[0][0]
        return sum(n for _, n in self.arrivals[1:]) / span if span > 0.5 else 0.0

    def seconds_since_data(self) -> float | None:
        return time.monotonic() - self.arrivals[-1][0] if self.arrivals else None


# ---------------------------------------------------------------- clench step
def clench_phase_at(t: float, phases=CLENCH_PHASES) -> tuple[int, str, float]:
    """(index, label, seconds left in the phase) at t seconds into the clench step."""
    t0 = 0.0
    for i, (label, dur) in enumerate(phases):
        if t < t0 + dur:
            return i, label, t0 + dur - t
        t0 += dur
    return len(phases) - 1, phases[-1][0], 0.0


def clench_labels(starts, phases=CLENCH_PHASES) -> list[str]:
    """Label of each 1-s segment: 'relax', 'clench', 'frown', 'switch', or 'mixed' when it overlaps
    a phase change or the first moments of a phase (reaction / release time). fit_clench() uses
    only 'relax', 'clench' and 'frown'."""
    labels = []
    for s in starts:
        t0, lab = 0.0, "mixed"
        for i, (name, dur) in enumerate(phases):
            skip = CLENCH_SETTLE_S if name != "relax" or i == 0 else CLENCH_RELEASE_S
            if t0 + skip - 1e-9 <= s and s + SEG_S <= t0 + dur + 1e-9:
                lab = name
            t0 += dur
        labels.append(lab)
    return labels


def huber_line(x: np.ndarray, y: np.ndarray, c: float = 1.345, n_iter: int = 30) -> tuple[float, float]:
    """Robust straight line y = a + k * x (Huber loss, iteratively reweighted least squares:
    points further than c robust SDs from the line get a smaller weight). Returns (k, a)."""
    A = np.column_stack([x, np.ones_like(x)])
    w = np.ones_like(x)
    k = a = 0.0
    for _ in range(n_iter):
        sw = np.sqrt(w)
        k_new, a_new = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)[0]
        done = abs(k_new - k) < 1e-9 and abs(a_new - a) < 1e-9
        k, a = float(k_new), float(a_new)
        if done:
            break
        res = y - (a + k * x)
        scale = max(MAD_SCALE * float(np.median(np.abs(res - np.median(res)))), 1e-9)
        w = np.minimum(1.0, c * scale / np.maximum(np.abs(res), 1e-12))
    return k, a


def fit_clench(starts, ln_beta, ln_hf, phases=CLENCH_PHASES) -> dict:
    """Per game channel: robust fit (Huber) ln beta = a + k * L_hf over the clench step
    (relaxed, clench and frown segments; segments that straddle a phase change are left out,
    because ln beta against L_hf is curved for half-contracted muscle and they flatten the line:
    k would then under-correct a full clench).

    k is clamped to [0, K_MAX]. k = 0 (gate only), with the reason in 'notes', when the fit has
    R^2 < K_R2_MIN or the clench did not raise L_hf by CLENCH_MIN_RISE_MAD x MAD of the relaxed
    segments. Returns lists per game channel: k, a, r2, slope (before clamping), rise, notes."""
    labels = np.array(clench_labels(starts, phases))
    relaxed, active = labels == "relax", np.isin(labels, ("clench", "frown"))
    out = dict(k=[], a=[], r2=[], slope=[], rise=[], notes=[], n_segments=int(len(labels)))
    for c in range(ln_beta.shape[1]):
        x, y = ln_hf[:, c], ln_beta[:, c]
        ok = np.isfinite(x) & np.isfinite(y) & (relaxed | active)
        k = a = r2 = slope = rise = 0.0
        note = ""
        if (ok & relaxed).sum() < 5 or (ok & active).sum() < 5:
            note = "too few usable segments in the clench step"
        else:
            med = float(np.median(x[ok & relaxed]))
            mad = max(float(np.median(np.abs(x[ok & relaxed] - med))), HF_MAD_MIN)
            rise = float(np.median(x[ok & active]) - med)
            slope, a = huber_line(x[ok], y[ok])
            res = y[ok] - (a + slope * x[ok])
            tot = float(np.sum((y[ok] - y[ok].mean()) ** 2))
            r2 = 1.0 - float(np.sum(res ** 2)) / tot if tot > 0 else 0.0
            if rise < CLENCH_MIN_RISE_MAD * mad:
                note = (f"clench raised L_hf by only {rise:.2f} (< {CLENCH_MIN_RISE_MAD:g} x MAD = "
                        f"{CLENCH_MIN_RISE_MAD * mad:.2f})")
            elif r2 < K_R2_MIN:
                note = f"fit R2 {r2:.2f} < {K_R2_MIN:g}"
            else:
                k = min(max(slope, 0.0), K_MAX)
                if k != slope:
                    note = f"slope {slope:.2f} clamped to {k:.2f}"
        if note and k == 0.0:
            note += ": k = 0 (gate only, no beta correction)"
        for key, v in (("k", k), ("a", a), ("r2", r2), ("slope", slope), ("rise", rise), ("notes", note)):
            out[key].append(v)
    return out


def calibrate_offline(proc: Processor, clench_raw: np.ndarray, rest_raw: np.ndarray,
                      phases=CLENCH_PHASES) -> "Calibration":
    """Whole calibration without the GUI (tests, clench_test.py): clench step, then REST.
    Both arrays hold raw samples of all stream channels, recorded one after the other."""
    proc.use(None)
    clench = fit_clench(*proc.segment_features(clench_raw[:, proc.gate_channels]), phases)
    proc.push(clench_raw, 0.0)
    windows = proc.push(rest_raw, len(rest_raw) / proc.fs)
    cal = Calibration.from_windows(windows, proc.channels, clench, proc)
    proc.use(cal)
    return cal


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
    muscle: dict | None = None       # MuscleModel as a dict (None: old file, or no HF data)
    n_hf_rejected: int = 0           # calibration windows dropped by the muscle (HF) gate
    beta_band: list = field(default_factory=lambda: list(BETA))

    @classmethod
    def from_windows(cls, windows: list[WindowResult], channels, clench: dict | None = None,
                     proc: Processor | None = None) -> "Calibration":
        """REST baseline. With proc (and optionally the clench fit from fit_clench()) it also
        builds the muscle model: median / MAD / threshold of L_hf from the clean REST windows and
        k from the clench step; beta is then corrected before mu and sigma are computed."""
        fail = ("Only {} clean windows out of {} (need {}). "
                "Check electrode contact and gel, relax your face and jaw, and calibrate again.")
        # pass 1: EMG baseline from windows that pass FLAT / BLINK / emg_ratio (no z gate yet)
        passed = [w for w in windows if w.clean and not math.isnan(w.ln_emg)]
        if len(passed) < CAL_MIN_CLEAN:
            raise RuntimeError(fail.format(len(passed), len(windows), CAL_MIN_CLEAN))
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
            raise RuntimeError(fail.format(len(clean), len(windows), CAL_MIN_CLEAN))
        # pass 3: muscle model. L_hf statistics of the clean REST windows, then the muscle gate
        # and the beta correction are applied to these windows before mu / sigma
        model, n_before = None, len(clean)
        if proc is not None and all(len(w.ln_hf) == len(proc.gate_channels) for w in clean):
            H = np.array([w.ln_hf for w in clean], dtype=float)
            med = np.nanmedian(H, axis=0)
            mad = np.maximum(np.nanmedian(np.abs(H - med), axis=0), HF_MAD_MIN)
            nf = len(proc.channels)
            model = MuscleModel(
                fs=proc.fs, band=[proc.hf.lo, proc.hf.hi], exclude=[list(r) for r in proc.hf.exclude],
                weak=proc.hf.weak, gate_channels=list(proc.gate_channels), median=med.tolist(),
                mad=mad.tolist(), threshold=(med + HF_THRESHOLD_SD * MAD_SCALE * mad).tolist(),
                k=list(clench["k"]) if clench else [0.0] * nf,
                a=list(clench["a"]) if clench else [0.0] * nf,
                r2=list(clench["r2"]) if clench else [0.0] * nf,
                notes=list(clench["notes"]) if clench else
                ["no clench step: k = 0 (gate only, no beta correction)"] * nf)
            kept = []
            for w in clean:
                model.apply(w)
                if w.hf_over:
                    w.artifact = "EMG"
                elif w.set_features():
                    kept.append(w)
            clean = kept
            if len(clean) < CAL_MIN_CLEAN:
                raise RuntimeError(fail.format(len(clean), len(windows), CAL_MIN_CLEAN))
        F = np.array([[w.f1, w.f2, w.f3] for w in clean])
        mu = F.mean(axis=0)
        sd = np.maximum(F.std(axis=0, ddof=1), SIGMA_MIN)
        return cls(mu=mu.tolist(), sigma=sd.tolist(), n_clean=len(clean), n_windows=len(windows),
                   channels=list(channels), created=time.strftime("%Y-%m-%d %H:%M:%S"),
                   emg_mu=emg_mu, emg_sd=emg_sd, n_emg_rejected=len(passed) - n_before,
                   muscle=asdict(model) if model else None, n_hf_rejected=n_before - len(clean),
                   beta_band=list(proc.beta_band) if proc else list(BETA))

    @property
    def emg_baseline(self) -> tuple[float, float] | None:
        return None if self.emg_mu is None else (self.emg_mu, self.emg_sd)

    @property
    def muscle_model(self) -> MuscleModel | None:
        return None if self.muscle is None else MuscleModel(**self.muscle)

    def z(self, w: WindowResult) -> list[float]:
        """[z1, z2, z3]: f1-f3 z-scored against the rest baseline."""
        return [(f - m) / s for f, m, s in zip((w.f1, w.f2, w.f3), self.mu, self.sigma)]

    def ci(self, w: WindowResult) -> float:
        return sum(wt * zi for wt, zi in zip(WEIGHTS, self.z(w)))

    def ci_bands(self, theta: float, alpha: float, beta: float) -> float:
        """CI straight from band powers, whatever the artifact flag says (NaN if a power is not
        positive). Used to compare corrected (w.beta) and uncorrected (w.beta_raw) focus."""
        if not min(theta, alpha, beta) > 0:
            return float("nan")
        f = band_features(theta, alpha, beta)
        return sum(wt * (fi - m) / s for wt, fi, m, s in zip(WEIGHTS, f, self.mu, self.sigma))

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
