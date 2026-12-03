"""Tests for the muscle (EMG) meter, the clench calibration and the beta correction.

    python test_muscle.py        # prints a corrected-vs-uncorrected table, no pytest needed
    python -m pytest test_muscle.py

Synthetic signals at fs = 200 and 256 Hz: 10 Hz alpha + pink noise + a little sensor noise;
"EMG" = broadband bursts (20-120 Hz, or up to 0.95 * Nyquist). No hardware needed.
"""

from __future__ import annotations

import json
import math
import warnings

import numpy as np
from scipy import signal

import tug_common as tc

FS_LIST = (200.0, 256.0)
N_CH = 4


def synth_eeg(fs: float, seconds: float, rng: np.random.Generator) -> np.ndarray:
    """(n, 4) uV: 10 Hz alpha (6 uV) + pink noise (8 uV RMS) + white sensor noise (0.7 uV RMS)."""
    n = int(round(seconds * fs))
    t = np.arange(n)[:, None] / fs
    f = np.fft.rfftfreq(n, 1 / fs)
    shape = np.where(f >= 0.5, 1 / np.sqrt(np.maximum(f, 0.5)), 0.0)     # 1/f power above 0.5 Hz
    pink = np.fft.irfft(np.fft.rfft(rng.normal(size=(n, N_CH)), axis=0) * shape[:, None], n=n, axis=0)
    # fixed gain (expected RMS = 8 uV), so that every recording has the same spectrum whatever its length
    pink *= 8.0 / math.sqrt(2.0 * np.sum(shape ** 2) / n)
    alpha = 6.0 * np.sin(2 * np.pi * 10.0 * t + rng.uniform(0, 2 * np.pi, N_CH))
    return alpha + pink + rng.normal(0, 0.7, (n, N_CH))


def emg_burst(fs: float, seconds: float, rng: np.random.Generator, rms_uv: float = 25.0) -> np.ndarray:
    """(n, 4) broadband muscle burst: white noise band-passed to 20-120 Hz (<= 0.95 * Nyquist)."""
    n = int(round(seconds * fs))
    pad = int(fs)
    sos = signal.butter(4, [20.0, min(120.0, 0.95 * fs / 2)], btype="band", fs=fs, output="sos")
    b = signal.sosfiltfilt(sos, rng.normal(size=(n + 2 * pad, N_CH)), axis=0)[pad:-pad]
    return b * (rms_uv / b.std(axis=0))


def clench_recording(fs: float, rng: np.random.Generator, bursts: bool = True) -> np.ndarray:
    """The guided clench step: EEG with a burst in every clench / frown phase."""
    x = synth_eeg(fs, tc.CLENCH_S, rng)
    t0 = 0.0
    for label, dur in tc.CLENCH_PHASES:
        if bursts and label in tc.ACTIVE_PHASES:
            i = int(round(t0 * fs))
            b = emg_burst(fs, dur, rng)
            x[i:i + len(b)] += b
        t0 += dur
    return x


def session(fs: float, seed: int = 0):
    """Calibrate (clench step + 90 s rest), then 20 s rest and 3 x (4 s burst, 10 s rest).
    Returns the calibration, the test windows and a mask of windows that lie fully in a burst."""
    rng = np.random.default_rng(seed)
    proc = tc.Processor(fs, tc.DEFAULT_CHANNELS, N_CH)
    cal = tc.calibrate_offline(proc, clench_recording(fs, rng), synth_eeg(fs, tc.CAL_S, rng))
    x = synth_eeg(fs, 20 + 3 * 14, rng)
    spans = []
    for i in range(3):
        a = 20.0 + i * 14.0
        b = emg_burst(fs, 4.0, rng)
        x[int(a * fs):int(a * fs) + len(b)] += b
        spans.append((a, a + 4.0))
    dur = len(x) / fs
    windows = proc.push(x, dur)
    return cal, windows, spans


def _phase_masks(windows, spans):
    """in_burst: the 3-s window lies inside a burst; rest: it has no burst sample at all and
    the gate's hold time (HF_HOLD_S) after the last burst sample left the window is over."""
    t = np.array([w.time for w in windows])
    in_burst = np.zeros(len(t), bool)
    touched = np.zeros(len(t), bool)
    for a, b in spans:
        in_burst |= (t - tc.WINDOW_S >= a - 1e-9) & (t <= b + 1e-9)
        touched |= (t > a) & (t - tc.WINDOW_S < b + tc.HF_HOLD_S + tc.UPDATE_S)
    return in_burst, ~touched & (t >= 8.0)


def focus(cal, windows, corrected: bool) -> np.ndarray:
    """CI of every window, ignoring the artifact gate (so the correction alone can be judged)."""
    return np.array([cal.ci_bands(w.theta, w.alpha, w.beta if corrected else w.beta_raw) for w in windows])


# ---------------------------------------------------------------- tests
def test_hf_band_follows_fs():
    b = tc.hf_band(256.0)
    assert (b.lo, b.hi, b.exclude, b.weak) == (70.0, 110.0, ((97.0, 103.0),), False)
    b = tc.hf_band(250.0)
    assert (b.lo, b.hi, b.exclude) == (70.0, 110.0, ((97.0, 103.0),))
    b = tc.hf_band(200.0)
    assert (b.lo, b.hi, b.exclude, b.weak) == (60.0, 95.0, (), False)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        b = tc.hf_band(128.0)
    assert (b.lo, b.hi, b.weak) == (30.0, 45.0, True) and "WEAK" in b.label
    assert rec and "weak" in str(rec[0].message)
    p = tc.Processor(256.0)
    used = p.freqs[p.hf_mask]
    assert used.min() == 70.0 and used.max() == 110.0 and not ((used >= 97) & (used <= 103)).any()


def test_no_model_keeps_the_old_behaviour():
    rng = np.random.default_rng(1)
    proc = tc.Processor(200.0, tc.DEFAULT_CHANNELS, N_CH)
    ws = proc.push(synth_eeg(200.0, 20.0, rng), 20.0)
    assert ws and all(w.beta == w.beta_raw and math.isnan(w.muscle) and not w.hf_gate for w in ws)
    assert all(len(w.ln_hf) == 2 and all(map(math.isfinite, w.ln_hf)) for w in ws)


def test_clench_fit_rules():
    for fs in FS_LIST:
        rng = np.random.default_rng(2)
        proc = tc.Processor(fs, tc.DEFAULT_CHANNELS, N_CH)
        fit = tc.fit_clench(*proc.segment_features(clench_recording(fs, rng)[:, proc.gate_channels]))
        assert all(0.0 < k <= tc.K_MAX for k in fit["k"]), fit
        assert all(r2 >= tc.K_R2_MIN for r2 in fit["r2"]), fit
        # no clench at all: L_hf does not rise -> k = 0 with the reason logged
        flat = tc.fit_clench(*proc.segment_features(clench_recording(fs, rng, bursts=False)[:, proc.gate_channels]))
        assert flat["k"] == [0.0, 0.0] and all("k = 0" in n for n in flat["notes"]), flat


def test_labels_cover_the_schedule():
    starts = np.arange(0, tc.CLENCH_S - tc.SEG_S + 1e-9, 0.5)
    labels = tc.clench_labels(starts)
    # 1-s segments every 0.5 s, fully inside a phase after its first 0.5 s (contract, switch and the
    # first relax) or 1.0 s (the other relax phases): 8 per 5-s contraction, 10 in the first relax
    # and in the 6-s switch, 5 per 4-s relax
    assert labels.count("clench") == 3 * 8 and labels.count("frown") == 2 * 8
    assert labels.count("relax") == 10 + 5 * 5
    assert labels.count("switch") == 10
    assert tc.clench_phase_at(0.0)[1] == "relax" and tc.clench_phase_at(6.5)[1] == "clench"
    i_switch = [lab for lab, _ in tc.CLENCH_PHASES].index("switch")
    assert {lab for lab, _ in tc.CLENCH_PHASES[:i_switch]} == {"relax", "clench"}     # jaw block first
    assert {lab for lab, _ in tc.CLENCH_PHASES[i_switch + 1:]} == {"relax", "frown"}  # then the frowns
    assert tc.clench_phase_at(tc.CLENCH_S + 1)[2] == 0.0


def test_bursts_are_detected_gated_and_corrected(verbose: bool = False):
    for fs in FS_LIST:
        cal, windows, spans = session(fs)
        m = cal.muscle_model
        in_burst, rest = _phase_masks(windows, spans)
        assert in_burst.sum() >= 10 and rest.sum() >= 40
        # 1. the muscle meter sees the bursts: L_hf far above the REST threshold, muscle = 1
        lhf = np.array([w.ln_hf for w in windows])
        assert (lhf[in_burst] > np.array(m.threshold) + 1.0).all()
        assert all(w.muscle == 1.0 for w, b in zip(windows, in_burst) if b)
        assert np.median([w.muscle for w, r in zip(windows, rest) if r]) < tc.MUSCLE_WARN
        # 2. the artifact flag turns on during the bursts and stays off at rest
        assert all(w.artifact == "EMG" and w.hf_gate for w, b in zip(windows, in_burst) if b)
        assert np.mean([w.hf_gate for w, r in zip(windows, rest) if r]) < 0.05
        # 3. corrected focus does not rise during the bursts; uncorrected focus does
        unc, cor = focus(cal, windows, False), focus(cal, windows, True)
        d_unc = float(np.nanmean(unc[in_burst]) - np.nanmean(unc[rest]))
        d_cor = float(np.nanmean(cor[in_burst]) - np.nanmean(cor[rest]))
        if verbose:
            print(f"fs {fs:g} Hz  HF band {tc.hf_band(fs).label}  k = {[round(k, 2) for k in m.k]}  "
                  f"R2 = {[round(r, 2) for r in m.r2]}")
            print(f"    focus (CI, SD units) in bursts minus rest:  uncorrected {d_unc:+.2f}   "
                  f"corrected {d_cor:+.2f}   (burst windows flagged EMG: "
                  f"{100 * np.mean([w.artifact == 'EMG' for w, b in zip(windows, in_burst) if b]):.0f}%)")
        # (k comes from a 57-s clench step, so a small residual is left; the gate covers it)
        assert d_unc > 2.0, d_unc
        assert abs(d_cor) < 0.25 * d_unc, (d_cor, d_unc)


def test_gate_hysteresis():
    cal, windows, spans = session(200.0)
    over = np.array([w.hf_over for w in windows])
    gate = np.array([w.hf_gate for w in windows])
    hold = int(round(tc.HF_HOLD_S / tc.UPDATE_S))
    falls = [i for i in range(1, len(over)) if over[i - 1] and not over[i:i + hold].any()
             and i + hold < len(over)]
    assert falls
    for i in falls:
        # below threshold from window i on: still gated for the windows before 1.0 s has passed
        assert gate[i:i + hold - 1].all() and not gate[i + hold - 1]
    assert (gate | ~over).all()          # on at once


def test_extra_emg_channel_gates_without_touching_beta():
    fs = 200.0
    rng = np.random.default_rng(5)
    proc = tc.Processor(fs, tc.DEFAULT_CHANNELS, N_CH, emg_channels=(0,))
    assert proc.gate_channels == [1, 3, 0]
    tc.calibrate_offline(proc, clench_recording(fs, rng), synth_eeg(fs, tc.CAL_S, rng))
    x = synth_eeg(fs, 20.0, rng)
    x[int(10 * fs):int(14 * fs), 0] += emg_burst(fs, 4.0, rng)[:, 0]     # only the extra channel
    ws = proc.push(x, 20.0)
    hit = [w for w in ws if 13.0 <= w.time <= 14.0]
    assert hit and all(w.artifact == "EMG" and w.muscle == 1.0 for w in hit)
    assert all(abs(w.beta - w.beta_raw) < 0.2 * w.beta_raw for w in hit)


def test_beta_band_option_and_calibration_file(tmp_path=None):
    fs = 200.0
    rng = np.random.default_rng(6)
    x = synth_eeg(fs, 12.0, rng)
    wide = tc.Processor(fs, tc.DEFAULT_CHANNELS, N_CH).push(x, 12.0)[-1]
    narrow = tc.Processor(fs, tc.DEFAULT_CHANNELS, N_CH, beta_band=tc.BETA_BANDS["13-20"]).push(x, 12.0)[-1]
    assert 0 < narrow.beta < wide.beta
    # old calibration files (no muscle model) still load; new ones round-trip
    import tempfile
    from pathlib import Path
    d = Path(tmp_path or tempfile.mkdtemp())
    (d / "old.json").write_text(json.dumps(dict(mu=[0, 0, 0], sigma=[1, 1, 1], n_clean=70, n_windows=80,
                                                channels=[1, 3], created="", emg_mu=1.0, emg_sd=0.2,
                                                n_emg_rejected=0)))
    old = tc.Calibration.load(d / "old.json")
    proc = tc.Processor(fs, tc.DEFAULT_CHANNELS, N_CH)
    assert old.muscle_model is None and proc.use(old) is False and proc.muscle is None
    cal = tc.calibrate_offline(proc, clench_recording(fs, rng), synth_eeg(fs, tc.CAL_S, rng))
    cal.save(d / "new.json")
    again = tc.Calibration.load(d / "new.json")
    assert again.muscle_model == cal.muscle_model and proc.use(again) is True
    assert tc.Processor(256.0, tc.DEFAULT_CHANNELS, N_CH).use(again) is False     # other HF band


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and name != "test_bursts_are_detected_gated_and_corrected":
            fn()
            print("ok  ", name)
    test_bursts_are_detected_gated_and_corrected(verbose=True)
    print("ok   test_bursts_are_detected_gated_and_corrected")
