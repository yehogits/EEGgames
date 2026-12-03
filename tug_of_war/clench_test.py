"""Clench test: does tensing the face still raise the focus index?

Protocol (about 2 minutes): 30 s rest / 3 x (10 s jaw clench, 10 s relax) / 30 s mental task
with a relaxed face (for example: count down from 500 in steps of 7, silently).

    python clench_test.py                  # live, from the LSL EEG stream (prompts in the terminal)
    python clench_test.py --sim            # simulated player, no headset (--fast: don't wait)
    python clench_test.py --session DIR    # re-analyse a recorded test (raw_eeg.csv + events.csv)
    python clench_test.py --xdf FILE.xdf   # a LabRecorder file with the EEG and marker streams

Live and recorded runs use the calibration made in the game (sessions/calibration_latest.json,
or --calibration FILE): calibrate first, with the same electrode placement. --sim calibrates itself.

Report, for the uncorrected index, the corrected index, and the index as the game uses it
(corrected + frozen while the artifact flag is on):
    mean focus in clench - rest      target: about 0
    mean focus in task - rest        should stay above 0
    Spearman r of focus with L_hf    target: |r| < 0.1
The raw samples, the markers and clench_test.txt are saved in sessions/clench_test_<time>/.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import stats

import tug_common as tc

PROTOCOL = (("rest", 30.0),) + (("clench", 10.0), ("relax", 10.0)) * 3 + (("task", 30.0),)
PROMPT = {"rest": "REST: relax your face and jaw, eyes open, don't do anything special",
          "clench": "CLENCH your jaw and hold",
          "relax": "RELAX your face completely",
          "task": "MENTAL TASK with a relaxed face: count down from 500 in steps of 7, silently"}
MARK = "clench_test/phase/"
END = "clench_test/end"
CLENCH_REST_TOL = 0.5      # SD units: "about 0" for clench - rest
R_MAX = 0.1                # target for |Spearman r| between focus and L_hf


# ---------------------------------------------------------------- recording
def record(src, d: Path, fast: bool = False, lsl_markers: bool = True):
    """Run the protocol on a source (LSLSource or SimSource), timed in samples. Saves
    raw_eeg.csv and events.csv in d and returns (raw, timestamps, [(time, label), ...])."""
    sim = isinstance(src, tc.SimSource)
    outlet = None
    if lsl_markers and not sim:
        try:
            from pylsl import StreamInfo, StreamOutlet, cf_string
            outlet = StreamOutlet(StreamInfo(tc.MARKER_STREAM, "Markers", 1, 0, cf_string, "tug_markers_v2"))
        except Exception as e:
            print("LSL markers disabled:", e)
    chunks, stamps, marks = [], [], []
    n = 0

    def mark(text: str, t: float):
        marks.append((t, text))
        if outlet:
            outlet.push_sample([text], t)

    for label, dur in PROTOCOL:
        marked = False          # the marker gets the timestamp of the first sample of its phase
        print(f"\a\n>>> {PROMPT[label]}   ({dur:.0f} s)", flush=True)
        if sim:
            src.mode = "focus" if label == "task" else "rest"
            if label == "clench":
                src.inject_emg(dur, rms_uv=25.0)
        target = n + int(round(dur * src.fs))
        while n < target:
            if sim and fast:
                x = src.generate(target - n)
                ts = (stamps[-1][-1] if stamps else 0.0) + (1 + np.arange(len(x))) / src.fs
            else:
                x, ts = src.pull()
                if not len(x):
                    time.sleep(0.02)
                    continue
                x, ts = x[:target - n], ts[:target - n]      # a chunk never crosses a phase change
            if not marked:
                mark(MARK + label, float(ts[0]))
                marked = True
            chunks.append(x)
            stamps.append(ts)
            n += len(x)
    mark(END, float(stamps[-1][-1]) + 1 / src.fs)
    raw, ts = np.vstack(chunks), np.concatenate(stamps)
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "raw_eeg.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["lsl_time", *src.channel_labels])
        w.writerows([f"{t:.6f}", *(f"{v:.3f}" for v in row)] for t, row in zip(ts, raw))
    with open(d / "events.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["lsl_time", "event"])
        w.writerows([f"{t:.6f}", e] for t, e in marks)
    return raw, ts, marks


def load_session(d: Path):
    """raw_eeg.csv + events.csv of a recorded clench test -> (raw, timestamps, marks, fs)."""
    data = np.genfromtxt(d / "raw_eeg.csv", delimiter=",", skip_header=1)
    with open(d / "events.csv", newline="") as f:
        marks = [(float(r["lsl_time"]), r["event"]) for r in csv.DictReader(f)]
    ts = data[:, 0]
    return data[:, 1:], ts, marks, round((len(ts) - 1) / (ts[-1] - ts[0]))


def load_xdf(path: Path):
    """A LabRecorder file -> (raw, timestamps, marks, fs). Needs: pip install pyxdf."""
    try:
        import pyxdf
    except ImportError:
        raise SystemExit("Reading XDF needs pyxdf:  pip install pyxdf")
    streams, _ = pyxdf.load_xdf(str(path))
    eeg = [s for s in streams if s["info"]["type"][0] == "EEG"]
    if not eeg:
        raise SystemExit("No stream of type EEG in this XDF file.")
    marks = [(float(t), str(v[0])) for s in streams if s["info"]["type"][0] == "Markers"
             for t, v in zip(s["time_stamps"], s["time_series"])]
    e = eeg[0]
    return (np.asarray(e["time_series"], float), np.asarray(e["time_stamps"], float), marks,
            float(e["info"]["nominal_srate"][0]))


# ---------------------------------------------------------------- analysis
def phases_from_marks(marks) -> list[tuple[str, float, float]]:
    """[(label, start, end), ...] from the clench_test markers."""
    ev = sorted((t, e) for t, e in marks if e.startswith(MARK) or e == END)
    if len(ev) < 2:
        raise SystemExit("No clench_test markers found: this is not a recording made by clench_test.py.")
    return [(e[len(MARK):], t, ev[i + 1][0]) for i, (t, e) in enumerate(ev[:-1]) if e != END]


def analyse(raw: np.ndarray, ts: np.ndarray, marks, cal: tc.Calibration, fs: float) -> tuple[str, dict]:
    """Replay the recording through the game's processor and compare the three indices."""
    model = cal.muscle_model
    if model is None:
        raise SystemExit("This calibration has no muscle model (made before the clench step existed). "
                         "Calibrate again in the game (B) and rerun.")
    extra = [c for c in model.gate_channels if c not in cal.channels]
    proc = tc.Processor(fs, cal.channels, raw.shape[1], extra, cal.beta_band)
    if not proc.use(cal):
        raise SystemExit(f"The calibration was made at {model.fs:g} Hz with HF band {model.band}; "
                         f"this recording is {fs:g} Hz ({proc.hf.label}). Calibrate again.")
    windows = proc.push(raw, ts)
    t = np.array([w.time for w in windows])
    label = np.full(len(t), "", dtype=object)
    for name, a, b in phases_from_marks(marks):
        label[(t - tc.WINDOW_S >= a - 1e-6) & (t <= b + 1e-6)] = name     # window fully inside the phase
    clean = np.array([w.clean for w in windows])
    lhf = np.array([max(model.excess(w.ln_hf)) if w.ln_hf else np.nan for w in windows])
    unc = np.array([cal.ci_bands(w.theta, w.alpha, w.beta_raw) for w in windows])
    cor = np.array([cal.ci_bands(w.theta, w.alpha, w.beta) for w in windows])
    game = np.where(clean, cor, np.nan)
    used = np.isin(label, ("rest", "clench", "task"))

    def row(f):
        def mean(name):
            v = f[(label == name) & np.isfinite(f)]
            return float(v.mean()) if len(v) else float("nan")
        ok = used & np.isfinite(f) & np.isfinite(lhf)
        r = float(stats.spearmanr(f[ok], lhf[ok])[0]) if ok.sum() >= 10 else float("nan")
        return dict(clench=mean("clench") - mean("rest"), task=mean("task") - mean("rest"), r=r,
                    n_clench=int(((label == "clench") & np.isfinite(f)).sum()))

    res = {"uncorrected": row(unc), "corrected": row(cor), "game": row(game)}
    emg = np.array([w.artifact == "EMG" for w in windows])
    res["pct_clench_flagged"] = 100.0 * float(emg[label == "clench"].mean()) if (label == "clench").any() else float("nan")
    quiet = np.isin(label, ("rest", "task"))
    res["pct_quiet_flagged"] = 100.0 * float(emg[quiet].mean()) if quiet.any() else float("nan")

    def fmt(v, target):
        return "   n/a  " if np.isnan(v) else f"{v:+7.2f} {'ok  ' if target(v) else 'FAIL'}"
    L = ["Clench test", "",
         f"fs {fs:g} Hz, muscle meter {proc.hf.label}, game channels {[c + 1 for c in cal.channels]}, "
         f"beta {cal.beta_band[0]:g}-{cal.beta_band[1]:g} Hz",
         "k per channel: " + ", ".join(f"{k:.2f} (R2 {r2:.2f})" for k, r2 in zip(model.k, model.r2)),
         *[f"  note: {n}" for n in model.notes if n], "",
         "focus = CI in rest-SD units; L_hf = ln HF power above its rest median (max over channels)",
         f"{'':34}clench - rest    task - rest    Spearman r(focus, L_hf)",
         f"{'target':34}about 0          above 0        |r| < {R_MAX:g}"]
    names = (("uncorrected", "uncorrected, no gate"), ("corrected", "corrected, no gate"),
             ("game", "game: corrected + artifact gate"))
    for key, name in names:
        m = res[key]
        m["pass"] = bool((np.isnan(m["clench"]) or abs(m["clench"]) < CLENCH_REST_TOL) and m["task"] > 0)
        L.append(f"{name:34}{fmt(m['clench'], lambda v: abs(v) < CLENCH_REST_TOL):16} "
                 f"{fmt(m['task'], lambda v: v > 0):14} {fmt(m['r'], lambda v: abs(v) < R_MAX)}"
                 + (f"   ({m['n_clench']} clench windows not frozen)" if key == "game" else ""))
    L += ["", f"Windows flagged EMG (rope frozen): {res['pct_clench_flagged']:.0f}% of the clench windows, "
          f"{res['pct_quiet_flagged']:.0f}% of the rest and task windows",
          "'n/a' in the game row means every clench window was frozen, so clenching gave no focus at all.",
          "", "RESULT: " + ("PASS" if res["game"]["pass"] else "FAIL")
          + " (game row: clench - rest and task - rest; r is reported as a target only)"]
    return "\n".join(L), res


def run_sim(fast: bool, seed: int | None, d: Path) -> tuple[str, dict]:
    """Simulated player: calibrate (clench step with injected bursts, then rest) and run the test."""
    src = tc.SimSource(seed=seed, realtime=not fast)
    proc = tc.Processor(src.fs, tc.DEFAULT_CHANNELS, src.n_channels)
    parts = []
    for label, dur in tc.CLENCH_PHASES:
        if label in tc.ACTIVE_PHASES:
            src.inject_emg(dur, rms_uv=25.0)
        parts.append(src.generate(int(round(dur * src.fs))))
    cal = tc.calibrate_offline(proc, np.vstack(parts), src.generate(int(round(tc.CAL_S * src.fs))))
    print("Simulated calibration done: k = " + ", ".join(f"{k:.2f}" for k in cal.muscle_model.k))
    src._t0, src._n = time.monotonic(), 0          # real-time samples start now
    raw, ts, marks = record(src, d, fast=fast)
    cal.save(d / "calibration.json")
    return analyse(raw, ts, marks, cal, src.fs)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", help="folder with raw_eeg.csv and events.csv of a recorded clench test")
    ap.add_argument("--xdf", help="LabRecorder file with the EEG stream and the clench_test markers")
    ap.add_argument("--calibration", default=None, help="calibration JSON (default: OUT/calibration_latest.json)")
    ap.add_argument("--stream", default=None, help="LSL stream name (part of it is OK); default: first EEG stream")
    ap.add_argument("--out", default="sessions", help="folder for logs (default ./sessions)")
    ap.add_argument("--sim", action="store_true", help="simulated EEG with its own calibration")
    ap.add_argument("--fast", action="store_true", help="with --sim: generate the samples without waiting")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--no-lsl", action="store_true", help="don't publish the LSL marker stream")
    a = ap.parse_args(argv)
    d = Path(a.session) if a.session else Path(a.out) / f"clench_test_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    if a.sim:
        text, res = run_sim(a.fast, a.seed, d)
    else:
        cal_path = Path(a.calibration) if a.calibration else Path(a.out) / "calibration_latest.json"
        if not cal_path.exists():
            raise SystemExit(f"No calibration at {cal_path}: calibrate in the game first (tug_game.py).")
        cal = tc.Calibration.load(cal_path)
        if a.session:
            raw, ts, marks, fs = load_session(d)
        elif a.xdf:
            raw, ts, marks, fs = load_xdf(Path(a.xdf))
        else:
            src = tc.LSLSource(a.stream)
            fs = src.fs
            print(f"EEG: {src.name}, {fs:.0f} Hz. Calibration: {cal_path} ({cal.created}).")
            input("Sit as in the game. Press ENTER to start the clench test (about 2 minutes)... ")
            raw, ts, marks = record(src, d, lsl_markers=not a.no_lsl)
        text, res = analyse(raw, ts, marks, cal, fs)
    print("\n" + text)
    d.mkdir(parents=True, exist_ok=True)
    (d / "clench_test.txt").write_text(text + "\n", encoding="utf-8")
    print(f"\nSaved {d / 'clench_test.txt'}")
    return 0 if res["game"]["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
