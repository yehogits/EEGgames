"""Analyse one EEG Tug-of-War session (v2 logs).

    python tug_analyze.py sessions/session_YYYYmmdd_HHMMSS
    python tug_analyze.py --demo            # simulate a session first, then analyse it

Reads windows.csv, rounds.csv and calibration.json from the session folder and writes
summary.txt and summary.png next to them. (raw_eeg.csv + events.csv hold the raw samples and
markers for re-analysing from scratch with other settings.)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import tempfile
from pathlib import Path

import numpy as np


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def load(d: Path):
    with open(d / "windows.csv", newline="") as f:
        win = list(csv.DictReader(f))
    with open(d / "rounds.csv", newline="") as f:
        rounds = list(csv.DictReader(f))
    cal = json.loads((d / "calibration.json").read_text()) if (d / "calibration.json").exists() else None
    return win, rounds, cal


def rank(v):
    v = np.asarray(v, float)
    r = np.empty(len(v))
    r[np.argsort(v, kind="mergesort")] = np.arange(1, len(v) + 1)
    for u in np.unique(v):
        m = v == u
        if m.sum() > 1:
            r[m] = r[m].mean()
    return r


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = ~(np.isnan(x) | np.isnan(y))
    if ok.sum() < 3:
        return float("nan")
    return float(np.corrcoef(rank(x[ok]), rank(y[ok]))[0, 1])


def perm_p(x, y, n=5000, seed=0):
    rho = spearman(x, y)
    if math.isnan(rho):
        return rho, float("nan")
    rng = np.random.default_rng(seed)
    y = np.asarray(y, float)
    null = np.array([spearman(x, rng.permutation(y)) for _ in range(n)])
    return rho, float((np.sum(np.abs(null) >= abs(rho)) + 1) / (n + 1))


def analyse(d: Path, plot: bool = True) -> str:
    win, rounds, cal = load(d)
    play = [w for w in win if w["stage"] == "play"]
    L = [f"EEG Tug-of-War session: {d.name}", ""]

    L.append("Calibration (90 s rest)")
    if cal:
        L.append(f"  {cal['n_clean']} of {cal['n_windows']} windows clean (minimum 60). Channels "
                 f"{[c + 1 for c in cal['channels']]}.")
        for name, m, s in zip(("f1 ln(b/a)", "f2 ln(b/(a+t))", "f3 ln(b/t)"), cal["mu"], cal["sigma"]):
            L.append(f"  {name}: mean {m:+.3f}, sd {s:.3f}")
        if cal.get("emg_mu") is not None:
            L.append(f"  ln EMG power at rest: mean {cal['emg_mu']:.3f}, sd {cal['emg_sd']:.3f} "
                     f"({cal.get('n_emg_rejected', 0)} calibration windows dropped by z_EMG > 2.5)")
    else:
        L.append("  (no calibration.json in this folder: calibration was loaded from another file)")
    L.append("")

    for r in rounds:
        r["_valid"] = r.get("valid", "True") == "True"
    done = [r for r in rounds if r["winner"] in ("player", "computer", "draw")]
    invalid = [r for r in done if not r["_valid"]]
    L.append(f"Rounds: {len(rounds)} played, {len(done)} finished, {len(invalid)} of those INVALID "
             f"(under 60% clean); statistics below use valid rounds only")
    done = [r for r in done if r["_valid"]]
    if done:
        wins = [r for r in done if r["winner"] == "player"]
        L.append(f"  You won {len(wins)}/{len(done)} "
                 f"({sum(r['end_reason'] == 'rope' for r in wins)} by pulling the rope all the way). "
                 f"Highest level: {max(int(r['level']) for r in rounds)}")
        L.append("  round  level  computer  winner     how    timer   wall   mean CI  clean%  valid")
        for r in rounds:
            L.append(f"  {r['round']:>5}  {r['level']:>5}  {_num(r['difficulty']):8.2f}  {r['winner']:<9}  "
                     f"{r['end_reason']:<5}  {_num(r['duration_s']):5.1f}  {_num(r.get('wall_duration_s')):5.1f}  "
                     f"{_num(r['mean_CI']):+7.2f}  {_num(r['pct_clean_windows']):6.1f}  "
                     f"{'yes' if r['_valid'] else 'NO'}")
        if len(done) >= 3:
            idx = [int(r["round"]) for r in done]
            rho, p = perm_p(idx, [_num(r["mean_CI"]) for r in done])
            L.append(f"  Mean CI vs round number: Spearman rho {rho:+.2f}, permutation p {p:.3f}")
            L.append("  (a rising CI can be learning, but also fatigue, practice, or drifting electrode contact)")
    L.append("")

    if play:
        arts = [w["artifact"] for w in play]
        n = len(arts)
        L.append("Artifacts during play (rope frozen)")
        for a in ("BLINK", "EMG", "FLAT"):
            L.append(f"  {a:<5} {100 * arts.count(a) / n:5.1f}% of windows")
        emg = [w for w in play if w["artifact"] == "EMG"]
        if emg:
            hard = sum(_num(w["emg_ratio"]) > 0.35 for w in emg)
            L.append(f"        EMG windows: {hard} over the 0.35 ratio limit, {len(emg) - hard} caught only by z_EMG > 2.5")
        clean = [w for w in play if w["artifact"] == "none"]
        if len(clean) > 20:
            ci = [_num(w["CI"]) for w in clean]
            L.append("")
            L.append("Is CI driven by muscles or eyes? (clean play windows)")
            L.append(f"  CI vs EMG ratio:  rho {spearman(ci, [_num(w['emg_ratio']) for w in clean]):+.2f}")
            L.append(f"  CI vs ptp:        rho {spearman(ci, [_num(w['ptp']) for w in clean]):+.2f}")
            L.append("  |rho| above ~0.3 suggests the index partly tracks muscle tension or eye movement.")
    text = "\n".join(L)
    (d / "summary.txt").write_text(text + "\n", encoding="utf-8")
    if plot:
        _plot(d, win, rounds)
    return text


def _plot(d, win, rounds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    YOU, CPU, GREY = "#2a9d74", "#d1495b", "#7a8394"
    ART = {"BLINK": "#e9b949", "EMG": "#9d4edd", "FLAT": "#d1495b"}
    fig, ax = plt.subplots(3, 1, figsize=(12, 10), gridspec_kw=dict(height_ratios=[1.3, 1, 1]))
    fig.suptitle(f"EEG Tug-of-War: {d.name}")

    t = np.array([_num(w["time"]) for w in win])
    play = np.array([w["stage"] == "play" for w in win])
    a = ax[0]
    cis = np.array([_num(w["CI_smooth"]) for w in win])
    cpu = np.array([_num(w["computer_force"]) for w in win])
    a.plot(t, np.where(play, cis, np.nan), c=YOU, lw=1.5, label="CI_smooth (play)")
    a.plot(t, np.where(play, cpu, np.nan), c=CPU, lw=1, ls="--", label="computer force")
    for name, col in ART.items():
        m = np.array([w["artifact"] == name for w in win]) & play
        a.scatter(t[m], np.full(m.sum(), -3.2), c=col, s=6, marker="|", label=name)
    cal = np.array([w["stage"] == "cal" for w in win])
    if cal.any():
        a.axvspan(t[cal].min(), t[cal].max(), color=GREY, alpha=0.15, label="calibration")
    a.axhline(0, c="k", lw=0.5)
    a.set_ylim(-3.5, 3.5)
    a.set_ylabel("CI (SD above rest)")
    a.set_xlabel("session time (s)")
    a.legend(fontsize=8, ncol=6, loc="upper left")
    a.set_title("Concentration index through the session")

    b = ax[1]
    for r in rounds:
        col = YOU if r["winner"] == "player" else CPU if r["winner"] == "computer" else GREY
        b.bar(int(r["round"]), _num(r["mean_CI"]), color=col, alpha=1.0 if r["_valid"] else 0.3,
              hatch=None if r["_valid"] else "xx")
    b2 = b.twinx()
    b2.step([int(r["round"]) for r in rounds], [_num(r["difficulty"]) for r in rounds], where="mid", c="k")
    b2.set_ylabel("computer force")
    b.set_xlabel("round")
    b.set_ylabel("mean CI")
    b.set_title("Rounds: mean CI (green = you won, red = computer won, faded/hatched = invalid), line = difficulty")

    c = ax[2]
    for band, col in (("theta", "#4361ee"), ("alpha", "#2a9d74"), ("beta", "#e76f51")):
        v = np.array([_num(w[band]) for w in win])
        c.plot(t, np.log(v), c=col, lw=0.8, label=f"ln {band} power")
    c.set_xlabel("session time (s)")
    c.legend(fontsize=8)
    c.set_title("Band powers (clean windows)")
    fig.tight_layout()
    fig.savefig(d / "summary.png", dpi=110)
    plt.close(fig)


def simulate(out: Path, n_rounds: int = 8, seed: int = 0) -> Path:
    """Headless session with the --sim generator: calibrate at rest, then mostly-focus rounds."""
    import tug_common as tc
    d = out / "session_demo"
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    src = tc.SimSource(seed=seed, realtime=False)
    proc = tc.Processor(src.fs)
    wf = open(d / "windows.csv", "w", newline="")
    ww = csv.DictWriter(wf, fieldnames=tc.WINDOW_FIELDS)
    ww.writeheader()
    clock = [0.0]

    def windows(seconds):
        n = int(round(seconds * src.fs))
        res = proc.push(src.generate(n), clock[0] + seconds)
        clock[0] += seconds
        return res

    def row(w, stage, rnd="", **kw):
        r = dict(time=f"{w.time:.3f}", stage=stage, round=rnd, theta=w.theta, alpha=w.alpha, beta=w.beta,
                 emg_ratio=w.emg_ratio, ptp=w.ptp, n_clean_segments=w.n_clean_segments,
                 artifact=w.artifact or "none", f1=w.f1, f2=w.f2, f3=w.f3, CI="", CI_smooth="",
                 player_force="", computer_force="", rope="")
        r.update(kw)
        ww.writerow(r)

    for _ in range(int(6 / tc.UPDATE_S)):
        windows(tc.UPDATE_S)
    src.mode = "rest"
    cal_w = []
    for _ in range(int(tc.CAL_S / tc.UPDATE_S)):
        for w in windows(tc.UPDATE_S):
            cal_w.append(w)
            row(w, "cal")
    cal = tc.Calibration.from_windows(cal_w, tc.DEFAULT_CHANNELS)
    cal.save(d / "calibration.json")
    proc.emg_baseline = cal.emg_baseline
    level = 1
    with open(d / "rounds.csv", "w", newline="") as f:
        rw = csv.DictWriter(f, fieldnames=tc.ROUND_FIELDS)
        rw.writeheader()
        for i in range(1, n_rounds + 1):
            rd = tc.TugRound(i, tc.level_force(level), level, rng)
            while not rd.over:
                src.mode = "focus" if rng.random() < 0.75 else "rest"
                if rng.random() < 0.05:
                    src.inject_emg(2.0)
                for _ in range(8):
                    for w in windows(tc.UPDATE_S):
                        ci, cis = rd.step(w, cal)
                        s = rd.s
                        row(w, "play", i, CI=ci, CI_smooth=cis, player_force=s.player_force,
                            computer_force=s.computer_force, rope=s.rope, ln_emg=w.ln_emg,
                            z_emg=w.z_emg, round_timer=s.t)
                    if rd.over:
                        break
            up = (rd.s.winner == "player" and rd.s.end_reason == "rope"
                  and rd.s.n_clean / rd.s.n_windows >= tc.MIN_CLEAN_TIME_FRAC and level < tc.N_LEVELS)
            rw.writerow(rd.result_row(up))
            if up:
                level += 1
    wf.close()
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", nargs="?")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args()
    if a.demo:
        d = simulate(Path(a.session) if a.session else Path(tempfile.mkdtemp()))
    elif a.session:
        d = Path(a.session)
    else:
        ap.error("give a session folder or --demo")
    print(analyse(d, plot=not a.no_plot))
    print(f"\nSaved {d / 'summary.txt'}" + ("" if a.no_plot else f" and {d / 'summary.png'}"))


if __name__ == "__main__":
    main()
