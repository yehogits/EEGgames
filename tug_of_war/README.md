# EEG Tug-of-War

![Game screen](images/screen_play.png)

A tug-of-war against the computer. Your EEG concentration index (CI) from two forehead
electrodes sets how hard you pull. The index is computed exactly as in your spec:

* every 0.25 s: last 5 s of the two channels, mean removed, zero-phase 1–45 Hz Butterworth (order 4)
  + 50 Hz notch (Q 30); last 3 s analysed
* five 1-s segments (50 % overlap); a segment is dropped if its ptp is > 150 µV (blink/movement)
  or < 0.5 µV (flat); Hann + rfft PSD (density), averaged over channels, then over clean segments
* theta 4–8, alpha 8–13, beta 13–25, EMG 30–45, total 1–45 Hz (trapezoidal integration)
* window invalid if FLAT (max ptp < 0.5 µV), BLINK (< 2 clean segments) or EMG:
  EMG/total > 0.35 (hard limit), **or** z_EMG > 2.5, where z_EMG is ln(EMG 30–45 Hz power)
  relative to its mean/SD during the REST calibration (stored in the calibration JSON)
* f1 = ln(β/α), f2 = ln(β/(α+θ)), f3 = ln(β/θ); z-scored against a 90 s rest baseline
  (≥ 60 clean windows, σ with ddof=1, floor 0.001)
* CI = 0.45·z1 + 0.35·z2 + 0.20·z3; EMA τ = 2 s on clean windows only, reset each round
* player force = clip(CI_smooth, −3, 3); computer force = level force (table below) + Ornstein-Uhlenbeck wobble
  (τ 4 s, SD 0.15); rope += 0.07·(player − computer)·dt; rope frozen during artifacts;
  rounds up to 60 s of **valid** time (the round timer pauses while the window is invalid),
  then whoever has the rope on their side wins; a round with less than 60 % clean windows is
  marked `valid = False` in rounds.csv (and doesn't level you up)

All constants live at the top of `tug_common.py`.

**Added on top of the spec:**
- a **retro pixel-art look** (see *Look* below): presentation only, the signal path, timing and logs are unchanged;
- a **signal-check screen** that opens first, so you can see the game is really receiving your EEG;
- **10 levels**: only the computer's force changes; your signal and CI are untouched (see *Levels*);
- an LSL marker stream (`TugOfWar_Markers`) so LabRecorder can align events with the EEG;
- **two extra live plots under the green CI line** (last 30 s):
  - *components*: z1 = ln(β/α), z2 = ln(β/(α+θ)), z3 = ln(β/θ), each smoothed with the same EMA as the
    green line; the legend shows each one's weighted contribution (weight × z). Because the EMA is
    linear, 0.45·z1 + 0.35·z2 + 0.20·z3 of the plotted lines equals the green line exactly;
  - *waves*: θ 4–8, α 8–13 and β 13–25 Hz band power per window (µV², log scale, not smoothed),
    blank during artifact windows.

Calibration detail: the EMG baseline is measured in two passes. First ln EMG mean/SD from the rest
windows that pass FLAT, BLINK and the 0.35 ratio; then rest windows with z_EMG > 2.5 are also
dropped before μ/σ of f1–f3 are computed (and the 60-clean-window minimum is checked).
Calibration files from v2 have no EMG baseline: the game then uses only the 0.35 limit and
asks you to recalibrate (B).

## Muscle (clench) handling

Jaw clenching and frowning add broadband EMG that reaches the beta band, so tensing the face used
to pull the rope. Three things now prevent that:

* **Muscle meter on the raw signal.** In parallel to the 1–45 Hz path, the same 3 s window is taken
  with only its mean removed (no band-pass), and `L_hf` = ln power in a high band with almost no
  brain signal is computed per channel. The band follows the sampling rate (`hf_band()` in
  `tug_common.py`): fs ≥ 250 → 70–110 Hz without 97–103 Hz (100 Hz mains harmonic);
  180 ≤ fs < 250 (Ganglion, 200 Hz) → **60–95 Hz**; fs < 180 → 30–45 Hz with a printed warning (weak).
  The old 30–45 Hz gates are still there, but they sit after the band-pass and barely see muscle.
* **Clench step in the calibration** (57 s, every calibration), guided on screen in two parts:
  6 s relaxed, part 1 = 3 × (clench jaw 5 s / relax 4 s), then a 6 s **switch** screen announcing
  the change of task (face relaxed; left out of the fit), part 2 = 2 × (frown 5 s / relax 4 s).
  While relaxing, the screen says what comes next ("next: clench your jaw (2 of 3)"). When it is
  over the game **stops** on a summary of the muscle model and waits for SPACE before the 90 s
  rest, so the two parts don't run into each other (B there starts the calibration over). From it, per
  channel, a robust (Huber) fit ln β = a + k·L_hf on 1 s segments; k is clamped to 0–1.5 and set to
  0 (gate only, reason shown and printed) if R² < 0.3 or the clench raised L_hf by less than 2 × MAD.
  The rest median and MAD of L_hf come from the clean windows of the 90 s rest (the 4 s relax
  phases are too short for 3 s windows); threshold = median + 3·1.4826·MAD. All of it is saved in
  the calibration JSON under `muscle`.
* **Correction, then gate.** β is corrected before it enters f1–f3, in calibration and online:
  ln β_clean = ln β − k·max(0, L_hf − median), per channel. A window is EMG (rope and timer frozen,
  as before) when L_hf is above threshold on any channel, and the gate opens only after 1.0 s below it.

The player sees a small **face** meter under the scene (`muscle`, 0–1 = how far L_hf is from the
rest median to the threshold) and a **RELAX YOUR FACE** banner above 0.6, before the rope freezes.
`windows.csv` has new columns: `beta_raw` (before correction; `beta` is corrected), `ln_hf_a`,
`ln_hf_b`, `muscle`, `hf_gate`. Old calibration files still load: the game then runs as before
(no muscle gate or correction) and asks you to recalibrate.

Options: `--emg-channels N ...` adds channels used only for the gate (for example electrodes near
the jaw or behind the ears); `--beta-band 13-20` narrows beta (default `13-25`).

### Clench test

```bash
$PY clench_test.py            # live: 30 s rest / 3 × (10 s clench, 10 s relax) / 30 s mental task
$PY clench_test.py --sim --fast               # without a headset
$PY clench_test.py --session sessions/clench_test_<time>     # re-analyse a recording
$PY clench_test.py --xdf file.xdf             # LabRecorder file (needs pyxdf)
$PY test_muscle.py            # synthetic unit tests at 200 and 256 Hz
```

Calibrate in the game first; the live test uses `sessions/calibration_latest.json`. It reports, for
the uncorrected index, the corrected index and the index as the game uses it (corrected + gate):
focus in clench − rest (target about 0), task − rest (should stay above 0) and Spearman r between
focus and L_hf (target |r| < 0.1).

## Look

The window is drawn like an old arcade game: forest arena, pixel characters, a top bar with the two
force bars and the round timer. The player is "Pixel Roy"; the computer is a robot. What the
drawing means:

* the whole line-up slides with the rope (the red flag is the rope position); you win when the flag
  reaches your side, at which point the computer has been dragged onto the centre line;
* poses follow the forces: both lean back and **pull** while the forces are within 0.15 of each other;
  otherwise the weaker side is drawn **being dragged** forward (the rope moves with player − computer
  force). After the round the rope drops: when the robot wins it raises a fist and Roy hangs his
  head; when you win, Roy pumps his fists and the robot slumps, visor dark and smoking;
* the characters step while the rope is live and freeze (pose and animation) during an artifact
  window, exactly when the rope and the round timer freeze;
* the force bars are still -3..+3 with zero in the middle, and each one **fills towards its owner's
  side** when that side pulls harder (the number next to it is the raw value, as before);
* the calibration screen is deliberately static (a fixation square and a countdown), so the rest
  baseline is not recorded while something moves on screen;
* the three plots are unchanged apart from colours.

### Intro

![EE GAMES intro](images/screen_intro.png)

The game opens with a 6.5-second **EE GAMES** splash, a sound logo in the spirit of a sports-game
intro: a deep wind gust, a trailer voice ("E. E. GAMES. It's all... in the brain."), and a second
gust to close. The letters pop in as they are said, over a brain-wave line that spikes with each word.
Any key skips it (Q still quits), `--no-intro` turns it off. The sound is
`assets/ee-games-intro.wav`, played with Qt Multimedia (part of PyQt6); if the file or an
audio device is missing the intro just runs silent. The EEG is already streaming and being
logged during the intro.

Drawing helpers are in `tug_retro.py`, assets and their credits in `assets/`. If `assets/` is missing
the game still runs with plain blocks and the default font.

## Files

| File | What it does |
|---|---|
| `tug_game.py` | The game window: signal check, calibration, rounds, display, logging |
| `tug_retro.py` | Pixel-art drawing helpers: sprites, pixel font, panels, forest, rope (no game logic) |
| `tug_common.py` | Signal processing, CI, calibration, rope/computer logic, `--sim` generator (no GUI) |
| `tug_analyze.py` | Session summary (`summary.txt` + `summary.png`); `--demo` simulates a session |
| `clench_test.py` | Clench test: does tensing the face still raise the index? (live, `--sim`, or a recording) |
| `test_muscle.py` | Unit tests of the muscle meter, clench calibration and correction (synthetic signals) |

## Setup on Ubuntu (copy-paste)

```bash
cd ~/BCI_Workshop_2026/projects
git clone https://github.com/yehogits/EEGgames.git
cd EEGgames/tug_of_war
PY=~/BCI_Workshop_2026/.venv/bin/python      # or any Python with requirements.txt installed
```

### Try it without the headset

```bash
$PY tug_game.py --sim
```

Press **M** to switch the simulated brain between rest and focus. Calibrate in rest, then press
M during a round to watch your force rise. Press **J** to inject a 2-second muscle burst
(20–95 Hz): the window turns EMG, the rope freezes and the round timer pauses.

### Play with the Ganglion

1. Electrodes on, as in Uri's manual (one above each eyebrow, REF and GND on the earlobes).
   In **OpenBCI GUI** connect the Ganglion and start the data stream.
2. In OpenBCI GUI open **Networking**, set Protocol = **LSL**, Stream 1 Data Type = **TimeSeriesRaw**,
   press **Start LSL Stream**.
3. Run the game:

   ```bash
   $PY tug_game.py                    # uses channels 2 and 4
   $PY tug_game.py --channels 1 2     # if your electrodes are on channels 1 and 2
   ```

4. **Signal check** (first screen): you should see "Receiving 'obci_eeg1': 200 samples/s" in green
   and live traces for all 4 channels. The two used by the game are highlighted, and each should say OK.
   Test it: blink 3 times (the game-window line turns BLINK), clench your jaw (EMG), then relax (clean).
5. SPACE → calibration instructions → SPACE → 57 s clench step (follow the screen: jaw ×3, a switch
   screen, frown ×2) → the game stops → SPACE when you are ready → 90 s of rest. If fewer than 60
   windows are clean, it asks you to check the electrodes and calibrate again.
6. SPACE starts each round. Keys: **SPACE** start, **B** recalibrate, **L** load calibration, **Up/Down** level, **C** signal check (between rounds),
   **Q** quit.

Optional: in **LabRecorder** press *Update*, tick `obci_eeg1` and `TugOfWar_Markers`, and record.

**Calibration is saved and reloaded automatically.** Every successful calibration is written to
`sessions/calibration_latest.json` (loaded automatically the next time you start the game) and to a
dated copy in `sessions/calibrations/`. In the game, **L** opens a file picker to load any saved
calibration, **B** recalibrates. Recalibrate after re-gelling or moving the electrodes: the
baseline belongs to that placement. `--fresh` starts without loading anything,
`--calibration FILE` loads a specific file.

### Levels

Only the computer's force changes between levels. Your force is your CI_smooth clipped to ±3, so:

| Level | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| computer force | −3.50 | −2.72 | −1.94 | −1.17 | −0.39 | +0.39 | +1.17 | +1.94 | +2.72 | +3.50 |

* **Level 1 can't be lost**: the computer pulls at −3.5, below your lowest possible force (−3), so the
  rope always drifts to your side (within about 45 s even if your CI is at −3 the whole time).
* **Level 10 can't be won**: +3.5 is above your highest possible force (+3).
* In between, the steps are equal (0.78). Level 5–6 is around your rest level (CI 0); level 6 needs you
  to stay about 0.4 rest-SDs above rest on average.
* Winning by pulling the rope all the way (in a valid round) takes you to the next level; losing keeps
  you on the same level. **Up / Down** between rounds moves you a level; `--start-level N` starts at N.
* The ±3.5 ends and the number of levels are constants at the top of `tug_common.py`.

### Analyse

```bash
$PY tug_analyze.py sessions/session_<time>     # Tab completes the name
xdg-open sessions/session_<time>/summary.png
```

## Logs (in `sessions/session_<time>/`)

* `raw_eeg.csv`: **every raw LSL sample**, all channels, unfiltered, with its timestamp
  (`lsl_time`, this computer's LSL clock; OpenBCI's timestamps are clock-synced and de-jittered)
* `events.csv`: markers on the same clock: session start/end, calibration start/end (ok/failed),
  round start/end (winner, timer, wall time, valid/INVALID), and --sim M/J presses
* `windows.csv`: one row per 0.25 s window, in every stage: time (same clock), stage, round, θ, α, β,
  emg_ratio, ptp, n_clean_segments, artifact, f1, f2, f3, CI, CI_smooth, player_force,
  computer_force, rope, ln_emg, z_emg, round_timer, z1, z2, z3 (components) and z1_smooth, z2_smooth,
  z3_smooth (the plotted, smoothed components; in rounds only)
* `rounds.csv`: round, winner, end_reason (rope/time/quit), duration_s (round timer = valid time),
  wall_duration_s, valid, mean_CI, mean_CI_smooth, pct_clean_windows, difficulty (= computer force of the level), level, level_up
* `calibration.json`: μ and σ of f1–f3, EMG baseline (emg_mu, emg_sd), clean-window counts, channels

To re-analyse offline, load `raw_eeg.csv` and cut it with the times in `events.csv`, e.g. in Python:
`raw = np.genfromtxt("raw_eeg.csv", delimiter=",", names=True)`. If you also record with
LabRecorder, the XDF contains the same EEG plus the `TugOfWar_Markers` stream.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--channels A B` | 2 4 | Ganglion channels (1-based) |
| `--stream NAME` | first EEG stream | LSL stream name, partial match |
| `--calibration FILE` | latest | load a specific saved calibration |
| `--fresh` | off | don't auto-load `sessions/calibration_latest.json` |
| `--start-level N` | 1 | level to start at, 1–10 (Up/Down in game) |
| `--emg-channels N ...` | none | extra channels (1-based) used only for the muscle gate |
| `--beta-band` | 13-25 | beta band in Hz: `13-25` or `13-20` |
| `--sim` | off | simulated EEG; M toggles rest/focus, J injects a 2 s EMG burst |
| `--no-lsl` | off | no LSL marker stream |
| `--no-intro` | off | skip the EE GAMES intro (logo + sound) |

Tested in the cloud with the `--sim` generator and with a simulated `obci_eeg1` LSL stream
(4 channels, 200 Hz, one channel flat), including the "no data" warning when the stream stops,
the J burst (caught by z_EMG while the 0.35 ratio alone missed it), the paused timer and
invalid-round marking.
The muscle meter, clench step and clench test were tested the same way (synthetic signals and
`--sim`), not with real EMG.
Not yet tested with a real Ganglion.
