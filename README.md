# EEG games

Neurofeedback games for the OpenBCI Ganglion (via OpenBCI GUI → LSL), made during the
BIU BCI Workshop 2026.

| Game | What it is |
|---|---|
| [tug_of_war](tug_of_war/) | Tug-of-war against the computer: a frontal-EEG concentration index (β vs α/θ, z-scored against your own rest calibration) sets how hard you pull. 10 levels, from unlosable to unwinnable. |

## Install

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python tug_of_war/tug_game.py --sim     # try it without a headset
```

On Ubuntu, PyQt6 may also need `sudo apt install libegl1`.
