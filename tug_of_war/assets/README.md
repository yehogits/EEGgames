# Assets

| File | What | Credit |
|---|---|---|
| `roy-idle.png`, `roy-wave.png`, `roy-sit.png`, `roy-face.png` | The player character ("Pixel Roy") | Roy Carmelli, from his portfolio (roy-carmelli-portfolio.vercel.app), used with his permission |
| `roy-pull-1.png`, `roy-pull-2.png`, `roy-drag.png`, `roy-down.png` | Pixel Roy pulling (2 frames), being dragged, defeated | Roy Carmelli |
| `robot-idle.png`, `robot-pull-1.png`, `robot-pull-2.png`, `robot-drag.png`, `robot-win.png`, `robot-face.png` | The computer opponent: idle, pulling (2 frames), being dragged, victory, HUD portrait | Roy Carmelli |
| `forest.png` | Forest backdrop | Roy Carmelli, same source |
| `PressStart2P-Regular.ttf` | Pixel font (Latin subset) | Copyright 2012 The Press Start 2P Project Authors (cody@zone38.net), SIL Open Font License 1.1, https://openfontlicense.org |

The pose sprites were cut from upscaled images on a magenta background: each image was sampled
back to its own pixel grid (Roy ~9.4–11.2 px per sprite pixel, the robot 7.5), the magenta and the
pink fringe on the outlines removed, and the result cropped. Because the source images use
different pixel densities, `POSES` in `tug_retro.py` gives each pose a size factor (so Roy's body is
the same size in every pose and the robot is a bit taller than him), plus per-frame anchors: the
body's centre over the feet and the hand that holds the rope. Every pose faces right; the player is
drawn mirrored.
