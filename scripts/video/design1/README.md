# עיצוב 1 · Design 1

Presentation video of footvolley points with all the collected data drawn on the play.
Approved by the owner on 2026-11-29 (point 51 of the Graz 2022 final).

![Design 1, point 51, paused at Franklin's foot set](preview.jpg)

## How to read it

| On screen | Meaning |
|---|---|
| White grid on the sand | the 9 fixed squares of each half (L1–L9, R1–R9) |
| Softly tinted square | the square the player stands in (blue Israel, green Brazil) |
| Dashed line to the net | the player's distance to the net, in metres |
| White beam from the head | where his eyes look |
| Two rings on the knees + arrow | where his knees point |
| Number at a beam | degrees away from straight at the net (0° = facing the net) |
| Circles on the map (top right) | the ground each player can reach: flight time of the attack × 1.8 m/s, 1 s when no attack |

The video pauses at every touch and every layer stays on. The panel shows coverage (m² and % of the half),
a table of all four players and a legend; the strip below shows what is on screen, the touches of the point,
and the last touch with a zoom (knee angles, trunk lean) and its numbers.

Colours: colour only means team (blue `#5B9DFF` Israel, green `#3DDC97` Brazil); white is every measurement;
red only for a ball that lands in open ground.

## Body directions (`dirs_v3.py`)

Computed straight from the Sapiens2 pose of the analysed video (v3 frames, no frame mapping); front/back fixed by
anatomy, not by the pose's left/right labels (which swap when a player has his back to the camera):

- **knees**: perpendicular to the line between the knees; front/back taken from the feet (heel → big toe);
  the feet direction is used when the knee line can't say much (lunge, knees one behind the other).
- **face**: from the midpoint of the ears to the nose; flipped only when it points more than 110° from the
  shoulders and more than 100° away from the ball.
- smoothed over 5 frames; gaps up to 4 frames bridged.

Checked by eye on point 51: where this and the old `body_direction_full_match.csv` disagreed, this one matched the
video in nearly every frame looked at. Known limit: a player looking straight up at a ball overhead.

## Run

```bash
python scripts/video/design1/design1.py OUT.mp4 51 52
```

```bash
python scripts/video/design1/design1.py --preview 51 11686 t
```

Needs `video/main_camera_clean_v3.mp4` and `data/pose/sapiens2/sapiens2_pose_v3_00000-13494.csv` (git LFS).
Frames and previews go to `cache/` (not tracked).

Files: `design1.py` (layout, layers, video), `dirs_v3.py` (face and knee directions), `point_show.py`
(loads a point: boxes, ball, positions, touches), `point_layers.py` and `point_smart.py` (touch panel, what to show
when), `dir_duo.py` (light beams).
