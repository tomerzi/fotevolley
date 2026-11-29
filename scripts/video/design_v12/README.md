# עיצוב v12 · Design v12

The point as a coaching film: the picture fills the screen and the overlay changes with the play.
Approved by the owner on 2026-11-29 (point 51 of the Graz 2022 final). Design 1 (`../design1/`) is kept as it was.

| TECHNIQUE (paused at a touch) | TACTICS (attack in the air) |
|---|---|
| ![technique](preview_technique.jpg) | ![tactics](preview_tactics.jpg) |

## The three modes

| Mode | When | What is drawn |
|---|---|---|
| LIVE | between touches | names with square, ball trail, thin grid, a small head fan per player |
| TECHNIQUE | 20 frames before a touch and at the pause | the player on the ball: head = fan, chest = plate, knees = rings + arrow, feet = footprints; his distance to the net. At the pause: PREPARATION / CONTACT / RECOVERY with a picture and two numbers each |
| TACTICS | while an attack is in the air | reach of each defender (flight time × 1.8 m/s), open ground tinted on the sand, the spot the ball goes to, distance between the defenders |

Always on: the mode chip (top), a heat map of where each team has been in the point so far (top right; in TACTICS
also the reach circles and where the ball goes), and the touch timeline (bottom). The point ends with a summary card:
touch height, flight time, coverage of the defence by the model, and what to learn.

Live play runs at full speed, TECHNIQUE and TACTICS at half speed; pauses are long (3.8 s) at attacks and at the
last touch, short (2 s) elsewhere. Layers fade over ±5 frames; name tags are smoothed.

Colours: background `#101722`, Israel `#4595FF`, Brazil `#36D9A0`, ball `#F5BC52`, risk / open ground `#FF795F`;
white for every body-direction mark. Font: Inter.

## Body directions (`dirs_v4.py`)

Same method as Design 1's `dirs_v3.py` (Sapiens2 pose of the analysed video; front/back from the feet for the knees,
face flipped only against both shoulders and ball), plus the chest (shoulder line) and each foot with their positions.
"Head" is the direction of the head, not of the eyes. Known limit: a player looking straight up at a ball overhead.

## Run

```bash
python scripts/video/design_v12/design_v12.py OUT.mp4 51
```

```bash
python scripts/video/design_v12/design_v12.py --preview 51 11686 p
```

Needs `video/main_camera_clean_v3.mp4` and `data/pose/sapiens2/sapiens2_pose_v3_00000-13494.csv` (git LFS).
Frames and previews go to `cache/` (not tracked). The reach model is the same uniform circle as in Design 1;
a reach that follows the player's speed and direction, and a 3-D map, are not in this version.
