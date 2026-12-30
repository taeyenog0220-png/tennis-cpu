# Tennis under any sky

A playable one-on-one 3D tennis simulator that ends with a highlight film of that very match.
It is built on laws, not on scenes: a few dials (hour, clouds, rain, warmth, wind, ball, racket ...) go into one world, and flight, bounce, bodies, clothes, light and sound all follow from it.

The physics, the renderers, the sound, the computer opponent and the film direction are written from scratch. Everything runs on the CPU.
No GPU, engine, 3D/physics/rendering library, recorded motion, sound recording or keyframe is used. The bodies and skins of the players come from free scanned and drawn models (see *Players and outside material*). Otherwise it uses only:

- Python and its standard library, and numpy for arrays
- C++ with AVX2, compiled on first use by the clang inside the `ziglang` pip package
- ffmpeg with software x264, to pack the frames into an mp4

| File | Contents |
|---|---|
| `play.cmd` | the game |
| `play_4k.mp4` | 30 seconds of play: two whole rallies seen from behind each player, 3840x2160, 30 fps, silent |
| `keyplay_4k.mp4` | 44 seconds of the game played by key presses against the computer, seen from the camera of the game, with the pressed keys and the score on screen: 3840x2160, 30 fps, silent |
| `highlight_4k.mp4` | 20 seconds with only the key moments of the match: nine cuts, 3840x2160, 30 fps, 600 frames, silent, no text |
| `debug.mp4` | the same shots showing only the simulation: particles, springs, grids |
| `build.ps1` | rebuilds both videos from source |
| `photos/` | pictures taken in the photo mode of the game |
| `cloud/` | how to let free outside computers do the heavy light computation (optional) |
| `src/`, `src/native/` | all source code (Python, C++) |
| `NOTES.md` | wishes, findings and decisions (Korean) |

## Run

Play (on a new computer run `build.ps1` once first; it installs the packages into `lib/`):

```powershell
.\play.cmd
```

Rebuild the film and the debug video:

```powershell
powershell -ExecutionPolicy Bypass -File build.ps1
```

That makes the film in 1280x720 (`highlight.mp4`). The two 4K films are made by `build.ps1 -FourK`; on the laptop below that takes about 35 hours (75 s per picture), so they were drawn by free computers of GitHub with the same source (`.github/workflows/film4k.yml`, see `cloud/README.md`).

If the build is interrupted, add `-Resume` to continue from the last finished frame. `-Spp` sets the samples per pixel, `-Seed` chooses another match.

Check the laws against numbers one can look up (2 seconds), and see the same stroke in every weather:

```powershell
$env:PYTHONPATH='lib'; python src\laws.py
```

You need Windows, Python 3.10 or newer, and a processor with AVX2.

## Controls

The menu offers 1 player against the computer, 2 players on one keyboard, or 3 watching the computer play itself. **L** changes the length of the match.

| | Move | Drive | Flat | Slice | Lob |
|---|---|---|---|---|---|
| Player 1 (near side) | W A S D | F | G | V | B |
| Player 2 (far side) | arrow keys | 1 or , | 2 or . | 3 or / | 4 or M |

- Hold a shot key as the ball comes: the player steps in and swings. Hold left or right to aim. A shot key also serves.
- **TAB** opens the dials; turn them with the mouse while the match goes on. Buttons choose a whole weather (CLEAR NOON, SUNRISE, SUNSET, NIGHT, RAIN, STORM, SNOW, DESERT) and the size of the picture.
- **F11** whole screen. **P** stops time for the photo mode: arrows turn the camera, W and S change the distance, 1 and 2 choose the player, Enter saves a picture in `photos/`.
- When the match ends, its film is made automatically as `highlight_game.mp4`. Esc skips it, stops a match, or quits from the menu.

Options: `--ai`, `--two`, `--demo` skip the menu; `--weather RAIN` starts with a preset; `--size 720|1080|1440` fixes the picture size; `--mute`; `--quality full` renders the film after the match at 32 samples instead of 12, `--quality none` makes no film.

### The dials

Hour, day of the year, latitude, direction of the court, clouds, rain or snow, warmth, humidity, altitude, wind, its direction, gusts, dust, lamps (automatic, on, off), ball (4 kinds), racket (graphite, aluminium, wood, steel), string tension, pace of the weather, pace of the clock, volume.

There is no rain mode or snow mode. The amount that falls is one number; warmth and humidity decide whether it comes down as rain or snow. The same tennis stroke in each weather, from `laws.py`:

| | Lands at | Pushed sideways | Bounces up to | Air |
|---|---|---|---|---|
| CLEAR NOON | 8.31 m | 0.16 m | 1.06 m | 1.171 kg/m3 |
| SUNRISE | 7.70 m | 0.08 m | 0.86 m | 1.226 |
| SUNSET | 8.03 m | 0.16 m | 0.95 m | 1.200 |
| NIGHT | 8.03 m | 0.12 m | 0.97 m | 1.191 |
| RAIN | 8.18 m | 0.40 m | 0.72 m | 1.220 |
| STORM | 9.42 m | 1.13 m | 0.81 m | 1.191 |
| SNOW | 7.72 m | 0.24 m | 0.05 m | 1.263 |
| DESERT | 9.69 m | 0.53 m | 1.23 m | 1.036 |

## Simulation

| What | How |
|---|---|
| World | Sun from date, hour and latitude; air density, speed of sound and evaporation from warmth, humidity and altitude; balances of water, snow and ice on the court; wind that grows with height, is sheltered by the stands and has turbulent gusts |
| Players | 21 point masses and 23 rigid links (racket included) at 600 steps per second, links solved exactly. A controller only applies forces: muscles, swing forces and a ground reaction inside the friction cone. Shoes grip less on water, ice, snow and sand. A swinging leg turns the pelvis back, so the muscles of the trunk tighten against it beforehand; how much is learnt from the turn that was wanted and the turn that came (`brace` in `src/native/body.h`). They let go in the serve. The touch of a foot sets the rhythm of the steps. A leg that trails out straight cannot pass under the body, so the thigh is drawn forward and the knee folds before the foot swings through (`fold`). Knees, elbows and the trunk have limits, solved together with the links; `src/joints.py` counts every violation |
| Swing | The wanted shot is solved backwards for racket position, speed and face angle at contact; feedback forces drive the racket there. No recorded motions. Before a stroke the player rehearses it: copies of the body try different ways of swinging (when to start, how far to take the racket back, where to stand), each computed with the full physics, and the one that hits with the least strain is played (`rehearse` in `src/native/body.h`). Hips turn before shoulders, the turn is let go late, the empty hand opens to the other side and trails the arm; a forehand is chosen only if there is time to step away from the ball. `src/motion.py` compares 27 numbers of the movement with published measurements and with match videos of professionals. The main player serves left-handed, plays a one-handed backhand and slices, and comes to the net |
| Muscles under the skin | 31 on each side of the body: they thicken when they shorten and keep their volume, tighten with effort, and their tendons show only under load |
| Inside the players | Work, breath, heart, tiredness and glare change speed, posture and accuracy, and move the face: straining, panting, blinking, squinting, joy and disappointment |
| Ball | Drag and lift from spin and speed in the air of the moment; the bounce depends on speed, warmth, inner pressure, water and snow; the felt soaks up water; off-centre hits lose speed |
| Sweat and wet clothes | Sweat glands by body region, film, beads, evaporation; soaked cloth is heavier, darker and clings |
| Net, clothes, hair | 97 x 9 mass-spring net under a 420 N cable; position-based cloth on a fixed material clock of 90 steps per second, moved only by the body, wind and weight; hair strands, all moved by the wind |
| Close-ups | Ball shell of 2,562 points against a 16 x 19 string bed, 6-microsecond steps; droplets with gravity and drag; ripples from a wave equation |
| Sound | No recordings. Ball shell, string bed and racket frame ring at their own frequencies, excited by strength and place of the hit. Sound travels at the speed of the day, is swallowed by the air, reflected by ground, walls and stands, muffled by snow, and reaches the two ears differently. Also shoes, breath, grunts, net, rain, wind, lamps, birds and crickets |

## Rendering

**Film: a path tracer (`src/native/film.h`)**

- 4K pictures get 14 paths per pixel and more at edges and hair. Each picture is then cleaned with the two before and the two after it, moved along with the camera and left out where somebody moved. Shadows start from smoothed positions (Hanika 2021), so round skin shows no facets.
- An 8-wide tree with AVX2 whose boxes move during the shutter time; refraction and reflection in drops, reflection in the wet court, soft shadows, depth of field from a thin lens, motion blur, light scattering in haze.
- The sky is computed from scattering in air, ozone, dust and clouds, so sunrise, noon, sunset and night are the same law with another sun.
- Samples are spread evenly inside each pixel; edges get about three times as many as flat areas, noisy tiles more. An own noise filter, bloom and a film curve follow.
- Things thinner than a pixel (rain, snow, seams, stripes) are not left to chance: the share of the pixel that they cover is computed.
- Hair scatters light like a fibre: reflection, light through it, and light reflected inside it.

**Game (`src/native/game.h`, `relight.h`)**

- How light travels between sky, lamps, court, stands and trees is measured once and stored as transport coefficients. They hold for every hour and weather: the game multiplies them with the sky of the moment, so turning a dial relights the stadium at once.
- Players, rackets, ball, their shadows and their reflections in the wet court are ray-traced in every picture, 1 to 4 new samples per pixel and more along edges, carried over along the motion. The number adapts to hold the frame rate.
- Racket strings are about six times thinner than a pixel, so their coverage is computed instead of sampled.
- Rain, snow, footprints, ripples and hot shimmering air are computed live.

## Players and outside material

The bodies of the players are a scanned human mesh, driven by the bones of the simulation. Faces and skin are blends of several characters, reshaped in `src/beauty.py`; nobody real is depicted. Hair, clothes, shoes and rackets are made by the code.

| Material | Source | Licence |
|---|---|---|
| Body mesh, pose correctives, face shapes | Meta Momentum Human Rig (MHR) | Apache-2.0 |
| Skin pictures and face shapes | Microsoft Rocketbox: Sports_Male_04, Sports_Male_02, Male_Adult_09, Sports_Female_01, Female_Adult_13 | MIT |

`src/human.py` fits the mesh to the bones, `src/skin.py` paints it, `src/wrap.py` moves a downloaded character onto the same mesh.

## Measured

With the present players: 56 s of play at 1280x720 ran at 32.5 pictures per second, slowest second 32.3, none below 30. With the rehearsed strokes of 30 December: 32.0 per second over 56 s, five seconds near the end below 30 (slowest 26.8). On a laptop still hot from other work it was 18 to 25, and the earlier version was just as slow then (24.8). With the steadier body (`brace`, `fold`) the picture rate has not been measured yet; the simulation alone costs about 2 % more than before (644 against 630 ms of one core per second of play, on a busy laptop). The longer runs below were measured with the former players.


Laptop with an Intel i5-1240P (12 cores, 16 threads) and 16 GB RAM, plugged in.

**Game at 1280x720** (whole matches played by a script, all kinds of weather, picture rate held at 32.5 per second):

| Match | Average | Seconds below 30 | Slowest second |
|---|---|---|---|
| 1 player, 3 min 10 s | 31.6 fps | 22 of 185, all but one after 2 min 40 s | 23.6 fps |
| 2 players, 2 min 35 s, with a stop in the photo mode | 30.8 fps | 32 of 148 | 22.2 fps |

**The goal of never falling below 30 is not reached on this laptop.** It holds for the first two to three minutes. Then the laptop lowers its own clock (measured: from 191 % to 73 % of the nominal clock within two and a half minutes), and the rate falls to 22 to 29 fps for a while. The game answers by taking fewer samples. The physics never slowed down in any of these matches.

**Film** (match seed 26, won 5 to 1): 600 frames, 32 samples per pixel and more in noisy tiles, 10,551 s, about 17.6 s per frame. The whole build, with match, cloth, water and debug video (62 s), took 10,701 s = 2 h 58 min. That is within the limit of 3 hours, but only by a minute and a half: the processor was hot throughout, and with other programs running it can take longer. `-Spp 24` leaves more room.

That measurement is of an earlier version and match; the film build has not been timed again since the bodies, clothes and contact laws changed.

**4K films** (match seed 68, won 5 to 2): 1500 pictures at 14 paths per pixel and more, 51 jobs on free computers of GitHub (one for the simulation, 50 for the pictures), 3 h 24 min from start to end, 48.4 hours of machine time. The longest job took 91 min. `highlight.mp4` in this folder is the 4K highlight made smaller, not a separate render.

**Light of the stadium** (once per picture size, already done): 38 s for 720 lines and 113 s for 1080 at 768 samples, 146 s for 1440 at 512.

## A match played by written key presses

`src/keyplay.py` plays a match against the computer from a file of key presses (`src/keys/match7.txt`: from, to, key). The keys are read 100 times a second and mean the same as in the game. The file was written by an AI (Claude) while playing: time stood still between two decisions, the positions and the path of the ball were read as numbers, and no key was pressed sooner than 0.2 s after the opponent's hit. Lost points were not replayed after the final start, but the film shows only the three points that were won of the five played by then.

```
python src/keyplay.py src/keys/match7.txt --seed 7 --until 112 --save build/match_keys.npz
python src/highlight.py build/match_keys.npz keyplay_4k.mp4 --film game --size 3840x2160 --join --keys src/keys/match7.txt
```

The second line puts finished pieces together (`--piece` makes them, or the workflow `film4k` with `only = game:0-43` and `data = data-game`) and draws the keys and the score over them (`src/keyshow.py`). The 1335 pictures were drawn with 20 paths per pixel by the workflow in 3 h 51 min (44 pieces, 61 machine hours); joining them takes a few minutes on the laptop.

## Heavy computation outside this computer

The slow part, measuring how light travels, can be done by free outside computers beforehand; the game then only reads the result, so the network does not delay a picture. The steps are in `cloud/README.md`.
Without it this computer measures the light itself. The files now in `build/` were measured here.
Live pictures from outside are not built yet. The round trip to servers in Seoul was measured at 8 to 10 ms, less than the 28 ms it takes to draw a picture here, so it is possible in principle; see `NOTES.md`.

## Remaining shortcomings

**Picture**

- It does not reach the look of a photograph. Close up, skin, hair and above all the face are recognisably computer-made.
- Very faint noise is removed by a filter, so the film is not free of filtering. Light that a drop far from the lens gathers on the ground is limited, which weakens such patterns.
- Trees do not sway, no leaves blow about, breath is not visible in the cold, and there are no drops on the lens. There are no spectators.
- Clouds dim the sun as they pass but throw no moving shadow edges on the court. The moon is only an even glow.
- Rain close to the camera can draw long streaks. Water and glass focus no light patterns.
- In the game the far player is small, and the ball is drawn 20 % larger so it can be seen.

**Physics**

- The body still steps more often than athletes do (4.6 against 3.3 steps a second in motion capture of basketball defence from the free CMU database), turns the hips more (107 against 65 degrees a second between strokes) and runs with the feet a little too far behind (10.6 against 3.5 cm). About one forehand in ten is hit with an arm that is almost straight.
- Balance and trunk rotation get direct help from the controller. At contact, most of the error in racket face and speed is corrected, as a stand-in for the last adjustment of the wrist.
- Muscles shape the skin and tire, but the joints are moved by forces, not by the muscles themselves. Fingers do not move one by one.
- Cloth misses its own targets. Around six strokes of each player, 0.6 % (him) and 0.2 % (her) of the points of the clothes lie more than 2 mm inside the body, the deepest 29 and 43 mm, most of them in the closed armpit. The worst single thread stretches by 124 to 126 % on average (the goal was 6 %), and hems flutter by 2 to 3 mm. At rest it is still within half a second.
- Of about 548,000 samples per joint in ten matches, 41 passed a limit: 37 of them the twist of the trunk in one backhand (at most 100 degrees, the limit is 60).
- Nine of ten points end with a winner, far more than in real tennis.
- Body, limbs, head and racket are solid to each other. In the match of the films (20,342 moments) nothing lies deeper than 18 mm inside anything else, and no more than 0.02 % of the moments show more than 5 mm. Measure it with `python src/touch.py build/match.npz`. The two players and the furniture are not solid to each other.
- Sweat, wet cloth and splashes are simplified laws with chosen constants.
- A ball hardly bounces in deep snow, so serves there are nearly always aces.
- The two close-ups start from the match's impact but are simulated separately.
- No lets, no tie-breaks and no sets: a match goes to a number of games.
- Three of 27 movement numbers miss the professionals: the racket head reaches 25.8 m/s in a forehand instead of 33 (a hard stroke in the laboratory), the elbow is almost straight (7 degrees instead of 20) when a serve is hit, and 14 % of forehands are hit with a nearly straight or wrapped arm. The racket still gains most of its speed in the last twentieth of a second. Points now last 7.2 strokes between two computer players (84 points in 18 matches), on the professional tour about 3.2: since their feet no longer stick to the ground after braking, both reach nearly everything.
- Players start slowly: 0.6 to 0.75 s for the first metre and 1.75 s for five metres sideways, slower than professionals.
- The simple body used far from the camera, and in the game, can show skin through the shirt when an arm is thrown up in a serve. The detailed body of the 4K films does not.
- `play_4k.mp4`, `highlight_4k.mp4`, `highlight.mp4` and `debug.mp4` were made before the players learned to rehearse their strokes: they show the older, slower swing and the narrower stance.

**Speed**

- Cleaning the noise out of the 4K pictures leaves the court and the cloth a little soft and paint-like when seen from very near.
- The frame rate depends on the heat of the processor; after two to three minutes it falls below 30 for a while (see Measured).
- 1080 and 1440 lines do not hold 30 pictures per second for long on this laptop; the automatic size then steps down to 720.

**Not tested**

- Play was tested by a script pressing the keys, not by people at the keyboard. The sound was checked by its numbers, not by listening.
- Other computers were not tested.
