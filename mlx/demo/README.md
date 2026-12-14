# Demo: the same prompt decoded three ways, and the confidence gate

`race.html` has two tabs (arrow keys switch them; `race.html#gate` opens the second):

- **Race**: a side-by-side replay of plain decoding, copy drafts and the three-level decoder (setting 2:2:7,
  stock drafter) on one prompt. It can be screen-recorded or left looping. Data: `demo_data.js`.
- **Gate**: the final result. Fixed three levels (3:2:7, stock drafter) against three levels with the
  confidence gate (`model/out/policy/policy_m3pro_mg_gate.json`) on one held-out problem, plain decoding as a
  reference bar, the running gate/fixed ratio, and one mark per cycle showing the gate's decision. Data:
  `gate_data.js`.

## Make it (on the M3 Pro)

Plug the laptop in, turn Low Power Mode off and close other heavy apps. From the repository root:

```bash
zsh mlx/demo/record.sh
```

This takes about 2 minutes after the models load. It runs the three decoders one after another on prompt
`m7` for 1,200 tokens, then plain decoding again as a check, and writes `demo_data.js` next to `race.html`.
The last lines it prints are the speedups in this recording and whether the two plain runs agree within 3%;
if they do not, record again.

Other prompts and lengths: `ID=m4 TOKENS=2000 zsh mlx/demo/record.sh`, or
`zsh mlx/demo/record.sh --prompt "your own question"`.

## Record the Gate tab (on the M3 Pro)

```bash
zsh mlx/demo/record_gate.sh                                  # aime-2024-I-10, cap 2,000 tokens: about 4 minutes
ID=lcb-abc387_b TOKENS=1500 zsh mlx/demo/record_gate.sh
```

It runs `decoder.py` with the same arguments as `run.sh` (plain, fixed 3:2:7, the gate policy, plain again)
on one problem, then `record_gate.py` turns the decoder's per-cycle log (`--runs`) into `gate_data.js`; no model
is loaded for that step and `decoder.py` is not changed. The last line prints gate/fixed and the plain drift:
if the two plain runs are more than 3% apart, record again. The raw runs stay in a temporary folder (or
`RAW=<dir>`). The kept recording is aime-2024-I-10 (plain drift x0.998, gate/fixed 1.073); lcb-abc387_b was
also recorded (1.087) but its plain runs drifted x0.947, so it was not kept.

What the strip under the gate lane shows: a cycle that stopped after one pass is a circle placed by its
logged margin (below the threshold line, by the rule); a cycle that took a second pass is a triangle in the
band above the line. The log keeps only the last pass's margin, so a two-pass cycle's first-pass margin is
known to be at least the threshold but its value is not shown. Filled marks: the full model accepted every
drafted token; hollow: it rejected one.

## Play it

Open `mlx/demo/race.html` in a browser (double-click it) and press **Start** or the space bar. Tick
**loop** to leave it running. To make a video, start a screen recording first (Cmd+Shift+5 on a
Mac), make the browser full screen, then press the space bar.

## Share it

GitHub Pages (`.github/workflows/demo-pages.yml`, on pushes to `main`) serves `race.html` as `index.html`
with `demo_data.js` and `gate_data.js` at https://arevalomarco.github.io/copy-draft-verify/ (`#gate` for the
Gate tab).

`demo_data.js` and `gate_data.js` hold the whole recordings, so the replay runs on any computer without the
models.

## What it shows

- Three lanes fill with text at the speed each decoder ran at on this machine.
- Each token is coloured by where it came from: a copy of earlier text, the small model, or the full model.
- When a lane finishes it shows its tokens per second, its speedup over plain decoding in this recording,
  and the share of its tokens from each source.

## How to read it

- It is a replay. The decoders were timed one at a time, because running them at once on one GPU would slow
  all three. The page plays the recorded timings back together.
- It is one prompt, so its speedup differs from the mean over the 8 development prompts (1.54x for 2:2:7 in
  `../out/decoder3_auto.md`; on `m7` the measured three-level speedup was 1.88x, the highest of the 8).
- The three texts start the same and can drift apart later. Each is still the full model's own sample, but a
  pass that checks several tokens rounds slightly differently from a pass that writes one.

`record.py` uses the same loops as `decoder.py`, with a clock reading at every commit.
