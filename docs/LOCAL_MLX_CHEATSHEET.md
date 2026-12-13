# Cheatsheet: run a video project with local MLX models

OpenMontage is driven by an AI agent (Claude Code) working in this repo. You describe the
video; the agent runs the pipeline and stops at approval gates. There is no "new project"
button anywhere.

## 1. One-time setup

```bash
make setup                      # venv + requirements (or: python -m venv .venv && .venv/bin/pip install -r requirements.txt)
```

Put your model locations in `.env` (see the top of `tools/local_mlx.py` for the full list):

```bash
MLX_FLUX_MODEL=/path/to/flux2-klein-4b-mflux-q4      # or leave unset to download from Hugging Face
MLX_LTX_BIN=/path/to/ltx-2-mlx/.venv/bin/ltx-2-mlx
MLX_LTX_MODEL=/path/to/ltx-2.3-mlx-q4
MLX_LTX_GEMMA=/path/to/gemma-3-12b-it-4bit
MLX_KOKORO_DIR=/path/to/kokoro                        # kokoro-v1.0.onnx + voices-v1.0.bin
MLX_AUDIO_PYTHON=/path/to/kokoro/.venv/bin/python     # python 3.11/3.12 with kokoro-onnx + soundfile
MLX_SA3_DIR=/path/to/stable-audio-3/optimized/mlx     # sound effects + music
```

Check what the agent will see:

```bash
make preflight
```

## 2. Run a project

1. Open this repo in Claude Code.
2. Send a prompt (template below).
3. Approve at each gate: **proposal -> script -> scene plan -> assets -> final video**.
4. Find the result in `projects/<project-id>/renders/final.mp4`.

Watch it live (optional):

```bash
.venv/bin/python -m backlot open                              # board on localhost
.venv/bin/python -m backlot serve --host <your-lan-ip> --port 4750   # reachable on your LAN, no password
```

## 3. Prompt template (makes the agent ask which tools to use)

> Make a **[length]** explainer about **[topic]** for **[audience]**.
> Before you start, run preflight and show me the capability menu: what is available for
> images, video clips, narration, sound effects, music and composition. Recommend one
> option for each, tell me the cost and time, and wait for my choice before generating anything.

Shorter version, when you already know:

> Make a 30-second explainer about [topic]. Local models only: `local_flux_image` stills,
> `local_ltx_video` for 1-2 short clips, `local_kokoro_tts` narration, `local_sa3_sfx` effects,
> `local_sa3_music` music. Render with HyperFrames.

## 4. Tools you can ask for

| Need | Tool | Notes |
|---|---|---|
| Stills | `local_flux_image` | FLUX.2 Klein 4B. About 10-60 s each. Pass `reference_image_path` to edit an image. |
| Video clips | `local_ltx_video` | LTX-2.3. Slow: about 7-8 min per clip. `num_frames` must be 8k+1 (97 = 4 s at 24 fps, 145 = 6 s, 193 = 8 s). Image-to-video via `reference_image_path`. |
| Narration | `local_kokoro_tts` | Voice `af_heart` by default. Seconds per line. |
| Sound effects | `local_sa3_sfx` | Stable Audio 3 sm-sfx. About 30 s the first time, seconds after. |
| Music | `local_sa3_music` | `sm-music` (fast) or `medium` (slower, better). Add a negative prompt like "vocals, speech". |
| Compose | HyperFrames | HTML/GSAP renderer. Good for animated diagrams and captions. Remotion needs its own install. |

## 5. Decisions the agent will ask you about

- Which concept (it offers 3).
- Which render engine (HyperFrames, ffmpeg, Remotion if installed).
- Music: none, your own track in `music_library/`, or `local_sa3_music`.
- LTX clips: how many and how long (they dominate the render time).
- Approval of the script, scene plan, assets and final video.

## 6. Where things land

```
projects/<id>/artifacts, checkpoint_*.json    stage outputs (the board reads these)
projects/<id>/assets/{images,video,audio,music}
projects/<id>/hyperframes/index.html          hand-authored composition (if used)
projects/<id>/renders/final.mp4               the deliverable
```

## 7. Troubleshooting

- **LTX "GPU Timeout"**: the tool already loads weights eagerly (`tools/_mlx_eager`). If it still
  happens, close GPU-heavy apps, keep the weights on a fast disk, and retry (the tool retries 3 times).
- **Tool shows unavailable**: run `make preflight` and check the `MLX_*` path for that tool.
- **Kokoro fails to install**: use a Python 3.11/3.12 venv, not 3.15.
- **Backlot refuses other machines**: it binds to 127.0.0.1 unless you pass `--host`.
- **Out of memory with LTX**: stop other model servers first; LTX peaks around 20-30 GB.
