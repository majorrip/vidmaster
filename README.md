# vidmaster

Restore, AI-upscale and master **your own videos** (phone and camera footage,
old home videos, your own projects) to 4K 3840x2160 or 1080p, 16:9, locally on
your PC. Runs on Windows 11 with any Vulkan GPU; tuned defaults for an
RTX 3070 Ti (8 GB).

The work happens in 7 stages. Each one saves a checkpoint, so if you change a
setting, only that stage and the ones after it run again. A stopped or
crashed render picks up from the last finished chunk.

| # | Stage | What happens |
|---|---|---|
| 1 | Ingest | ffprobe, VFR detection, stitch clips (optional), cut test clip, 24-bit/48 kHz WAV |
| 2 | Stabilize | 2-pass vid.stab (optional), crop rectangle (optional) |
| 3 | Cleanup | deflicker, deblock, temporal denoise (no sharpening before AI, on purpose) |
| 4 | Color | auto/manual levels, gamma, saturation, color balance, VFR to CFR lock, **10-bit lossless FFV1 intermediate** |
| 5 | AI upscale | Real-ESRGAN (ncnn-vulkan) in chunks, VRAM-aware tiling with automatic retry, optional 2-pass (1080p, then 4K), Lanczos fallback |
| 6 | Audio | runs **in parallel** with 2-5: passthrough, speech cleanup, or mixed (Demucs stems), then mastering to -14 LUFS / -1 dBTP |
| 7 | Finish | blend-back over bad shots, film grain, HEVC 10-bit or H.264 encode, audio mux, A/V sync check, QA report |

## Setup (Windows 11)

1. Install Python 3.12 if you don't have it (in PowerShell):
   `winget install -e --id Python.Python.3.12`
2. Unzip this folder somewhere with plenty of free space, e.g. `D:\vidmaster`.
3. In that folder, Shift + right-click > *Open PowerShell window here*, then:

   ```powershell
   powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1
   ```

   This makes a `.venv`, installs vidmaster plus the web UI, and downloads into
   `tools\`: ffmpeg (BtbN GPL build, which has x265, NVENC and vid.stab),
   Real-ESRGAN ncnn-vulkan with its models, and the RNNoise speech model. At
   the end it runs `vidmaster doctor`, and every line should say ok.

   To use the **mixed** audio mode (vocal and music stem separation), add
   `-Stems`. That installs PyTorch with CUDA and Demucs, about 2.5 GB.
4. Keep your NVIDIA driver up to date. Real-ESRGAN uses Vulkan, and the driver provides it.

## Using the web UI

Double-click **Start UI.bat**. A browser tab opens at http://127.0.0.1:7860
(only reachable from your own PC).

1. Paste the full path of your video into *Input videos*.
2. Set a *Test clip start* at an interesting moment (faces, text, motion).
3. Pick settings, then press **Run test clip**. It renders 15 seconds through
   all 7 stages and shows the result and the QA crops (before on the left,
   AI on the right).
4. Adjust and run the test again. Only the changed stages re-run.
5. Press **Full render**. You can close the UI and restart it, and the
   render resumes where it stopped.

## Using the command line

```powershell
.\vidmaster.bat doctor
.\vidmaster.bat init-job "C:\Videos\holiday.mp4" -o jobs\holiday.json
.\vidmaster.bat test-clip jobs\holiday.json --start 00:01:00 --open
.\vidmaster.bat run jobs\holiday.json
```

More options:

* `init-job a.mp4 b.mp4 c.mp4 --stitch` joins clips into one video.
  Without `--stitch`, each file is rendered separately (batch).
* `--mode cinema` gives a 2.39:1 letterbox, `--mode fill` crops to fill 16:9,
  and `--resolution 1080p` makes a 1080p master.
* `run job.json --redo-from 5` forces stages 5-7 to run again.
* Results go to `jobs\output\`. Work files go to `jobs\work\<job>\`, and you
  can delete that folder once you're happy with the result.

## Settings that matter most

| Setting | Recommended for an RTX 3070 Ti |
|---|---|
| `upscale.model` | `realesr-animevideov3`: fast and temporally stable. `realesrgan-x4plus`: more detail on live action, but about 5-10x slower. Try both on a test clip. |
| `upscale.tile` | `auto`. It picks a tile size from free VRAM and halves it automatically on out-of-memory. |
| `upscale.two_pass_to_4k` | Only for very low-res sources (480p or less). |
| `output.encoder` | `nvenc` is much faster than `cpu` with nearly the same quality at CQ 17-19. |
| `cleanup.denoise` | `light` for most footage, `medium` for noisy low-light phone video. |
| `output.grain_percent` | 0.5-1.5 hides the plastic AI look. Tuning it only re-runs stage 7. |
| `color.intermediate` | `ffv1` is lossless but big (about 1.6 bytes per pixel per frame, so about 3 GB per minute of 1080p). `init-job` switches long videos to `hevc_vlossless` (near-lossless, about 10x smaller). |

Rough speeds on a 3070 Ti (your test clip shows the real fps and ETA):
1080p to 4K with animevideov3 x2 runs at about 5-10 fps, and 720p to 4K at
about 3-6 fps. realesrgan-x4plus is well below 1 fps at 1080p, so a 1-hour
video takes most of a day.

### Blend-back

If the QA report shows a shot where the AI made a face or text worse, add it to
`blend_overrides` (UI: one line per shot, `00:04:12, 00:04:18, 0.3`). At
opacity 0.3, 30% of the pre-AI master is mixed back over that span. Only stage
7 re-runs.

### Audio modes

* `passthrough` (default): the original audio is copied untouched, or
  converted to AAC 320k if its codec can't go in an MP4, such as PCM or DTS.
* `speech`: high-pass, FFT denoise, RNNoise, presence EQ. With Demucs
  installed, the voice is also isolated and the background tucked 15 dB under it.
* `mixed`: Demucs splits vocals and music, each is cleaned separately and then
  re-blended (`vocal_gain_db`, `music_gain_db`).
* speech and mixed are then mastered: high-pass, gentle compression, 2-pass
  EBU R128 loudnorm to `target_lufs` (-14 by default, -16 for a quieter
  master), and a true-peak limiter at -1 dBTP.
* There is no de-reverb step: ffmpeg has no real de-reverb filter, and
  faking one would hurt the audio.

## Disk space

Stage 4 checks free space before writing the intermediate and warns if it's
below 5x the source size. Stage 5 keeps only one chunk of PNG frames on disk at
a time (about 20 s of video).

## Troubleshooting

* **`vidmaster doctor` says the Vulkan GPU test failed**: update the NVIDIA
  driver. Without a GPU, stage 5 falls back to Lanczos and the result is not AI-upscaled.
* **Out of VRAM / Real-ESRGAN crashes**: it retries automatically with
  smaller tiles. You can also set `"tile": 256` (or 128) in the job.
* **A/V length mismatch warning**: usually a variable-frame-rate phone video.
  Try `"force_cfr": 30` (or 29.97) in `ingest`.
* Every command that ran, and its errors, is in `jobs\work\<job>\<video>\log.txt`.

## Layout

```
vidmaster/
  pyproject.toml, setup_windows.ps1, README.md, jobs/example_job.json
  src/vidmaster/
    cli.py  config.py  state.py  runner.py  ffmpeg.py  probe.py  framing.py
    doctor.py  webui.py  context.py
    stages/  s1_ingest  s2_stabilize  s3_cleanup  s4_color  s5_upscale  s6_audio  s7_finish
    upscalers/  base.py (adapter interface)  realesrgan_ncnn.py  lanczos.py
    qa/report.py
```

To add another AI backend, subclass `upscalers.base.Upscaler` (two methods:
`scales()` and `upscale_dir()`) and register it in `upscalers/__init__.py`.
