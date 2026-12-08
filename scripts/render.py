"""render.py - turn story + narration into the finished mp4.

Usage (from a story folder with assets/, vo.wav, script.txt, story.py):
    python3 render.py story.py [--work out] [--jobs 2]

Steps: timing (prepare.py) -> frames (parallel) -> audio mix (sound.py)
-> mux + loudness normalize with ffmpeg. Original code for mapcraft.
"""
import argparse
import importlib.util
import json
import math
import os
import subprocess
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import ink
import sound
import story as story_mod
from atlas import Atlas
from prepare import speech_spans, syllables


def load_story(path):
    spec = importlib.util.spec_from_file_location("user_story", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.CONFIG, mod.BEATS, getattr(mod, "TIMING", None)


def build_timing(cfg, work, marks=None):
    """Word timing: fixed beat boundaries (marks) or silence detection."""
    tj = os.path.join(work, "timing.json")
    lines = [l.strip() for l in open(cfg["script"], encoding="utf-8")
             if l.strip() and not l.strip().startswith("#")]
    if marks:
        if len(marks) != len(lines) + 1:
            raise SystemExit(f"TIMING has {len(marks)} marks for {len(lines)} lines"
                             " (need lines+1)")
        import sound as _s
        dur = len(_s.read_wav(cfg["voice"])) / _s.SR
        spans = list(zip(marks[:-1], marks[1:]))
    else:
        spans, dur = speech_spans(cfg["voice"])
    if len(spans) > len(lines):
        spans = spans[:len(lines) - 1] + [(spans[len(lines) - 1][0], spans[-1][1])]
    if len(spans) < len(lines):
        raise SystemExit(f"{len(spans)} speech spans < {len(lines)} script lines")
    beats = []
    for (s, e), line in zip(spans, lines):
        words = line.split()
        weights = [syllables(w) for w in words]
        total = sum(weights)
        t, wt = s, []
        for w, wgt in zip(words, weights):
            dt = (e - s) * wgt / total
            wt.append([round(t, 3), round(t + dt, 3), w])
            t += dt
        beats.append({"start": round(s, 3), "end": round(e, 3),
                      "text": line, "words": wt})
    json.dump({"duration": dur, "beats": beats}, open(tj, "w"),
              ensure_ascii=False, indent=1)
    return tj, dur


def _render_range(args):
    idx0, idx1, frames_dir, state = args
    atlas = Atlas(state["geo"], *state["window"], px_per_deg=state["ppd"],
                  fonts=state["fonts"], map_labels=state.get("map_labels"))
    timing = json.load(open(state["timing"]))
    fonts = state["fonts"]
    beats = [story_mod.Beat(spec, tm, fonts)
             for spec, tm in zip(state["beats_spec"], timing["beats"])]
    r = story_mod.Renderer(atlas, beats, state["w"], state["h"], state["fps"],
                           sway=state["sway"])
    track = list(story_mod.camera_track(beats, state["fps"]))
    for f in range(idx0, idx1):
        t, lon, lat, zoom, bi = track[f]
        img = r.frame(t, lon, lat, zoom, bi)
        img = ink.grain(img, amount=4, seed_n=f)
        import cv2
        cv2.imwrite(os.path.join(frames_dir, f"f{f:05d}.png"),
                    cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return idx1 - idx0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("story")
    ap.add_argument("--work", default="out")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--max-frames", type=int, default=0, help="render only the first N frames (testing)")
    args = ap.parse_args()

    story_path = os.path.abspath(args.story)
    base = os.path.dirname(story_path)
    cfg, beats_spec, marks = load_story(story_path)
    cfg = dict(cfg)
    for k in ("script", "voice", "geo", "fonts"):
        if k in cfg and isinstance(cfg[k], str):
            cfg[k] = os.path.join(base, cfg[k])
    if isinstance(cfg.get("fonts"), dict):
        cfg["fonts"] = {k: os.path.join(base, v) if not os.path.isabs(v) else v
                        for k, v in cfg["fonts"].items()}

    work = os.path.join(base, args.work)
    frames_dir = os.path.join(work, "frames")
    os.makedirs(frames_dir, exist_ok=True)

    timing_path, dur = build_timing(cfg, work, marks=marks)
    print(f"timing: {dur:.1f}s")

    w, h = cfg.get("size", (1280, 720))
    fps = cfg.get("fps", 30)
    state = {
        "geo": cfg["geo"], "window": cfg["window"], "ppd": cfg.get("ppd", 34),
        "fonts": cfg["fonts"], "timing": timing_path, "beats_spec": beats_spec,
        "w": w, "h": h, "fps": fps, "sway": cfg.get("sway", 1.0),
        "map_labels": cfg.get("map_labels"),
    }

    # frame count from the camera track
    timing = json.load(open(timing_path))
    beats_tmp = [story_mod.Beat(spec, tm, cfg["fonts"])
                 for spec, tm in zip(beats_spec, timing["beats"])]
    n_frames = len(list(story_mod.camera_track(beats_tmp, fps)))
    if args.max_frames:
        n_frames = min(n_frames, args.max_frames)
    print(f"rendering {n_frames} frames at {w}x{h}@{fps}")

    jobs = []
    chunk = math.ceil(n_frames / args.jobs)
    for i in range(0, n_frames, chunk):
        jobs.append((i, min(n_frames, i + chunk), frames_dir, state))
    if args.jobs > 1:
        with Pool(args.jobs) as p:
            for done in p.imap_unordered(_render_range, jobs):
                print(f"  +{done} frames")
    else:
        for j in jobs:
            _render_range(j)

    # ---------------- audio
    voice = sound.read_wav(cfg["voice"])
    rng = np.random.default_rng(2)
    sfx_events = []
    r_tmp = story_mod.Renderer.__new__(story_mod.Renderer)
    r_tmp.beats = beats_tmp
    for t0, kind in r_tmp.sfx_schedule():
        sfx_events.append((t0, sound.sfx(kind, gain=cfg.get("sfx_gain", 1.0), rng=rng)))
    total = n_frames / fps
    music = None
    if cfg.get("music", True):
        music = sound.bed(total, bpm=cfg.get("bpm", 88),
                          style=cfg.get("music_style", "warm"),
                          level=cfg.get("music_level", 0.30))
    else:
        music = np.zeros(int(sound.SR * total), np.float32)
    mix = sound.mix(voice, music, sfx_events, total)
    mix_path = os.path.join(work, "mix.wav")
    sound.write_wav(mix_path, mix)

    # ---------------- mux
    out_mp4 = os.path.join(work, cfg.get("out", "map-story.mp4"))
    cmd = ["ffmpeg", "-y", "-v", "error",
           "-framerate", str(fps), "-i", os.path.join(frames_dir, "f%05d.png"),
           "-i", mix_path,
           "-c:v", "libx264", "-preset", "medium", "-crf", str(cfg.get("crf", 23)),
           "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
           "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
           "-shortest", out_mp4]
    if args.max_frames:
        cmd.insert(-2, "-t")
        cmd.insert(-2, str(args.max_frames / fps))
    subprocess.run(cmd, check=True)
    size_mb = os.path.getsize(out_mp4) / 1e6
    print(f"done: {out_mp4} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
