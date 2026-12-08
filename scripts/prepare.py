"""prepare.py - align the script to the narration.

Detects speech spans in the voiceover with ffmpeg silencedetect, pairs each
span with a script line (one sentence per line, in order) and spreads word
timings inside each span by syllable weight. Writes timing.json.

Usage: python3 prepare.py vo.wav script.txt [--out timing.json]
"""
import argparse
import json
import re
import subprocess


def speech_spans(wav, noise="-35dB", min_silence=0.28):
    """Return [(start, end), ...] of non-silent spans."""
    p = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", wav, "-af",
         f"silencedetect=noise={noise}:d={min_silence}", "-f", "null", "-"],
        capture_output=True, text=True)
    starts = [float(m.group(1)) for m in
              re.finditer(r"silence_start: ([\d.]+)", p.stderr)]
    ends = [float(m.group(1)) for m in
            re.finditer(r"silence_end: ([\d.]+)", p.stderr)]
    d = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                        "-of", "csv=p=0", wav], capture_output=True, text=True)
    dur = float(d.stdout.strip())
    spans = []
    cur = 0.0
    for s, e in zip(starts, ends):
        if s - cur > 0.12:
            spans.append((cur, s))
        cur = e
    if dur - cur > 0.12:
        spans.append((cur, dur))
    if not spans and not starts:
        spans = [(0.0, dur)]
    return spans, dur


def syllables(word):
    w = re.sub(r"[^a-zà-úâêôãõç]", "", word.lower())
    groups = re.findall(r"[aeiouàáâãéêíóôõú]+", w)
    return max(1, len(groups))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("voice")
    ap.add_argument("script")
    ap.add_argument("--out", default="timing.json")
    args = ap.parse_args()

    lines = [l.strip() for l in open(args.script, encoding="utf-8")
             if l.strip() and not l.strip().startswith("#")]
    spans, dur = speech_spans(args.voice)
    if len(spans) > len(lines):
        # merge trailing spans into the last line's span
        spans = spans[:len(lines) - 1] + [(spans[len(lines) - 1][0], spans[-1][1])]
    if len(spans) < len(lines):
        raise SystemExit(
            f"only {len(spans)} speech spans for {len(lines)} script lines; "
            "speak with clearer pauses or lower min_silence")

    beats = []
    for (s, e), line in zip(spans, lines):
        words = line.split()
        weights = [syllables(w) for w in words]
        total = sum(weights)
        t = s
        wt = []
        for w, wgt in zip(words, weights):
            dt = (e - s) * wgt / total
            wt.append([round(t, 3), round(t + dt, 3), w])
            t += dt
        beats.append({"start": round(s, 3), "end": round(e, 3),
                      "text": line, "words": wt})
    json.dump({"duration": dur, "beats": beats}, open(args.out, "w"),
              ensure_ascii=False, indent=1)
    print(f"{len(beats)} beats, duration {dur:.1f}s -> {args.out}")


if __name__ == "__main__":
    main()
