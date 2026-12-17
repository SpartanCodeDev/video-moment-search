"""Build the ~54-second "documentary" demo video from real Wikimedia Commons clips.

    python scripts/make_demo_video.py            # writes data/demo/demo_documentary.mp4 (+ .json)

The demo shows what the project is for: a longer video with several real scenes, you type
the sound you want ("jet engine", "church bells", ...) and the player jumps to that moment.
Each scene is a real recording (picture and sound belong together, nothing is mixed in).
The JSON next to the video lists where each scene starts and ends in the demo, and the
license and author of every source (the Commons API is asked at build time).
"""
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from vms.data_prep import USER_AGENT, _strip_html  # noqa: E402

# Scenes in the order they appear. start=None means "the loudest `length` seconds of the file"
# (for the jet: the take-off roar). `queries` are the free-text searches that should land here.
SCENES = [
    {"key": "church_bells", "title": "Campanes_església_de_Sant_Bartomeu_i_Santa_Tecla_de_Sitges.webm",
     "start": 0.0, "length": 15.0, "about": "Church bells ringing in Sitges, Spain",
     "queries": ["church bells", "bells ringing"]},
    {"key": "subway_door", "title": "R211_Door_Closing.webm", "start": 0.0, "length": 9.1,
     "about": "New York subway train doors (this clip has no sound: picture search only)",
     "queries": []},
    {"key": "rooster", "title": "A_Rooster_of_Candi_Sari,_in_Monochrome.webm", "start": None, "length": 10.0,
     "about": "A rooster at Candi Sari, Indonesia", "queries": ["a rooster crowing"]},
    {"key": "fighter_jet", "title": "F-16_Take_off,_Performance_and_Landing_@_Farnborough_Airshow_2008.ogv",
     "start": None, "length": 19.5, "about": "F-16 fighter jet at the Farnborough Airshow",
     "queries": ["jet engine", "a fighter jet taking off"]},
]
# Searches for things that are NOT in the demo: they should give no confident result.
ABSENT_QUERIES = ["a dog barking", "a baby crying", "a gunshot"]

W, H, FPS, SR = 640, 360, 30, 48000
FADE = 0.25  # short audio/video fade at each cut so the joins do not click


def download(title: str, folder: str) -> str:
    path = os.path.join(folder, title.replace(",", "").replace("@", "at"))
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    url = f"https://commons.wikimedia.org/wiki/Special:FilePath/{title}"
    resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=300, allow_redirects=True)
    resp.raise_for_status()
    with open(path + ".part", "wb") as f:
        f.write(resp.content)
    os.replace(path + ".part", path)
    print(f"downloaded {title} ({len(resp.content) / 1e6:.1f} MB)")
    return path


def license_info(titles: list[str]) -> dict:
    """title -> {page_url, license, artist}; 'unknown' if the API does not answer."""
    out = {t: {"page_url": f"https://commons.wikimedia.org/wiki/File:{t}", "license": "unknown",
               "artist": "unknown"} for t in titles}
    try:
        resp = requests.get("https://commons.wikimedia.org/w/api.php",
                            params={"action": "query", "prop": "imageinfo", "iiprop": "url|extmetadata",
                                    "format": "json", "titles": "|".join(f"File:{t}" for t in titles)},
                            headers={"User-Agent": USER_AGENT}, timeout=60)
        resp.raise_for_status()
        for page in resp.json()["query"]["pages"].values():
            title = page.get("title", "").replace(" ", "_")[len("File:"):]
            if title not in out or "imageinfo" not in page:
                continue
            ii = page["imageinfo"][0]
            meta = ii.get("extmetadata", {})
            out[title].update({"page_url": ii.get("descriptionurl", out[title]["page_url"]),
                               "license": _strip_html(meta.get("LicenseShortName", {}).get("value", "unknown")),
                               "artist": _strip_html(meta.get("Artist", {}).get("value", "unknown"))})
    except Exception as exc:  # keep "unknown": the video can still be built
        print(f"Warning: no license info ({exc})")
    return out


def duration_of(path: str) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                         capture_output=True, text=True, check=True).stdout
    return float(out.strip())


def loudest_start(path: str, length: float) -> float:
    """Start time of the loudest `length`-second stretch (0.5-s steps); 0 for a file without sound."""
    if not has_audio(path):
        return 0.0
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", "8000",
                          "-f", "f32le", "-"], capture_output=True, check=True).stdout
    audio = np.frombuffer(raw, dtype=np.float32)
    hop = 4000  # 0.5 s
    energy = np.array([np.mean(audio[i:i + hop] ** 2) for i in range(0, len(audio) - hop + 1, hop)])
    span = int(length / 0.5)
    if len(energy) <= span:
        return 0.0
    sums = np.convolve(energy, np.ones(span), mode="valid")
    return float(np.argmax(sums) * 0.5)


def has_audio(path: str) -> bool:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index",
                          "-of", "csv=p=0", path], capture_output=True, text=True).stdout
    return bool(out.strip())


def cut_scene(src: str, start: float, length: float, dst: str) -> None:
    """One scene as a uniform 640x360 / 30 fps / 48 kHz mono clip, with loudness evened out.

    A source without sound gets a silent track (never sound from somewhere else)."""
    vf = (f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,"
          f"setsar=1,fps={FPS},fade=t=in:d={FADE},fade=t=out:st={length - FADE}:d={FADE}")
    cmd = ["ffmpeg", "-v", "error", "-y", "-ss", f"{start}", "-t", f"{length}", "-i", src]
    if has_audio(src):
        cmd += ["-map", "0:v:0", "-map", "0:a:0",
                "-af", f"loudnorm=I=-20:TP=-2,afade=t=in:d={FADE},afade=t=out:st={length - FADE}:d={FADE}"]
    else:
        cmd += ["-f", "lavfi", "-t", f"{length}", "-i", f"anullsrc=r={SR}:cl=mono", "-map", "0:v:0", "-map", "1:a:0"]
    cmd += ["-vf", vf, "-ar", str(SR), "-ac", "1", "-t", f"{length}",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", dst]
    subprocess.run(cmd, check=True)


def main(out_dir: str = os.path.join(ROOT, "data", "demo")) -> str:
    raw = os.path.join(ROOT, "data", "raw", "demo")
    os.makedirs(raw, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    licenses = license_info([s["title"] for s in SCENES])
    parts, scenes, t = [], [], 0.0
    for i, scene in enumerate(SCENES):
        src = download(scene["title"], raw)
        total = duration_of(src)
        length = min(scene["length"], total)
        start = loudest_start(src, length) if scene["start"] is None else min(scene["start"], total - length)
        part = os.path.join(raw, f"part_{i}.mp4")
        cut_scene(src, start, length, part)
        parts.append(part)
        scenes.append({"key": scene["key"], "about": scene["about"], "start": round(t, 2),
                       "end": round(t + length, 2), "source_title": scene["title"],
                       "source_from": round(start, 2), "queries": scene["queries"], **licenses[scene["title"]]})
        print(f"scene {scene['key']}: {t:.1f}-{t + length:.1f} s in the demo (source {start:.1f}-{start + length:.1f} s)")
        t += length

    out = os.path.join(out_dir, "demo_documentary.mp4")
    inputs = sum((["-i", p] for p in parts), [])
    streams = "".join(f"[{i}:v][{i}:a]" for i in range(len(parts)))
    subprocess.run(["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex",
                    f"{streams}concat=n={len(parts)}:v=1:a=1[v][a]", "-map", "[v]", "-map", "[a]",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "128k", "-ar", str(SR), "-ac", "1", "-movflags", "+faststart", out],
                   check=True)
    with open(os.path.join(out_dir, "demo_documentary.json"), "w") as f:
        json.dump({"video": "demo_documentary.mp4", "duration": round(duration_of(out), 2),
                   "scenes": scenes, "absent_queries": ABSENT_QUERIES}, f, indent=2)
    clips = os.path.join(ROOT, "data", "clips")   # also list it first among the app's sample videos
    if os.path.isdir(clips):
        for name in ("demo_documentary.mp4", "demo_documentary.json"):
            shutil.copyfile(os.path.join(out_dir, name), os.path.join(clips, name))
    print(f"wrote {out} ({duration_of(out):.1f} s)")
    return out


if __name__ == "__main__":
    main()
