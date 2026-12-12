"""Generate the five-cup Shell Game splits and optionally render them with Chromium."""

import argparse
import json
import os
import shlex
import shutil
import subprocess
import tempfile
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

HERE = Path(__file__).resolve().parent
PAIRS = [(i, j) for i in range(5) for j in range(i + 1, 5)]
LIFT, LOWER, NOOP = 10, 11, 12


def find_chrome():
    names = ["google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "chrome", "msedge"]
    paths = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
             r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"]
    for c in [os.environ.get("CHROME"), *map(shutil.which, names), *paths]:
        if c and Path(c).exists():
            return c
    raise SystemExit("Chrome not found: pass --chrome /path/to/chrome")


def sample(rng, num_swaps, count, taken):
    # unique episodes; `taken` is shared across splits so test N=5 never repeats a training episode
    out = []
    while len(out) < count:
        ep = (int(rng.integers(5)), *rng.integers(10, size=num_swaps).tolist())
        if ep not in taken:
            taken.add(ep)
            out.append(ep)
    return out


def episode(start, swaps):
    ball = [start, start]  # slot of the ball at the end of each chunk
    for a in swaps:
        i, j = PAIRS[a]
        ball.append(j if ball[-1] == i else i if ball[-1] == j else ball[-1])
    ball.append(ball[-1])
    return {"start": start, "swaps": [list(PAIRS[a]) for a in swaps], "actions": [LIFT, LOWER, *swaps, LIFT],
            "ball": ball, "final": ball[-1], "num_frames": 20 * len(swaps) + 57}


def build_splits(seed):
    rng = np.random.default_rng(seed)
    taken = set()
    splits = {"train": [episode(e[0], e[1:]) for e in sample(rng, 5, 30000, taken)]}
    for n in range(5, 31):
        splits[f"test/n{n:02d}"] = [episode(e[0], e[1:]) for e in sample(rng, n, 64, taken)]
    return splits


def build_long(ns, seed, count=64):
    # long-horizon test splits only (no train), e.g. test/n1000; any prefix of k swaps is a valid N = k episode
    rng = np.random.default_rng(seed)
    taken = set()
    return {f"test/n{n:04d}": [episode(e[0], e[1:]) for e in sample(rng, n, count, taken)] for n in ns}


class Jobs:
    def __init__(self, tasks):
        self.pending = list(reversed(tasks))
        self.inflight = {}  # id -> (task, time handed out)
        self.total, self.done = len(tasks), 0
        self.lock = threading.Lock()
        self.finished = threading.Event()
        self.error = None
        if not tasks:
            self.finished.set()

    def next(self):
        with self.lock:
            if self.done == self.total:
                return {"done": True}
            if self.pending:
                task = self.pending.pop()
            else:  # hand out again anything a dead tab never returned
                stale = [t for t, t0 in self.inflight.values() if time.time() - t0 > 3600]
                if not stale:
                    return {"wait": True}
                task = stale[0]
            self.inflight[task["id"]] = (task, time.time())
            return {"id": task["id"], "start": task["start"], "swaps": task["swaps"]}

    def finish(self, task_id, mp4):
        with self.lock:
            if task_id not in self.inflight:
                return
            task, _ = self.inflight.pop(task_id)
        out = Path(task["out"])
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        tmp.write_bytes(mp4)
        os.replace(tmp, out)
        with self.lock:
            self.done += 1
            if self.done == self.total:
                self.finished.set()


def make_handler(jobs):
    class Handler(SimpleHTTPRequestHandler):
        extensions_map = {".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript"}

        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(HERE), **kw)

        def log_message(self, *a):
            pass

        def do_GET(self):
            if urlparse(self.path).path == "/task":
                return self.reply(jobs.next())
            super().do_GET()

        def do_POST(self):
            url = urlparse(self.path)
            q = parse_qs(url.query)
            body = self.rfile.read(int(self.headers["Content-Length"]))
            if url.path == "/result":
                jobs.finish(int(q["id"][0]), body)
            elif url.path == "/log":
                if body.startswith(b"ERROR"):
                    jobs.error = body.decode(errors="replace")
                    jobs.finished.set()
                print(f"[tab {q.get('w', ['?'])[0]}] {body.decode(errors='replace')}", flush=True)
            self.reply({})

        def reply(self, obj):
            data = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return Handler


def render(tasks, workers, chrome, chrome_args):
    jobs = Jobs(tasks)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(jobs))
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    profile_dir = Path(tempfile.mkdtemp(prefix="shellgame_chrome_"))  # per run: Chrome hands off to any instance sharing a profile
    browsers = [subprocess.Popen([
        chrome, "--headless=new", f"--user-data-dir={profile_dir / f'w{w}'}", "--no-first-run",
        "--no-default-browser-check", "--disable-extensions", "--mute-audio",
        "--disable-background-timer-throttling", "--disable-renderer-backgrounding",
        "--disable-backgrounding-occluded-windows", *chrome_args, f"http://127.0.0.1:{port}/render.html?w={w}",
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) for w in range(workers)]
    t0 = time.time()
    try:
        while not jobs.finished.wait(10):
            if not jobs.inflight and not jobs.done and time.time() - t0 > 60:
                raise RuntimeError("Renderer did not start. Check Chromium and npm ci --prefix datagen.")
            if all(b.poll() is not None for b in browsers):
                raise SystemExit("all browsers exited before the episodes were done")
            done = jobs.done
            rate = done / (time.time() - t0)
            eta = (jobs.total - done) / rate / 60 if rate else float("nan")
            print(f"{done}/{jobs.total} episodes, {rate:.1f}/s, ETA {eta:.0f} min", flush=True)
        if jobs.error:
            raise RuntimeError(jobs.error)
    finally:
        for b in browsers:
            b.kill()
            b.wait()
        server.shutdown()
        server.server_close()
        shutil.rmtree(profile_dir, ignore_errors=True)
    print(f"rendered {jobs.total} episodes in {(time.time() - t0) / 60:.1f} min", flush=True)


COUNTS = (5, 50, 500, 4000, 4000)


def build_curriculum():
    rng, taken = np.random.default_rng(1), set()
    return {"train": [episode(e[0], e[1:]) for n, count in enumerate(COUNTS)
                      for e in sample(rng, n, count, taken)]}


def datasets():
    return {
        "ShellGame": lambda: build_splits(0),
        "ShellGameCurr": build_curriculum,
        "ShellGameLong": lambda: build_long([1000], 0),
    }


def write_metadata(path, eps):
    path.mkdir(parents=True, exist_ok=True)
    meta = path / "meta.jsonl"
    text = "".join(json.dumps(ep) + "\n" for ep in eps)
    if meta.exists() and meta.read_text() != text:
        raise ValueError(f"{meta} contains a different split. Use a fresh --root.")
    meta.write_text(text)
    # The curriculum mixes lengths. Its labels live in the JSON lines only.
    if len({len(ep["actions"]) for ep in eps}) == 1:
        for key in ("actions", "ball"):
            np.save(path / f"{key}.npy", np.array([ep[key] for ep in eps], dtype=np.int64))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--sets", nargs="+", choices=datasets(), default=list(datasets()))
    parser.add_argument("--test-only", type=int, nargs="+", metavar="N",
                        help="Only generate the requested ShellGame test lengths (5 to 30)")
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--chrome", help="Path to a Chromium executable")
    parser.add_argument("--chrome-args", default="")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--limit", type=int, help="Small dataset, first N episodes per split and length")
    args = parser.parse_args()
    if not 0 <= args.shard < args.num_shards or args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Expected 0 <= shard < num-shards, positive workers and limit")

    if args.test_only:
        if not all(5 <= n <= 30 for n in args.test_only):
            parser.error("Use --test-only with lengths from 5 to 30")
        args.sets = ["ShellGame"]
        requested = {f"test/n{n:02d}" for n in args.test_only}
    tasks = []
    index = 0
    for name in args.sets:
        root = args.root / name
        for split, episodes in datasets()[name]().items():
            # Sample all splits first to preserve the original RNG sequence.
            if args.test_only and split not in requested:
                continue
            if args.limit:
                counts = {}
                selected = []
                for ep in episodes:
                    n = len(ep["actions"])
                    counts[n] = counts.get(n, 0) + 1
                    if counts[n] <= args.limit:
                        selected.append(ep)
                episodes = selected
            eps = [{"id": i, **ep, "video": f"videos/{i // 1000:02d}/{i:06d}.mp4"}
                   for i, ep in enumerate(episodes)]
            if args.shard == 0:
                write_metadata(root / split, eps)
            if args.metadata_only:
                continue
            for ep in eps:
                path = root / split / ep["video"]
                if index % args.num_shards == args.shard and not path.exists():
                    tasks.append({"id": index, "start": ep["start"], "swaps": ep["swaps"], "out": path})
                index += 1
        if args.shard == 0:
            info = {"height": 192, "width": 256, "fps": 16, "num_cups": 5,
                    "seed": int(name == "ShellGameCurr"), "codec": "VP9 in mp4, 2 Mbps",
                    "actions": [f"swap {i}-{j}" for i, j in PAIRS] + ["lift", "lower", "no-op"],
                    "ball": "Zero-based slot at the end of each chunk, from left to right.",
                    "latents": "Normalized Wan2.1 VAE mean, float16 [16, 5(N+3), 24, 32]"}
            if name == "ShellGameCurr":
                info["counts_by_num_swaps"] = [min(c, args.limit or c) for c in COUNTS]
            (root / "info.json").write_text(json.dumps(info, indent=2) + "\n")
        print(f"{name} metadata ready", flush=True)
    if tasks:
        if not (HERE / "node_modules/three/build/three.module.js").is_file():
            parser.error("Install renderer dependencies with npm ci --prefix datagen")
        print(f"{len(tasks)} videos to render", flush=True)
        render(tasks, min(args.workers, len(tasks)), args.chrome or find_chrome(), shlex.split(args.chrome_args))


if __name__ == "__main__":
    main()
