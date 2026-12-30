"""Resumable, bounded archive downloader for unreliable connections."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile
import requests
from time import sleep

root = Path("data")
root.mkdir(exist_ok=True)
base = "https://physionet-open.s3.amazonaws.com/challenge-2016/1.0.0/"


def download(name):
    url = base + name + ".zip"
    size = int(requests.head(url, timeout=30).headers["content-length"])
    step = 2**21

    def chunk(start):
        end = min(start + step, size) - 1
        part = root / f"{name}-{start}.chunk"
        if part.exists() and part.stat().st_size == end - start + 1:
            return part
        for i in range(5):
            try:
                resp = requests.get(
                    url, headers={"Range": f"bytes={start}-{end}"}, timeout=60
                )
                resp.raise_for_status()
                if resp.status_code != 206 or len(resp.content) != end - start + 1:
                    raise ValueError(resp.headers)
                part.write_bytes(resp.content)
                print(name, start, flush=True)
                return part
            except Exception as e:
                print(e, flush=True)
                if i == 4:
                    raise
                sleep(2)

    dest = root / (name + ".zip")
    if not dest.exists():
        with ThreadPoolExecutor(10) as pool:
            parts = list(pool.map(chunk, range(0, size, step)))
        with dest.open("wb") as out:
            for path in parts:
                out.write(path.read_bytes())
    with ZipFile(dest) as z:
        assert z.testzip() is None
        z.extractall(root)


if __name__ == "__main__":
    for name in ("annotations", "training"):
        download(name)
