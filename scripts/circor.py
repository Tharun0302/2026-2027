"""Resume the official public CirCor 1.0.3 archive in bounded chunks."""

import subprocess
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ARCHIVE = Path("data/circor-1.0.3.zip")
URL = "https://physionet-open.s3.amazonaws.com/circor-heart-sound/circor-heart-sound-1.0.3.zip"
SIZE = 471283852
CHUNK = 16 * 1024**2


def fetch(start):
    end = min(SIZE, start + CHUNK)
    path = ARCHIVE.with_suffix(f".{start}.part")
    if not path.exists() or path.stat().st_size != end - start:
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "3",
                "--range",
                f"{start}-{end - 1}",
                "--max-filesize",
                str(end - start),
                "-o",
                str(path),
                URL,
            ],
            check=True,
        )
    if path.stat().st_size != end - start:
        raise ValueError("Incomplete archive chunk")
    return path


if __name__ == "__main__":
    ARCHIVE.parent.mkdir(exist_ok=True)
    offset = ARCHIVE.stat().st_size if ARCHIVE.exists() else 0
    with ThreadPoolExecutor(5) as pool, ARCHIVE.open("ab") as out:
        for part in pool.map(fetch, range(offset, SIZE, CHUNK)):
            out.write(part.read_bytes())
            out.flush()
            part.unlink()
            print(out.tell(), "/", SIZE, flush=True)
    with zipfile.ZipFile(ARCHIVE) as z:
        if z.testzip() is not None:
            raise ValueError("Corrupt archive")
        print("Verified archive CRC")
