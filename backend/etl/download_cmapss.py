"""Download NASA C-MAPSS FD001 text files into data/raw/."""

from __future__ import annotations

from pathlib import Path

import httpx

from etl.config import RAW_DIR, SUBSET

FILES = (
    f"train_{SUBSET}.txt",
    f"test_{SUBSET}.txt",
    f"RUL_{SUBSET}.txt",
)

MIRROR_BASES = (
    "https://raw.githubusercontent.com/edwardzjl/CMAPSSData/master",
    "https://raw.githubusercontent.com/GURU1001S/NASA-Predictive-Maintenance-AI-using-cnnlstmattention/main",
)


def download_file(filename: str, dest: Path, timeout: float = 30.0) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] {dest} already exists ({dest.stat().st_size:,} bytes)")
        return dest

    errors: list[str] = []
    with httpx.Client(follow_redirects=True, timeout=timeout) as client:
        for base in MIRROR_BASES:
            url = f"{base}/{filename}"
            try:
                resp = client.get(url)
                resp.raise_for_status()
                if not resp.text.strip():
                    raise ValueError("empty response body")
                dest.write_bytes(resp.content)
                line_count = len(resp.text.splitlines())
                print(f"[ok] downloaded {filename} from {base} ({line_count:,} lines)")
                return dest
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{url} -> {exc}")

    raise RuntimeError(f"Failed to download {filename}:\n" + "\n".join(errors))


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        download_file(name, RAW_DIR / name)


if __name__ == "__main__":
    main()
