"""Download and verify UCI Dataset #296 (Diabetes 130-US Hospitals, 1999-2008)."""

from __future__ import annotations

import hashlib
import logging
import shutil
import tempfile
import zipfile
from pathlib import Path

import httpx
import pandas as pd

logger = logging.getLogger(__name__)

UCI_DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/296/"
    "diabetes+130-us+hospitals+for+years+1999-2008.zip"
)
REQUIRED_FILES = ("diabetic_data.csv",)
OPTIONAL_FILES = ("IDS_mapping.csv",)
MAX_UNCOMPRESSED_BYTES = 200 * 1024 * 1024


def extract_and_verify_uci_zip(zip_path: Path, output_dir: Path) -> dict[str, int | str]:
    """Extract the UCI #296 archive safely and verify the required CSV files and shape."""
    output_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        members: dict[str, zipfile.ZipInfo] = {}
        for info in zf.infolist():
            if info.is_dir():
                continue
            parts = Path(info.filename).parts
            if info.filename.startswith("/") or ".." in parts:
                raise ValueError(f"Unsafe archive member path: {info.filename}")
            if "__MACOSX" in parts or Path(info.filename).name.startswith("._"):
                continue
            if info.file_size > MAX_UNCOMPRESSED_BYTES:
                raise ValueError(f"Archive member exceeds size cap: {info.filename}")
            members[Path(info.filename).name] = info

        for required in REQUIRED_FILES:
            if required not in members:
                raise ValueError(f"Archive missing required file: {required}")

        for filename in (*REQUIRED_FILES, *OPTIONAL_FILES):
            if filename not in members:
                continue
            target = (output_dir / filename).resolve()
            if output_dir.resolve() not in target.parents:
                raise ValueError(f"Unsafe target path: {target}")
            with zf.open(members[filename]) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)

    data_path = output_dir / "diabetic_data.csv"
    df = pd.read_csv(data_path, low_memory=False)
    sha256 = hashlib.sha256(data_path.read_bytes()).hexdigest()
    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "sha256": sha256,
        "data_path": str(data_path),
    }


def download_uci_dataset(
    output_dir: Path = Path("data/raw"),
    url: str = UCI_DATASET_URL,
    timeout: float = 120.0,
) -> dict[str, int | str]:
    """Download UCI #296 archive atomically into output_dir and verify contents."""
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output_dir, suffix=".zip", delete=False) as tmp:
        tmp_path = Path(tmp.name)

    try:
        with httpx.stream("GET", url, follow_redirects=True, timeout=timeout) as resp:
            resp.raise_for_status()
            with tmp_path.open("wb") as out:
                for chunk in resp.iter_bytes(chunk_size=65536):
                    out.write(chunk)
        info = extract_and_verify_uci_zip(tmp_path, output_dir)
    finally:
        tmp_path.unlink(missing_ok=True)

    logger.info(
        "Downloaded UCI #296: %s rows x %s cols (sha256=%s)",
        info["rows"],
        info["columns"],
        str(info["sha256"])[:12],
    )
    return info


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    summary = download_uci_dataset()
    print(summary)
