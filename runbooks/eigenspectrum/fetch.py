"""Download the four ELSES matrices from the version used for the experiment."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen


def main():
    directory = Path(__file__).resolve().parent
    manifest = json.loads((directory / "scientific-inputs.json").read_text())
    for name, record in manifest.items():
        target = directory / name
        if target.exists():
            data = target.read_bytes()
        else:
            with urlopen(record["download_url"], timeout=60) as response:
                data = response.read()
        if len(data) != record["bytes"] or hashlib.sha256(data).hexdigest() != record["sha256"]:
            raise ValueError(f"{name} does not match the archived ELSES input")
        if not target.exists():
            pending = target.with_suffix(".download")
            pending.write_bytes(data)
            pending.replace(target)
        print(name, record["sha256"])


if __name__ == "__main__":
    main()
