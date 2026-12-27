"""Download the contracts this chapter searches: CUAD, 510 real commercial contracts.

CUAD is the Contract Understanding Atticus Dataset. The contracts were filed
with the U.S. Securities and Exchange Commission and are public. Law students
and lawyers marked 41 kinds of clause in each one: who the parties are, which
law governs, how the agreement ends, and so on. We use the contracts as the
archive and the marks as the answer key.

We always download the same commit. The file is saved under data/contracts/
at the top of the repository. That folder is not committed. CUAD is published
by The Atticus Project under the Creative Commons BY 4.0 licence
(https://www.atticusprojectai.org/cuad).

Run:  uv run book/part-2-retrieval/04-design-policy-archive-qa/code/fetch_contracts.py
"""

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

COMMIT = "67faa0e6023b04fcaae6cc09497ab00e5d63a2a2"
URL = f"https://raw.githubusercontent.com/TheAtticusProject/cuad/{COMMIT}/data.zip"
SHA256 = "f8161d18bea4e9c05e78fa6dda61c19c846fb8087ea969c172753bc2f45b999a"
DATA = Path(__file__).resolve().parents[4] / "data" / "contracts"
FILE = DATA / "CUADv1.json"


def fetch() -> None:
    with urllib.request.urlopen(URL, timeout=300) as response:
        raw = response.read()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise SystemExit("The download is not the file this chapter was written against.")
    DATA.mkdir(parents=True, exist_ok=True)
    FILE.write_bytes(zipfile.ZipFile(io.BytesIO(raw)).read("CUADv1.json"))


if __name__ == "__main__":
    if FILE.exists():
        print(f"Already downloaded: {FILE}")
    else:
        fetch()
        print(f"Saved {FILE} ({FILE.stat().st_size / 1e6:.0f} MB)")
