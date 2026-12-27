"""Download the documents this part of the book searches: GitLab's support handbook.

GitLab publishes its company handbook in a public repository. We take one
folder of it, the support team's pages: 311 Markdown files, about 300,000
words, on refunds, licences, escalations and how to answer a customer.

We always download the same commit, so the numbers in the chapter can be
reproduced. The pages are saved under data/handbook/ at the top of the
repository. That folder is not committed: the text is GitLab's, published
under the Creative Commons BY-SA 4.0 licence (https://handbook.gitlab.com).

Run:  uv run book/part-2-retrieval/01-embeddings-and-vector-search/code/fetch_handbook.py
"""

import io
import tarfile
import urllib.request
from pathlib import Path

COMMIT = "982900130c4482b4a4a692111e7577a8253a50d2"  # 16 December 2026
FOLDER = "content/handbook/support"
URL = (
    "https://gitlab.com/api/v4/projects/gitlab-com%2Fcontent-sites%2Fhandbook"
    f"/repository/archive.tar.gz?sha={COMMIT}&path={FOLDER}"
)
ROOT = Path(__file__).resolve().parents[4]
DATA = ROOT / "data" / "handbook"


def fetch() -> int:
    """Download the folder and write its Markdown files under DATA. Returns how many."""
    with urllib.request.urlopen(URL, timeout=120) as response:
        archive = tarfile.open(fileobj=io.BytesIO(response.read()), mode="r:gz")
    count = 0
    for member in archive:
        # Names look like "handbook-<commit>-<hash>/content/handbook/support/x/y.md"
        if not member.isfile() or not member.name.endswith(".md"):
            continue
        if FOLDER + "/" not in member.name:
            continue
        relative = member.name.split(FOLDER + "/", 1)[1]
        target = (DATA / relative).resolve()
        if not target.is_relative_to(DATA.resolve()):   # a name like "../../x" must not escape DATA
            raise ValueError(f"refusing to write outside {DATA}: {member.name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(archive.extractfile(member).read())
        count += 1
    (DATA / "COMMIT").write_text(COMMIT + "\n", encoding="utf-8")
    return count


if __name__ == "__main__":
    if (DATA / "COMMIT").exists() and (DATA / "COMMIT").read_text().strip() == COMMIT:
        print(f"Already downloaded: {DATA}")
    else:
        print(f"Saved {fetch()} pages to {DATA}")
