"""Download the policies this chapter searches: GitLab's support handbook, twice.

The first copy is the one chapters 5 to 7 used, the handbook as it was on
16 December 2026. The second is the same folder a year earlier, on
15 December 2025. An archive keeps old versions, and this chapter needs to
see what happens when both are in the index.

Each copy is a pinned commit, saved under data/ at the top of the repository.
Those folders are not committed: the text is GitLab's, published under the
Creative Commons BY-SA 4.0 licence (https://handbook.gitlab.com).

Run:  uv run book/part-2-retrieval/04-design-policy-archive-qa/code/fetch_handbook.py
"""

import io
import tarfile
import urllib.request
from pathlib import Path

FOLDER = "content/handbook/support"
URL = ("https://gitlab.com/api/v4/projects/gitlab-com%2Fcontent-sites%2Fhandbook"
       "/repository/archive.tar.gz?sha={commit}&path=" + FOLDER)
ROOT = Path(__file__).resolve().parents[4]
DATA = ROOT / "data" / "handbook"        # the current handbook, as in chapters 5 to 7
OLD = ROOT / "data" / "handbook-2025"    # the same folder a year earlier
COMMITS = {DATA: "982900130c4482b4a4a692111e7577a8253a50d2",   # 16 December 2026
           OLD: "7fc78b86baed51ad75f92e7ff3c59b4ec2aae7aa"}    # 15 December 2025
DATES = {DATA: "16 December 2026", OLD: "15 December 2025"}


def fetch(folder: Path) -> int:
    """Download one copy and write its Markdown files under `folder`. Returns how many."""
    with urllib.request.urlopen(URL.format(commit=COMMITS[folder]), timeout=180) as response:
        archive = tarfile.open(fileobj=io.BytesIO(response.read()), mode="r:gz")
    count = 0
    for member in archive:
        # Names look like "handbook-<commit>-<hash>/content/handbook/support/x/y.md"
        if not member.isfile() or not member.name.endswith(".md"):
            continue
        if FOLDER + "/" not in member.name:
            continue
        relative = member.name.split(FOLDER + "/", 1)[1]
        target = (folder / relative).resolve()
        if not target.is_relative_to(folder.resolve()):   # a name like "../../x" must not escape the folder
            raise ValueError(f"refusing to write outside {folder}: {member.name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(archive.extractfile(member).read())
        count += 1
    (folder / "COMMIT").write_text(COMMITS[folder] + "\n", encoding="utf-8")
    return count


if __name__ == "__main__":
    for folder, commit in COMMITS.items():
        if (folder / "COMMIT").exists() and (folder / "COMMIT").read_text().strip() == commit:
            print(f"Already downloaded: {folder}")
        else:
            print(f"Saved {fetch(folder)} pages to {folder}")
