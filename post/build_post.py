"""Build post.md from post_links.md by embedding each linked PNG as base64, so the post is one self-contained file.

    python3 post/build_post.py

Only lines of the form ![Caption](file.png) change; every other line is copied unchanged.
"""
import base64
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
IMG = re.compile(r"^!\[([^\]]*)\]\(([^)]+\.png)\)\s*$")


def main():
    out = []
    for line in (HERE / "post_links.md").read_text().splitlines():
        m = IMG.match(line)
        if m:
            data = base64.b64encode((HERE / m.group(2)).read_bytes()).decode()
            line = f"![{m.group(1)}](data:image/png;base64,{data})"
        out.append(line)
    (HERE / "post.md").write_text("\n".join(out) + "\n")
    print(f"wrote {HERE / 'post.md'}")


if __name__ == "__main__":
    main()
