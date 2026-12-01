"""Insert generated tables into post_final_template.md -> post_final_draft.md"""
import re
from pathlib import Path
H = Path(__file__).resolve().parent
t = (H / "post_final_template.md").read_text()
tables = {}
for block in (H.parent / "results" / "scale" / "tables.md").read_text().split("\n### ")[1:]:
    name, body = block.split("\n", 1)
    tables[name.strip()] = body.strip()
used = set()
def sub(m):
    used.add(m.group(1))
    return tables[m.group(1)]
t = re.sub(r"\{\{(.+?)\}\}", sub, t)
(H / "post_final_draft.md").write_text(t)
print("tables used", len(used), "words", len(t.split()))
