"""Package the two notebooks as the course requires: a zip named after the members' surnames
(lowercase, alphabetical, joined by '_') containing only the two .ipynb files."""
import sys
import zipfile
from pathlib import Path

surnames = sorted(s.lower() for s in sys.argv[1:])  # e.g. python make_zip.py Wei Kang <third surname>
if len(surnames) < 2:
    sys.exit("usage: python make_zip.py SURNAME1 SURNAME2 [SURNAME3]")
sub = Path(__file__).parent.parent / "submission"
out = sub / ("_".join(surnames) + ".zip")
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for name in ("assignment_module_one.ipynb", "assignment_module_two.ipynb"):
        z.write(sub / name, arcname=name)
print("wrote", out)
