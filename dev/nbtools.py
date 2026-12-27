"""Small helpers to assemble the submission notebooks from the tested code in *_core.py."""
import re
from pathlib import Path

import nbformat

HERE = Path(__file__).parent


def segments(core_file):
    """Split a core file into {name: source} at '# %% [name]' markers."""
    text = (HERE / core_file).read_text()
    parts = re.split(r"^# %% \[(\w+)\]\n", text, flags=re.M)
    return {parts[i]: parts[i + 1].strip("\n") + "\n" for i in range(1, len(parts), 2)}


def md(text):
    return nbformat.v4.new_markdown_cell(text.strip("\n"))


def code(text):
    return nbformat.v4.new_code_cell(text.strip("\n"))


def group_info():
    return md("""
| Name | Student ID | Email |
|---|---|---|
| Jinqi Wei | TODO | jinqi.wei@studio.unibo.it |
| Shengbo Kang | TODO | TODO |
| Weijie TODO | TODO | TODO |
""")


def save(cells, path, original=None):
    nb = nbformat.v4.new_notebook()
    nb.cells = cells
    nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}}
    if original is not None:
        nb.metadata.update({k: v for k, v in original.metadata.items() if k == "colab"})
    nbformat.write(nb, str(path))
