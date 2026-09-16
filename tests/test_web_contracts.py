from html.parser import HTMLParser
from pathlib import Path
import re
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]


class Markup(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.ids, self.links = [], []
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.append(attrs["id"])
        if "href" in attrs:
            self.links.append(attrs["href"])


@pytest.mark.parametrize("page,script", [("index.html", "app.js"),
                                         ("sensor-lab.html", "sensor-lab.js"),
                                         ("learn.html", "learn.js")])
def test_markup_ids_and_local_script_references(page, script):
    markup = Markup((ROOT/"viewer"/page).read_text())
    assert len(markup.ids) == len(set(markup.ids)), "duplicate HTML ID"
    source = (ROOT/"viewer"/script).read_text()
    used = set(re.findall(r'\$\("([\w-]+)"\)', source))
    assert used <= set(markup.ids), used - set(markup.ids)
    assert all(link[1:] in markup.ids for link in markup.links if link.startswith("#"))


def test_glossary_without_browser():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is optional; run node tests/glossary.test.mjs when installed")
    subprocess.run([node, "tests/glossary.test.mjs"], cwd=ROOT, check=True, capture_output=True)
