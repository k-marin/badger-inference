"""Advisory checks on source already supplied by compact agent tools."""

import re
from html.parser import HTMLParser
from pathlib import PurePosixPath

# Only recognize a literal selector and an unconditional first statement.
# Optional attributes, fallback expressions and guarded reads are common.
_NUMERIC_READ = re.compile(
    r"""^[ \t]*document\.querySelectorAll\(\s*(['"])(\.[A-Za-z_][\w-]{0,63})\1\s*\)"""
    r"\s*\.forEach\(\s*(?:\(\s*)?([a-zA-Z_$][\w$]{0,63})\s*(?:\)\s*)?=>\s*\{\s*"
    r"(?:const|let|var)\s+[\w$]+\s*=\s*Number\(\s*\3\.dataset\.([a-z][a-zA-Z0-9]{0,63})\s*\)"
    r"(?=\s*[;,])",
    re.ASCII | re.MULTILINE,
)


class _Markup(HTMLParser):
    def __init__(self):
        super().__init__()
        self.scripts = set()
        self.elements = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "script":
            self.scripts.add(attrs.get("src"))
        if attrs.get("class"):
            self.elements.append((attrs["class"].split(), attrs.keys()))


def _warning(markup, filename, source):
    """Find a required numeric data field missing on some matched elements."""
    if "dataset." not in source or not _NUMERIC_READ.search(source):
        return
    page = _Markup()
    try:
        page.feed(markup)
        page.close()
    except (ValueError, AssertionError):
        # Incomplete or unsupported markup must never block the tool loop.
        return
    if not {filename, "./" + filename} & page.scripts:
        return
    for match in _NUMERIC_READ.finditer(source):
        _, selector, item, key = match.groups()
        attribute = "data-" + re.sub("[A-Z]", lambda m: "-" + m[0].lower(), key)
        rows = [attrs for classes, attrs in page.elements if selector[1:] in classes]
        present = sum(attribute in attrs for attrs in rows)
        if 0 < present < len(rows):
            return (
                "Badger source warning at write time (no code executed). "
                f"Number({item}.dataset.{key}) reads {attribute} on each {selector} element. "
                f"Only {present} of {len(rows)} have it in the linked markup. "
                "Missing values convert to NaN. Child attributes are not inherited. "
                "Check that each instance reads from the element that owns the value."
            )


def annotate_writes(messages):
    """Attach a note to the affected result in the model's private message copy.

    Only pair confirmed full writes from the same task. Never open paths from
    a conversation or assume files remain unchanged across edits.
    """
    files = {}
    for previous, result in zip(messages, messages[1:]):
        if result["role"] == "user":
            files.clear()
        if result["role"] != "tool":
            continue
        calls = previous.get("tool_calls") or ()
        if len(calls) != 1 or calls[0]["id"] != result["tool_call_id"]:
            files.clear()
            continue
        if result["name"] == "read":
            continue
        args = calls[0]["function"]["arguments"]
        path = args.get("filePath")
        if result["name"] not in ("write", "edit") or not isinstance(path, str):
            files.clear()
            continue
        path = PurePosixPath(path)
        if path.suffix not in (".html", ".js"):
            continue
        if result["name"] == "edit":
            files.pop(path.suffix, None)
            continue
        text = args.get("content")
        if (result["content"].strip() != "Wrote file successfully."
                or not isinstance(text, str) or len(text) > 131072):
            files.pop(path.suffix, None)
            continue
        other = ".html" if path.suffix == ".js" else ".js"
        files[path.suffix] = (path, text)
        if other not in files or files[other][0].parent != path.parent:
            continue
        script, source = files[".js"]
        note = _warning(files[".html"][1], script.name, source)
        if note:
            result["content"] += "\n\n" + note
