"""Formatting for explicit HTML/CSS/JS bundles in text-only V4 chat."""
import re


def web_bundle(body):
    from .protocol import clean

    messages = body.get("messages", [])
    if not messages or messages[-1].get("role") != "user":
        return ()
    text = clean(messages[-1]["content"])
    if not (re.search(r"(?i)\b(?:create|generate|build|write)\b", text)
            and re.search(r"(?i)\b(?:three|3)\s+(?:separate\s+)?files\b", text)
            and re.search(r"(?i)\bseparate\s+(?:code\s+blocks?|files)\b", text)):
        return ()
    files = {}
    for name, ext in re.findall(r"(?i)(?<![\w.-])([\w-]+\.(html|css|js))\b", text):
        if files.setdefault(ext.lower(), name) != name:
            return ()
    if len(files) != 3:
        return ()
    return tuple((files[k], lang) for k, lang in
                 (("html", "html"), ("css", "css"), ("js", "javascript")))


def continuation(text, bundle):
    """On early EOS resume only a recognized, nonempty code section."""
    fences = list(re.finditer(r"(?m)^[ \t]*```([^\n]*)$", text))
    if not fences:
        return ""
    for index, fence in enumerate(fences):
        pos = index // 2
        if pos >= len(bundle):
            return ""
        label = fence[1].strip().lower()
        if index % 2:
            if label:
                return ""
        elif label != bundle[pos][1] and not (label == "js" and bundle[pos][1] == "javascript"):
            return ""
    count = (len(fences)+1)//2
    tail = text[fences[-1].end():].strip()
    if len(fences) % 2:
        if not tail:
            return ""
        close = "\n```"
    elif tail:
        return ""
    else:
        close = ""
    if count == len(bundle):
        return close
    name, lang = bundle[count]
    return close + f"\n\n## {name}\n\n```{lang}\n"


def complete(text, bundle):
    """Finish only after three nonempty, explicitly requested web sections."""
    if not bundle or "```" not in text[-8:] or not text.rstrip().endswith("```"):
        return False
    fences = list(re.finditer(r"(?m)^[ \t]*```([^\n]*)$", text))
    if len(fences) != 2 * len(bundle):
        return False
    for (_, lang), start, end in zip(bundle, fences[::2], fences[1::2]):
        label = start[1].strip().lower()
        if label != lang and not (lang == "javascript" and label == "js"):
            return False
        if end[1].strip() or not text[start.end():end.start()].strip():
            return False
    return True
