#!/usr/bin/env python3
"""Split SystemVerilog or C/C++ source text into code and comments.

Shared by `check_comment_only.py` (the proof that a change touched comments
only) and `rtl/tb/mutant_drift_guard.py` (which compares a unit against its
mutant copy with comments ignored).

`split(text, lang)` returns `(code_lines, comments)`:

  * `code_lines` has one entry per source line: that line with every comment
    removed and internal whitespace collapsed (so re-indenting a line, or
    deleting a comment that shared it, leaves the entry unchanged). A line
    that held only a comment, or nothing, is an empty string.
  * `comments` is a list of `(line_index, text)` in source order, one entry
    per comment-bearing line (a block comment contributes one entry per line
    it spans).

String literals are honoured, so `//` or `/*` inside one is code. For C++
that includes raw strings and character literals; a `'` that follows an
alphanumeric is a digit separator, not a literal. SystemVerilog has no
character literals (`'` there belongs to sized constants and casts).
"""

import re

_WS = re.compile(r"\s+")


def split(text, lang):
    """See the module docstring. `lang` is 'sv' or 'cpp'."""
    if lang not in ("sv", "cpp"):
        raise ValueError(f"unknown language {lang!r}")
    lines = text.split("\n")
    code = [[] for _ in lines]
    comments = []
    comment_parts = {}

    def add_comment(idx, piece):
        comment_parts.setdefault(idx, []).append(piece)

    n = len(text)
    i = 0
    line = 0
    in_block = False
    while i < n:
        ch = text[i]
        if in_block:
            end = text.find("*/", i)
            stop = n if end < 0 else end
            chunk = text[i:stop]
            for k, piece in enumerate(chunk.split("\n")):
                if k:
                    line += 1
                add_comment(line, piece)
            if end < 0:
                i = n
            else:
                i = end + 2
                in_block = False
                # A block comment separates the tokens around it.
                code[line].append(" ")
            continue
        if ch == "\n":
            line += 1
            i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            end = text.find("\n", i)
            stop = n if end < 0 else end
            add_comment(line, text[i + 2:stop])
            i = stop
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            in_block = True
            i += 2
            continue
        if ch == '"':
            raw = None
            if lang == "cpp" and i > 0 and text[i - 1] == "R":
                raw = re.match(r'"([^()\\\s]{0,16})\(', text[i:])
            if raw is not None:
                closer = ")" + raw.group(1) + '"'
                end = text.find(closer, i)
                stop = n if end < 0 else end + len(closer)
            else:
                j = i + 1
                while j < n and text[j] != '"' and text[j] != "\n":
                    j += 2 if text[j] == "\\" else 1
                stop = min(j + 1, n)
            literal = text[i:stop]
            for k, piece in enumerate(literal.split("\n")):
                if k:
                    line += 1
                code[line].append(piece)
            i = stop
            continue
        if ch == "'" and lang == "cpp" and not (i > 0 and text[i - 1].isalnum()):
            j = i + 1
            while j < n and text[j] != "'" and text[j] != "\n":
                j += 2 if text[j] == "\\" else 1
            stop = min(j + 1, n)
            code[line].append(text[i:stop])
            i = stop
            continue
        code[line].append(ch)
        i += 1

    code_lines = [_WS.sub(" ", "".join(parts)).strip() for parts in code]
    for idx in sorted(comment_parts):
        comments.append((idx, " ".join(comment_parts[idx])))
    return code_lines, comments


def code_only(text, lang):
    """The non-empty code lines of `text`, comments and blank lines dropped."""
    code_lines, _ = split(text, lang)
    return [c for c in code_lines if c]


def language_of(path):
    """'sv', 'cpp', or None for a path this module does not handle."""
    lower = path.lower()
    if lower.endswith((".sv", ".svh", ".v", ".vh")):
        return "sv"
    if lower.endswith((".h", ".hpp", ".hh", ".c", ".cc", ".cpp", ".cxx")):
        return "cpp"
    return None
