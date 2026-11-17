#!/usr/bin/env python3
"""Split SystemVerilog or C/C++ source text into code and comments, and read
the source tree the comment tools scan.

Shared by `check_comment_only.py` (the proof that a change touched comments
only), the comment lints (`lint_history_vocab.py`, `lint_comment_budget.py`,
`lint_comment_refs.py`) and `rtl/tb/mutant_drift_guard.py` (which compares a
unit against its mutant copy with comments ignored).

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

`open_tree(repo_root, git_ref=None)` returns a `Tree`: the repository's file
list and contents, read from `git_ref` with read-only git plumbing when one is
given, else from the working tree (tracked plus untracked-not-ignored files,
or a directory walk outside a git checkout). `Tree.sources(roots)` lists the
files under `roots` that end in `SOURCE_EXTS`; `DEFAULT_ROOTS` are the roots
the comment lints scan unless told otherwise.
"""

import os
import re
import subprocess

_WS = re.compile(r"\s+")

DEFAULT_ROOTS = ("rtl/core", "rtl/common", "rtl/prim", "sim/src", "sim/include", "runner")
SOURCE_EXTS = (".sv", ".svh", ".h", ".hpp", ".cpp")
SKIP_DIR_PARTS = frozenset({"build", ".git", "node_modules", "__pycache__", "vendor",
                            "third_party"})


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


class Tree:
    """The repository at one snapshot: its sorted file list and, on demand,
    file contents. `read` of a path the snapshot does not hold returns ''."""

    def __init__(self, paths, reader, batch=None):
        self.paths = sorted(paths)
        self._pathset = set(self.paths)
        self._reader = reader
        self._batch = batch
        self._cache = {}

    def has(self, path):
        return path in self._pathset

    def read(self, path):
        if path not in self._cache:
            self._cache[path] = self._reader(path) if path in self._pathset else ""
        return self._cache[path]

    def prefetch(self, paths):
        """Load many files in one go when the reader can."""
        wanted = [p for p in paths if p not in self._cache and p in self._pathset]
        if self._batch is not None and wanted:
            self._cache.update(self._batch(wanted))

    def sources(self, roots=DEFAULT_ROOTS, exts=SOURCE_EXTS):
        """The paths under `roots` ending in `exts`, outside SKIP_DIR_PARTS,
        sorted; their contents are prefetched."""
        roots = [r.strip("/") for r in roots]
        found = [p for p in self.paths if p.endswith(exts)
                 and any(p == r or p.startswith(r + "/") for r in roots)
                 and not any(part in SKIP_DIR_PARTS for part in p.split("/"))]
        self.prefetch(found)
        return found


def dict_tree(files):
    """A Tree over an in-memory {path: text} map."""
    return Tree(files.keys(), files.__getitem__)


def _git_batch(repo_root, ref, paths):
    """{path: text} for each blob `ref:path`; a path git reports missing, or
    whose object is not a blob, is left out."""
    proc = subprocess.run(
        ["git", "-C", repo_root, "cat-file", "--batch"],
        input="".join(f"{ref}:{p}\n" for p in paths).encode(),
        check=True, capture_output=True)
    out = proc.stdout
    result = {}
    pos = 0
    for p in paths:
        nl = out.index(b"\n", pos)
        header = out[pos:nl].decode(errors="replace").split()
        pos = nl + 1
        # "<sha> <type> <size>" precedes content; "<name> missing" has none.
        if len(header) != 3 or not header[2].isdigit():
            continue
        size = int(header[2])
        if header[1] == "blob":
            result[p] = out[pos:pos + size].decode("utf-8", errors="replace")
        pos += size + 1
    return result


def git_ref_tree(repo_root, ref):
    """The Tree at git ref `ref`."""
    listing = subprocess.run(
        ["git", "-C", repo_root, "ls-tree", "-r", "-z", "--name-only", ref],
        check=True, capture_output=True).stdout.decode(errors="replace")

    def batch(paths):
        return _git_batch(repo_root, ref, paths)
    return Tree([p for p in listing.split("\0") if p],
                lambda p: batch([p]).get(p, ""), batch)


def work_tree(repo_root):
    """The Tree of the working tree under `repo_root`."""
    proc = subprocess.run(
        ["git", "-C", repo_root, "ls-files", "-z", "-c", "-o", "--exclude-standard"],
        capture_output=True)
    if proc.returncode == 0:
        paths = {p for p in proc.stdout.decode(errors="replace").split("\0") if p}
        paths = {p for p in paths if os.path.lexists(os.path.join(repo_root, p))}
    else:
        paths = set()
        for dirpath, dirnames, filenames in os.walk(repo_root):
            dirnames[:] = [d for d in dirnames
                           if d not in SKIP_DIR_PARTS and not d.startswith(".")]
            for fn in filenames:
                rel = os.path.relpath(os.path.join(dirpath, fn), repo_root)
                paths.add(rel.replace(os.sep, "/"))

    def reader(path):
        try:
            with open(os.path.join(repo_root, path), encoding="utf-8", errors="replace") as f:
                return f.read()
        except OSError:
            return ""
    return Tree(paths, reader)


def open_tree(repo_root, git_ref=None):
    """`git_ref_tree` when `git_ref` is given, else `work_tree`."""
    return git_ref_tree(repo_root, git_ref) if git_ref else work_tree(repo_root)
