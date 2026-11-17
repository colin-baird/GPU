#!/usr/bin/env python3
"""Prove that a change to SystemVerilog or C/C++ files touched comments only.

    tools/check_comment_only.py --base <git-ref> [paths...]

With no paths, every `.sv/.svh/.h/.hpp/.cpp/...` file that differs from
`<git-ref>` in the working tree is checked. Exit status 0 when every checked
file passes, 1 otherwise.

A file passes when both of these hold against its content at `<git-ref>`:

  1. CODE IS IDENTICAL. With comments removed, blank lines dropped and
     whitespace inside a line collapsed, the two files are the same sequence
     of lines. Deleting, adding or rewriting comments passes; so does
     re-indenting. Re-wrapping a code line does not: a comment pass has no
     reason to move code between lines.

  2. TOOL-READ COMMENTS ARE WHERE THEY WERE. Some comments are read by tools:
     Verilator metacomments, synthesis pragmas, the `// no-reset:` tag, the
     timing-naming lint's annotations, clang-tidy and clang-format controls.
     Each is tied to a code line -- the line it shares, or for a comment on
     its own line the next code line -- and the (code line, tags) pairs must
     match in order. Rewording the free text after a tag passes; moving,
     dropping or adding a tag does not.

A new file, a deleted file, or a path that is not SystemVerilog or C/C++ is
reported as not checkable and fails, so a comment-only claim cannot quietly
cover a file this tool never read.
"""

import argparse
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from comment_strip import git_ref_tree, language_of, split, work_tree  # noqa: E402

# Comment text a tool reads. The captured text is the tag's identity, so
# `verilator lint_off WIDTH` and `verilator lint_off UNUSED` are different
# tags while two differently worded `no-reset:` reasons are the same one.
_TAG_RES = [
    re.compile(r"\bverilator\s+[a-z_]+(?:\s+[A-Z][A-Z0-9_]*)?"),
    re.compile(r"\b(?:synthesis|synopsys|pragma|altera)\s+[a-z_]+"),
    re.compile(r"\bno-reset:"),
    re.compile(r"\btiming-naming-allow:"),
    re.compile(r"^\s*(?:sim-instrumentation|test-only-override|back-pointer|config)\b"),
    re.compile(r"\bNOLINT(?:NEXTLINE|BEGIN|END)?\b"),
    re.compile(r"\bclang-format\s+(?:off|on)\b"),
    re.compile(r"\bIWYU\s+pragma\b"),
    re.compile(r"\bhistory-ok:"),
]


def _tags_in(comment_text):
    tags = []
    for tag_re in _TAG_RES:
        for match in tag_re.finditer(comment_text):
            tags.append(" ".join(match.group(0).split()))
    return tags


def fingerprint(text, lang):
    """`(code, tagged)`: the non-empty code lines, and for each code line that
    carries tool-read comments, `(code_line, sorted tags)`. Tags on a
    comment-only line attach to the next code line; tags after the last code
    line attach to an end-of-file marker."""
    code_lines, comments = split(text, lang)
    tags_at = {}
    for idx, comment_text in comments:
        found = _tags_in(comment_text)
        if found:
            tags_at.setdefault(idx, []).extend(found)

    code = []
    tagged = []
    pending = []
    for idx, line in enumerate(code_lines):
        here = tags_at.get(idx, [])
        if not line:
            pending.extend(here)
            continue
        code.append(line)
        owned = pending + here
        pending = []
        if owned:
            tagged.append((line, tuple(sorted(owned))))
    if pending:
        tagged.append(("<end of file>", tuple(sorted(pending))))
    return code, tagged


def _first_difference(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i, x, y
    if len(a) != len(b):
        i = min(len(a), len(b))
        return i, (a[i] if i < len(a) else "<nothing>"), (b[i] if i < len(b) else "<nothing>")
    return None


def compare(base_text, new_text, lang):
    """A list of failure messages; empty when the change is comment-only."""
    base_code, base_tags = fingerprint(base_text, lang)
    new_code, new_tags = fingerprint(new_text, lang)
    problems = []
    diff = _first_difference(base_code, new_code)
    if diff is not None:
        i, was, now = diff
        problems.append(
            f"code differs at code line {i + 1} "
            f"({len(base_code)} -> {len(new_code)} code lines)\n"
            f"      was: {was}\n      now: {now}")
    diff = _first_difference(base_tags, new_tags)
    if diff is not None:
        i, was, now = diff
        problems.append(
            f"tool-read comments differ at tagged line {i + 1}\n"
            f"      was: {was}\n      now: {now}")
    return problems


def _changed_paths(repo_root, base):
    out = subprocess.run(["git", "-C", repo_root, "diff", "--name-only", base, "--"],
                         capture_output=True, text=True)
    if out.returncode != 0:
        raise SystemExit(f"check_comment_only: git diff failed: {out.stderr.strip()}")
    return [p for p in out.stdout.split("\n") if p and language_of(p)]


def check_path(base_tree, new_tree, base, path):
    """Failure messages for one path: `base_tree` holds it as it was,
    `new_tree` as it is."""
    lang = language_of(path)
    if lang is None:
        return ["not a SystemVerilog or C/C++ file; not checkable"]
    if not base_tree.has(path):
        return [f"no such file at {base}; a new file is not a comment-only change"]
    if not new_tree.has(path):
        return ["file deleted; not a comment-only change"]
    return compare(base_tree.read(path), new_tree.read(path), lang)


def main(argv):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", required=True,
                        help="git ref holding the files as they were")
    parser.add_argument("--repo-root", default=None,
                        help="repository root (default: this script's parent)")
    parser.add_argument("paths", nargs="*",
                        help="files to check, relative to the repository root "
                             "(default: every changed source file)")
    args = parser.parse_args(argv)
    repo_root = args.repo_root or os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))

    paths = args.paths or _changed_paths(repo_root, args.base)
    try:
        base_tree = git_ref_tree(repo_root, args.base)
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"check_comment_only: cannot read {args.base}: "
                         f"{exc.stderr.decode(errors='replace').strip()}")
    new_tree = work_tree(repo_root)
    rels = [os.path.relpath(p, repo_root) if os.path.isabs(p) else p for p in paths]
    base_tree.prefetch(rels)
    failures = 0
    for rel in rels:
        problems = check_path(base_tree, new_tree, args.base, rel)
        if problems:
            failures += 1
            print(f"FAIL {rel}")
            for problem in problems:
                print(f"    {problem}")
        else:
            print(f"ok   {rel}")
    print(f"check_comment_only: {len(paths) - failures}/{len(paths)} files "
          f"comment-only against {args.base}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
