#!/usr/bin/env python3
"""Lint: the RTL style rules slang-tidy and Verilator do not check.

    tools/lint_rtl_style.py [--repo-root DIR] [--report-only] [--summary]
                            [--rules RULE[,RULE...]] [FILE ...]

Reads the comment-stripped text (via `comment_strip.split`) of every `.sv`
file under the roots each rule names, or of the FILEs given, and reports one
line per finding:

    path:line: [rule] message

RULES (resources/rtl_coding_standard.md)

  q-suffix   A signal assigned by a nonblocking assignment in an `always_ff`
             block whose name does not end in `_q` (§ Naming). The name is
             the base identifier of the target, before any select or member;
             a concatenation target is not checked. Roots: rtl/core,
             rtl/common (prim wrapper internals are exempt).
  no-reset   An `always_ff` block whose first statement is not a reset
             branch (`if (!<..rst..>` or `if (~<..rst..>`) and that carries
             no `// no-reset:` tag (§ No-reset state). The tag counts on the
             `always_ff` line or above it, up to a blank line or the end of
             an earlier block, or in that same span above the declaration of
             every register the block assigns. Roots: rtl/core, rtl/common.
  macro      A compiler directive other than `ifdef / `ifndef / `elsif /
             `else / `endif, or a macro use; and an `ifdef or `ifndef with no
             comment on its line or directly above it (§ No flop macros).
             Roots: rtl/core, rtl/common, rtl/prim.

Exit status is 1 when any finding is reported, unless `--report-only` is
given; `--summary` adds a count per rule.
"""

import argparse
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from comment_strip import split  # noqa: E402

RULE_ROOTS = {
    "q-suffix": ("rtl/core", "rtl/common"),
    "no-reset": ("rtl/core", "rtl/common"),
    "macro": ("rtl/core", "rtl/common", "rtl/prim"),
}
RULES = tuple(RULE_ROOTS)
NO_RESET_TAG = "no-reset:"
CONDITIONALS = frozenset({"ifdef", "ifndef", "elsif", "else", "endif"})

_ALWAYS_FF = re.compile(r"\balways_ff\b")
_BLOCK_TOKEN = re.compile(r"\b(begin|end)\b")
_FOR_HEADER = re.compile(r"\bfor\s*\(")
_BLOCK_END = re.compile(r"\b(?:end\w*|always\w*)\b")
_RESET_FIRST = re.compile(r"^(?:begin\b(?:\s*:\s*\w+)?\s*)?if\s*\(\s*[!~]\s*\w*rst\w*\b")
# A nonblocking target at statement start: after `;`, `begin`, `else`, a case
# label's `:`, or a closing `)` of an `if` / event / loop header.
_NBA_TARGET = re.compile(
    r"(?:^|[;:)]|\bbegin\b|\belse\b)\s*([A-Za-z_]\w*)"
    r"\s*(?:\[[^;\[\]]*(?:\[[^;\[\]]*\][^;\[\]]*)*\]\s*|\.\s*\w+\s*)*<=")
_DIRECTIVE = re.compile(r"`(\w+)")


def _match_paren(text, open_idx):
    """Index just past the parenthesis that closes the one at `open_idx`."""
    depth = 0
    for i in range(open_idx, len(text)):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                return i + 1
    return len(text)


def _body_span(code, start):
    """(begin, end) offsets of the statement after the event control that
    starts at or after `start`."""
    at = code.find("@", start)
    if at < 0:
        return start, start
    i = at + 1
    while i < len(code) and code[i].isspace():
        i += 1
    i = _match_paren(code, i) if i < len(code) and code[i] == "(" else i
    while i < len(code) and code[i].isspace():
        i += 1
    if code.startswith("begin", i) and not code[i + 5:i + 6].isalnum():
        depth = 0
        for m in _BLOCK_TOKEN.finditer(code, i):
            depth += 1 if m.group(1) == "begin" else -1
            if depth == 0:
                return i, m.end()
        return i, len(code)
    stop = code.find(";", i)
    while stop >= 0 and re.match(r"\s*else\b", code[stop + 1:]):
        stop = code.find(";", stop + 1)
    return i, (len(code) if stop < 0 else stop + 1)


def _blank_for_headers(body):
    """`body` with every `for (...)` header replaced by spaces."""
    out = list(body)
    for m in _FOR_HEADER.finditer(body):
        end = _match_paren(body, m.end() - 1)
        for k in range(m.end() - 1, end):
            if out[k] != "\n":
                out[k] = " "
    return "".join(out)


def _tag_above(code_lines, comment_at, line, tag):
    """True when a comment on `line`, or on the comment-only lines directly
    above it, holds `tag`."""
    k = line
    while k >= 0:
        text = comment_at.get(k)
        if k < line and (code_lines[k] or text is None):
            return False
        if text is not None and tag in text:
            return True
        k -= 1
    return False


def _tag_in_paragraph(raw_lines, code_lines, comment_at, line, tag):
    """True when `tag` is in a comment on `line` or on the lines above it,
    up to a blank line or a line that ends or opens another block."""
    k = line
    while k >= 0:
        text = comment_at.get(k)
        if text is not None and tag in text:
            return True
        k -= 1
        if k < 0 or not raw_lines[k].strip() or _BLOCK_END.search(code_lines[k]):
            return False
    return False


def scan_text(rel, text, rules=RULES):
    """Findings `(line, rule, message)` for one file's text, 1-based lines."""
    raw_lines = text.split("\n")
    code_lines, comments = split(text, "sv")
    comment_at = dict(comments)
    code = "\n".join(code_lines)
    findings = []

    def line_of(offset):
        return code.count("\n", 0, offset)

    def declared_tagged(name):
        decl = re.compile(r"\b(?:logic|reg|bit)\b[^;]*\b" + re.escape(name) + r"\b")
        for k, line in enumerate(code_lines):
            if decl.search(line):
                return _tag_in_paragraph(raw_lines, code_lines, comment_at, k, NO_RESET_TAG)
        return False

    if "q-suffix" in rules or "no-reset" in rules:
        for m in _ALWAYS_FF.finditer(code):
            first = line_of(m.start())
            b, e = _body_span(code, m.end())
            body = code[b:e]
            targets = {}
            for t in _NBA_TARGET.finditer(_blank_for_headers(body)):
                targets.setdefault(t.group(1), line_of(b + t.start(1)) + 1)
            if "no-reset" in rules and not _RESET_FIRST.match(body) \
                    and not _tag_in_paragraph(raw_lines, code_lines, comment_at, first,
                                              NO_RESET_TAG) \
                    and not (targets and all(declared_tagged(n) for n in targets)):
                findings.append((first + 1, "no-reset",
                                 "always_ff with no reset branch first and no "
                                 "`// no-reset:` tag"))
            if "q-suffix" in rules:
                findings.extend((line, "q-suffix",
                                 f"`{name}` is assigned in always_ff without the _q suffix")
                                for name, line in targets.items() if not name.endswith("_q"))

    if "macro" in rules:
        for idx, line in enumerate(code_lines):
            for d in _DIRECTIVE.finditer(line):
                word = d.group(1)
                if word not in CONDITIONALS:
                    findings.append((idx + 1, "macro", f"`{word} in synthesizable code"))
                elif word in ("ifdef", "ifndef") and \
                        not _tag_above(code_lines, comment_at, idx, ""):
                    findings.append((idx + 1, "macro",
                                     f"`{word} with no comment naming the tool it serves"))
    return sorted(findings)


def _sources(repo_root, roots):
    found = []
    for root in roots:
        top = os.path.join(repo_root, root)
        for dirpath, dirnames, filenames in os.walk(top):
            dirnames.sort()
            for name in sorted(filenames):
                if name.endswith(".sv"):
                    found.append(os.path.relpath(os.path.join(dirpath, name), repo_root))
    return found


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo-root",
                    default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--rules", default=",".join(RULES))
    ap.add_argument("files", nargs="*")
    args = ap.parse_args(argv)
    rules = tuple(r for r in args.rules.split(",") if r)
    unknown = [r for r in rules if r not in RULE_ROOTS]
    if unknown:
        ap.error(f"unknown rule(s): {', '.join(unknown)}")

    per_file = {}
    for rule in rules:
        paths = ([os.path.relpath(os.path.abspath(f), args.repo_root) for f in args.files]
                 if args.files else _sources(args.repo_root, RULE_ROOTS[rule]))
        for rel in paths:
            per_file.setdefault(rel, []).append(rule)

    counts = dict.fromkeys(rules, 0)
    for rel in sorted(per_file):
        with open(os.path.join(args.repo_root, rel), encoding="utf-8") as fh:
            text = fh.read()
        for line, rule, msg in scan_text(rel, text, tuple(per_file[rel])):
            counts[rule] += 1
            print(f"{rel}:{line}: [{rule}] {msg}")
    total = sum(counts.values())
    if args.summary:
        for rule in rules:
            print(f"{rule}: {counts[rule]}")
        print(f"total: {total}")
    return 1 if total and not args.report_only else 0


if __name__ == "__main__":
    sys.exit(main())
