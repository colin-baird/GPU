#!/usr/bin/env python3
"""Lint: references written in comments resolve.

    tools/lint_comment_refs.py [--repo-root DIR] [--git-ref REF]
                               [--kinds KIND[,KIND...]] [--summary]
                               [--report-only] [ROOT ...]

Scans the comment text (via `comment_strip.split`) of every `.sv .svh .h
.hpp .cpp` file under the roots (default: `comment_strip.DEFAULT_ROOTS`) and
reports, one per line,

    path:line: [kind] citation

KINDS

  section      A section citation that names no heading. Recognised forms:
                 `§4.7`, `§ 4.7`, `§§4.6`, `spec §4.7`, `spec sec 4.7`,
                 `spec section 4.7`, a bare `sec 4.7` / `sec. 4.7`,
                 `Appendix B.3`, and list continuations of any of these
                 (`sec 4.3/4.7`, `sec 4.7, 5.7` -- a continuation number
                 must be dotted; `§4.4/§4.5` is two citations). A bare `section 3.9` is not
                 attributed to the spec (vendor guides are cited that way).
               The section is looked up in resources/gpu_architectural_spec.md
               unless a document is named immediately before the citation
               (`trace_and_perf_counters.md sec 4.8`, across a line break
               too): then it is looked up in that document when the document
               exists and has numbered headings, and skipped otherwise.
               Citations after the word `contract`, `schema`, `standard`,
               `playbook` or `discipline` name a document that is not the spec and are
               skipped, as are word-titled sections (`§ Imports`). Headings
               inside fenced code blocks do not count.
  path         A file path or basename ending in .sv .svh .h .hpp .cpp .py
               .md .f that is not in the repository. A bare basename matches
               any tracked file of that name; a path with directories matches
               a tracked path exactly or as a `/`-aligned suffix (leading `/`,
               `./` and `../` are dropped). A basename a build script names
               (a generated or fetched file) also resolves; the tools' tests
               and the lints (FIXTURE_SCRIPTS) are not build scripts. Not
               checked: tokens holding glob
               or template characters (`*`, `<unit>`, `{a,b}`, `$`), tokens
               inside an index (`[w][entry.f]`, an SV struct member), URLs,
               angle-bracket includes outside `gpu_sim/`, Verilator-generated
               headers (`V<module>...`), and the external headers listed in
               EXTERNAL_FILES.
  sim-symbol   In rtl/ comments only. A simulator symbol that is not an
               identifier anywhere in the code (comments stripped) of the
               files under sim/. Two forms are attributed to the simulator:
                 1. `Scope::member` (backticked or not). Skipped when the
                    scope is an SV package (`*_pkg`, or declared `package`
                    under rtl/), is `std`, or is an identifier found outside
                    sim/ but not in it (a testbench harness class). Every
                    component must be a sim/ identifier, except that a scope
                    found nowhere in the repository's code is reported only
                    when it is PascalCase.
                 2. A backticked lone identifier, optionally with `()`, in a
                    comment paragraph that mentions the simulator (`sim`,
                    `simulator`, `timing model`, a `sim/` or `gpu_sim/`
                    path). Reported only when it is found nowhere in the
                    repository's C/C++/SV code, does not carry an RTL signal
                    suffix (`_q _d _n _i _o`), and is either written as a call
                    (`name()`), names a C++ member (`name_`, `kName`), is a
                    PascalCase type name of two or more words (`IssueStage`),
                    or is snake_case with an underscore -- so plain English
                    words, RTL constants (all caps) and mixed-case notation
                    (`prev_C`) are never claimed.
               A paragraph is a run of comments on consecutive lines, ended
               by an empty comment line.

Line-number citations are `lint_history_vocab.py`'s (`line-cite`).

Every file -- the scanned sources, the spec, the identifier index and the
path listing -- is read through `comment_strip.open_tree`: from `--git-ref`
when it is given, else from the working tree.

Exit status: 0 when clean (or with --report-only), 1 when findings exist,
2 on a usage error.
"""

import argparse
import fnmatch
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from comment_strip import DEFAULT_ROOTS, SKIP_DIR_PARTS, language_of, open_tree, split  # noqa: E402

SPEC_PATH = "resources/gpu_architectural_spec.md"
KINDS = ("section", "path", "sim-symbol")
# Scripts whose file names are examples and test fixtures, not files the
# build makes: the tools' tests and the lints' own help text.
FIXTURE_SCRIPTS = ("tools/test_*.py", "tools/lint_*.py")

# Headers a comment may cite that live outside the repository.
EXTERNAL_FILES = {
    "verilated.h", "verilated_vcd_c.h", "verilated_fst_c.h", "verilated_cov.h",
    "verilated_threads.h", "verilatedos.h", "svdpi.h",
    "catch.hpp", "catch_all.hpp", "catch_test_macros.hpp",
    "memory_system.h", "dramsim3.h", "configuration.h", "dram_system.h",
    "controller.h", "command_queue.h", "channel_state.h",
    "riscv_test.h", "test_macros.h", "encoding.h",
}

# Path prefixes of trees outside the repository (the AWS HDK, system dirs).
EXTERNAL_PREFIXES = ("hdk/", "aws-fpga/", "opt/", "usr/")

# ---------------------------------------------------------------------------
# Indexes

_IDENT_RE = re.compile(r"[A-Za-z_]\w*")
_HEADING_RE = re.compile(r"^#{1,6}\s+(?:Appendix\s+)?([A-Z]|\d+)((?:\.\d+)*)\.?(?=[\s:]|$)")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_SV_PACKAGE_RE = re.compile(r"\bpackage\s+([A-Za-z_]\w*)\s*;")
_SCRIPT_NAME_RE = re.compile(r"[A-Za-z_][\w.\-]*\.(?:sv|svh|h|hpp|cpp|py|md|f)\b")
_CODE_EXTS = (".sv", ".svh", ".v", ".vh", ".h", ".hpp", ".hh", ".c", ".cc", ".cpp", ".cxx")


def heading_numbers(md_text):
    """Section numbers (`4.6.1`, `B`, `B.3`) of the markdown headings."""
    numbers = set()
    fenced = False
    for line in md_text.split("\n"):
        if _FENCE_RE.match(line):
            fenced = not fenced
            continue
        if fenced:
            continue
        m = _HEADING_RE.match(line)
        if m:
            head = m.group(1)
            # A lone capital letter only counts as an appendix heading.
            if head.isalpha() and not re.match(r"^#{1,6}\s+(Appendix\s+[A-Z]\b|[A-Z]\.\d)", line):
                continue
            numbers.add(head + m.group(2))
    return numbers


class Index:
    """Everything the checks look things up in, built lazily from a Tree."""

    def __init__(self, tree):
        self.tree = tree
        self._basenames = {p.rsplit("/", 1)[-1] for p in tree.paths}
        self._headings = {}
        self._sim_ids = None
        self._all_ids = None
        self._nonsim_ids = None
        self._sv_packages = None
        self._script_names = None

    def path_exists(self, token):
        """True when `token` names a file in the tree (see the header)."""
        if "/" not in token:
            found = token in self._basenames
        else:
            found = self.resolve_path(token) is not None
        return found or token.rsplit("/", 1)[-1] in self.script_names

    @property
    def script_names(self):
        """Basenames a tracked build script names: files the build generates
        or fetches, which a checkout does not hold."""
        if self._script_names is None:
            scripts = [p for p in self.tree.paths
                       if (p.rsplit("/", 1)[-1] in ("CMakeLists.txt", "Makefile")
                           or p.endswith((".cmake", ".py", ".sh")))
                       and not any(fnmatch.fnmatchcase(p, g) for g in FIXTURE_SCRIPTS)]
            self.tree.prefetch(scripts)
            self._script_names = set()
            for p in scripts:
                for m in _SCRIPT_NAME_RE.finditer(self.tree.read(p)):
                    self._script_names.add(m.group(0))
        return self._script_names

    def resolve_path(self, token):
        """The tree path `token` names, or None (ambiguous suffixes pick the first)."""
        if self.tree.has(token):
            return token
        suffix = "/" + token
        for p in self.tree.paths:
            if p.endswith(suffix):
                return p
        return None

    def headings(self, md_path):
        if md_path not in self._headings:
            self._headings[md_path] = heading_numbers(self.tree.read(md_path))
        return self._headings[md_path]

    def _build_ids(self):
        code_paths = [p for p in self.tree.paths if p.endswith(_CODE_EXTS)
                      and not any(part in SKIP_DIR_PARTS for part in p.split("/"))]
        self.tree.prefetch(code_paths)
        self._sim_ids, self._nonsim_ids = set(), set()
        self._sv_packages = set()
        for p in code_paths:
            text = self.tree.read(p)
            lang = language_of(p)
            code = "\n".join(split(text, lang)[0])
            ids = set(_IDENT_RE.findall(code))
            if p.startswith("sim/"):
                self._sim_ids |= ids
            else:
                self._nonsim_ids |= ids
            if lang == "sv":
                self._sv_packages.update(_SV_PACKAGE_RE.findall(code))
        self._all_ids = self._sim_ids | self._nonsim_ids

    @property
    def sim_ids(self):
        if self._sim_ids is None:
            self._build_ids()
        return self._sim_ids

    @property
    def nonsim_ids(self):
        if self._nonsim_ids is None:
            self._build_ids()
        return self._nonsim_ids

    @property
    def all_ids(self):
        if self._all_ids is None:
            self._build_ids()
        return self._all_ids

    @property
    def sv_packages(self):
        if self._sv_packages is None:
            self._build_ids()
        return self._sv_packages


# ---------------------------------------------------------------------------
# Comment paragraphs


def paragraphs(comments):
    """Group `(line_index, text)` comments into paragraphs: runs on
    consecutive lines, ended by an empty comment line."""
    groups = []
    current = []
    last = None
    for idx, text in comments:
        if current and (last is None or idx != last + 1):
            groups.append(current)
            current = []
        if not text.strip(" \t/*!-=#"):
            if current:
                groups.append(current)
            current = []
            last = idx
            continue
        current.append((idx, text))
        last = idx
    if current:
        groups.append(current)
    return groups


# ---------------------------------------------------------------------------
# Check 1: section citations

_SECTION_RE = re.compile(
    r"(?:(?P<lead>"
    r"§+\s*"
    r"|\b[Ss]pec(?:ification)?\s+(?:[Ss]ec(?:tion|t)?\.?|§+)\s*"
    r"|\b[Ss]ec\.?\s+"
    r")(?P<num>\d+(?:\.\d+)*|[A-Z](?:\.\d+)+)"
    r"|\bAppendix\s+(?P<app>[A-Z](?:\.\d+)*))"
    r"(?![\w]|\.\d)")
_CONT_RE = re.compile(
    r"\s*(?:/|,|-|–|\band\b|\bor\b)\s*(?P<num>\d+\.\d+(?:\.\d+)*)(?![\w]|\.\d)")
# What may sit between a document's name and the section number.
_TO_NUMBER = r"[`'\")\]]*[,:]?\s*(?:§+|[Ss]ec(?:tion|t)?\.?|Appendix)?\s*$"
_DOC_BEFORE_RE = re.compile(r"([\w./-]+\.md)" + _TO_NUMBER)
_OTHER_DOC_WORD_RE = re.compile(
    r"\b(?:[Cc]ontract|[Ss]chema|[Ss]tandard|[Pp]laybook|[Dd]iscipline)" + _TO_NUMBER)
# A vendor document id right before the citation (`UG-01068 §3.12`, `UG573 §2`).
_VENDOR_DOC_RE = re.compile(r"\b[A-Z]{2,}-?\d{2,}" + _TO_NUMBER)


def _section_doc(before, index):
    """The markdown path a citation preceded by `before` refers to, or None
    to skip it."""
    m = _DOC_BEFORE_RE.search(before)
    if m:
        name = m.group(1).lstrip("./")
        if name.endswith("gpu_architectural_spec.md"):
            return SPEC_PATH
        return index.resolve_path(name) or ""
    if _OTHER_DOC_WORD_RE.search(before) or _VENDOR_DOC_RE.search(before):
        return None
    return SPEC_PATH


def _joined(prev_text, text):
    """`prev_text` and `text` as one run of prose: a word broken across the
    line break after `_`, `-` or `/` is rejoined, anything else gets a space."""
    tail = prev_text.rstrip()
    if re.search(r"\w[_/-]$", tail) and not tail.endswith(" -"):
        return tail + text.lstrip()
    return tail + " " + text


def _named_docs(comments, index):
    """Markdown documents other than the spec named anywhere in `comments`."""
    docs = set()
    prev_idx, prev_text = None, ""
    for idx, text in comments:
        run = _joined(prev_text, text) if prev_idx == idx - 1 else text
        for m in re.finditer(r"[\w./-]+\.md\b", run):
            found = index.resolve_path(m.group(0).lstrip("./"))
            if found and found != SPEC_PATH:
                docs.add(found)
        prev_idx, prev_text = idx, text
    return docs


def check_sections(path, comments, index):
    findings = []
    other_docs = None
    prev_idx, prev_text = None, ""
    for idx, text in comments:
        carry = prev_text if prev_idx == idx - 1 else ""
        for m in _SECTION_RE.finditer(text):
            before = _joined(carry, text[:m.start()]).rstrip()
            doc = _section_doc(before, index)
            if not doc:
                continue
            heads = index.headings(doc)
            if not heads:
                continue
            nums = [(m.group(0).strip(), m.group("num") or m.group("app"))]
            pos = m.end()
            while True:
                c = _CONT_RE.match(text, pos)
                if not c:
                    break
                nums.append((f"{c.group('num')} (after {m.group(0).strip()})", c.group("num")))
                pos = c.end()
            for shown, num in nums:
                if num in heads:
                    continue
                if doc == SPEC_PATH:
                    # An unprefixed number the spec lacks may cite another
                    # document this file names (a trace-schema section).
                    if other_docs is None:
                        other_docs = _named_docs(comments, index)
                    if any(num in index.headings(d) for d in other_docs):
                        continue
                    cite = shown
                else:
                    cite = f"{doc.rsplit('/', 1)[-1]} {shown}"
                findings.append((path, idx + 1, "section", cite))
        prev_idx, prev_text = idx, text
    return findings


# ---------------------------------------------------------------------------
# Check 2: file paths

_PATH_EXTS = ("sv", "svh", "h", "hpp", "cpp", "py", "md", "f")
_PATH_RE = re.compile(
    r"(?<![\w/.\-*>})$%@~\\])"
    r"(?P<tok>(?:\.{1,2}/|/)?(?:[\w.\-]+/)*[A-Za-z_][\w.\-]*\.(?:" + "|".join(_PATH_EXTS) + r"))"
    r"(?![\w\-*<{$]|\.\w)")
_VERILATOR_GEN_RE = re.compile(r"^V[a-z]\w*\.(?:h|cpp)$")


def _normalise_path(tok):
    tok = tok.lstrip("/")
    while tok.startswith(("./", "../")):
        tok = tok[tok.index("/") + 1:]
    return tok


def _path_ok(tok, index):
    norm = _normalise_path(tok)
    base = norm.rsplit("/", 1)[-1]
    if not norm or base in EXTERNAL_FILES or _VERILATOR_GEN_RE.match(base):
        return True
    return norm.startswith(EXTERNAL_PREFIXES) or index.path_exists(norm)


def check_paths(path, comments, index):
    findings = []
    prev_idx, prev_text = None, ""
    for idx, text in comments:
        carry = prev_text.rstrip() if prev_idx == idx - 1 else ""
        prev_idx, prev_text = idx, text
        for m in _PATH_RE.finditer(text):
            tok = m.group("tok")
            start, end = m.span("tok")
            if re.search(r"\w+://\S*$", text[:start]):
                continue
            if (start > 0 and text[start - 1] == "[") or text[end:end + 1] == "]":
                continue
            if start > 0 and text[start - 1] == "<":
                if text[end:end + 1] == ">" and "gpu_sim/" not in tok:
                    continue
            # A name broken across the line break (`test_sfu_` / `timing.cpp`).
            candidates = [tok]
            broken = re.search(r"(?<![\w/.\-])[\w/.\-]*\w[_\-/]$", carry)
            if broken and not text[:start].strip():
                head = broken.group(0)
                candidates = [head + tok, head.rsplit("/", 1)[-1] + tok]
            if any(_path_ok(c, index) for c in candidates):
                continue
            findings.append((path, idx + 1, "path", candidates[0]))
    return findings


# ---------------------------------------------------------------------------
# Check 3: simulator symbols in rtl/ comments

_SCOPED_RE = re.compile(
    r"(?<![\w:])(?P<tok>[A-Za-z_]\w*(?:::~?[A-Za-z_]\w*)+)(?P<call>\(\))?(?![\w*<{])")
_BACKTICK_ID_RE = re.compile(r"`(?P<id>[A-Za-z_]\w*)(?P<call>\(\))?`")
_SIM_MENTION_RE = re.compile(
    r"(?<![\w/-])(?:[Ss]im|[Ss]imulator|SIMULATOR|[Tt]iming[ -]model)(?![\w-])"
    r"|(?<![\w])(?:gpu_)?sim/")
_RTL_SUFFIX_RE = re.compile(r"_(?:q|d|n|i|o)$")


def _scoped_finding(tok, index):
    parts = [p.lstrip("~") for p in tok.split("::")]
    scope = parts[0]
    if scope == "std" or scope.endswith("_pkg") or scope in index.sv_packages:
        return False
    if scope in index.nonsim_ids:
        # Used outside sim/ too (a testbench namespace, a generic name): only
        # a component found nowhere is attributable as stale.
        return any(p not in index.all_ids for p in parts[1:])
    if scope not in index.sim_ids:
        return scope[0].isupper()
    return any(p not in index.sim_ids for p in parts[1:])


def _cxx_looking(ident, call):
    if call:
        return True
    if ident.endswith("_") or re.match(r"^k[A-Z]", ident):
        return True
    if ident.upper() == ident:
        return False
    if re.match(r"^[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]*)+$", ident):
        return True
    # Simulator functions and members are snake_case; `prev_C` is notation.
    return "_" in ident.strip("_") and ident.lower() == ident


def check_sim_symbols(path, comments, index):
    if not path.startswith("rtl/"):
        return []
    findings = []
    for para in paragraphs(comments):
        para_text = " ".join(t for _, t in para)
        mentions_sim = _SIM_MENTION_RE.search(para_text) is not None
        for idx, text in para:
            for m in _SCOPED_RE.finditer(text):
                tok = m.group("tok")
                if _scoped_finding(tok, index):
                    findings.append((path, idx + 1, "sim-symbol", tok + (m.group("call") or "")))
            if not mentions_sim:
                continue
            for m in _BACKTICK_ID_RE.finditer(text):
                ident, call = m.group("id"), m.group("call")
                if _RTL_SUFFIX_RE.search(ident) or not _cxx_looking(ident, call):
                    continue
                if ident in index.all_ids:
                    continue
                findings.append((path, idx + 1, "sim-symbol", f"`{ident}{call or ''}`"))
    return findings


CHECKS = {
    "section": check_sections,
    "path": check_paths,
    "sim-symbol": check_sim_symbols,
}


# ---------------------------------------------------------------------------
# Driver


def scan(tree, roots=DEFAULT_ROOTS, kinds=KINDS):
    """All findings as (path, line, kind, citation), sorted by path and line."""
    sources = tree.sources(roots)
    index = Index(tree)
    findings = []
    for p in sources:
        _, comments = split(tree.read(p), language_of(p))
        for kind in KINDS:
            if kind in kinds:
                findings.extend(CHECKS[kind](p, comments, index))
    order = {k: i for i, k in enumerate(KINDS)}
    findings.sort(key=lambda f: (f[0], f[1], order[f[2]]))
    return findings


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("roots", nargs="*", default=DEFAULT_ROOTS,
                        help="directories to scan, relative to the repo root")
    parser.add_argument("--repo-root",
                        default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    parser.add_argument("--git-ref", default=None,
                        help="read every file from this git ref instead of the working tree")
    parser.add_argument("--kinds", default=",".join(KINDS),
                        help="comma-separated checks to run (default: all of %s)" % ",".join(KINDS))
    parser.add_argument("--summary", action="store_true",
                        help="print per-kind counts instead of the findings")
    parser.add_argument("--report-only", action="store_true",
                        help="exit 0 even when findings exist")
    args = parser.parse_args(argv)

    kinds = [k.strip() for k in args.kinds.split(",") if k.strip()]
    unknown = [k for k in kinds if k not in KINDS]
    if unknown:
        parser.error(f"unknown kind(s): {', '.join(unknown)}; choose from {', '.join(KINDS)}")

    try:
        tree = open_tree(args.repo_root, args.git_ref)
    except subprocess.CalledProcessError as exc:
        print(f"lint_comment_refs: git failed: {exc.stderr.decode(errors='replace').strip()}",
              file=sys.stderr)
        return 2

    findings = scan(tree, args.roots, kinds)
    if args.summary:
        for kind in KINDS:
            if kind in kinds:
                count = sum(1 for f in findings if f[2] == kind)
                print(f"{kind}: {count}")
        print(f"total: {len(findings)}")
    else:
        for p, line, kind, cite in findings:
            print(f"{p}:{line}: [{kind}] {cite}")
    if findings and not args.report_only:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
