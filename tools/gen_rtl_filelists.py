#!/usr/bin/env python3
"""Check the RTL file lists (`rtl/*.f`) against the sources they name.

    tools/gen_rtl_filelists.py --check [--order] [--rtl-root DIR] [LIST.f ...]
    tools/gen_rtl_filelists.py --emit TOP [--rtl-root DIR]

Each `rtl/<name>.f` names the files that elaborate the module `<name>`, one
path per line relative to `rtl/`, `#` comments allowed. The lists are written
by hand and stay checked in; this tool computes what each one must hold and
reports where it differs.

The dependency graph is read from the comment-stripped text of every `.sv`
file under `SOURCE_DIRS` (plus any file a list names outside them):

  * a file depends on the file defining a module it instantiates: a known
    module name followed by `#(`, or by an instance name and `(` or `[`;
  * a file depends on the file defining a package it references, through
    `import <pkg>::` or a `<pkg>::` name.

Names that no scanned file defines (vendor primitives, keywords) are not
dependencies, and every arm of a `` `ifdef `` counts. A name defined in two
files (a probe's stand-in for a core unit) resolves to the one the list
names, else to the `prim/` / `common/` / `core/` copy. A list's closure is
every file reachable from the file defining its top.

`--check` reports, one line per finding, and exits 1 if any is not waived:

  missing    a closure file the list does not name
  surplus    a listed file outside the closure
  duplicate  a file named twice
  absent     a listed path with no file behind it
  order      a file listed before a package it references (Verilator and
             Yosys read the files in list order, so a package must precede
             its users)
  notop      no scanned file defines the list's top

A missing or surplus file the list keeps on purpose is recorded in `WAIVERS`
with its reason and is reported as `waived`, not as a failure.

The canonical order is one total order over all scanned files: a
topological sort (every dependency before its user) that breaks ties by
group (packages, then `prim/`, `common/`, `core/`, everything else) and then
by path. A list's canonical form is its closure in that order, so no two
lists order a pair of files differently. `--order` also prints, without
failing, each list whose order is not canonical; `--emit TOP` prints the
canonical list for a top.
"""

import argparse
import heapq
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from comment_strip import split  # noqa: E402

SOURCE_DIRS = ("prim", "common", "core", "synth")
GROUP_RANK = {"prim": 1, "common": 2, "core": 3}

# (list basename, kind, path) -> reason. kind is "missing" or "surplus".
_UNUSED_DISPATCH_PKG = ("unreferenced: issue_pkg restates dispatch_pkg's geometry "
                        "instead of importing it; drop the entry to retire this")
WAIVERS = {
    ("fetch_unit", "surplus", "core/dispatch_pkg.sv"): _UNUSED_DISPATCH_PKG,
    ("instr_buffer", "surplus", "core/dispatch_pkg.sv"): _UNUSED_DISPATCH_PKG,
    ("scoreboard", "surplus", "core/dispatch_pkg.sv"): _UNUSED_DISPATCH_PKG,
}

_DEF = re.compile(r"\b(module|package)\s+(?:automatic\s+|static\s+)?([A-Za-z_]\w*)")
_INST = re.compile(r"\b([A-Za-z_]\w*)\s*(?:#\s*\(|[A-Za-z_]\w*\s*[\(\[])")
_PKG_REF = re.compile(r"\b([A-Za-z_]\w*)\s*::")


class Source:
    """One `.sv` file: what it defines and the names it uses."""

    def __init__(self, rel, text):
        self.rel = rel
        self.code = " ".join(split(text, "sv")[0])
        self.modules = set()
        self.packages = set()
        for kind, name in _DEF.findall(self.code):
            (self.modules if kind == "module" else self.packages).add(name)
        self.is_package = bool(self.packages) and not self.modules
        rank = 0 if self.is_package else GROUP_RANK.get(rel.split("/", 1)[0], 4)
        self.key = (rank, rel)
        self.insts = set()
        self.pkgs = set()

    def resolve_uses(self, module_names, package_names):
        """Keep the instantiated modules and referenced packages that some
        scanned file defines, other than this one."""
        for m in _INST.finditer(self.code):
            name = m.group(1)
            if name in module_names and name not in self.modules:
                self.insts.add(name)
        self.pkgs = {p for p in _PKG_REF.findall(self.code)
                     if p in package_names and p not in self.packages}


class Tree:
    """Every scanned source, which files define each name, and the canonical
    order."""

    def __init__(self, rtl_root, extra_rels=()):
        rels = set(extra_rels)
        for top in SOURCE_DIRS:
            for dirpath, _, files in os.walk(os.path.join(rtl_root, top)):
                for f in files:
                    if f.endswith(".sv"):
                        rels.add(os.path.relpath(os.path.join(dirpath, f), rtl_root))
        self.sources = {}
        for rel in sorted(rels):
            path = os.path.join(rtl_root, rel)
            if os.path.isfile(path):
                with open(path, encoding="utf-8") as fh:
                    self.sources[rel] = Source(rel, fh.read())
        # name -> defining files, best first: a module defined twice (a probe's
        # stand-in for a core unit) resolves to the core copy unless the list
        # names the other.
        self.defs = {}
        for src in sorted(self.sources.values(), key=lambda s: s.key):
            for name in src.modules | src.packages:
                self.defs.setdefault(name, []).append(src.rel)
        modules = {n for s in self.sources.values() for n in s.modules}
        packages = {n for s in self.sources.values() for n in s.packages}
        for src in self.sources.values():
            src.resolve_uses(modules, packages)
        self.rank = self._canonical_rank()

    def file_of(self, name, listed=()):
        files = self.defs[name]
        return next((f for f in files if f in listed), files[0])

    def deps(self, rel, listed=()):
        src = self.sources[rel]
        return {self.file_of(n, listed) for n in src.insts | src.pkgs} - {rel}

    def pkg_deps(self, rel):
        return {self.file_of(p) for p in self.sources[rel].pkgs}

    def _canonical_rank(self):
        deps = {rel: self.deps(rel) for rel in self.sources}
        users = {rel: set() for rel in self.sources}
        for rel, d in deps.items():
            for dep in d:
                users[dep].add(rel)
        pending = {rel: len(d) for rel, d in deps.items()}
        key = {rel: src.key for rel, src in self.sources.items()}
        heap = [key[rel] for rel, n in pending.items() if n == 0]
        heapq.heapify(heap)
        order = []
        while heap:
            _, rel = heapq.heappop(heap)
            order.append(rel)
            for user in users[rel]:
                pending[user] -= 1
                if pending[user] == 0:
                    heapq.heappush(heap, key[user])
        # Files on a dependency cycle are never ready; they go last, by key.
        placed = set(order)
        order += sorted((r for r in self.sources if r not in placed), key=key.get)
        return {rel: i for i, rel in enumerate(order)}

    def closure(self, top, listed=()):
        """Files reachable from the file defining `top`, or None if no
        scanned file defines it. Names resolve to `listed` files first."""
        if top not in self.defs:
            return None
        start = self.file_of(top, listed)
        seen = {start}
        stack = [start]
        while stack:
            for dep in self.deps(stack.pop(), listed):
                if dep not in seen:
                    seen.add(dep)
                    stack.append(dep)
        return seen

    def canonical(self, files):
        return sorted(files, key=self.rank.get)


def read_list(path):
    """A list's entries in order, comments and blank lines dropped."""
    entries = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line and not line.startswith("#"):
                entries.append(line)
    return entries


def check_list(tree, name, entries):
    """[(kind, detail, waiver key or None)] for one list. A waived finding
    has kind "waived" and the key of its `WAIVERS` entry."""
    findings = []
    seen = set()
    for rel in entries:
        if rel in seen:
            findings.append(("duplicate", rel, None))
        seen.add(rel)
        if rel not in tree.sources:
            findings.append(("absent", rel, None))
    want = tree.closure(name, seen)
    if want is None:
        findings.append(("notop", name, None))
        want = seen
    for kind, files in (("missing", want - seen), ("surplus", seen - want)):
        for rel in sorted(files):
            key = (name, kind, rel)
            if key in WAIVERS:
                findings.append(("waived", f"{kind} {rel}: {WAIVERS[key]}", key))
            else:
                findings.append((kind, rel, None))
    position = {}
    for i, rel in enumerate(entries):
        position.setdefault(rel, i)
    for i, rel in enumerate(entries):
        if rel not in tree.sources:
            continue
        for pkg in sorted(tree.pkg_deps(rel)):
            if position.get(pkg, -1) > i:
                findings.append(("order", f"{rel} before its package {pkg}", None))
    return findings


def order_differs(tree, entries):
    known = [rel for rel in dict.fromkeys(entries) if rel in tree.rank]
    return known != tree.canonical(known)


def find_lists(rtl_root, names):
    if names:
        return [os.path.abspath(n) for n in names]
    return sorted(os.path.join(rtl_root, f) for f in os.listdir(rtl_root)
                  if f.endswith(".f"))


def run_check(rtl_root, list_paths, show_order, out):
    lists = {}
    for path in list_paths:
        lists[os.path.splitext(os.path.basename(path))[0]] = read_list(path)
    tree = Tree(rtl_root, {rel for entries in lists.values() for rel in entries})
    failures = 0
    used = set()
    unordered = []
    for name, entries in lists.items():
        for kind, detail, key in check_list(tree, name, entries):
            out.write(f"{name}.f: {kind}: {detail}\n")
            if key is None:
                failures += 1
            else:
                used.add(key)
        if order_differs(tree, entries):
            unordered.append(name)
    # A waiver for a checked list that no longer matches a finding is stale.
    for key in sorted(k for k in WAIVERS if k[0] in lists and k not in used):
        failures += 1
        out.write(f"{key[0]}.f: stale waiver: {key[1]} {key[2]}\n")
    if show_order:
        for name in unordered:
            out.write(f"{name}.f: order differs from canonical\n")
    out.write(f"{len(lists)} lists, {failures} findings, {len(used)} waived, "
              f"{len(unordered)} not in canonical order\n")
    return 1 if failures else 0


def run_emit(rtl_root, top, out):
    tree = Tree(rtl_root)
    files = tree.closure(top)
    if files is None:
        sys.stderr.write(f"no scanned file defines module {top}\n")
        return 1
    for rel in tree.canonical(files):
        out.write(rel + "\n")
    return 0


def main(argv=None):
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true",
                      help="check the lists (all of rtl/*.f unless named)")
    mode.add_argument("--emit", metavar="TOP",
                      help="print the canonical list for module TOP")
    parser.add_argument("--order", action="store_true",
                        help="with --check, also name each list not in canonical order")
    parser.add_argument("--rtl-root", default=os.path.join(os.path.dirname(here), "rtl"))
    parser.add_argument("lists", nargs="*", help="list files (default: every rtl/*.f)")
    args = parser.parse_args(argv)
    rtl_root = os.path.abspath(args.rtl_root)
    if args.emit:
        return run_emit(rtl_root, args.emit, sys.stdout)
    return run_check(rtl_root, find_lists(rtl_root, args.lists), args.order, sys.stdout)


if __name__ == "__main__":
    sys.exit(main())
