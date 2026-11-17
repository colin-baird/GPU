# RTL unit design notes

One note per RTL unit whose correctness rests on an argument too long for its
source comments. The rule is `resources/rtl_coding_standard.md` § Comments.

A note is `<unit>.md`, named for the module, at most 200 lines, in four
sections:

1. **Contract** — what the unit promises its neighbours and what it requires
   of them, by port group.
2. **Schedule** — which cycle each thing happens in, anchored to named
   package constants rather than to numbers.
3. **Invariants** — each one stated once, with what checks it (an
   elaboration guard, an SVA file, a testbench case) or "unchecked".
4. **Why this shape** — the reasons for the structure that a reader could
   not recover from the code.

Present tense. No history, no measurements, no figures for a part that is not
the target. The source file keeps a one-line statement of each invariant and
a `Design note:` pointer; the note carries the argument. Most units need no
note.
