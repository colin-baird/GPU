#!/usr/bin/env python3
"""Tests for the evaluation-order check in `lint_timing_naming.py`.

Runnable standalone (`python3 tools/test_lint_timing_naming.py`). The
fixture cases run in-process on the stage arrays below and need no
libclang; one case derives the order from the repository's
`timing_model.cpp`.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import lint_timing_naming as lint  # noqa: E402
import pipeline_order as po  # noqa: E402

FIXTURE_CPP = """\
enum class TickStage : uint8_t {
    Gather,
    Cache,
    Fetch,
    Decode,
    MemFabric,
    Drain,
    Retire,
};

namespace {
using S = TickStage;
// S::Decode in a comment is not an entry: { S::Fetch };
constexpr S kNormalEvaluate[] = {
    S::Gather,     // before the cache
    S::Cache,
    S::MemFabric,
    S::Drain,
    S::Fetch,
    S::Decode,
    S::Retire,
};
constexpr S kPanicEvaluate[] = { S::Cache, S::MemFabric, S::Drain };
constexpr S kNormalCommit[] = { S::Decode, S::Fetch };
constexpr int kUnrelated[] = { 1, 2 };
const char* kUrl = "http://not-a-comment";
}

void TimingModel::evaluate_stage(TickStage stage) {
    switch (stage) {
        case TickStage::Gather:    gather_file_->evaluate(); return;
        case TickStage::Cache:     cache_->evaluate(); return;
        case TickStage::Fetch:     fetch_->evaluate(); return;
        case TickStage::Decode:    decode_->evaluate(); return;
        case TickStage::MemFabric: mem_if_->evaluate_fabric(); return;
        case TickStage::Drain:     cache_->drain_write_buffer(); return;
        case TickStage::Retire:
            if (const auto& x = opcoll_->current_output()) {
                auto bits = request_.value();
                request_.drive(bits);
            }
            return;
        default:
            break;
    }
}

bool TimingModel::tick() {
    for (TickStage stage : kPanicEvaluate) evaluate_stage(stage);
    for (TickStage stage : kNormalEvaluate) evaluate_stage(stage);
    for (TickStage stage : kNormalCommit) commit_stage(stage, false);
    return true;
}
"""

FIXTURE_H = """\
class TimingModel {
    std::unique_ptr<FetchStage> fetch_;
    std::unique_ptr<DecodeStage> decode_;
    std::unique_ptr<OperandCollector> opcoll_;
    std::unique_ptr<LoadGatherBufferFile> gather_file_;
    std::unique_ptr<L1Cache> cache_;
    ExternalMemoryInterface* mem_if_ = nullptr;  // back-pointer
};
"""


def _order(cpp=FIXTURE_CPP, header=FIXTURE_H):
    return po.derive_evaluation_order(cpp, header)


def _classify(reader, method, producer, callee, exceptions=None):
    check = lint.OrderCheck(_order())
    if exceptions is not None:
        check.exceptions = dict(exceptions)
    findings = []
    lint._classify_cross_module_read(
        "/fixture.cpp", 1, callee, producer, reader, method, check, findings)
    return findings, check


def _raises_parse_error(cpp, header=FIXTURE_H):
    try:
        po.derive_evaluation_order(cpp, header)
    except po.OrderParseError:
        return True
    return False


def test_derivation_reads_the_evaluate_loops():
    order = _order()
    assert list(order.sweeps) == ["kPanicEvaluate", "kNormalEvaluate"], order.sweeps
    normal = order.steps["kNormalEvaluate"]
    assert normal["LoadGatherBufferFile"] == [(0, "evaluate")]
    assert normal["L1Cache"] == [(1, "evaluate"), (3, "drain_write_buffer")]
    assert normal["ExternalMemoryInterface"] == [(2, "evaluate_fabric")]
    assert normal["FetchStage"] == [(4, "evaluate")]
    assert normal["DecodeStage"] == [(5, "evaluate")]
    assert normal["TimingModel"] == [(6, None)]
    assert "OperandCollector" not in normal
    assert "FetchStage" not in order.steps["kPanicEvaluate"]


def test_forward_under_real_order_backward_under_dataflow_list():
    # The dataflow list puts fetch upstream of decode, which read this as
    # back-pressure; fetch evaluates first, so decode has staged nothing.
    assert po.module_index("FetchStage") < po.module_index("DecodeStage")
    findings, _ = _classify("FetchStage", "evaluate", "DecodeStage", "next_slot")
    assert len(findings) == 1, findings
    assert "kNormalEvaluate" in findings[0].message


def test_backward_under_real_order_forward_under_dataflow_list():
    # The dataflow list puts the cache downstream of the gather file; the
    # gather file evaluates first, so the read sees this cycle's value.
    assert po.module_index("L1Cache") > po.module_index("LoadGatherBufferFile")
    findings, _ = _classify("L1Cache", "evaluate", "LoadGatherBufferFile",
                            "next_claim")
    assert findings == [], findings


def test_reader_method_selects_its_step():
    findings, _ = _classify("L1Cache", "drain_write_buffer",
                            "FixedLatencyMemory", "next_write_request_stall")
    assert findings == [], findings
    findings, _ = _classify("L1Cache", "evaluate", "FixedLatencyMemory",
                            "next_write_request_stall")
    assert sorted(f.message.split(" in ")[1].split()[0] for f in findings) == [
        "kNormalEvaluate", "kPanicEvaluate"], findings


def test_helper_method_counts_from_the_first_step():
    findings, _ = _classify("L1Cache", "drain_chain_head",
                            "ExternalMemoryInterface", "next_request_stall")
    assert len(findings) == 2, findings


def test_unorderable_read_is_flagged():
    findings, _ = _classify("FetchStage", "evaluate", "OperandCollector",
                            "next_output")
    assert len(findings) == 1 and "cannot be ordered" in findings[0].message


def test_self_and_orchestrator_reads_are_exempt():
    assert _classify("DecodeStage", "evaluate", "DecodeStage", "next_x")[0] == []
    assert _classify("TimingModel", "tick", "DecodeStage", "next_x")[0] == []


def test_exception_row_silences_and_must_match():
    key = ("FetchStage", "DecodeStage", "next_slot", "kNormalEvaluate")
    stale = ("CopyEngine", "L1Cache", "next_gone", "kPanicEvaluate")
    findings, check = _classify("FetchStage", "evaluate", "DecodeStage",
                                "next_slot", {key: "reason", stale: "reason"})
    assert findings == [], findings
    assert check.matched == {key}
    rows = check.unmatched_rows()
    assert len(rows) == 1 and "next_gone" in rows[0].message, rows


def test_unmatched_flag_is_not_silenced_by_another_row():
    other = ("FetchStage", "DecodeStage", "next_slot", "kPanicEvaluate")
    findings, _ = _classify("FetchStage", "evaluate", "DecodeStage",
                            "next_slot", {other: "reason"})
    assert len(findings) == 1, findings


def test_parse_errors():
    assert _raises_parse_error(
        FIXTURE_CPP.replace("S::Gather,     //", "S::Bogus,     //"))
    assert _raises_parse_error(
        FIXTURE_CPP.replace("case TickStage::Decode:", "case TickStage::Other:"))
    assert _raises_parse_error(FIXTURE_CPP, FIXTURE_H.replace("cache_;", "l1_;"))
    assert _raises_parse_error(
        FIXTURE_CPP.replace("evaluate_stage(stage);", "run(stage);"))


def test_comments_are_stripped_and_strings_kept():
    # A commented-out array naming a non-member must not parse; a `//` inside a
    # string must not hide the array that follows it on the line.
    cpp = FIXTURE_CPP.replace(
        "constexpr S kNormalEvaluate[] = {",
        '/* constexpr S kBogus[] = { S::Nope }; */\n'
        'const char* kSlashes = "//"; constexpr S kNormalEvaluate[] = {')
    assert list(_order(cpp).sweeps) == ["kPanicEvaluate", "kNormalEvaluate"]


def test_repository_order_derives():
    order = po.load_evaluation_order()
    assert {"kNormalEvaluate", "kPanicEvaluate"} <= set(order.sweeps), order.sweeps
    normal = order.steps["kNormalEvaluate"]
    assert normal["ALUUnit"][0][0] < normal["FetchStage"][0][0]
    for reader, producer, _callee, sweep in lint.ORDER_EXCEPTIONS:
        assert sweep == "*" or sweep in order.sweeps, sweep
        assert lint.ORDER_EXCEPTIONS[(reader, producer, _callee, sweep)]


def _all_tests():
    return [v for k, v in sorted(globals().items())
            if k.startswith("test_") and callable(v)]


def main():
    failures = 0
    for fn in _all_tests():
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except AssertionError as exc:
            failures += 1
            print(f"FAIL {fn.__name__}: {exc}")
    total = len(_all_tests())
    print(f"\n{total - failures}/{total} checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
