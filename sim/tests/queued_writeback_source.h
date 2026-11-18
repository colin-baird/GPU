#pragma once

#include "gpu_sim/timing/execution_unit.h"
#include "gpu_sim/timing/reg.h"

#include <cstddef>
#include <deque>

namespace gpu_sim {

// Test-only writeback source: tests enqueue() pre-built entries and the arbiter pops them via
// consume_result(). Both stage on queue_.next_mut() and commit at once, so the arbiter sees
// the change the same cycle; seed_next() and commit() are empty.
class QueuedWritebackSource : public ExecutionUnit, public RegisteredStage {
public:
    explicit QueuedWritebackSource(ExecUnit type) : type_(type) {
        register_state(&queue_);
    }

    void enqueue(const WritebackEntry& entry) {
        if (entry.valid) {
            queue_.next_mut().push_back(entry);
            queue_.commit();
        }
    }

    void seed_next() override {}
    void evaluate() override {}
    void commit() override {}
    void reset() override { reset_all(); }
    bool current_busy() const override { return false; }
    bool current_has_result() const override { return !queue_.current().empty(); }

    WritebackEntry consume_result() override {
        WritebackEntry entry = queue_.current().front();
        queue_.next_mut().pop_front();
        queue_.commit();
        return entry;
    }

    ExecUnit get_type() const override { return type_; }

    size_t queue_depth() const { return queue_.current().size(); }

private:
    ExecUnit type_;
    // Enrolled only so reset_all() clears it; the mutators commit it themselves.
    Reg<std::deque<WritebackEntry>> queue_;
};

} // namespace gpu_sim
