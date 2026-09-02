// The grid-barrier join's registered ranks (spec §4.9.1): the sync node's
// two-cycle release from the last SM's exported ready, its single fire per
// epoch and re-arm only after every ready has fallen, the retired-and-drained
// drop-out arm, the all-retired machine that never fires, and the SM export
// face's one-rank stagger between all-arrived and drained.

#include "catch.hpp"
#include "gpu_sim/timing/gbar_sync_node.h"

#include <vector>

using namespace gpu_sim;

namespace {

std::vector<GbarSyncNode::Inputs> inputs(std::initializer_list<bool> ready,
                                         std::initializer_list<bool> inactive = {},
                                         std::initializer_list<bool> drained = {}) {
    std::vector<GbarSyncNode::Inputs> in(ready.size());
    size_t i = 0;
    for (bool r : ready) in[i++].ready = r;
    i = 0;
    for (bool x : inactive) in[i++].inactive = x;
    i = 0;
    for (bool d : drained) in[i++].drained = d;
    return in;
}

} // namespace

TEST_CASE("Sync node: the release stands at the pins two cycles after the last ready, plus the pin rank",
          "[gbar_sync_node][timing]") {
    GbarSyncNode node(2);
    CHECK(node.current_armed());
    // SM 0 ready first; SM 1 not yet. Nothing fires while one is missing.
    for (int i = 0; i < 5; ++i) {
        node.step(inputs({true, false}));
        CHECK_FALSE(node.current_release_q());
        CHECK_FALSE(node.current_release());
    }
    // Cycle E: SM 1's ready stands at the node's input. The input rank
    // captures it at E's edge, the fire is decided over the rank during E+1
    // and the broadcast register sets at E+1's edge; the pin rank carries it
    // one cycle later.
    node.step(inputs({true, true}));   // captured into rdy_q
    CHECK_FALSE(node.current_release_q());
    node.step(inputs({true, true}));   // fire over rdy_q -> release_q
    CHECK(node.current_release_q());
    CHECK_FALSE(node.current_release());
    CHECK_FALSE(node.current_armed());
    node.step(inputs({true, true}));   // release_q -> pin
    CHECK(node.current_release());
    CHECK_FALSE(node.current_release_q());
    CHECK(node.release_count() == 1);
}

TEST_CASE("Sync node: one fire per epoch however long the readies stand",
          "[gbar_sync_node][single_fire]") {
    GbarSyncNode node(3);
    for (int i = 0; i < 20; ++i) node.step(inputs({true, true, true}));
    CHECK(node.release_count() == 1);
    CHECK_FALSE(node.current_armed());
    CHECK_FALSE(node.current_release());
}

TEST_CASE("Sync node: re-arms only after every SM's ready has fallen, then fires the next epoch",
          "[gbar_sync_node][rearm]") {
    GbarSyncNode node(2);
    for (int i = 0; i < 4; ++i) node.step(inputs({true, true}));
    REQUIRE(node.release_count() == 1);
    // SM 0's ready falls and rises again (a fast SM parked at the NEXT
    // barrier) while SM 1's never fell: still disarmed.
    node.step(inputs({false, true}));
    for (int i = 0; i < 5; ++i) {
        node.step(inputs({true, true}));
        CHECK_FALSE(node.current_armed());
    }
    CHECK(node.release_count() == 1);
    // SM 1's ready falls once: both have now been seen low, the node re-arms
    // (the sticky record survives SM 0's ready having risen again).
    node.step(inputs({true, false}));
    node.step(inputs({true, false}));
    CHECK(node.current_armed());
    // The next epoch fires as soon as both stand again.
    node.step(inputs({true, true}));
    node.step(inputs({true, true}));
    CHECK(node.current_release_q());
    CHECK(node.release_count() == 2);
}

TEST_CASE("Sync node: a retired-and-drained SM joins through the drop-out arm",
          "[gbar_sync_node][retired]") {
    GbarSyncNode node(2);
    // SM 1 retired but NOT drained: holds the grid.
    for (int i = 0; i < 4; ++i) {
        node.step(inputs({true, false}, {false, true}, {true, false}));
        CHECK_FALSE(node.current_release_q());
    }
    // Its drain rises: the join completes without SM 1 ever presenting ready.
    node.step(inputs({true, false}, {false, true}, {true, true}));
    node.step(inputs({true, false}, {false, true}, {true, true}));
    CHECK(node.current_release_q());
    CHECK(node.release_count() == 1);
}

TEST_CASE("Sync node: an all-retired machine never fires", "[gbar_sync_node][retired]") {
    GbarSyncNode node(2);
    for (int i = 0; i < 10; ++i) {
        node.step(inputs({false, false}, {true, true}, {true, true}));
        CHECK_FALSE(node.current_release_q());
    }
    CHECK(node.release_count() == 0);
    CHECK(node.current_armed());
}

TEST_CASE("SM export face: ready registers the all-arrived rank with this cycle's drain",
          "[gbar_sync_node][face]") {
    GbarSmFace face;
    GbarSmFace::Inputs in;
    // All-arrived rises at cycle A with the drain already true: ready stands
    // two cycles after the plane completes (the predicate register, then the
    // export register).
    in.all_arrived = true;
    in.drained = true;
    face.step(in);
    CHECK(face.current_all_arrived());
    CHECK_FALSE(face.current_ready());
    face.step(in);
    CHECK(face.current_ready());
    CHECK(face.current_drained());

    // The drain completing AFTER the arrivals reaches ready one cycle after
    // it rises — not two — because ready samples the drain the same cycle.
    GbarSmFace late_drain;
    in.all_arrived = true;
    in.drained = false;
    late_drain.step(in);
    late_drain.step(in);
    CHECK_FALSE(late_drain.current_ready());
    in.drained = true;
    late_drain.step(in);
    CHECK(late_drain.current_ready());

    // A consumed release forces the all-arrived rank low for that cycle,
    // whatever the plane holds, so the exported ready falls for at least one
    // cycle after every release.
    in.all_arrived = true;
    in.drained = true;
    in.release_taken = true;
    face.step(in);
    CHECK_FALSE(face.current_all_arrived());
    in.release_taken = false;
    face.step(in);
    CHECK_FALSE(face.current_ready());
    face.step(in);
    CHECK(face.current_ready());
}
