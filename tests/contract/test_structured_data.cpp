// Structured-data contract tests.
//
// Covers what the round-trip matrix and capability-gated suite
// deliberately left as gaps: arrays-of-structures (top-level +
// nested), al_delete_data at its three documented granularities,
// al_get_occurrences, and the realistic equilibrium-seed round trip.
//
// Every DISABLED_ expected-fail below is paired with a current-behavior
// tripwire and listed in TRACEABILITY.md (xfail bookkeeping table).
//
// Same idioms as the existing suite: al_contract.h for the fixture/generator
// layer, a per-file backend-capability table + TEST_P (test_capability_gated.cpp),
// and local DISABLED_/tripwire pairs for genuine defects, never frozen as spec.
//
// This is characterization work, not new product code: every "positive" test
// below asserts real, already-shipped C-ABI behavior; every DISABLED_/tripwire
// pair pins a real defect found by reading the backend sources directly
// (src/hdf5/, src/memory_backend.*, src/ascii_backend.*, src/flexbuffers_backend.*)
// and confirmed by running the test against the built library.

#include "al_contract.h"
#include "equilibrium_seed.h"

#include <al_lowlevel.h>
#include <al_const.h>

#include <gtest/gtest.h>

#include <cstdint>
#include <complex>
#include <cstdlib>
#include <string>
#include <tuple>
#include <vector>

using al_contract::BackendCase;
using al_contract::PulseId;

namespace {

constexpr const char* kIds = "magnetics";

// ===========================================================================
// Arrays of structures: top-level + nested, write -> iterate -> read.
// ===========================================================================
// Flexbuffers is excluded from the round-trip expectation, consistent with
// RoundTripMatrix's classification (test_roundtrip_matrix.cpp): it is a
// serializer, not a pulse store, and refuses reads within the same session
// for ordinary fields; AOS content is read via the same field read/write path
// so the same refusal applies.
// ASCII is a KnownDefect, not a plain refusal: al_begin_arraystruct_action's
// READ side reports size 0 unless the previous read was the leaf written
// right before the AOS. AsciiBackend::beginAction (READ_OP) indexes the whole
// file into `curcontent_map` and leaves the stream at EOF; a leaf read seeks
// through that map and stops right after the leaf, but beginArraystructAction
// ignores the map and only checks the next line of the stream. Reading an AOS
// first, as this
// fixture does, therefore always gets 0. See AosKnownDefects below for the
// paired DISABLED_/tripwire.
// MDSplus is a Divergence, not a defect: unlike every other
// backend here, it resolves paths against a real DD-baked model tree, so
// this fixture's synthetic field names ("elements"/"val", "outer"/"inner")
// have no corresponding node. Confirmed empirically: al_begin_arraystruct_action
// and the per-element al_write_data calls all report success (buffered in an
// in-memory MDSplus::Apd), but the AOS flush at al_end_action throws
// "%TREE-W-NNF, Node Not Found". Real DD-conformant AOS paths (e.g.
// equilibrium/time_slice/global_quantities/ip) round-trip through this exact
// same begin/write/iterate/end sequence without error — this is a structural
// requirement of MDSplus's storage model, not a bug, so it is
// not paired with a DISABLED_/tripwire like KnownDefect. See TRACEABILITY.md
// Part 4.
enum class AosExpect { RoundTrip, Refused, KnownDefect, Divergence };

struct AosBackendCase {
    int         id;
    const char* name;
    bool        on_disk;
    AosExpect   expect;
};

inline void PrintTo(const AosBackendCase& b, std::ostream* os) { *os << b.name; }

const AosBackendCase kAosBackends[] = {
    {HDF5_BACKEND, "HDF5", /*on_disk=*/true, AosExpect::RoundTrip},
    {MEMORY_BACKEND, "Memory", /*on_disk=*/false, AosExpect::RoundTrip},
    {ASCII_BACKEND, "ASCII", /*on_disk=*/true, AosExpect::KnownDefect},
    {FLEXBUFFERS_BACKEND, "Flexbuffers", /*on_disk=*/true, AosExpect::Refused},
#ifdef AL_CONTRACT_HAVE_MDSPLUS
    {MDSPLUS_BACKEND, "Mdsplus", /*on_disk=*/true, AosExpect::Divergence},
#endif
};

// Shared by AosMatrix and DeleteMatrix below (their backend-descriptor
// structs differ, but each carries the same id/on_disk pair).
int open_fresh_pulse(int backend_id, bool on_disk, const al_contract::TempBase& base,
                     const PulseId& pulse) {
    if (on_disk) base.make_legacy_tree(pulse);
    const std::string uri = al_contract::build_uri(backend_id, base.str(), pulse);
    EXPECT_FALSE(uri.empty());
    int pctx = -1;
    EXPECT_EQ(al_begin_dataentry_action(uri.c_str(), FORCE_CREATE_PULSE, &pctx).code, 0);
    return pctx;
}

class AosMatrix : public ::testing::TestWithParam<AosBackendCase> {
protected:
    al_contract::TempBase base_;
    PulseId pulse_{/*database=*/"test", /*version=*/"3", /*pulse=*/12, /*run=*/0};
};

TEST_P(AosMatrix, TopLevelWriteIterateRead) {
    const AosBackendCase b = GetParam();
    if (b.expect == AosExpect::KnownDefect) {
        GTEST_SKIP() << "known defect for " << b.name
                     << " AOS read — see AosKnownDefects.*";
    }
    if (b.expect == AosExpect::Divergence) {
        GTEST_SKIP() << b.name << " requires real DD-conformant AOS paths "
                        "-- this fixture's synthetic field "
                        "names are refused, not a defect. See "
                        "TRACEABILITY.md Part 4.";
    }
    const int pctx = open_fresh_pulse(b.id, b.on_disk, base_, pulse_);
    constexpr int kN = 3;

    // --- write: 3-element top-level AOS, one INTEGER field per element -----
    int op = -1;
    AL_ASSERT_OK(al_begin_global_action(pctx, kIds, "", WRITE_OP, &op));
    int size = kN;
    int aos = -1;
    al_status_t begin_status =
        al_begin_arraystruct_action(op, "elements", "", &size, &aos);
    for (int i = 0; i < kN && begin_status.code == 0; ++i) {
        AL_EXPECT_OK(al_contract::write_data<int>(aos, "val", {}, {100 + i}));
        if (i + 1 < kN) AL_EXPECT_OK(al_iterate_over_arraystruct(aos, 1));
    }
    if (aos != 0) AL_EXPECT_OK(al_end_action(aos));
    AL_ASSERT_OK(al_end_action(op));

    // --- read: same shape back ----------------------------------------------
    int op2 = -1;
    AL_ASSERT_OK(al_begin_global_action(pctx, kIds, "", READ_OP, &op2));
    int rsize = 0;
    int raos = -1;
    al_status_t read_status =
        al_begin_arraystruct_action(op2, "elements", "", &rsize, &raos);

    if (b.expect == AosExpect::RoundTrip) {
        AL_EXPECT_OK(begin_status);
        AL_EXPECT_OK(read_status);
        ASSERT_EQ(rsize, kN) << "AOS size must round-trip";
        for (int i = 0; i < rsize; ++i) {
            std::vector<int> shape, data;
            AL_EXPECT_OK(al_contract::read_data<int>(raos, "val", 0, &shape, &data));
            ASSERT_EQ(data.size(), 1u);
            EXPECT_EQ(data[0], 100 + i) << "element " << i << " mismatch";
            if (i + 1 < rsize) AL_EXPECT_OK(al_iterate_over_arraystruct(raos, 1));
        }
    } else {
        EXPECT_TRUE(begin_status.code != 0 || read_status.code != 0 || rsize == 0)
            << "expected the serializer backend to refuse the AOS read-back "
               "within the same session";
    }
    if (raos != 0) al_end_action(raos);
    al_end_action(op2);
    al_close_pulse(pctx, CLOSE_PULSE);
    al_end_action(pctx);
}

TEST_P(AosMatrix, NestedWriteIterateRead) {
    const AosBackendCase b = GetParam();
    if (b.expect == AosExpect::KnownDefect) {
        GTEST_SKIP() << "known defect for " << b.name
                     << " AOS read — see AosKnownDefects.*";
    }
    if (b.expect == AosExpect::Divergence) {
        GTEST_SKIP() << b.name << " requires real DD-conformant AOS paths "
                        "-- this fixture's synthetic field "
                        "names are refused, not a defect. See "
                        "TRACEABILITY.md Part 4.";
    }
    const int pctx = open_fresh_pulse(b.id, b.on_disk, base_, pulse_);
    constexpr int kOuter = 2, kInner = 2;

    // --- write: outer AOS of size 2, each element holds an inner AOS of size 2
    int op = -1;
    AL_ASSERT_OK(al_begin_global_action(pctx, kIds, "", WRITE_OP, &op));
    int outer_size = kOuter;
    int outer = -1;
    al_status_t outer_status =
        al_begin_arraystruct_action(op, "outer", "", &outer_size, &outer);
    for (int oi = 0; oi < kOuter && outer_status.code == 0; ++oi) {
        int inner_size = kInner;
        int inner = -1;
        AL_EXPECT_OK(al_begin_arraystruct_action(outer, "inner", "", &inner_size, &inner));
        for (int ii = 0; ii < kInner; ++ii) {
            AL_EXPECT_OK(al_contract::write_data<int>(inner, "val", {}, {oi * 10 + ii}));
            if (ii + 1 < kInner) AL_EXPECT_OK(al_iterate_over_arraystruct(inner, 1));
        }
        if (inner != 0) AL_EXPECT_OK(al_end_action(inner));
        if (oi + 1 < kOuter) AL_EXPECT_OK(al_iterate_over_arraystruct(outer, 1));
    }
    if (outer != 0) AL_EXPECT_OK(al_end_action(outer));
    AL_ASSERT_OK(al_end_action(op));

    // --- read: same nested shape back --------------------------------------
    int op2 = -1;
    AL_ASSERT_OK(al_begin_global_action(pctx, kIds, "", READ_OP, &op2));
    int router_size = 0;
    int router = -1;
    al_status_t router_status =
        al_begin_arraystruct_action(op2, "outer", "", &router_size, &router);

    if (b.expect == AosExpect::RoundTrip) {
        AL_EXPECT_OK(outer_status);
        AL_EXPECT_OK(router_status);
        ASSERT_EQ(router_size, kOuter);
        for (int oi = 0; oi < router_size; ++oi) {
            int rinner_size = 0;
            int rinner = -1;
            AL_EXPECT_OK(
                al_begin_arraystruct_action(router, "inner", "", &rinner_size, &rinner));
            ASSERT_EQ(rinner_size, kInner) << "nested AOS size must round-trip";
            for (int ii = 0; ii < rinner_size; ++ii) {
                std::vector<int> shape, data;
                AL_EXPECT_OK(al_contract::read_data<int>(rinner, "val", 0, &shape, &data));
                ASSERT_EQ(data.size(), 1u);
                EXPECT_EQ(data[0], oi * 10 + ii)
                    << "outer=" << oi << " inner=" << ii << " mismatch";
                if (ii + 1 < rinner_size) AL_EXPECT_OK(al_iterate_over_arraystruct(rinner, 1));
            }
            if (rinner != 0) al_end_action(rinner);
            if (oi + 1 < router_size) AL_EXPECT_OK(al_iterate_over_arraystruct(router, 1));
        }
    } else {
        EXPECT_TRUE(outer_status.code != 0 || router_status.code != 0 || router_size == 0)
            << "expected the serializer backend to refuse the nested AOS "
               "read-back within the same session";
    }
    if (router != 0) al_end_action(router);
    al_end_action(op2);
    al_close_pulse(pctx, CLOSE_PULSE);
    al_end_action(pctx);
}

INSTANTIATE_TEST_SUITE_P(
    Backends, AosMatrix, ::testing::ValuesIn(kAosBackends),
    [](const ::testing::TestParamInfo<AosBackendCase>& info) {
        return std::string(info.param.name);
    });

// ---------------------------------------------------------------------------
// ASCII AOS-read known defect: correct-contract DISABLED_ test
// paired with a current-behavior tripwire.
// ---------------------------------------------------------------------------
// With read_preceding_leaf, the leaf written right before the AOS is read
// first, which puts ASCII's stream on the AOS header line.
int ascii_aos_read_reported_size(bool read_preceding_leaf) {
    al_contract::TempBase base;
    PulseId pulse{"test", "3", 12, 0};
    base.make_legacy_tree(pulse);
    const std::string uri = al_contract::build_uri(ASCII_BACKEND, base.str(), pulse);
    int pctx = -1;
    EXPECT_EQ(al_begin_dataentry_action(uri.c_str(), FORCE_CREATE_PULSE, &pctx).code, 0);

    int op = -1;
    EXPECT_EQ(al_begin_global_action(pctx, kIds, "", WRITE_OP, &op).code, 0);
    EXPECT_EQ(al_contract::write_data<int>(op, "lead", {}, {7}).code, 0);
    int size = 3;
    int aos = -1;
    EXPECT_EQ(al_begin_arraystruct_action(op, "elements", "", &size, &aos).code, 0);
    for (int i = 0; i < 3; ++i) {
        EXPECT_EQ(al_contract::write_data<int>(aos, "val", {}, {100 + i}).code, 0);
        if (i + 1 < 3) EXPECT_EQ(al_iterate_over_arraystruct(aos, 1).code, 0);
    }
    EXPECT_EQ(al_end_action(aos).code, 0);
    EXPECT_EQ(al_end_action(op).code, 0);

    int rop = -1;
    EXPECT_EQ(al_begin_global_action(pctx, kIds, "", READ_OP, &rop).code, 0);
    if (read_preceding_leaf) {
        std::vector<int> shape, lead;
        EXPECT_EQ(al_contract::read_data<int>(rop, "lead", 0, &shape, &lead).code, 0);
    }
    int rsize = -1;
    int raos = -1;
    al_begin_arraystruct_action(rop, "elements", "", &rsize, &raos);
    if (raos != 0) al_end_action(raos);
    al_end_action(rop);
    al_close_pulse(pctx, CLOSE_PULSE);
    al_end_action(pctx);
    return rsize;
}

TEST(AosKnownDefects, DISABLED_AsciiAosReadReportsWrittenSize) {
    EXPECT_EQ(ascii_aos_read_reported_size(/*read_preceding_leaf=*/false), 3)
        << "reading an AOS back must report the size that was written, "
           "whatever was read before it";
}

TEST(AosKnownDefects, AsciiAosReadCurrentlyReportsZero) {
    EXPECT_EQ(ascii_aos_read_reported_size(/*read_preceding_leaf=*/false), 0)
        << "AsciiBackend now reports the correct AOS size when the AOS is the "
           "first read — enable "
           "AosKnownDefects.DISABLED_AsciiAosReadReportsWrittenSize "
           "(beginArraystructAction only checks the next stream line, "
           "ignoring curcontent_map)";
}

// The defect's boundary: right after the leaf that precedes it in the file,
// the AOS reads back correctly (EquilibriumSeedMatrix/ASCII relies on this).
TEST(AosKnownDefects, AsciiAosReadWorksRightAfterThePrecedingLeaf) {
    EXPECT_EQ(ascii_aos_read_reported_size(/*read_preceding_leaf=*/true), 3);
}

// ===========================================================================
// AoS topologies x data types, GLOBAL_OP (TO4 2.1.2 T06).
// ===========================================================================
// An AoS is static or dynamic only through the timebase argument of
// al_begin_arraystruct_action; a dynamic element carries its own "time"
// leaf. The timebase is what IMAS-Python sends without homogeneous time
// (imas/ids_metadata.py): the AoS path from its nearest AoS parent plus
// "/time", so "outer/time" and "inner/time". The four topologies of the proposal are built from
// synthetic paths, so MDSplus (model tree) and Flexbuffers (no same-session
// read) stay out, as in AosMatrix. DynamicInStatic has real instances: DD 4.1.1
// holds 54 dynamic AoS whose nearest AoS parent is static, among them
// core_sources/source/profiles_1d, which RealDynamicInStaticAos writes below.
// Every innermost element writes one leaf per sampled type, with values keyed
// on its position so a mixed-up element or a transposed array fails.
struct AosTopology {
    const char* name;
    const char* outer_timebase;
    const char* inner_timebase;  // nullptr: no nested AoS
};

inline void PrintTo(const AosTopology& t, std::ostream* os) { *os << t.name; }

const AosTopology kAosTopologies[] = {
    {"StaticTopLevel", "", nullptr},
    {"DynamicTopLevel", "outer/time", nullptr},
    {"StaticInDynamic", "outer/time", ""},
    {"DynamicInStatic", "", "inner/time"},
};

const AosBackendCase kAosTopologyBackends[] = {
    {HDF5_BACKEND, "HDF5", /*on_disk=*/true, AosExpect::RoundTrip},
    {MEMORY_BACKEND, "Memory", /*on_disk=*/false, AosExpect::RoundTrip},
    {ASCII_BACKEND, "ASCII", /*on_disk=*/true, AosExpect::RoundTrip},
};

constexpr int kTopoOuter = 2;
constexpr int kTopoInner = 2;
constexpr int kLeadValue = 7;

bool is_dynamic(const char* timebase) { return timebase[0] != '\0'; }

double element_time(int key) { return 0.5 * (key + 1); }

// One leaf per sampled type: INTEGER 0-D, DOUBLE 2-D, COMPLEX 1-D, CHAR 1-D.
// `key` shifts the synthetic values so each element holds distinct data.
template <class T>
std::vector<T> keyed_buffer(int key, std::size_t n) {
    std::vector<T> v;
    for (std::size_t i = 0; i < n; ++i) {
        v.push_back(al_contract::synth_value<T>(static_cast<std::size_t>(key) * 50 + i));
    }
    return v;
}

void write_typed_leaves(int ctx, int key) {
    const std::vector<int> d2 = al_contract::shape_for_rank(2);
    AL_EXPECT_OK(al_contract::write_data<int>(ctx, "i0", {}, keyed_buffer<int>(key, 1)));
    AL_EXPECT_OK(al_contract::write_data<double>(
        ctx, "d2", d2, keyed_buffer<double>(key, al_contract::element_count(d2))));
    AL_EXPECT_OK(al_contract::write_data<std::complex<double>>(
        ctx, "c1", {3}, keyed_buffer<std::complex<double>>(key, 3)));
    AL_EXPECT_OK(al_contract::write_data<char>(ctx, "s1", {4}, keyed_buffer<char>(key, 4)));
}

template <class T>
void expect_leaf(int ctx, const char* field, int key, const std::vector<int>& shape,
                 const std::string& where) {
    std::vector<int> rshape;
    std::vector<T> data;
    AL_EXPECT_OK(al_contract::read_data<T>(ctx, field, static_cast<int>(shape.size()),
                                           &rshape, &data))
        << where << " " << field;
    if (!shape.empty()) EXPECT_EQ(rshape, shape) << where << " " << field << " shape";
    EXPECT_EQ(data, keyed_buffer<T>(key, al_contract::element_count(shape)))
        << where << " " << field << " values";
}

void expect_typed_leaves(int ctx, int key, const std::string& where) {
    expect_leaf<int>(ctx, "i0", key, {}, where);
    expect_leaf<double>(ctx, "d2", key, al_contract::shape_for_rank(2), where);
    expect_leaf<std::complex<double>>(ctx, "c1", key, {3}, where);
    expect_leaf<char>(ctx, "s1", key, {4}, where);
}

void write_element(int ctx, const char* timebase, int key) {
    if (is_dynamic(timebase)) {
        AL_EXPECT_OK(al_contract::write_data<double>(ctx, "time", {}, {element_time(key)}));
    }
}

void expect_element_time(int ctx, const char* timebase, int key, const std::string& where) {
    if (!is_dynamic(timebase)) return;
    std::vector<int> shape;
    std::vector<double> data;
    AL_EXPECT_OK(al_contract::read_data<double>(ctx, "time", 0, &shape, &data)) << where << " time";
    EXPECT_EQ(data, std::vector<double>{element_time(key)}) << where << " time";
}

class AosTopologyMatrix
    : public ::testing::TestWithParam<std::tuple<AosBackendCase, AosTopology>> {
protected:
    al_contract::TempBase base_;
    PulseId pulse_{/*database=*/"test", /*version=*/"3", /*pulse=*/13, /*run=*/0};
};

TEST_P(AosTopologyMatrix, GlobalWriteReadsBackEveryTypedLeaf) {
    const AosBackendCase b = std::get<0>(GetParam());
    const AosTopology t = std::get<1>(GetParam());
    const int pctx = open_fresh_pulse(b.id, b.on_disk, base_, pulse_);

    // --- write ---------------------------------------------------------------
    int op = -1;
    AL_ASSERT_OK(al_begin_global_action(pctx, kIds, "", WRITE_OP, &op));
    // ASCII finds an AoS header only on the line right after the last leaf it
    // read (AosKnownDefects): writing and reading "lead" first lets ASCII run
    // the four topologies, and costs nothing on the other backends.
    AL_EXPECT_OK(al_contract::write_data<int>(op, "lead", {}, {kLeadValue}));
    int outer_size = kTopoOuter;
    int outer = -1;
    AL_ASSERT_OK(al_begin_arraystruct_action(op, "outer", t.outer_timebase, &outer_size, &outer));
    for (int oi = 0; oi < kTopoOuter; ++oi) {
        write_element(outer, t.outer_timebase, oi);
        if (t.inner_timebase == nullptr) {
            write_typed_leaves(outer, oi);
        } else {
            int inner_size = kTopoInner;
            int inner = -1;
            AL_EXPECT_OK(al_begin_arraystruct_action(outer, "inner", t.inner_timebase,
                                                     &inner_size, &inner));
            for (int ii = 0; ii < kTopoInner; ++ii) {
                write_element(inner, t.inner_timebase, oi * 10 + ii);
                write_typed_leaves(inner, oi * 10 + ii);
                if (ii + 1 < kTopoInner) AL_EXPECT_OK(al_iterate_over_arraystruct(inner, 1));
            }
            if (inner != 0) AL_EXPECT_OK(al_end_action(inner));
        }
        if (oi + 1 < kTopoOuter) AL_EXPECT_OK(al_iterate_over_arraystruct(outer, 1));
    }
    if (outer != 0) AL_EXPECT_OK(al_end_action(outer));
    AL_ASSERT_OK(al_end_action(op));

    // --- read ----------------------------------------------------------------
    int rop = -1;
    AL_ASSERT_OK(al_begin_global_action(pctx, kIds, "", READ_OP, &rop));
    std::vector<int> lead_shape, lead;
    AL_EXPECT_OK(al_contract::read_data<int>(rop, "lead", 0, &lead_shape, &lead));
    EXPECT_EQ(lead, std::vector<int>{kLeadValue});
    int router_size = 0;
    int router = -1;
    AL_EXPECT_OK(al_begin_arraystruct_action(rop, "outer", t.outer_timebase, &router_size, &router));
    EXPECT_EQ(router_size, kTopoOuter) << "outer AoS size";
    for (int oi = 0; oi < router_size && oi < kTopoOuter; ++oi) {
        const std::string where = "outer[" + std::to_string(oi) + "]";
        expect_element_time(router, t.outer_timebase, oi, where);
        if (t.inner_timebase == nullptr) {
            expect_typed_leaves(router, oi, where);
        } else {
            int rinner_size = 0;
            int rinner = -1;
            AL_EXPECT_OK(al_begin_arraystruct_action(router, "inner", t.inner_timebase,
                                                     &rinner_size, &rinner));
            EXPECT_EQ(rinner_size, kTopoInner) << where << " inner AoS size";
            for (int ii = 0; ii < rinner_size && ii < kTopoInner; ++ii) {
                const std::string iwhere = where + ".inner[" + std::to_string(ii) + "]";
                expect_element_time(rinner, t.inner_timebase, oi * 10 + ii, iwhere);
                expect_typed_leaves(rinner, oi * 10 + ii, iwhere);
                if (ii + 1 < rinner_size) AL_EXPECT_OK(al_iterate_over_arraystruct(rinner, 1));
            }
            if (rinner != 0) al_end_action(rinner);
        }
        if (oi + 1 < router_size) AL_EXPECT_OK(al_iterate_over_arraystruct(router, 1));
    }
    if (router != 0) al_end_action(router);
    al_end_action(rop);
    al_close_pulse(pctx, CLOSE_PULSE);
    al_end_action(pctx);
}

INSTANTIATE_TEST_SUITE_P(
    Backends, AosTopologyMatrix,
    ::testing::Combine(::testing::ValuesIn(kAosTopologyBackends),
                       ::testing::ValuesIn(kAosTopologies)),
    [](const ::testing::TestParamInfo<std::tuple<AosBackendCase, AosTopology>>& info) {
        return std::string(std::get<0>(info.param).name) + "_" +
               std::get<1>(info.param).name;
    });

// DynamicInStatic on a real DD 4.1.1 path: core_sources/source (static AoS)
// holding source/profiles_1d (dynamic AoS), the case the IO-TRO cited.
// Timebases are what IMAS-Python sends without homogeneous time: "" for
// "source", "profiles_1d/time" for "profiles_1d", "" for the leaves. Real names
// let MDSplus join, since it resolves every path against its baked model tree.
const BackendCase kRealDynamicInStaticBackends[] = {
    {HDF5_BACKEND, "HDF5", /*on_disk=*/true},
    {MEMORY_BACKEND, "Memory", /*on_disk=*/false},
    {ASCII_BACKEND, "ASCII", /*on_disk=*/true},
#ifdef AL_CONTRACT_HAVE_MDSPLUS
    {MDSPLUS_BACKEND, "Mdsplus", /*on_disk=*/true},
#endif
};

// ids_properties/homogeneous_time value for the timebases above (IMAS-Python
// IDS_TIME_MODE_HETEROGENEOUS).
constexpr int kHeterogeneousTime = 0;

class RealDynamicInStaticAos : public ::testing::TestWithParam<BackendCase> {
protected:
    al_contract::TempBase base_;
    PulseId pulse_{/*database=*/"test", /*version=*/"3", /*pulse=*/14, /*run=*/0};
};

TEST_P(RealDynamicInStaticAos, CoreSourcesProfiles1dReadsBack) {
    const BackendCase b = GetParam();
    if (b.id == MDSPLUS_BACKEND) AL_CONTRACT_SKIP_IF_MDSPLUS_UNCONFIGURED();
    const int pctx = open_fresh_pulse(b.id, b.on_disk, base_, pulse_);
    const std::vector<int> rho_shape{3};

    int op = -1;
    AL_ASSERT_OK(al_begin_global_action(pctx, "core_sources", "", WRITE_OP, &op));
    // Written and read right before the AoS so ASCII finds it (AosKnownDefects).
    AL_EXPECT_OK(al_contract::write_data<int>(op, "ids_properties/homogeneous_time", {},
                                              {kHeterogeneousTime}));
    int source_size = kTopoOuter;
    int source = -1;
    AL_ASSERT_OK(al_begin_arraystruct_action(op, "source", "", &source_size, &source));
    for (int si = 0; si < kTopoOuter; ++si) {
        AL_EXPECT_OK(al_contract::write_data<int>(source, "identifier/index", {}, {si + 1}));
        int profile_size = kTopoInner;
        int profile = -1;
        AL_EXPECT_OK(al_begin_arraystruct_action(source, "profiles_1d", "profiles_1d/time",
                                                 &profile_size, &profile));
        for (int pi = 0; pi < kTopoInner; ++pi) {
            const int key = si * 10 + pi;
            AL_EXPECT_OK(al_contract::write_data<double>(profile, "time", {}, {element_time(key)}));
            AL_EXPECT_OK(al_contract::write_data<double>(profile, "grid/rho_tor_norm", rho_shape,
                                                         keyed_buffer<double>(key, 3)));
            if (pi + 1 < kTopoInner) AL_EXPECT_OK(al_iterate_over_arraystruct(profile, 1));
        }
        if (profile != 0) AL_EXPECT_OK(al_end_action(profile));
        if (si + 1 < kTopoOuter) AL_EXPECT_OK(al_iterate_over_arraystruct(source, 1));
    }
    if (source != 0) AL_EXPECT_OK(al_end_action(source));
    AL_ASSERT_OK(al_end_action(op));

    int rop = -1;
    AL_ASSERT_OK(al_begin_global_action(pctx, "core_sources", "", READ_OP, &rop));
    std::vector<int> shape, mode;
    AL_EXPECT_OK(al_contract::read_data<int>(rop, "ids_properties/homogeneous_time", 0, &shape,
                                             &mode));
    EXPECT_EQ(mode, std::vector<int>{kHeterogeneousTime});
    int rsource_size = 0;
    int rsource = -1;
    AL_EXPECT_OK(al_begin_arraystruct_action(rop, "source", "", &rsource_size, &rsource));
    EXPECT_EQ(rsource_size, kTopoOuter) << "source AoS size";
    for (int si = 0; si < rsource_size && si < kTopoOuter; ++si) {
        const std::string where = "source[" + std::to_string(si) + "]";
        std::vector<int> index;
        AL_EXPECT_OK(al_contract::read_data<int>(rsource, "identifier/index", 0, &shape, &index))
            << where;
        EXPECT_EQ(index, std::vector<int>{si + 1}) << where << " identifier/index";
        int rprofile_size = 0;
        int rprofile = -1;
        AL_EXPECT_OK(al_begin_arraystruct_action(rsource, "profiles_1d", "profiles_1d/time",
                                                 &rprofile_size, &rprofile));
        EXPECT_EQ(rprofile_size, kTopoInner) << where << " profiles_1d AoS size";
        for (int pi = 0; pi < rprofile_size && pi < kTopoInner; ++pi) {
            const std::string pwhere = where + ".profiles_1d[" + std::to_string(pi) + "]";
            const int key = si * 10 + pi;
            expect_element_time(rprofile, "profiles_1d/time", key, pwhere);
            expect_leaf<double>(rprofile, "grid/rho_tor_norm", key, rho_shape, pwhere);
            if (pi + 1 < rprofile_size) AL_EXPECT_OK(al_iterate_over_arraystruct(rprofile, 1));
        }
        if (rprofile != 0) al_end_action(rprofile);
        if (si + 1 < rsource_size) AL_EXPECT_OK(al_iterate_over_arraystruct(rsource, 1));
    }
    if (rsource != 0) al_end_action(rsource);
    al_end_action(rop);
    al_close_pulse(pctx, CLOSE_PULSE);
    al_end_action(pctx);
}

INSTANTIATE_TEST_SUITE_P(
    Backends, RealDynamicInStaticAos, ::testing::ValuesIn(kRealDynamicInStaticBackends),
    [](const ::testing::TestParamInfo<BackendCase>& info) {
        return std::string(info.param.name);
    });

// ===========================================================================
// Equilibrium seed: realistic scalar + top-level timebase array + a real
// time_slice/profiles_1d/constraints AOS, oracle = a *structural* content hash
// Flexbuffers is excluded for the same reason as the
// AOS matrix above (read refused within the session).
//
// MDSplus now joins this fixture as a full participant, not a
// skipped Divergence: every seed path is now DD-4.1.1-conformant
// (validated against the baked-from IDSDef.xml), so MDSplus resolves them
// against its DD-baked model tree and round-trips the whole composite -- the
// same real time_slice AOS write/read idiom test_mdsplus_unique_surface.cpp
// already proves for time_slice/{time,global_quantities/ip}. The earlier seed
// modelled profiles_1d/psi as a flat top-level leaf and constraints as a
// generic {measured,weight} AOS; those shapes have no node in the real DD, so
// MDSplus and UDA could only skip. That fixture invalidity is gone.
//
// UDA is the one backend that still cannot round-trip the whole seed: its
// remote-mode + backend=hdf5 path returns dynamic leaves nested inside a
// struct_array as absent, so the time_slice AOS leaves diverge (the
// independently-pinned UdaAosKnownDefects defect). That is triaged as a UDA
// xfail in test_uda.cpp, not fixture invalidity. See TRACEABILITY.md Parts 4/5.
// ===========================================================================
class EquilibriumSeedMatrix : public ::testing::TestWithParam<BackendCase> {
protected:
    al_contract::TempBase base_;
    PulseId pulse_{/*database=*/"test", /*version=*/"3", /*pulse=*/12, /*run=*/0};
};

const BackendCase kSeedBackends[] = {
    {HDF5_BACKEND, "HDF5", /*on_disk=*/true},
    {MEMORY_BACKEND, "Memory", /*on_disk=*/false},
    {ASCII_BACKEND, "ASCII", /*on_disk=*/true},
#ifdef AL_CONTRACT_HAVE_MDSPLUS
    {MDSPLUS_BACKEND, "Mdsplus", /*on_disk=*/true},
#endif
};

TEST_P(EquilibriumSeedMatrix, RoundTripHashMatches) {
    const BackendCase b = GetParam();
#ifdef AL_CONTRACT_HAVE_MDSPLUS
    if (b.id == MDSPLUS_BACKEND) AL_CONTRACT_SKIP_IF_MDSPLUS_UNCONFIGURED();
#endif
    if (b.on_disk) base_.make_legacy_tree(pulse_);
    const std::string uri = al_contract::build_uri(b.id, base_.str(), pulse_);
    ASSERT_FALSE(uri.empty());

    int pctx = -1;
    AL_ASSERT_OK(al_begin_dataentry_action(uri.c_str(), FORCE_CREATE_PULSE, &pctx));
    AL_ASSERT_OK(equilibrium_seed::write(pctx));

    std::vector<equilibrium_seed::Obs> obs;
    AL_ASSERT_OK(equilibrium_seed::read_back(pctx, &obs));

    // Assert exact rank/extents field-by-field before hashing, so a
    // structural drift is a precise message, not just a hash number mismatch.
    const std::vector<equilibrium_seed::Obs> expected =
        equilibrium_seed::expected_records();
    ASSERT_EQ(obs.size(), expected.size())
        << "read observed a different field/AOS-element count than the seed";
    for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(obs[i].field, expected[i].field) << "field #" << i;
        EXPECT_EQ(obs[i].rank, expected[i].rank) << expected[i].field << " rank";
        EXPECT_EQ(obs[i].extents, expected[i].extents)
            << expected[i].field << " extents";
    }

    EXPECT_EQ(equilibrium_seed::canonical_hash(obs),
              equilibrium_seed::expected_hash())
        << "equilibrium seed (scalar + top-level timebase array + real "
           "time_slice/profiles_1d/constraints AOS) must round-trip exactly, "
           "structure and values";

    EXPECT_EQ(al_close_pulse(pctx, CLOSE_PULSE).code, 0);
    al_end_action(pctx);
}

// --- structural-hash sensitivity ---------------------------------------------
// Hermetic proofs that the canonical hash catches the two structural
// corruptions a values-only hash would miss. They operate on the production
// expected_records()/canonical_hash() -- no backend substrate -- so they are
// classified into the `unit` tier.

// Swapping two extents without changing a single value byte must change the
// hash. Uses a 3x4 -> 4x3 record because the seed's own fields are 0-/1-D;
// this pins the extent-sensitivity of the oracle directly.
TEST(EquilibriumSeedStructuralHash, SwappingExtentsWithSameBytesChangesHash) {
    using equilibrium_seed::Obs;
    const std::vector<double> bytes(12, 1.5);  // 3*4 == 4*3, identical values
    std::vector<Obs> a = {{"profiles_2d/psi", DOUBLE_DATA, 2, {3, 4}, bytes}};
    std::vector<Obs> b = {{"profiles_2d/psi", DOUBLE_DATA, 2, {4, 3}, bytes}};
    EXPECT_NE(equilibrium_seed::canonical_hash(a),
              equilibrium_seed::canonical_hash(b))
        << "a 3x4 -> 4x3 extent transpose with unchanged bytes must not hash "
           "the same";
}

// Dropping an AOS element must change the hash.
TEST(EquilibriumSeedStructuralHash, DroppingAosElementChangesHash) {
    std::vector<equilibrium_seed::Obs> full = equilibrium_seed::expected_records();
    ASSERT_GT(full.size(), 5u);
    std::vector<equilibrium_seed::Obs> dropped = full;
    dropped.pop_back();  // drop the last time_slice element's last leaf
    EXPECT_NE(equilibrium_seed::canonical_hash(full),
              equilibrium_seed::canonical_hash(dropped));
}

// Reordering two AOS elements (swapping their values, structure unchanged) must
// change the hash -- the element index is part of each field's identity.
TEST(EquilibriumSeedStructuralHash, ReorderingAosElementsChangesHash) {
    using equilibrium_seed::Obs;
    std::vector<Obs> a = equilibrium_seed::expected_records();
    std::vector<Obs> b = a;
    // Find the two time_slice[i]/global_quantities/ip records and swap their
    // values, leaving every field/rank/extent identical.
    std::vector<std::size_t> ip_idx;
    for (std::size_t i = 0; i < b.size(); ++i) {
        if (b[i].field.find("global_quantities/ip") != std::string::npos)
            ip_idx.push_back(i);
    }
    ASSERT_GE(ip_idx.size(), 2u);
    std::swap(b[ip_idx[0]].values, b[ip_idx[1]].values);
    EXPECT_NE(equilibrium_seed::canonical_hash(a),
              equilibrium_seed::canonical_hash(b))
        << "swapping two AOS elements' values must change the hash even though "
           "the multiset of bytes is unchanged";
}

INSTANTIATE_TEST_SUITE_P(
    Backends, EquilibriumSeedMatrix, ::testing::ValuesIn(kSeedBackends),
    [](const ::testing::TestParamInfo<BackendCase>& info) {
        return std::string(info.param.name);
    });

// ===========================================================================
// al_delete_data at signal / structure / DATAOBJECT-root granularity.
// ===========================================================================
// The three granularities land on wildly different, non-overlapping support
// across the always-on tier (verified by reading each backend's deleteData):
//   - HDF5: ignores `path` entirely — every call deletes the whole occurrence.
//     So *root* is the only granularity that matches the documented contract;
//     leaf/structure are genuine defects (a "leaf" delete takes everything
//     else with it). One tripwire (leaf) covers both defective granularities:
//     `HDF5Writer::deleteData` (src/hdf5/hdf5_writer.cpp) takes no path
//     parameter at all, so there is no leaf-vs-structure branch whose
//     behavior could differ — a structure-shaped call hits the exact same
//     unconditional occurrence wipe.
//   - Memory: the only backend that honors `path` — leaf and structure (an
//     AOS field) both work for real; there is no code path that special-cases
//     "delete the whole IDS", so root is the defect here.
//   - ASCII, Flexbuffers: deleteData is a literal no-op (empty body, doc
//     comment says so) — none of the three granularities do anything. One
//     tripwire (leaf) suffices: an empty function body has no path-dependent
//     branch to differ between granularities either.
//
// A "deleted" read is not a documented refusal: al_plugin_read_data returns
// status.code==0 with the datatype's sentinel value when the backend reports
// "no data" (al_plugin_read_data, Lowlevel::setDefaultValue) — so
// the oracle for "is it gone" is the sentinel, not an error code.
struct DeleteBackendCase {
    int         id;
    const char* name;
    bool        on_disk;
    bool        leaf_ok;
    bool        structure_ok;
    bool        root_ok;
};

inline void PrintTo(const DeleteBackendCase& b, std::ostream* os) { *os << b.name; }

const DeleteBackendCase kDeleteBackends[] = {
    {HDF5_BACKEND, "HDF5", /*on_disk=*/true, /*leaf_ok=*/false,
     /*structure_ok=*/false, /*root_ok=*/true},
    {MEMORY_BACKEND, "Memory", /*on_disk=*/false, /*leaf_ok=*/true,
     /*structure_ok=*/true, /*root_ok=*/false},
    {ASCII_BACKEND, "ASCII", /*on_disk=*/true, /*leaf_ok=*/false,
     /*structure_ok=*/false, /*root_ok=*/false},
    {FLEXBUFFERS_BACKEND, "Flexbuffers", /*on_disk=*/true, /*leaf_ok=*/false,
     /*structure_ok=*/false, /*root_ok=*/false},
};

class DeleteMatrix : public ::testing::TestWithParam<DeleteBackendCase> {
protected:
    al_contract::TempBase base_;
    PulseId pulse_{/*database=*/"test", /*version=*/"3", /*pulse=*/12, /*run=*/0};
};

TEST_P(DeleteMatrix, LeafDeleteRemovesJustTheLeaf) {
    const DeleteBackendCase b = GetParam();
    if (!b.leaf_ok) {
        GTEST_SKIP() << "known defect for " << b.name
                     << " leaf delete — see DeleteKnownDefects.*";
    }
    const int pctx = open_fresh_pulse(b.id, b.on_disk, base_, pulse_);

    // Write and delete in the SAME WRITE_OP session: ASCII truncates its
    // pulsefile (std::ios::out|std::ios::trunc) every time a WRITE_OP begins
    // (AsciiBackend::beginAction), so a second, separate write-mode session would
    // wipe the data itself and make the delete look effective when it isn't.
    int op = -1;
    AL_ASSERT_OK(al_begin_global_action(pctx, kIds, "", WRITE_OP, &op));
    AL_EXPECT_OK(al_contract::write_data<double>(op, "leaf_a", {}, {11.0}));
    AL_EXPECT_OK(al_contract::write_data<double>(op, "leaf_b", {}, {22.0}));
    AL_EXPECT_OK(al_delete_data(op, "leaf_a"));
    AL_ASSERT_OK(al_end_action(op));

    int rop = -1;
    AL_ASSERT_OK(al_begin_global_action(pctx, kIds, "", READ_OP, &rop));
    std::vector<int> shape;
    std::vector<double> a, bb;
    AL_EXPECT_OK(al_contract::read_data<double>(rop, "leaf_a", 0, &shape, &a));
    AL_EXPECT_OK(al_contract::read_data<double>(rop, "leaf_b", 0, &shape, &bb));
    EXPECT_EQ(a.at(0), al_contract::kEmptyDouble) << "deleted leaf must read back absent";
    EXPECT_EQ(bb.at(0), 22.0) << "sibling leaf must survive a leaf-granularity delete";
    AL_ASSERT_OK(al_end_action(rop));

    al_close_pulse(pctx, CLOSE_PULSE);
    al_end_action(pctx);
}

TEST_P(DeleteMatrix, StructureDeleteRemovesWholeSubtree) {
    const DeleteBackendCase b = GetParam();
    if (!b.structure_ok) {
        GTEST_SKIP() << "known defect for " << b.name
                     << " structure delete — see DeleteKnownDefects.*";
    }
    const int pctx = open_fresh_pulse(b.id, b.on_disk, base_, pulse_);

    int op = -1;
    AL_ASSERT_OK(al_begin_global_action(pctx, kIds, "", WRITE_OP, &op));
    int size = 2;
    int aos = -1;
    AL_ASSERT_OK(al_begin_arraystruct_action(op, "block", "", &size, &aos));
    AL_EXPECT_OK(al_contract::write_data<double>(aos, "x", {}, {1.0}));
    AL_EXPECT_OK(al_iterate_over_arraystruct(aos, 1));
    AL_EXPECT_OK(al_contract::write_data<double>(aos, "x", {}, {2.0}));
    AL_ASSERT_OK(al_end_action(aos));
    AL_EXPECT_OK(al_contract::write_data<double>(op, "sibling", {}, {99.0}));
    AL_EXPECT_OK(al_delete_data(op, "block"));
    AL_ASSERT_OK(al_end_action(op));

    int rop = -1;
    AL_ASSERT_OK(al_begin_global_action(pctx, kIds, "", READ_OP, &rop));
    int rsize = -1;
    int raos = -1;
    al_status_t s = al_begin_arraystruct_action(rop, "block", "", &rsize, &raos);
    std::vector<int> shape;
    std::vector<double> sibling;
    AL_EXPECT_OK(al_contract::read_data<double>(rop, "sibling", 0, &shape, &sibling));
    EXPECT_TRUE(s.code != 0 || rsize == 0) << "deleted structure must not report elements";
    EXPECT_EQ(sibling.at(0), 99.0) << "sibling field must survive a structure delete";
    if (raos != 0) al_end_action(raos);
    AL_ASSERT_OK(al_end_action(rop));

    al_close_pulse(pctx, CLOSE_PULSE);
    al_end_action(pctx);
}

TEST_P(DeleteMatrix, RootDeleteRemovesWholeOccurrence) {
    const DeleteBackendCase b = GetParam();
    if (!b.root_ok) {
        GTEST_SKIP() << "known defect for " << b.name
                     << " root delete — see DeleteKnownDefects.*";
    }
    const int pctx = open_fresh_pulse(b.id, b.on_disk, base_, pulse_);

    int op = -1;
    AL_ASSERT_OK(al_begin_global_action(pctx, kIds, "", WRITE_OP, &op));
    AL_EXPECT_OK(al_contract::write_data<double>(op, "leaf_a", {}, {11.0}));
    AL_EXPECT_OK(al_contract::write_data<double>(op, "leaf_b", {}, {22.0}));
    AL_EXPECT_OK(al_delete_data(op, ""));
    AL_ASSERT_OK(al_end_action(op));

    // A root/occurrence delete may remove the container so thoroughly that
    // even opening a fresh READ action on it fails outright (verified: HDF5's
    // deleteData removes the external link and the on-disk IDS file, so
    // reopening "magnetics" for READ throws "Unable to open HDF5 group").
    // That failure is itself proof the occurrence is gone; if the backend
    // instead tolerates reopening, every leaf must read back absent.
    int rop = -1;
    al_status_t open_read = al_begin_global_action(pctx, kIds, "", READ_OP, &rop);
    if (open_read.code == 0) {
        std::vector<int> shape;
        std::vector<double> a, bb;
        AL_EXPECT_OK(al_contract::read_data<double>(rop, "leaf_a", 0, &shape, &a));
        AL_EXPECT_OK(al_contract::read_data<double>(rop, "leaf_b", 0, &shape, &bb));
        EXPECT_EQ(a.at(0), al_contract::kEmptyDouble) << "root delete must remove every leaf";
        EXPECT_EQ(bb.at(0), al_contract::kEmptyDouble) << "root delete must remove every leaf";
        AL_ASSERT_OK(al_end_action(rop));
    }

    al_close_pulse(pctx, CLOSE_PULSE);
    al_end_action(pctx);
}

INSTANTIATE_TEST_SUITE_P(
    Backends, DeleteMatrix, ::testing::ValuesIn(kDeleteBackends),
    [](const ::testing::TestParamInfo<DeleteBackendCase>& info) {
        return std::string(info.param.name);
    });

// ---------------------------------------------------------------------------
// Known defects for al_delete_data: correct-contract DISABLED_
// tests, each paired with a current-behavior tripwire.
// ---------------------------------------------------------------------------
class DeleteKnownDefects : public ::testing::Test {
protected:
    al_contract::TempBase base_;
    PulseId pulse_{/*database=*/"test", /*version=*/"3", /*pulse=*/12, /*run=*/0};

    int open(const BackendCase& b) {
        if (b.on_disk) base_.make_legacy_tree(pulse_);
        const std::string uri = al_contract::build_uri(b.id, base_.str(), pulse_);
        EXPECT_FALSE(uri.empty());
        int pctx = -1;
        EXPECT_EQ(al_begin_dataentry_action(uri.c_str(), FORCE_CREATE_PULSE, &pctx).code, 0);
        return pctx;
    }
};

const BackendCase kHdf5{HDF5_BACKEND, "HDF5", /*on_disk=*/true};
const BackendCase kAscii{ASCII_BACKEND, "ASCII", /*on_disk=*/true};

// --- HDF5: leaf delete ignores `path`, wipes the whole occurrence ----------
double hdf5_leaf_delete_sibling_survives(al_contract::TempBase& base,
                                         const PulseId& pulse) {
    const std::string uri = al_contract::build_uri(HDF5_BACKEND, base.str(), pulse);
    int pctx = -1;
    EXPECT_EQ(al_begin_dataentry_action(uri.c_str(), FORCE_CREATE_PULSE, &pctx).code, 0);
    int op = -1;
    EXPECT_EQ(al_begin_global_action(pctx, kIds, "", WRITE_OP, &op).code, 0);
    EXPECT_EQ(al_contract::write_data<double>(op, "leaf_a", {}, {11.0}).code, 0);
    EXPECT_EQ(al_contract::write_data<double>(op, "leaf_b", {}, {22.0}).code, 0);
    EXPECT_EQ(al_delete_data(op, "leaf_a").code, 0);
    EXPECT_EQ(al_end_action(op).code, 0);

    // Reopening a READ on the occurrence may itself fail — HDF5's delete
    // removed the whole occurrence's group/link/file, so there may be
    // nothing left to open at all. That failure is just as much proof the
    // sibling is gone as reading back the sentinel would be.
    int rop = -1;
    al_status_t open_read = al_begin_global_action(pctx, kIds, "", READ_OP, &rop);
    double result = al_contract::kEmptyDouble;
    if (open_read.code == 0) {
        std::vector<int> shape;
        std::vector<double> bb;
        EXPECT_EQ(al_contract::read_data<double>(rop, "leaf_b", 0, &shape, &bb).code, 0);
        EXPECT_EQ(al_end_action(rop).code, 0);
        if (!bb.empty()) result = bb[0];
    }
    al_close_pulse(pctx, CLOSE_PULSE);
    al_end_action(pctx);
    return result;
}

TEST_F(DeleteKnownDefects, DISABLED_Hdf5LeafDeleteLeavesSiblingIntact) {
    EXPECT_EQ(hdf5_leaf_delete_sibling_survives(base_, pulse_), 22.0)
        << "a leaf-granularity delete must not remove sibling fields";
}

TEST_F(DeleteKnownDefects, Hdf5LeafDeleteCurrentlyWipesWholeOccurrence) {
    EXPECT_EQ(hdf5_leaf_delete_sibling_survives(base_, pulse_),
              al_contract::kEmptyDouble)
        << "HDF5 deleteData now honors `path` for leaf granularity — enable "
           "DeleteKnownDefects.DISABLED_Hdf5LeafDeleteLeavesSiblingIntact "
           "(src/hdf5/hdf5_writer.cpp deleteData ignores its caller's field)";
}

// --- Memory: no code path implements DATAOBJECT-root delete ----------------
bool memory_root_delete_clears_everything(al_contract::TempBase& base,
                                          const PulseId& pulse) {
    const std::string uri = al_contract::build_uri(MEMORY_BACKEND, base.str(), pulse);
    int pctx = -1;
    EXPECT_EQ(al_begin_dataentry_action(uri.c_str(), FORCE_CREATE_PULSE, &pctx).code, 0);
    int op = -1;
    EXPECT_EQ(al_begin_global_action(pctx, kIds, "", WRITE_OP, &op).code, 0);
    EXPECT_EQ(al_contract::write_data<double>(op, "leaf_a", {}, {11.0}).code, 0);
    EXPECT_EQ(al_contract::write_data<double>(op, "leaf_b", {}, {22.0}).code, 0);
    EXPECT_EQ(al_delete_data(op, "").code, 0);
    EXPECT_EQ(al_end_action(op).code, 0);
    int rop = -1;
    EXPECT_EQ(al_begin_global_action(pctx, kIds, "", READ_OP, &rop).code, 0);
    std::vector<int> shape;
    std::vector<double> a, bb;
    EXPECT_EQ(al_contract::read_data<double>(rop, "leaf_a", 0, &shape, &a).code, 0);
    EXPECT_EQ(al_contract::read_data<double>(rop, "leaf_b", 0, &shape, &bb).code, 0);
    EXPECT_EQ(al_end_action(rop).code, 0);
    al_close_pulse(pctx, CLOSE_PULSE);
    al_end_action(pctx);
    return !a.empty() && !bb.empty() && a[0] == al_contract::kEmptyDouble &&
           bb[0] == al_contract::kEmptyDouble;
}

TEST_F(DeleteKnownDefects, DISABLED_MemoryRootDeleteClearsWholeIds) {
    EXPECT_TRUE(memory_root_delete_clears_everything(base_, pulse_))
        << "a DATAOBJECT-root delete must clear every field of the IDS";
}

TEST_F(DeleteKnownDefects, MemoryRootDeleteCurrentlyDoesNothing) {
    EXPECT_FALSE(memory_root_delete_clears_everything(base_, pulse_))
        << "MemoryBackend::deleteData now supports root granularity — enable "
           "DeleteKnownDefects.DISABLED_MemoryRootDeleteClearsWholeIds "
           "(memory_backend.cpp deleteData has no root/occurrence case)";
}

// --- ASCII: deleteData is a literal no-op ----------------------------------
// Flexbuffers is deliberately NOT covered by this pair: it refuses every
// in-session read regardless of delete (RoundTripMatrix classifies the whole
// backend as a must-refuse column — "write accepted, read refused, every
// datatype x shape"), so a read-based oracle can't distinguish "delete did
// nothing" from "this backend never round-trips reads at all." Its
// deleteData is confirmed a no-op by reading the source directly
// (flexbuffers_backend.cpp: empty NOOP body) — noted in the file-header
// comment above, not re-asserted here since it isn't ABI-observable.
bool delete_is_a_noop(const BackendCase& b, al_contract::TempBase& base,
                      const PulseId& pulse) {
    const std::string uri = al_contract::build_uri(b.id, base.str(), pulse);
    int pctx = -1;
    EXPECT_EQ(al_begin_dataentry_action(uri.c_str(), FORCE_CREATE_PULSE, &pctx).code, 0);
    int op = -1;
    EXPECT_EQ(al_begin_global_action(pctx, kIds, "", WRITE_OP, &op).code, 0);
    EXPECT_EQ(al_contract::write_data<double>(op, "leaf_a", {}, {11.0}).code, 0);
    EXPECT_EQ(al_delete_data(op, "leaf_a").code, 0);
    EXPECT_EQ(al_end_action(op).code, 0);
    int rop = -1;
    EXPECT_EQ(al_begin_global_action(pctx, kIds, "", READ_OP, &rop).code, 0);
    std::vector<int> shape;
    std::vector<double> a;
    EXPECT_EQ(al_contract::read_data<double>(rop, "leaf_a", 0, &shape, &a).code, 0);
    EXPECT_EQ(al_end_action(rop).code, 0);
    al_close_pulse(pctx, CLOSE_PULSE);
    al_end_action(pctx);
    return !a.empty() && a[0] == 11.0;  // still there => delete did nothing
}

TEST_F(DeleteKnownDefects, DISABLED_AsciiDeleteRemovesLeaf) {
    EXPECT_FALSE(delete_is_a_noop(kAscii, base_, pulse_))
        << "al_delete_data must actually remove data in the ASCII backend";
}
TEST_F(DeleteKnownDefects, AsciiDeleteIsCurrentlyANoOp) {
    EXPECT_TRUE(delete_is_a_noop(kAscii, base_, pulse_))
        << "AsciiBackend::deleteData now has an effect — enable "
           "DeleteKnownDefects.DISABLED_AsciiDeleteRemovesLeaf "
           "(ascii_backend.cpp deleteData has an empty body)";
}


// ===========================================================================
// al_get_occurrences.
// ===========================================================================
// HDF5 and ASCII implement it for real, each against its own occurrence-naming
// convention (neither backend transforms `dataobjectname`, so the *caller*
// supplies the backend-native form): HDF5 external-links are named literally,
// so occurrence N is "<ids>_<N>" (HDF5Reader::get_occurrences, split on
// the last '_'); ASCII strips exactly one '/' character from `dataobjectname`
// (AsciiBackend::beginAction), so occurrence N must be passed as
// "<ids>/<N>" to produce the on-disk stem "<ids><N>" its own directory scan
// expects. Memory and Flexbuffers throw unconditionally (not implemented).
//
// MDSplus implements it for real too, resolved empirically as a
// THIRD convention: occurrence N must be passed as "<ids>/<N>", same slash
// form as ASCII (mdsconvertPath's SEPARATORS, in mdsplus_backend.cpp,
// tokenizes on '/' and turns "equilibrium/2" into the real child node
// "EQUILIBRIUM:2" the baked model already contains -- occurrence subnodes are
// pre-baked structural slots, not dynamically created). get_occurrences
// (MDSplusBackend::get_occurrences) walks ids_node's numeric-named
// children and reports an occurrence "filled" iff its
// ids_properties/homogeneous_time has nonzero length, so the write below must
// set homogeneous_time, not just the scalar. list_filled_paths is NOT
// real on MDSplus -- it throws unconditionally
// (MDSplusBackend::list_filled_paths, "not implemented in the MDSplus
// Backend"), confirmed via CapabilityMatrix below.
TEST(Occurrences, Hdf5ListsWrittenOccurrences) {
    al_contract::TempBase base;
    PulseId pulse{"test", "3", 12, 0};
    base.make_legacy_tree(pulse);
    const std::string uri = al_contract::build_uri(HDF5_BACKEND, base.str(), pulse);
    int pctx = -1;
    AL_ASSERT_OK(al_begin_dataentry_action(uri.c_str(), FORCE_CREATE_PULSE, &pctx));

    for (const char* name : {"magnetics", "magnetics_2"}) {
        int op = -1;
        AL_ASSERT_OK(al_begin_global_action(pctx, name, "", WRITE_OP, &op));
        AL_EXPECT_OK(al_contract::write_data<double>(op, "leaf", {}, {1.0}));
        AL_ASSERT_OK(al_end_action(op));
    }

    int* occ = nullptr;
    int  n   = -1;
    AL_ASSERT_OK(al_get_occurrences(pctx, "magnetics", &occ, &n));
    ASSERT_EQ(n, 2);
    EXPECT_EQ(occ[0], 0);
    EXPECT_EQ(occ[1], 2);
    free(occ);  // malloc'd (HDF5Reader::get_occurrences) -> free() is correct.

    al_close_pulse(pctx, CLOSE_PULSE);
    al_end_action(pctx);
}

TEST(Occurrences, AsciiListsWrittenOccurrences) {
    al_contract::TempBase base;
    PulseId pulse{"test", "3", 12, 0};
    base.make_legacy_tree(pulse);
    const std::string uri = al_contract::build_uri(ASCII_BACKEND, base.str(), pulse);
    int pctx = -1;
    AL_ASSERT_OK(al_begin_dataentry_action(uri.c_str(), FORCE_CREATE_PULSE, &pctx));

    for (const char* name : {"magnetics", "magnetics/2"}) {
        int op = -1;
        AL_ASSERT_OK(al_begin_global_action(pctx, name, "", WRITE_OP, &op));
        AL_EXPECT_OK(al_contract::write_data<double>(op, "leaf", {}, {1.0}));
        AL_ASSERT_OK(al_end_action(op));
    }

    int* occ = nullptr;
    int  n   = -1;
    AL_ASSERT_OK(al_get_occurrences(pctx, "magnetics", &occ, &n));
    ASSERT_EQ(n, 2);
    EXPECT_EQ(occ[0], 0);
    EXPECT_EQ(occ[1], 2);
    free(occ);  // malloc'd (AsciiBackend::get_occurrences) -> free() is correct.

    al_close_pulse(pctx, CLOSE_PULSE);
    al_end_action(pctx);
}

TEST(Occurrences, MemoryRefuses) {
    al_contract::TempBase base;
    PulseId pulse{"test", "3", 12, 0};
    const std::string uri = al_contract::build_uri(MEMORY_BACKEND, base.str(), pulse);
    int pctx = -1;
    AL_ASSERT_OK(al_begin_dataentry_action(uri.c_str(), FORCE_CREATE_PULSE, &pctx));

    int* occ = nullptr;
    int  n   = -1;
    EXPECT_NE(al_get_occurrences(pctx, "magnetics", &occ, &n).code, 0)
        << "get_occurrences is not implemented in MemoryBackend";
    al_close_pulse(pctx, CLOSE_PULSE);
    al_end_action(pctx);
}

TEST(Occurrences, FlexbuffersRefuses) {
    al_contract::TempBase base;
    PulseId pulse{"test", "3", 12, 0};
    base.make_legacy_tree(pulse);
    const std::string uri = al_contract::build_uri(FLEXBUFFERS_BACKEND, base.str(), pulse);
    int pctx = -1;
    AL_ASSERT_OK(al_begin_dataentry_action(uri.c_str(), FORCE_CREATE_PULSE, &pctx));

    int* occ = nullptr;
    int  n   = -1;
    EXPECT_NE(al_get_occurrences(pctx, "magnetics", &occ, &n).code, 0)
        << "get_occurrences is not implemented in the Serialize (Flexbuffers) backend";
    al_close_pulse(pctx, CLOSE_PULSE);
    al_end_action(pctx);
}

#ifdef AL_CONTRACT_HAVE_MDSPLUS
// MDSplus resolves paths against a real DD-baked model tree, so this reuses
// equilibrium_seed's real DD path instead of the synthetic "magnetics"/"leaf"
// the other three Occurrences.* cases use (see the divergence notes on
// EquilibriumSeedMatrix/AosMatrix above for why a synthetic path can't
// transfer). homogeneous_time must be written for get_occurrences to see the
// occurrence as filled at all (see comment above).
TEST(Occurrences, MdsplusListsWrittenOccurrences) {
    AL_CONTRACT_SKIP_IF_MDSPLUS_UNCONFIGURED();
    al_contract::TempBase base;
    PulseId pulse{"test", "3", 12, 0};
    base.make_legacy_tree(pulse);
    const std::string uri = al_contract::build_uri(MDSPLUS_BACKEND, base.str(), pulse);
    int pctx = -1;
    AL_ASSERT_OK(al_begin_dataentry_action(uri.c_str(), FORCE_CREATE_PULSE, &pctx));

    for (const char* name : {equilibrium_seed::kIds, "equilibrium/2"}) {
        int op = -1;
        AL_ASSERT_OK(al_begin_global_action(pctx, name, "", WRITE_OP, &op));
        AL_EXPECT_OK(al_contract::write_data<double>(op, equilibrium_seed::kScalar, {}, {6.2}));
        int ht = 1;
        AL_EXPECT_OK(al_write_data(op, "ids_properties/homogeneous_time", "", &ht,
                                   INTEGER_DATA, 0, nullptr));
        AL_ASSERT_OK(al_end_action(op));
    }

    int* occ = nullptr;
    int  n   = -1;
    AL_ASSERT_OK(al_get_occurrences(pctx, equilibrium_seed::kIds, &occ, &n));
    ASSERT_EQ(n, 2);
    EXPECT_EQ(occ[0], 0);
    EXPECT_EQ(occ[1], 2);
    free(occ);  // malloc'd (MDSplusBackend::get_occurrences) -> free() is correct.

    al_close_pulse(pctx, CLOSE_PULSE);
    al_end_action(pctx);
}
#endif  // AL_CONTRACT_HAVE_MDSPLUS

}  // namespace
