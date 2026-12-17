// Sparsity contract tests: coarse data sets, where a leaf is missing from some
// elements of a dynamic AoS.
//
// A missing leaf reads back as absent: status 0, the sentinel for a scalar,
// zero elements for an array (Lowlevel::setDefaultValue). The coarse mask
// (al_contract::kCoarseMask) makes both kinds of gap in the same data set: the
// leaf left unwritten, and the leaf written as the sentinel or with a zero
// extent, which Lowlevel::data_has_non_zero_shape drops before any backend sees
// it. Every written element reads back with its own values at its own time,
// and no slice read returns a value written at another time.
//
// GLOBAL_OP runs on HDF5, Memory and ASCII; SLICE_OP on HDF5 and Memory, the
// backends that slice. Flexbuffers reads nothing back. What the library gets
// wrong is pinned as known defects next to the test it would break.

#include "al_contract.h"

#include <al_lowlevel.h>
#include <al_const.h>

#include <gtest/gtest.h>

#include <complex>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

using al_contract::BackendCase;
using al_contract::Coarse;
using al_contract::PulseId;
using al_contract::coarse_slot;

namespace {

// The mask is fixed: the gaps below are the ones every run makes.
static_assert(coarse_slot(0) == Coarse::Written);
static_assert(coarse_slot(1) == Coarse::Skipped);
static_assert(coarse_slot(2) == Coarse::Written);
static_assert(coarse_slot(3) == Coarse::Sentinel);
static_assert(coarse_slot(4) == Coarse::Written);
static_assert(coarse_slot(6) == Coarse::Skipped);  // read cyclically

using cplx = std::complex<double>;

constexpr const char* kIds         = "magnetics";
constexpr const char* kHomogTime   = "ids_properties/homogeneous_time";
constexpr const char* kTimebase    = "time";
constexpr const char* kAos         = "slices";
constexpr const char* kAosTimebase = "/time";  // as IMAS-Python sends it in homogeneous time
constexpr int         kLeadValue   = 7;

// Elements 0..3 at t = 1..4: written, gap left unwritten, written, gap written
// as the sentinel. Every interval between two elements touches a gap.
constexpr int kElements = 4;

const cplx             kEmptyComplex{al_contract::kEmptyDouble, al_contract::kEmptyDouble};
const std::vector<int> kD2Shape = {2, 3};

const PulseId kPulse{/*database=*/"test", /*version=*/"3", /*pulse=*/15, /*run=*/0};

const BackendCase kHdf5{HDF5_BACKEND, "HDF5", /*on_disk=*/true};
const BackendCase kMemory{MEMORY_BACKEND, "Memory", /*on_disk=*/false};
const BackendCase kAscii{ASCII_BACKEND, "ASCII", /*on_disk=*/true};

const BackendCase kAosBackends[]   = {kHdf5, kMemory, kAscii};
const BackendCase kSliceBackends[] = {kHdf5, kMemory};

double element_time(int e) { return 1.0 + e; }

std::vector<double> stored_times() {
    std::vector<double> times;
    for (int e = 0; e < kElements; ++e) times.push_back(element_time(e));
    return times;
}

template <class T>
T sentinel() {
    if constexpr (std::is_same_v<T, char>) return '\0';  // EMPTY_CHAR
    else if constexpr (std::is_same_v<T, int>) return al_contract::kEmptyInt;
    else if constexpr (std::is_same_v<T, double>) return al_contract::kEmptyDouble;
    else return kEmptyComplex;
}

// The values element e holds for one leaf: distinct per element.
template <class T>
std::vector<T> keyed_buffer(int e, std::size_t n) {
    std::vector<T> v;
    for (std::size_t i = 0; i < n; ++i) {
        v.push_back(al_contract::synth_value<T>(static_cast<std::size_t>(e) * 50 + i));
    }
    return v;
}

template <class T>
void write_leaf(int ctx, const char* field, const std::vector<int>& shape, int e) {
    switch (coarse_slot(e)) {
        case Coarse::Written:
            AL_EXPECT_OK(al_contract::write_data<T>(
                ctx, field, shape, keyed_buffer<T>(e, al_contract::element_count(shape))))
                << field;
            break;
        case Coarse::Skipped:
            break;
        case Coarse::Sentinel:
            if (shape.empty()) {
                AL_EXPECT_OK(al_contract::write_data<T>(ctx, field, {}, {sentinel<T>()})) << field;
            } else {
                // A real buffer behind a zero extent, so the extent is what
                // marks the gap, not a null pointer.
                std::vector<int> zero = shape;
                zero[0]               = 0;
                AL_EXPECT_OK(al_contract::write_data<T>(
                    ctx, field, zero, keyed_buffer<T>(e, al_contract::element_count(shape))))
                    << field;
            }
            break;
    }
}

// One leaf per sampled type and rank.
void write_leaves(int ctx, int e) {
    write_leaf<int>(ctx, "i0", {}, e);
    write_leaf<double>(ctx, "d0", {}, e);
    write_leaf<cplx>(ctx, "c0", {}, e);
    write_leaf<double>(ctx, "d2", kD2Shape, e);
    write_leaf<cplx>(ctx, "c1", {2}, e);
    write_leaf<char>(ctx, "s1", {4}, e);
}

// A gap: status 0, the sentinel for a scalar, no element for an array. The
// vectors start empty because read_data leaves them untouched when the core
// returns a null buffer.
template <class T>
void expect_gap(int ctx, const char* field, int rank, const std::string& where) {
    std::vector<int> shape;
    std::vector<T>   data;
    AL_EXPECT_OK(al_contract::read_data<T>(ctx, field, rank, &shape, &data))
        << where << " " << field;
    if (rank == 0) {
        EXPECT_EQ(data, std::vector<T>{sentinel<T>()}) << where << " " << field << " gap";
    } else {
        EXPECT_TRUE(data.empty()) << where << " " << field << " gap holds " << data.size()
                                  << " elements";
    }
}

template <class T>
void expect_leaf(int ctx, const char* field, const std::vector<int>& shape, int e,
                 const std::string& where) {
    if (coarse_slot(e) != Coarse::Written) {
        expect_gap<T>(ctx, field, static_cast<int>(shape.size()), where);
        return;
    }
    std::vector<int> rshape;
    std::vector<T>   data;
    AL_EXPECT_OK(al_contract::read_data<T>(ctx, field, static_cast<int>(shape.size()), &rshape,
                                           &data))
        << where << " " << field;
    EXPECT_EQ(rshape, shape) << where << " " << field << " shape";
    EXPECT_EQ(data, keyed_buffer<T>(e, al_contract::element_count(shape)))
        << where << " " << field << " values";
}

// check_complex_scalar_gap is false on HDF5, whose COMPLEX scalar gap is
// pinned by CoarseAosKnownDefects instead.
void expect_leaves(int ctx, int e, const std::string& where, bool check_complex_scalar_gap) {
    expect_leaf<int>(ctx, "i0", {}, e, where);
    expect_leaf<double>(ctx, "d0", {}, e, where);
    if (coarse_slot(e) == Coarse::Written || check_complex_scalar_gap) {
        expect_leaf<cplx>(ctx, "c0", {}, e, where);
    }
    expect_leaf<double>(ctx, "d2", kD2Shape, e, where);
    expect_leaf<cplx>(ctx, "c1", {2}, e, where);
    expect_leaf<char>(ctx, "s1", {4}, e, where);
}

void expect_element_time(int ctx, double time, const std::string& where) {
    std::vector<int>    shape;
    std::vector<double> data;
    AL_EXPECT_OK(al_contract::read_data<double>(ctx, "time", 0, &shape, &data)) << where << " time";
    EXPECT_EQ(data, std::vector<double>{time}) << where << " time";
}

int open_entry(const BackendCase& b, const al_contract::TempBase& base, const PulseId& pulse) {
    if (b.on_disk) base.make_legacy_tree(pulse);
    const std::string uri = al_contract::build_uri(b.id, base.str(), pulse);
    int pctx = -1;
    AL_EXPECT_OK(al_begin_dataentry_action(uri.c_str(), FORCE_CREATE_PULSE, &pctx));
    return pctx;
}

// One GLOBAL put of the coarse AoS. "lead" goes right before the AoS because
// ASCII finds an AoS only right after the leaf it last read (AosKnownDefects).
void write_coarse_aos(int pctx) {
    int op = -1;
    AL_ASSERT_OK(al_begin_global_action(pctx, kIds, "", WRITE_OP, &op));
    int ht = 1;
    AL_EXPECT_OK(al_write_data(op, kHomogTime, "", &ht, INTEGER_DATA, 0, nullptr));
    std::vector<double> times = stored_times();
    int                 tsh[1] = {kElements};
    AL_EXPECT_OK(al_write_data(op, kTimebase, kTimebase, times.data(), DOUBLE_DATA, 1, tsh));
    AL_EXPECT_OK(al_contract::write_data<int>(op, "lead", {}, {kLeadValue}));
    int size = kElements;
    int aos  = -1;
    AL_ASSERT_OK(al_begin_arraystruct_action(op, kAos, kAosTimebase, &size, &aos));
    for (int e = 0; e < kElements; ++e) {
        AL_EXPECT_OK(al_contract::write_data<double>(aos, "time", {}, {element_time(e)}));
        write_leaves(aos, e);
        if (e + 1 < kElements) AL_EXPECT_OK(al_iterate_over_arraystruct(aos, 1));
    }
    AL_EXPECT_OK(al_end_action(aos));
    AL_ASSERT_OK(al_end_action(op));
}

// put, then put_slice, of the coarse AoS (the HLI time_slice path): element 0
// through a GLOBAL put, then one element per put_slice, each with the leaves
// its mask slot gives. A gap is a put_slice that does not write the leaf.
void put_coarse_element(int pctx, int e) {
    int op = -1;
    if (e == 0) {
        AL_ASSERT_OK(al_begin_global_action(pctx, kIds, "", WRITE_OP, &op));
        int ht = 1;
        AL_EXPECT_OK(al_write_data(op, kHomogTime, "", &ht, INTEGER_DATA, 0, nullptr));
        AL_EXPECT_OK(al_contract::write_data<int>(op, "lead", {}, {kLeadValue}));
    } else {
        AL_ASSERT_OK(al_begin_slice_action(pctx, kIds, WRITE_OP, UNDEFINED_TIME, UNDEFINED_INTERP,
                                           &op));
    }
    double t      = element_time(e);
    int    tsh[1] = {1};
    AL_EXPECT_OK(al_write_data(op, kTimebase, kTimebase, &t, DOUBLE_DATA, 1, tsh));
    int size = 1;
    int aos  = -1;
    AL_ASSERT_OK(al_begin_arraystruct_action(op, kAos, kAosTimebase, &size, &aos));
    AL_EXPECT_OK(al_contract::write_data<double>(aos, "time", {}, {t}));
    write_leaves(aos, e);
    AL_EXPECT_OK(al_end_action(aos));
    AL_ASSERT_OK(al_end_action(op));
}

int begin_aos_read(int op, int* size) {
    std::vector<int> shape, lead;
    AL_EXPECT_OK(al_contract::read_data<int>(op, "lead", 0, &shape, &lead));
    EXPECT_EQ(lead, std::vector<int>{kLeadValue}) << "lead";
    int aos = -1;
    AL_EXPECT_OK(al_begin_arraystruct_action(op, kAos, kAosTimebase, size, &aos));
    return aos;
}

// Reads one slice of the AoS and hands its single element to check(aos).
template <class F>
void read_slice(int pctx, double time, int interp, F check) {
    int op = -1;
    AL_ASSERT_OK(al_begin_slice_action(pctx, kIds, READ_OP, time, interp, &op));
    int size = -1;
    const int aos = begin_aos_read(op, &size);
    EXPECT_EQ(size, 1) << "slice AoS size";
    if (size == 1) check(aos);
    if (aos > 0) AL_EXPECT_OK(al_end_action(aos));
    AL_EXPECT_OK(al_end_action(op));
}

// Reads the whole AoS through GLOBAL_OP, checks the time vector, and hands
// each element to check(aos, e).
template <class F>
void read_global(int pctx, int want_size, F check) {
    int op = -1;
    AL_ASSERT_OK(al_begin_global_action(pctx, kIds, "", READ_OP, &op));
    void* tbuf = nullptr;
    int   tsize[MAXDIM] = {0};
    AL_EXPECT_OK(al_read_data(op, kTimebase, kTimebase, &tbuf, DOUBLE_DATA, 1, tsize));
    std::vector<double> times;
    if (tbuf != nullptr && tsize[0] > 0) {
        times.assign(static_cast<double*>(tbuf), static_cast<double*>(tbuf) + tsize[0]);
    }
    free(tbuf);
    EXPECT_EQ(times, stored_times()) << "GLOBAL time vector";
    int size = -1;
    const int aos = begin_aos_read(op, &size);
    EXPECT_EQ(size, want_size) << "GLOBAL AoS size";
    for (int e = 0; e < size && e < want_size; ++e) {
        check(aos, e);
        if (e + 1 < size) AL_EXPECT_OK(al_iterate_over_arraystruct(aos, 1));
    }
    if (aos > 0) AL_EXPECT_OK(al_end_action(aos));
    AL_EXPECT_OK(al_end_action(op));
}

// An entry holding the coarse AoS, written by one GLOBAL put or by a put and
// put_slices, for the known-defect tests.
struct CoarseEntry {
    al_contract::TempBase base;
    int                   pctx = -1;

    explicit CoarseEntry(const BackendCase& b, bool put_slices = false)
        : pctx(open_entry(b, base, kPulse)) {
        if (pctx < 0) return;
        if (!put_slices) {
            write_coarse_aos(pctx);
            return;
        }
        for (int e = 0; e < kElements; ++e) put_coarse_element(pctx, e);
    }
    ~CoarseEntry() {
        if (pctx >= 0) al_close_pulse(pctx, CLOSE_PULSE);
    }
    CoarseEntry(const CoarseEntry&)            = delete;
    CoarseEntry& operator=(const CoarseEntry&) = delete;
};

// ===========================================================================
// A dynamic AoS whose elements lack some leaves, written and read in GLOBAL_OP.
// ===========================================================================
class CoarseAos : public ::testing::TestWithParam<BackendCase> {
protected:
    al_contract::TempBase base_;
    int                   pctx_ = -1;

    void SetUp() override {
        pctx_ = open_entry(GetParam(), base_, kPulse);
        ASSERT_GE(pctx_, 0);
        ASSERT_NO_FATAL_FAILURE(write_coarse_aos(pctx_));
    }
    void TearDown() override {
        if (pctx_ >= 0) al_close_pulse(pctx_, CLOSE_PULSE);
    }
};

TEST_P(CoarseAos, GlobalReadsGapsAsAbsent) {
    const bool hdf5 = GetParam().id == HDF5_BACKEND;
    read_global(pctx_, kElements, [hdf5](int aos, int e) {
        const std::string where = "element " + std::to_string(e);
        expect_element_time(aos, element_time(e), where);
        expect_leaves(aos, e, where, /*check_complex_scalar_gap=*/!hdf5);
    });
}

INSTANTIATE_TEST_SUITE_P(
    Backends, CoarseAos, ::testing::ValuesIn(kAosBackends),
    [](const ::testing::TestParamInfo<BackendCase>& info) {
        return std::string(info.param.name);
    });

// ---------------------------------------------------------------------------
// HDF5 COMPLEX scalar gap — KNOWN DEFECT.
// ---------------------------------------------------------------------------
// HDF5DataSetHandler::create sets a fill value only on INTEGER and DOUBLE
// datasets, so a COMPLEX scalar missing from an AoS element reads back as the
// HDF5 default (0,0), status 0, instead of EMPTY_COMPLEX. Both kinds of gap
// (elements 1 and 3) read the same, through GLOBAL_OP and through a CLOSEST
// slice at their time. Memory and ASCII give the sentinel. The value is HDF5's
// own default, not an interpolated fill value, so the tripwire may compare it.
std::vector<cplx> hdf5_complex_scalar_gaps() {
    CoarseEntry       entry(kHdf5);
    std::vector<cplx> gaps;
    auto              read_c0 = [&gaps](int aos) {
        std::vector<int>  shape;
        std::vector<cplx> data;
        AL_EXPECT_OK(al_contract::read_data<cplx>(aos, "c0", 0, &shape, &data));
        gaps.insert(gaps.end(), data.begin(), data.end());
    };
    read_global(entry.pctx, kElements, [&](int aos, int e) {
        if (coarse_slot(e) != Coarse::Written) read_c0(aos);
    });
    for (int e = 0; e < kElements; ++e) {
        if (coarse_slot(e) != Coarse::Written) {
            read_slice(entry.pctx, element_time(e), CLOSEST_INTERP, read_c0);
        }
    }
    return gaps;
}

TEST(CoarseAosKnownDefects, DISABLED_Hdf5ComplexScalarGapReadsAsSentinel) {
    EXPECT_EQ(hdf5_complex_scalar_gaps(), std::vector<cplx>(4, kEmptyComplex))
        << "a COMPLEX scalar missing from an AoS element must read as EMPTY_COMPLEX";
}

TEST(CoarseAosKnownDefects, Hdf5ComplexScalarGapCurrentlyReadsZero) {
    EXPECT_EQ(hdf5_complex_scalar_gaps(), std::vector<cplx>(4, cplx{}))
        << "HDF5 no longer reads a COMPLEX scalar gap as (0,0) — enable "
           "CoarseAosKnownDefects.DISABLED_Hdf5ComplexScalarGapReadsAsSentinel and drop the "
           "HDF5 COMPLEX exclusions in this file (HDF5DataSetHandler::create set no COMPLEX "
           "fill value)";
}

// ===========================================================================
// The same AoS read back through SLICE_OP, on an entry no GLOBAL read has
// touched.
// ===========================================================================
class CoarseAosSlice : public CoarseAos {};

std::string slice_where(int interp, double time) {
    const char* mode = interp == CLOSEST_INTERP    ? "CLOSEST"
                       : interp == PREVIOUS_INTERP ? "PREVIOUS"
                                                   : "LINEAR";
    std::ostringstream os;
    os << mode << " t=" << time;
    return os.str();
}

TEST_P(CoarseAosSlice, ClosestAndPreviousReadTheElementOrItsGap) {
    const bool hdf5 = GetParam().id == HDF5_BACKEND;
    const struct {
        double time;
        int    interp;
        int    want;
    } cases[] = {{1.4, CLOSEST_INTERP, 0},  {1.6, CLOSEST_INTERP, 1},  {2.4, CLOSEST_INTERP, 1},
                 {2.6, CLOSEST_INTERP, 2},  {3.6, CLOSEST_INTERP, 3},  {1.9, PREVIOUS_INTERP, 0},
                 {2.0, PREVIOUS_INTERP, 1}, {2.9, PREVIOUS_INTERP, 1}, {3.0, PREVIOUS_INTERP, 2},
                 {4.0, PREVIOUS_INTERP, 3}};
    for (const auto& c : cases) {
        const std::string where = slice_where(c.interp, c.time);
        read_slice(pctx_, c.time, c.interp, [&](int aos) {
            expect_element_time(aos, element_time(c.want), where);
            expect_leaves(aos, c.want, where, /*check_complex_scalar_gap=*/!hdf5);
        });
    }
}

// CHAR is left out of the LINEAR tests: a LINEAR slice compares the two
// strings rather than interpolating them (DataInterpolation::interpolate).

// Every interval touches a gap, so between two elements, and at the time of a
// gap, LINEAR has nothing to interpolate: it reads the gap.
TEST_P(CoarseAosSlice, LinearBesideAGapReadsTheGap) {
    const bool hdf5 = GetParam().id == HDF5_BACKEND;
    for (double t : {1.5, 2.0, 2.5, 3.5, 4.0}) {
        const std::string where = slice_where(LINEAR_INTERP, t);
        read_slice(pctx_, t, LINEAR_INTERP, [&](int aos) {
            expect_element_time(aos, t, where);
            // HDF5 scalars: CoarseSliceKnownDefects (INTEGER, DOUBLE) and
            // SliceKnownDefects (no COMPLEX interpolation).
            if (!hdf5) {
                expect_gap<int>(aos, "i0", 0, where);
                expect_gap<double>(aos, "d0", 0, where);
                expect_gap<cplx>(aos, "c0", 0, where);
            }
            expect_gap<double>(aos, "d2", 2, where);
            expect_gap<cplx>(aos, "c1", 1, where);
        });
    }
}

// At the time of a written element, LINEAR reads that element. Known defect on
// both backends, each its own way: see CoarseSliceKnownDefects below.
TEST_P(CoarseAosSlice, DISABLED_LinearAtAStoredTimeReadsTheElement) {
    const bool hdf5 = GetParam().id == HDF5_BACKEND;
    for (int e = 0; e < kElements; ++e) {
        if (coarse_slot(e) != Coarse::Written) continue;
        const std::string where = slice_where(LINEAR_INTERP, element_time(e));
        read_slice(pctx_, element_time(e), LINEAR_INTERP, [&](int aos) {
            expect_element_time(aos, element_time(e), where);
            expect_leaf<int>(aos, "i0", {}, e, where);
            expect_leaf<double>(aos, "d0", {}, e, where);
            // HDF5 COMPLEX: SliceKnownDefects (no COMPLEX interpolation).
            if (!hdf5) expect_leaf<cplx>(aos, "c0", {}, e, where);
            expect_leaf<double>(aos, "d2", kD2Shape, e, where);
            expect_leaf<cplx>(aos, "c1", {2}, e, where);
        });
    }
}

INSTANTIATE_TEST_SUITE_P(
    Backends, CoarseAosSlice, ::testing::ValuesIn(kSliceBackends),
    [](const ::testing::TestParamInfo<BackendCase>& info) {
        return std::string(info.param.name);
    });

// ---------------------------------------------------------------------------
// LINEAR slice at the time of a written element — KNOWN DEFECT (HDF5, Memory).
// ---------------------------------------------------------------------------
// HDF5: DataInterpolation::getSlicesTimesIndices brackets t = t_i with
// (i-1, i), or (0, 1) at the first time, and HDF5Reader::checkSlicesShapes
// refuses an array whose shape is missing at either index, whatever the
// interpolation factor: elements 0 and 2 lose their arrays. Their scalars are
// interpolated against the gap's fill value with a factor of 0 or 1, which at
// t=3 cancels a DOUBLE to 0.0; the tripwire never compares that value. A fix
// limited to checkSlicesShapes brings the arrays back but not that DOUBLE: the
// DISABLED_ test also needs the bracketing to keep the stored element alone.
TEST(CoarseSliceKnownDefects, Hdf5LinearAtAStoredTimeCurrentlyDropsItsArrays) {
    SCOPED_TRACE("HDF5 now keeps the arrays of the element stored at the LINEAR time — enable "
                 "Backends/CoarseAosSlice.DISABLED_LinearAtAStoredTimeReadsTheElement/HDF5, "
                 "whose DOUBLE at t=3 also needs DataInterpolation::getSlicesTimesIndices to "
                 "bracket a stored time with that element alone "
                 "(HDF5Reader::checkSlicesShapes checked both bracketing elements)");
    CoarseEntry entry(kHdf5);
    for (int e : {0, 2}) {
        const std::string where = slice_where(LINEAR_INTERP, element_time(e));
        read_slice(entry.pctx, element_time(e), LINEAR_INTERP, [&](int aos) {
            expect_gap<double>(aos, "d2", 2, where);
            expect_gap<cplx>(aos, "c1", 1, where);
        });
    }
}

// Memory: MemoryBackend::getSliceIdxs brackets t = t_i with (i, i+1) unless t_i
// is the first or the last time, and ALStruct::linearInterpol keeps a leaf only
// when both elements hold it: element 2, followed by a gap, reads as a gap at
// t=3. Element 0 reads right at t=1, the first time, which getSliceIdxs keeps
// alone. The sentinels come from the core, not from a fill value.
TEST(CoarseSliceKnownDefects, MemoryLinearAtAStoredTimeCurrentlyReadsTheGap) {
    SCOPED_TRACE("Memory now reads the element stored at the LINEAR time — enable "
                 "Backends/CoarseAosSlice.DISABLED_LinearAtAStoredTimeReadsTheElement/Memory "
                 "(ALStruct::linearInterpol dropped a leaf missing from the next element)");
    CoarseEntry entry(kMemory);
    read_slice(entry.pctx, element_time(0), LINEAR_INTERP, [&](int aos) {
        const std::string first = slice_where(LINEAR_INTERP, element_time(0));
        expect_leaf<int>(aos, "i0", {}, 0, first);
        expect_leaf<double>(aos, "d0", {}, 0, first);
        expect_leaf<cplx>(aos, "c0", {}, 0, first);
        expect_leaf<double>(aos, "d2", kD2Shape, 0, first);
        expect_leaf<cplx>(aos, "c1", {2}, 0, first);
    });
    const std::string where = slice_where(LINEAR_INTERP, element_time(2));
    read_slice(entry.pctx, element_time(2), LINEAR_INTERP, [&](int aos) {
        expect_gap<int>(aos, "i0", 0, where);
        expect_gap<double>(aos, "d0", 0, where);
        expect_gap<cplx>(aos, "c0", 0, where);
        expect_gap<double>(aos, "d2", 2, where);
        expect_gap<cplx>(aos, "c1", 1, where);
    });
}

// ---------------------------------------------------------------------------
// HDF5 LINEAR scalar beside a gap — KNOWN DEFECT, no tripwire.
// ---------------------------------------------------------------------------
// For a scalar, HDF5Reader::checkSlicesShapes only checks that the lower
// element can be read, so midway between a written element and a gap LINEAR
// interpolates the written value with the gap's fill value (-4.5e40 for a
// DOUBLE). At the gap's own time (t=2, t=4) the factor of 1 gives the sentinel
// back, by arithmetic rather than by design, so those times are checked too.
// An interpolated fill value is all there is to pin, so this has no tripwire.
// The same cause mixes a scalar of a nested AoS with the fill value when its
// element is missing at one of the two times.
TEST(CoarseSliceKnownDefects, DISABLED_Hdf5LinearScalarBesideAGapReadsAsSentinel) {
    CoarseEntry entry(kHdf5);
    for (double t : {1.5, 2.0, 2.5, 3.5, 4.0}) {
        const std::string where = slice_where(LINEAR_INTERP, t);
        read_slice(entry.pctx, t, LINEAR_INTERP, [&](int aos) {
            expect_gap<int>(aos, "i0", 0, where);
            expect_gap<double>(aos, "d0", 0, where);
        });
    }
}

// ===========================================================================
// The same AoS written by a put and put_slices, a gap being a put_slice that
// skips the leaves.
// ===========================================================================
// Each element read alone through SLICE_OP, then the whole AoS through
// GLOBAL_OP: one element per put_slice, each at its own time, with its values
// or its gap. check_complex_scalar_gap as in expect_leaves.
void expect_each_put_element(int pctx, bool check_complex_scalar_gap) {
    for (int e = 0; e < kElements; ++e) {
        const std::string where = slice_where(CLOSEST_INTERP, element_time(e));
        read_slice(pctx, element_time(e), CLOSEST_INTERP, [&](int aos) {
            expect_element_time(aos, element_time(e), where);
            expect_leaves(aos, e, where, check_complex_scalar_gap);
        });
    }
    read_global(pctx, kElements, [&](int aos, int e) {
        const std::string where = "GLOBAL element " + std::to_string(e);
        expect_element_time(aos, element_time(e), where);
        expect_leaves(aos, e, where, check_complex_scalar_gap);
    });
}

class CoarsePutSliceAos : public ::testing::TestWithParam<BackendCase> {
protected:
    al_contract::TempBase base_;
    int                   pctx_ = -1;

    void SetUp() override {
        if (GetParam().id == HDF5_BACKEND) {
            GTEST_SKIP() << "known defect for HDF5: see CoarsePutSliceKnownDefects";
        }
        pctx_ = open_entry(GetParam(), base_, kPulse);
        ASSERT_GE(pctx_, 0);
        for (int e = 0; e < kElements; ++e) ASSERT_NO_FATAL_FAILURE(put_coarse_element(pctx_, e));
    }
    void TearDown() override {
        if (pctx_ >= 0) al_close_pulse(pctx_, CLOSE_PULSE);
    }
};

TEST_P(CoarsePutSliceAos, EachElementKeepsItsTime) {
    expect_each_put_element(pctx_, /*check_complex_scalar_gap=*/true);
}

INSTANTIATE_TEST_SUITE_P(
    Backends, CoarsePutSliceAos, ::testing::ValuesIn(kSliceBackends),
    [](const ::testing::TestParamInfo<BackendCase>& info) {
        return std::string(info.param.name);
    });

// ---------------------------------------------------------------------------
// HDF5 put_slice that skips an AoS element's leaf — KNOWN DEFECT.
// ---------------------------------------------------------------------------
// HDF5Writer::write_ND_Data puts a leaf's new slice right after the end of
// that leaf's own dataset (HDF5DataSetHandler::setTimeAxisOffset), not at the
// AoS element being written; only a dataset created by the put_slice starts
// from the AoS size (HDF5Writer::readTimedAOSShape). After a put_slice that
// skips the leaf, the next written element takes the skipped one's place and
// the later ones read as gaps through GLOBAL_OP. A slice at their time fails
// with BACKEND_ERR instead: HDF5Reader::read_ND_Data checks the extent
// (HDF5HsSelectionReader::isRequestInExtent) with the element's index in the
// slice, not in the file. The same with hdf5_write_buffering off. Memory keeps
// every element in place.
TEST(CoarsePutSliceKnownDefects, DISABLED_Hdf5SkippedLeafKeepsLaterElementsInPlace) {
    CoarseEntry entry(kHdf5, /*put_slices=*/true);
    // The COMPLEX scalar gap is CoarseAosKnownDefects'.
    expect_each_put_element(entry.pctx, /*check_complex_scalar_gap=*/false);
}

TEST(CoarsePutSliceKnownDefects, Hdf5SkippedLeafCurrentlyShiftsLaterElements) {
    SCOPED_TRACE("HDF5 now keeps each put_slice element in place — enable "
                 "CoarsePutSliceKnownDefects.DISABLED_Hdf5SkippedLeafKeepsLaterElementsInPlace "
                 "and drop the HDF5 skip of Backends/CoarsePutSliceAos "
                 "(HDF5DataSetHandler::setTimeAxisOffset started from the dataset's own extent)");
    CoarseEntry entry(kHdf5, /*put_slices=*/true);
    read_global(entry.pctx, kElements, [](int aos, int e) {
        const std::string where = "GLOBAL element " + std::to_string(e);
        if (e == 1) expect_leaf<double>(aos, "d2", kD2Shape, 2, where);  // element 2's values
        if (e == 2) expect_gap<double>(aos, "d2", 2, where);
    });
}

}  // namespace
