// Capability-gated operation contract tests.
//
// Some operations are only meaningful on backends that advertise the matching
// backend capability (supportsTimeDataInterpolation / supportsTimeRangeOperation).
// Each such op is tested two ways:
//   * POSITIVE where the backend supports it — the op runs and, wherever there is
//     an oracle, its returned data is asserted exactly (not merely code==0).
//   * PAIRED-NEGATIVE where it does not — the op must produce the *documented
//     refusal* (a specific al_status_t error code), never a crash or a silent
//     success. This puts the capability matrix itself under test at the C ABI
//     boundary (the suite binds only the C ABI and cannot link the C++
//     Backend flags directly, so we assert their only ABI-observable
//     consequence).
//
// The support columns below were established empirically against the current
// library (each value has a verified round trip), because two of them contradict
// common assumptions, and the rule is to assert the real contract, tag defects
// as xfail, never freeze folklore:
//
//   op / backend        HDF5   Memory   ASCII   Flexbuffers
//   slice   (R/W)         y       y*       n         n
//   timerange (R)         y       n        n         n
//   list_filled_paths     y       n        n         n
//
//   * Memory genuinely supports slice storage + closest/previous/linear slice
//     reads (src/memory_backend.cpp has full SLICE_OP handling); it is NOT a
//     paired-negative for slice, even though supportsTimeRangeOperation()==false.
//     What Memory lacks is time-RANGE operations, gated separately in
//     al_plugin_begin_timerange_action.
//
// Refusal codes are the documented, stable part of the contract (a specific
// error code):
//   * timerange on an unsupporting backend  -> LOWLEVEL_ERR
//     (al_plugin_begin_timerange_action throws ALLowlevelException)
//   * slice / list_filled_paths unsupported -> BACKEND_ERR
//     (backend beginAction / list_filled_paths throw ALBackendException)

#include "al_contract.h"

#include <al_lowlevel.h>
#include <al_const.h>

#include <gtest/gtest.h>

#include <complex>
#include <cstdlib>
#include <iomanip>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

using al_contract::PulseId;

namespace {

// --- opaque paths (the core attaches no DD semantics; strings are opaque) -----
constexpr const char* kIds       = "magnetics";
constexpr const char* kHomogTime = "ids_properties/homogeneous_time";
constexpr const char* kTimebase  = "time";  // homogeneous shared timebase
constexpr const char* kSignal    = "ip";    // an opaque dynamic leaf

// The seeded dynamic signal: ip = f(time), a 2-point time axis. Chosen so slice
// interpolation has a non-trivial, exactly-representable oracle
// (LINEAR at the midpoint = 15.0, not a round-off).
constexpr double kT0 = 1.0, kT1 = 2.0;
constexpr double kV0 = 10.0, kV1 = 20.0;

// ---------------------------------------------------------------------------
// Backend capability descriptor for the always-on tier.
// ---------------------------------------------------------------------------
struct CapBackend {
    int         id;
    const char* name;
    bool        on_disk;    // needs the legacy <base>/<db>/<ver>/<pulse>/<run> tree
    bool        slice;      // al_begin_slice_action accepted
    bool        timerange;  // supportsTimeRangeOperation() (time-range ops accepted)
    bool        listpaths;  // al_list_filled_paths implemented
};

// GoogleTest prints this wherever a CapBackend is shown (failure diagnostics and
// the discovered test-name suffix), so both read "HDF5"/"Memory"/… not a byte dump.
inline void PrintTo(const CapBackend& b, std::ostream* os) { *os << b.name; }

const CapBackend kBackends[] = {
    {HDF5_BACKEND, "HDF5", /*on_disk=*/true, /*slice=*/true,
     /*timerange=*/true, /*listpaths=*/true},
    {MEMORY_BACKEND, "Memory", /*on_disk=*/false, /*slice=*/true,
     /*timerange=*/false, /*listpaths=*/false},
    {ASCII_BACKEND, "ASCII", /*on_disk=*/true, /*slice=*/false,
     /*timerange=*/false, /*listpaths=*/false},
    {FLEXBUFFERS_BACKEND, "Flexbuffers", /*on_disk=*/true,
     /*slice=*/false, /*timerange=*/false, /*listpaths=*/false},
#ifdef AL_CONTRACT_HAVE_MDSPLUS
    // Confirmed empirically: seed_signal's fields ("ip" as a
    // top-level dynamic leaf of "magnetics", timebase "time") are real DD
    // paths, so this fixture is fully applicable, unlike AosMatrix/
    // EquilibriumSeedMatrix above. supportsTimeDataInterpolation() is
    // unconditionally true (mdsplus_backend.h) and slice
    // read genuinely round-trips (CLOSEST/read gave back the written value).
    // supportsTimeRangeOperation() is unconditionally false
    // (MDSplusBackend::supportsTimeRangeOperation) -> LOWLEVEL_ERR, matching
    // the always-on non-HDF5 backends. list_filled_paths throws
    // unconditionally (MDSplusBackend::list_filled_paths) -> BACKEND_ERR.
    {MDSPLUS_BACKEND, "Mdsplus", /*on_disk=*/true, /*slice=*/true,
     /*timerange=*/false, /*listpaths=*/false},
#endif
};

// Write the 2-point dynamic signal through an ordinary GLOBAL write. Slice/
// timerange are READ-side capabilities here, so the fixture is seeded with a
// plain global write (already proven by the round-trip matrix on every backend),
// and multi-point time selection is exercised on read. Returns true iff every
// write succeeded, so a downstream refusal can never be blamed on a missing seed.
bool seed_signal(int pctx) {
    int op = -1;
    if (al_begin_global_action(pctx, kIds, "", WRITE_OP, &op).code != 0) {
        return false;
    }
    int    ht      = 1;
    double t[2]    = {kT0, kT1};
    double v[2]    = {kV0, kV1};
    int    shape[1] = {2};
    bool   ok = true;
    ok &= al_write_data(op, kHomogTime, "", &ht, INTEGER_DATA, 0, nullptr).code == 0;
    ok &= al_write_data(op, kTimebase, kTimebase, t, DOUBLE_DATA, 1, shape).code == 0;
    ok &= al_write_data(op, kSignal, kTimebase, v, DOUBLE_DATA, 1, shape).code == 0;
    ok &= al_end_action(op).code == 0;
    return ok;
}

// Read the single scalar a slice read collapses the signal to.
al_status_t read_slice_value(int op, double* out) {
    void* buf = nullptr;
    int   size[MAXDIM] = {0};
    al_status_t s = al_read_data(op, kSignal, kTimebase, &buf, DOUBLE_DATA, 1, size);
    if (s.code == 0 && buf != nullptr && size[0] >= 1) {
        *out = static_cast<double*>(buf)[0];
    }
    free(buf);
    return s;
}

// ===========================================================================
// Parametrized capability matrix: one instance per always-on backend.
// ===========================================================================
class CapabilityMatrix : public ::testing::TestWithParam<CapBackend> {
protected:
    void SetUp() override {
#ifdef AL_CONTRACT_HAVE_MDSPLUS
        if (GetParam().id == MDSPLUS_BACKEND) AL_CONTRACT_SKIP_IF_MDSPLUS_UNCONFIGURED();
#endif
    }

    al_contract::TempBase base_;
    PulseId pulse_{/*database=*/"test", /*version=*/"3", /*pulse=*/12, /*run=*/0};

    // Open a fresh, seeded data entry into *pctx. Fails the test FATALLY on any
    // setup error — via ASSERT_* here plus ASSERT_NO_FATAL_FAILURE at the call
    // site — so a paired-negative refusal assertion downstream can never be a
    // false positive produced by a broken seed rather than the genuine
    // documented refusal. (ASSERT_* is only usable in a void-returning function,
    // hence the out-param instead of a returned pctx.)
    void open_seeded(int* pctx) {
        const CapBackend& b = GetParam();
        if (b.on_disk) base_.make_legacy_tree(pulse_);
        const std::string uri = al_contract::build_uri(b.id, base_.str(), pulse_);
        ASSERT_FALSE(uri.empty());
        *pctx = -1;
        ASSERT_EQ(al_begin_dataentry_action(uri.c_str(), FORCE_CREATE_PULSE, pctx).code, 0);
        ASSERT_TRUE(seed_signal(*pctx)) << "seed write must succeed on every backend";
    }
};

// --- timerange: positive on HDF5, paired-negative (LOWLEVEL_ERR) elsewhere ---
// Directly asserts supportsTimeRangeOperation() through its sole ABI
// manifestation (the guard in al_plugin_begin_timerange_action).
TEST_P(CapabilityMatrix, TimeRangeReadPositiveOrRefused) {
    const CapBackend b = GetParam();
    int pctx = -1;
    ASSERT_NO_FATAL_FAILURE(open_seeded(&pctx));

    int    op = -1;
    double dtime = 0.0;
    int    dtime_shape = 0;  // 0 => no resampling: return the raw stored slices
    al_status_t s = al_begin_timerange_action(pctx, kIds, READ_OP, kT0, kT1,
                                              &dtime, &dtime_shape,
                                              UNDEFINED_INTERP, &op);
    if (b.timerange) {
        AL_EXPECT_OK(s);
        void* buf = nullptr;
        int   size[MAXDIM] = {0};
        AL_EXPECT_OK(al_read_data(op, kSignal, kTimebase, &buf, DOUBLE_DATA, 1, size));
        ASSERT_EQ(size[0], 2) << "no-resample timerange returns both stored slices";
        EXPECT_EQ(static_cast<double*>(buf)[0], kV0);
        EXPECT_EQ(static_cast<double*>(buf)[1], kV1);
        free(buf);
        EXPECT_EQ(al_end_action(op).code, 0);
    } else {
        EXPECT_NE(s.code, 0) << "unsupporting backend must refuse timerange";
        EXPECT_EQ(s.code, LOWLEVEL_ERR)
            << "documented refusal is LOWLEVEL_ERR";
    }
    al_close_pulse(pctx, CLOSE_PULSE);
    al_end_action(pctx);
}

// --- slice: positive on HDF5 + Memory, paired-negative (BACKEND_ERR) elsewhere -
TEST_P(CapabilityMatrix, SliceReadPositiveOrRefused) {
    const CapBackend b = GetParam();
    int pctx = -1;
    ASSERT_NO_FATAL_FAILURE(open_seeded(&pctx));

    int op = -1;
    // A time between the two slices; CLOSEST resolves to kT0 -> kV0.
    al_status_t s = al_begin_slice_action(pctx, kIds, READ_OP, 1.4, CLOSEST_INTERP, &op);
    if (b.slice) {
        AL_EXPECT_OK(s);
        double val = -1.0;
        AL_EXPECT_OK(read_slice_value(op, &val));
        EXPECT_EQ(val, kV0) << "CLOSEST slice to t=1.4 is t=1.0 -> " << kV0;
        EXPECT_EQ(al_end_action(op).code, 0);
    } else {
        EXPECT_NE(s.code, 0) << "unsupporting backend must refuse slice";
        EXPECT_EQ(s.code, BACKEND_ERR)
            << "documented refusal is BACKEND_ERR (backend beginAction throws)";
    }
    al_close_pulse(pctx, CLOSE_PULSE);
    al_end_action(pctx);
}

// --- slice WRITE (append via UNDEFINED_TIME): accepted iff the backend slices --
// Append/replace via UNDEFINED_TIME is the slice-write use case; this pins
// that begin-slice-for-write is accepted where supported and refused where not.
TEST_P(CapabilityMatrix, SliceWriteBeginPositiveOrRefused) {
    const CapBackend b = GetParam();
    int pctx = -1;
    ASSERT_NO_FATAL_FAILURE(open_seeded(&pctx));

    int op = -1;
    al_status_t s = al_begin_slice_action(pctx, kIds, WRITE_OP, UNDEFINED_TIME,
                                          UNDEFINED_INTERP, &op);
    if (b.slice) {
        AL_EXPECT_OK(s);
        EXPECT_EQ(al_end_action(op).code, 0);
    } else {
        EXPECT_EQ(s.code, BACKEND_ERR) << "slice write must be refused (BACKEND_ERR)";
    }
    al_close_pulse(pctx, CLOSE_PULSE);
    al_end_action(pctx);
}

// --- list_filled_paths: positive on HDF5, paired-negative (BACKEND_ERR) else ---
TEST_P(CapabilityMatrix, ListFilledPathsPositiveOrRefused) {
    const CapBackend b = GetParam();
    int pctx = -1;
    ASSERT_NO_FATAL_FAILURE(open_seeded(&pctx));

    char**      paths = nullptr;
    int         n     = -1;
    al_status_t s     = al_list_filled_paths(pctx, kIds, &paths, &n);
    if (b.listpaths) {
        AL_EXPECT_OK(s);
        ASSERT_GE(n, 0);
        // The caller owns the list and every string (al_list_filled_paths doc).
        std::set<std::string> got;
        for (int i = 0; i < n; ++i) {
            got.insert(paths[i]);
            free(paths[i]);
        }
        free(paths);
        // Every leaf we seeded must be discoverable (order is unspecified).
        EXPECT_TRUE(got.count(kHomogTime)) << "seeded leaf missing from listing";
        EXPECT_TRUE(got.count(kTimebase)) << "seeded timebase missing from listing";
        EXPECT_TRUE(got.count(kSignal)) << "seeded signal missing from listing";
    } else {
        EXPECT_NE(s.code, 0) << "unsupporting backend must refuse list_filled_paths";
        EXPECT_EQ(s.code, BACKEND_ERR)
            << "documented refusal is BACKEND_ERR (not implemented in this backend)";
    }
    al_close_pulse(pctx, CLOSE_PULSE);
    al_end_action(pctx);
}

INSTANTIATE_TEST_SUITE_P(
    Backends, CapabilityMatrix, ::testing::ValuesIn(kBackends),
    [](const ::testing::TestParamInfo<CapBackend>& info) {
        return std::string(info.param.name);
    });

// ===========================================================================
// Slice interpolation modes on every always-on backend that slices.
// ===========================================================================
// The real interpolation oracle (CLOSEST / PREVIOUS / LINEAR) on the seeded
// 2-point DOUBLE signal; the refusal half is CapabilityMatrix's.
const CapBackend kSliceBackends[] = {
    {HDF5_BACKEND, "HDF5", /*on_disk=*/true, /*slice=*/true,
     /*timerange=*/true, /*listpaths=*/true},
    {MEMORY_BACKEND, "Memory", /*on_disk=*/false, /*slice=*/true,
     /*timerange=*/false, /*listpaths=*/false},
};

class SliceInterpolation : public ::testing::TestWithParam<CapBackend> {
protected:
    al_contract::TempBase base_;
    PulseId pulse_{/*database=*/"test", /*version=*/"3", /*pulse=*/12, /*run=*/0};
    int     pctx_ = -1;

    void SetUp() override {
        const CapBackend& b = GetParam();
        if (b.on_disk) base_.make_legacy_tree(pulse_);
        const std::string uri = al_contract::build_uri(b.id, base_.str(), pulse_);
        ASSERT_FALSE(uri.empty());
        ASSERT_EQ(al_begin_dataentry_action(uri.c_str(), FORCE_CREATE_PULSE, &pctx_).code, 0);
        ASSERT_TRUE(seed_signal(pctx_));
    }
    void TearDown() override {
        if (pctx_ >= 0) {
            al_close_pulse(pctx_, CLOSE_PULSE);
            al_end_action(pctx_);
        }
    }

    double slice_read(double time, int interp) {
        int op = -1;
        EXPECT_EQ(al_begin_slice_action(pctx_, kIds, READ_OP, time, interp, &op).code, 0);
        double val = -1.0;
        EXPECT_EQ(read_slice_value(op, &val).code, 0);
        EXPECT_EQ(al_end_action(op).code, 0);
        return val;
    }
};

TEST_P(SliceInterpolation, Modes) {
    // CLOSEST: nearest sample time.
    EXPECT_EQ(slice_read(1.4, CLOSEST_INTERP), kV0);  // 1.4 nearer 1.0
    EXPECT_EQ(slice_read(1.6, CLOSEST_INTERP), kV1);  // 1.6 nearer 2.0
    // PREVIOUS: last sample at/below the requested time.
    EXPECT_EQ(slice_read(1.9, PREVIOUS_INTERP), kV0);
    EXPECT_EQ(slice_read(2.0, PREVIOUS_INTERP), kV1);
    // LINEAR: interpolate between bracketing samples (midpoint -> mean).
    EXPECT_EQ(slice_read(1.5, LINEAR_INTERP), (kV0 + kV1) / 2.0);
    EXPECT_EQ(slice_read(1.25, LINEAR_INTERP), kV0 + (kV1 - kV0) / 4.0);
}

INSTANTIATE_TEST_SUITE_P(
    Backends, SliceInterpolation, ::testing::ValuesIn(kSliceBackends),
    [](const ::testing::TestParamInfo<CapBackend>& info) {
        return std::string(info.param.name);
    });

// ===========================================================================
// Slice reads across data types and ranks.
// ===========================================================================
// A dynamic leaf of rank R has time as its last dimension (column-major, so
// each time sample is one contiguous block). Two samples are written through
// a GLOBAL write; a slice read must return the R-1 leading dimensions of the
// selected sample, with a time extent of 1. LINEAR is checked on the
// floating-point types only.
constexpr const char* kTypedSignal = "sig";

// SlicedSignal samples at kT0 + k; the 2-sample tests still name the second
// time kT1.
static_assert(kT1 == kT0 + 1.0, "kT1 must be the second SlicedSignal time");

// One pulse holding a dynamic signal of type T, sampled at t = kT0 + k
// (2 samples by default) through a GLOBAL write; shared by the slice,
// put_slice and time-range tests.
template <class T>
class SlicedSignal {
public:
    SlicedSignal(const CapBackend& b, std::vector<int> block, int samples = 2)
        : block_(std::move(block)) {
        const std::size_t per = al_contract::element_count(block_);
        all_ = al_contract::synth_buffer<T>(samples * per);
        if (b.on_disk) base_.make_legacy_tree(pulse_);
        const std::string uri = al_contract::build_uri(b.id, base_.str(), pulse_);
        EXPECT_EQ(al_begin_dataentry_action(uri.c_str(), FORCE_CREATE_PULSE, &pctx_).code, 0);
        int op = -1;
        EXPECT_EQ(al_begin_global_action(pctx_, kIds, "", WRITE_OP, &op).code, 0);
        int    ht = 1;
        std::vector<double> t;
        for (int k = 0; k < samples; ++k) t.push_back(kT0 + k);
        int    tshape[1] = {samples};
        std::vector<int> shape = shape_with_time(samples);
        AL_EXPECT_OK(al_write_data(op, kHomogTime, "", &ht, INTEGER_DATA, 0, nullptr));
        AL_EXPECT_OK(al_write_data(op, kTimebase, kTimebase, t.data(), DOUBLE_DATA, 1, tshape));
        AL_EXPECT_OK(al_write_data(op, kTypedSignal, kTimebase, all_.data(),
                                   al_contract::DType<T>::value,
                                   static_cast<int>(shape.size()), shape.data()));
        AL_EXPECT_OK(al_end_action(op));
    }
    ~SlicedSignal() {
        if (pctx_ >= 0) {
            al_close_pulse(pctx_, CLOSE_PULSE);
            al_end_action(pctx_);
        }
    }

    // The values written for time sample k (t = kT0 + k).
    std::vector<T> sample(int k) const {
        const std::size_t per = al_contract::element_count(block_);
        return std::vector<T>(all_.begin() + k * per, all_.begin() + (k + 1) * per);
    }
    // Every value written, sample after sample.
    const std::vector<T>& all() const { return all_; }

    // Append one sample at the next time through a WRITE slice. Only the
    // dynamic leaves are written: IMAS-Python's put_slice skips static data.
    void put_slice() {
        const std::size_t per = al_contract::element_count(block_);
        const std::size_t k = all_.size() / per;
        all_ = al_contract::synth_buffer<T>(all_.size() + per);  // same prefix, one new block
        int op = -1;
        AL_ASSERT_OK(al_begin_slice_action(pctx_, kIds, WRITE_OP, UNDEFINED_TIME,
                                           UNDEFINED_INTERP, &op));
        double t = kT0 + static_cast<double>(k);
        int    tshape[1] = {1};
        std::vector<int> shape = slice_shape();
        AL_EXPECT_OK(al_write_data(op, kTimebase, kTimebase, &t, DOUBLE_DATA, 1, tshape));
        AL_EXPECT_OK(al_write_data(op, kTypedSignal, kTimebase, all_.data() + k * per,
                                   al_contract::DType<T>::value,
                                   static_cast<int>(shape.size()), shape.data()));
        AL_EXPECT_OK(al_end_action(op));
    }
    std::vector<int> slice_shape() const {
        std::vector<int> s = block_;
        s.push_back(1);
        return s;
    }

    // Slice-read the signal; returns the values and the reported shape.
    std::vector<T> slice(double time, int interp, std::vector<int>* shape) {
        const int rank = static_cast<int>(block_.size()) + 1;
        int op = -1;
        EXPECT_EQ(al_begin_slice_action(pctx_, kIds, READ_OP, time, interp, &op).code, 0);
        void* buf = nullptr;
        int   size[MAXDIM] = {0};
        EXPECT_EQ(al_read_data(op, kTypedSignal, kTimebase, &buf, al_contract::DType<T>::value,
                               rank, size).code, 0);
        shape->assign(size, size + rank);
        std::size_t n = 1;
        for (int d : *shape) n *= static_cast<std::size_t>(d);
        std::vector<T> out;
        if (buf != nullptr) out.assign(static_cast<T*>(buf), static_cast<T*>(buf) + n);
        free(buf);
        EXPECT_EQ(al_end_action(op).code, 0);
        return out;
    }

    // Time-range read of the signal (empty dtime: no resampling); returns the
    // values and the reported shape. With read_code, the status of the read is
    // returned there instead of being expected to be 0.
    std::vector<T> range(double tmin, double tmax, std::vector<double> dtime, int interp,
                         std::vector<int>* shape, int* read_code = nullptr) {
        const int rank = static_cast<int>(block_.size()) + 1;
        int op = -1;
        int dtime_shape = static_cast<int>(dtime.size());
        double none = 0.0;
        EXPECT_EQ(al_begin_timerange_action(pctx_, kIds, READ_OP, tmin, tmax,
                                            dtime.empty() ? &none : dtime.data(),
                                            &dtime_shape, interp, &op).code, 0);
        void* buf = nullptr;
        int   size[MAXDIM] = {0};
        const al_status_t s = al_read_data(op, kTypedSignal, kTimebase, &buf,
                                           al_contract::DType<T>::value, rank, size);
        if (read_code != nullptr)
            *read_code = s.code;
        else
            AL_EXPECT_OK(s);
        shape->assign(size, size + rank);
        std::vector<T> out;
        if (buf != nullptr)
            out.assign(static_cast<T*>(buf), static_cast<T*>(buf) + al_contract::element_count(*shape));
        free(buf);
        EXPECT_EQ(al_end_action(op).code, 0);
        return out;
    }

    // GLOBAL read of the signal and of its timebase; returns the values and
    // the reported shape.
    std::vector<T> global(std::vector<int>* shape, std::vector<double>* times) {
        const int rank = static_cast<int>(block_.size()) + 1;
        int op = -1;
        AL_EXPECT_OK(al_begin_global_action(pctx_, kIds, "", READ_OP, &op));
        void* buf = nullptr;
        int   size[MAXDIM] = {0};
        AL_EXPECT_OK(al_read_data(op, kTypedSignal, kTimebase, &buf, al_contract::DType<T>::value,
                                  rank, size));
        shape->assign(size, size + rank);
        std::vector<T> out;
        if (buf != nullptr)
            out.assign(static_cast<T*>(buf), static_cast<T*>(buf) + al_contract::element_count(*shape));
        free(buf);
        buf = nullptr;
        int tsize[MAXDIM] = {0};
        AL_EXPECT_OK(al_read_data(op, kTimebase, kTimebase, &buf, DOUBLE_DATA, 1, tsize));
        times->clear();
        if (buf != nullptr) times->assign(static_cast<double*>(buf), static_cast<double*>(buf) + tsize[0]);
        free(buf);
        AL_EXPECT_OK(al_end_action(op));
        return out;
    }

    std::vector<int> shape_with_time(int n) const {
        std::vector<int> s = block_;
        s.push_back(n);
        return s;
    }

private:
    al_contract::TempBase base_;
    PulseId pulse_{/*database=*/"test", /*version=*/"3", /*pulse=*/12, /*run=*/0};
    int     pctx_ = -1;
    std::vector<int> block_;
    std::vector<T> all_;
};

template <class T>
std::vector<T> midpoint(const std::vector<T>& a, const std::vector<T>& b) {
    std::vector<T> mid;
    for (std::size_t i = 0; i < a.size(); ++i) mid.push_back((a[i] + b[i]) / 2.0);
    return mid;
}

class SliceTypeMatrix : public ::testing::TestWithParam<std::tuple<CapBackend, int>> {
protected:
    // Leading (non-time) shape: rank 1 is a pure time series, rank 3 adds a
    // 2x3 block per sample.
    std::vector<int> block_shape() const {
        return std::get<1>(GetParam()) == 1 ? std::vector<int>{} : std::vector<int>{2, 3};
    }

    template <class T>
    void check(bool check_linear) {
        SlicedSignal<T> sig(std::get<0>(GetParam()), block_shape());
        std::vector<int> shape;
        EXPECT_EQ(sig.slice(1.4, CLOSEST_INTERP, &shape), sig.sample(0)) << "CLOSEST t=1.4";
        EXPECT_EQ(shape, sig.slice_shape()) << "CLOSEST t=1.4 shape";
        EXPECT_EQ(sig.slice(1.6, CLOSEST_INTERP, &shape), sig.sample(1)) << "CLOSEST t=1.6";
        EXPECT_EQ(sig.slice(1.9, PREVIOUS_INTERP, &shape), sig.sample(0)) << "PREVIOUS t=1.9";
        if (check_linear) {
            EXPECT_EQ(sig.slice(1.5, LINEAR_INTERP, &shape),
                      midpoint(sig.sample(0), sig.sample(1)))
                << "LINEAR t=1.5";
            EXPECT_EQ(shape, sig.slice_shape()) << "LINEAR t=1.5 shape";
        }
    }
};

TEST_P(SliceTypeMatrix, Integer) { check<int>(/*check_linear=*/false); }
TEST_P(SliceTypeMatrix, Double) { check<double>(/*check_linear=*/true); }
TEST_P(SliceTypeMatrix, Complex) {
    // HDF5 does not interpolate COMPLEX: see SliceKnownDefects below.
    const bool hdf5 = std::get<0>(GetParam()).id == HDF5_BACKEND;
    check<std::complex<double>>(/*check_linear=*/!hdf5);
}

INSTANTIATE_TEST_SUITE_P(
    Backends, SliceTypeMatrix,
    ::testing::Combine(::testing::ValuesIn(kSliceBackends), ::testing::Values(1, 3)),
    [](const ::testing::TestParamInfo<std::tuple<CapBackend, int>>& info) {
        return std::string(std::get<0>(info.param).name) + "_Rank" +
               std::to_string(std::get<1>(info.param));
    });

// ---------------------------------------------------------------------------
// put, then put_slice: the common HLI path. A GLOBAL put of one sample, then
// two put_slices of one sample each. Every sample must read back alone through
// SLICE_OP, and all three through GLOBAL_OP. The slice reads come first: on
// Memory, a GLOBAL read of data held only as slices merges them first
// (ALData::prependData), so a later slice read would not see that state.
// ---------------------------------------------------------------------------
class PutSliceMatrix : public ::testing::TestWithParam<std::tuple<CapBackend, int>> {
protected:
    template <class T>
    void check() {
        const bool rank1 = std::get<1>(GetParam()) == 1;
        SlicedSignal<T> sig(std::get<0>(GetParam()),
                            rank1 ? std::vector<int>{} : std::vector<int>{2, 3}, /*samples=*/1);
        ASSERT_NO_FATAL_FAILURE(sig.put_slice());
        ASSERT_NO_FATAL_FAILURE(sig.put_slice());
        std::vector<int> shape;
        for (int k = 0; k < 3; ++k) {
            const double t = kT0 + k;
            EXPECT_EQ(sig.slice(t, CLOSEST_INTERP, &shape), sig.sample(k)) << "SLICE t=" << t;
            EXPECT_EQ(shape, sig.slice_shape()) << "SLICE t=" << t << " shape";
        }
        std::vector<double> times;
        EXPECT_EQ(sig.global(&shape, &times), sig.all()) << "GLOBAL values";
        EXPECT_EQ(shape, sig.shape_with_time(3)) << "GLOBAL shape";
        EXPECT_EQ(times, (std::vector<double>{kT0, kT0 + 1, kT0 + 2})) << "GLOBAL times";
    }
};

TEST_P(PutSliceMatrix, Integer) { check<int>(); }
TEST_P(PutSliceMatrix, Double) { check<double>(); }
TEST_P(PutSliceMatrix, Complex) { check<std::complex<double>>(); }

INSTANTIATE_TEST_SUITE_P(
    Backends, PutSliceMatrix,
    ::testing::Combine(::testing::ValuesIn(kSliceBackends), ::testing::Values(1, 3)),
    [](const ::testing::TestParamInfo<std::tuple<CapBackend, int>>& info) {
        return std::string(std::get<0>(info.param).name) + "_Rank" +
               std::to_string(std::get<1>(info.param));
    });

// ---------------------------------------------------------------------------
// Time-range reads across data types and ranks (HDF5, the only backend that
// accepts TIMERANGE_OP). A window keeps the leading dimensions and selects
// whole time samples; resampling onto {1.4, 1.6} (CLOSEST) gives both samples
// back, onto {1.0, 1.5, 2.0} or with a 0.5 step (LINEAR) adds the midpoint. Three cases are
// known defects and only checked in TimeRangeKnownDefects: a window that
// starts after the first sample at rank > 1, and resampling INTEGER or
// COMPLEX data.
// ---------------------------------------------------------------------------
class TimeRangeTypeMatrix : public ::testing::TestWithParam<int> {
protected:
    template <class T>
    void check(bool check_resampling) {
        const bool rank1 = GetParam() == 1;
        SlicedSignal<T> sig(kBackends[0], rank1 ? std::vector<int>{} : std::vector<int>{2, 3});
        std::vector<int> shape;
        std::vector<T>   both = sig.sample(0);
        const std::vector<T> s1 = sig.sample(1);
        both.insert(both.end(), s1.begin(), s1.end());

        EXPECT_EQ(sig.range(kT0, kT1, {}, UNDEFINED_INTERP, &shape), both) << "whole window";
        EXPECT_EQ(shape, sig.shape_with_time(2)) << "whole window shape";
        if (rank1) {
            EXPECT_EQ(sig.range(1.5, kT1, {}, UNDEFINED_INTERP, &shape), s1) << "upper half window";
            EXPECT_EQ(shape, sig.shape_with_time(1)) << "upper half window shape";
        }
        if (check_resampling) {
            EXPECT_EQ(sig.range(kT0, kT1, {1.4, 1.6}, CLOSEST_INTERP, &shape), both)
                << "CLOSEST onto 2 points";
            EXPECT_EQ(shape, sig.shape_with_time(2)) << "CLOSEST onto 2 points shape";
            std::vector<T> want = sig.sample(0);
            const std::vector<T> mid = midpoint(sig.sample(0), s1);
            want.insert(want.end(), mid.begin(), mid.end());
            want.insert(want.end(), s1.begin(), s1.end());
            EXPECT_EQ(sig.range(kT0, kT1, {1.0, 1.5, 2.0}, LINEAR_INTERP, &shape), want)
                << "LINEAR onto 3 points";
            EXPECT_EQ(shape, sig.shape_with_time(3)) << "LINEAR onto 3 points shape";
            EXPECT_EQ(sig.range(kT0, kT1, {0.5}, LINEAR_INTERP, &shape), want)
                << "LINEAR with a 0.5 step";
            EXPECT_EQ(shape, sig.shape_with_time(3)) << "LINEAR with a 0.5 step shape";
        }
    }
};

TEST_P(TimeRangeTypeMatrix, Integer) { check<int>(/*check_resampling=*/false); }
TEST_P(TimeRangeTypeMatrix, Double) { check<double>(/*check_resampling=*/true); }
TEST_P(TimeRangeTypeMatrix, Complex) { check<std::complex<double>>(/*check_resampling=*/false); }

INSTANTIATE_TEST_SUITE_P(
    Hdf5, TimeRangeTypeMatrix, ::testing::Values(1, 3),
    [](const ::testing::TestParamInfo<int>& info) {
        return "Rank" + std::to_string(info.param);
    });

// ---------------------------------------------------------------------------
// HDF5 time-range reads — KNOWN DEFECTS.
// ---------------------------------------------------------------------------
// Three defects, all present in develop. The pair DISABLED_ + tripwire is
// used where today's behavior is stable; where it is undefined behavior
// (heap overflow, null pointer), only the DISABLED_ correct contract is kept.

// Rank > 1, window starting after the first sample: status 0 and the right
// shape, but wrong values. HDF5HsSelectionReader::setHyperSlabs sets the
// window start (time_range.tmin_index) as the offset of every non-AoS
// dimension instead of the time dimension only, so the leading dimensions
// are shifted and the buffer is only partly filled: 2 of the 6 values are
// written, the rest is left uninitialized.
std::vector<double> hdf5_rank3_upper_half_window(std::vector<double>* expected,
                                                 std::vector<int>* shape,
                                                 std::vector<int>* expected_shape) {
    SlicedSignal<double> sig(kBackends[0], {2, 3});
    *expected = sig.sample(1);
    *expected_shape = sig.shape_with_time(1);
    return sig.range(1.5, kT1, {}, UNDEFINED_INTERP, shape);
}

TEST(TimeRangeKnownDefects, DISABLED_Rank3WindowAfterFirstSampleKeepsValues) {
    std::vector<double> expected;
    std::vector<int>    shape, expected_shape;
    EXPECT_EQ(hdf5_rank3_upper_half_window(&expected, &shape, &expected_shape), expected)
        << "a window must select whole time samples at any rank";
    EXPECT_EQ(shape, expected_shape);
}

// Tripwire: only the stable part is pinned (the shape, and the first value,
// which is always read from the wrong place); the uninitialized values are
// never compared.
TEST(TimeRangeKnownDefects, Rank3WindowAfterFirstSampleCurrentlyReturnsWrongValues) {
    std::vector<double> expected;
    std::vector<int>    shape, expected_shape;
    const std::vector<double> got = hdf5_rank3_upper_half_window(&expected, &shape, &expected_shape);
    EXPECT_EQ(shape, expected_shape);
    ASSERT_EQ(got.size(), expected.size());
    EXPECT_NE(got[0], expected[0])
        << "HDF5 now returns the right values — enable "
           "TimeRangeKnownDefects.DISABLED_Rank3WindowAfterFirstSampleKeepsValues "
           "(HDF5HsSelectionReader::setHyperSlabs offset every dimension)";
}

// INTEGER resampling, no tripwire: DataInterpolation::interpolate_with_resampling
// copies each resampled sample with time_slice_shape * sizeof(double) bytes
// whatever the type, so an INTEGER sample overflows its heap buffer. At rank 1
// the overflow is silent outside a sanitizer build; at rank 3, used here, it
// aborts the process (glibc heap check), so the test fails in every build.
TEST(TimeRangeKnownDefects, DISABLED_IntegerResamplingKeepsSamples) {
    SlicedSignal<int> sig(kBackends[0], {2, 3});
    std::vector<int> shape;
    std::vector<int> want = sig.sample(0);
    const std::vector<int> s1 = sig.sample(1);
    want.insert(want.end(), s1.begin(), s1.end());
    EXPECT_EQ(sig.range(kT0, kT1, {1.4, 1.6}, CLOSEST_INTERP, &shape), want);
    EXPECT_EQ(shape, sig.shape_with_time(2));
}

// COMPLEX resampling: interpolate_with_resampling has no COMPLEX case. With
// CLOSEST or PREVIOUS the result pointers are never assigned and the copy
// crashes (no tripwire). With LINEAR the read fails with BACKEND_ERR and the
// misleading "Exactly 2 slices are required for LINEAR_INTERP interpolation
// mode."; the exception skips the free of the read buffer, which
// LeakSanitizer reports for the tripwire below (48 bytes, library side).
TEST(TimeRangeKnownDefects, DISABLED_ComplexClosestResamplingKeepsSamples) {
    SlicedSignal<std::complex<double>> sig(kBackends[0], {});
    std::vector<int> shape;
    EXPECT_EQ(sig.range(kT0, kT1, {1.4, 1.6}, CLOSEST_INTERP, &shape),
              (std::vector<std::complex<double>>{sig.sample(0)[0], sig.sample(1)[0]}));
}

TEST(TimeRangeKnownDefects, DISABLED_ComplexLinearResamplingInterpolates) {
    SlicedSignal<std::complex<double>> sig(kBackends[0], {});
    std::vector<int> shape;
    const std::vector<std::complex<double>> s0 = sig.sample(0), s1 = sig.sample(1);
    EXPECT_EQ(sig.range(kT0, kT1, {1.0, 1.5, 2.0}, LINEAR_INTERP, &shape),
              (std::vector<std::complex<double>>{s0[0], (s0[0] + s1[0]) / 2.0, s1[0]}));
}

TEST(TimeRangeKnownDefects, ComplexLinearResamplingCurrentlyFails) {
    SlicedSignal<std::complex<double>> sig(kBackends[0], {});
    std::vector<int> shape;
    int code = 0;
    EXPECT_TRUE(sig.range(kT0, kT1, {1.0, 1.5, 2.0}, LINEAR_INTERP, &shape, &code).empty());
    EXPECT_EQ(code, BACKEND_ERR)
        << "HDF5 no longer refuses LINEAR resampling of COMPLEX data — enable "
           "TimeRangeKnownDefects.DISABLED_ComplexLinearResamplingInterpolates "
           "(interpolate_with_resampling had no COMPLEX case)";
}

// ===========================================================================
// Slice reads of a dynamic AoS.
// ===========================================================================
// A dynamic AoS (timebase "time", one "time" leaf per element) written with a
// GLOBAL write; a slice read must open it with size 1 and give back the
// element selected by the interpolation mode, with all its leaves.
// The timebase follows IMAS-Python (imas/backends/imas_core/db_entry_helpers.py):
// "<aos>/time" from the IDS root, overridden to "/time" in homogeneous time
// mode, as here. A bare "time" is not what the HLI sends, and Memory's slice
// path rejects it (MemoryBackend::prepareSlice strips the AoS prefix).
constexpr const char* kDynAos = "slices";
constexpr const char* kDynAosTimebase = "/time";

struct DynAosElement {
    double              val;
    std::vector<double> arr;
};

// Element k is stored at t = kT0 + k.
const DynAosElement kDynElements[3] = {
    {10.0, {1.0, 2.0, 3.0}}, {20.0, {5.0, 6.0, 7.0}}, {30.0, {9.0, 10.0, 11.0}}};

class SliceDynamicAos : public ::testing::TestWithParam<CapBackend> {
protected:
    al_contract::TempBase base_;
    PulseId pulse_{/*database=*/"test", /*version=*/"3", /*pulse=*/12, /*run=*/0};
    int     pctx_ = -1;

    void SetUp() override {
        ASSERT_NO_FATAL_FAILURE(open());
        ASSERT_NO_FATAL_FAILURE(write(/*slice=*/false, 0, 2));
    }
    void TearDown() override {
        if (pctx_ >= 0) {
            al_close_pulse(pctx_, CLOSE_PULSE);
            al_end_action(pctx_);
        }
    }

    void open() {
        const CapBackend& b = GetParam();
        if (b.on_disk) base_.make_legacy_tree(pulse_);
        const std::string uri = al_contract::build_uri(b.id, base_.str(), pulse_);
        ASSERT_EQ(al_begin_dataentry_action(uri.c_str(), FORCE_CREATE_PULSE, &pctx_).code, 0);
    }

    // Write elements [first, first + n) of kDynElements, through a GLOBAL put
    // (with homogeneous_time) or a put_slice (dynamic leaves only).
    void write(bool slice, int first, int n) {
        int op = -1;
        if (slice) {
            AL_ASSERT_OK(al_begin_slice_action(pctx_, kIds, WRITE_OP, UNDEFINED_TIME,
                                               UNDEFINED_INTERP, &op));
        } else {
            AL_ASSERT_OK(al_begin_global_action(pctx_, kIds, "", WRITE_OP, &op));
            int ht = 1;
            AL_EXPECT_OK(al_write_data(op, kHomogTime, "", &ht, INTEGER_DATA, 0, nullptr));
        }
        std::vector<double> tt;
        for (int i = 0; i < n; ++i) tt.push_back(kT0 + first + i);
        int tsh[1] = {n};
        AL_EXPECT_OK(al_write_data(op, kTimebase, kTimebase, tt.data(), DOUBLE_DATA, 1, tsh));
        int size = n;
        int aos = -1;
        AL_ASSERT_OK(al_begin_arraystruct_action(op, kDynAos, kDynAosTimebase, &size, &aos));
        for (int i = 0; i < n; ++i) {
            const DynAosElement& e = kDynElements[first + i];
            AL_EXPECT_OK(al_contract::write_data<double>(aos, "time", {}, {tt[i]}));
            AL_EXPECT_OK(al_contract::write_data<double>(aos, "val", {}, {e.val}));
            AL_EXPECT_OK(al_contract::write_data<double>(aos, "arr", {3}, e.arr));
            if (i + 1 < n) AL_EXPECT_OK(al_iterate_over_arraystruct(aos, 1));
        }
        AL_EXPECT_OK(al_end_action(aos));
        AL_ASSERT_OK(al_end_action(op));
    }

    // Slice-read the AoS; returns its reported size and the single element.
    int slice(double time, int interp, double* elt_time, DynAosElement* elt) {
        int op = -1;
        EXPECT_EQ(al_begin_slice_action(pctx_, kIds, READ_OP, time, interp, &op).code, 0);
        int size = -1;
        int aos = -1;
        AL_EXPECT_OK(al_begin_arraystruct_action(op, kDynAos, kDynAosTimebase, &size, &aos));
        if (size >= 1) {
            std::vector<int> shape;
            std::vector<double> v;
            AL_EXPECT_OK(al_contract::read_data<double>(aos, "time", 0, &shape, &v));
            *elt_time = v.empty() ? -1.0 : v[0];
            AL_EXPECT_OK(al_contract::read_data<double>(aos, "val", 0, &shape, &v));
            elt->val = v.empty() ? -1.0 : v[0];
            AL_EXPECT_OK(al_contract::read_data<double>(aos, "arr", 1, &shape, &elt->arr));
        }
        if (aos != 0) al_end_action(aos);
        EXPECT_EQ(al_end_action(op).code, 0);
        return size;
    }
};

TEST_P(SliceDynamicAos, ClosestAndPreviousSelectTheWholeElement) {
    const struct {
        double time;
        int    interp;
        int    want;
    } cases[] = {{1.4, CLOSEST_INTERP, 0}, {1.6, CLOSEST_INTERP, 1},
                 {1.9, PREVIOUS_INTERP, 0}, {2.0, PREVIOUS_INTERP, 1}};
    for (const auto& c : cases) {
        double et = -1.0;
        DynAosElement e{};
        const std::string where = "t=" + std::to_string(c.time) + " interp=" + std::to_string(c.interp);
        EXPECT_EQ(slice(c.time, c.interp, &et, &e), 1) << where << " AoS size";
        EXPECT_EQ(et, c.want == 0 ? kT0 : kT1) << where << " element time";
        EXPECT_EQ(e.val, kDynElements[c.want].val) << where << " val";
        EXPECT_EQ(e.arr, kDynElements[c.want].arr) << where << " arr";
    }
}

TEST_P(SliceDynamicAos, LinearInterpolatesEveryLeaf) {
    double et = -1.0;
    DynAosElement e{};
    EXPECT_EQ(slice(1.5, LINEAR_INTERP, &et, &e), 1) << "AoS size";
    EXPECT_EQ(et, 1.5) << "element time";
    EXPECT_EQ(e.val, 15.0) << "val";
    EXPECT_EQ(e.arr, (std::vector<double>{3.0, 4.0, 5.0})) << "arr";
}

INSTANTIATE_TEST_SUITE_P(
    Backends, SliceDynamicAos, ::testing::ValuesIn(kSliceBackends),
    [](const ::testing::TestParamInfo<CapBackend>& info) {
        return std::string(info.param.name);
    });

// put, then put_slice, of a dynamic AoS (the HLI time_slice pattern): one
// element through a GLOBAL put, then one element per put_slice. Slice reads
// first, then the whole AoS through GLOBAL_OP, as in PutSliceMatrix.
class PutSliceDynamicAos : public SliceDynamicAos {
protected:
    void SetUp() override {
        ASSERT_NO_FATAL_FAILURE(open());
        ASSERT_NO_FATAL_FAILURE(write(/*slice=*/false, 0, 1));
        ASSERT_NO_FATAL_FAILURE(write(/*slice=*/true, 1, 1));
        ASSERT_NO_FATAL_FAILURE(write(/*slice=*/true, 2, 1));
    }
};

TEST_P(PutSliceDynamicAos, EachElementReadsBackAloneThenAllTogether) {
    for (int k = 0; k < 3; ++k) {
        const double t = kT0 + k;
        double et = -1.0;
        DynAosElement e{};
        EXPECT_EQ(slice(t, CLOSEST_INTERP, &et, &e), 1) << "SLICE t=" << t << " AoS size";
        EXPECT_EQ(et, t) << "SLICE t=" << t << " element time";
        EXPECT_EQ(e.val, kDynElements[k].val) << "SLICE t=" << t << " val";
        EXPECT_EQ(e.arr, kDynElements[k].arr) << "SLICE t=" << t << " arr";
    }

    int op = -1;
    AL_ASSERT_OK(al_begin_global_action(pctx_, kIds, "", READ_OP, &op));
    int size = -1;
    int aos = -1;
    AL_EXPECT_OK(al_begin_arraystruct_action(op, kDynAos, kDynAosTimebase, &size, &aos));
    EXPECT_EQ(size, 3) << "GLOBAL AoS size";
    for (int i = 0; i < size && i < 3; ++i) {
        std::vector<int>    shape;
        std::vector<double> v;
        AL_EXPECT_OK(al_contract::read_data<double>(aos, "time", 0, &shape, &v));
        EXPECT_EQ(v, std::vector<double>{kT0 + i}) << "GLOBAL element " << i << " time";
        AL_EXPECT_OK(al_contract::read_data<double>(aos, "val", 0, &shape, &v));
        EXPECT_EQ(v, std::vector<double>{kDynElements[i].val}) << "GLOBAL element " << i << " val";
        AL_EXPECT_OK(al_contract::read_data<double>(aos, "arr", 1, &shape, &v));
        EXPECT_EQ(v, kDynElements[i].arr) << "GLOBAL element " << i << " arr";
        if (i + 1 < size) AL_EXPECT_OK(al_iterate_over_arraystruct(aos, 1));
    }
    if (aos != 0) al_end_action(aos);
    EXPECT_EQ(al_end_action(op).code, 0);
}

INSTANTIATE_TEST_SUITE_P(
    Backends, PutSliceDynamicAos, ::testing::ValuesIn(kSliceBackends),
    [](const ::testing::TestParamInfo<CapBackend>& info) {
        return std::string(info.param.name);
    });

// ---------------------------------------------------------------------------
// HDF5 LINEAR slice of a COMPLEX signal — KNOWN DEFECT.
// ---------------------------------------------------------------------------
// DataInterpolation::interpolate has LINEAR cases for INTEGER, DOUBLE and
// CHAR but none for COMPLEX, so the lower sample comes back unchanged, with
// status 0. Memory interpolates it.
std::vector<std::complex<double>> hdf5_complex_linear_midpoint_read(
    std::vector<std::complex<double>>* lower, std::vector<std::complex<double>>* expected) {
    SlicedSignal<std::complex<double>> sig(kSliceBackends[0], {});
    *lower = sig.sample(0);
    *expected = midpoint(sig.sample(0), sig.sample(1));
    std::vector<int> shape;
    return sig.slice(1.5, LINEAR_INTERP, &shape);
}

TEST(SliceKnownDefects, DISABLED_Hdf5ComplexLinearInterpolates) {
    std::vector<std::complex<double>> lower, expected;
    EXPECT_EQ(hdf5_complex_linear_midpoint_read(&lower, &expected), expected)
        << "a LINEAR slice must interpolate COMPLEX data like DOUBLE";
}

TEST(SliceKnownDefects, Hdf5ComplexLinearCurrentlyReturnsLowerSample) {
    std::vector<std::complex<double>> lower, expected;
    EXPECT_EQ(hdf5_complex_linear_midpoint_read(&lower, &expected), lower)
        << "HDF5 now interpolates COMPLEX in a LINEAR slice — enable "
           "SliceKnownDefects.DISABLED_Hdf5ComplexLinearInterpolates "
           "(DataInterpolation::interpolate had no COMPLEX case)";
}

// ===========================================================================
// HDF5-only positive detail: slice interpolation modes + timerange resampling.
// ===========================================================================
// These carry the real interpolation oracle (CLOSEST / PREVIOUS / LINEAR and the
// with/without-dtime timerange forms). They run only on the
// one always-on backend that supports interpolation; the paired-negative half is
// already covered by CapabilityMatrix above.
class Hdf5TimeDependent : public ::testing::Test {
protected:
    al_contract::TempBase base_;
    PulseId pulse_{/*database=*/"test", /*version=*/"3", /*pulse=*/12, /*run=*/0};
    int     pctx_ = -1;

    void SetUp() override {
        base_.make_legacy_tree(pulse_);
        const std::string uri = al_contract::build_uri(HDF5_BACKEND, base_.str(), pulse_);
        ASSERT_FALSE(uri.empty());
        ASSERT_EQ(al_begin_dataentry_action(uri.c_str(), FORCE_CREATE_PULSE, &pctx_).code, 0);
        ASSERT_TRUE(seed_signal(pctx_));
    }
    void TearDown() override {
        if (pctx_ >= 0) {
            al_close_pulse(pctx_, CLOSE_PULSE);
            al_end_action(pctx_);
        }
    }

    double slice_read(double time, int interp) {
        int op = -1;
        EXPECT_EQ(al_begin_slice_action(pctx_, kIds, READ_OP, time, interp, &op).code, 0);
        double val = -1.0;
        EXPECT_EQ(read_slice_value(op, &val).code, 0);
        EXPECT_EQ(al_end_action(op).code, 0);
        return val;
    }
};

TEST_F(Hdf5TimeDependent, TimeRangeReadWithoutResampling) {
    int         op = -1;
    double      dtime = 0.0;
    int         dtime_shape = 0;  // no resampling
    ASSERT_EQ(al_begin_timerange_action(pctx_, kIds, READ_OP, kT0, kT1, &dtime,
                                        &dtime_shape, UNDEFINED_INTERP, &op).code, 0);
    void* buf = nullptr;
    int   size[MAXDIM] = {0};
    ASSERT_EQ(al_read_data(op, kSignal, kTimebase, &buf, DOUBLE_DATA, 1, size).code, 0);
    ASSERT_EQ(size[0], 2);
    EXPECT_EQ(static_cast<double*>(buf)[0], kV0);
    EXPECT_EQ(static_cast<double*>(buf)[1], kV1);
    free(buf);
    EXPECT_EQ(al_end_action(op).code, 0);
}

TEST_F(Hdf5TimeDependent, TimeRangeReadWithResampling) {
    // Resample onto an explicit 3-point grid; LINEAR fills the new midpoint.
    int    op = -1;
    double grid[3]  = {1.0, 1.5, 2.0};
    int    grid_len = 3;
    ASSERT_EQ(al_begin_timerange_action(pctx_, kIds, READ_OP, kT0, kT1, grid,
                                        &grid_len, LINEAR_INTERP, &op).code, 0);
    void* buf = nullptr;
    int   size[MAXDIM] = {0};
    ASSERT_EQ(al_read_data(op, kSignal, kTimebase, &buf, DOUBLE_DATA, 1, size).code, 0);
    ASSERT_EQ(size[0], 3) << "resampled onto the 3-point target grid";
    EXPECT_EQ(static_cast<double*>(buf)[0], kV0);
    EXPECT_EQ(static_cast<double*>(buf)[1], (kV0 + kV1) / 2.0);
    EXPECT_EQ(static_cast<double*>(buf)[2], kV1);
    free(buf);
    EXPECT_EQ(al_end_action(op).code, 0);
}

// ===========================================================================
// HDF5 time-range window bounds.
// ===========================================================================
// Four stored samples, t = {1, 2, 3, 4} -> v = {10, 20, 30, 40}, so a window
// can start, end or fall strictly between stored times.
class Hdf5TimeRangeBounds : public ::testing::Test {
protected:
    al_contract::TempBase base_;
    PulseId pulse_{/*database=*/"test", /*version=*/"3", /*pulse=*/12, /*run=*/0};
    int     pctx_ = -1;

    void SetUp() override {
        base_.make_legacy_tree(pulse_);
        const std::string uri = al_contract::build_uri(HDF5_BACKEND, base_.str(), pulse_);
        ASSERT_EQ(al_begin_dataentry_action(uri.c_str(), FORCE_CREATE_PULSE, &pctx_).code, 0);
        int op = -1;
        ASSERT_EQ(al_begin_global_action(pctx_, kIds, "", WRITE_OP, &op).code, 0);
        int    ht = 1;
        double t[4] = {1.0, 2.0, 3.0, 4.0};
        double v[4] = {10.0, 20.0, 30.0, 40.0};
        int    shape[1] = {4};
        AL_EXPECT_OK(al_write_data(op, kHomogTime, "", &ht, INTEGER_DATA, 0, nullptr));
        AL_EXPECT_OK(al_write_data(op, kTimebase, kTimebase, t, DOUBLE_DATA, 1, shape));
        AL_EXPECT_OK(al_write_data(op, kSignal, kTimebase, v, DOUBLE_DATA, 1, shape));
        AL_ASSERT_OK(al_end_action(op));
    }
    void TearDown() override {
        if (pctx_ >= 0) {
            al_close_pulse(pctx_, CLOSE_PULSE);
            al_end_action(pctx_);
        }
    }

    // Time-range read of the signal and of the timebase; an empty dtime means
    // no resampling.
    void range(double tmin, double tmax, std::vector<double> dtime, int interp,
               std::vector<double>* values, std::vector<double>* times) {
        int op = -1;
        int dtime_shape = static_cast<int>(dtime.size());
        double none = 0.0;
        AL_ASSERT_OK(al_begin_timerange_action(pctx_, kIds, READ_OP, tmin, tmax,
                                               dtime.empty() ? &none : dtime.data(),
                                               &dtime_shape, interp, &op));
        read_1d(op, kSignal, values);
        read_1d(op, kTimebase, times);
        EXPECT_EQ(al_end_action(op).code, 0);
    }

private:
    static void read_1d(int op, const char* path, std::vector<double>* out) {
        void* buf = nullptr;
        int   size[MAXDIM] = {0};
        AL_EXPECT_OK(al_read_data(op, path, kTimebase, &buf, DOUBLE_DATA, 1, size));
        out->clear();
        if (buf != nullptr) out->assign(static_cast<double*>(buf), static_cast<double*>(buf) + size[0]);
        free(buf);
    }
};

// Without resampling both bounds are inclusive.
TEST_F(Hdf5TimeRangeBounds, WindowWithoutResamplingIsInclusive) {
    const struct {
        double              tmin, tmax;
        std::vector<double> want;
    } cases[] = {
        {2.0, 3.0, {20.0, 30.0}},                // bounds on stored times
        {1.5, 3.5, {20.0, 30.0}},                // bounds between stored times
        {2.0, 2.0, {20.0}},                      // zero-width window on a stored time
        {0.0, 10.0, {10.0, 20.0, 30.0, 40.0}},   // wider than the data
        {1.0, 4.0, {10.0, 20.0, 30.0, 40.0}},    // exactly the data
    };
    for (const auto& c : cases) {
        std::vector<double> v, t;
        range(c.tmin, c.tmax, {}, UNDEFINED_INTERP, &v, &t);
        EXPECT_EQ(v, c.want) << "[" << c.tmin << ", " << c.tmax << "] values";
        std::vector<double> want_t;
        for (double x : c.want) want_t.push_back(x / 10.0);
        EXPECT_EQ(t, want_t) << "[" << c.tmin << ", " << c.tmax << "] times";
    }
}

// A window that holds no stored time returns no data. A window that ends
// before the first stored time is a known defect, see
// DISABLED_WindowBeforeFirstTimeIsEmpty below.
TEST_F(Hdf5TimeRangeBounds, WindowWithoutStoredTimeIsEmpty) {
    const struct {
        double tmin, tmax;
    } cases[] = {{2.2, 2.8}, {5.0, 6.0}};
    for (const auto& c : cases) {
        std::vector<double> v, t;
        range(c.tmin, c.tmax, {}, UNDEFINED_INTERP, &v, &t);
        EXPECT_TRUE(v.empty()) << "[" << c.tmin << ", " << c.tmax << "] values";
        EXPECT_TRUE(t.empty()) << "[" << c.tmin << ", " << c.tmax << "] times";
    }
}

// KNOWN DEFECT, no tripwire. For a window that ends before the first stored
// time, DataInterpolation::getTimeRangeIndices searches tmax with a size_t
// index running down "while i >= 0", which is always true: it wraps around
// and reads before the time vector (heap-buffer-overflow under ASan). The
// read happens to return no data, but that result is undefined behavior,
// so there is nothing stable for a tripwire to pin. This test is red only in
// the sanitizer build (preset `sanitize`): a green run elsewhere proves nothing.
TEST_F(Hdf5TimeRangeBounds, DISABLED_WindowBeforeFirstTimeIsEmpty) {
    std::vector<double> v, t;
    range(0.0, 0.5, {}, UNDEFINED_INTERP, &v, &t);
    EXPECT_TRUE(v.empty());
}

// LINEAR resampling onto a grid whose last point is the last stored time.
TEST_F(Hdf5TimeRangeBounds, LinearGridEndingOnLastStoredTime) {
    std::vector<double> v, t;
    range(3.0, 4.0, {3.0, 3.5, 4.0}, LINEAR_INTERP, &v, &t);
    EXPECT_EQ(v, (std::vector<double>{30.0, 35.0, 40.0}));
    EXPECT_EQ(t, (std::vector<double>{3.0, 3.5, 4.0}));
}

// LINEAR resampling with a fixed step, from tmin to tmax inclusive.
TEST_F(Hdf5TimeRangeBounds, LinearFixedStepEndingOnLastStoredTime) {
    std::vector<double> v, t;
    range(3.0, 4.0, {0.5}, LINEAR_INTERP, &v, &t);
    EXPECT_EQ(v, (std::vector<double>{30.0, 35.0, 40.0}));
    EXPECT_EQ(t, (std::vector<double>{3.0, 3.5, 4.0}));
}

// A fixed step that does not divide the window: the grid starts at tmin and
// stops at the last point not after tmax (1.0, 1.8, 2.6, 3.4; 4.2 > 4.0).
TEST_F(Hdf5TimeRangeBounds, FixedStepStopsAtOrBeforeTmax) {
    std::vector<double> v, t;
    range(1.0, 4.0, {0.8}, LINEAR_INTERP, &v, &t);
    const std::vector<double> want_t = {1.0, 1.8, 2.6, 3.4};
    ASSERT_EQ(t.size(), want_t.size());
    ASSERT_EQ(v.size(), want_t.size());
    for (std::size_t i = 0; i < want_t.size(); ++i) {
        EXPECT_NEAR(t[i], want_t[i], 1e-12) << "time " << i;
        EXPECT_NEAR(v[i], 10.0 * want_t[i], 1e-9) << "value " << i;
    }
}

// Fixed-step edge cases: a step larger than the window, equal to it, and a
// zero-width window.
TEST_F(Hdf5TimeRangeBounds, FixedStepEdgeCases) {
    const struct {
        double              tmin, tmax, step;
        std::vector<double> want_t;
    } cases[] = {
        {2.0, 3.0, 5.0, {2.0}},
        {2.0, 3.0, 1.0, {2.0, 3.0}},
        {2.0, 2.0, 0.5, {2.0}},
    };
    for (const auto& c : cases) {
        std::vector<double> v, t;
        range(c.tmin, c.tmax, {c.step}, LINEAR_INTERP, &v, &t);
        std::vector<double> want_v;
        for (double x : c.want_t) want_v.push_back(10.0 * x);
        const std::string where = "[" + std::to_string(c.tmin) + ", " + std::to_string(c.tmax) +
                                  "] step " + std::to_string(c.step);
        EXPECT_EQ(t, c.want_t) << where << " times";
        EXPECT_EQ(v, want_v) << where << " values";
    }
}

// With a target grid, the grid sets the range: tmin and tmax are replaced by
// its first and last points (DataInterpolation::getTimeRangeIndices).
TEST_F(Hdf5TimeRangeBounds, TargetGridOverridesWindow) {
    std::vector<double> v, t;
    range(2.0, 3.0, {1.0, 4.0}, LINEAR_INTERP, &v, &t);
    EXPECT_EQ(v, (std::vector<double>{10.0, 40.0}));
    EXPECT_EQ(t, (std::vector<double>{1.0, 4.0}));
}

// Resampling onto a non-uniform grid, in each interpolation mode.
TEST_F(Hdf5TimeRangeBounds, NonUniformGridInEachMode) {
    const std::vector<double> grid = {1.0, 1.4, 2.6, 4.0};
    const struct {
        int                 interp;
        std::vector<double> want;
    } cases[] = {
        {CLOSEST_INTERP, {10.0, 10.0, 30.0, 40.0}},
        {PREVIOUS_INTERP, {10.0, 10.0, 20.0, 40.0}},
        {LINEAR_INTERP, {10.0, 14.0, 26.0, 40.0}},
    };
    for (const auto& c : cases) {
        std::vector<double> v, t;
        range(1.0, 4.0, grid, c.interp, &v, &t);
        ASSERT_EQ(v.size(), c.want.size()) << "interp=" << c.interp;
        for (std::size_t i = 0; i < v.size(); ++i)
            EXPECT_DOUBLE_EQ(v[i], c.want[i]) << "interp=" << c.interp << " t=" << grid[i];
        EXPECT_EQ(t, grid) << "interp=" << c.interp << " times";
    }
}

// A slice READ with UNDEFINED_INTERP is a documented refusal (an interp mode is
// required for reads). Pins the CONTEXT_ERR contract (OperationContext ctor).
TEST_F(Hdf5TimeDependent, SliceReadWithoutInterpModeIsRejected) {
    int op = -1;
    al_status_t s = al_begin_slice_action(pctx_, kIds, READ_OP, 1.5, UNDEFINED_INTERP, &op);
    EXPECT_NE(s.code, 0) << "a slice read without an interp mode must be refused";
    EXPECT_EQ(s.code, CONTEXT_ERR) << "documented refusal: 'Missing interpmode'";
}

// ===========================================================================
// Slice append via UNDEFINED_TIME — KNOWN DEFECT.
// ===========================================================================
// Slices are appended or replaced via UNDEFINED_TIME. On HDF5 the first
// put_slice on an empty IDS loses its scalar and rank-1 leaves (the timebase
// and homogeneous_time included) while write buffering is on, the default.
// HDF5EventsHandler::beginAction switches the writer to GLOBAL mode when no
// homogeneous_time is stored yet (call_put_required), so those leaves go to the
// writer's buffers (rank > 1 is never buffered); then
// HDF5EventsHandler::endAction flushes them (write_buffers) only for a
// GLOBAL_OP operation, and drops them. The slot keeps the dataset fill value
// (-9.0E40, our kEmptyDouble, set by HDF5DataSetHandler::create) and the next
// put_slices land after it. The reads go through GLOBAL_OP, which returns every
// slot; a time-range window, or a slice read, would hide the lost one. The
// correct contract is asserted (as an expected-fail) with a current-behavior
// tripwire.
// IMAS-Python does not take this path: its put_slice on an empty IDS becomes a
// whole put. The working path (put, then put_slice) is Backends/PutSliceMatrix.
class Hdf5SliceAppend : public ::testing::Test {
protected:
    al_contract::TempBase base_;
    PulseId pulse_{/*database=*/"test", /*version=*/"3", /*pulse=*/12, /*run=*/0};
    int     pctx_ = -1;

    void SetUp() override {
        base_.make_legacy_tree(pulse_);
        const std::string uri = al_contract::build_uri(HDF5_BACKEND, base_.str(), pulse_);
        ASSERT_FALSE(uri.empty());
        ASSERT_EQ(al_begin_dataentry_action(uri.c_str(), FORCE_CREATE_PULSE, &pctx_).code, 0);
    }
    void TearDown() override {
        if (pctx_ >= 0) {
            al_close_pulse(pctx_, CLOSE_PULSE);
            al_end_action(pctx_);
        }
    }

    // One sample appended through a WRITE slice with UNDEFINED_TIME.
    void put_slice(double t, double v, bool with_homog_time) {
        int op = -1;
        ASSERT_EQ(al_begin_slice_action(pctx_, kIds, WRITE_OP, UNDEFINED_TIME,
                                        UNDEFINED_INTERP, &op).code, 0);
        write_sample(op, t, v, with_homog_time);
        EXPECT_EQ(al_end_action(op).code, 0);
    }

    // Every stored sample of the signal, the timebase and homogeneous_time,
    // read back through GLOBAL_OP.
    std::vector<double> stored_values(std::vector<double>* times, int* homog_time) {
        int op = -1;
        EXPECT_EQ(al_begin_global_action(pctx_, kIds, "", READ_OP, &op).code, 0);
        std::vector<double> values = read_doubles(op, kSignal);
        *times = read_doubles(op, kTimebase);
        EXPECT_EQ(al_contract::read_int_scalar(op, kHomogTime, homog_time).code, 0);
        EXPECT_EQ(al_end_action(op).code, 0);
        return values;
    }

    // Three put_slices on an empty IDS: (1.0 -> 10), (2.0 -> 20), (3.0 -> 30).
    void append_three_on_empty_ids() {
        put_slice(1.0, 10.0, /*with_homog_time=*/true);
        put_slice(2.0, 20.0, /*with_homog_time=*/false);
        put_slice(3.0, 30.0, /*with_homog_time=*/false);
    }

private:
    static std::vector<double> read_doubles(int op, const char* path) {
        void* buf = nullptr;
        int   size[MAXDIM] = {0};
        EXPECT_EQ(al_read_data(op, path, kTimebase, &buf, DOUBLE_DATA, 1, size).code, 0);
        std::vector<double> out;
        if (buf != nullptr) out.assign(static_cast<double*>(buf), static_cast<double*>(buf) + size[0]);
        free(buf);
        return out;
    }

    void write_sample(int op, double t, double v, bool with_homog_time) {
        if (with_homog_time) {
            int ht = 1;
            AL_EXPECT_OK(al_write_data(op, kHomogTime, "", &ht, INTEGER_DATA, 0, nullptr));
        }
        int one[1] = {1};
        AL_EXPECT_OK(al_write_data(op, kTimebase, kTimebase, &t, DOUBLE_DATA, 1, one));
        AL_EXPECT_OK(al_write_data(op, kSignal, kTimebase, &v, DOUBLE_DATA, 1, one));
    }
};

// CORRECT-CONTRACT, expected-fail (DISABLED_): every appended slice persists,
// the first one included.
TEST_F(Hdf5SliceAppend, DISABLED_FirstSliceOnEmptyIdsPersists) {
    append_three_on_empty_ids();
    std::vector<double> times;
    int homog_time = -1;
    EXPECT_EQ(stored_values(&times, &homog_time), (std::vector<double>{10.0, 20.0, 30.0}))
        << "three put_slices on an empty IDS must all be readable";
    EXPECT_EQ(times, (std::vector<double>{1.0, 2.0, 3.0})) << "timebase";
    EXPECT_EQ(homog_time, 1) << "homogeneous_time written by the first put_slice";
}

// CURRENT-BEHAVIOR tripwire: the first put_slice on an empty IDS leaves its
// slot at the fill value, in the signal and in the timebase; the following
// ones accumulate. homogeneous_time is not pinned: only the correct value is
// asserted, in the DISABLED_ test.
TEST_F(Hdf5SliceAppend, FirstSliceOnEmptyIdsIsLost_CurrentBehavior) {
    append_three_on_empty_ids();
    std::vector<double> times;
    int homog_time = -1;
    const char* enable = "the first put_slice on an empty IDS now persists — enable "
                         "Hdf5SliceAppend.DISABLED_FirstSliceOnEmptyIdsPersists";
    EXPECT_EQ(stored_values(&times, &homog_time),
              (std::vector<double>{al_contract::kEmptyDouble, 20.0, 30.0}))
        << enable;
    EXPECT_EQ(times, (std::vector<double>{al_contract::kEmptyDouble, 2.0, 3.0}))
        << "timebase: " << enable;
}

// ===========================================================================
// HDF5 slice read paths touched by the get_slice memory-leak fix.
// ===========================================================================
// That fix changed three HDF5 read paths without adding a C++ test: the
// inhomogeneous time vector (getTimeVector, homogeneous_time = 0), the
// second-sample read of a LINEAR slice, and the cache of the per-element
// "_SHAPE" datasets used when array lengths differ between AoS elements.
// These tests go through the first and the last and check the data read back;
// SliceTypeMatrix covers the LINEAR read for numeric types. The CHAR branch
// of that read (HDF5HsSelectionReader::allocateBuffer, since fixed upstream)
// is reached by the LINEAR string reads of Hdf5ReadBufferingMatrix, below.
class Hdf5SliceReadPaths : public ::testing::Test {
protected:
    al_contract::TempBase base_;
    PulseId pulse_{/*database=*/"test", /*version=*/"3", /*pulse=*/12, /*run=*/0};
    int     pctx_ = -1;

    void SetUp() override {
        base_.make_legacy_tree(pulse_);
        const std::string uri = al_contract::build_uri(HDF5_BACKEND, base_.str(), pulse_);
        ASSERT_EQ(al_begin_dataentry_action(uri.c_str(), FORCE_CREATE_PULSE, &pctx_).code, 0);
    }
    void TearDown() override {
        if (pctx_ >= 0) {
            al_close_pulse(pctx_, CLOSE_PULSE);
            al_end_action(pctx_);
        }
    }

    // GLOBAL write of homogeneous_time plus, when ht == 1, the root timebase
    // {1.0, 2.0}; `body` writes the rest inside the same operation.
    template <class F>
    void write_global(int ht, F body) {
        int op = -1;
        ASSERT_EQ(al_begin_global_action(pctx_, kIds, "", WRITE_OP, &op).code, 0);
        AL_EXPECT_OK(al_write_data(op, kHomogTime, "", &ht, INTEGER_DATA, 0, nullptr));
        if (ht == 1) {
            double t[2] = {kT0, kT1};
            int    shape[1] = {2};
            AL_EXPECT_OK(al_write_data(op, kTimebase, kTimebase, t, DOUBLE_DATA, 1, shape));
        }
        body(op);
        AL_ASSERT_OK(al_end_action(op));
    }
};

// homogeneous_time = 0: the signal carries its own timebase "chan/time".
TEST_F(Hdf5SliceReadPaths, InhomogeneousTimeSlices) {
    write_global(0, [](int op) {
        double t[3] = {1.0, 2.0, 4.0};
        double v[3] = {10.0, 20.0, 40.0};
        int    shape[1] = {3};
        AL_EXPECT_OK(al_write_data(op, "chan/time", "chan/time", t, DOUBLE_DATA, 1, shape));
        AL_EXPECT_OK(al_write_data(op, "chan/data", "chan/time", v, DOUBLE_DATA, 1, shape));
    });
    const struct {
        double time;
        int    interp;
        double want;
    } cases[] = {{1.4, CLOSEST_INTERP, 10.0}, {3.0, LINEAR_INTERP, 30.0},
                 {3.5, PREVIOUS_INTERP, 20.0}};
    for (const auto& c : cases) {
        int op = -1;
        AL_ASSERT_OK(al_begin_slice_action(pctx_, kIds, READ_OP, c.time, c.interp, &op));
        void* buf = nullptr;
        int   size[MAXDIM] = {0};
        AL_EXPECT_OK(al_read_data(op, "chan/data", "chan/time", &buf, DOUBLE_DATA, 1, size));
        ASSERT_EQ(size[0], 1) << "t=" << c.time;
        EXPECT_EQ(static_cast<double*>(buf)[0], c.want) << "t=" << c.time << " interp=" << c.interp;
        free(buf);
        EXPECT_EQ(al_end_action(op).code, 0);
    }
}

// Array lengths differ between dynamic AoS elements (3 then 5), so HDF5
// stores per-element "_SHAPE" datasets.
class Hdf5RaggedAosSlice : public Hdf5SliceReadPaths {
protected:
    void SetUp() override {
        Hdf5SliceReadPaths::SetUp();
        write_global(1, [](int op) {
            int size = 2;
            int aos = -1;
            AL_ASSERT_OK(al_begin_arraystruct_action(op, kDynAos, kDynAosTimebase, &size, &aos));
            const double times[2] = {kT0, kT1};
            for (int i = 0; i < 2; ++i) {
                AL_EXPECT_OK(al_contract::write_data<double>(aos, "time", {}, {times[i]}));
                AL_EXPECT_OK(al_contract::write_data<double>(aos, "arr", {3 + 2 * i},
                                                             std::vector<double>(3 + 2 * i, 1.0 + i)));
                if (i == 0) AL_EXPECT_OK(al_iterate_over_arraystruct(aos, 1));
            }
            AL_EXPECT_OK(al_end_action(aos));
        });
    }

    // Slice-read "arr" of the single selected element.
    std::vector<double> slice_arr(double time, int interp) {
        int op = -1;
        EXPECT_EQ(al_begin_slice_action(pctx_, kIds, READ_OP, time, interp, &op).code, 0);
        int size = -1;
        int aos = -1;
        AL_EXPECT_OK(al_begin_arraystruct_action(op, kDynAos, kDynAosTimebase, &size, &aos));
        EXPECT_EQ(size, 1);
        std::vector<int> shape;
        std::vector<double> arr;
        if (size == 1) AL_EXPECT_OK(al_contract::read_data<double>(aos, "arr", 1, &shape, &arr));
        if (aos != 0) al_end_action(aos);
        EXPECT_EQ(al_end_action(op).code, 0);
        return arr;
    }
};

TEST_F(Hdf5RaggedAosSlice, ClosestKeepsEachElementLength) {
    EXPECT_EQ(slice_arr(1.4, CLOSEST_INTERP), std::vector<double>(3, 1.0));
    EXPECT_EQ(slice_arr(1.6, CLOSEST_INTERP), std::vector<double>(5, 2.0));
}

// Documented behavior, not a defect pair: when the two samples have different
// shapes, the reader skips the interpolation and returns no data, status 0
// (HDF5Reader::read_ND_Data, "we skip this interpolation because of a mismatch
// between slices shapes").
TEST_F(Hdf5RaggedAosSlice, LinearAcrossDifferentLengthsReturnsNoData) {
    EXPECT_TRUE(slice_arr(1.5, LINEAR_INTERP).empty());
}

// ===========================================================================
// HDF5 read buffering (hdf5_read_buffering, hdf5_read_buffer_max).
// ===========================================================================
// Read buffering loads a whole dataset once and serves the next requests from
// memory. Upstream now decides it per read: only a GLOBAL read may buffer
// time-dependent data (fullReadBufferingAllowed in the HDF5 reader), and a
// dataset larger than hdf5_read_buffer_max is read by hyperslab instead
// (HDF5DataSetHandler::readData). Memory and speed may change, the data read
// back must not. This ports the upstream Python test of that change, which is
// skipped when IMAS-Python is not installed.
//
// The IDS mirrors its fixture: a dynamic AoS whose array lengths (3 + i % 4)
// and nested static AoS size (1 + i % 3) change in time, a static AoS holding
// a dynamic signal, and a root signal. Every kind of read (GLOBAL; SLICE in
// the three modes; TIMERANGE with a target grid, a fixed step, and two plain
// windows) is compared with the same read made without buffering, first on
// fresh entries, then all on one open entry. The tiny cap sends every dataset
// to the hyperslab fallback, and the LINEAR reads of the ion names go through
// the CHAR branch of HDF5HsSelectionReader::allocateBuffer; no test outside
// this fixture reaches either.
constexpr const char* kRaggedIds = "core_profiles";
constexpr int kRaggedTimes = 6;
constexpr int kRaggedLoops = 3;
constexpr const char* kNoBuffering = ";hdf5_read_buffering=no";
constexpr const char* kTinyCap = ";hdf5_read_buffer_max=0.000001";  // every dataset is over the cap

double ragged_time(int i) { return 1.0 + i; }
double ragged_ip(int i) { return 1e6 * (2.0 + i); }
int    ragged_length(int i) { return 3 + i % 4; }
int    ragged_ions(int i) { return 1 + i % 3; }
int    ragged_code(int i) { return 100 + i; }
double ragged_z(int k) { return k + 1.0; }
double ragged_flux(int loop, int i) { return loop + ragged_time(i) * ragged_time(i); }
// The first name is constant in time: LINEAR returns a string only when both
// samples hold the same one.
std::string ragged_ion_name(int i, int k) {
    return k == 0 ? "ion0" : "ion" + std::to_string(k) + "_" + std::to_string(i);
}
std::string ragged_loop_name(int loop) { return "loop" + std::to_string(loop); }
std::vector<double> ragged_rho(int i) {
    std::vector<double> v;
    for (int k = 0; k < ragged_length(i); ++k) v.push_back(k / double(ragged_length(i) - 1));
    return v;
}
std::vector<double> ragged_te(int i) {
    std::vector<double> v;
    for (int k = 0; k < ragged_length(i); ++k) v.push_back((i + 1.0) * k);
    return v;
}
std::vector<double> ragged_density(int i, int k) {
    return std::vector<double>(ragged_length(i), (k + 1.0) * i);
}

al_status_t write_doubles(int ctx, const char* path, const char* timebase,
                          const std::vector<double>& v) {
    int shape[1] = {static_cast<int>(v.size())};
    return al_write_data(ctx, path, timebase, const_cast<double*>(v.data()), DOUBLE_DATA, 1, shape);
}

// One line of a dump: path, shape, then the values (17 digits, so any
// difference shows; strings as text).
template <class T>
void put_leaf(std::ostringstream& o, const char* path, const std::vector<int>& shape,
              const T* values, std::size_t n) {
    o << path << " [ ";
    for (int d : shape) o << d << ' ';
    o << "] ";
    if constexpr (std::is_same_v<T, char>) {
        o << std::string(values, n);
    } else {
        for (std::size_t j = 0; j < n; ++j) o << values[j] << ' ';
    }
    o << '\n';
}

template <class T>
void read_leaf(std::ostringstream& o, int ctx, const char* path, const char* timebase, int rank) {
    T     scalar{};
    void* buf = rank == 0 ? &scalar : nullptr;
    int   size[MAXDIM] = {0};
    const al_status_t s =
        al_read_data(ctx, path, timebase, &buf, al_contract::DType<T>::value, rank, size);
    EXPECT_TRUE(al_contract::IsOk(s)) << path;
    const std::vector<int> shape(size, size + rank);
    const std::size_t n = (s.code != 0 || buf == nullptr) ? 0 : al_contract::element_count(shape);
    put_leaf(o, path, shape, static_cast<const T*>(buf), n);
    if (rank > 0) free(buf);
}

// Opens an AoS, appends its size, and runs `element` on each element.
template <class F>
void read_aos(std::ostringstream& o, int ctx, const char* path, const char* timebase, F element) {
    int n = 0;
    int aos = -1;
    AL_ASSERT_OK(al_begin_arraystruct_action(ctx, path, timebase, &n, &aos));
    o << path << " {" << n << "}\n";
    for (int i = 0; i < n; ++i) {
        element(aos);
        if (i + 1 < n) AL_EXPECT_OK(al_iterate_over_arraystruct(aos, 1));
    }
    if (n > 0) AL_EXPECT_OK(al_end_action(aos));
}

// Everything one read operation returns, as text.
std::string dump_ragged_ids(int op) {
    std::ostringstream o;
    o << std::setprecision(17);
    read_leaf<double>(o, op, kTimebase, kTimebase, 1);
    read_leaf<double>(o, op, "global/ip", "/time", 1);
    read_aos(o, op, "profiles_1d", "/time", [&o](int p1d) {
        read_leaf<double>(o, p1d, "grid/rho", "", 1);
        read_leaf<double>(o, p1d, "te", "", 1);
        read_leaf<int>(o, p1d, "code", "", 0);
        read_aos(o, p1d, "ion", "", [&o](int ion) {
            read_leaf<char>(o, ion, "name", "", 1);
            read_leaf<double>(o, ion, "z", "", 0);
            read_leaf<double>(o, ion, "density", "", 1);
        });
    });
    read_aos(o, op, "loop", "", [&o](int loop) {
        read_leaf<char>(o, loop, "name", "", 1);
        read_leaf<double>(o, loop, "flux", "/time", 1);
    });
    return o.str();
}

// The dump a correct read returns when it selects the stored elements
// `elements`, reported at `times`.
std::string expected_ragged_dump(const std::vector<double>& times, const std::vector<int>& elements) {
    std::ostringstream o;
    o << std::setprecision(17);
    const std::vector<int> n = {static_cast<int>(elements.size())};
    std::vector<double> ip;
    for (int i : elements) ip.push_back(ragged_ip(i));
    put_leaf(o, kTimebase, n, times.data(), times.size());
    put_leaf(o, "global/ip", n, ip.data(), ip.size());
    o << "profiles_1d {" << elements.size() << "}\n";
    for (int i : elements) {
        const std::vector<double> rho = ragged_rho(i), te = ragged_te(i);
        const int code = ragged_code(i);
        put_leaf(o, "grid/rho", {ragged_length(i)}, rho.data(), rho.size());
        put_leaf(o, "te", {ragged_length(i)}, te.data(), te.size());
        put_leaf(o, "code", {}, &code, 1);
        o << "ion {" << ragged_ions(i) << "}\n";
        for (int k = 0; k < ragged_ions(i); ++k) {
            const std::string name = ragged_ion_name(i, k);
            const double z = ragged_z(k);
            const std::vector<double> density = ragged_density(i, k);
            put_leaf(o, "name", {static_cast<int>(name.size())}, name.data(), name.size());
            put_leaf(o, "z", {}, &z, 1);
            put_leaf(o, "density", {ragged_length(i)}, density.data(), density.size());
        }
    }
    o << "loop {" << kRaggedLoops << "}\n";
    for (int loop = 0; loop < kRaggedLoops; ++loop) {
        const std::string name = ragged_loop_name(loop);
        std::vector<double> flux;
        for (int i : elements) flux.push_back(ragged_flux(loop, i));
        put_leaf(o, "name", {static_cast<int>(name.size())}, name.data(), name.size());
        put_leaf(o, "flux", n, flux.data(), flux.size());
    }
    return o.str();
}

struct RaggedRead {
    const char*         name;
    int                 range;   // GLOBAL_OP, SLICE_OP or TIMERANGE_OP
    int                 interp;
    double              time;    // slice time, or window start
    double              tmax;
    std::vector<double> dtime;   // TIMERANGE: target grid, fixed step, or none
};

const std::vector<RaggedRead>& ragged_reads() {
    static const std::vector<RaggedRead> reads = {
        {"get", GLOBAL_OP, UNDEFINED_INTERP, 0.0, 0.0, {}},
        {"slice CLOSEST", SLICE_OP, CLOSEST_INTERP, 3.45, 0.0, {}},
        {"slice PREVIOUS", SLICE_OP, PREVIOUS_INTERP, 3.45, 0.0, {}},
        {"slice LINEAR", SLICE_OP, LINEAR_INTERP, 3.45, 0.0, {}},
        {"grid CLOSEST", TIMERANGE_OP, CLOSEST_INTERP, 1.0, 6.0, {1.0, 1.33, 3.4, 6.0}},
        {"grid PREVIOUS", TIMERANGE_OP, PREVIOUS_INTERP, 1.0, 6.0, {1.0, 1.33, 3.4, 6.0}},
        {"grid LINEAR", TIMERANGE_OP, LINEAR_INTERP, 1.0, 6.0, {1.0, 1.33, 3.4, 6.0}},
        {"step CLOSEST", TIMERANGE_OP, CLOSEST_INTERP, 1.5, 4.0, {0.5}},
        {"step PREVIOUS", TIMERANGE_OP, PREVIOUS_INTERP, 1.5, 4.0, {0.5}},
        {"step LINEAR", TIMERANGE_OP, LINEAR_INTERP, 1.5, 4.0, {0.5}},
        {"first window", TIMERANGE_OP, UNDEFINED_INTERP, 1.0, 3.0, {}},
        {"later window", TIMERANGE_OP, UNDEFINED_INTERP, 2.0, 4.0, {}},
    };
    return reads;
}

std::string read_ragged(int pctx, const RaggedRead& r) {
    SCOPED_TRACE(r.name);
    int op = -1;
    al_status_t s;
    if (r.range == GLOBAL_OP) {
        s = al_begin_global_action(pctx, kRaggedIds, "", READ_OP, &op);
    } else if (r.range == SLICE_OP) {
        s = al_begin_slice_action(pctx, kRaggedIds, READ_OP, r.time, r.interp, &op);
    } else {
        int shape[1] = {static_cast<int>(r.dtime.size())};
        s = al_begin_timerange_action(pctx, kRaggedIds, READ_OP, r.time, r.tmax,
                                      r.dtime.empty() ? nullptr : r.dtime.data(), shape, r.interp, &op);
    }
    EXPECT_TRUE(al_contract::IsOk(s));
    if (s.code != 0) return "";
    const std::string dump = dump_ragged_ids(op);
    AL_EXPECT_OK(al_end_action(op));
    return dump;
}

class Hdf5ReadBuffering : public ::testing::Test {
protected:
    al_contract::TempBase base_;

    void SetUp() override {
        int pctx = -1;
        ASSERT_EQ(al_begin_dataentry_action(uri("").c_str(), FORCE_CREATE_PULSE, &pctx).code, 0);
        write_ragged_ids(pctx, kRaggedIds, /*first=*/0);
        al_close_pulse(pctx, CLOSE_PULSE);
        al_end_action(pctx);
    }

    // A "path=" URI: a legacy URI would lose the options (see
    // DataEntryContext::buildURIFromLegacy).
    std::string uri(const std::string& options) const {
        return al_contract::hdf5_uri_for(base_.str()) + options;
    }

    // Every read of ragged_reads(), each on a fresh entry, or all on one entry.
    std::vector<std::string> read_all(const std::string& options, bool one_entry) const {
        std::vector<std::string> dumps;
        int pctx = -1;
        for (const RaggedRead& r : ragged_reads()) {
            if (pctx < 0) EXPECT_EQ(al_begin_dataentry_action(uri(options).c_str(), OPEN_PULSE, &pctx).code, 0);
            dumps.push_back(read_ragged(pctx, r));
            if (!one_entry) {
                al_close_pulse(pctx, CLOSE_PULSE);
                al_end_action(pctx);
                pctx = -1;
            }
        }
        if (pctx >= 0) {
            al_close_pulse(pctx, CLOSE_PULSE);
            al_end_action(pctx);
        }
        return dumps;
    }

    // Writes the elements from `first` to the last one.
    static void write_ragged_ids(int pctx, const char* ids, int first) {
        int op = -1;
        ASSERT_EQ(al_begin_global_action(pctx, ids, "", WRITE_OP, &op).code, 0);
        int ht = 1;
        AL_EXPECT_OK(al_write_data(op, kHomogTime, "", &ht, INTEGER_DATA, 0, nullptr));
        std::vector<double> times, ip;
        for (int i = first; i < kRaggedTimes; ++i) {
            times.push_back(ragged_time(i));
            ip.push_back(ragged_ip(i));
        }
        AL_EXPECT_OK(write_doubles(op, kTimebase, kTimebase, times));
        AL_EXPECT_OK(write_doubles(op, "global/ip", "/time", ip));

        int n = kRaggedTimes - first;
        int p1d = -1;
        AL_ASSERT_OK(al_begin_arraystruct_action(op, "profiles_1d", "/time", &n, &p1d));
        for (int i = first; i < kRaggedTimes; ++i) {
            AL_EXPECT_OK(al_contract::write_data<double>(p1d, "grid/rho", {ragged_length(i)}, ragged_rho(i)));
            AL_EXPECT_OK(al_contract::write_data<double>(p1d, "te", {ragged_length(i)}, ragged_te(i)));
            AL_EXPECT_OK(al_contract::write_int_scalar(p1d, "code", ragged_code(i)));
            int ions = ragged_ions(i);
            int ion = -1;
            AL_ASSERT_OK(al_begin_arraystruct_action(p1d, "ion", "", &ions, &ion));
            for (int k = 0; k < ragged_ions(i); ++k) {
                AL_EXPECT_OK(al_contract::write_char_array(ion, "name", ragged_ion_name(i, k)));
                AL_EXPECT_OK(al_contract::write_data<double>(ion, "z", {}, {ragged_z(k)}));
                AL_EXPECT_OK(al_contract::write_data<double>(ion, "density", {ragged_length(i)},
                                                             ragged_density(i, k)));
                if (k + 1 < ragged_ions(i)) AL_EXPECT_OK(al_iterate_over_arraystruct(ion, 1));
            }
            AL_EXPECT_OK(al_end_action(ion));
            if (i + 1 < kRaggedTimes) AL_EXPECT_OK(al_iterate_over_arraystruct(p1d, 1));
        }
        AL_EXPECT_OK(al_end_action(p1d));

        int loops = kRaggedLoops;
        int loop = -1;
        AL_ASSERT_OK(al_begin_arraystruct_action(op, "loop", "", &loops, &loop));
        for (int l = 0; l < kRaggedLoops; ++l) {
            std::vector<double> flux;
            for (int i = first; i < kRaggedTimes; ++i) flux.push_back(ragged_flux(l, i));
            AL_EXPECT_OK(al_contract::write_char_array(loop, "name", ragged_loop_name(l)));
            AL_EXPECT_OK(write_doubles(loop, "flux", "/time", flux));
            if (l + 1 < kRaggedLoops) AL_EXPECT_OK(al_iterate_over_arraystruct(loop, 1));
        }
        AL_EXPECT_OK(al_end_action(loop));
        AL_ASSERT_OK(al_end_action(op));
    }
};

// The GLOBAL, CLOSEST and PREVIOUS references are right, so the comparisons
// below cannot pass on settings that are wrong the same way. The LINEAR reads
// and the later window are only compared between settings: on an AoS whose size
// changes in time they have defects of their own, whatever the buffering (see
// RaggedAosTimeRangeKnownDefects). A CLOSEST tie goes to the later sample.
TEST_F(Hdf5ReadBuffering, UnbufferedReadsReturnWhatWasWritten) {
    const std::vector<std::string> dumps = read_all(kNoBuffering, /*one_entry=*/false);
    std::vector<double> stored;
    for (int i = 0; i < kRaggedTimes; ++i) stored.push_back(ragged_time(i));
    const struct {
        const char*         read;
        std::vector<double> times;
        std::vector<int>    elements;
    } cases[] = {
        {"get", stored, {0, 1, 2, 3, 4, 5}},
        {"slice CLOSEST", {3.0}, {2}},
        {"slice PREVIOUS", {3.0}, {2}},
        {"grid CLOSEST", {1.0, 1.33, 3.4, 6.0}, {0, 0, 2, 5}},
        {"grid PREVIOUS", {1.0, 1.33, 3.4, 6.0}, {0, 0, 2, 5}},
        {"step CLOSEST", {1.5, 2.0, 2.5, 3.0, 3.5, 4.0}, {1, 1, 2, 2, 3, 3}},
        {"step PREVIOUS", {1.5, 2.0, 2.5, 3.0, 3.5, 4.0}, {0, 1, 1, 2, 2, 3}},
        {"first window", {1.0, 2.0, 3.0}, {0, 1, 2}},
    };
    for (const auto& c : cases) {
        std::size_t j = 0;
        while (j < dumps.size() && std::string(ragged_reads()[j].name) != c.read) ++j;
        ASSERT_LT(j, dumps.size()) << c.read;
        EXPECT_EQ(dumps[j], expected_ragged_dump(c.times, c.elements)) << c.read;
    }
    ASSERT_STREQ(ragged_reads()[3].name, "slice LINEAR");
    EXPECT_NE(dumps[3].find("name [ 4 ] ion0\n"), std::string::npos) << dumps[3];
}

// The "_SHAPE" caches are keyed by path, without the occurrence, so two
// occurrences read on one entry would mix their shapes if the caches outlived
// the read operation (HDF5Reader::close_datasets). The second one starts at
// element 1: every length and nested size differs.
TEST_F(Hdf5ReadBuffering, OccurrencesOnOneEntryKeepTheirOwnShapes) {
    const std::string second = std::string(kRaggedIds) + "/1";
    int pctx = -1;
    ASSERT_EQ(al_begin_dataentry_action(uri("").c_str(), OPEN_PULSE, &pctx).code, 0);
    write_ragged_ids(pctx, second.c_str(), /*first=*/1);
    al_close_pulse(pctx, CLOSE_PULSE);
    al_end_action(pctx);

    for (const char* options : {kNoBuffering, "", kTinyCap}) {
        SCOPED_TRACE(options);
        ASSERT_EQ(al_begin_dataentry_action(uri(options).c_str(), OPEN_PULSE, &pctx).code, 0);
        read_ragged(pctx, ragged_reads()[0]);
        int op = -1;
        ASSERT_EQ(al_begin_global_action(pctx, second.c_str(), "", READ_OP, &op).code, 0);
        EXPECT_EQ(dump_ragged_ids(op), expected_ragged_dump({2.0, 3.0, 4.0, 5.0, 6.0}, {1, 2, 3, 4, 5}));
        AL_EXPECT_OK(al_end_action(op));
        al_close_pulse(pctx, CLOSE_PULSE);
        al_end_action(pctx);
    }
}

// The only empty dataset the C ABI can create is an empty list of strings:
// Lowlevel::data_has_non_zero_shape drops every other size-0 write (IMAS-4948).
// Lists of strings are never buffered, so the empty-dataset guard of
// HDF5DataSetHandler::fullBufferFits stays out of reach. The row width returned
// for an empty list is not checked.
TEST_F(Hdf5ReadBuffering, EmptyStringListReadsBackEmpty) {
    int pctx = -1;
    int op = -1;
    ASSERT_EQ(al_begin_dataentry_action(uri("").c_str(), OPEN_PULSE, &pctx).code, 0);
    ASSERT_EQ(al_begin_global_action(pctx, kIds, "", WRITE_OP, &op).code, 0);
    char unused[4] = {'a', 'b', 'c', 'd'};
    int  empty[2] = {0, 4};
    AL_EXPECT_OK(al_contract::write_int_scalar(op, kHomogTime, 2));
    AL_EXPECT_OK(al_write_data(op, "names", "", unused, CHAR_DATA, 2, empty));
    AL_EXPECT_OK(al_end_action(op));

    // The dataset exists: reading a field never written looks the same.
    char** paths = nullptr;
    int    n = 0;
    AL_EXPECT_OK(al_list_filled_paths(pctx, kIds, &paths, &n));
    std::set<std::string> filled;
    for (int i = 0; i < n; ++i) {
        filled.insert(paths[i]);
        free(paths[i]);
    }
    free(paths);
    EXPECT_EQ(filled.count("names"), 1u);
    al_close_pulse(pctx, CLOSE_PULSE);
    al_end_action(pctx);

    for (const char* options : {kNoBuffering, "", kTinyCap}) {
        SCOPED_TRACE(options);
        ASSERT_EQ(al_begin_dataentry_action(uri(options).c_str(), OPEN_PULSE, &pctx).code, 0);
        ASSERT_EQ(al_begin_global_action(pctx, kIds, "", READ_OP, &op).code, 0);
        void* buf = nullptr;
        int   size[MAXDIM] = {-1, -1};
        AL_EXPECT_OK(al_read_data(op, "names", "", &buf, CHAR_DATA, 2, size));
        EXPECT_EQ(size[0], 0);
        free(buf);
        AL_EXPECT_OK(al_end_action(op));
        al_close_pulse(pctx, CLOSE_PULSE);
        al_end_action(pctx);
    }
}

struct BufferingSetting {
    const char* name;
    const char* options;
};
const BufferingSetting kBufferingSettings[] = {
    {"Default", ""},
    {"TinyCap", kTinyCap},
};
void PrintTo(const BufferingSetting& s, std::ostream* os) { *os << s.name; }

class Hdf5ReadBufferingMatrix : public Hdf5ReadBuffering,
                                public ::testing::WithParamInterface<BufferingSetting> {
protected:
    void expect_same_as_unbuffered(bool one_entry) {
        const std::vector<std::string> want = read_all(kNoBuffering, /*one_entry=*/false);
        const std::vector<std::string> got = read_all(GetParam().options, one_entry);
        ASSERT_EQ(got.size(), want.size());
        for (std::size_t j = 0; j < got.size(); ++j) {
            EXPECT_EQ(got[j], want[j]) << ragged_reads()[j].name << " with " << GetParam().name;
        }
    }
};

TEST_P(Hdf5ReadBufferingMatrix, FreshEntriesMatchUnbufferedReads) {
    expect_same_as_unbuffered(/*one_entry=*/false);
}

// Mixed reads on one entry must not leak state from one operation to the next.
TEST_P(Hdf5ReadBufferingMatrix, OneEntryMatchesUnbufferedReads) {
    expect_same_as_unbuffered(/*one_entry=*/true);
}

INSTANTIATE_TEST_SUITE_P(Buffering, Hdf5ReadBufferingMatrix, ::testing::ValuesIn(kBufferingSettings),
                         [](const ::testing::TestParamInfo<BufferingSetting>& info) {
                             return std::string(info.param.name);
                         });

// ---------------------------------------------------------------------------
// HDF5 time-range reads of an AoS whose size changes in time — KNOWN DEFECTS.
// ---------------------------------------------------------------------------
// Both are stable and do not depend on the buffering.
class RaggedAosTimeRangeKnownDefects : public Hdf5ReadBuffering {
protected:
    std::string read_dump(const RaggedRead& r) const {
        int pctx = -1;
        EXPECT_EQ(al_begin_dataentry_action(uri("").c_str(), OPEN_PULSE, &pctx).code, 0);
        const std::string dump = read_ragged(pctx, r);
        al_close_pulse(pctx, CLOSE_PULSE);
        al_end_action(pctx);
        return dump;
    }

    // The lines of one read's dump that start with `prefix`.
    std::vector<std::string> read_lines(const RaggedRead& r, const std::string& prefix) const {
        std::istringstream dump(read_dump(r));
        std::vector<std::string> lines;
        for (std::string line; std::getline(dump, line);) {
            if (line.rfind(prefix, 0) == 0) lines.push_back(line);
        }
        return lines;
    }

    const RaggedRead later_window_{"later window", TIMERANGE_OP, UNDEFINED_INTERP, 2.0, 4.0, {}};
    const RaggedRead linear_grid_{"linear grid", TIMERANGE_OP, LINEAR_INTERP, 3.25, 4.25,
                                  {3.25, 3.75, 4.25}};
};

// A window without resampling that starts after the first stored time: the
// leaves come from the right elements, but the nested AoS sizes are those of
// the first elements of the file. HDF5Reader::beginReadArraystructAction turns
// the timed index into a stored element only when resampling; a plain window
// ignores its start. Ions are lost, or added with fill values.
TEST_F(RaggedAosTimeRangeKnownDefects, DISABLED_WindowAfterFirstTimeKeepsNestedAosSizes) {
    EXPECT_EQ(read_dump(later_window_), expected_ragged_dump({2.0, 3.0, 4.0}, {1, 2, 3}));
}

TEST_F(RaggedAosTimeRangeKnownDefects, WindowAfterFirstTimeCurrentlyShiftsNestedAosSizes) {
    EXPECT_EQ(read_lines(later_window_, "code"),
              (std::vector<std::string>{"code [ ] 101 ", "code [ ] 102 ", "code [ ] 103 "}));
    EXPECT_EQ(read_lines(later_window_, "ion {"),
              (std::vector<std::string>{"ion {1}", "ion {2}", "ion {3}"}))
        << "HDF5 now returns other nested sizes — enable "
           "RaggedAosTimeRangeKnownDefects.DISABLED_WindowAfterFirstTimeKeepsNestedAosSizes "
           "(HDF5Reader::beginReadArraystructAction ignored the window start)";
}

// LINEAR resampling between two elements of different lengths (5 then 6, and
// 6 then 3) must return no data, as a LINEAR slice does (see
// Hdf5RaggedAosSlice.LinearAcrossDifferentLengthsReturnsNoData). It returns an
// array of the lower element's length: cut when the upper element is longer,
// interpolated against fill values (about -1e40, status 0) when it is shorter.
// HDF5Reader::checkSlicesShapes compares the lower element with itself,
// because readPersistentShapes_Get ignores the element it is asked for.
TEST_F(RaggedAosTimeRangeKnownDefects,
       DISABLED_LinearResamplingAcrossDifferentLengthsReturnsNoData) {
    EXPECT_EQ(read_lines(linear_grid_, "te ["), std::vector<std::string>(3, "te [ 0 ] "));
}

// Tripwire: of the shorter case, only the length is pinned, not the values
// mixed with the fill value.
TEST_F(RaggedAosTimeRangeKnownDefects, LinearResamplingAcrossDifferentLengthsCurrentlyReturnsData) {
    const std::vector<std::string> te = read_lines(linear_grid_, "te [");
    const char* fixed =
        "HDF5 now handles the length mismatch — enable RaggedAosTimeRangeKnownDefects."
        "DISABLED_LinearResamplingAcrossDifferentLengthsReturnsNoData "
        "(HDF5Reader::checkSlicesShapes compared the lower element with itself)";
    ASSERT_EQ(te.size(), 3u);
    EXPECT_EQ(te[0], "te [ 5 ] 0 3.25 6.5 9.75 13 ") << fixed;
    EXPECT_EQ(te[1], "te [ 5 ] 0 3.75 7.5 11.25 15 ") << fixed;
    EXPECT_EQ(te[2].rfind("te [ 6 ] ", 0), 0u) << te[2] << '\n' << fixed;
}

// The working case: elements of equal length are interpolated.
TEST_F(Hdf5SliceReadPaths, LinearResamplingInterpolatesAosElementsOfEqualLength) {
    write_global(1, [](int op) {
        int size = 2;
        int aos = -1;
        AL_ASSERT_OK(al_begin_arraystruct_action(op, kDynAos, kDynAosTimebase, &size, &aos));
        AL_EXPECT_OK(write_doubles(aos, "arr", "", kDynElements[0].arr));
        AL_EXPECT_OK(al_iterate_over_arraystruct(aos, 1));
        AL_EXPECT_OK(write_doubles(aos, "arr", "", kDynElements[1].arr));
        AL_EXPECT_OK(al_end_action(aos));
    });
    double grid[2] = {1.25, 1.5};
    int    shape[1] = {2};
    int    op = -1;
    AL_ASSERT_OK(al_begin_timerange_action(pctx_, kIds, READ_OP, 1.25, 1.5, grid, shape,
                                           LINEAR_INTERP, &op));
    std::ostringstream o;
    read_aos(o, op, kDynAos, kDynAosTimebase,
             [&o](int aos) { read_leaf<double>(o, aos, "arr", "", 1); });
    AL_EXPECT_OK(al_end_action(op));
    EXPECT_EQ(o.str(), "slices {2}\narr [ 3 ] 2 3 4 \narr [ 3 ] 3 4 5 \n");
}

}  // namespace
