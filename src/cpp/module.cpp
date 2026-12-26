// What Python sees: train and predict, on arrays.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <utility>

#include "engine.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace {

template <class T>
using Matrix = nb::ndarray<const T, nb::ndim<2>, nb::device::cpu>;
template <class T>
using Column = nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

template <class T>
kwae::Table<T> table(const Matrix<T>& x) {
    return {x.data(), x.shape(0), x.shape(1), static_cast<std::ptrdiff_t>(x.stride(0)), static_cast<std::ptrdiff_t>(x.stride(1))};
}

template <class T>
nb::object give(std::vector<T>&& values) {
    auto* kept = new std::vector<T>(std::move(values));
    nb::capsule owner(kept, [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
    return nb::cast(nb::ndarray<nb::numpy, T, nb::ndim<1>>(kept->data(), {kept->size()}, owner));
}

template <class T>
nb::tuple train(const Matrix<T>& x, const Column<double>& y, double start, bool logistic, int trees, double learning_rate,
                int max_depth, double lambda, double gamma, double min_child_weight, int max_bins, int threads) {
    if (y.shape(0) != x.shape(0)) throw nb::value_error("x and y differ in length");
    const kwae::Settings settings{logistic, trees, learning_rate, max_depth, lambda, gamma, min_child_weight, max_bins, threads};
    kwae::Seconds spent;
    kwae::Forest f;
    {
        nb::gil_scoped_release release;
        f = kwae::train(table(x), y.data(), start, settings, spent);
    }
    nb::dict arrays, seconds;
    arrays["first"] = give(std::move(f.first));
    arrays["feature"] = give(std::move(f.feature));
    arrays["bin"] = give(std::move(f.bin));
    arrays["threshold"] = give(std::move(f.threshold));
    arrays["missing_left"] = give(std::move(f.missing_left));
    arrays["left"] = give(std::move(f.left));
    arrays["right"] = give(std::move(f.right));
    arrays["value"] = give(std::move(f.value));
    arrays["gain"] = give(std::move(f.gain));
    arrays["cover"] = give(std::move(f.cover));
    seconds["bins"] = spent.bins;
    seconds["slopes"] = spent.slopes;
    seconds["histograms"] = spent.histograms;
    seconds["splits"] = spent.splits;
    seconds["rows"] = spent.rows;
    return nb::make_tuple(arrays, seconds);
}

template <class T>
std::vector<T> copy(const nb::dict& arrays, const char* name) {
    const auto a = nb::cast<Column<T>>(arrays[name]);
    return {a.data(), a.data() + a.shape(0)};
}

// What `train` gave. Whether the links make sense is checked in Python when a model is loaded.
kwae::Forest forest(const nb::dict& arrays) {
    kwae::Forest f;
    f.first = copy<std::int64_t>(arrays, "first");
    f.feature = copy<std::int32_t>(arrays, "feature");
    f.left = copy<std::int32_t>(arrays, "left");
    f.missing_left = copy<std::uint8_t>(arrays, "missing_left");
    f.threshold = copy<double>(arrays, "threshold");
    f.value = copy<double>(arrays, "value");
    f.cover = copy<double>(arrays, "cover");
    return f;
}

template <class T>
nb::object predict(const Matrix<T>& x, const nb::dict& arrays, double start, int threads) {
    const kwae::Forest f = forest(arrays);
    std::vector<double> out(x.shape(0));
    {
        nb::gil_scoped_release release;
        kwae::predict(f, table(x), start, threads, out.data());
    }
    return give(std::move(out));
}

template <class T>
nb::object explain(const Matrix<T>& x, const nb::dict& arrays, int threads) {
    const kwae::Forest f = forest(arrays);
    std::vector<double> out(x.shape(0) * x.shape(1));
    {
        nb::gil_scoped_release release;
        kwae::explain(f, table(x), threads, out.data());
    }
    return give(std::move(out));
}

nb::object sigmoid(const Column<double>& x) {
    std::vector<double> out(x.shape(0));
    kwae::sigmoid(x.data(), out.size(), out.data());
    return give(std::move(out));
}

}  // namespace

NB_MODULE(_engine, m) {
    m.def("sigmoid", &sigmoid, "x"_a);
    m.def("train", &train<float>, "x"_a.noconvert(), "y"_a, "start"_a, "logistic"_a, "trees"_a, "learning_rate"_a,
          "max_depth"_a, "reg_lambda"_a, "gamma"_a, "min_child_weight"_a, "max_bins"_a, "threads"_a);
    m.def("train", &train<double>, "x"_a.noconvert(), "y"_a, "start"_a, "logistic"_a, "trees"_a, "learning_rate"_a,
          "max_depth"_a, "reg_lambda"_a, "gamma"_a, "min_child_weight"_a, "max_bins"_a, "threads"_a);
    m.def("predict", &predict<float>, "x"_a.noconvert(), "forest"_a, "start"_a, "threads"_a);
    m.def("predict", &predict<double>, "x"_a.noconvert(), "forest"_a, "start"_a, "threads"_a);
    m.def("explain", &explain<float>, "x"_a.noconvert(), "forest"_a, "threads"_a);
    m.def("explain", &explain<double>, "x"_a.noconvert(), "forest"_a, "threads"_a);
}
