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
std::vector<T> copy(const Column<T>& a) {
    return {a.data(), a.data() + a.shape(0)};
}

template <class T>
nb::object predict(const Matrix<T>& x, double start, const Column<std::int64_t>& first, const Column<std::int32_t>& feature,
                   const Column<double>& threshold, const Column<std::uint8_t>& missing_left,
                   const Column<std::int32_t>& left, const Column<double>& value, int threads) {
    kwae::Forest f;
    f.first = copy(first);
    f.feature = copy(feature);
    f.threshold = copy(threshold);
    f.missing_left = copy(missing_left);
    f.left = copy(left);
    f.value = copy(value);
    std::vector<double> out(x.shape(0));
    {
        nb::gil_scoped_release release;
        kwae::predict(f, table(x), start, threads, out.data());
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
    m.def("predict", &predict<float>, "x"_a.noconvert(), "start"_a, "first"_a, "feature"_a, "threshold"_a, "missing_left"_a,
          "left"_a, "value"_a, "threads"_a);
    m.def("predict", &predict<double>, "x"_a.noconvert(), "start"_a, "first"_a, "feature"_a, "threshold"_a, "missing_left"_a,
          "left"_a, "value"_a, "threads"_a);
}
