// The fast engine. It must grow exactly the trees of src/kwae/reference.py, to the last bit.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace kwae {

struct Settings {
    bool logistic = false;
    int trees = 100;
    double learning_rate = 0.3;
    int max_depth = 6;
    double lambda = 1.0;
    double gamma = 0.0;
    double min_child_weight = 1.0;
    int max_bins = 255;
    int threads = 1;
};

// A table that belongs to the caller. Steps are counted in numbers, not bytes.
template <class T>
struct Table {
    const T* data;
    std::size_t rows, cols;
    std::ptrdiff_t row_step, col_step;
    double at(std::size_t r, std::size_t c) const {
        return data[static_cast<std::ptrdiff_t>(r) * row_step + static_cast<std::ptrdiff_t>(c) * col_step];
    }
};

// All trees behind each other, as in reference.Tree. Tree t is [first[t], first[t + 1]); its links count from its
// own first node. A right child always comes directly after its left one.
struct Forest {
    std::vector<std::int64_t> first{0};
    std::vector<std::int32_t> feature, bin, left, right;
    std::vector<std::uint8_t> missing_left;
    std::vector<double> threshold, value, gain, cover;
};

struct Seconds {
    double bins = 0, slopes = 0, histograms = 0, splits = 0, rows = 0;
};

template <class T>
Forest train(const Table<T>& x, const double* y, double start, const Settings& settings, Seconds& spent);

// objectives.sigmoid, for n numbers.
void sigmoid(const double* x, std::size_t n, double* out);

template <class T>
void predict(const Forest& forest, const Table<T>& x, double start, int threads, double* out);

// How much each feature moved each row away from the average prediction: Shapley values, rows by features.
template <class T>
void explain(const Forest& forest, const Table<T>& x, int threads, double* out);

}  // namespace kwae
