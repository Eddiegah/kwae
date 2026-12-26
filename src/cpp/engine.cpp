#include "engine.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "pool.hpp"

#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#define KWAE_SSE2 1
#endif

namespace kwae {
namespace {

constexpr double kInfinity = std::numeric_limits<double>::infinity();
constexpr std::size_t kBlock = 1 << 14;  // rows handled at a time

std::size_t blocks(std::size_t n, std::size_t size = kBlock) { return (n + size - 1) / size; }

class Stopwatch {
public:
    explicit Stopwatch(double& total) : total_(total) {}
    ~Stopwatch() { total_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - begin_).count(); }

private:
    double& total_;
    std::chrono::steady_clock::time_point begin_ = std::chrono::steady_clock::now();
};

// ---- bins (binning.py) ----

double between(double low, double high) {
    const double middle = low + (high - low) / 2;
    return middle > low && middle <= high ? middle : high;
}

// Sorts by eleven bits at a time, lowest first. No comparisons, so nothing for the processor to guess.
template <class T>
void sort_numbers(std::vector<T>& values) {
    using Key = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
    constexpr int bits = 8 * sizeof(T), digit = 11, passes = (bits + digit - 1) / digit;
    constexpr std::size_t size = std::size_t{1} << digit;
    if (values.size() < 4 * size) {
        std::sort(values.begin(), values.end());
        return;
    }
    // Floats sort like whole numbers once the sign bit of the positive ones, or every bit of the negative ones, is
    // turned around. The keys stay in the memory of the values: with many rows, memory is what runs out first.
    constexpr Key top = Key{1} << (bits - 1);
    auto part = [](Key key, int p) { return static_cast<std::size_t>(key >> (p * digit) & (size - 1)); };
    std::vector<T> other(values.size());
    std::vector<std::size_t> counts(passes * size);
    for (T& value : values) {
        const Key raw = std::bit_cast<Key>(value), key = raw & top ? ~raw : raw | top;
        value = std::bit_cast<T>(key);
        for (int p = 0; p < passes; ++p) ++counts[p * size + part(key, p)];
    }
    for (int p = 0; p < passes; ++p) {
        std::size_t* count = &counts[p * size];
        if (count[part(std::bit_cast<Key>(values[0]), p)] == values.size()) continue;  // all the same here
        std::size_t at = 0;
        for (std::size_t d = 0; d < size; ++d) at += std::exchange(count[d], at);
        for (const T value : values) other[count[part(std::bit_cast<Key>(value), p)]++] = value;
        values.swap(other);
    }
    for (T& value : values) {
        const Key key = std::bit_cast<Key>(value);
        value = std::bit_cast<T>(key & top ? key ^ top : ~key);
    }
}

// The values must be sorted and hold no missing ones.
template <class T>
std::vector<double> find_cuts(const std::vector<T>& sorted, std::size_t max_bins) {
    std::vector<double> cuts;
    const auto end = sorted.end();
    auto cut_after = [&](T value) {
        const auto next = std::upper_bound(sorted.begin(), end, value);
        if (next != end) cuts.push_back(between(value, *next));
        return next;
    };
    std::size_t different = 0;
    for (auto it = sorted.begin(); it != end && different <= max_bins; ++different)
        it = std::upper_bound(it, end, *it);
    if (different <= max_bins) {
        for (auto it = sorted.begin(); it != end;) it = cut_after(*it);
    } else {
        // Bin k ends at the first value by which (k + 1) / max_bins of the rows have been seen.
        for (std::size_t k = 1; k < max_bins; ++k) {
            const T value = sorted[(k * sorted.size() + max_bins - 1) / max_bins - 1];
            if (k == 1 || value != sorted[((k - 1) * sorted.size() + max_bins - 1) / max_bins - 1]) cut_after(value);
        }
    }
    cuts.push_back(kInfinity);
    return cuts;
}

struct Bins {
    std::size_t rows, cols;
    std::vector<std::vector<double>> cuts;
    // For counting, features that never leave their most common bin in the same row share one column.
    struct Place {
        std::uint32_t first = 0;  // where the bins of this feature begin in a histogram
        int common = -1;          // the bin that is not stored, or -1 if all of them are
    };
    std::size_t columns = 0;
    std::vector<std::uint32_t> first{0};  // where a shared column begins in a histogram
    std::vector<Place> place;             // of every feature
    std::unique_ptr<std::uint8_t[]> row;     // row by row, for counting
    std::unique_ptr<std::uint8_t[]> col;  // the same column by column, for sending rows left and right
};

// Which features can share a column? In a table of flags like "soil type 1", "soil type 2", ... every row has one flag
// at most, so one byte can say which. Bin 0 of a shared column means that every feature in it has its most common bin.
// The histogram of that most common bin is the whole node minus the other bins: exact with whole numbers, so sharing
// cannot change a tree. (LightGBM's exclusive feature bundling, but without accepting any overlap.)
void share_columns(Bins& bins, Pool& pool) {
    const std::size_t n = bins.rows, words = blocks(n, 64);
    std::vector<std::size_t> uncommon(bins.cols);
    bins.place.resize(bins.cols);
    pool.run(bins.cols, [&](std::size_t c) {
        std::size_t counts[256] = {};
        for (std::size_t r = 0; r < n; ++r) ++counts[bins.col[c * n + r]];
        const auto most = std::max_element(counts, counts + 256);
        bins.place[c].common = static_cast<int>(most - counts);
        uncommon[c] = n - *most;
    });
    struct Shared {
        std::vector<std::size_t> features;
        std::vector<std::uint64_t> taken;  // one bit per row
        std::size_t size = 1;
    };
    std::vector<Shared> shared;
    std::vector<std::size_t> order;
    for (std::size_t c = 0; c < bins.cols; ++c)
        if (uncommon[c] <= n / 2) order.push_back(c);
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return uncommon[a] > uncommon[b]; });
    std::vector<std::uint64_t> mine(words);
    for (const std::size_t c : order) {
        const std::uint8_t* column = &bins.col[c * n];
        const auto common = static_cast<std::uint8_t>(bins.place[c].common);
        for (std::size_t w = 0; w < words; ++w) {
            std::uint64_t bits = 0;
            for (std::size_t r = w * 64, end = std::min(n, r + 64); r < end; ++r)
                bits |= std::uint64_t{column[r] != common} << (r % 64);
            mine[w] = bits;
        }
        const std::size_t more = bins.cuts[c].size();  // its bins without the common one
        auto fits = [&](const Shared& s) {
            if (s.size + more > 256) return false;
            for (std::size_t w = 0; w < words; ++w)
                if (s.taken[w] & mine[w]) return false;
            return true;
        };
        auto at = std::find_if(shared.begin(), shared.end(), fits);
        if (at == shared.end()) {
            if (shared.size() == 16) continue;  // enough to compare with
            at = shared.insert(at, {{}, std::vector<std::uint64_t>(words), 1});
        }
        for (std::size_t w = 0; w < words; ++w) at->taken[w] |= mine[w];
        at->features.push_back(c);
        at->size += more;
    }
    std::erase_if(shared, [](const Shared& s) { return s.features.size() < 2; });
    std::vector<bool> sharing(bins.cols);
    for (const Shared& s : shared)
        for (const std::size_t c : s.features) sharing[c] = true;
    std::vector<std::vector<std::size_t>> members;
    for (std::size_t c = 0; c < bins.cols; ++c) {
        if (sharing[c]) continue;
        members.push_back({c});
        bins.place[c] = {bins.first.back(), -1};
        bins.first.push_back(bins.first.back() + static_cast<std::uint32_t>(bins.cuts[c].size()) + 1);
    }
    for (const Shared& s : shared) {
        members.push_back(s.features);
        std::uint32_t next = bins.first.back() + 1;
        for (const std::size_t c : s.features) {
            bins.place[c].first = next;
            next += static_cast<std::uint32_t>(bins.cuts[c].size());
        }
        bins.first.push_back(next);
    }
    const std::size_t columns = bins.columns = members.size();
    bins.row.reset(new std::uint8_t[n * columns]);
    pool.run(blocks(n), [&](std::size_t b) {
        const std::size_t begin = b * kBlock, end = std::min(n, begin + kBlock);
        for (std::size_t k = 0; k < columns; ++k) {
            if (members[k].size() == 1) {
                const std::uint8_t* column = &bins.col[members[k][0] * n];
                for (std::size_t r = begin; r < end; ++r) bins.row[r * columns + k] = column[r];
                continue;
            }
            for (std::size_t r = begin; r < end; ++r) bins.row[r * columns + k] = 0;
            for (const std::size_t c : members[k]) {
                const std::uint8_t* column = &bins.col[c * n];
                const int common = bins.place[c].common;
                const std::uint32_t first = bins.place[c].first - bins.first[k];
                for (std::size_t r = begin; r < end; ++r)
                    if (column[r] != common)
                        bins.row[r * columns + k] = static_cast<std::uint8_t>(first + column[r] - (column[r] > common));
            }
        }
    });
}

template <class T>
Bins make_bins(const Table<T>& x, std::size_t max_bins, Pool& pool) {
    Bins out;
    out.rows = x.rows;
    out.cols = x.cols;
    out.cuts.resize(x.cols);
    std::atomic<bool> infinite = false;
    pool.run(x.cols, [&](std::size_t c) {
        std::vector<T> column;
        column.reserve(x.rows);
        for (std::size_t r = 0; r < x.rows; ++r) {
            const T v = static_cast<T>(x.at(r, c));
            if (std::isinf(v)) infinite = true;
            if (!std::isnan(v)) column.push_back(v);
        }
        sort_numbers(column);
        out.cuts[c] = find_cuts(column, max_bins);
    });
    if (infinite) throw std::invalid_argument("x contains infinite values");
    // Cuts filled up with infinity to 255, so that eight halvings always find the place.
    std::vector<double> ladder(x.cols * 256, kInfinity);
    for (std::size_t c = 0; c < x.cols; ++c)
        std::copy(out.cuts[c].begin(), out.cuts[c].end(), ladder.begin() + static_cast<std::ptrdiff_t>(c * 256));
    out.col.reset(new std::uint8_t[x.rows * x.cols]);
    pool.run(blocks(x.rows), [&](std::size_t b) {
        const std::size_t begin = b * kBlock, end = std::min(x.rows, begin + kBlock);
        for (std::size_t c = 0; c < x.cols; ++c) {
            const double* cuts = &ladder[c * 256];
            const auto missing = static_cast<std::uint8_t>(out.cuts[c].size());
            for (std::size_t r = begin; r < end; ++r) {
                const double v = x.at(r, c);
                std::size_t at = 0;
                for (std::size_t half = 128; half; half /= 2) at += cuts[at + half - 1] <= v ? half : 0;
                out.col[c * x.rows + r] = std::isnan(v) ? missing : static_cast<std::uint8_t>(at);
            }
        }
    });
    share_columns(out, pool);
    return out;
}

// ---- slopes (objectives.py) ----

struct Terms {
    double of[14];
    constexpr Terms() : of{1.0} {
        for (int k = 1; k < 14; ++k) of[k] = of[k - 1] / k;
    }
};
constexpr Terms kTerms;

// To the nearest whole number, and to the even one from halfway, for numbers up to 2^51: at this size a float has no
// room for a fraction. The same as nearbyint, but without calling a function.
double round_even(double x) { return (x + 6755399441055744.0) - 6755399441055744.0; }

double exp(double x) {
    const double k = round_even(x * 1.44269504088896338700e00);
    const double r = (x - k * 6.93147180369123816490e-01) - k * 1.90821492927058770002e-10;
    double total = kTerms.of[13];
    for (int i = 12; i >= 0; --i) total = total * r + kTerms.of[i];
    return total * std::bit_cast<double>(static_cast<std::uint64_t>(static_cast<std::int64_t>(k) + 1023) << 52);
}

double sigmoid(double x) { return 1.0 / (1.0 + exp(-std::min(std::max(x, -700.0), 700.0))); }

struct Pair {
    std::int32_t g, h;
};
struct Sum {
    std::int64_t g = 0, h = 0;
    Sum& operator+=(const Sum& o) { return g += o.g, h += o.h, *this; }
    friend Sum operator-(const Sum& a, const Sum& b) { return {a.g - b.g, a.h - b.h}; }
    bool operator==(const Sum&) const = default;
};
struct Units {
    double g, h;
};

double unit_for(double largest) {
    if (largest == 0.0) return 1.0;
    int e;
    std::frexp(largest, &e);
    return std::ldexp(1.0, std::max(e - 30, -1074));
}

// g and h of every row, as whole multiples of a unit (reference.to_whole). `p` is only used for logistic.
Units slopes(const Settings& s, const double* y, const std::vector<double>& score, std::vector<double>& p,
             std::vector<Pair>& whole, Pool& pool) {
    const std::size_t n = score.size(), count = blocks(n);
    auto h_of = [](double p) { return std::max(p * (1.0 - p), 1e-16); };
    std::vector<double> top_g(count), top_h(count);
    pool.run(count, [&](std::size_t b) {
        const std::size_t begin = b * kBlock, end = std::min(n, begin + kBlock);
        double most_g = 0, most_h = s.logistic ? 0 : 1;
        for (std::size_t i = begin; i < end && s.logistic; ++i) {
            p[i] = sigmoid(score[i]);
            most_g = std::max(most_g, std::abs(p[i] - y[i]));
            most_h = std::max(most_h, h_of(p[i]));
        }
        for (std::size_t i = begin; i < end && !s.logistic; ++i) most_g = std::max(most_g, std::abs(score[i] - y[i]));
        top_g[b] = most_g;
        top_h[b] = most_h;
    });
    const Units unit{unit_for(*std::max_element(top_g.begin(), top_g.end())),
                     unit_for(*std::max_element(top_h.begin(), top_h.end()))};
    pool.run(count, [&](std::size_t b) {
        const std::size_t begin = b * kBlock, end = std::min(n, begin + kBlock);
        const auto one = static_cast<std::int32_t>(round_even(1.0 / unit.h));
        for (std::size_t i = begin; i < end && s.logistic; ++i)
            whole[i] = {static_cast<std::int32_t>(round_even((p[i] - y[i]) / unit.g)),
                        static_cast<std::int32_t>(round_even(h_of(p[i]) / unit.h))};
        for (std::size_t i = begin; i < end && !s.logistic; ++i)
            whole[i] = {static_cast<std::int32_t>(round_even((score[i] - y[i]) / unit.g)), one};
    });
    return unit;
}

// ---- one tree (reference.grow) ----

struct Split {
    double gain;
    int feature = -1, bin = 0;
    bool missing_left = false;
    Sum left{};
};

struct Node {
    std::int32_t id;            // in the tree
    std::size_t begin, end;     // its rows
    Sum sum;
    Sum* histogram = nullptr;
    Split best{};
};

double score_of(double g, double h, double lambda) { return h + lambda > 0 ? g * g / (h + lambda) : 0.0; }

class Grower {
public:
    Grower(const Settings& s, const Bins& bins, Pool& pool, Seconds& spent)
        : s_(s), bins_(bins), pool_(pool), spent_(spent), rows_(bins.rows), other_(bins.rows), slots_(bins.first.back()) {}

    // Adds one tree to the forest and moves the scores by it.
    void grow(const std::vector<Pair>& whole, Units unit, Forest& forest, std::vector<double>& score) {
        whole_ = whole.data();
        unit_ = unit;
        forest_ = &forest;
        first_ = forest.first.back();
        const std::size_t n = bins_.rows, count = blocks(n);
        std::vector<Sum> sums(count);
        pool_.run(count, [&](std::size_t b) {
            for (std::size_t i = b * kBlock, end = std::min(n, i + kBlock); i < end; ++i) {
                rows_[i] = static_cast<std::uint32_t>(i);
                sums[b] += Sum{whole_[i].g, whole_[i].h};
            }
        });
        Sum all;
        for (const Sum& part : sums) all += part;
        free_.clear();
        for (auto& memory : memory_) free_.push_back(memory.get());

        std::vector<Node> level{{add_leaf(all), 0, n, all}}, leaves;
        for (int depth = 0; depth < s_.max_depth && !level.empty(); ++depth) {
            {
                Stopwatch watch(spent_.histograms);
                make_histograms(level);
            }
            {
                Stopwatch watch(spent_.splits);
                find_splits(level);
            }
            Stopwatch watch(spent_.rows);
            if (depth + 1 == s_.max_depth) {
                finish(level, leaves, score);
                level.clear();
                break;
            }
            level = divide(level, leaves);
        }
        leaves.insert(leaves.end(), level.begin(), level.end());
        Stopwatch watch(spent_.rows);
        move_scores(leaves, score);
        forest.first.push_back(static_cast<std::int64_t>(forest.feature.size()));
    }

private:
    std::int32_t add_leaf(Sum sum) {
        const double g = static_cast<double>(sum.g) * unit_.g, h = static_cast<double>(sum.h) * unit_.h;
        forest_->feature.push_back(-1);
        forest_->bin.push_back(0);
        forest_->left.push_back(-1);
        forest_->right.push_back(-1);
        forest_->missing_left.push_back(0);
        forest_->threshold.push_back(0.0);
        forest_->value.push_back(s_.learning_rate * (h + s_.lambda > 0 ? -g / (h + s_.lambda) : 0.0));
        forest_->gain.push_back(0.0);
        forest_->cover.push_back(h);
        return static_cast<std::int32_t>(static_cast<std::int64_t>(forest_->feature.size()) - 1 - first_);
    }

    Sum* take_histogram() {
        if (free_.empty()) {
            memory_.emplace_back(new Sum[slots_]);
            free_.push_back(memory_.back().get());
        }
        Sum* out = free_.back();
        free_.pop_back();
        return out;
    }

    // A node that can never be split needs no histogram.
    bool hopeless(const Node& node) const {
        return node.end - node.begin < 2 || node.sum.h <= 0 ||
               static_cast<double>(node.sum.h) * unit_.h < s_.min_child_weight;
    }

    void add_rows(Sum* histogram, std::size_t begin, std::size_t end) const {
        const std::size_t cols = bins_.columns;
        const std::uint8_t* const table = bins_.row.get();
        const std::uint32_t* const first = bins_.first.data();
        const bool everybody = end - begin == bins_.rows || (end > begin && rows_[end - 1] - rows_[begin] == end - begin - 1);
        for (std::size_t i = begin; i < end; ++i) {
            const std::size_t r = rows_[i];
#ifdef KWAE_SSE2
            if (!everybody && i + 16 < end) {
                const char* ahead = reinterpret_cast<const char*>(table + std::size_t{rows_[i + 16]} * cols);
                _mm_prefetch(ahead, _MM_HINT_T0);
                _mm_prefetch(ahead + cols - 1, _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(whole_ + rows_[i + 16]), _MM_HINT_T0);
            }
            const __m128i mine = _mm_set_epi64x(whole_[r].h, whole_[r].g);
            const std::uint8_t* bin = table + r * cols;
            for (std::size_t c = 0; c < cols; ++c) {
                auto* place = reinterpret_cast<__m128i*>(histogram + first[c] + bin[c]);
                _mm_storeu_si128(place, _mm_add_epi64(_mm_loadu_si128(place), mine));
            }
#else
            (void)everybody;
            const Sum mine{whole_[r].g, whole_[r].h};
            const std::uint8_t* bin = table + r * cols;
            for (std::size_t c = 0; c < cols; ++c) histogram[first[c] + bin[c]] += mine;
#endif
        }
    }

    // Nodes come in pairs, left and right. Only the smaller one is counted. The other one is the parent minus the
    // smaller one, which is exact because these are whole numbers, and it takes over the memory of the parent.
    void make_histograms(std::vector<Node>& level) {
        struct Part {
            std::size_t node, begin, end;
            Sum* into;
        };
        struct Pending {
            Sum *into, *parent;
            std::vector<Sum*> extra;
        };
        std::vector<Part> parts;
        std::vector<Pending> pending;
        std::vector<Sum*> borrowed;
        auto count = [&](Node& node, Sum* parent) {
            node.histogram = take_histogram();
            Pending p{node.histogram, parent, {}};
            const std::size_t size = node.end - node.begin;
            // One part per thread at most, and only if it is more work than adding the parts up afterwards.
            const std::size_t pieces = std::clamp<std::size_t>(size * bins_.columns / (4 * slots_ + 1), 1, pool_.threads());
            for (std::size_t k = 0; k < pieces; ++k) {
                Sum* into = k == 0 ? node.histogram : take_histogram();
                if (k) p.extra.push_back(into), borrowed.push_back(into);
                parts.push_back({0, node.begin + size * k / pieces, node.begin + size * (k + 1) / pieces, into});
            }
            pending.push_back(std::move(p));
        };
        if (level.size() == 1) {
            if (!hopeless(level[0])) count(level[0], nullptr);
        } else {
            for (std::size_t i = 0; i < level.size(); i += 2) {
                Node *small = &level[i], *big = &level[i + 1];
                if (small->end - small->begin > big->end - big->begin) std::swap(small, big);
                Sum* parent = std::exchange(small->histogram, nullptr);
                big->histogram = nullptr;
                if (!hopeless(*big)) {
                    count(*small, parent);
                    big->histogram = parent;
                } else {
                    free_.push_back(parent);
                    if (!hopeless(*small)) count(*small, nullptr);
                }
            }
        }
        std::sort(parts.begin(), parts.end(), [](const Part& a, const Part& b) { return a.end - a.begin > b.end - b.begin; });
        pool_.run(parts.size(), [&](std::size_t i) {
            std::memset(static_cast<void*>(parts[i].into), 0, slots_ * sizeof(Sum));
            add_rows(parts[i].into, parts[i].begin, parts[i].end);
        });
        pool_.run(pending.size(), [&](std::size_t i) {
            const Pending& p = pending[i];
            for (const Sum* extra : p.extra)
                for (std::size_t k = 0; k < slots_; ++k) p.into[k] += extra[k];
            if (p.parent)
                for (std::size_t k = 0; k < slots_; ++k) p.parent[k] = p.parent[k] - p.into[k];
        });
        free_.insert(free_.end(), borrowed.begin(), borrowed.end());
    }

    // reference.best_split for one feature. The first of equally good splits wins.
    Split best_of_feature(const Node& node, int feature) const {
        const auto [first, common] = bins_.place[feature];
        const Sum* histogram = node.histogram + first;
        const int cuts = static_cast<int>(bins_.cuts[feature].size());
        Sum whole[256];
        if (common >= 0) {  // put the bin back that was not stored
            whole[common] = node.sum;
            for (int b = 0; b <= cuts; ++b) {
                if (b == common) continue;
                whole[b] = histogram[b - (b > common)];
                whole[common] = whole[common] - whole[b];
            }
            histogram = whole;
        }
        const Sum missing = histogram[cuts];
        const double unsplit = score_of(static_cast<double>(node.sum.g) * unit_.g,
                                        static_cast<double>(node.sum.h) * unit_.h, s_.lambda);
        Split best{s_.gamma};
        Sum below;
        for (int b = 0; b < cuts; ++b) {
            if (b && histogram[b] == Sum{}) continue;  // the same two groups as at the cut before
            below += histogram[b];
            for (int side = 0; side < (missing == Sum{} ? 1 : 2); ++side) {
                Sum left = below;
                if (side == 0) left += missing;
                const Sum right = node.sum - left;
                const double lg = static_cast<double>(left.g) * unit_.g, lh = static_cast<double>(left.h) * unit_.h;
                const double rg = static_cast<double>(right.g) * unit_.g, rh = static_cast<double>(right.h) * unit_.h;
                if (lh < s_.min_child_weight || rh < s_.min_child_weight || lh <= 0 || rh <= 0) continue;
                const double gain = score_of(lg, lh, s_.lambda) + score_of(rg, rh, s_.lambda) - unsplit;
                if (gain > best.gain) best = {gain, feature, b, side == 0, left};
            }
        }
        return best;
    }

    void find_splits(std::vector<Node>& level) {
        const std::size_t cols = bins_.cols;
        std::vector<Split> found(level.size() * cols, Split{s_.gamma});
        const std::size_t step = 8;  // features at a time
        const std::size_t per_node = blocks(cols, step);
        pool_.run(level.size() * per_node, [&](std::size_t i) {
            const std::size_t at = i / per_node, from = i % per_node * step;
            if (!level[at].histogram) return;
            for (std::size_t c = from; c < std::min(cols, from + step); ++c)
                found[at * cols + c] = best_of_feature(level[at], static_cast<int>(c));
        });
        for (std::size_t i = 0; i < level.size(); ++i) {
            level[i].best = Split{s_.gamma};
            for (std::size_t c = 0; c < cols; ++c)
                if (found[i * cols + c].gain > level[i].best.gain) level[i].best = found[i * cols + c];
        }
    }

    // Hangs two leaves under a node that is split.
    std::pair<std::int32_t, std::int32_t> add_children(const Node& node) {
        const Split& split = node.best;
        const std::int32_t left = add_leaf(split.left), right = add_leaf(node.sum - split.left);
        const auto at = static_cast<std::size_t>(first_ + node.id);
        forest_->feature[at] = split.feature;
        forest_->bin[at] = split.bin;
        forest_->threshold[at] = bins_.cuts[split.feature][split.bin];
        forest_->missing_left[at] = split.missing_left;
        forest_->gain[at] = split.gain;
        forest_->left[at] = left;
        forest_->right[at] = right;
        return {left, right};
    }

    double value_of(std::int32_t id) const { return forest_->value[static_cast<std::size_t>(first_ + id)]; }

    // One table look-up instead of a comparison the processor would have to guess.
    template <class V>
    std::array<V, 256> by_bin(const Split& split, V left, V right) const {
        const int missing = static_cast<int>(bins_.cuts[split.feature].size());
        std::array<V, 256> out;
        for (int b = 0; b < 256; ++b) out[b] = (b == missing ? split.missing_left : b <= split.bin) ? left : right;
        return out;
    }

    // The last level: nobody will ask for the order of these rows again, so only their scores are moved.
    void finish(const std::vector<Node>& level, std::vector<Node>& leaves, std::vector<double>& score) {
        struct Part {
            const Node* node;
            std::size_t begin, end, moves;
        };
        std::vector<Part> parts;
        std::vector<std::array<double, 256>> moves;
        for (const Node& node : level) {
            if (node.best.feature < 0) {
                leaves.push_back(node);
                continue;
            }
            const auto [left, right] = add_children(node);
            for (std::size_t at = node.begin; at < node.end; at += kBlock)
                parts.push_back({&node, at, std::min(node.end, at + kBlock), moves.size()});
            moves.push_back(by_bin(node.best, value_of(left), value_of(right)));
        }
        pool_.run(parts.size(), [&](std::size_t i) {
            const Part& part = parts[i];
            const std::uint8_t* const column = column_of(part.node->best);
            const auto& move = moves[part.moves];
            for (std::size_t k = part.begin; k < part.end; ++k) score[rows_[k]] += move[column[rows_[k]]];
        });
    }

    const std::uint8_t* column_of(const Split& split) const {
        return bins_.col.get() + static_cast<std::size_t>(split.feature) * bins_.rows;
    }

    // Puts the rows of every node that is split in order: first those that go left. Returns the next level.
    std::vector<Node> divide(std::vector<Node>& level, std::vector<Node>& leaves) {
        struct Part {
            const Node* node;
            std::size_t begin, end, left = 0, left_to = 0, right_to = 0;
        };
        std::vector<Part> parts;
        std::vector<Node> next;
        for (const Node& node : level) {
            if (node.best.feature < 0) {
                if (node.histogram) free_.push_back(node.histogram);
                leaves.push_back(node);
                continue;
            }
            for (std::size_t at = node.begin; at < node.end; at += kBlock)
                parts.push_back({&node, at, std::min(node.end, at + kBlock)});
        }
        pool_.run(parts.size(), [&](std::size_t i) {
            Part& part = parts[i];
            const std::uint8_t* const column = column_of(part.node->best);
            const auto goes_left = by_bin<std::uint8_t>(part.node->best, 1, 0);
            std::uint32_t rights[kBlock];
            std::size_t l = 0, r = 0;
            for (std::size_t k = part.begin; k < part.end; ++k) {
                const std::uint32_t row = rows_[k];
                const std::uint8_t left = goes_left[column[row]];
                other_[part.begin + l] = row;
                rights[r] = row;
                l += left;
                r += 1 - left;
            }
            std::memcpy(&other_[part.begin + l], rights, r * sizeof(std::uint32_t));
            part.left = l;
        });
        for (std::size_t i = 0; i < parts.size();) {
            const Node& node = *parts[i].node;
            const Split& split = node.best;
            std::size_t end = i, lefts = 0;
            for (; end < parts.size() && parts[end].node == &node; ++end) lefts += parts[end].left;
            std::size_t left_to = node.begin, right_to = node.begin + lefts;
            for (; i < end; ++i) {
                parts[i].left_to = left_to;
                parts[i].right_to = right_to;
                left_to += parts[i].left;
                right_to += parts[i].end - parts[i].begin - parts[i].left;
            }
            const auto [left, right] = add_children(node);
            // Both children carry the histogram of their parent until make_histograms.
            next.push_back({left, node.begin, node.begin + lefts, split.left, node.histogram});
            next.push_back({right, node.begin + lefts, node.end, node.sum - split.left, node.histogram});
        }
        pool_.run(parts.size(), [&](std::size_t i) {
            const Part& p = parts[i];
            std::memcpy(&rows_[p.left_to], &other_[p.begin], p.left * sizeof(std::uint32_t));
            std::memcpy(&rows_[p.right_to], &other_[p.begin + p.left], (p.end - p.begin - p.left) * sizeof(std::uint32_t));
        });
        return next;
    }

    void move_scores(const std::vector<Node>& leaves, std::vector<double>& score) const {
        struct Part {
            std::size_t begin, end;
            double value;
        };
        std::vector<Part> parts;
        for (const Node& leaf : leaves)
            for (std::size_t at = leaf.begin; at < leaf.end; at += kBlock)
                parts.push_back({at, std::min(leaf.end, at + kBlock), value_of(leaf.id)});
        pool_.run(parts.size(), [&](std::size_t i) {
            for (std::size_t k = parts[i].begin; k < parts[i].end; ++k) score[rows_[k]] += parts[i].value;
        });
    }

    const Settings& s_;
    const Bins& bins_;
    Pool& pool_;
    Seconds& spent_;
    std::vector<std::uint32_t> rows_, other_;
    std::size_t slots_;
    const Pair* whole_ = nullptr;
    Units unit_{};
    Forest* forest_ = nullptr;
    std::int64_t first_ = 0;
    std::vector<std::unique_ptr<Sum[]>> memory_;
    std::vector<Sum*> free_;
};

}  // namespace

void sigmoid(const double* x, std::size_t n, double* out) {
    for (std::size_t i = 0; i < n; ++i) out[i] = sigmoid(x[i]);
}

template <class T>
Forest train(const Table<T>& x, const double* y, double start, const Settings& settings, Seconds& spent) {
    if (x.rows > std::numeric_limits<std::uint32_t>::max()) throw std::invalid_argument("too many rows");
    Pool pool(settings.threads);
    Bins bins = [&] {
        Stopwatch watch(spent.bins);
        return make_bins(x, static_cast<std::size_t>(settings.max_bins), pool);
    }();
    Forest forest;
    std::vector<double> score(x.rows, start), p(settings.logistic ? x.rows : 0);
    std::vector<Pair> whole(x.rows);
    Grower grower(settings, bins, pool, spent);
    for (int t = 0; t < settings.trees; ++t) {
        const Units unit = [&] {
            Stopwatch watch(spent.slopes);
            return slopes(settings, y, score, p, whole, pool);
        }();
        grower.grow(whole, unit, forest, score);
    }
    return forest;
}

template <class T>
void predict(const Forest& forest, const Table<T>& x, double start, int threads, double* out) {
    struct Step {
        double threshold;  // of a leaf: its value
        std::int32_t feature, left;
        bool missing_left;
    };
    std::vector<Step> steps(forest.feature.size());
    for (std::size_t i = 0; i < steps.size(); ++i) {
        const bool leaf = forest.feature[i] < 0;
        steps[i] = {leaf ? forest.value[i] : forest.threshold[i], forest.feature[i], forest.left[i], forest.missing_left[i] != 0};
    }
    constexpr std::size_t rows_at_once = 64;
    Pool pool(threads);
    pool.run(blocks(x.rows, rows_at_once), [&](std::size_t b) {
        const std::size_t begin = b * rows_at_once, end = std::min(x.rows, begin + rows_at_once);
        std::fill(out + begin, out + end, start);
        for (std::size_t t = 0; t + 1 < forest.first.size(); ++t) {
            const Step* const tree = steps.data() + forest.first[t];
            for (std::size_t r = begin; r < end; ++r) {
                const Step* at = tree;
                while (at->feature >= 0) {
                    const double v = x.at(r, static_cast<std::size_t>(at->feature));
                    const bool left = at->missing_left ? !(v >= at->threshold) : v < at->threshold;
                    at = tree + at->left + (left ? 0 : 1);
                }
                out[r] += at->threshold;
            }
        }
    });
}

namespace {

// "Consistent Individualized Feature Attribution for Tree Ensembles" (Lundberg, Erion and Lee, 2018), algorithm 2.
//
// The Shapley value of a feature is what it adds to the prediction, averaged over every order in which the features
// could have become known. An unknown feature sends a row both ways, in proportion to the cover of the two children.
// Trying all subsets of features takes for ever; this walks down the tree once and keeps, for the features met on the
// way, how the subsets of each size are shared out.
class Explainer {
public:
    Explainer(const Forest& f, std::size_t first, std::size_t depth)
        : feature_(&f.feature[first]), left_(&f.left[first]), threshold_(&f.threshold[first]), value_(&f.value[first]),
          cover_(&f.cover[first]), missing_left_(&f.missing_left[first]), paths_((depth + 2) * (depth + 3) / 2) {}

    template <class T>
    void add(const Table<T>& x, std::size_t row, double* out) {
        auto goes_left = [&](std::int32_t node) {
            const double v = x.at(row, static_cast<std::size_t>(feature_[node]));
            return missing_left_[node] ? !(v >= threshold_[node]) : v < threshold_[node];
        };
        walk(goes_left, 0, paths_.data(), paths_.data(), 0, 1.0, 1.0, -1, out);
    }

private:
    struct Met {
        std::int32_t feature;
        double unknown;  // the share of rows that comes this way if the feature is unknown
        double known;    // 1 if this row goes this way, else 0
        double weight;   // of all subsets with as many known features as the position in the path
    };

    static void extend(Met* path, int length, double unknown, double known, std::int32_t feature) {
        path[length] = {feature, unknown, known, length == 0 ? 1.0 : 0.0};
        for (int i = length - 1; i >= 0; --i) {
            path[i + 1].weight += known * path[i].weight * (i + 1) / (length + 1);
            path[i].weight = unknown * path[i].weight * (length - i) / (length + 1);
        }
    }

    // Takes back the extend of the feature at `at`.
    static void unwind(Met* path, int length, int at) {
        const double known = path[at].known, unknown = path[at].unknown;
        double next = path[length].weight;
        for (int i = length - 1; i >= 0; --i) {
            if (known != 0) {
                const double old = path[i].weight;
                path[i].weight = next * (length + 1) / ((i + 1) * known);
                next = old - path[i].weight * unknown * (length - i) / (length + 1);
            } else {
                path[i].weight = path[i].weight * (length + 1) / (unknown * (length - i));
            }
        }
        for (int i = at; i < length; ++i) {
            path[i].feature = path[i + 1].feature;
            path[i].unknown = path[i + 1].unknown;
            path[i].known = path[i + 1].known;
        }
    }

    // The sum of all weights after an unwind, without changing the path.
    static double sum_without(const Met* path, int length, int at) {
        const double known = path[at].known, unknown = path[at].unknown;
        double next = path[length].weight, total = 0;
        for (int i = length - 1; i >= 0; --i) {
            if (known != 0) {
                const double weight = next * (length + 1) / ((i + 1) * known);
                total += weight;
                next = path[i].weight - weight * unknown * (length - i) / (length + 1);
            } else {
                total += path[i].weight * (length + 1) / (unknown * (length - i));
            }
        }
        return total;
    }

    template <class Side>
    void walk(const Side& goes_left, std::int32_t node, const Met* parent, Met* path, int length, double unknown,
              double known, std::int32_t feature, double* out) {
        if (path != parent) std::copy(parent, parent + length, path);
        extend(path, length, unknown, known, feature);
        if (feature_[node] < 0) {
            for (int i = 1; i <= length; ++i)
                out[path[i].feature] += sum_without(path, length, i) * (path[i].known - path[i].unknown) * value_[node];
            return;
        }
        const std::int32_t mine = left_[node] + (goes_left(node) ? 0 : 1), other = 2 * left_[node] + 1 - mine;
        double before_unknown = 1, before_known = 1;
        for (int i = 1; i <= length; ++i) {
            if (path[i].feature != feature_[node]) continue;  // the same feature again counts only once
            before_unknown = path[i].unknown;
            before_known = path[i].known;
            unwind(path, length--, i);
            break;
        }
        Met* const below = path + length + 1;
        walk(goes_left, mine, path, below, length + 1, before_unknown * cover_[mine] / cover_[node], before_known,
             feature_[node], out);
        walk(goes_left, other, path, below, length + 1, before_unknown * cover_[other] / cover_[node], 0.0,
             feature_[node], out);
    }

    const std::int32_t *feature_, *left_;
    const double *threshold_, *value_, *cover_;
    const std::uint8_t* missing_left_;
    std::vector<Met> paths_;
};

}  // namespace

template <class T>
void explain(const Forest& forest, const Table<T>& x, int threads, double* out) {
    std::vector<std::size_t> depth(forest.feature.size()), deepest(forest.first.size() - 1);
    for (std::size_t t = 0; t + 1 < forest.first.size(); ++t) {
        const auto first = static_cast<std::size_t>(forest.first[t]);
        for (std::size_t i = first; i < static_cast<std::size_t>(forest.first[t + 1]); ++i) {
            deepest[t] = std::max(deepest[t], depth[i]);
            if (forest.feature[i] < 0) continue;
            const std::size_t left = first + static_cast<std::size_t>(forest.left[i]);
            depth[left] = depth[left + 1] = depth[i] + 1;  // children come after their parent
        }
    }
    constexpr std::size_t rows_at_once = 256;
    Pool pool(threads);
    std::fill(out, out + x.rows * x.cols, 0.0);
    pool.run(blocks(x.rows, rows_at_once), [&](std::size_t b) {
        const std::size_t begin = b * rows_at_once, end = std::min(x.rows, begin + rows_at_once);
        for (std::size_t t = 0; t + 1 < forest.first.size(); ++t) {
            Explainer tree(forest, static_cast<std::size_t>(forest.first[t]), deepest[t]);
            for (std::size_t r = begin; r < end; ++r) tree.add(x, r, out + r * x.cols);
        }
    });
}

template void explain(const Forest&, const Table<float>&, int, double*);
template void explain(const Forest&, const Table<double>&, int, double*);
template Forest train(const Table<float>&, const double*, double, const Settings&, Seconds&);
template Forest train(const Table<double>&, const double*, double, const Settings&, Seconds&);
template void predict(const Forest&, const Table<float>&, double, int, double*);
template void predict(const Forest&, const Table<double>&, double, int, double*);

}  // namespace kwae
