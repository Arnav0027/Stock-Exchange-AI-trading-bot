#include <chrono>
#include <iostream>
#include <random>
#include <vector>
#include "orderbook.hpp"

int main() {
    const int n = 1000000;
    std::mt19937 rng(1);
    std::uniform_int_distribution<int> side_d(0, 1), qty_d(1, 10), off_d(-50, 50), pct(0, 99);
    OrderBook book;
    std::vector<int> live;
    long long trades = 0;
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < n; i++) {
        if (pct(rng) < 20 && !live.empty()) {
            std::uniform_int_distribution<size_t> pick(0, live.size() - 1);
            size_t k = pick(rng);
            book.cancel(live[k]);
            live[k] = live.back();
            live.pop_back();
        } else {
            Side side = side_d(rng) ? Side::Buy : Side::Sell;
            auto [id, t] = book.submit(side, 10000 + off_d(rng), qty_d(rng));
            trades += t.size();
            live.push_back(id);
        }
    }
    double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::cout << n << " operations in " << seconds << " s (" << n / seconds << " ops/s), "
              << trades << " trades\n";
}
