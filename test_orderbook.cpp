#include <cassert>
#include <iostream>
#include "orderbook.hpp"

int main() {
    OrderBook book;
    auto [first, t1] = book.submit(Side::Sell, 101, 5);
    auto [second, t2] = book.submit(Side::Sell, 101, 5);
    book.submit(Side::Sell, 102, 5);
    book.submit(Side::Buy, 99, 10);
    assert(book.best_bid().value() == 99 && book.best_ask().value() == 101);

    auto [id3, trades] = book.submit(Side::Buy, 101, 7);
    assert(trades.size() == 2);
    assert(trades[0].sell_id == first && trades[0].qty == 5);
    assert(trades[1].sell_id == second && trades[1].qty == 2);

    assert(book.cancel(second));
    auto [id4, trades2] = book.submit(Side::Buy, 105, 8);
    assert(trades2.size() == 1);
    assert(trades2[0].price == 102 && trades2[0].qty == 5);

    auto bids = book.depth(Side::Buy);
    assert(bids.size() == 2);
    assert(bids[0] == std::make_pair(105, 3));
    assert(bids[1] == std::make_pair(99, 10));
    assert(book.depth(Side::Sell).empty());
    std::cout << "All C++ tests passed\n";
}
