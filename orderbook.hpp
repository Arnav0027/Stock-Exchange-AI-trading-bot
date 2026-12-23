#pragma once
#include <deque>
#include <functional>
#include <map>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

enum class Side { Buy, Sell };

struct Order {
    int id;
    Side side;
    int price;
    int qty;
};

struct Trade {
    int price;
    int qty;
    int buy_id;
    int sell_id;
};

class OrderBook {
public:
    std::pair<int, std::vector<Trade>> submit(Side side, int price, int qty) {
        if (price <= 0 || qty <= 0) throw std::invalid_argument("bad order");
        Order order{next_id_++, side, price, qty};
        std::vector<Trade> trades;
        if (side == Side::Buy) {
            match(order, asks_, trades);
        } else {
            match(order, bids_, trades);
        }
        if (order.qty > 0) {
            if (side == Side::Buy) {
                bids_[price].push_back(order);
            } else {
                asks_[price].push_back(order);
            }
            index_[order.id] = {side, price};
        }
        return {order.id, std::move(trades)};
    }

    bool cancel(int order_id) {
        auto it = index_.find(order_id);
        if (it == index_.end()) return false;
        auto [side, price] = it->second;
        index_.erase(it);
        if (side == Side::Buy) {
            erase_from(bids_, price, order_id);
        } else {
            erase_from(asks_, price, order_id);
        }
        return true;
    }

    std::optional<int> best_bid() const {
        if (bids_.empty()) return std::nullopt;
        return bids_.begin()->first;
    }

    std::optional<int> best_ask() const {
        if (asks_.empty()) return std::nullopt;
        return asks_.begin()->first;
    }

    std::vector<std::pair<int, int>> depth(Side side) const {
        std::vector<std::pair<int, int>> levels;
        if (side == Side::Buy) {
            collect(bids_, levels);
        } else {
            collect(asks_, levels);
        }
        return levels;
    }

private:
    using BidMap = std::map<int, std::deque<Order>, std::greater<int>>;
    using AskMap = std::map<int, std::deque<Order>>;

    template <typename Book>
    void match(Order& order, Book& opposite, std::vector<Trade>& trades) {
        while (order.qty > 0 && !opposite.empty()) {
            auto level = opposite.begin();
            bool crosses = order.side == Side::Buy ? order.price >= level->first
                                                   : order.price <= level->first;
            if (!crosses) break;
            auto& queue = level->second;
            while (order.qty > 0 && !queue.empty()) {
                Order& resting = queue.front();
                int fill = std::min(order.qty, resting.qty);
                order.qty -= fill;
                resting.qty -= fill;
                if (order.side == Side::Buy) {
                    trades.push_back({level->first, fill, order.id, resting.id});
                } else {
                    trades.push_back({level->first, fill, resting.id, order.id});
                }
                if (resting.qty == 0) {
                    index_.erase(resting.id);
                    queue.pop_front();
                }
            }
            if (queue.empty()) opposite.erase(level);
        }
    }

    template <typename Book>
    void erase_from(Book& book, int price, int order_id) {
        auto level = book.find(price);
        if (level == book.end()) return;
        auto& queue = level->second;
        for (auto it = queue.begin(); it != queue.end(); ++it) {
            if (it->id == order_id) {
                queue.erase(it);
                break;
            }
        }
        if (queue.empty()) book.erase(level);
    }

    template <typename Book>
    static void collect(const Book& book, std::vector<std::pair<int, int>>& out) {
        for (const auto& [price, queue] : book) {
            int total = 0;
            for (const auto& o : queue) total += o.qty;
            out.push_back({price, total});
        }
    }

    BidMap bids_;
    AskMap asks_;
    std::unordered_map<int, std::pair<Side, int>> index_;
    int next_id_ = 1;
};
