#include "simularity/batch.hpp"

#include <algorithm>
#include <atomic>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

namespace simularity {

int require_workers(int workers) {
    if (workers < 1) {
        throw std::invalid_argument("workers must be at least 1");
    }
    return workers;
}

void parallel_for(std::size_t n, int workers, const std::function<void(std::size_t)>& fn) {
    require_workers(workers);
    if (n == 0) {
        return;
    }
    const int used = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(workers), n));
    if (used == 1) {
        for (std::size_t i = 0; i < n; ++i) {
            fn(i);
        }
        return;
    }

    std::atomic<std::size_t> next{0};
    std::atomic<bool> failed{false};
    std::exception_ptr error;
    std::mutex error_mutex;

    auto worker = [&]() {
        try {
            while (!failed.load(std::memory_order_relaxed)) {
                const std::size_t index = next.fetch_add(1, std::memory_order_relaxed);
                if (index >= n) {
                    break;
                }
                fn(index);
            }
        } catch (...) {
            failed.store(true, std::memory_order_relaxed);
            std::lock_guard<std::mutex> lock(error_mutex);
            if (!error) {
                error = std::current_exception();
            }
        }
    };

    std::vector<std::thread> threads;
    threads.reserve(static_cast<std::size_t>(used));
    try {
        for (int i = 0; i < used; ++i) {
            threads.emplace_back(worker);
        }
    } catch (...) {
        failed.store(true, std::memory_order_relaxed);
        for (std::thread& thread : threads) {
            if (thread.joinable()) {
                thread.join();
            }
        }
        throw;
    }
    for (std::thread& thread : threads) {
        thread.join();
    }
    if (error) {
        std::rethrow_exception(error);
    }
}

namespace {

BatchTraceResult trace_batch_impl(
    const CartesianObserver& observer,
    std::size_t n,
    const BatchTraceOptions& options,
    const std::function<CartesianTraceResult(std::size_t)>& trace_one
) {
    require_workers(options.workers);
    BatchTraceResult result;
    result.rays.resize(n);
    parallel_for(n, options.workers, [&](std::size_t i) { result.rays[i] = trace_one(i); });
    return result;
}

}  // namespace

BatchTraceResult trace_directions_batch(
    const CartesianObserver& observer,
    const std::vector<Vec3>& directions,
    const BatchTraceOptions& options
) {
    return trace_batch_impl(observer, directions.size(), options, [&](std::size_t i) {
        return trace_observer(observer, directions[i], options.trace);
    });
}

BatchTraceResult trace_launches_batch(
    const CartesianObserver& observer,
    const std::vector<Vec4>& launches,
    const BatchTraceOptions& options
) {
    return trace_batch_impl(observer, launches.size(), options, [&](std::size_t i) {
        return trace_launch(observer, launches[i], options.trace);
    });
}

}  // namespace simularity
