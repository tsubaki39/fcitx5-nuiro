#pragma once

#include "decoder.h"
#include <condition_variable>
#include <fcitx-utils/eventdispatcher.h>
#include <functional>
#include <future>
#include <mutex>
#include <optional>
#include <thread>

namespace nuiro {
// The worker is the sole owner of inference execution. All Fcitx objects
// and candidate lists stay on the main event loop.
class Worker {
  public:
    explicit Worker(fcitx::EventLoop &loop) {
        dispatcher_.attach(&loop);
        thread_ = std::jthread([this](std::stop_token stop) {
            std::unique_lock lock(mutex_);
            while (ready_.wait(lock, stop, [&] { return pending_.has_value(); })) {
                if (stop.stop_requested()) break;
                auto item = std::move(*pending_);
                pending_.reset();
                lock.unlock();
                item.compute(true);
                dispatcher_.schedule(std::move(item.notify));
                lock.lock();
            }
        });
    }

    std::future<Result> submit(std::function<Result()> compute, std::function<void()> notify) {
        std::packaged_task<Result(bool)> task(
            [compute = std::move(compute)](bool run) { return run ? compute() : Result{}; });
        auto result = task.get_future();
        {
            std::lock_guard lock(mutex_);
            // Another input context may still hold the superseded future.
            // Resolve it without running inference or posting a stale update.
            if (pending_) pending_->compute(false);
            pending_.emplace(std::move(task), std::move(notify));
        }
        ready_.notify_one();
        return result;
    }

  private:
    struct Item {
        std::packaged_task<Result(bool)> compute;
        std::function<void()> notify;
    };
    fcitx::EventDispatcher dispatcher_;
    std::mutex mutex_;
    std::condition_variable_any ready_;
    std::optional<Item> pending_;
    // Join before destroying the pending task and event dispatcher.
    std::jthread thread_;
};
} // namespace nuiro
