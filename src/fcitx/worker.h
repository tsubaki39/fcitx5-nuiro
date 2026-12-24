#pragma once

#include "decoder.h"
#include <condition_variable>
#include <deque>
#include <fcitx-utils/eventdispatcher.h>
#include <future>
#include <mutex>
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
            while (ready_.wait(lock, stop, [&] { return !queue_.empty(); })) {
                if (stop.stop_requested()) break;
                auto item = std::move(queue_.front());
                queue_.pop_front();
                lock.unlock();
                item.compute();
                dispatcher_.schedule(std::move(item.notify));
                lock.lock();
            }
        });
    }

    std::future<Result> submit(std::function<Result()> compute, std::function<void()> notify) {
        std::packaged_task<Result()> task(std::move(compute));
        auto result = task.get_future();
        {
            std::lock_guard lock(mutex_);
            queue_.push_back({std::move(task), std::move(notify)});
        }
        ready_.notify_one();
        return result;
    }

  private:
    struct Item {
        std::packaged_task<Result()> compute;
        std::function<void()> notify;
    };
    fcitx::EventDispatcher dispatcher_;
    std::mutex mutex_;
    std::condition_variable_any ready_;
    std::deque<Item> queue_;
    // Join before destroying the queue and event dispatcher.
    std::jthread thread_;
};
} // namespace nuiro
