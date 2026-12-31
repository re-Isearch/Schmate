#pragma once

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <mutex>

namespace schmate::detail {

// Non-recursive shared/exclusive mutex with FIFO admission. Consecutive
// readers can run concurrently, but a reader arriving behind a queued
// writer cannot overtake it (nor can a stream of writers overtake a
// queued reader). The state mutex is held only for admission/exit,
// never for the protected operation.
class FairSharedMutex {
public:
    void lock() { acquire(true); }
    void unlock() { release(true); }
    void lock_shared() { acquire(false); }
    void unlock_shared() { release(false); }

private:
    struct Waiter {
        explicit Waiter(bool exclusive_) : exclusive(exclusive_) {}
        bool exclusive;
        std::condition_variable ready;
    };

    bool available(bool exclusive) const noexcept {
        return !writer_active_ && (!exclusive || active_readers_ == 0);
    }

    void admit(bool exclusive) noexcept {
        if (exclusive) writer_active_ = true;
        else ++active_readers_;
    }

    // Only the queue head can be admitted. Once that reader enters it
    // wakes the next reader, if any; a writer waits for the readers to drain.
    void notify_next() noexcept {
        if (!waiting_.empty() && available(waiting_.front()->exclusive))
            waiting_.front()->ready.notify_one();
    }

    void acquire(bool exclusive) {
        std::unique_lock<std::mutex> state(state_mutex_);
        if (waiting_.empty() && available(exclusive)) {
            admit(exclusive);
            return;
        }

        Waiter waiter(exclusive);
        waiting_.push_back(&waiter);
        try {
            waiter.ready.wait(state, [&] {
                return waiting_.front() == &waiter && available(exclusive);
            });
        } catch (...) {
            // Do not leave a dangling request or strand the next waiter
            // if waiting raises a system error.
            waiting_.erase(std::find(waiting_.begin(), waiting_.end(), &waiter));
            notify_next();
            throw;
        }
        waiting_.pop_front();
        admit(exclusive);
        notify_next();
    }

    void release(bool exclusive) {
        std::lock_guard<std::mutex> state(state_mutex_);
        if (exclusive) writer_active_ = false;
        else --active_readers_;
        notify_next();
    }

    std::mutex state_mutex_;
    std::deque<Waiter*> waiting_;
    std::size_t active_readers_ = 0;
    bool writer_active_ = false;
};

} // namespace schmate::detail
