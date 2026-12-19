// Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

#include "threadpool.h"

#include <gtest/gtest.h>

#include <atomic>
#include <stdexcept>

namespace {

using geniex::ScopedPoll;
using geniex::ThreadPool;

void runJobs(ThreadPool& pool, int n, std::atomic<int>& done) {
    for (int i = 0; i < n; ++i) pool.enqueue([&done] { ++done; });
    pool.wait();
}

TEST(ThreadPool, RunsJobsWithoutPolling) {
    ThreadPool pool;
    pool.start(2);
    std::atomic<int> done{0};
    runJobs(pool, 16, done);
    EXPECT_EQ(done, 16);
}

// A polling pool parks its workers outside a poll window, so jobs queued there
// must still wake them; inside a window the workers spin and pick jobs up.
TEST(ThreadPool, PollingPoolRunsJobsInAndOutsideAWindow) {
    ThreadPool pool;
    pool.start(2, /*cpu_mask=*/0, /*poll=*/true);
    std::atomic<int> done{0};

    runJobs(pool, 8, done);  // no window open: workers are parked
    {
        const ScopedPoll outer(&pool);
        const ScopedPoll inner(&pool);  // windows nest
        runJobs(pool, 8, done);
    }
    runJobs(pool, 8, done);  // window closed again
    EXPECT_EQ(done, 24);
}

// Unbalanced endPoll() is ignored, and a null pool is a no-op window.
TEST(ThreadPool, PollWindowEdgeCases) {
    ThreadPool pool;
    pool.start(1, /*cpu_mask=*/0, /*poll=*/true);
    pool.endPoll();
    {
        const ScopedPoll none(nullptr);
    }

    std::atomic<int> done{0};
    runJobs(pool, 4, done);
    EXPECT_EQ(done, 4);
}

TEST(ThreadPool, WaitRethrowsJobException) {
    ThreadPool pool;
    pool.start(1, /*cpu_mask=*/0, /*poll=*/true);
    const ScopedPoll window(&pool);
    pool.enqueue([] { throw std::runtime_error("job failed"); });
    EXPECT_THROW(pool.wait(), std::runtime_error);
}

}  // namespace
