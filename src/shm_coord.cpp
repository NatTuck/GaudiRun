#include "g2m/shm_coord.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <errno.h>
#include <fcntl.h>
#include <sched.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

namespace g2m {

namespace {
constexpr uint32_t kShmMagic = 0x47324D31u;  // "G2M1"

inline void cpu_pause() {
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_pause();
#endif
}

std::string normalize_shm_name(const std::string& name) {
    if (!name.empty() && name[0] == '/') return name;
    return "/" + name;
}
}  // namespace

ShmCoord::ShmCoord(const std::string& name, int world_size, bool owner)
    : name_(normalize_shm_name(name)), world_size_(world_size), owner_(owner) {
    if (world_size_ < 1 || world_size_ > kMaxRanks)
        throw std::invalid_argument("ShmCoord: world_size out of range 1..8");

    if (owner_) {
        shm_unlink(name_.c_str());
        fd_ = shm_open(name_.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
        if (fd_ < 0)
            throw std::runtime_error("ShmCoord: shm_open(create " + name_ + ") failed: " + std::strerror(errno));
        if (ftruncate(fd_, sizeof(ShmBoard)) != 0) {
            close(fd_);
            shm_unlink(name_.c_str());
            throw std::runtime_error(std::string("ShmCoord: ftruncate failed: ") + std::strerror(errno));
        }
    } else {
        fd_ = shm_open(name_.c_str(), O_RDWR, 0600);
        if (fd_ < 0)
            throw std::runtime_error("ShmCoord: shm_open(attach " + name_ + ") failed: " + std::strerror(errno));
    }

    void* ptr = mmap(nullptr, sizeof(ShmBoard), PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
    if (ptr == MAP_FAILED) {
        close(fd_);
        if (owner_) shm_unlink(name_.c_str());
        throw std::runtime_error(std::string("ShmCoord: mmap failed: ") + std::strerror(errno));
    }
    board_ = static_cast<ShmBoard*>(ptr);
    if (owner_) {
        std::memset(static_cast<void*>(board_), 0, sizeof(ShmBoard));
        board_->magic = kShmMagic;
        board_->world_size = static_cast<uint32_t>(world_size_);
        std::atomic_thread_fence(std::memory_order_release);
    } else {
        if (board_->magic != kShmMagic || int(board_->world_size) != world_size_) {
            munmap(board_, sizeof(ShmBoard));
            close(fd_);
            throw std::runtime_error("ShmCoord: SHM board header mismatch");
        }
    }
}

ShmCoord::~ShmCoord() {
    if (board_) munmap(board_, sizeof(ShmBoard));
    if (fd_ >= 0) close(fd_);
    if (owner_) shm_unlink(name_.c_str());
}

void ShmCoord::signal_error() noexcept {
    if (board_) board_->error_flag.store(1, std::memory_order_release);
}

bool ShmCoord::has_error() const noexcept {
    return board_ && board_->error_flag.load(std::memory_order_acquire) != 0;
}

void ShmCoord::barrier(uint64_t timeout_ms) {
    if (world_size_ <= 1) return;
    const uint32_t next_sense = local_sense_ ^ 1u;
    const uint32_t prev = board_->barrier_arrived.fetch_add(1, std::memory_order_acq_rel);
    if (prev + 1 == static_cast<uint32_t>(world_size_)) {
        board_->barrier_arrived.store(0, std::memory_order_relaxed);
        board_->barrier_sense.store(next_sense, std::memory_order_release);
    } else {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        uint32_t spin = 0;
        while (board_->barrier_sense.load(std::memory_order_acquire) != next_sense) {
            if (has_error()) throw std::runtime_error("ShmCoord: peer rank signaled error during barrier");
            if ((++spin & 4095u) == 0u) {
                if (std::chrono::steady_clock::now() >= deadline) {
                    signal_error();
                    throw std::runtime_error("ShmCoord: barrier timed out");
                }
                sched_yield();
            }
            cpu_pause();
        }
    }
    local_sense_ = next_sense;
}

void ShmCoord::broadcast_hccl_uid(int rank, hcclUniqueId& uid) {
    if (rank == 0) {
        std::memcpy(&board_->hccl_uid, &uid, sizeof(hcclUniqueId));
        board_->hccl_id_ready.store(1, std::memory_order_release);
    }
    barrier();
    if (rank != 0) {
        std::memcpy(&uid, &board_->hccl_uid, sizeof(hcclUniqueId));
    }
    barrier();
}

void ShmCoord::broadcast_hccl_uid_group(int group_id, int local_rank, hcclUniqueId& uid) {
    if (group_id < 0 || group_id >= kMaxRanks) {
        throw std::invalid_argument("ShmCoord::broadcast_hccl_uid_group: group_id out of range");
    }
    if (local_rank == 0) {
        std::memcpy(&board_->hccl_uids[group_id], &uid, sizeof(hcclUniqueId));
    }
    barrier();
    if (local_rank != 0) {
        std::memcpy(&uid, &board_->hccl_uids[group_id], sizeof(hcclUniqueId));
    }
    barrier();
}

int run_multi_rank(const std::vector<int>& modules,
                   const std::string& shm_name,
                   const std::function<int(int rank, int world_size, int module_id, const std::string& shm_name)>& worker_fn) {
    const int world_size = static_cast<int>(modules.size());
    if (world_size < 1 || world_size > kMaxRanks)
        throw std::invalid_argument("run_multi_rank: world_size must be 1..8");

    // Create SHM board in parent before forking so children inherit a ready SHM object.
    ShmCoord parent_coord(shm_name, world_size, /*owner=*/true);

    if (world_size == 1) {
        return worker_fn(0, 1, modules[0], shm_name);
    }

    std::fflush(stdout);
    std::fflush(stderr);
    std::vector<pid_t> pids(world_size, -1);
    for (int r = 0; r < world_size; ++r) {
        const pid_t pid = fork();
        if (pid < 0) {
            parent_coord.signal_error();
            for (int k = 0; k < r; ++k)
                if (pids[k] > 0) waitpid(pids[k], nullptr, 0);
            throw std::runtime_error(std::string("run_multi_rank: fork failed: ") + std::strerror(errno));
        }
        if (pid == 0) {
            // Pin each rank to a module-disjoint CPU slice so two 4-card groups (0..3 on NUMA0, 4..7 on NUMA1)
            // never contend on the same host cores when running simultaneously on an 8-card host.
            const long ncpus = sysconf(_SC_NPROCESSORS_ONLN);
            if (ncpus >= 64 && modules[r] >= 0) {
                cpu_set_t set;
                CPU_ZERO(&set);
                const long per_mod = ncpus / 8;
                const long start = (long(modules[r]) % 8) * per_mod;
                for (long c = start; c < start + std::min<long>(per_mod, 8); ++c) CPU_SET(c, &set);
                (void)sched_setaffinity(0, sizeof(set), &set);
            } else if (ncpus >= world_size * 2) {
                cpu_set_t set;
                CPU_ZERO(&set);
                const long per_rank = ncpus / world_size;
                const long start = r * per_rank;
                for (long c = start; c < start + std::min<long>(per_rank, 8); ++c) CPU_SET(c, &set);
                (void)sched_setaffinity(0, sizeof(set), &set);
            }
            int rc = 1;
            try {
                rc = worker_fn(r, world_size, modules[r], shm_name);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[rank %d mod %d] FATAL: %s\n", r, modules[r], e.what());
                std::fflush(stderr);
                try {
                    ShmCoord err_coord(shm_name, world_size, false);
                    err_coord.signal_error();
                } catch (...) {}
                rc = 2;
            }
            _exit(rc);
        }
        pids[r] = pid;
    }

    int failed = 0;
    for (int r = 0; r < world_size; ++r) {
        int status = 0;
        if (waitpid(pids[r], &status, 0) < 0) {
            ++failed;
            continue;
        }
        if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
            std::fprintf(stderr, "[parent] rank %d (mod %d, pid %d) failed: exit=%d sig=%d\n",
                         r, modules[r], int(pids[r]),
                         WIFEXITED(status) ? WEXITSTATUS(status) : -1,
                         WIFSIGNALED(status) ? WTERMSIG(status) : 0);
            ++failed;
        }
    }
    return failed == 0 ? 0 : 1;
}

}  // namespace g2m
