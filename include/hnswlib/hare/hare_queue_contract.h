#pragma once
// Internal names reserved for the process-recoverable encoded queue.
#include <filesystem>
#include <string>
#include <stdexcept>
#include <cerrno>
#include <system_error>
#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

namespace hnswlib::hare::detail {
inline constexpr const char* pending_prefix=".hare-pending-";
inline constexpr const char* queue_name_prefix="seg-dq-";
inline constexpr const char* queue_lock_name=".hare-deferred.lock";
inline constexpr const char* source_lock_name=".hare-source.lock";

// Cooperating BertIndex source/OBN mutations take Exclusive; independent
// capture takes SharedTry. Never unlink the inode. Do not retain this lock
// for numerical admission, model inference, or searching a captured view.
// The long-lived deferred owner lock is independent.
//
// The permanent inode also carries a cache-invalidation revision:
// empty = legacy/unversioned, otherwise 16 bytes (LE u64 revision and
// its bitwise complement). Advance BEFORE allowing an exclusive
// mutation, including a failed/no-op mutation. A process dying after
// the advance cannot cause a previous capture to be reused. No wrap,
// reset or unlink. This is a coherence token, not a power-loss journal.
// All writers sharing a cache-enabled namespace must be revision-aware.
class SourceStateLock {
    int fd_=-1;

    static uint64_t decode(const uint8_t* bytes) noexcept {
        uint64_t value=0;
        for (unsigned i=0;i<8;++i) value|=uint64_t(bytes[i])<<(8*i);
        return value;
    }
    static void encode(uint8_t* bytes,uint64_t value) noexcept {
        for (unsigned i=0;i<8;++i) bytes[i]=static_cast<uint8_t>(value>>(8*i));
    }

    void advance_revision() {
        const auto old=revision().value_or(0);
        if (old==std::numeric_limits<uint64_t>::max())
            throw std::length_error("HARE source revision exhausted");
        const uint64_t next=old+1;
        std::array<uint8_t,16> record{};
        encode(record.data(),next);
        encode(record.data()+8,~next);
        size_t written=0;
        while (written<record.size()) {
            const auto n=::pwrite(fd_,record.data()+written,record.size()-written,
                                  static_cast<off_t>(written));
            if (n<0 && errno==EINTR) continue;
            if (n<0) throw std::system_error(errno,std::generic_category(),"HARE source revision write");
            if (!n) throw std::runtime_error("Short HARE source revision write");
            written+=static_cast<size_t>(n);
        }
    }
public:
    enum class Mode { Exclusive, SharedTry };
    SourceStateLock(const std::filesystem::path& root,Mode mode) {
        const auto path=root/source_lock_name;
        // A shared reader can use an existing inode read-only.
        if (mode==Mode::SharedTry) {
            fd_=::open(path.c_str(),O_RDONLY|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK);
            if (fd_<0 && errno!=ENOENT)
                throw std::system_error(errno,std::generic_category(),"HARE source lock open");
        }
        if (fd_<0) fd_=::open(path.c_str(),O_RDWR|O_CREAT|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK,0600);
        if (fd_<0) throw std::system_error(errno,std::generic_category(),"HARE source lock open");
        try {
            struct stat st{};
            if (::fstat(fd_,&st)!=0)
                throw std::system_error(errno,std::generic_category(),"HARE source lock stat");
            if (!S_ISREG(st.st_mode)) throw std::invalid_argument("HARE source lock is not regular");
            int rc;
            const int operation=mode==Mode::Exclusive?LOCK_EX:(LOCK_SH|LOCK_NB);
            do { rc=::flock(fd_,operation); } while (rc!=0 && errno==EINTR);
            if (rc!=0) throw std::system_error(errno,std::generic_category(),
                "HARE source state busy or lock failed");
            if (mode==Mode::Exclusive) advance_revision();
        } catch (...) {
            ::close(fd_);
            fd_=-1;
            throw;
        }
    }
    // Caller holds this inode's shared or exclusive lock. Reject a
    // malformed/torn record rather than reset to a potentially reused
    // revision. Legacy empty locks deliberately cannot validate a cache.
    std::optional<uint64_t> revision() const {
        struct stat st{};
        if (::fstat(fd_,&st)!=0)
            throw std::system_error(errno,std::generic_category(),"HARE source revision stat");
        if (st.st_size==0) return std::nullopt;
        std::array<uint8_t,16> record{};
        if (st.st_size!=static_cast<off_t>(record.size()))
            throw std::invalid_argument("Invalid HARE source revision length");
        size_t read=0;
        while (read<record.size()) {
            const auto n=::pread(fd_,record.data()+read,record.size()-read,
                                 static_cast<off_t>(read));
            if (n<0 && errno==EINTR) continue;
            if (n<0) throw std::system_error(errno,std::generic_category(),"HARE source revision read");
            if (!n) throw std::runtime_error("Short HARE source revision read");
            read+=static_cast<size_t>(n);
        }
        const auto value=decode(record.data());
        if (!value || decode(record.data()+8)!=~value)
            throw std::invalid_argument("Invalid HARE source revision record");
        return value;
    }
    ~SourceStateLock() { if (fd_>=0) ::close(fd_); }
    SourceStateLock(const SourceStateLock&)=delete;
    SourceStateLock& operator=(const SourceStateLock&)=delete;
};

inline bool durable_name(const std::string& name) {
    return name.rfind(queue_name_prefix,0)==0;
}
inline void check_queue_name(const std::string& name) {
    if (!durable_name(name) || name.size()<=7 || name.size()>128)
        throw std::invalid_argument("invalid HARE durable batch name");
    for (unsigned char ch : name)
        if (!((ch>='a' && ch<='z') || (ch>='A' && ch<='Z') ||
              (ch>='0' && ch<='9') || ch=='-' || ch=='_' || ch=='.'))
            throw std::invalid_argument("invalid HARE durable batch name");
}
inline std::filesystem::path pending_path(const std::filesystem::path& root,
                                          const std::string& name) {
    return root/(std::string(pending_prefix)+name);
}
inline bool path_present(const std::filesystem::path& path) {
    return std::filesystem::symlink_status(path).type()!=std::filesystem::file_type::not_found;
}
} // namespace hnswlib::hare::detail
