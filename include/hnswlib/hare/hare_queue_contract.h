#pragma once
// Internal names reserved for the process-recoverable encoded queue.
#include <filesystem>
#include <string>
#include <stdexcept>
#include <cerrno>
#include <system_error>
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
class SourceStateLock {
    int fd_=-1;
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
        } catch (...) {
            ::close(fd_);
            fd_=-1;
            throw;
        }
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
