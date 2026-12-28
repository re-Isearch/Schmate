#pragma once
// Internal names reserved for the process-recoverable encoded queue.
#include <filesystem>
#include <string>
#include <stdexcept>

namespace hnswlib::hare::detail {
inline constexpr const char* pending_prefix=".hare-pending-";
inline constexpr const char* queue_name_prefix="seg-dq-";
inline constexpr const char* queue_lock_name=".hare-deferred.lock";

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
