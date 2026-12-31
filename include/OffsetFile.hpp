// include/OffsetFile.hpp
#pragma once
#include <cstdint>
#include <string>
#include <functional>
#include <shared_mutex>
#include <mutex>
#include <vector>
#include "FairSharedMutex.hpp"



/*

[Header: magic string "SBIDXv1", uint64_t entry_size]
[Entry0: label0 SID0 start_tok end_tok file_start file_end]
[Entry1: ...]
...
*/

// This structure helps up maintain the sentence IDs
// these are the GPs in re-Isearch
struct OffsetEntry {
    int64_t sid;         // persistent sentence ID
    int64_t file_start;  // byte offset in sentences file
    int64_t file_end;    // byte offset in sentences file

    uint32_t  start_tok;   // token start in original sentence
    uint32_t  end_tok;     // token end in original sentence
    uint32_t  span;    // sid = ID start . sid + span = ID end

    // Increments file offsets by a given delta
    OffsetEntry& add_offset(off_t delta) {
        file_start += delta;
        file_end += delta;
	return *this;
    }
    
    // Checks if the entry is actually populated
    bool is_valid() const {
        return sid != 0 || file_start != 0 || file_end != 0;
    }
};


// include/OffsetFile.hpp
#pragma once
#include <string>
#include <cstdint>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstring>

class OffsetFile {
public:
    OffsetFile(const std::string &path, size_t max_entries, bool read_only = false);
    OffsetFile(const std::string &path, size_t max_entries, bool read_only,
               bool retain_capacity);
    ~OffsetFile();

    void resize(size_t new_capacity);

    // Are any source entries populated? An allocated .obn file can be empty.
    bool has_entries() const;

    // Iterate all valid entries. The reference is valid only during
    // the callback (retained appended-tail entries may be copied). The scan
    // holds a shared lock: callbacks must not re-enter this OffsetFile's
    // locking methods. Copy the needed entries before making mutations.
    void for_each(const std::function<void(size_t label, const OffsetEntry &)> &fn) const;

    void add_offset(off_t offset); // Increase by offset the file_start and file_end


    // The sentence id associated with a given label
    size_t get_sid(size_t label) const;
    // collect all entries for a given SID
    std::vector<std::pair<size_t, OffsetEntry>> find_by_sid(int64_t sid) const;
    std::vector<size_t> find_labels_by_sid(int64_t sid) const; // Just the labels

    OffsetEntry get(size_t label) const;
    // Copy under the mapping's read lock; false for an out-of-range slot.
    // A cleared slot is still in range and returns its zero entry.
    bool try_get(size_t label, OffsetEntry& entry) const;
    // Copy up to limit allocated slots, including cleared slots, in one
    // mapping read lock. The returned values do not borrow the mapping.
    // As with try_get, independent writers must be externally excluded.
    std::vector<OffsetEntry> snapshot_prefix(size_t limit) const;
    // Legacy borrowed pointer: caller must externally exclude writes,
    // resize, sync, other get_mut calls and destruction for its lifetime.
    // A retained writer may refresh its mapping here; do not request an
    // unmapped tail pointer from inside a locked iteration callback.
    // Prefer copied reads.
    OffsetEntry* get_mut(size_t label) const;

    size_t entry_address(size_t label) const {
      std::shared_lock<schmate::detail::FairSharedMutex> rl(rwmutex);
      return header_size + label * entry_size;
    }

    void set(size_t label, const OffsetEntry &entry);
    void flush(size_t label = 0);
    // Checked whole-file sync for an explicit publication boundary.
    // Retained writers refresh the mapping once for an appended tail.
    void sync();

    bool validate_offsets(bool fix = false, bool verbose = true);

    static size_t current_capacity(size_t filesize) {
      if (filesize > 16)
        return (filesize - 16)/sizeof(OffsetEntry);
      return 0;
    }

private:
    // Caller holds rwmutex exclusively.
    void resize_unlocked(size_t new_capacity);
    void require_usable_unlocked() const;
    void remap_unlocked() const;
    void read_unlocked(size_t label,OffsetEntry& entry) const;
    void write_unlocked(size_t label,const OffsetEntry& entry);
    size_t detect_used_entries() const;
    size_t capacity(size_t length = 0) const {
      if (length == 0) length = filesize;
      return (length - header_size)/entry_size;
    }
    size_t maplen(size_t entries = 0) const {
      if (entries == 0) entries = max_entries;
      return header_size + entries * entry_size;
    }
    bool read_only = false;
    bool retain_capacity = false;
    int fd = -1;
    mutable void *map = nullptr;
    // Retained writers keep a mapped prefix plus an exact on-disk tail.
    mutable size_t mapped_bytes = 0;
    size_t filesize = 0;
    bool positional_dirty = false;
    bool write_failed = false;
    const size_t entry_size = sizeof(OffsetEntry);
    const size_t header_size = 16; // sizeof(magic) + sizeof(entry_size)
    size_t max_entries;
    size_t used_entries;     // number actually used
    mutable schmate::detail::FairSharedMutex rwmutex; // FIFO reader/writer admission

};


