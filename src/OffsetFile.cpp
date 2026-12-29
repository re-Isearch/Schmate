// src/OffsetFile.cpp
#include "OffsetFile.hpp"
#include <iostream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstring>
#include <stdexcept>
#include <algorithm>
#include <limits>
#include "Logger.hpp"
#include "Util.hpp"

static const char magic[8] = "SBIDXv2";

OffsetFile::OffsetFile(const std::string &path, size_t requested_entries, bool ro)
    : OffsetFile(path,requested_entries,ro,false) {}

OffsetFile::OffsetFile(const std::string &path, size_t requested_entries, bool ro,
                       bool retain)
    : read_only(ro), retain_capacity(retain), max_entries(requested_entries)
{
    fd = ::open(path.c_str(), read_only ? O_RDONLY : O_RDWR | O_CREAT, 0644);
    if (fd < 0) throw std::runtime_error("OffsetFile: cannot open " + path);

    try {
        struct stat st;
        if (::fstat(fd, &st) < 0)
            throw std::runtime_error("OffsetFile: fstat failed");

        if (read_only) {
            // Search and inspection must never create, resize, or repair offsets.
            if (st.st_size < static_cast<off_t>(header_size) ||
                (st.st_size - header_size) % entry_size != 0)
                throw std::runtime_error("OffsetFile: malformed existing file " + path);
            filesize = static_cast<size_t>(st.st_size);
            max_entries = (filesize - header_size) / entry_size;
        } else {
            filesize = header_size + max_entries * entry_size;
            if (st.st_size > static_cast<off_t>(filesize)) {
                max_entries = capacity(st.st_size);
                filesize = header_size + max_entries * entry_size;
            }
        }

        if (st.st_size < static_cast<off_t>(header_size)) {
            if (read_only)
                throw std::runtime_error("OffsetFile: missing existing header " + path);
            if (::pwrite(fd, magic, 8, 0) != 8 ||
                ::pwrite(fd, &entry_size, sizeof(entry_size), 8) !=
                    static_cast<ssize_t>(sizeof(entry_size)))
                throw std::runtime_error("OffsetFile: cannot write header");
        } else {
            char buffer[8];
            if (::pread(fd, buffer, 8, 0) != 8 ||
                std::memcmp(buffer, magic, 8) != 0)
                throw std::runtime_error("OffsetFile: invalid magic " + path);
            size_t stored_entry_size = 0;
            if (::pread(fd, &stored_entry_size, sizeof(stored_entry_size), 8) !=
                    static_cast<ssize_t>(sizeof(stored_entry_size)) ||
                stored_entry_size != entry_size)
                throw std::runtime_error("OffsetFile: incompatible entry size " + path);
        }

        if (!read_only && ::ftruncate(fd, filesize) == -1)
            throw std::runtime_error("Failed to extend OffsetFile");

        map = ::mmap(nullptr, filesize, PROT_READ | (read_only ? 0 : PROT_WRITE),
                     read_only ? MAP_PRIVATE : MAP_SHARED, fd, 0);
        if (map == MAP_FAILED) throw std::runtime_error("OffsetFile: mmap failed");
    } catch (...) {
        ::close(fd);
        fd = -1;
        throw;
    }
}

OffsetFile::~OffsetFile() {
    if (read_only) {
        if (map && map != MAP_FAILED) ::munmap(map, filesize);
        if (fd >= 0) ::close(fd);
        return;
    }
    if (retain_capacity) {
        if (map && map != MAP_FAILED) {
            ::msync(map, filesize, MS_SYNC);
            ::munmap(map, filesize);
        }
        if (fd >= 0) ::close(fd);
        return;
    }
#if 1
    size_t shrink_to    = detect_used_entries() ;
    size_t new_filesize = maplen(shrink_to + 1);

    flush(0); // Sync
    // Unmap before truncating
    munmap(map, filesize);

    if (shrink_to == 0) {
      ftruncate(fd, 0);
    } else if (filesize > new_filesize) {
      // Shrink physical file
      ftruncate(fd, new_filesize);
      LOG_INFO_S() << "[OffsetFile] shrunk from " << max_entries << " to "
	<< shrink_to << " entries (saved " << (filesize-new_filesize) << " bytes)";
      filesize = new_filesize;
    }
#else
    if (map && map != MAP_FAILED) {
        ::msync(map, filesize, MS_SYNC);
        ::munmap(map, filesize);
    }
#endif
    if (fd >= 0) ::close(fd);
}


// Respect both addressable memory and the backing file's offset range.
static size_t max_offset_capacity(size_t header, size_t entry) {
    const uintmax_t max_bytes = std::min<uintmax_t>(
        std::numeric_limits<size_t>::max(), std::numeric_limits<off_t>::max());
    return static_cast<size_t>((max_bytes - header) / entry);
}

void OffsetFile::resize(size_t new_capacity) {
    std::unique_lock<std::shared_mutex> wl(rwmutex);
    resize_unlocked(new_capacity);
}

void OffsetFile::resize_unlocked(size_t new_capacity) {
    if (read_only) throw std::logic_error("Cannot resize read-only OffsetFile");
    if (new_capacity <= max_entries) return;
    if (new_capacity > max_offset_capacity(header_size, entry_size))
        throw std::length_error("OffsetFile capacity overflow");
    const size_t new_size = header_size + new_capacity * entry_size;

    // Extend and map before releasing the old mapping. If mapping the
    // extension fails, the existing entries and old mapping remain usable.
    // The backing file may have grown; do not truncate it as a rollback.
    if (ftruncate(fd, static_cast<off_t>(new_size)) != 0)
        throw std::runtime_error("Failed to resize offset file");
    void* replacement = ::mmap(nullptr, new_size, PROT_READ | PROT_WRITE,
                               MAP_SHARED, fd, 0);
    if (replacement == MAP_FAILED) throw std::runtime_error("Failed to mmap after resize");
    if (map && map != MAP_FAILED) ::munmap(map, filesize);
    map = replacement;
    max_entries = new_capacity;
    filesize = new_size;
    LOG_INFO_S() << "[OffsetFile] resized to " << max_entries << " entries";
}

size_t OffsetFile::get_sid(size_t label) const {
    OffsetEntry entry{};
    return try_get(label, entry) ? static_cast<size_t>(entry.sid) : 0;
}

bool OffsetFile::try_get(size_t label, OffsetEntry& entry) const {
    std::shared_lock<std::shared_mutex> rl(rwmutex);
    if (!map || map == MAP_FAILED) throw std::runtime_error("OffsetFile not opened");
    if (label >= max_entries) return false;
    const char* base = static_cast<const char*>(map) + header_size;
    std::memcpy(&entry, base + label * entry_size, entry_size);
    return true;
}

std::vector<OffsetEntry> OffsetFile::snapshot_prefix(size_t limit) const {
    std::shared_lock<std::shared_mutex> rl(rwmutex);
    if (!map || map == MAP_FAILED) throw std::runtime_error("OffsetFile not opened");
    const size_t count=std::min(limit,max_entries);
    std::vector<OffsetEntry> entries(count);
    if (count) {
        const auto* base=static_cast<const char*>(map)+header_size;
        std::memcpy(entries.data(),base,count*entry_size);
    }
    return entries;
}

OffsetEntry OffsetFile::get(size_t label) const {
    OffsetEntry entry{};
    if (!try_get(label, entry)) throw std::out_of_range("OffsetFile::get label OOB");
    return entry;
}

OffsetEntry* OffsetFile::get_mut(size_t label) const {
    if (!map) throw std::runtime_error("OffsetFile not opened");
    if (label >= max_entries) return nullptr;
    char *base = (char*)map + header_size;
    return reinterpret_cast<OffsetEntry*>(base + label * entry_size);
}

void OffsetFile::set(size_t label, const OffsetEntry &entry) {
    if (read_only) throw std::logic_error("Cannot write read-only OffsetFile");
    // A slot overwrite and any required remap form one exclusive operation
    // for readers/writers of this OffsetFile instance.
    std::unique_lock<std::shared_mutex> wl(rwmutex);
    // The caller may have passed an entry in the current mapping.
    OffsetEntry value;
    std::memcpy(&value, &entry, entry_size);
    if (label >= max_entries) {
        const size_t limit = max_offset_capacity(header_size, entry_size);
        if (label >= limit) throw std::length_error("OffsetFile label overflow");
        const size_t needed = label + 1;
        const size_t extra = label / 2 + 99;
        resize_unlocked(retain_capacity ? needed : needed + std::min(extra, limit - needed));
    }

    char *base = static_cast<char*>(map) + header_size;
    std::memcpy(base + label * entry_size, &value, entry_size);
}

void OffsetFile::flush(size_t label) {
    if (read_only) return;
    std::shared_lock<std::shared_mutex> rl(rwmutex);
    if (!map || map == MAP_FAILED) return;
    if (label >= max_entries || label == 0) {
        ::msync(map, filesize, MS_SYNC);
        return;
    }
    // msync requires a page-aligned address, even for one OffsetEntry.
    // Preserve the existing best-effort flush/error contract.
    const long page = ::sysconf(_SC_PAGESIZE);
    if (page <= 0) {
        ::msync(map, filesize, MS_SYNC);
        return;
    }
    const size_t start = header_size + label * entry_size;
    const size_t aligned = start - start % static_cast<size_t>(page);
    ::msync(static_cast<char*>(map) + aligned, start + entry_size - aligned, MS_SYNC);
}

void OffsetFile::sync() {
    if (read_only) return;
    std::shared_lock<std::shared_mutex> rl(rwmutex);
    if (!map || map == MAP_FAILED || ::msync(map, filesize, MS_SYNC) != 0)
        throw std::runtime_error("OffsetFile: checked sync failed");
}

bool OffsetFile::has_entries() const {
    std::shared_lock<std::shared_mutex> rl(rwmutex);
    if (!map || map == MAP_FAILED) return false;
    const char* base = static_cast<const char*>(map) + header_size;
    for (size_t i = 0; i < max_entries; ++i) {
        const auto* entry = reinterpret_cast<const OffsetEntry*>(base + i * entry_size);
        if (entry->is_valid()) return true;
    }
    return false;
}

void OffsetFile::for_each(const std::function<void(size_t, const OffsetEntry &)> &fn) const {
    std::shared_lock<std::shared_mutex> rl(rwmutex);
    const char *base = (const char*)map + header_size;
    for (size_t i = 0; i < max_entries; i++) {
        const OffsetEntry *e = reinterpret_cast<const OffsetEntry*>(base + i * entry_size);
        if (e->sid != 0 || e->file_start != 0 || e->file_end != 0) {
            fn(i, *e);
        }
    }
}

// While sid is unique because of chunking into different vectors it can have multiple labels
// associated with it
std::vector<std::pair<size_t, OffsetEntry>> OffsetFile::find_by_sid(int64_t sid) const {
    std::shared_lock<std::shared_mutex> rl(rwmutex);
    std::vector<std::pair<size_t, OffsetEntry>> results;
    const char *base = (const char*)map + header_size;
    for (size_t i = 0; i < max_entries; i++) {
        const OffsetEntry *e = reinterpret_cast<const OffsetEntry*>(base + i * entry_size);
        if (e->sid == sid) {
            results.emplace_back(i, *e);
        }
    }
    return results;
}

std::vector<size_t> OffsetFile::find_labels_by_sid(int64_t sid) const {
    std::shared_lock<std::shared_mutex> rl(rwmutex);
    std::vector<size_t> results;
    const char *base = (const char*)map + header_size;
    // Walk through all the labels
    for (size_t i = 0; i < max_entries; i++) {
        const OffsetEntry *e = reinterpret_cast<const OffsetEntry*>(base + i * entry_size);
        if (e->sid == sid) {
            results.emplace_back(i);
        }       
    }       
    return results;
}   

#include <iostream>

bool OffsetFile::validate_offsets(bool fix, bool verbose) {
    // Repair must not race with readers or recursively acquire set's lock.
    std::unique_lock<std::shared_mutex> wl(rwmutex);
    if (!map || map == MAP_FAILED) {
       LOG_FATAL_S()<< "OffsetFile::validate_offsets: no mmap loaded";
       return false;
    }

    size_t bad_count = 0;
    size_t total = 0;

    const char *base = (const char*)map + header_size;
    for (size_t i = 0; i < max_entries; ++i) {
        const OffsetEntry *e = reinterpret_cast<const OffsetEntry*>(base + i * entry_size);
        total++;

        // skip uninitialized
        if (e->sid == 0 && e->file_start == 0 && e->file_end == 0)
            continue;

        bool bad = false;
        if (e->file_end <= e->file_start) bad = true;
        if (e->file_end - e->file_start > (1LL << 31)) bad = true; // >2GB sanity

        if (bad) {
            bad_count++;
            if (verbose) {
                 LOG_WARN_S() << "invalid offset entry label=" << i
                          << " sid=" << e->sid
                          << " range=(" << e->file_start << "," << e->file_end << ")";
            }
            if (fix) {
                if (read_only) throw std::logic_error("Cannot write read-only OffsetFile");
                OffsetEntry zero{};
                std::memcpy(static_cast<char*>(map) + header_size + i * entry_size,
                            &zero, entry_size);
            }
        }
    }

    if (verbose) {
         LOG_INFO_S() << "validate_offsets: " << (total - bad_count)
                  << "/" << total << " valid entries"
                  << (fix && bad_count > 0 ? " (auto-fixed invalid ones)" : "");
    }

    return bad_count == 0;
}


// detect used entries without locking (caller must hold lock or accept race)
size_t OffsetFile::detect_used_entries() const
{
    if (!map) return 0;

    const char *base = (const char*)map + header_size; 
    const OffsetEntry *entries = reinterpret_cast<const OffsetEntry *>(base);
    for (size_t i = capacity(); i > 0; --i) {
       if (entries[i - 1].sid != 0) return i;
    }
    return 0;
}

void OffsetFile::add_offset(off_t offset) {
    if (read_only) throw std::logic_error("Cannot modify read-only OffsetFile");
    // 1. Acquire exclusive lock for writing
    std::unique_lock<std::shared_mutex> wl(rwmutex);
    // 2. Locate the start of the entries
    char *base = (char*)map + header_size;
    // 3. Iterate through and update existing entries
    for (size_t i = 0; i < max_entries; i++) {
        OffsetEntry *e = reinterpret_cast<OffsetEntry*>(base + i * entry_size);
        if (e->is_valid()) {
            e->add_offset(offset);
        }
    }
   // Optional: msync could be called here if you need immediate
   // durability guarantees before the lock is released.
}


/* IDEA:

// When merging from a source file into a current 'offsets' mmap:
source_offsets.for_each([&](size_t label, const OffsetEntry& e) {
    // Copy, shift, and write into the new mmap in one fluid motion
    offsets->set(new_label, OffsetEntry(e).add_offset(shift_amount));
    
    if (cfg.flush_offsets_each)
        offsets->flush(new_label);
});

// Within your merge logic:
for_each_in_source([&](size_t label, const OffsetEntry& e) {
    // 1. Logic: Copy, mutate, and set
    // This uses the new add_offset(delta) returning *this
    offsets->set(label, OffsetEntry(e).add_offset(master_delta));

    // 2. Durability:
    if (cfg.flush_offsets_each) {
        offsets->flush(label); 
    }
});

// 3. Final safety catch-all
if (!cfg.flush_offsets_each) {
    offsets->flush(0); // Triggers the 'global' msync(map, filesize, MS_SYNC)
}

*/
