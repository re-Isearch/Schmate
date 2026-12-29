// OBN slot overwrite and same-instance mapping-lifetime regression.
#include "OffsetFile.hpp"
#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <future>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
void require(bool ok,const char* why) { if (!ok) throw std::runtime_error(why); }
template<class F> void reject(F fn) {
    try { fn(); }
    catch (const std::logic_error&) { return; }
    throw std::runtime_error("invalid OffsetFile operation accepted");
}
struct TempDir {
    std::filesystem::path path;
    TempDir() {
        auto name=(std::filesystem::temp_directory_path()/"schmate-obn-XXXXXX").string();
        if (!::mkdtemp(name.data())) throw std::runtime_error("mkdtemp failed");
        path=name;
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path,ec);
    }
};
bool same(const OffsetEntry& a,const OffsetEntry& b) {
    return a.sid==b.sid && a.file_start==b.file_start && a.file_end==b.file_end &&
           a.start_tok==b.start_tok && a.end_tok==b.end_tok && a.span==b.span;
}
OffsetEntry entry(int64_t sid) {
    return {sid,sid*3,sid*3+13,static_cast<uint32_t>(sid%17),
            static_cast<uint32_t>(sid%17+3),static_cast<uint32_t>(sid%31+1)};
}
void audit() {
    const TempDir tmp;
    const auto path=(tmp.path/"rows.obn").string();
    const auto a=entry(101), b=entry(202), c=entry(303);
    {
        OffsetFile offsets(path,2);
        offsets.set(0,a);
        offsets.set(1,b);
        // label == capacity, not just label > capacity.
        offsets.set(2,c);
        require(same(offsets.get(0),a) && same(offsets.get(1),b) &&
                same(offsets.get(2),c),"exact-capacity append lost entries");
        require(offsets.get_sid(2)==303,"SID lookup");
        const auto capacity=OffsetFile::current_capacity(std::filesystem::file_size(path));
        require(capacity>2,"capacity did not grow");
        const auto* borrowed=offsets.get_mut(0);
        require(borrowed!=nullptr,"legacy pointer");
        // Argument may alias the old map; set must copy it before growth.
        offsets.set(capacity,*borrowed);
        require(same(offsets.get(capacity),a),"remap lost aliased input");

        OffsetEntry copy=entry(404);
        require(!offsets.try_get(std::numeric_limits<size_t>::max(),copy) &&
                same(copy,entry(404)),"out-of-range copied read");
        reject([&]{ (void)offsets.get(std::numeric_limits<size_t>::max()); });
        reject([&]{ offsets.set(std::numeric_limits<size_t>::max(),a); });
        reject([&]{ offsets.resize(std::numeric_limits<size_t>::max()); });
        require(same(offsets.get(0),a),"overflow damaged old mapping");
        offsets.set(1,{});
        require(offsets.try_get(1,copy) && !copy.is_valid(),"zeroed slot");
        offsets.set(1,c);
        require(same(offsets.get(1),c),"recycled slot overwrite");
        require(offsets.snapshot_prefix(0).empty(),"empty snapshot prefix");
        offsets.set(1,{});
        const auto saved=offsets.snapshot_prefix(3);
        require(saved.size()==3 && same(saved[0],a) && !saved[1].is_valid() &&
                same(saved[2],c),"snapshot prefix lost zero or occupied slots");
        const auto current_capacity=OffsetFile::current_capacity(std::filesystem::file_size(path));
        require(offsets.snapshot_prefix(std::numeric_limits<size_t>::max()).size()==current_capacity,
                "snapshot prefix not capped by mapping capacity");
        offsets.set(1,b);
        offsets.resize(current_capacity+1);
        require(!saved[1].is_valid() && same(saved[2],c),
                "owned snapshot changed after overwrite/remap");
        offsets.set(1,c);

        // A writer repeatedly changes one slot and forces further mapping
        // growth; copied readers must never see a torn OffsetEntry or
        // dereference the unmapped old region.
        std::atomic<bool> go{false},done{false};
        offsets.set(0,a);
        std::vector<std::future<size_t>> readers;
        for (size_t i=0;i<4;++i)
            readers.push_back(std::async(std::launch::async,[&] {
                while (!go.load(std::memory_order_acquire)) {}
                size_t checks=0;
                do {
                    OffsetEntry read{};
                    require(offsets.try_get(0,read) && (same(read,a)||same(read,b)),
                            "copied read observed torn slot");
                    const auto prefix=offsets.snapshot_prefix(3);
                    require(prefix.size()==3 && (same(prefix[0],a)||same(prefix[0],b)) &&
                            same(prefix[1],c) && same(prefix[2],c),
                            "bulk snapshot observed torn slots");
                    const auto matches=offsets.find_by_sid(303);
                    for (const auto& match : matches)
                        require(same(match.second,c),"SID scan observed torn slot");
                    ++checks;
                } while (!done.load(std::memory_order_acquire));
                return checks;
            }));
        go.store(true,std::memory_order_release);
        try {
            for (size_t i=0;i<4000;++i) {
                offsets.set(0,i%2?a:b);
                if (i%500==0) offsets.set(1000+i,c);
            }
            offsets.resize(10000);
            offsets.set(9999,c);
            offsets.set(0,a);
            offsets.flush(9999);
        } catch (...) {
            done.store(true,std::memory_order_release);
            throw;
        }
        done.store(true,std::memory_order_release);
        for (auto& reader : readers) require(reader.get()>0,"reader made no checks");
        require(same(offsets.get(9999),c) && same(offsets.get(0),a),"post-growth content");
        offsets.set(1,{});
        offsets.flush(1);
    }
    {
        OffsetFile reopened(path,0,true);
        require(same(reopened.get(0),a) && !reopened.get(1).is_valid() &&
                same(reopened.get(9999),c),"OBN reopen after recycle and growth");
        const auto prefix=reopened.snapshot_prefix(3);
        require(prefix.size()==3 && same(prefix[0],a) && !prefix[1].is_valid() &&
                same(prefix[2],c),"read-only prefix capture");
        reject([&]{ reopened.set(0,b); });
        reject([&]{ reopened.resize(20000); });
    }
}
}
int main() {
    try {
        audit();
        std::cout << "OffsetFile: exact-capacity growth, recycled-slot overwrite, copied concurrent reads, overflow and reopen passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "OffsetFile test: " << e.what() << '\n';
        return 1;
    }
}
