// OBN slot overwrite and same-instance mapping-lifetime regression.
#include "OffsetFile.hpp"
#include "FairSharedMutex.hpp"
#include <atomic>
#include <chrono>
#include <thread>
#include <cstdlib>
#include <filesystem>
#include <future>
#include <fstream>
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
void shared_admission_audit() {
    // Holding one shared lock must not serialize other readers when no
    // writer is queued. This is separate from the writer-progress stress.
    schmate::detail::FairSharedMutex mutex;
    std::shared_lock first(mutex);
    auto second=std::async(std::launch::async,[&] {
        std::shared_lock other(mutex);
    });
    const auto status=second.wait_for(std::chrono::seconds(5));
    first.unlock();
    second.get();
    require(status==std::future_status::ready,"shared lock serialized readers");
}
void retained_tail_audit() {
    const TempDir tmp;
    const auto path=(tmp.path/"retained.obn").string();
    const auto a=entry(101), b=entry(202), c=entry(303);
    const auto exact=[&](size_t n) {
        require(std::filesystem::file_size(path)==16+n*sizeof(OffsetEntry),
                "retained OBN length not exact");
    };
    {
        OffsetFile writer(path,1,false,true);
        writer.set(0,a);
        exact(1);
        OffsetFile older(path,0,true);
        // Cross several native pages without sync or borrowing a tail
        // pointer. Existing mapped slots and the new exact tail remain readable.
        for (size_t i=1;i<2001;++i) {
            writer.set(i,b);
            exact(i+1);
            require(same(writer.get(i),b),"positional tail slot unreadable");
        }
        require(same(older.get(0),a),"retained growth damaged prior mapping");
        OffsetEntry missing{};
        require(!older.try_get(1,missing),"old mapping admitted new tail");
        writer.set(2000,{});
        writer.set(1000,c);
        require(!writer.get(2000).is_valid() && same(writer.get(1000),c),
                "tail recycle failed");
        const auto copy=writer.snapshot_prefix(2001);
        require(copy.size()==2001 && same(copy.front(),a) &&
                same(copy[1000],c) && !copy.back().is_valid(),"snapshot spanning mapped prefix and tail");
        require(writer.has_entries() && writer.find_labels_by_sid(303)==std::vector<size_t>{1000},
                "tail SID scan");
        const auto matches=writer.find_by_sid(303);
        require(matches.size()==1 && matches[0].first==1000 && same(matches[0].second,c),
                "tail coordinate scan");
        size_t populated=0;
        writer.for_each([&](size_t,const OffsetEntry& e) {
            require(e.is_valid(),"invalid entry in populated tail scan");
            ++populated;
        });
        require(populated==2000,"tail iteration omitted entries");
        {
            OffsetFile fresh(path,0,true);
            require(same(fresh.get(1000),c) && !fresh.get(2000).is_valid() &&
                    fresh.snapshot_prefix(2001).size()==2001,"fresh read-only mapping missed pwrite tail");
        }
        auto* borrowed=writer.get_mut(1000);
        require(borrowed && same(*borrowed,c),"borrowed retained tail address");
        writer.set(2001,*borrowed);
        exact(2002);
        require(same(writer.get(2001),c),"aliased retained append");
        writer.resize(2050);
        exact(2050);
        require(!writer.get(2049).is_valid(),"explicit retained growth not zero-filled");
        writer.set(2049,b);
        writer.sync();
        require(same(writer.get(2049),b) && same(writer.get(1000),c),"sync remap lost tail");
        writer.set(2050,c);
        writer.flush(2050);
        exact(2051);
        reject([&]{ writer.set(std::numeric_limits<size_t>::max(),a); });
    }
    exact(2051);
    {
        OffsetFile reader(path,0,true);
        require(same(reader.get(0),a) && same(reader.get(1000),c) &&
                !reader.get(2000).is_valid() && same(reader.get(2050),c),
                "retained tail reopen");
    }
    // A partial trailing record must not be silently trimmed on reopen.
    {
        std::ofstream out(path,std::ios::binary|std::ios::app);
        out.put('x');
        require(bool(out),"partial slot fixture write");
    }
    const auto malformed=std::filesystem::file_size(path);
    bool refused=false;
    try { OffsetFile broken(path,0,false,true); }
    catch (const std::runtime_error&) { refused=true; }
    require(refused && std::filesystem::file_size(path)==malformed,
            "retained reopen repaired a partial record");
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
        std::atomic<size_t> active_readers{0};
        offsets.set(0,a);
        std::vector<std::future<size_t>> readers;
        std::future<void> writer;
        try {
            for (size_t i=0;i<4;++i)
                readers.push_back(std::async(std::launch::async,[&] {
                    while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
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
                        if (++checks==1)
                            active_readers.fetch_add(1,std::memory_order_release);
                    } while (!done.load(std::memory_order_acquire));
                    return checks;
                }));
            go.store(true,std::memory_order_release);
            const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(10);
            while (active_readers.load(std::memory_order_acquire)<readers.size()) {
                require(std::chrono::steady_clock::now()<deadline,"readers did not start");
                std::this_thread::yield();
            }
            writer=std::async(std::launch::async,[&] {
                for (size_t i=0;i<4000;++i) {
                    offsets.set(0,i%2?a:b);
                    if (i%500==0) offsets.set(1000+i,c);
                }
                offsets.resize(10000);
                offsets.set(9999,c);
                offsets.set(0,a);
                offsets.flush(9999);
            });
            // A continuous stream of readers must not starve the writer.
            // Stop the readers even on a timeout so the test diagnoses
            // starvation instead of consuming the entire CI job.
            const auto status=writer.wait_for(std::chrono::seconds(30));
            done.store(true,std::memory_order_release);
            for (auto& reader : readers) require(reader.get()>0,"reader made no checks");
            writer.get();
            require(status==std::future_status::ready,"writer starved under concurrent reads");
        } catch (...) {
            done.store(true,std::memory_order_release);
            go.store(true,std::memory_order_release);
            throw;
        }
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
        shared_admission_audit();
        retained_tail_audit();
        audit();
        std::cout << "OffsetFile: exact-capacity growth, recycled-slot overwrite, copied concurrent reads, fair writer progress, overflow and reopen passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "OffsetFile test: " << e.what() << '\n';
        return 1;
    }
}
