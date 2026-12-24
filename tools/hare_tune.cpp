// HARE-Tune, phase 1: select from measured native HARE benchmark CSVs.
// No codec training, prediction or automatic benchmark execution.
#include "hnswlib/hare_config.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

using namespace hnswlib;
using Row = std::vector<std::string>;

static bool ends(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() && s.compare(s.size()-suffix.size(),suffix.size(),suffix)==0;
}

// Quoted fields, escaped double quotes, embedded line breaks and CRLF.
static bool csv_row(std::istream& in, Row& row) {
    row.clear();
    std::string field;
    bool quoted=false, closed=false, any=false;
    for (int c; (c=in.get()) != EOF;) {
        any=true;
        if (quoted) {
            if (c=='"') {
                if (in.peek()=='"') { in.get(); field+='"'; }
                else { quoted=false; closed=true; }
            } else field+=char(c);
        } else if (c==',' || c=='\n' || c=='\r') {
            row.push_back(field); field.clear(); closed=false;
            if (c!=',') {
                if (c=='\r' && in.peek()=='\n') in.get();
                return true;
            }
        } else if (c=='"' && field.empty() && !closed) {
            quoted=true;
        } else {
            if (closed || c=='"') throw std::runtime_error("invalid CSV quoting");
            field+=char(c);
        }
    }
    if (quoted) throw std::runtime_error("unterminated CSV field");
    if (any) row.push_back(field);
    return any;
}
static double number(const std::string& s) {
    size_t pos=0;
    double v=std::stod(s,&pos);
    if (pos!=s.size() || !std::isfinite(v) || v<0)
        throw std::invalid_argument("invalid nonnegative number: "+s);
    return v;
}
static size_t integer(const std::string& s) {
    if (s.empty() || s.find_first_not_of("0123456789")!=std::string::npos)
        throw std::invalid_argument("invalid integer: "+s);
    const auto v=std::stoull(s);
    if (v>std::numeric_limits<size_t>::max()) throw std::overflow_error("integer overflow");
    return static_cast<size_t>(v);
}

struct Layout {
    HareLayout layout;
    HareKernel kernel;
    HarePrecision precision;
};
static Layout layout_from_filename(const std::string& file) {
    // Match canonical probe suffixes only; never infer layout from a user label.
    for (bool f32 : {false,true}) {
        const std::string f=f32?".f32":"";
        const HarePrecision p=f32?HarePrecision::FP32:HarePrecision::FP64;
        if (ends(file,".lut8.u4"+f+".split.native.two_stage.csv"))
            return {HareLayout::Split,HareKernel::LUT8_U4,p};
        if (ends(file,".lut8.b4"+f+".split.transpose.native.two_stage.csv"))
            return {HareLayout::Transposed4,HareKernel::LUT8_B4,p};
        if (ends(file,".lut8.b8"+f+".split.transpose.native.two_stage.csv"))
            return {HareLayout::Transposed8,HareKernel::LUT8_B8,p};
        if (ends(file,".lut8.b16"+f+".split.transpose.native.two_stage.csv"))
            return {HareLayout::Transposed16,HareKernel::LUT8_B16,p};
        if (ends(file,".lut8.u8"+f+".split.native.two_stage.csv"))
            return {HareLayout::Split,HareKernel::LUT8_U8,p};
        if (ends(file,".lut8"+f+".split.native.two_stage.csv"))
            return {HareLayout::Split,HareKernel::LUT8,p};
        if (ends(file,".lut4"+f+".split.native.two_stage.csv"))
            return {HareLayout::Split,HareKernel::LUT4,p};
    }
    if (ends(file,".split.native.two_stage.csv"))
        throw std::invalid_argument("unsupported or ambiguous native kernel suffix: "+file);
    throw std::invalid_argument("only native split/transposed two-stage CSVs are supported: "+file);
}
struct Point {
    HareConfig config;
    size_t bytes=0, runs=0;
    double recall=1, mean_sum=0, worst_p95=0;
    double mean() const { return mean_sum/runs; }
    std::string name() const {
        return "HARE"+std::to_string(static_cast<unsigned>(config.residual))+
            "/"+hare_kernel_name(config.kernel)+"/"+hare_layout_name(config.layout)+
            (config.precision==HarePrecision::FP64?"/F64":"/F32");
    }
};
using Key=std::tuple<unsigned,HareLayout,HareKernel,HarePrecision,size_t>;
struct Study {
    Row identity;
    size_t n=0, q=0, dim=0, k=0;
    std::map<Key,Point> points;
};
static void load(std::istream& in, Layout layout, Study& study) {
    Row header, row;
    if (!csv_row(in,header)) throw std::runtime_error("empty CSV");
    std::map<std::string,size_t> columns;
    for (size_t i=0;i<header.size();++i)
        if (!columns.emplace(header[i],i).second) throw std::runtime_error("duplicate CSV column");
    const auto field=[&](const char* name)->const std::string& {
        auto it=columns.find(name);
        if (it==columns.end()) throw std::runtime_error(std::string("missing CSV column: ")+name);
        return row.at(it->second);
    };
    size_t rows=0;
    while (csv_row(in,row)) {
        if (row.size()==1 && row[0].empty()) continue;
        if (row.size()!=header.size()) throw std::runtime_error("CSV row width mismatch");
        Row id;
        for (auto name : {"dataset","base_file","query_file","N","Q","D","metric","normalized","k"})
            id.push_back(field(name));
        const size_t n=integer(field("N")), q=integer(field("Q")),
            d=integer(field("D")), k=integer(field("k"));
        if (!n || !q || d<2 || !k || k>n || field("metric")!="L2" || field("normalized")!="true")
            throw std::runtime_error("unsupported benchmark dimensions or metric");
        if (study.identity.empty()) {
            study.identity=id; study.n=n; study.q=q; study.dim=d; study.k=k;
        } else if (study.identity!=id) {
            throw std::runtime_error("incomparable benchmark identities: use same dataset, paths, N/Q/D, metric and k");
        }
        const auto mode=field("mode");
        if (mode.size()!=9 || mode.compare(0,8,"RaBitQHd")!=0 || mode[8]<'2' || mode[8]>'6')
            throw std::runtime_error("not a Hadamard dense mode: "+mode);
        const unsigned bits=unsigned(mode[8]-'0');
        HareConfig c;
        c.residual=static_cast<HareResidual>(bits); c.layout=layout.layout;
        c.kernel=layout.kernel; c.precision=layout.precision;
        c.candidates=integer(field("candidates"));
        validate_hare_config(c,d,n,k);
        if (d>(std::numeric_limits<size_t>::max()-7)/bits)
            throw std::overflow_error("payload width overflow");
        const size_t bytes=integer(field("data_bytes"));
        const size_t expected=24+(d+7)/8+(d*bits+7)/8;
        if (bytes!=expected) throw std::runtime_error("unexpected native record width");
        const double recall=number(field("two_stage_recall"));
        const double cap=number(field("coarse_ceiling"));
        const double mean=number(field("total_ms"))+number(field("query_encode_us"))/1000;
        // CSV lacks per-query encoding distribution: p95 is search-only.
        const double p95=number(field("total_p95_ms"));
        if (recall>1 || cap>1 || recall>cap+1e-9)
            throw std::runtime_error("invalid recall or coarse ceiling");
        Key key{bits,c.layout,c.kernel,c.precision,c.candidates};
        auto& p=study.points[key];
        p.config=c; p.bytes=bytes; ++p.runs;
        p.recall=std::min(p.recall,recall);
        p.mean_sum+=mean; p.worst_p95=std::max(p.worst_p95,p95);
        ++rows;
    }
    if (!rows) throw std::runtime_error("CSV contains no measurements");
}
struct Constraints {
    double recall=0, mean=std::numeric_limits<double>::infinity(),
           p95=std::numeric_limits<double>::infinity(), mib=std::numeric_limits<double>::infinity();
};
static bool feasible(const Point& p, size_t n, const Constraints& c) {
    return p.recall>=c.recall && p.mean()<=c.mean && p.worst_p95<=c.p95
        && double(p.bytes)*double(n)/1048576<=c.mib;
}
static bool dominates(const Point& a,const Point& b) {
    return a.recall>=b.recall && a.bytes<=b.bytes && a.mean()<=b.mean()
        && a.worst_p95<=b.worst_p95
        && (a.recall>b.recall || a.bytes<b.bytes || a.mean()<b.mean()
            || a.worst_p95<b.worst_p95);
}
static std::vector<const Point*> frontier(const Study& s,const Constraints& c) {
    std::vector<const Point*> all, result;
    for (const auto& entry:s.points)
        if (feasible(entry.second,s.n,c)) all.push_back(&entry.second);
    for (const auto* p:all)
        if (std::none_of(all.begin(),all.end(),[&](const Point* a){return dominates(*a,*p);}))
            result.push_back(p);
    std::sort(result.begin(),result.end(),[](const Point* a,const Point* b) {
        return std::tuple(a->mean(),a->worst_p95,a->bytes,-a->recall,a->name(),a->config.candidates)
             < std::tuple(b->mean(),b->worst_p95,b->bytes,-b->recall,b->name(),b->config.candidates);
    });
    return result;
}
static void check(bool ok,const char* why) { if (!ok) throw std::runtime_error(why); }
static void self_test() {
    std::istringstream csv("a,b\r\n\"x,y\",\"z\"\"w\"\r\n");
    Row row; check(csv_row(csv,row)&&row==Row{"a","b"},"CSV header");
    check(csv_row(csv,row)&&row==Row{"x,y","z\"w"},"CSV quoting");
    check(!csv_row(csv,row),"CSV EOF");
    const auto layout=layout_from_filename("a.lut8.u4.split.native.two_stage.csv");
    check(layout.kernel==HareKernel::LUT8_U4,"layout parse");
    std::istringstream data(
        "dataset,base_file,query_file,N,Q,D,metric,normalized,k,mode,data_bytes,candidates,coarse_ceiling,two_stage_recall,total_ms,total_p95_ms,query_encode_us\n"
        "fvecs,b,q,100,10,1024,L2,true,10,RaBitQHd5,792,20,1,.97,2,3,100\n"
        "fvecs,b,q,100,10,1024,L2,true,10,RaBitQHd5,792,20,1,.96,4,5,100\n"
        "fvecs,b,q,100,10,1024,L2,true,10,RaBitQHd5,792,30,1,.95,5,6,100\n"
        "fvecs,b,q,100,10,1024,L2,true,10,RaBitQHd6,920,20,1,.99,4,5,100\n");
    Study s; load(data,layout,s);
    auto f=frontier(s,Constraints{});
    check(f.size()==2 && f[0]->runs==2 && std::abs(f[0]->mean()-3.1)<1e-12
        && f[0]->recall==.96 && f[0]->worst_p95==5,"aggregation/frontier");
    Constraints c; c.recall=.98;
    f=frontier(s,c); check(f.size()==1 && f[0]->bytes==920,"recall filtering");
    c.mib=.08; check(frontier(s,c).empty(),"infeasible memory budget");
    std::cout<<"HARE-Tune selection self-test passed\n";
}
int main(int argc,char** argv) {
    try {
        Constraints c; Study study; std::vector<std::string> files;
        if (argc==2 && std::string(argv[1])=="--self-test") { self_test(); return 0; }
        for (int i=1;i<argc;++i) {
            const std::string arg=argv[i];
            if (arg=="--help") {
                std::cout<<"hare_tune [--min-recall fraction] [--max-mean-ms ms] [--max-p95-ms ms] [--max-payload-mib MiB] native.two_stage.csv ...\n";
                return 0;
            }
            if (arg=="--min-recall" || arg=="--max-mean-ms" || arg=="--max-p95-ms" || arg=="--max-payload-mib") {
                if (++i==argc) throw std::invalid_argument("missing value for "+arg);
                const double v=number(argv[i]);
                if (arg=="--min-recall") { if(v>1) throw std::invalid_argument("recall is a fraction in [0,1]"); c.recall=v; }
                else if (arg=="--max-mean-ms") c.mean=v;
                else if (arg=="--max-p95-ms") c.p95=v;
                else c.mib=v;
            } else if (arg.rfind("--",0)==0) throw std::invalid_argument("unknown option: "+arg);
            else files.push_back(arg);
        }
        if(files.empty()) throw std::invalid_argument("supply native two-stage CSVs; see --help");
        std::sort(files.begin(),files.end());
        if(std::adjacent_find(files.begin(),files.end())!=files.end())
            throw std::invalid_argument("duplicate input filename");
        for (const auto& file:files) {
            std::ifstream in(file);
            if(!in) throw std::runtime_error("cannot open "+file);
            load(in,layout_from_filename(file),study);
        }
        auto f=frontier(study,c);
        std::cout<<"HARE-Tune: N="<<study.n<<" Q="<<study.q<<" D="<<study.dim<<" k="<<study.k
                 <<"; "<<study.points.size()<<" measured operating points\n"
                 <<"Repeated rows: minimum recall, mean of run means incl. query encoding, maximum search-only p95.\n"
                 <<"Payload only; excludes scratch, rotation state, graph, RSS. Same-machine inputs required; CSV cannot verify hardware or revision.\n";
        if(f.empty()) { std::cout<<"No measured configuration satisfies constraints.\n"; return 2; }
        std::cout<<std::fixed<<std::setprecision(5)
                 <<"Pareto frontier (fastest qualifying mean first):\n"
                 <<"configuration,candidates,runs,min_recall,mean_ms,worst_search_p95_ms,payload_MiB\n";
        for(const auto* p:f)
            std::cout<<p->name()<<','<<p->config.candidates<<','<<p->runs<<','<<p->recall<<','
                     <<p->mean()<<','<<p->worst_p95<<','<<double(p->bytes)*study.n/1048576<<'\n';
        const auto& p=*f.front();
        std::cout<<"Selected: "<<p.name()<<" C="<<p.config.candidates
                 <<" (fastest measured feasible mean; validate on held-out queries)\n"
                 <<"Probe options: --hare-only --hare-bits "<<static_cast<unsigned>(p.config.residual)
                 <<" --native-split --coarse-lut "<<hare_lut_width(p.config.kernel);
        if(hare_unroll(p.config.kernel)!=1) std::cout<<" --coarse-unroll "<<hare_unroll(p.config.kernel);
        if(hare_block(p.config.kernel)!=1) std::cout<<" --coarse-block "<<hare_block(p.config.kernel);
        if(hare_transpose(p.config.layout)!=1) std::cout<<" --coarse-transpose";
        if(p.config.precision==HarePrecision::FP32) std::cout<<" --coarse-lut-f32";
        std::cout<<"\nCandidate count is the selected sweep point, not a new CLI flag.\n";
        return 0;
    } catch(const std::exception& e) { std::cerr<<"hare_tune: "<<e.what()<<'\n'; return 1; }
}
