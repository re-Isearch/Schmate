// HARE-Tune, phase 1: select from measured native HARE benchmark CSVs.
// No codec training, prediction or automatic benchmark execution.
#include "hnswlib/hare_config.h"
#include "hnswlib/hare_utility.h"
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
enum class Objective { Mean, P95, Payload, Recall, Utility };
static const char* objective_name(Objective o) {
    switch(o) {
        case Objective::Mean: return "mean";
        case Objective::P95: return "p95";
        case Objective::Payload: return "payload";
        case Objective::Recall: return "recall";
        case Objective::Utility: return "utility";
    }
    throw std::invalid_argument("invalid objective");
}
static Objective parse_objective(const std::string& s) {
    for(auto o:{Objective::Mean,Objective::P95,Objective::Payload,Objective::Recall,Objective::Utility})
        if(s==objective_name(o)) return o;
    throw std::invalid_argument("--objective expects mean, p95, payload, recall or utility");
}
struct Constraints {
    double recall=0, mean=std::numeric_limits<double>::infinity(),
           p95=std::numeric_limits<double>::infinity(), mib=std::numeric_limits<double>::infinity();
    double recall_margin=0;
    double tuning_recall() const { return recall+recall_margin; }
    void validate() const {
        if (recall_margin>1 || tuning_recall()>1)
            throw std::invalid_argument("min recall plus recall margin must not exceed 1");
    }
};
static bool feasible(const Point& p, size_t n, const Constraints& c) {
    return p.recall>=c.tuning_recall()-1e-12 && p.mean()<=c.mean && p.worst_p95<=c.p95
        && double(p.bytes)*double(n)/1048576<=c.mib;
}
static bool dominates(const Point& a,const Point& b) {
    return a.recall>=b.recall && a.bytes<=b.bytes && a.mean()<=b.mean()
        && a.worst_p95<=b.worst_p95
        && (a.recall>b.recall || a.bytes<b.bytes || a.mean()<b.mean()
            || a.worst_p95<b.worst_p95);
}
static HareUtilityScore score(const Point& p, size_t n, const Constraints& c, const HareUtilityPolicy& policy) {
    return hare_utility(policy,c.recall,p.recall,p.mean(),double(p.bytes)*n/1048576,p.worst_p95);
}
static std::vector<const Point*> frontier(const Study& s,const Constraints& c, Objective objective=Objective::Mean,
                                          const HareUtilityPolicy& policy=HareUtilityPolicy{}) {
    std::vector<const Point*> all, result;
    for (const auto& entry:s.points)
        if (feasible(entry.second,s.n,c)) all.push_back(&entry.second);
    for (const auto* p:all)
        if (std::none_of(all.begin(),all.end(),[&](const Point* a){return dominates(*a,*p);}))
            result.push_back(p);
    std::sort(result.begin(),result.end(),[&](const Point* a,const Point* b) {
        switch(objective) {
            case Objective::Mean: break;
            case Objective::Utility: {
                const double x=score(*a,s.n,c,policy).total(), y=score(*b,s.n,c,policy).total();
                if(x!=y) return x>y;
                break;
            }
            case Objective::P95:
                if(a->worst_p95!=b->worst_p95) return a->worst_p95<b->worst_p95;
                break;
            case Objective::Payload:
                if(a->bytes!=b->bytes) return a->bytes<b->bytes;
                break;
            case Objective::Recall:
                if(a->recall!=b->recall) return a->recall>b->recall;
                break;
        }
        return std::tuple(a->mean(),a->worst_p95,a->bytes,-a->recall,a->name(),a->config.candidates)
             < std::tuple(b->mean(),b->worst_p95,b->bytes,-b->recall,b->name(),b->config.candidates);
    });
    return result;
}
// A profile is a complete, versioned snapshot of preferences, not constraints.
// Use the same field map for CLI and profile parsing.
using PolicyFields = std::map<std::string,double HareUtilityPolicy::*>;
static const PolicyFields& policy_fields() {
    static const PolicyFields fields{
        {"recall_bonus",&HareUtilityPolicy::recall_bonus},
        {"recall_saturation",&HareUtilityPolicy::recall_saturation},
        {"preferred_mean_ms",&HareUtilityPolicy::preferred_mean_ms},
        {"preferred_payload_mib",&HareUtilityPolicy::preferred_payload_mib},
        {"preferred_p95_ms",&HareUtilityPolicy::preferred_p95_ms},
        {"latency_overage_weight",&HareUtilityPolicy::latency_overage_weight},
        {"latency_overage_exponent",&HareUtilityPolicy::latency_overage_exponent},
        {"payload_overage_weight",&HareUtilityPolicy::payload_overage_weight},
        {"payload_overage_exponent",&HareUtilityPolicy::payload_overage_exponent},
        {"p95_overage_weight",&HareUtilityPolicy::p95_overage_weight},
        {"p95_overage_exponent",&HareUtilityPolicy::p95_overage_exponent}};
    return fields;
}
struct PolicyProfile {
    std::string name, revision;
    HareUtilityPolicy policy;
};
static std::string trim_policy(const std::string& s) {
    const auto first=s.find_first_not_of(" \t\r\n");
    if(first==std::string::npos) return {};
    return s.substr(first,s.find_last_not_of(" \t\r\n")-first+1);
}
static PolicyProfile read_profile(std::istream& in) {
    std::map<std::string,std::string> values;
    std::string line;
    size_t lineno=0;
    while(std::getline(in,line)) {
        ++lineno;
        line=trim_policy(line);
        if(line.empty() || line[0]=='#') continue;
        const auto eq=line.find('=');
        if(eq==std::string::npos) throw std::invalid_argument("invalid policy line "+std::to_string(lineno));
        const auto key=trim_policy(line.substr(0,eq)), value=trim_policy(line.substr(eq+1));
        if(key.empty() || value.empty() || !values.emplace(key,value).second)
            throw std::invalid_argument("empty or duplicate policy key at line "+std::to_string(lineno));
    }
    if(in.bad()) throw std::runtime_error("policy read failed");
    auto take=[&](const std::string& key) {
        auto it=values.find(key);
        if(it==values.end()) throw std::invalid_argument("missing policy key: "+key);
        auto value=it->second; values.erase(it); return value;
    };
    if(take("policy_schema")!="1") throw std::invalid_argument("unsupported policy schema");
    PolicyProfile result;
    result.name=take("profile_name");
    result.revision=take("profile_revision");
    for(const auto& token:{result.name,result.revision})
        if(token.size()>128 || token.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_.")!=std::string::npos)
            throw std::invalid_argument("invalid policy name or revision");
    for(const auto& field:policy_fields()) result.policy.*(field.second)=number(take(field.first));
    if(!values.empty()) throw std::invalid_argument("unknown policy key: "+values.begin()->first);
    result.policy.validate();
    return result;
}
// JSON uses names, not enum ordinals or an on-disk codec ABI.
static void json_string(std::ostream& out,const std::string& s) {
    const char* hex="0123456789abcdef";
    out<<'"';
    for(unsigned char c:s) {
        if(c=='"' || c=='\\') out<<'\\'<<char(c);
        else if(c<32) out<<"\\u00"<<hex[c>>4]<<hex[c&15];
        else out<<char(c);
    }
    out<<'"';
}
static void json_number(std::ostream& out,double n) {
    if(std::isfinite(n)) out<<n; else out<<"null";
}
static void export_selection(std::ostream& out,const Study& s,const Constraints& c,
                             Objective objective,const Point* p,
                             const std::vector<std::string>& files, const HareUtilityPolicy& policy=HareUtilityPolicy{},
                             const PolicyProfile* profile=nullptr, const std::string& profile_path="",
                             const std::map<std::string,double>& overrides={}) {
    out<<std::setprecision(17)
       <<"{\n  \"schema_version\": 1,\n  \"status\": \""<<(p?"selected":"infeasible")
       <<"\",\n  \"objective\": \""<<objective_name(objective)<<"\",\n  \"study\": {\"N\": "<<s.n
       <<", \"Q\": "<<s.q<<", \"D\": "<<s.dim<<", \"k\": "<<s.k
       <<", \"dataset\": ";
    json_string(out,s.identity.at(0));
    out<<", \"base_file\": "; json_string(out,s.identity.at(1));
    out<<", \"query_file\": "; json_string(out,s.identity.at(2));
    out<<", \"metric\": \"L2\", \"normalized\": true},\n"
       <<"  \"constraints\": {\"min_recall\": "<<c.recall<<", \"max_mean_ms\": ";
    json_number(out,c.mean);
    out<<", \"max_search_p95_ms\": "; json_number(out,c.p95);
    out<<", \"max_payload_mib\": "; json_number(out,c.mib);
    out<<"},\n  \"tuning_policy\": {\"recall_margin\": "<<c.recall_margin
       <<", \"min_tuning_recall\": "<<c.tuning_recall()<<"},\n";
    if(profile) {
        out<<"  \"policy_profile\": {\"schema\": 1, \"name\": ";
        json_string(out,profile->name);
        out<<", \"revision\": "; json_string(out,profile->revision);
        out<<", \"source\": "; json_string(out,profile_path);
        out<<", \"cli_overrides\": {";
        bool first=true;
        for(const auto& entry:overrides) {
            if(!first) out<<", ";
            first=false;
            json_string(out,entry.first); out<<": "<<entry.second;
        }
        out<<"}},\n";
    }
    if(objective==Objective::Utility) {
        out<<"  \"utility_policy\": {\"recall_bonus\": "<<policy.recall_bonus
           <<", \"recall_saturation\": "<<policy.recall_saturation
           <<", \"preferred_mean_ms\": "<<policy.preferred_mean_ms
           <<", \"preferred_payload_mib\": "<<policy.preferred_payload_mib
           <<", \"preferred_p95_ms\": "<<policy.preferred_p95_ms
           <<", \"latency_overage_weight\": "<<policy.latency_overage_weight
           <<", \"latency_overage_exponent\": "<<policy.latency_overage_exponent
           <<", \"payload_overage_weight\": "<<policy.payload_overage_weight
           <<", \"payload_overage_exponent\": "<<policy.payload_overage_exponent
           <<", \"p95_overage_weight\": "<<policy.p95_overage_weight
           <<", \"p95_overage_exponent\": "<<policy.p95_overage_exponent<<"},\n";
        if(p) {
            const auto v=score(*p,s.n,c,policy);
            out<<"  \"utility_score\": {\"recall_reward\": "<<v.recall_reward
               <<", \"mean_penalty\": "<<v.mean_penalty
               <<", \"payload_penalty\": "<<v.payload_penalty
               <<", \"p95_penalty\": "<<v.p95_penalty
               <<", \"total\": "<<v.total()<<"},\n";
        }
    }
    out<<"  \"inputs\": [";
    for(size_t i=0;i<files.size();++i) { if(i) out<<", "; json_string(out,files[i]); }
    out<<"],\n  \"selection\": ";
    if(!p) out<<"null";
    else {
        const auto& cfg=p->config;
        out<<"{\n    \"residual_bits\": "<<static_cast<unsigned>(cfg.residual)
           <<", \"layout\": \""<<hare_layout_name(cfg.layout)
           <<"\", \"kernel\": \""<<hare_kernel_name(cfg.kernel)
           <<"\", \"precision\": \""<<(cfg.precision==HarePrecision::FP64?"FP64":"FP32")
           <<"\", \"search\": \"two-stage\", \"native_storage\": true"
           <<", \"rotation_seed\": "<<cfg.seed<<", \"candidates\": "<<cfg.candidates
           <<",\n    \"measurements\": {\"runs\": "<<p->runs<<", \"min_recall\": "<<p->recall
           <<", \"mean_ms_including_query_encoding\": "<<p->mean()
           <<", \"worst_search_p95_ms\": "<<p->worst_p95
           <<", \"payload_bytes_per_vector\": "<<p->bytes
           <<", \"payload_mib\": "<<double(p->bytes)*s.n/1048576<<"}\n  }";
    }
    out<<",\n  \"held_out_validated\": false,\n  \"hardware_revision_verified\": false\n}\n";
    if(!out) throw std::runtime_error("JSON export failed");
}
static void export_config(std::ostream& out,const Study& s,const Constraints& constraints,Objective objective,const Point& p) {
    const auto& c=p.config;
    out<<std::setprecision(10)
       <<"# HARE-Tune research preferences (not an active HIX codec)\n"
       <<"# Objective: "<<objective_name(objective)<<"; N="<<s.n<<" Q="<<s.q<<" D="<<s.dim<<" k="<<s.k<<"\n"
       <<"# Acceptance recall: "<<constraints.recall<<"; tuning margin: "<<constraints.recall_margin
       <<"; required tuning recall: "<<constraints.tuning_recall()<<"\n"
       <<"# Minimum observed recall: "<<p.recall<<"; runs: "<<p.runs<<"\n"
       <<"# Mean ms incl. query encoding: "<<p.mean()<<"; worst search p95 ms: "<<p.worst_p95<<"\n"
       <<"# Payload MiB: "<<double(p.bytes)*s.n/1048576<<"\n"
       <<"# Held-out validation and hardware/revision verification outstanding.\n"
       <<"hare_residual_bits="<<static_cast<unsigned>(c.residual)<<'\n'
       <<"hare_layout="<<hare_layout_name(c.layout)<<'\n'
       <<"hare_kernel="<<hare_kernel_name(c.kernel)<<'\n'
       <<"hare_precision="<<(c.precision==HarePrecision::FP64?"FP64":"FP32")<<'\n'
       <<"hare_search=two-stage\n"
       <<"hare_candidates="<<c.candidates<<'\n'
       <<"hare_seed="<<c.seed<<'\n';
    if(!out) throw std::runtime_error("KV export failed");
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
    c.recall_margin=.01; c.validate();
    check(frontier(s,c).size()==1,"margin boundary");
    c.recall_margin=.011; check(frontier(s,c).empty(),"margin exclusion");
    c.recall_margin=.03;
    bool rejected=false; try { c.validate(); } catch(const std::invalid_argument&) { rejected=true; }
    check(rejected,"impossible recall margin");
    c.recall_margin=0;
    c.mib=.08; check(frontier(s,c).empty(),"infeasible memory budget");
    f=frontier(s,Constraints{},Objective::Recall);
    check(f.front()->bytes==920,"recall objective");
    f=frontier(s,Constraints{},Objective::Payload);
    check(f.front()->bytes==792,"payload objective");
    // Make a slower point with better tail latency to exercise p95 ordering.
    for(auto& entry:s.points) if(entry.second.bytes==920) entry.second.worst_p95=2;
    f=frontier(s,Constraints{},Objective::P95);
    check(f.front()->bytes==920,"p95 objective");
    std::ostringstream json;
    export_selection(json,s,Constraints{},Objective::P95,f.front(),{"a\"b.csv"});
    check(json.str().find("\"residual_bits\": 6")!=std::string::npos
        && json.str().find("a\\\"b.csv")!=std::string::npos
        && json.str().find("\"max_mean_ms\": null")!=std::string::npos,"JSON selection");
    std::ostringstream kv;
    export_config(kv,s,Constraints{},Objective::P95,*f.front());
    check(kv.str().find("hare_residual_bits=6\nhare_layout=split\nhare_kernel=lut8-u4\nhare_precision=FP64\nhare_search=two-stage\nhare_candidates=20\nhare_seed=20261223\n")!=std::string::npos,"KV export");
    std::ostringstream empty;
    export_selection(empty,s,c,Objective::Mean,nullptr,{});
    check(empty.str().find("\"selection\": null")!=std::string::npos,"JSON infeasible");
    HareUtilityPolicy utility; utility.preferred_mean_ms=3.1; utility.validate();
    const auto a=hare_utility(utility,.95,.96,3.1,1,1);
    const auto b=hare_utility(utility,.95,.97,3.1,1,1);
    check(a.total()>0 && b.total()>a.total() && b.total()-a.total()<a.total(),"diminishing recall reward");
    check(std::abs(hare_overage(140,130,.25,2)-.25*std::pow(10.0/130,2))<1e-12,"normalized overage");
    check(hare_overage(120,130,.25,2)==0,"no under-budget penalty");
    Constraints uc; uc.recall=.95;
    auto u=frontier(s,uc,Objective::Utility,utility);
    check(u.front()->bytes==792,"utility trades recall for latency");
    utility.preferred_mean_ms=5;
    u=frontier(s,uc,Objective::Utility,utility);
    check(u.front()->bytes==920,"utility rewards recall within budget");
    std::ostringstream profile_text;
    profile_text<<"# profile\r\npolicy_schema=1\r\nprofile_name=test\r\nprofile_revision=1\r\n";
    for(const auto& entry:policy_fields())
        profile_text<<entry.first<<"="<<(utility.*entry.second)<<"\r\n";
    std::istringstream profile_in(profile_text.str());
    const auto profile=read_profile(profile_in);
    check(profile.name=="test" && profile.revision=="1" && profile.policy.preferred_mean_ms==5,"policy parse");
    for(const auto& suffix:{"recall_bonus=1\n","min_recall=0\n","unknown=1\n"}) {
        std::istringstream bad(profile_text.str()+suffix);
        bool failed=false;
        try { read_profile(bad); } catch(const std::invalid_argument&) { failed=true; }
        check(failed,"policy rejects duplicate/unknown/constraint key");
    }
    std::cout<<"HARE-Tune selection self-test passed\n";
}
int main(int argc,char** argv) {
    try {
        Constraints c; Study study; std::vector<std::string> files;
        Objective objective=Objective::Mean;
        HareUtilityPolicy policy;
        std::map<std::string,std::string> policy_options;
        for(const auto& entry:policy_fields()) {
            auto flag=entry.first;
            std::replace(flag.begin(),flag.end(),'_','-');
            policy_options.emplace("--"+flag,entry.first);
        }
        std::map<std::string,double> overrides;
        std::string profile_path;
        PolicyProfile profile;
        std::string json_path, config_path;
        if (argc==2 && std::string(argv[1])=="--self-test") { self_test(); return 0; }
        for (int i=1;i<argc;++i) {
            const std::string arg=argv[i];
            if (arg=="--help") {
                std::cout<<"hare_tune [--min-recall fraction] [--recall-margin fraction] [--max-mean-ms ms] [--max-p95-ms ms] [--max-payload-mib MiB] [--objective mean|p95|payload|recall|utility] [--policy path] [--json path] [--config path] native.two_stage.csv ...\n";
                std::cout<<"Utility options (zero preferred budget disables term):\n";
                for(const auto& entry:policy_options) std::cout<<entry.first<<" "<<(policy.*policy_fields().at(entry.second))<<" (default)\n";
                return 0;
            }
            if(policy_options.count(arg)) {
                if(++i==argc) throw std::invalid_argument("missing value for "+arg);
                if(!overrides.emplace(policy_options.at(arg),number(argv[i])).second)
                    throw std::invalid_argument("duplicate utility option: "+arg);
            } else if(arg=="--policy") {
                if(++i==argc || !profile_path.empty() || !*argv[i]) throw std::invalid_argument("supply exactly one policy path");
                profile_path=argv[i];
            } else if(arg=="--objective" || arg=="--json" || arg=="--config") {
                if(++i==argc) throw std::invalid_argument("missing value for "+arg);
                if(arg=="--objective") objective=parse_objective(argv[i]);
                else { auto& path=arg=="--json"?json_path:config_path; path=argv[i]; if(path.empty()) throw std::invalid_argument("empty output path"); }
            } else if (arg=="--min-recall" || arg=="--recall-margin" || arg=="--max-mean-ms" || arg=="--max-p95-ms" || arg=="--max-payload-mib") {
                if (++i==argc) throw std::invalid_argument("missing value for "+arg);
                const double v=number(argv[i]);
                if (arg=="--min-recall") { if(v>1) throw std::invalid_argument("recall is a fraction in [0,1]"); c.recall=v; }
                else if (arg=="--recall-margin") c.recall_margin=v;
                else if (arg=="--max-mean-ms") c.mean=v;
                else if (arg=="--max-p95-ms") c.p95=v;
                else c.mib=v;
            } else if (arg.rfind("--",0)==0) throw std::invalid_argument("unknown option: "+arg);
            else files.push_back(arg);
        }
        c.validate();
        if(!profile_path.empty()) {
            if(objective!=Objective::Utility) throw std::invalid_argument("--policy requires --objective utility");
            std::ifstream in(profile_path);
            if(!in) throw std::runtime_error("cannot open policy: "+profile_path);
            profile=read_profile(in);
            policy=profile.policy;
        }
        for(const auto& entry:overrides) policy.*policy_fields().at(entry.first)=entry.second;
        if(objective==Objective::Utility) policy.validate();
        else if(!overrides.empty()) throw std::invalid_argument("utility options require --objective utility");
        if(files.empty()) throw std::invalid_argument("supply native two-stage CSVs; see --help");
        std::sort(files.begin(),files.end());
        if(std::adjacent_find(files.begin(),files.end())!=files.end())
            throw std::invalid_argument("duplicate input filename");
        for (const auto& file:files) {
            std::ifstream in(file);
            if(!in) throw std::runtime_error("cannot open "+file);
            load(in,layout_from_filename(file),study);
        }
        auto f=frontier(study,c,objective,policy);
        if(!config_path.empty() && config_path==json_path)
            throw std::invalid_argument("JSON and KV output paths must differ");
        if(!config_path.empty() && !f.empty()) {
            std::ifstream existing(config_path);
            if(existing.good()) throw std::runtime_error("KV output already exists: "+config_path);
        }
        if(!json_path.empty()) {
            // Refuse existing files rather than accidentally overwrite raw inputs.
            std::ifstream existing(json_path);
            if(existing.good()) throw std::runtime_error("JSON output already exists: "+json_path);
            std::ofstream out(json_path);
            if(!out) throw std::runtime_error("cannot open JSON output: "+json_path);
            export_selection(out,study,c,objective,f.empty()?nullptr:f.front(),files,policy,
                             profile_path.empty()?nullptr:&profile,profile_path,overrides);
            out.close();
            if(!out) throw std::runtime_error("cannot close JSON output");
        }
        if(!config_path.empty() && !f.empty()) {
            std::ifstream existing(config_path);
            if(existing.good()) throw std::runtime_error("KV output already exists: "+config_path);
            std::ofstream out(config_path);
            if(!out) throw std::runtime_error("cannot open KV output: "+config_path);
            export_config(out,study,c,objective,*f.front());
            out.close();
            if(!out) throw std::runtime_error("cannot close KV output");
        }
        if(!config_path.empty() && f.empty())
            std::cout<<"No KV configuration written (infeasible).\n";
        std::cout<<"HARE-Tune: N="<<study.n<<" Q="<<study.q<<" D="<<study.dim<<" k="<<study.k
                 <<"; "<<study.points.size()<<" measured operating points\n"
                 <<"Repeated rows: minimum recall, mean of run means incl. query encoding, maximum search-only p95.\n"
                 <<"Payload only; excludes scratch, rotation state, graph, RSS. Same-machine inputs required; CSV cannot verify hardware or revision.\n";
        std::cout<<"Acceptance recall="<<c.recall<<"; tuning margin="<<c.recall_margin
                 <<"; required tuning recall="<<c.tuning_recall()<<"\n";
        if(!profile_path.empty()) std::cout<<"Policy profile: "<<profile.name<<"@"<<profile.revision
                 <<"; CLI overrides="<<overrides.size()<<"\n";
        if(f.empty()) { std::cout<<"No measured configuration satisfies constraints.\n"; return 2; }
        std::cout<<std::fixed<<std::setprecision(5)
                 <<"Pareto frontier (objective="<<objective_name(objective)<<"):\n"
                 <<"configuration,candidates,runs,min_recall,mean_ms,worst_search_p95_ms,payload_MiB\n";
        for(const auto* p:f)
            std::cout<<p->name()<<','<<p->config.candidates<<','<<p->runs<<','<<p->recall<<','
                     <<p->mean()<<','<<p->worst_p95<<','<<double(p->bytes)*study.n/1048576<<'\n';
        if(objective==Objective::Utility) {
            std::cout<<"Utility contributions (reward minus penalties):\n"
                     <<"configuration,candidates,recall_reward,mean_penalty,payload_penalty,p95_penalty,total\n";
            for(const auto* point:f) {
                const auto v=score(*point,study.n,c,policy);
                std::cout<<point->name()<<','<<point->config.candidates<<','<<v.recall_reward<<','
                         <<v.mean_penalty<<','<<v.payload_penalty<<','<<v.p95_penalty<<','<<v.total()<<'\n';
            }
        }
        const auto& p=*f.front();
        std::cout<<"Selected: "<<p.name()<<" C="<<p.config.candidates
                 <<" (objective="<<objective_name(objective)<<"; validate on held-out queries)\n"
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
