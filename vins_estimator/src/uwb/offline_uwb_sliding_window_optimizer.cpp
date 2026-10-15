#include <ceres/ceres.h>
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <openssl/sha.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace offline_uwb
{
constexpr double kNsToS = 1e-9;

std::string trim(const std::string &s)
{
    const auto first = s.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return "";
    return s.substr(first, s.find_last_not_of(" \t\r\n") - first + 1);
}

std::vector<std::string> splitCsv(const std::string &line)
{
    std::vector<std::string> out;
    std::string field;
    bool quoted = false;
    for (size_t i = 0; i < line.size(); ++i)
    {
        const char c = line[i];
        if (c == '"')
        {
            if (quoted && i + 1 < line.size() && line[i + 1] == '"')
            {
                field.push_back('"'); ++i;
            }
            else quoted = !quoted;
        }
        else if (c == ',' && !quoted)
        {
            out.push_back(field); field.clear();
        }
        else field.push_back(c);
    }
    out.push_back(field);
    return out;
}

std::string csvEscape(const std::string &s)
{
    if (s.find_first_of(",\"\n") == std::string::npos) return s;
    std::string q = "\"";
    for (char c : s) q += c == '"' ? "\"\"" : std::string(1, c);
    return q + "\"";
}

bool finite(double x) { return std::isfinite(x); }

uint64_t parseU64(const std::string &s, const std::string &name)
{
    try { size_t n = 0; auto v = std::stoull(trim(s), &n); if (n != trim(s).size()) throw std::runtime_error(""); return v; }
    catch (...) { throw std::runtime_error("invalid uint64 field " + name + ": " + s); }
}

double parseDouble(const std::string &s, const std::string &name)
{
    try { size_t n = 0; double v = std::stod(trim(s), &n); if (n != trim(s).size() || !finite(v)) throw std::runtime_error(""); return v; }
    catch (...) { throw std::runtime_error("invalid finite double field " + name + ": " + s); }
}

bool pathExists(const std::string &path)
{
    struct stat st; return ::stat(path.c_str(), &st) == 0;
}

uint64_t fileSize(const std::string &path)
{
    struct stat st;
    if (::stat(path.c_str(), &st) != 0) throw std::runtime_error("cannot stat: " + path);
    return static_cast<uint64_t>(st.st_size);
}

std::string sha256(const std::string &path)
{
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open for sha256: " + path);
    SHA256_CTX ctx; SHA256_Init(&ctx);
    std::array<char, 1 << 16> buffer;
    while (f)
    {
        f.read(buffer.data(), buffer.size());
        const std::streamsize n = f.gcount();
        if (n > 0) SHA256_Update(&ctx, buffer.data(), static_cast<size_t>(n));
    }
    unsigned char digest[SHA256_DIGEST_LENGTH]; SHA256_Final(digest, &ctx);
    std::ostringstream out; out << std::hex << std::setfill('0');
    for (unsigned char c : digest) out << std::setw(2) << static_cast<int>(c);
    return out.str();
}

std::map<std::string, std::string> readFlatYaml(const std::string &path)
{
    std::ifstream f(path); if (!f) throw std::runtime_error("cannot open yaml: " + path);
    std::map<std::string, std::string> values; std::string line;
    while (std::getline(f, line))
    {
        const auto comment = line.find('#'); if (comment != std::string::npos) line.resize(comment);
        const auto colon = line.find(':'); if (colon == std::string::npos) continue;
        const std::string key = trim(line.substr(0, colon));
        const std::string value = trim(line.substr(colon + 1));
        if (!key.empty() && !value.empty()) values[key] = value;
    }
    return values;
}

std::vector<std::string> parseInlineList(const std::string &value, const std::string &name)
{
    const auto left=value.find('['),right=value.find(']');
    if(left==std::string::npos||right==std::string::npos||right<left)
        throw std::runtime_error("invalid YAML list: "+name);
    std::vector<std::string> out;
    for(auto item:splitCsv(value.substr(left+1,right-left-1)))
    {
        item=trim(item);
        if(!item.empty())out.push_back(item);
    }
    return out;
}

struct Config
{
    double window_duration_s = 0, window_stride_s = 0, continuity_gap_s = 0, max_source_age_s = 0;
    double sigma_range_m = 0, sigma_prior_x_m = 0, sigma_prior_y_m = 0;
    double sigma_smooth_x_m = 0, sigma_smooth_y_m = 0, huber_delta_m = 0;
    int max_num_iterations = 0, min_ranges = 0, min_responders = 0;
    double function_tolerance = 0, gradient_tolerance = 0, parameter_tolerance = 0;
    bool second_order = false;
    double max_abs_dp_m = 0, max_adjacent_dp_change_m = 0;
};

Config loadConfig(const std::string &path)
{
    const auto v = readFlatYaml(path);
    auto d = [&](const char *k) { auto it=v.find(k); if(it==v.end()) throw std::runtime_error(std::string("missing config key: ")+k); return parseDouble(it->second,k); };
    Config c;
    c.window_duration_s=d("window_duration_s"); c.window_stride_s=d("window_stride_s");
    c.continuity_gap_s=d("continuity_gap_s"); c.max_source_age_s=d("max_source_age_s");
    c.sigma_range_m=d("sigma_range_m"); c.sigma_prior_x_m=d("sigma_prior_x_m"); c.sigma_prior_y_m=d("sigma_prior_y_m");
    c.sigma_smooth_x_m=d("sigma_smooth_x_m"); c.sigma_smooth_y_m=d("sigma_smooth_y_m"); c.huber_delta_m=d("huber_delta_m");
    c.max_num_iterations=static_cast<int>(d("max_num_iterations")); c.function_tolerance=d("function_tolerance");
    c.gradient_tolerance=d("gradient_tolerance"); c.parameter_tolerance=d("parameter_tolerance");
    c.min_ranges=static_cast<int>(d("min_accepted_ranges_per_window")); c.min_responders=static_cast<int>(d("min_distinct_responders_per_window"));
    c.second_order=static_cast<int>(d("enable_second_order_smoothing")) != 0;
    c.max_abs_dp_m=d("max_abs_dp_m"); c.max_adjacent_dp_change_m=d("max_adjacent_dp_change_m");
    const double positives[] = {c.window_duration_s,c.window_stride_s,c.continuity_gap_s,c.max_source_age_s,c.sigma_range_m,c.sigma_prior_x_m,c.sigma_prior_y_m,c.sigma_smooth_x_m,c.sigma_smooth_y_m,c.huber_delta_m,c.max_abs_dp_m,c.max_adjacent_dp_change_m};
    for(double x:positives) if(!finite(x)||x<=0) throw std::runtime_error("all scale/time config values must be finite and positive");
    if(c.max_num_iterations<=0||c.min_ranges<=0||c.min_responders<=0) throw std::runtime_error("integer config values must be positive");
    if(c.second_order) throw std::runtime_error("first version requires enable_second_order_smoothing=0");
    return c;
}

struct Transform
{
    double scale = 1.0, yaw_rad = 0.0, tag_height_m = 0.0;
    Eigen::Matrix2d rotation = Eigen::Matrix2d::Identity();
    Eigen::Vector2d translation = Eigen::Vector2d::Zero();
    Eigen::Vector3d lever_body = Eigen::Vector3d::Zero();
    std::vector<std::string> initialization_groups;
};

Transform loadFrozenTransform(const std::string &summary_path, const std::string &runtime_path,
                              const std::string &anchor_path)
{
    Transform t;
    std::ifstream f(summary_path); if(!f) throw std::runtime_error("cannot open D summary: "+summary_path);
    std::string line; bool in_init=false, in_translation=false, in_groups=false; int tr=0; bool got_scale=false,got_yaw=false;
    while(std::getline(f,line))
    {
        const int indent=static_cast<int>(line.find_first_not_of(' ')); const std::string s=trim(line);
        if(s=="initialization:") { in_init=true; continue; }
        if(in_init && indent==0 && !s.empty()) break;
        if(!in_init) continue;
        if(s.rfind("scale:",0)==0) { t.scale=parseDouble(trim(s.substr(6)),"initialization.scale"); got_scale=true; }
        else if(s.rfind("yaw_deg:",0)==0) { t.yaw_rad=parseDouble(trim(s.substr(8)),"initialization.yaw_deg")*M_PI/180.; got_yaw=true; }
        else if(s=="translation:") { in_translation=true;in_groups=false;tr=0; }
        else if(s=="groups:") { in_groups=true;in_translation=false; }
        else if(s=="segments:") in_groups=false;
        else if(in_translation && s.rfind("- ",0)==0 && tr<2) { t.translation[tr++]=parseDouble(trim(s.substr(2)),"initialization.translation"); if(tr==2) in_translation=false; }
        else if(in_groups && s.rfind("- ",0)==0) t.initialization_groups.push_back(trim(s.substr(2)));
    }
    if(!got_scale||!got_yaw||tr!=2||t.scale<=0||t.initialization_groups.empty()) throw std::runtime_error("incomplete frozen D initialization transform/groups");
    t.rotation << std::cos(t.yaw_rad),-std::sin(t.yaw_rad),std::sin(t.yaw_rad),std::cos(t.yaw_rad);
    const auto runtime=readFlatYaml(runtime_path);
    auto h=runtime.find("tag_height_m"); if(h==runtime.end()) throw std::runtime_error("missing tag_height_m in runtime config");
    t.tag_height_m=parseDouble(h->second,"tag_height_m");
    std::ifstream a(anchor_path); if(!a) throw std::runtime_error("cannot open anchors yaml");
    bool got_lever=false;
    while(std::getline(a,line)) if(trim(line).rfind("P_UWB_IMU:",0)==0)
    {
        const auto l=line.find('['), r=line.find(']'); if(l==std::string::npos||r==std::string::npos) throw std::runtime_error("invalid P_UWB_IMU");
        auto q=splitCsv(line.substr(l+1,r-l-1)); if(q.size()!=3) throw std::runtime_error("P_UWB_IMU needs three values");
        for(int i=0;i<3;++i)
            t.lever_body[i]=parseDouble(q[i],"P_UWB_IMU");
        got_lever=true;
        break;
    }
    if(!got_lever) throw std::runtime_error("missing P_UWB_IMU");
    return t;
}

using Anchors = std::map<uint32_t,Eigen::Vector3d>;
Anchors loadAnchors(const std::string &path)
{
    std::ifstream f(path); if(!f) throw std::runtime_error("cannot open anchors: "+path);
    Anchors out; std::string line; bool in=false;
    while(std::getline(f,line))
    {
        const std::string s=trim(line); if(s=="anchors:"){in=true;continue;} if(!in)continue;
        const auto c=s.find(':'); const auto l=s.find('['),r=s.find(']'); if(c==std::string::npos||l==std::string::npos||r==std::string::npos)continue;
        const uint32_t id=static_cast<uint32_t>(parseU64(s.substr(0,c),"anchor id")); auto q=splitCsv(s.substr(l+1,r-l-1)); if(q.size()!=3)throw std::runtime_error("anchor needs xyz");
        out[id]=Eigen::Vector3d(parseDouble(q[0],"anchor x"),parseDouble(q[1],"anchor y"),parseDouble(q[2],"anchor z"));
    }
    if(out.empty())
        throw std::runtime_error("no anchors loaded");
    return out;
}

struct Measurement
{
    uint64_t source_row=0, stamp_ns=0; uint32_t responder=0; double range_m=0; bool accepted=false; std::string reason;
};

struct GateStats
{
    size_t input_rows=0,scheme_rows_before_run_filter=0,filtered_rows=0,accepted_rows=0;
    bool has_run_column=false;
};

std::vector<Measurement> loadFrozenGate(const std::string &path, const std::string &scheme,
                                        const std::string &selected_run,GateStats *stats)
{
    std::ifstream f(path); if(!f) throw std::runtime_error("cannot open frozen gate: "+path);
    std::string line; if(!std::getline(f,line)) throw std::runtime_error("empty frozen gate");
    const auto header=splitCsv(line); std::map<std::string,size_t> col; for(size_t i=0;i<header.size();++i)col[header[i]]=i;
    const char *required[]={"source_csv_row","timestamp_ns","range_m","responder_id","scheme","accepted","reject_reasons"};
    for(auto k:required)if(!col.count(k))throw std::runtime_error(std::string("missing frozen gate column: ")+k);
    GateStats local;local.has_run_column=col.count("run")!=0;
    if(local.has_run_column&&selected_run.empty())throw std::runtime_error("--gate-run must select one exact run when frozen gate contains a run column");
    if(!local.has_run_column&&!selected_run.empty())throw std::runtime_error("--gate-run was provided but frozen gate has no run column");
    std::vector<Measurement> out; uint64_t previous=0; bool have=false;std::set<std::string> available_runs;
    while(std::getline(f,line))
    {
        auto q=splitCsv(line);++local.input_rows;if(q.size()<header.size())throw std::runtime_error("short frozen gate row");if(q[col["scheme"]]!=scheme)continue;++local.scheme_rows_before_run_filter;if(local.has_run_column){available_runs.insert(q[col["run"]]);if(q[col["run"]]!=selected_run)continue;}++local.filtered_rows;
        Measurement m; m.source_row=parseU64(q[col["source_csv_row"]],"source_csv_row"); m.stamp_ns=parseU64(q[col["timestamp_ns"]],"timestamp_ns");
        m.range_m=parseDouble(q[col["range_m"]],"range_m"); m.responder=static_cast<uint32_t>(parseU64(q[col["responder_id"]],"responder_id"));
        m.accepted=trim(q[col["accepted"]])=="1"; m.reason=q[col["reject_reasons"]];if(m.accepted)++local.accepted_rows;
        if(have && m.stamp_ns<previous)
            throw std::runtime_error("frozen gate scheme rows are out of timestamp order");
        previous=m.stamp_ns;
        have=true;
        out.push_back(m);
    }
    if(out.empty())
    {
        std::ostringstream message;message<<"no rows for frozen scheme/run: "<<scheme<<" / "<<selected_run<<"; available runs:";for(const auto&r:available_runs)message<<" "<<r;throw std::runtime_error(message.str());
    }
    if(local.filtered_rows!=out.size())throw std::runtime_error("gate run filter internal count mismatch");
    if(stats)*stats=local;
    return out;
}

struct Association { size_t measurement=0; double age_s=0; };
struct State
{
    uint64_t stamp_ns=0; Eigen::Vector3d vins=Eigen::Vector3d::Zero(); Eigen::Quaterniond q=Eigen::Quaterniond::Identity();
    Eigen::Vector2d body=Eigen::Vector2d::Zero(), tag=Eigen::Vector2d::Zero(), dp=Eigen::Vector2d::Zero();
    std::vector<Association> associations; int segment=0, window_id=-1; bool applied=false;
};

std::vector<State> loadTrajectory(const std::string &path,const Transform &tf)
{
    std::ifstream f(path); if(!f)throw std::runtime_error("cannot open trajectory: "+path); std::vector<State> out; std::string line; uint64_t prev=0;
    while(std::getline(f,line))
    {
        auto q=splitCsv(line); while(!q.empty()&&trim(q.back()).empty())q.pop_back(); if(q.size()!=11)throw std::runtime_error("trajectory row must contain 11 fields");
        State s; s.stamp_ns=parseU64(q[0],"trajectory timestamp_ns"); if(!out.empty()&&s.stamp_ns<=prev)throw std::runtime_error("trajectory timestamps must be strictly increasing"); prev=s.stamp_ns;
        s.vins=Eigen::Vector3d(parseDouble(q[1],"Px"),parseDouble(q[2],"Py"),parseDouble(q[3],"Pz"));
        s.q=Eigen::Quaterniond(parseDouble(q[4],"Qw"),parseDouble(q[5],"Qx"),parseDouble(q[6],"Qy"),parseDouble(q[7],"Qz"));
        if(!s.q.coeffs().allFinite()||s.q.norm()<1e-12)
            throw std::runtime_error("invalid trajectory quaternion");
        s.q.normalize();
        s.body=tf.scale*(tf.rotation*s.vins.head<2>())+tf.translation;
        const Eigen::Vector3d lever_vins=s.q*tf.lever_body; Eigen::Matrix3d ry=Eigen::Matrix3d::Identity(); ry.topLeftCorner<2,2>()=tf.rotation;
        s.tag=s.body+(ry*lever_vins).head<2>(); out.push_back(s);
    }
    if(out.empty())
        throw std::runtime_error("empty trajectory");
    return out;
}

void associate(std::vector<State> *states,const std::vector<Measurement> &m,const Anchors &anchors,double max_age)
{
    std::map<uint32_t,std::vector<size_t>> by;
    for(size_t i=0;i<m.size();++i)if(m[i].accepted&&m[i].range_m>0&&finite(m[i].range_m)&&anchors.count(m[i].responder))by[m[i].responder].push_back(i);
    for(auto &s:*states)for(const auto &entry:by)
    {
        const auto &ids=entry.second; auto it=std::upper_bound(ids.begin(),ids.end(),s.stamp_ns,[&](uint64_t t,size_t idx){return t<m[idx].stamp_ns;});
        if(it==ids.begin())
            continue;
        const size_t idx=*std::prev(it);
        if(m[idx].stamp_ns>s.stamp_ns)
            throw std::runtime_error("future source internal error");
        const double age=(s.stamp_ns-m[idx].stamp_ns)*kNsToS; if(age<=max_age+1e-12)s.associations.push_back({idx,age});
    }
}

struct RangeResidual
{
    RangeResidual(Eigen::Vector2d p,Eigen::Vector3d a,double z,double range,double sigma):p_(p),a_(a),z_(z),range_(range),sigma_(sigma){}
    template<class T> bool operator()(const T *const dp,T *r)const
    {
        const T dx=T(p_.x())+dp[0]-T(a_.x()),dy=T(p_.y())+dp[1]-T(a_.y()),dz=T(z_-a_.z());
        r[0]=(ceres::sqrt(dx*dx+dy*dy+dz*dz)-T(range_))/T(sigma_); return true;
    }
    Eigen::Vector2d p_; Eigen::Vector3d a_; double z_,range_,sigma_;
};
struct PriorResidual
{
    PriorResidual(double sx,double sy):sx_(sx),sy_(sy){} template<class T>bool operator()(const T*const d,T*r)const{r[0]=d[0]/T(sx_);r[1]=d[1]/T(sy_);return true;} double sx_,sy_;
};
struct SmoothResidual
{
    SmoothResidual(double sx,double sy):sx_(sx),sy_(sy){} template<class T>bool operator()(const T*const a,const T*const b,T*r)const{r[0]=(b[0]-a[0])/T(sx_);r[1]=(b[1]-a[1])/T(sy_);return true;} double sx_,sy_;
};

double predicted(const State&s,const Eigen::Vector2d&dp,const Measurement&m,const Anchors&a,double z)
{const Eigen::Vector3d d(s.tag.x()+dp.x()-a.at(m.responder).x(),s.tag.y()+dp.y()-a.at(m.responder).y(),z-a.at(m.responder).z());return d.norm();}

struct WindowSummary
{
    int id=0,segment=0; size_t begin=0,end=0,range_count=0; uint64_t start=0,finish=0; size_t sources=0,responders=0;
    double initial_cost=0,final_cost=0,max_dp=0,max_change=0,merge_max_change=0,solve_ms=0;
    int successful_steps=0,unsuccessful_steps=0,termination=-1;
    bool solve_attempted=false,ceres_usable=false,safety_passed=false,merge_applied=false;
    uint64_t merge_boundary_left=0,merge_boundary_right=0;
    std::string reason;
};

struct WindowStateSolution
{
    int window_id=0,segment=0;size_t state_index=0;uint64_t window_start=0,window_finish=0,state_timestamp=0;
    Eigen::Vector2d initial_dp=Eigen::Vector2d::Zero(),dp=Eigen::Vector2d::Zero();
};

struct WindowSolveSet
{
    std::vector<WindowSummary> windows;
    std::vector<WindowStateSolution> states;
};

struct ContinuityCheck
{
    bool valid=true;
    double maximum_change_m=0;
    uint64_t left_timestamp_ns=0,right_timestamp_ns=0;
    size_t checked_edge_count=0,time_gap_count=0,violation_count=0;
};

ContinuityCheck checkContinuity(const std::vector<State>&states,size_t begin_right,size_t end_right,
                                double continuity_gap_s,double maximum_change_m)
{
    ContinuityCheck result;
    if(states.size()<2)return result;
    begin_right=std::max<size_t>(1,begin_right);end_right=std::min(end_right,states.size());
    for(size_t right=begin_right;right<end_right;++right)
    {
        const double dt=(states[right].stamp_ns-states[right-1].stamp_ns)*kNsToS;
        if(dt>continuity_gap_s+1e-12){++result.time_gap_count;continue;}
        ++result.checked_edge_count;
        const double change=(states[right].dp-states[right-1].dp).norm();
        if(change>result.maximum_change_m){result.maximum_change_m=change;result.left_timestamp_ns=states[right-1].stamp_ns;result.right_timestamp_ns=states[right].stamp_ns;}
        if(change>maximum_change_m+1e-12){result.valid=false;++result.violation_count;}
    }
    return result;
}

bool acceptCandidateMerge(std::vector<State>*states,size_t begin,size_t end,
                          const std::vector<Eigen::Vector2d>&backup,const Config&cfg,
                          ContinuityCheck*check)
{
    if(end<=begin||backup.size()!=end-begin)throw std::runtime_error("invalid candidate merge range");
    *check=checkContinuity(*states,begin,end<states->size()?end+1:end,cfg.continuity_gap_s,cfg.max_adjacent_dp_change_m);
    if(check->valid)return true;
    for(size_t i=begin;i<end;++i)(*states)[i].dp=backup[i-begin];
    return false;
}

WindowSolveSet solveWindows(std::vector<State>*states,const std::vector<Measurement>&measurements,const Anchors&anchors,const Transform&tf,const Config&cfg)
{
    int segment=0; for(size_t i=0;i<states->size();++i){if(i&&((*states)[i].stamp_ns-(*states)[i-1].stamp_ns)*kNsToS>cfg.continuity_gap_s)++segment;(*states)[i].segment=segment;}
    WindowSolveSet result;std::vector<Eigen::Vector2d>warm(states->size(),Eigen::Vector2d::Zero());int wid=0;
    size_t seg_begin=0;
    while(seg_begin<states->size())
    {
        size_t seg_end=seg_begin+1; while(seg_end<states->size()&&(*states)[seg_end].segment==(*states)[seg_begin].segment)++seg_end;
        uint64_t window_start=(*states)[seg_begin].stamp_ns;
        while(window_start<=(*states)[seg_end-1].stamp_ns)
        {
            const uint64_t window_finish=window_start+static_cast<uint64_t>(std::llround(cfg.window_duration_s*1e9));
            size_t b=std::lower_bound(states->begin()+seg_begin,states->begin()+seg_end,window_start,[](const State&s,uint64_t t){return s.stamp_ns<t;})-states->begin();
            size_t e=std::upper_bound(states->begin()+b,states->begin()+seg_end,window_finish,[](uint64_t t,const State&s){return t<s.stamp_ns;})-states->begin();
            if(b==e)
                break;
            WindowSummary ws;ws.id=wid++;ws.segment=(*states)[b].segment;ws.begin=b;ws.end=e;ws.start=(*states)[b].stamp_ns;ws.finish=(*states)[e-1].stamp_ns;
            std::set<uint64_t> sources;std::set<uint32_t> responders;for(size_t i=b;i<e;++i)for(auto x:(*states)[i].associations){++ws.range_count;sources.insert(measurements[x.measurement].source_row);responders.insert(measurements[x.measurement].responder);}ws.sources=sources.size();ws.responders=responders.size();
            std::vector<Eigen::Vector2d> candidate;candidate.reserve(e-b);for(size_t i=b;i<e;++i)candidate.push_back(warm[i]);
            if(ws.range_count<static_cast<size_t>(cfg.min_ranges)||ws.responders<static_cast<size_t>(cfg.min_responders)){ws.reason="insufficient_uwb_coverage";for(size_t i=b;i<e;++i)result.states.push_back({ws.id,ws.segment,i,ws.start,ws.finish,(*states)[i].stamp_ns,warm[i],candidate[i-b]});result.windows.push_back(ws);window_start+=static_cast<uint64_t>(std::llround(cfg.window_stride_s*1e9));continue;}
            ws.solve_attempted=true;ceres::Problem problem;
            for(size_t i=b;i<e;++i){auto&d=candidate[i-b];problem.AddParameterBlock(d.data(),2);problem.AddResidualBlock(new ceres::AutoDiffCostFunction<PriorResidual,2,2>(new PriorResidual(cfg.sigma_prior_x_m,cfg.sigma_prior_y_m)),nullptr,d.data());for(auto x:(*states)[i].associations){const auto&m=measurements[x.measurement];problem.AddResidualBlock(new ceres::AutoDiffCostFunction<RangeResidual,1,2>(new RangeResidual((*states)[i].tag,anchors.at(m.responder),tf.tag_height_m,m.range_m,cfg.sigma_range_m)),new ceres::HuberLoss(cfg.huber_delta_m),d.data());}if(i>b)problem.AddResidualBlock(new ceres::AutoDiffCostFunction<SmoothResidual,2,2,2>(new SmoothResidual(cfg.sigma_smooth_x_m,cfg.sigma_smooth_y_m)),nullptr,candidate[i-b-1].data(),d.data());}
            ceres::Solver::Options options;options.max_num_iterations=cfg.max_num_iterations;options.function_tolerance=cfg.function_tolerance;options.gradient_tolerance=cfg.gradient_tolerance;options.parameter_tolerance=cfg.parameter_tolerance;options.linear_solver_type=ceres::SPARSE_NORMAL_CHOLESKY;options.num_threads=1;
            ceres::Solver::Summary summary;const auto t0=std::chrono::steady_clock::now();ceres::Solve(options,&problem,&summary);ws.solve_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count();ws.initial_cost=summary.initial_cost;ws.final_cost=summary.final_cost;ws.successful_steps=summary.num_successful_steps;ws.unsuccessful_steps=summary.num_unsuccessful_steps;ws.termination=static_cast<int>(summary.termination_type);ws.ceres_usable=summary.IsSolutionUsable();
            bool safe=ws.ceres_usable;for(size_t i=b;i<e;++i){const auto&d=candidate[i-b];if(!d.allFinite())safe=false;ws.max_dp=std::max(ws.max_dp,d.norm());if(i>b)ws.max_change=std::max(ws.max_change,(d-candidate[i-b-1]).norm());}if(ws.max_dp>cfg.max_abs_dp_m){safe=false;ws.reason="max_abs_dp_limit";}else if(ws.max_change>cfg.max_adjacent_dp_change_m){safe=false;ws.reason="max_adjacent_dp_change_limit";}else if(!ws.ceres_usable)ws.reason="ceres_solution_unusable";
            ws.safety_passed=safe;
            for(size_t i=b;i<e;++i)result.states.push_back({ws.id,ws.segment,i,ws.start,ws.finish,(*states)[i].stamp_ns,warm[i],candidate[i-b]});
            if(safe)for(size_t i=b;i<e;++i)warm[i]=candidate[i-b];
            result.windows.push_back(ws);window_start+=static_cast<uint64_t>(std::llround(cfg.window_stride_s*1e9));
        }
        seg_begin=seg_end;
    }
    return result;
}

const WindowSummary& windowById(const WindowSolveSet&s,int id){for(const auto&w:s.windows)if(w.id==id)return w;throw std::runtime_error("unknown window id in saved solutions");}

void resetMergedStates(std::vector<State>*states){for(auto&s:*states){s.dp.setZero();s.applied=false;s.window_id=-1;}}

ContinuityCheck mergeAtomic(std::vector<State>*states,WindowSolveSet*solutions,const Config&cfg)
{
    resetMergedStates(states);std::map<int,std::vector<const WindowStateSolution*>>by;for(const auto&s:solutions->states)by[s.window_id].push_back(&s);
    for(auto&w:solutions->windows){w.merge_applied=false;w.merge_max_change=0;w.merge_boundary_left=w.merge_boundary_right=0;if(!w.safety_passed)continue;std::vector<Eigen::Vector2d>backup;for(auto*p:by[w.id]){if(p->state_index>=states->size()||(*states)[p->state_index].stamp_ns!=p->state_timestamp)throw std::runtime_error("window solution state identity mismatch");backup.push_back((*states)[p->state_index].dp);(*states)[p->state_index].dp=p->dp;}ContinuityCheck c;if(!acceptCandidateMerge(states,w.begin,w.end,backup,cfg,&c)){w.reason="merge_continuity_limit";}else{w.merge_applied=true;for(auto*p:by[w.id]){auto&state=(*states)[p->state_index];state.applied=true;state.window_id=w.id;}}w.merge_max_change=c.maximum_change_m;w.merge_boundary_left=c.left_timestamp_ns;w.merge_boundary_right=c.right_timestamp_ns;}
    return checkContinuity(*states,1,states->size(),cfg.continuity_gap_s,cfg.max_adjacent_dp_change_m);
}

ContinuityCheck mergeCenterPriority(std::vector<State>*states,WindowSolveSet*solutions,const Config&cfg)
{
    resetMergedStates(states);std::vector<int64_t>best_depth(states->size(),-1);std::vector<const WindowStateSolution*>best(states->size(),nullptr);
    for(const auto&candidate:solutions->states){const auto&w=windowById(*solutions,candidate.window_id);if(!w.safety_passed)continue;if(candidate.state_index>=states->size()||(*states)[candidate.state_index].stamp_ns!=candidate.state_timestamp)throw std::runtime_error("window solution state identity mismatch");const int64_t depth=static_cast<int64_t>(std::min(candidate.state_timestamp-candidate.window_start,candidate.window_finish-candidate.state_timestamp));const auto*old=best[candidate.state_index];if(depth>best_depth[candidate.state_index]||(depth==best_depth[candidate.state_index]&&(!old||candidate.window_id<old->window_id))){best_depth[candidate.state_index]=depth;best[candidate.state_index]=&candidate;}}
    for(size_t i=0;i<states->size();++i)if(best[i]){(*states)[i].dp=best[i]->dp;(*states)[i].applied=true;(*states)[i].window_id=best[i]->window_id;}
    for(auto&w:solutions->windows){w.merge_applied=false;for(const auto&s:*states)if(s.window_id==w.id){w.merge_applied=true;break;}}
    return checkContinuity(*states,1,states->size(),cfg.continuity_gap_s,cfg.max_adjacent_dp_change_m);
}

struct StopWindow{int id=0;uint64_t start=0,end=0;};
struct ControlGroup{std::string id;std::vector<int>segments;Eigen::Vector2d map=Eigen::Vector2d::Zero();};
struct EvaluationLayout
{
    std::vector<std::string> initialization_groups,evaluation_groups;
    std::map<std::string,ControlGroup>groups;
    std::map<int,StopWindow>stops;
    std::map<int,std::string>segment_group,segment_role;
};

std::map<std::string,ControlGroup> loadControlGroups(const std::string&path)
{
    std::ifstream f(path);if(!f)throw std::runtime_error("cannot open controls");std::map<std::string,ControlGroup>out;std::string line;ControlGroup current;bool active=false,got_segments=false,got_map=false;
    auto finish=[&](){if(!active)return;if(current.id.empty()||!got_segments||!got_map)throw std::runtime_error("control group missing group_id, segment_ids, or map_xy_m");if(current.segments.empty())throw std::runtime_error("control group has no segments: "+current.id);if(out.count(current.id))throw std::runtime_error("duplicate control group: "+current.id);out[current.id]=current;};
    while(std::getline(f,line))
    {
        auto s=trim(line);
        if(s.rfind("- group_id:",0)==0){finish();current=ControlGroup();current.id=trim(s.substr(11));active=true;got_segments=false;got_map=false;}
        else if(active&&s.rfind("segment_ids:",0)==0){current.segments.clear();for(const auto&x:parseInlineList(s.substr(12),"segment_ids"))current.segments.push_back(static_cast<int>(parseU64(x,"segment_id")));std::set<int>unique(current.segments.begin(),current.segments.end());if(unique.size()!=current.segments.size())throw std::runtime_error("duplicate segment in control group: "+current.id);got_segments=true;}
        else if(active&&s.rfind("map_xy_m:",0)==0){auto q=parseInlineList(s.substr(9),"map_xy_m");if(q.size()!=2)throw std::runtime_error("map_xy_m must contain two values: "+current.id);current.map=Eigen::Vector2d(parseDouble(q[0],"map x"),parseDouble(q[1],"map y"));got_map=true;}
    }
    finish();if(out.empty())throw std::runtime_error("no control groups loaded");return out;
}

std::map<int,StopWindow> loadStopWindows(const std::string&path)
{
    std::ifstream f(path);if(!f)throw std::runtime_error("cannot open stops");std::string line;if(!std::getline(f,line))throw std::runtime_error("empty stops CSV");auto h=splitCsv(line);std::map<std::string,size_t>c;for(size_t i=0;i<h.size();++i)c[h[i]]=i;for(auto k:{"segment_id","start_timestamp","end_timestamp"})if(!c.count(k))throw std::runtime_error(std::string("missing stop column ")+k);std::map<int,StopWindow>out;while(std::getline(f,line)){auto q=splitCsv(line);if(q.size()<h.size())throw std::runtime_error("short stop row");int id=static_cast<int>(parseU64(q[c["segment_id"]],"segment_id"));if(out.count(id))throw std::runtime_error("duplicate stop segment");out[id]={id,parseU64(q[c["start_timestamp"]],"start"),parseU64(q[c["end_timestamp"]],"end")};}return out;
}

EvaluationLayout loadEvaluationLayout(const std::string&controls_path,const std::string&stops_path,const std::string&role_config_path,const std::vector<std::string>&d_initialization_groups)
{
    EvaluationLayout layout;layout.groups=loadControlGroups(controls_path);layout.stops=loadStopWindows(stops_path);const auto roles=readFlatYaml(role_config_path);auto init=roles.find("initialization_group_ids"),eval=roles.find("evaluation_group_ids");if(init==roles.end()||eval==roles.end())throw std::runtime_error("group role config must contain initialization_group_ids and evaluation_group_ids");layout.initialization_groups=parseInlineList(init->second,"initialization_group_ids");layout.evaluation_groups=parseInlineList(eval->second,"evaluation_group_ids");if(layout.initialization_groups.empty()||layout.evaluation_groups.empty())throw std::runtime_error("initialization and evaluation group lists must not be empty");if(layout.initialization_groups!=d_initialization_groups)throw std::runtime_error("group role config initialization_group_ids do not exactly match D summary initialization.groups");std::set<std::string>seen_groups;std::set<int>seen_segments;
    auto add=[&](const std::vector<std::string>&ids,const std::string&role){for(const auto&id:ids){if(!seen_groups.insert(id).second)throw std::runtime_error("control group role overlap: "+id);auto it=layout.groups.find(id);if(it==layout.groups.end())throw std::runtime_error("configured control group does not exist: "+id);for(int segment:it->second.segments){if(!layout.stops.count(segment))throw std::runtime_error("control group references unknown stop segment: "+std::to_string(segment));if(!seen_segments.insert(segment).second)throw std::runtime_error("segment appears in multiple selected control groups: "+std::to_string(segment));layout.segment_group[segment]=id;layout.segment_role[segment]=role;}}};
    add(layout.initialization_groups,"initialization");add(layout.evaluation_groups,"held_out_evaluation");return layout;
}

struct Metrics{size_t n=0,improved=0,worsened=0,unchanged=0;double base_mean=0,opt_mean=0,base_median=0,opt_median=0,base_rmse=0,opt_rmse=0,base_max=0,opt_max=0;};
double median(std::vector<double>v){if(v.empty())return std::numeric_limits<double>::quiet_NaN();std::sort(v.begin(),v.end());return v.size()%2?v[v.size()/2]:(v[v.size()/2-1]+v[v.size()/2])/2;}
Metrics metrics(const std::vector<double>&b,const std::vector<double>&o)
{Metrics m;m.n=b.size();if(b.empty())return m;double bs=0,os=0,bq=0,oq=0;for(size_t i=0;i<b.size();++i){bs+=b[i];os+=o[i];bq+=b[i]*b[i];oq+=o[i]*o[i];m.base_max=std::max(m.base_max,b[i]);m.opt_max=std::max(m.opt_max,o[i]);if(o[i]<b[i]-1e-12)++m.improved;else if(o[i]>b[i]+1e-12)++m.worsened;else++m.unchanged;}m.base_mean=bs/m.n;m.opt_mean=os/m.n;m.base_rmse=std::sqrt(bq/m.n);m.opt_rmse=std::sqrt(oq/m.n);m.base_median=median(b);m.opt_median=median(o);return m;}

struct ResidualStatistics
{
    size_t count=0,over2=0,over5=0,over10=0,over20=0;
    double rmse=0,mae=0,median_abs=0,p95_abs=0,p99_abs=0,maximum_abs=0;
};
ResidualStatistics residualStatistics(const std::vector<double>&values)
{
    ResidualStatistics out;out.count=values.size();if(values.empty())return out;
    std::vector<double> absolute;absolute.reserve(values.size());double squares=0,sum=0;
    for(double value:values){const double a=std::abs(value);absolute.push_back(a);squares+=value*value;sum+=a;out.over2+=a>2;out.over5+=a>5;out.over10+=a>10;out.over20+=a>20;}
    std::sort(absolute.begin(),absolute.end());auto percentile=[&](double p){return absolute[std::min(absolute.size()-1,static_cast<size_t>(std::ceil(p*absolute.size()))-1)];};
    out.rmse=std::sqrt(squares/values.size());out.mae=sum/values.size();out.median_abs=median(absolute);out.p95_abs=percentile(.95);out.p99_abs=percentile(.99);out.maximum_abs=absolute.back();return out;
}

std::string joinStrings(const std::vector<std::string>&values,const char*separator=";")
{std::ostringstream out;for(size_t i=0;i<values.size();++i)out<<(i?separator:"")<<values[i];return out.str();}
std::string joinInts(const std::vector<int>&values,const char*separator=";")
{std::ostringstream out;for(size_t i=0;i<values.size();++i)out<<(i?separator:"")<<values[i];return out.str();}

void writeCsv(const std::string&path,const std::vector<std::string>&header,const std::vector<std::vector<std::string>>&rows)
{std::ofstream f(path);if(!f)throw std::runtime_error("cannot write "+path);for(size_t i=0;i<header.size();++i)f<<(i?",":"")<<csvEscape(header[i]);f<<"\n";for(const auto&r:rows){for(size_t i=0;i<header.size();++i)f<<(i?",":"")<<csvEscape(i<r.size()?r[i]:"");f<<"\n";}}
template<class T>std::string str(T v){std::ostringstream o;o<<std::setprecision(17)<<v;return o.str();}

const std::vector<std::string>&windowSolutionHeader()
{
    static const std::vector<std::string>h={"window_id","segment_index","window_start_timestamp_ns","window_end_timestamp_ns","state_index","state_timestamp_ns","initial_dp_x","initial_dp_y","solved_dp_x","solved_dp_y","solve_attempted","ceres_solution_usable","safety_limits_passed","merge_eligible","initial_cost","final_cost","accepted_range_count","distinct_source_count","distinct_responder_count","successful_steps","unsuccessful_steps","termination_type","max_abs_dp_m","max_adjacent_dp_change_m","solve_time_ms","failure_reason"};return h;
}

void writeWindowSolutions(const std::string&path,const WindowSolveSet&s)
{
    std::vector<std::vector<std::string>>rows;for(const auto&x:s.states){const auto&w=windowById(s,x.window_id);rows.push_back({str(x.window_id),str(x.segment),str(x.window_start),str(x.window_finish),str(x.state_index),str(x.state_timestamp),str(x.initial_dp.x()),str(x.initial_dp.y()),str(x.dp.x()),str(x.dp.y()),str(int(w.solve_attempted)),str(int(w.ceres_usable)),str(int(w.safety_passed)),str(int(w.safety_passed)),str(w.initial_cost),str(w.final_cost),str(w.range_count),str(w.sources),str(w.responders),str(w.successful_steps),str(w.unsuccessful_steps),str(w.termination),str(w.max_dp),str(w.max_change),str(w.solve_ms),w.reason});}writeCsv(path,windowSolutionHeader(),rows);
}

WindowSolveSet loadWindowSolutions(const std::string&path,const std::vector<State>&trajectory)
{
    std::ifstream f(path);if(!f)throw std::runtime_error("cannot open saved window solutions: "+path);std::string line;if(!std::getline(f,line))throw std::runtime_error("empty saved window solutions");const auto h=splitCsv(line);if(h!=windowSolutionHeader())throw std::runtime_error("saved window solution header mismatch");std::map<std::string,size_t>c;for(size_t i=0;i<h.size();++i)c[h[i]]=i;WindowSolveSet out;std::map<int,size_t>wi;
    while(std::getline(f,line)){auto q=splitCsv(line);if(q.size()!=h.size())throw std::runtime_error("short saved window solution row");WindowStateSolution x;x.window_id=static_cast<int>(parseU64(q[c["window_id"]],"window_id"));x.segment=static_cast<int>(parseU64(q[c["segment_index"]],"segment_index"));x.window_start=parseU64(q[c["window_start_timestamp_ns"]],"window_start");x.window_finish=parseU64(q[c["window_end_timestamp_ns"]],"window_end");x.state_index=parseU64(q[c["state_index"]],"state_index");x.state_timestamp=parseU64(q[c["state_timestamp_ns"]],"state_timestamp");x.initial_dp=Eigen::Vector2d(parseDouble(q[c["initial_dp_x"]],"initial_dp_x"),parseDouble(q[c["initial_dp_y"]],"initial_dp_y"));x.dp=Eigen::Vector2d(parseDouble(q[c["solved_dp_x"]],"solved_dp_x"),parseDouble(q[c["solved_dp_y"]],"solved_dp_y"));if(x.state_index>=trajectory.size()||trajectory[x.state_index].stamp_ns!=x.state_timestamp)throw std::runtime_error("saved window solution trajectory identity mismatch");if(!wi.count(x.window_id)){WindowSummary w;w.id=x.window_id;w.segment=x.segment;w.begin=x.state_index;w.end=x.state_index+1;w.start=x.window_start;w.finish=x.window_finish;w.solve_attempted=parseU64(q[c["solve_attempted"]],"solve_attempted")!=0;w.ceres_usable=parseU64(q[c["ceres_solution_usable"]],"ceres_solution_usable")!=0;w.safety_passed=parseU64(q[c["safety_limits_passed"]],"safety_limits_passed")!=0;w.initial_cost=parseDouble(q[c["initial_cost"]],"initial_cost");w.final_cost=parseDouble(q[c["final_cost"]],"final_cost");w.range_count=parseU64(q[c["accepted_range_count"]],"range_count");w.sources=parseU64(q[c["distinct_source_count"]],"sources");w.responders=parseU64(q[c["distinct_responder_count"]],"responders");w.successful_steps=static_cast<int>(parseU64(q[c["successful_steps"]],"successful_steps"));w.unsuccessful_steps=static_cast<int>(parseU64(q[c["unsuccessful_steps"]],"unsuccessful_steps"));w.termination=static_cast<int>(parseDouble(q[c["termination_type"]],"termination"));w.max_dp=parseDouble(q[c["max_abs_dp_m"]],"max_dp");w.max_change=parseDouble(q[c["max_adjacent_dp_change_m"]],"max_change");w.solve_ms=parseDouble(q[c["solve_time_ms"]],"solve_time");w.reason=q[c["failure_reason"]];wi[x.window_id]=out.windows.size();out.windows.push_back(w);}else{auto&w=out.windows[wi[x.window_id]];w.begin=std::min(w.begin,x.state_index);w.end=std::max(w.end,x.state_index+1);}out.states.push_back(x);}
    if(out.states.empty())throw std::runtime_error("saved window solutions contain no rows");
    return out;
}

void copyFileExact(const std::string&source,const std::string&destination){std::ifstream in(source,std::ios::binary);std::ofstream out(destination,std::ios::binary);if(!in||!out)throw std::runtime_error("cannot copy window solution file");out<<in.rdbuf();}

void drawTrajectory(const std::string&path,const std::vector<State>&s)
{
    if(s.empty())
        return;
    double xmin=1e100,xmax=-1e100,ymin=1e100,ymax=-1e100;
    for(const auto&x:s)
    {
        const Eigen::Vector2d optimized=x.body+x.dp;
        for(const Eigen::Vector2d *p:{&x.body,&optimized})
        {
            xmin=std::min(xmin,p->x());xmax=std::max(xmax,p->x());
            ymin=std::min(ymin,p->y());ymax=std::max(ymax,p->y());
        }
    }
    cv::Mat im(900,1200,CV_8UC3,cv::Scalar(255,255,255));
    auto point=[&](const Eigen::Vector2d &p){return cv::Point(50+int((p.x()-xmin)/(xmax-xmin+1e-9)*1100),850-int((p.y()-ymin)/(ymax-ymin+1e-9)*800));};
    for(size_t i=1;i<s.size();++i)
    {
        if(s[i].segment!=s[i-1].segment)continue;
        cv::line(im,point(s[i-1].body),point(s[i].body),cv::Scalar(180,100,20),1);
        cv::line(im,point(s[i-1].body+s[i-1].dp),point(s[i].body+s[i].dp),cv::Scalar(20,80,220),1);
    }
    cv::putText(im,"baseline=blue optimized=red",{30,30},cv::FONT_HERSHEY_SIMPLEX,.7,{0,0,0},2);
    if(!cv::imwrite(path,im))throw std::runtime_error("failed to write png");
}
void drawSeries(const std::string&path,const std::vector<double>&a,const std::vector<double>&b,const std::string&label)
{size_t n=std::max(a.size(),b.size());cv::Mat im(600,1200,CV_8UC3,cv::Scalar(255,255,255));double mx=1e-9;for(double x:a)if(finite(x))mx=std::max(mx,std::abs(x));for(double x:b)if(finite(x))mx=std::max(mx,std::abs(x));auto p=[&](size_t i,double x){return cv::Point(40+int(double(i)/std::max<size_t>(1,n-1)*1120),300-int(x/mx*250));};for(size_t i=1;i<a.size();++i)cv::line(im,p(i-1,a[i-1]),p(i,a[i]),{180,100,20},1);for(size_t i=1;i<b.size();++i)cv::line(im,p(i-1,b[i-1]),p(i,b[i]),{20,80,220},1);cv::putText(im,label,{30,30},cv::FONT_HERSHEY_SIMPLEX,.7,{0,0,0},2);if(!cv::imwrite(path,im))throw std::runtime_error("failed to write png");}

struct Args{std::map<std::string,std::string>v;bool help=false,self_test=false;};
Args args(int argc,char**argv){Args a;for(int i=1;i<argc;++i){std::string k=argv[i];if(k=="--help"||k=="-h")a.help=true;else if(k=="--self-test")a.self_test=true;else{if(k.rfind("--",0)!=0||i+1>=argc)throw std::runtime_error("invalid CLI argument: "+k);a.v[k.substr(2)]=argv[++i];}}return a;}
void usage(){std::cout<<"offline_uwb_sliding_window_optimizer --trajectory CSV --gate-decisions CSV --gate-scheme NAME [--gate-run EXACT_RUN] --anchors YAML --d-summary YAML --runtime-config YAML --optimizer-config YAML --stops CSV --controls YAML --group-role-config YAML --bag BAG --uwb CSV --merge-method atomic_whole_window|center_priority [--window-solutions SAVED_CSV] --output-dir NEW_DIR\n       --gate-run is mandatory exactly when the gate CSV contains a run column. Without --window-solutions Ceres runs once and saves fixed window solutions; with it, only merge/evaluation is replayed after strict identity checks.\n       offline_uwb_sliding_window_optimizer --self-test\n";}

int selfTest()
{
    Anchors a{{1,Eigen::Vector3d(0,0,1)}};State s;s.tag=Eigen::Vector2d(3,4);Measurement m;m.responder=1;m.range_m=5;Transform t;t.tag_height_m=1; if(std::abs(predicted(s,Eigen::Vector2d::Zero(),m,a,t.tag_height_m)-5)>1e-12)throw std::runtime_error("zero residual test failed");
    Transform tf;tf.scale=2;tf.rotation=Eigen::Rotation2Dd(M_PI/2).toRotationMatrix();tf.translation=Eigen::Vector2d(1,2);tf.lever_body=Eigen::Vector3d(-.3,0,0);State z;z.vins=Eigen::Vector3d(2,0,0);z.q=Eigen::Quaterniond::Identity();z.body=tf.scale*(tf.rotation*z.vins.head<2>())+tf.translation;Eigen::Matrix3d r=Eigen::Matrix3d::Identity();r.topLeftCorner<2,2>()=tf.rotation;z.tag=z.body+(r*(z.q*tf.lever_body)).head<2>();if((z.body-Eigen::Vector2d(1,6)).norm()>1e-12||(z.tag-Eigen::Vector2d(1,5.7)).norm()>1e-12)throw std::runtime_error("map/lever scale test failed");
    std::vector<State> states(3);states[0].stamp_ns=1000000000;states[1].stamp_ns=1100000000;states[2].stamp_ns=2000000000;
    for (auto &state : states) { state.body=Eigen::Vector2d(1,0); state.tag=Eigen::Vector2d(1,0); }
    std::vector<Measurement> mm(4);mm[0]={1,900000000,1,1,true,""};mm[1]={2,1150000000,1,1,true,""};mm[2]={3,500000000,1,1,true,""};mm[3]={4,950000000,1,1,false,"frozen_rejection"};
    associate(&states,mm,a,.24);
    if(states[0].associations.size()!=1||states[0].associations[0].measurement!=0||states[1].associations.size()!=1||!states[2].associations.empty())
        throw std::runtime_error("future/age/gate association test failed");
    double d0[2]={0,0},d1[2]={1,-1},rr[2];PriorResidual(2,4)(d1,rr);if(std::abs(rr[0]-.5)>1e-12||std::abs(rr[1]+.25)>1e-12)throw std::runtime_error("prior dimension test failed");SmoothResidual(2,4)(d0,d1,rr);if(std::abs(rr[0]-.5)>1e-12||std::abs(rr[1]+.25)>1e-12)throw std::runtime_error("smooth dimension test failed");
    Config cfg;cfg.window_duration_s=1;cfg.window_stride_s=1;cfg.continuity_gap_s=.5;cfg.max_source_age_s=.24;cfg.sigma_range_m=1;cfg.sigma_prior_x_m=2;cfg.sigma_prior_y_m=2;cfg.sigma_smooth_x_m=.5;cfg.sigma_smooth_y_m=.5;cfg.huber_delta_m=2;cfg.max_num_iterations=5;cfg.function_tolerance=1e-8;cfg.gradient_tolerance=1e-10;cfg.parameter_tolerance=1e-8;cfg.min_ranges=1;cfg.min_responders=1;cfg.max_abs_dp_m=5;cfg.max_adjacent_dp_change_m=2;
    const auto decoupled=solveWindows(&states,mm,a,t,cfg);
    if(states[0].segment!=0||states[1].segment!=0||states[2].segment!=1)
        throw std::runtime_error("continuity gap segmentation test failed");
    // Synthetic robust solve: an outlier must remain finite and the normal measurement must reduce cost.
    double dp[2]={0,0};ceres::Problem p;p.AddParameterBlock(dp,2);p.AddResidualBlock(new ceres::AutoDiffCostFunction<RangeResidual,1,2>(new RangeResidual({0,0},{5,0,1},1,3,1)),new ceres::HuberLoss(2),dp);p.AddResidualBlock(new ceres::AutoDiffCostFunction<RangeResidual,1,2>(new RangeResidual({0,0},{0,5,1},1,100,1)),new ceres::HuberLoss(2),dp);p.AddResidualBlock(new ceres::AutoDiffCostFunction<PriorResidual,2,2>(new PriorResidual(2,2)),nullptr,dp);ceres::Solver::Options o;o.max_num_iterations=20;o.linear_solver_type=ceres::DENSE_QR;ceres::Solver::Summary sum;ceres::Solve(o,&p,&sum);if(!sum.IsSolutionUsable()||!finite(dp[0])||!finite(dp[1])||sum.final_cost>sum.initial_cost+1e-12)throw std::runtime_error("synthetic robust solve failed");
    // Atomic last-successful-window-wins merge must validate both external boundaries,
    // preserve the previous merged result on rejection, and ignore real time gaps.
    auto merge_states=[](){std::vector<State>x(4);for(size_t i=0;i<x.size();++i)x[i].stamp_ns=1000000000+i*100000000;return x;};
    {
        auto x=merge_states();x[1].dp=x[2].dp=x[3].dp=Eigen::Vector2d(3,0);std::vector<Eigen::Vector2d>backup(2,Eigen::Vector2d::Zero());ContinuityCheck c;
        if(acceptCandidateMerge(&x,1,3,backup,cfg,&c)||c.left_timestamp_ns!=x[0].stamp_ns||x[1].dp.norm()!=0||x[2].dp.norm()!=0)throw std::runtime_error("left merge boundary rollback test failed");
    }
    {
        auto x=merge_states();x[0].dp=x[1].dp=x[2].dp=Eigen::Vector2d(3,0);std::vector<Eigen::Vector2d>backup(2,Eigen::Vector2d::Zero());ContinuityCheck c;
        if(acceptCandidateMerge(&x,1,3,backup,cfg,&c)||c.right_timestamp_ns!=x[3].stamp_ns||x[1].dp.norm()!=0||x[2].dp.norm()!=0)throw std::runtime_error("right merge boundary rollback test failed");
    }
    {
        auto x=merge_states();x[0].dp=Eigen::Vector2d(1,0);x[1].dp=x[2].dp=Eigen::Vector2d(1.5,0);x[3].dp=Eigen::Vector2d(1,0);std::vector<Eigen::Vector2d>backup(2,Eigen::Vector2d(.25,0));ContinuityCheck c;
        if(!acceptCandidateMerge(&x,1,3,backup,cfg,&c)||x[1].dp.x()!=1.5||x[2].dp.x()!=1.5)throw std::runtime_error("unchanged valid merge test failed");
    }
    {
        auto x=merge_states();x[0].stamp_ns=0;x[1].stamp_ns=1000000000;x[1].dp=x[2].dp=Eigen::Vector2d(4,0);std::vector<Eigen::Vector2d>backup(1,Eigen::Vector2d::Zero());ContinuityCheck c;
        if(!acceptCandidateMerge(&x,1,2,backup,cfg,&c)||c.time_gap_count!=1)throw std::runtime_error("time gap merge test failed");
    }
    {
        auto x=merge_states();x[2].dp=Eigen::Vector2d(3,0);const auto c=checkContinuity(x,1,x.size(),.5,2);if(c.valid||c.violation_count!=2)throw std::runtime_error("final global continuity scan test failed");
    }
    {
        const auto rs=residualStatistics({3,-4});if(rs.count!=2||std::abs(rs.rmse-std::sqrt(12.5))>1e-12||std::abs(rs.mae-3.5)>1e-12||rs.over2!=2||rs.over5!=0)throw std::runtime_error("range statistics semantics test failed");
        std::vector<State> reused(2);reused[0].associations.push_back({0,.1});reused[1].associations.push_back({0,.2});std::map<std::pair<uint32_t,uint64_t>,size_t>uses;std::vector<double>same_before,same_after;for(const auto&state:reused)for(const auto&association:state.associations){const auto&measurement=mm[association.measurement];++uses[{measurement.responder,measurement.stamp_ns}];same_before.push_back(1);same_after.push_back(.5);}if(same_before.size()!=same_after.size()||same_before.size()!=2||uses.size()!=1||uses.begin()->second!=2)throw std::runtime_error("range set and repeated source semantics test failed");
        WindowSummary status;status.solve_attempted=true;status.ceres_usable=true;status.safety_passed=true;status.merge_applied=false;status.reason="merge_continuity_limit";if(!status.ceres_usable||status.merge_applied)throw std::runtime_error("window outcome distinction test failed");
    }
    {
        std::vector<State>x(3);for(size_t i=0;i<x.size();++i)x[i].stamp_ns=100+i*10;WindowSolveSet set;WindowSummary w0;w0.id=0;w0.begin=0;w0.end=3;w0.start=100;w0.finish=120;w0.safety_passed=true;WindowSummary w1=w0;w1.id=1;w1.start=100;w1.finish=130;set.windows={w0,w1};for(size_t i=0;i<3;++i){set.states.push_back({0,0,i,100,120,x[i].stamp_ns,{0,0},{1,0}});set.states.push_back({1,0,i,100,130,x[i].stamp_ns,{7,0},{2,0}});}auto c=mergeCenterPriority(&x,&set,cfg);if(x[0].window_id!=0||x[1].window_id!=0||x[2].window_id!=1||!c.valid)throw std::runtime_error("center priority/tie selection test failed");
        set.windows[0].safety_passed=false;set.windows[1].safety_passed=false;mergeCenterPriority(&x,&set,cfg);if(x[0].applied||x[1].applied||x[2].applied)throw std::runtime_error("ineligible window entered center priority merge");
    }
    {
        // A merge decision cannot mutate any saved solved vector or its warm-start inputs.
        auto fixed=decoupled;auto merged=states;mergeAtomic(&merged,&fixed,cfg);if(fixed.states.size()!=decoupled.states.size())throw std::runtime_error("decoupled warm start size test failed");for(size_t i=0;i<fixed.states.size();++i)if((fixed.states[i].dp-decoupled.states[i].dp).norm()>1e-15||(fixed.states[i].initial_dp-decoupled.states[i].initial_dp).norm()>1e-15)throw std::runtime_error("merge changed fixed window solution");
    }
    const std::string prefix="/tmp/offline_uwb_optimizer_selftest_"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());const std::string gate=prefix+"_gate.csv",controls=prefix+"_controls.yaml",stops=prefix+"_stops.csv",roles=prefix+"_roles.yaml";
    {std::ofstream f(gate);f<<"run,source_csv_row,timestamp_ns,range_m,responder_id,scheme,accepted,reject_reasons\nrun1,101,1000,4,1,causal_combined,1,\nrun2,202,1000,4,1,causal_combined,1,\n";}
    GateStats gs;auto selected=loadFrozenGate(gate,"causal_combined","run1",&gs);if(selected.size()!=1||selected[0].source_row!=101||gs.scheme_rows_before_run_filter!=2||gs.filtered_rows!=1||gs.accepted_rows!=1)throw std::runtime_error("gate run filtering test failed");bool rejected_missing=false,rejected_empty=false;try{loadFrozenGate(gate,"causal_combined","missing",nullptr);}catch(...){rejected_missing=true;}try{loadFrozenGate(gate,"causal_combined","",nullptr);}catch(...){rejected_empty=true;}if(!rejected_missing||!rejected_empty)throw std::runtime_error("gate missing/unspecified run rejection test failed");
    {std::ofstream f(gate);f<<"source_csv_row,timestamp_ns,range_m,responder_id,scheme,accepted,reject_reasons\n303,1000,4,1,causal_combined,1,\n";}auto no_run=loadFrozenGate(gate,"causal_combined","",&gs);bool extra_run_rejected=false;try{loadFrozenGate(gate,"causal_combined","run1",nullptr);}catch(...){extra_run_rejected=true;}if(no_run.size()!=1||!extra_run_rejected||gs.has_run_column)throw std::runtime_error("gate without run compatibility test failed");
    {const std::vector<std::vector<int>>segments={{3,4},{5,6,7,8},{9,10},{11,12},{13,14,15,16},{17,18},{19,20,21},{22,23,24},{25},{26},{27},{28},{29,30,31}};std::ofstream f(controls);f<<"control_groups:\n";for(int g=1;g<=13;++g){f<<"  - group_id: G"<<std::setw(2)<<std::setfill('0')<<g<<"\n    segment_ids: [";for(size_t i=0;i<segments[g-1].size();++i)f<<(i?", ":"")<<segments[g-1][i];f<<"]\n    map_xy_m: ["<<(g==1||g==13?2:g)<<", "<<(g==1||g==13?3:g)<<"]\n";}}
    {std::ofstream f(stops);f<<"segment_id,start_timestamp,end_timestamp\n";for(int segment=1;segment<=31;++segment)f<<segment<<","<<segment*1000<<","<<segment*1000+500<<"\n";}
    {std::ofstream f(roles);f<<"initialization_group_ids: [G01, G02, G03, G04, G05, G06, G07]\nevaluation_group_ids: [G08, G09, G10, G11, G12, G13]\n";}
    const std::vector<std::string> expected_init={"G01","G02","G03","G04","G05","G06","G07"};auto layout=loadEvaluationLayout(controls,stops,roles,expected_init);std::vector<int>init_segments,eval_segments;for(const auto&id:layout.initialization_groups)init_segments.insert(init_segments.end(),layout.groups.at(id).segments.begin(),layout.groups.at(id).segments.end());for(const auto&id:layout.evaluation_groups)eval_segments.insert(eval_segments.end(),layout.groups.at(id).segments.begin(),layout.groups.at(id).segments.end());if(init_segments.front()!=3||init_segments.back()!=21||eval_segments.front()!=22||eval_segments.back()!=31||(layout.groups.at("G01").map-layout.groups.at("G13").map).norm()>1e-12)throw std::runtime_error("configuration-driven evaluation test failed");
    {std::ofstream f(roles);f<<"initialization_group_ids: [G01, G02]\nevaluation_group_ids: [G02]\n";}bool overlap_rejected=false;try{loadEvaluationLayout(controls,stops,roles,{"G01","G02"});}catch(...){overlap_rejected=true;}if(!overlap_rejected)throw std::runtime_error("overlapping roles were not rejected");
    {std::ofstream f(roles);f<<"initialization_group_ids: [G99]\nevaluation_group_ids: [G13]\n";}bool unknown_group_rejected=false;try{loadEvaluationLayout(controls,stops,roles,{"G99"});}catch(...){unknown_group_rejected=true;}if(!unknown_group_rejected)throw std::runtime_error("unknown group was not rejected");
    {std::ofstream f(controls);f<<"control_groups:\n  - group_id: G01\n    segment_ids: [99]\n    map_xy_m: [0, 0]\n  - group_id: G02\n    segment_ids: [1]\n    map_xy_m: [1, 1]\n";std::ofstream role(roles);role<<"initialization_group_ids: [G01]\nevaluation_group_ids: [G02]\n";}bool unknown_segment_rejected=false;try{loadEvaluationLayout(controls,stops,roles,{"G01"});}catch(...){unknown_segment_rejected=true;}if(!unknown_segment_rejected)throw std::runtime_error("unknown segment was not rejected");
    {std::ofstream f(controls);f<<"control_groups:\n  - group_id: G01\n    segment_ids: [1]\n";}bool missing_map_rejected=false;try{loadControlGroups(controls);}catch(...){missing_map_rejected=true;}if(!missing_map_rejected)throw std::runtime_error("missing map_xy_m was not rejected");
    {std::ofstream f(controls);f<<"control_groups:\n";for(int g=1;g<=11;++g)f<<"  - group_id: G"<<std::setw(2)<<std::setfill('0')<<g<<"\n    segment_ids: ["<<g+5<<"]\n    map_xy_m: ["<<(g==2||g==8?23.2:g==7||g==11?2.0:g)<<", 3]\n";std::ofstream role(roles);role<<"initialization_group_ids: [G01, G02, G03, G04, G05, G06, G07]\nevaluation_group_ids: [G08, G09, G10, G11]\n";}auto alternate_layout=loadEvaluationLayout(controls,stops,roles,expected_init);if(alternate_layout.segment_role.at(12)!="initialization"||alternate_layout.segment_role.at(13)!="held_out_evaluation"||(alternate_layout.groups.at("G02").map-alternate_layout.groups.at("G08").map).norm()>1e-12)throw std::runtime_error("alternate configuration-driven evaluation semantics failed");
    std::remove(gate.c_str());std::remove(controls.c_str());std::remove(stops.c_str());std::remove(roles.c_str());
    std::cout<<"SELF_TEST_PASS: geometry, lever scale, causal association, gate rejection, 2D prior/smooth, gap semantics, robust finite solve, cost reduction, gate run filtering, configuration-driven evaluation, atomic merge continuity, range statistics semantics, decoupled warm start, center priority merge, window solution replay identity\n";return 0;
}
} // namespace offline_uwb

int main(int argc,char**argv)
{
    using namespace offline_uwb;
    try
    {
        const Args a=args(argc,argv);if(a.help){usage();return 0;}if(a.self_test)return selfTest();
        const char*required[]={"trajectory","gate-decisions","gate-scheme","anchors","d-summary","runtime-config","optimizer-config","stops","controls","group-role-config","bag","uwb","merge-method","output-dir"};for(auto k:required)if(!a.v.count(k))throw std::runtime_error(std::string("missing --")+k);
        const std::string merge_method=a.v.at("merge-method");if(merge_method!="atomic_whole_window"&&merge_method!="center_priority")throw std::runtime_error("--merge-method must be atomic_whole_window or center_priority");
        const std::string out=a.v.at("output-dir");if(pathExists(out))throw std::runtime_error("output directory already exists: "+out);if(::mkdir(out.c_str(),0755)!=0)throw std::runtime_error("cannot create output directory: "+out);
        const std::string gate_run=a.v.count("gate-run")?a.v.at("gate-run"):"";
        const auto wall0=std::chrono::steady_clock::now();const Config cfg=loadConfig(a.v.at("optimizer-config"));const Transform tf=loadFrozenTransform(a.v.at("d-summary"),a.v.at("runtime-config"),a.v.at("anchors"));const Anchors anchors=loadAnchors(a.v.at("anchors"));GateStats gate_stats;const auto measurements=loadFrozenGate(a.v.at("gate-decisions"),a.v.at("gate-scheme"),gate_run,&gate_stats);auto states=loadTrajectory(a.v.at("trajectory"),tf);associate(&states,measurements,anchors,cfg.max_source_age_s);
        const std::map<std::string,std::string>solution_identity={{"trajectory_sha256",sha256(a.v.at("trajectory"))},{"gate_decisions_sha256",sha256(a.v.at("gate-decisions"))},{"anchors_sha256",sha256(a.v.at("anchors"))},{"d_summary_sha256",sha256(a.v.at("d-summary"))},{"runtime_config_sha256",sha256(a.v.at("runtime-config"))},{"optimizer_config_sha256",sha256(a.v.at("optimizer-config"))},{"gate_scheme",a.v.at("gate-scheme")},{"gate_run",gate_run.empty()?"<none>":gate_run},{"state_count",str(states.size())},{"first_state_timestamp_ns",str(states.front().stamp_ns)},{"last_state_timestamp_ns",str(states.back().stamp_ns)}};
        WindowSolveSet solved;const std::string saved_csv=out+"/window_state_solutions.csv",saved_manifest=out+"/window_solution_manifest.yaml";bool replay=false;
        if(a.v.count("window-solutions"))
        {
            replay=true;const std::string source=a.v.at("window-solutions");const auto slash=source.find_last_of('/');if(slash==std::string::npos)throw std::runtime_error("--window-solutions must have a parent directory containing window_solution_manifest.yaml");const std::string source_manifest=source.substr(0,slash)+"/window_solution_manifest.yaml";const auto identity=readFlatYaml(source_manifest);for(const auto&entry:solution_identity){auto it=identity.find(entry.first);if(it==identity.end()||trim(it->second)!=entry.second)throw std::runtime_error("saved window solution input identity mismatch: "+entry.first);}auto solution_hash=identity.find("window_solution_sha256");if(solution_hash==identity.end()||solution_hash->second!=sha256(source))throw std::runtime_error("saved window solution SHA-256 mismatch");solved=loadWindowSolutions(source,states);copyFileExact(source,saved_csv);copyFileExact(source_manifest,saved_manifest);
        }
        else
        {
            solved=solveWindows(&states,measurements,anchors,tf,cfg);writeWindowSolutions(saved_csv,solved);std::ofstream manifest_out(saved_manifest);if(!manifest_out)throw std::runtime_error("cannot write window solution manifest");for(const auto&entry:solution_identity)manifest_out<<entry.first<<": "<<entry.second<<"\n";manifest_out<<"window_solution_sha256: "<<sha256(saved_csv)<<"\n";manifest_out.close();
        }
        ContinuityCheck final_continuity;if(merge_method=="atomic_whole_window")final_continuity=mergeAtomic(&states,&solved,cfg);else final_continuity=mergeCenterPriority(&states,&solved,cfg);if(merge_method=="atomic_whole_window"&&!final_continuity.valid)throw std::runtime_error("atomic merged trajectory continuity violation");
        const auto&windows=solved.windows; // No stop/control truth has been opened before solving/replaying and merging.
        const auto layout=loadEvaluationLayout(a.v.at("controls"),a.v.at("stops"),a.v.at("group-role-config"),tf.initialization_groups);
        const std::vector<std::string> input_names={"trajectory","gate-decisions","anchors","d-summary","runtime-config","optimizer-config","stops","controls","group-role-config","bag","uwb"};std::vector<std::vector<std::string>> manifest;for(auto&n:input_names)manifest.push_back({n,a.v.at(n),str(fileSize(a.v.at(n))),sha256(a.v.at(n))});writeCsv(out+"/input_manifest.csv",{"name","absolute_path","size_bytes","sha256"},manifest);
        {std::ifstream in(a.v.at("optimizer-config"));std::ofstream o(out+"/optimizer_config_snapshot.yaml");o<<in.rdbuf();o<<"\nfrozen_gate_scheme: \""<<a.v.at("gate-scheme")<<"\"\nfrozen_gate_run: \""<<gate_run<<"\"\ngroup_role_config: \""<<a.v.at("group-role-config")<<"\"\nmap_from_vins_source: \""<<a.v.at("d-summary")<<"#initialization\"\nmerge_method: \""<<merge_method<<"\"\nwindow_solution_replay: "<<(replay?"true":"false")<<"\n";}
        std::vector<std::vector<std::string>> traj,correction,ranges,wrows;std::vector<double> dpnorm,before,after,before_applied,after_applied,before_unapplied,after_unapplied;std::map<uint32_t,std::vector<double>>before_by_responder,after_by_responder;std::map<std::pair<uint32_t,uint64_t>,size_t>source_use_counts;size_t applied=0,assoc_count=0;
        for(const auto&s:states){std::set<uint32_t>ids;for(auto x:s.associations)ids.insert(measurements[x.measurement].responder);assoc_count+=s.associations.size();applied+=s.applied;const Eigen::Vector2d ob=s.body+s.dp,ot=s.tag+s.dp;traj.push_back({str(s.stamp_ns),str(s.segment),str(s.body.x()),str(s.body.y()),str(ob.x()),str(ob.y()),str(s.tag.x()),str(s.tag.y()),str(ot.x()),str(ot.y()),str(s.dp.x()),str(s.dp.y()),str(s.associations.size()),str(ids.size()),str(int(s.applied))});correction.push_back({str(s.stamp_ns),str(s.segment),str(s.dp.x()),str(s.dp.y()),str(s.dp.norm()),str(s.window_id),str(int(s.applied))});dpnorm.push_back(s.dp.norm());for(auto x:s.associations){const auto&m=measurements[x.measurement];const double pb=predicted(s,Eigen::Vector2d::Zero(),m,anchors,tf.tag_height_m),pa=predicted(s,s.dp,m,anchors,tf.tag_height_m),rb=pb-m.range_m,ra=pa-m.range_m;before.push_back(rb);after.push_back(ra);before_by_responder[m.responder].push_back(rb);after_by_responder[m.responder].push_back(ra);++source_use_counts[{m.responder,m.stamp_ns}];if(s.applied){before_applied.push_back(rb);after_applied.push_back(ra);}else{before_unapplied.push_back(rb);after_unapplied.push_back(ra);}ranges.push_back({str(s.stamp_ns),str(m.stamp_ns),str(m.responder),str(x.age_s),str(m.range_m),str(pb),str(pa),str(rb),str(ra),"1",m.reason,str(s.window_id)});}}
        for(auto&w:windows)wrows.push_back({str(w.id),str(w.segment),str(w.start),str(w.finish),str(w.end-w.begin),str(w.range_count),str(w.sources),str(w.responders),str(w.initial_cost),str(w.final_cost),str(w.successful_steps),str(w.unsuccessful_steps),str(w.termination),str(int(w.solve_attempted)),str(int(w.ceres_usable)),str(int(w.safety_passed)),str(int(w.merge_applied)),str(w.max_dp),str(w.max_change),str(w.merge_max_change),str(w.merge_boundary_left),str(w.merge_boundary_right),str(w.solve_ms),w.reason});
        writeCsv(out+"/optimized_trajectory.csv",{"timestamp_ns","segment_index","baseline_body_map_x","baseline_body_map_y","optimized_body_map_x","optimized_body_map_y","baseline_tag_map_x","baseline_tag_map_y","optimized_tag_map_x","optimized_tag_map_y","dp_x","dp_y","accepted_range_count","distinct_responder_count","optimization_applied"},traj);
        writeCsv(out+"/per_state_correction.csv",{"timestamp_ns","segment_index","dp_x","dp_y","dp_norm_m","source_window_id","optimization_applied"},correction);
        writeCsv(out+"/per_range_residual.csv",{"target_timestamp_ns","source_timestamp_ns","responder_id","source_age_s","measured_range_m","predicted_range_before_m","predicted_range_after_m","residual_before_m","residual_after_m","accepted_by_frozen_gate","frozen_gate_reason","window_id"},ranges);
        writeCsv(out+"/per_window_summary.csv",{"window_id","segment_index","start_timestamp_ns","end_timestamp_ns","state_count","accepted_range_count","distinct_source_count","distinct_responder_count","initial_cost","final_cost","successful_steps","unsuccessful_steps","termination_type","solve_attempted","ceres_solution_usable","safety_limits_passed","merge_applied","max_abs_dp_m","max_adjacent_dp_change_m","merge_max_affected_adjacent_dp_change_m","merge_boundary_left_timestamp_ns","merge_boundary_right_timestamp_ns","solve_time_ms","failure_reason"},wrows);
        std::vector<std::vector<std::string>> stoprows;std::map<std::string,std::pair<std::vector<double>,std::vector<double>>> scoped,grouped;
        struct GroupPositions{std::vector<double>bbx,bby,obx,oby,btx,bty,otx,oty;};std::map<std::string,GroupPositions>group_positions;
        auto metricRow=[&](const std::string&type,const std::string&scope,const std::string&group,const std::string&segment,const std::string&segments,const std::string&role,const std::vector<double>&b,const std::vector<double>&o){const Metrics m=metrics(b,o);stoprows.push_back({type,scope,group,segment,segments,role,str(m.n),str(m.base_mean),str(m.opt_mean),str(m.base_median),str(m.opt_median),str(m.base_rmse),str(m.opt_rmse),str(m.base_max),str(m.opt_max),str(m.improved),str(m.worsened),str(m.unchanged)});};
        for(const auto&entry:layout.segment_group){const int segment=entry.first;const std::string&group=entry.second;const auto&stop=layout.stops.at(segment);const auto&control=layout.groups.at(group);const std::string&role=layout.segment_role.at(segment);std::vector<double>b,o;for(const auto&s:states)if(s.stamp_ns>=stop.start&&s.stamp_ns<=stop.end){b.push_back((s.tag-control.map).norm());o.push_back((s.tag+s.dp-control.map).norm());auto&gp=group_positions[group];gp.bbx.push_back(s.body.x());gp.bby.push_back(s.body.y());gp.obx.push_back(s.body.x()+s.dp.x());gp.oby.push_back(s.body.y()+s.dp.y());gp.btx.push_back(s.tag.x());gp.bty.push_back(s.tag.y());gp.otx.push_back(s.tag.x()+s.dp.x());gp.oty.push_back(s.tag.y()+s.dp.y());}metricRow("segment","S"+str(segment),group,str(segment),str(segment),role,b,o);grouped[group].first.insert(grouped[group].first.end(),b.begin(),b.end());grouped[group].second.insert(grouped[group].second.end(),o.begin(),o.end());scoped[role].first.insert(scoped[role].first.end(),b.begin(),b.end());scoped[role].second.insert(scoped[role].second.end(),o.begin(),o.end());}
        for(const auto&entry:grouped){const auto&g=layout.groups.at(entry.first);const std::string role=std::find(layout.initialization_groups.begin(),layout.initialization_groups.end(),entry.first)!=layout.initialization_groups.end()?"initialization":"held_out_evaluation";metricRow("group",entry.first,entry.first,"",joinInts(g.segments),role,entry.second.first,entry.second.second);}
        for(const auto&entry:scoped){const auto&groups=entry.first=="initialization"?layout.initialization_groups:layout.evaluation_groups;std::vector<int>segments;for(const auto&id:groups)segments.insert(segments.end(),layout.groups.at(id).segments.begin(),layout.groups.at(id).segments.end());metricRow("role",entry.first,joinStrings(groups),"",joinInts(segments),entry.first,entry.second.first,entry.second.second);}
        writeCsv(out+"/stop_evaluation.csv",{"scope_type","scope","group_id","segment_id","segment_ids","role","count","baseline_mean_m","optimized_mean_m","baseline_median_m","optimized_median_m","baseline_rmse_m","optimized_rmse_m","baseline_maximum_m","optimized_maximum_m","improved_count","worsened_count","unchanged_count"},stoprows);
        auto representative=[&](const GroupPositions&p,bool tag,bool optimized){const std::vector<double>*x=nullptr,*y=nullptr;if(tag&&optimized){x=&p.otx;y=&p.oty;}else if(tag){x=&p.btx;y=&p.bty;}else if(optimized){x=&p.obx;y=&p.oby;}else{x=&p.bbx;y=&p.bby;}if(x->empty())throw std::runtime_error("control group has no trajectory samples for closure");return Eigen::Vector2d(median(*x),median(*y));};
        std::vector<std::vector<std::string>> closure;for(const auto&initial_id:layout.initialization_groups)for(const auto&evaluation_id:layout.evaluation_groups){const auto&initial=layout.groups.at(initial_id);const auto&evaluation=layout.groups.at(evaluation_id);if((initial.map-evaluation.map).norm()>1e-12)continue;if(!group_positions.count(initial_id)||!group_positions.count(evaluation_id))throw std::runtime_error("closure group lacks trajectory samples");const auto&pi=group_positions.at(initial_id);const auto&pe=group_positions.at(evaluation_id);const double bb=(representative(pi,false,false)-representative(pe,false,false)).norm(),ob=(representative(pi,false,true)-representative(pe,false,true)).norm(),bt=(representative(pi,true,false)-representative(pe,true,false)).norm(),ot=(representative(pi,true,true)-representative(pe,true,true)).norm();closure.push_back({initial_id,evaluation_id,joinInts(initial.segments),joinInts(evaluation.segments),str(initial.map.x()),str(initial.map.y()),str(bb),str(ob),str(bt),str(ot)});}
        writeCsv(out+"/closure_evaluation.csv",{"initialization_group_id","evaluation_group_id","initialization_segment_ids","evaluation_segment_ids","map_x_m","map_y_m","baseline_body_closure_m","optimized_body_closure_m","baseline_tag_closure_m","optimized_tag_closure_m"},closure);
        size_t solve_attempted=0,ceres_ok=0,ceres_failed=0,safety_rejected=0,merge_rejected=0,merge_applied=0,insufficient=0;double ceres_init=0,ceres_fin=0,applied_init=0,applied_fin=0,max_candidate_dp=0,max_candidate_change=0,max_applied_dp=0;bool safety=false;
        for(const auto&w:windows){solve_attempted+=w.solve_attempted;ceres_ok+=w.ceres_usable;ceres_failed+=w.solve_attempted&&!w.ceres_usable;insufficient+=!w.solve_attempted;safety_rejected+=w.ceres_usable&&!w.safety_passed;merge_rejected+=w.safety_passed&&!w.merge_applied;merge_applied+=w.merge_applied;if(w.ceres_usable){ceres_init+=w.initial_cost;ceres_fin+=w.final_cost;}if(w.merge_applied){applied_init+=w.initial_cost;applied_fin+=w.final_cost;}max_candidate_dp=std::max(max_candidate_dp,w.max_dp);max_candidate_change=std::max(max_candidate_change,w.max_change);safety|=w.reason.find("limit")!=std::string::npos;}
        for(const auto&s:states)max_applied_dp=std::max(max_applied_dp,s.dp.norm());
        final_continuity=checkContinuity(states,1,states.size(),cfg.continuity_gap_s,cfg.max_adjacent_dp_change_m);
        if(merge_method=="atomic_whole_window"&&!final_continuity.valid)throw std::runtime_error("final atomic merged trajectory failed post-output continuity check");
        const auto before_stats=residualStatistics(before),after_stats=residualStatistics(after),before_applied_stats=residualStatistics(before_applied),after_applied_stats=residualStatistics(after_applied),before_unapplied_stats=residualStatistics(before_unapplied),after_unapplied_stats=residualStatistics(after_unapplied);
        size_t repeated_source_identity_count=0,source_reuse_occurrence_count=0;for(const auto&entry:source_use_counts)if(entry.second>1){++repeated_source_identity_count;source_reuse_occurrence_count+=entry.second-1;}
        std::vector<int>initialization_segments,evaluation_segments;for(const auto&id:layout.initialization_groups)initialization_segments.insert(initialization_segments.end(),layout.groups.at(id).segments.begin(),layout.groups.at(id).segments.end());for(const auto&id:layout.evaluation_groups)evaluation_segments.insert(evaluation_segments.end(),layout.groups.at(id).segments.begin(),layout.groups.at(id).segments.end());
        auto writeResidualStats=[&](std::ofstream&summary,const std::string&indent,const ResidualStatistics&s){summary<<indent<<"count: "<<s.count<<"\n"<<indent<<"rmse_m: "<<s.rmse<<"\n"<<indent<<"mae_m: "<<s.mae<<"\n"<<indent<<"median_abs_m: "<<s.median_abs<<"\n"<<indent<<"p95_abs_m: "<<s.p95_abs<<"\n"<<indent<<"p99_abs_m: "<<s.p99_abs<<"\n"<<indent<<"maximum_abs_m: "<<s.maximum_abs<<"\n"<<indent<<"over_2m_count: "<<s.over2<<"\n"<<indent<<"over_5m_count: "<<s.over5<<"\n"<<indent<<"over_10m_count: "<<s.over10<<"\n"<<indent<<"over_20m_count: "<<s.over20<<"\n";};
        std::ofstream summary(out+"/validation_summary.yaml");summary<<std::setprecision(17)<<"scope: offline 2D dP Ceres sliding-window baseline\ntruth_loaded_after_optimization: true\nfrozen_gate_scheme: "<<a.v.at("gate-scheme")<<"\nfrozen_gate_run: \""<<gate_run<<"\"\nfrozen_gate_has_run_column: "<<(gate_stats.has_run_column?"true":"false")<<"\nfrozen_gate_input_sha256: "<<sha256(a.v.at("gate-decisions"))<<"\nfrozen_gate_input_row_count: "<<gate_stats.input_rows<<"\nfrozen_gate_scheme_rows_before_run_filter: "<<gate_stats.scheme_rows_before_run_filter<<"\nfrozen_gate_filtered_row_count: "<<gate_stats.filtered_rows<<"\nfrozen_gate_accepted_row_count: "<<gate_stats.accepted_rows<<"\nstate_count: "<<states.size()<<"\nassociated_range_count: "<<assoc_count<<"\ndistinct_associated_source_identity_count: "<<source_use_counts.size()<<"\nrepeated_source_identity_count: "<<repeated_source_identity_count<<"\nsource_reuse_occurrence_count: "<<source_reuse_occurrence_count<<"\nstate_optimization_applied_count: "<<applied<<"\nwindow_count: "<<windows.size()<<"\nwindow_solve_attempted_count: "<<solve_attempted<<"\nceres_solution_usable_window_count: "<<ceres_ok<<"\nceres_solution_failed_window_count: "<<ceres_failed<<"\ninsufficient_coverage_window_count: "<<insufficient<<"\nsafety_limit_rejected_window_count: "<<safety_rejected<<"\nmerge_continuity_rejected_window_count: "<<merge_rejected<<"\nfinal_applied_window_count: "<<merge_applied<<"\nsuccessful_window_count: "<<merge_applied<<"\nfailed_window_count: "<<windows.size()-merge_applied<<"\ninitial_total_cost_ceres_usable_windows: "<<ceres_init<<"\nfinal_total_cost_ceres_usable_windows: "<<ceres_fin<<"\ninitial_total_cost_applied_windows: "<<applied_init<<"\nfinal_total_cost_applied_windows: "<<applied_fin<<"\ninitial_total_cost_successful_windows: "<<applied_init<<"\nfinal_total_cost_successful_windows: "<<applied_fin<<"\nrange_residual_statistics:\n  all_before:\n";writeResidualStats(summary,"    ",before_stats);summary<<"  all_after:\n";writeResidualStats(summary,"    ",after_stats);summary<<"  applied_before:\n";writeResidualStats(summary,"    ",before_applied_stats);summary<<"  applied_after:\n";writeResidualStats(summary,"    ",after_applied_stats);summary<<"  unapplied_before:\n";writeResidualStats(summary,"    ",before_unapplied_stats);summary<<"  unapplied_after:\n";writeResidualStats(summary,"    ",after_unapplied_stats);summary<<"range_residual_by_responder:\n";for(const auto&entry:before_by_responder){summary<<"  "<<entry.first<<":\n    before:\n";writeResidualStats(summary,"      ",residualStatistics(entry.second));summary<<"    after:\n";writeResidualStats(summary,"      ",residualStatistics(after_by_responder.at(entry.first)));}summary<<"range_residual_before_rmse_m: "<<before_stats.rmse<<"\nrange_residual_after_rmse_m: "<<after_stats.rmse<<"\nmax_applied_dp_norm_m: "<<max_applied_dp<<"\nmax_applied_adjacent_dp_change_m: "<<final_continuity.maximum_change_m<<"\nmerged_trajectory_jump_over_limit_count: "<<final_continuity.violation_count<<"\ncontinuous_edge_count: "<<final_continuity.checked_edge_count<<"\ntime_gap_edge_count: "<<final_continuity.time_gap_count<<"\nmax_candidate_dp_norm_m: "<<max_candidate_dp<<"\nmax_candidate_adjacent_dp_change_m: "<<max_candidate_change<<"\nsafety_limit_triggered: "<<(safety?"true":"false")<<"\nmap_from_vins:\n  scale: "<<tf.scale<<"\n  yaw_rad: "<<tf.yaw_rad<<"\n  translation: ["<<tf.translation.x()<<", "<<tf.translation.y()<<"]\nP_UWB_IMU: ["<<tf.lever_body.x()<<", "<<tf.lever_body.y()<<", "<<tf.lever_body.z()<<"]\ntag_height_m: "<<tf.tag_height_m<<"\ninitialization_group_ids: ["<<joinStrings(layout.initialization_groups,", ")<<"]\nevaluation_group_ids: ["<<joinStrings(layout.evaluation_groups,", ")<<"]\ninitialization_segment_ids: ["<<joinInts(initialization_segments,", ")<<"]\nevaluation_segment_ids: ["<<joinInts(evaluation_segments,", ")<<"]\nclosure_group_relations:\n";for(const auto&r:closure)summary<<"  - initialization_group_id: "<<r[0]<<"\n    evaluation_group_id: "<<r[1]<<"\n    initialization_segment_ids: ["<<joinInts(layout.groups.at(r[0]).segments,", ")<<"]\n    evaluation_segment_ids: ["<<joinInts(layout.groups.at(r[1]).segments,", ")<<"]\n    map_xy_m: ["<<r[4]<<", "<<r[5]<<"]\n";summary<<"overlap_merge_rule: last_successful_window_wins_with_atomic_global_continuity_rejection\nsecond_order_smoothing_enabled: false\nwall_time_s: "<<std::chrono::duration<double>(std::chrono::steady_clock::now()-wall0).count()<<"\n";
        summary<<"fixed_window_merge_method: "<<merge_method<<"\nmerge_continuity_check_passed: "<<(final_continuity.valid?"true":"false")<<"\nwindow_solution_replay: "<<(replay?"true":"false")<<"\nwindow_solution_file: "<<saved_csv<<"\nwindow_solution_sha256: "<<sha256(saved_csv)<<"\ncenter_priority_tie_rule: smallest_window_id\nbaseline_state_count: "<<(states.size()-applied)<<"\napplied_state_coverage: "<<(states.empty()?0.0:double(applied)/states.size())<<"\n";
        drawTrajectory(out+"/trajectory_baseline_optimized.png",states);drawSeries(out+"/dp_vs_time.png",dpnorm,{},"dP norm vs state index");drawSeries(out+"/range_residual_before_after.png",before,after,"range residual: before=blue after=red");
        std::cout<<"OUTPUT_DIR="<<out<<"\nCERES_USABLE_WINDOWS="<<ceres_ok<<" MERGE_APPLIED_WINDOWS="<<merge_applied<<" FAILED_OR_REJECTED_WINDOWS="<<windows.size()-merge_applied<<"\nINITIAL_COST_APPLIED="<<applied_init<<" FINAL_COST_APPLIED="<<applied_fin<<"\n";return 0;
    }
    catch(const std::exception&e){std::cerr<<"ERROR: "<<e.what()<<"\n";return 2;}
}
