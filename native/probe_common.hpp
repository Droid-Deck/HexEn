#pragma once
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
namespace fs=std::filesystem;
using Clock=std::chrono::steady_clock;
inline double now_ms(){static double frequency=[](){LARGE_INTEGER f;QueryPerformanceFrequency(&f);return (double)f.QuadPart;}();LARGE_INTEGER value;QueryPerformanceCounter(&value);return value.QuadPart*1000.0/frequency;}
inline std::string quote(const std::string&s){std::string v="\"";for(char c:s){if(c=='"'||c=='\\')v+='\\';if(c=='\n')v+="\\n";else if(c=='\r')v+="\\r";else if((unsigned char)c>=32)v+=c;}return v+'"';}
inline std::string csvquote(const std::string&s){std::string v="\"";for(char c:s){if(c=='"')v+='"';v+=c;}return v+'"';}
inline std::vector<uint8_t> readbytes(const fs::path&p){std::ifstream f(p,std::ios::binary|std::ios::ate);if(!f)throw std::runtime_error("cannot read "+p.string());size_t n=(size_t)f.tellg();f.seekg(0);std::vector<uint8_t>b(n);f.read((char*)b.data(),n);if(!f)throw std::runtime_error("short read");return b;}
template<class T> std::vector<T> readvec(const fs::path&p,size_t count){auto b=readbytes(p);if(b.size()!=count*sizeof(T))throw std::runtime_error("size mismatch "+p.string());std::vector<T>v(count);memcpy(v.data(),b.data(),b.size());return v;}
template<class T> void writevec(const fs::path&p,const std::vector<T>&v){std::ofstream f(p,std::ios::binary);f.write((const char*)v.data(),v.size()*sizeof(T));}
template<class T> void retain_ring(const fs::path&folder,const std::string&plane,const std::string&extension,int index,int rows,int cols,const std::vector<T>&actual,std::vector<T>&reference,std::ofstream&checks){
 size_t mismatches=0;if(index==0)reference=actual;
 else {int shift=(index*8191)%rows;for(int row=0;row<rows;row++){size_t expected=(size_t)((row-shift+rows)%rows)*cols;for(int col=0;col<cols;col++)if(memcmp(&actual[(size_t)row*cols+col],&reference[expected+col],sizeof(T)))mismatches++;}}
 checks<<plane<<","<<index<<","<<actual.size()<<","<<mismatches<<"\n";
 if(index==0||mismatches)writevec(folder/(plane+std::to_string(index)+extension),actual);
}
struct Meta{
 std::map<std::string,std::string> v;
 void text(const std::string&k,const std::string&s){v[k]=quote(s);}
 void number(const std::string&k,double n){v[k]=std::to_string(n);}
 void save(const fs::path&p){std::ofstream f(p);f<<"{\n";bool first=true;for(auto&x:v){if(!first)f<<",\n";first=false;f<<quote(x.first)<<":"<<x.second;}f<<"\n}\n";}
};
struct Options{
 fs::path data,out;std::string sdk,kernel;int rows=102400,k=128,n=32,ring=8;double seconds=8;bool hostfed=false,residual=true;
 Options(int argc,char**argv){if(argc<9)throw std::runtime_error("usage: exe DATA OUT ROWS K N SECONDS resident|hostfed SDK_OR_KERNEL");data=argv[1];out=argv[2];rows=atoi(argv[3]);k=atoi(argv[4]);n=atoi(argv[5]);seconds=atof(argv[6]);hostfed=std::string(argv[7])=="hostfed";sdk=kernel=argv[8];std::string kind;std::ifstream(data/"kind.txt")>>kind;residual=kind!="expand";fs::create_directories(out);}
};
struct PowerLog{
 struct Row{double ms;std::string phase;int ac,battery,save;};std::vector<Row> rows;double start=now_ms(),last=-1e9;std::string phase="setup";
 void poll(bool force=false){double t=now_ms();if(!force&&t-last<500)return;last=t;SYSTEM_POWER_STATUS p{};if(!GetSystemPowerStatus(&p))p.ACLineStatus=255;rows.push_back({t-start,phase,p.ACLineStatus,p.BatteryLifePercent,p.SystemStatusFlag});}
 void mark(const std::string&s){phase=s;poll(true);}
 void save(const fs::path&p){std::ofstream f(p);f<<"ms,phase,ac,battery,battery_saver\n";for(auto&r:rows)f<<r.ms<<","<<r.phase<<","<<r.ac<<","<<r.battery<<","<<r.save<<"\n";}
};
struct Sample{int index;double pack,submit,publish,total,gpu_gemm=-1,gpu_post=-1,gpu_total=-1,completed_ms=0;};
inline void save_samples(const fs::path&p,const std::vector<Sample>&v,double elapsed){std::ofstream f(p);f<<"index,pack_host_ms,submit_completion_ms,publish_host_ms,total_host_ms,gemm_device_ms,post_device_ms,device_span_ms,completed_ms_from_interval_start\n";for(auto&r:v)f<<r.index<<","<<r.pack<<","<<r.submit<<","<<r.publish<<","<<r.total<<","<<r.gpu_gemm<<","<<r.gpu_post<<","<<r.gpu_total<<","<<r.completed_ms<<"\n";std::ofstream(p.string()+".elapsed")<<elapsed;}
inline void architecture(Meta&m){USHORT process=0,native=0;IsWow64Process2(GetCurrentProcess(),&process,&native);m.number("process_machine",process);m.number("native_machine",native);m.text("compiled_architecture","ARM64");if(process!=0||native!=IMAGE_FILE_MACHINE_ARM64)throw std::runtime_error("native ARM64 execution required");}
inline float half_float(uint16_t x){_Float16 h;memcpy(&h,&x,2);return (float)h;}
inline uint16_t float_half(float x){_Float16 h=(_Float16)x;uint16_t v;memcpy(&v,&h,2);return v;}
struct Inputs{
 std::vector<std::vector<float>> a,seed;std::vector<std::vector<uint16_t>> ah,sh;std::vector<float> lut;double preparation_ms;
 Inputs(const Options&o){double start=now_ms();for(int i=0;i<o.ring;i++){a.push_back(readvec<float>(o.data/("a"+std::to_string(i)+".f32"),(size_t)o.rows*o.k));seed.push_back(readvec<float>(o.data/("seed"+std::to_string(i)+".f32"),(size_t)o.rows*o.n));ah.emplace_back(a.back().size());sh.emplace_back(seed.back().size());for(size_t j=0;j<a.back().size();j++)ah.back()[j]=float_half(a.back()[j]);for(size_t j=0;j<seed.back().size();j++)sh.back()[j]=float_half(seed.back()[j]);}lut=readvec<float>(o.data/"half_to_e4_values.f32",65536);preparation_ms=now_ms()-start;}
};
