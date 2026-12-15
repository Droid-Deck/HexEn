#include "pipeline_auto.hpp"
#include "pipeline_quality.hpp"
#include <cassert>

int main() {
    using namespace pipeline;
    using json=nlohmann::json;
    struct Preset { std::string id; bool is_2x, is_tile_ref; };
    const std::vector<Preset> presets={{"small",true,false},{"large",true,false},{"ref",true,true}};
    const char* file="profile.json";
    json row={{"preset","large"},{"mode","async"},{"pair","balanced"},{"center",60},
              {"threads",8},{"cap",0},{"motion",true},{"deadline",0},{"age",50.}};
    auto backup=row;
    backup["preset"]="small";
    backup["pair"]="off";
    backup["age"]=36.;
    json profile={{"version",1},{"key","117"},{"ac",1},{"max_age",60},{"max_reject",.05},
                  {"boost",1.35},{"native",true},{"reproject",false},{"rows",json::array({row,backup})}};
    Governor gov;
    Conditions c{1,8,0,0,1.35f,false,true,true,true,false};
    assert(!gov.load(file,"117",presets));
    std::ofstream(file)<<profile;
    assert(!gov.load(file,"116",presets));
    assert(gov.load(file,"117",presets));
    for(int i=0;i<10;++i) {
        Conditions other=c;
        switch(i) {
            case 0: other.ac=0; break;
            case 1: other.threads=4; break;
            case 2: other.deadline=60; break;
            case 3: other.cap=30; break;
            case 4: other.boost=1.; break;
            case 5: other.sync=true; break;
            case 6: other.two=false; break;
            case 7: other.native=false; break;
            case 8: other.motion=false; break;
            case 9: other.reproject=true; break;
        }
        assert(!gov.choose(other));
    }
    assert(gov.choose(c)->preset==1);
    assert(gov.choose(c)->focus.pair==foveated::Pair::Balanced);
    int now=0;
    auto window=[&](int age,bool suppressed=false){
        for (int i=0;i<=50;++i) gov.observe(now+=20,age,suppressed);
    };
    window(70);
    assert(gov.choose(c)->preset==1);
    now+=510;
    window(75);
    assert(gov.choose(c)->preset==1);
    window(40,true);
    assert(gov.choose(c)->preset==0 && !gov.choose(c)->focus.enabled);
    for (int i=0;i<7;++i) window(35);
    assert(gov.choose(c)->preset==0);
    window(35);
    assert(gov.choose(c)->preset==1);
    for(int i=0;i<6;++i) window(70);
    assert(!gov.choose(c));
    gov.reset();
    assert(gov.choose(c)->preset==1);
    for(const char* field:{"preset","pair","center","age"}) {
        auto broken=profile;
        broken["rows"][1][field]="ref";
        std::ofstream(file)<<broken;
        assert(!gov.load(file,"117",presets));
        assert(!gov.choose(c));
    }
    std::ofstream(file)<<"{";
    assert(!gov.load(file,"117",presets));

    Quality q;
    bool failed=false;
    try { q.init({},2); } catch(const std::runtime_error&) { failed=true; }
    assert(failed);
    std::vector<uint8_t> ref(Quality::samples*2,10);
    std::fill(ref.begin()+Quality::samples,ref.end(),20);
    q.init(std::move(ref),2);
    std::vector<uint8_t> image(Quality::width*Quality::height*4,10);
    q.measure(image.data(),0);
    q.measure(image.data(),1);
    q.measure(image.data(),2);
    assert(q.count==3 && q.centers && q.edges);
    assert(q.center*3==10*q.centers && q.rim*3==10*q.edges);
    assert(q.change==20*Quality::samples);
}
