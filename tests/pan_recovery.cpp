#include "pan_recovery.hpp"
#include <cassert>
#include <limits>
#include <vector>

int main() {
    using namespace pan;
    assert(geometry(384,224,true).rx==6 && geometry(384,224,true).ry==5);
    assert(geometry(512,288,true).rx==8 && geometry(512,288,true).ry==6);
    assert(geometry(640,360,true).rx==10 && geometry(640,360,true).ry==8);
    assert(geometry(384,224,false).rx==8 && geometry(640,360,false).ry==6);
    for (bool guarded:{false,true}) {
        float prev=1;
        for (int i=0;i<=180;++i) {
            const float weight=confidence(float(i)/1000,.18f,4,guarded);
            assert(weight>=0 && weight<=prev);
            assert(confidence(float(i)/1000,.18f,3,guarded)<=weight);
            prev=weight;
        }
        assert(prev==0 && confidence(0,.18f,4,guarded)==1);
        assert(confidence(0,.18f,2,guarded)==0);
        assert(confidence(std::numeric_limits<float>::quiet_NaN(),.18f,4,guarded)==0);
    }
    constexpr int w=384,h=224;
    std::vector<float> rgb(w*h*3),cur(rgb.size());
    unsigned seed=111;
    auto noise=[&] { seed=1664525u*seed+1013904223u; return (seed>>16)/65535.f; };
    for (float& v:rgb) v=noise();
    auto make=[&](int dx,int dy,int covered=4) {
        for (int y=0;y<h;++y) for(int x=0;x<w;++x) {
            int i=3*(y*w+x);
            bool visible=int(y>=h/2)*2+int(x>=w/2)<covered &&
                x>=dx && y>=dy && x-dx<w && y-dy<h;
            for(int c=0;c<3;++c)
                cur[i+c]=visible ? rgb[i+c-3*(w*dy+dx)] : noise();
        }
    };
    for(auto m:{Mode::Legacy,Mode::Scaled,Mode::Blend,Mode::Combined,Mode::Guarded}) {
        assert(parse(name(m))==m);
        for (int d:{-1,1}) {
            make(d*5,d*3);
            auto run=[&](float cost) {
                return search(m,w,h,rgb.data(),cur.data(),.6f,[&](int,int,float){return cost;});
            };
            auto a=run(.15f);
            assert(a.x==d*5 && a.y==d*3 && a.weight>0);
            assert((a.weight==1)==(m==Mode::Legacy || m==Mode::Scaled));
            assert(!run(.18f).weight);
            make(d*5,d*3,2);
            assert(!run(0).weight);
            make(d*5,d*3,0);
            assert(!run(0).weight);
        }
    }
    make(8,0);
    auto perfect=[](int x,int y,float){return x==8 && y==0 ? 0.f : 1.f;};
    assert(search(Mode::Legacy,w,h,rgb.data(),cur.data(),.6f,perfect).weight==1.f);
    assert(!search(Mode::Scaled,w,h,rgb.data(),cur.data(),.6f,perfect).weight);
    assert(!search(Mode::Off,w,h,rgb.data(),cur.data(),.6f,perfect).weight);
}
