#include "foveated_nr.hpp"
#include <cassert>

struct Preset { int pass1_idx; bool is_2x=false,is_tile_ref=false; };
struct Grid {
    int w,h;
    int grid_w() const { return w; }
    int grid_h() const { return h; }
};

int main() {
    using namespace foveated;
    Grid g[]={{320,192},{384,224},{448,256},{512,288},{640,360}};
    std::vector<Grid*> engines{g,g+1,g+2,g+3,g+4};
    std::vector<Preset> presets{{3},{1},{4},{0},{2},{1,true},{3,false,true}};
    Layout l;
    Settings s;
    auto resolve_at=[&](int i,bool sync=true,int passes=1) {
        return resolve(presets,engines,i,sync,passes,2880,1800,s,l);
    };
    assert(resolve_at(4)==-1);
    s.enabled=true;
    assert(resolve_at(4)==1 && l.x.reference==410 && l.x.work==384);
    assert(resolve_at(2)==0 && l.x.reference==576 && l.y.reference==360);
    assert(resolve_at(0)==4 && resolve_at(1)==3);
    assert(resolve_at(3)==-1 && resolve_at(5)==-1 && resolve_at(6)==-1);
    assert(resolve_at(2,false)==-1 && resolve_at(4,true,2)==-1);
    presets[0].is_2x=true;
    assert(resolve_at(2)==-1); // No 640 to 448 jump.
    s={true,0,255,-100,100,true,true};
    s.normalize();
    assert(s.width==20 && s.height==75 && s.x==-38 && s.y==10);
    auto t=s; t.preview=t.outline=false;
    assert(t.same_geometry(s) && !(t==s));
    t.x++;
    assert(!t.same_geometry(s));

    for (int i=1;i<5;i++) for (int w:{1280,1921,2880,3440})
    for (int size:{20,45,60,75}) for (int shift:{-38,0,38}) {
        const int h=w==2880 ? 1800 : 1080;
        s={true,uint8_t(size),uint8_t(size),int8_t(shift),int8_t(-shift)};
        assert(l.build(w,h,g[i].w,g[i].h,g[i-1].w,g[i-1].h,s));
        auto check=[](const Axis& ax,int n,int grid) {
            assert(std::abs(ax.transform(0,false))<1e-8);
            assert(std::abs(ax.transform(ax.reference,false)-ax.work)<1e-8);
            assert(ax.translation==std::floor(ax.translation));
            std::vector<int> a(ax.work),b(ax.work),lo(n),hi(n);
            std::vector<float> f(n);
            ax.tables(n,(grid-ax.work)/2,grid,a,b,lo,hi,f);
            for (int j=0;j<ax.work;j++) {
                assert(0<=a[j] && a[j]<=b[j] && b[j]<n);
                if (j) assert(b[j-1]<=a[j]);
            }
            double last=-1;
            for (int j=0;j<n;j++) {
                double u=(j+.5)*ax.reference/n;
                double p=ax.transform(u,false);
                assert(p>last && std::abs(ax.transform(p,true)-u)<1e-8);
                if (u>=ax.left && u<=ax.right) assert(std::abs(p-u-ax.translation)<1e-8);
                assert(lo[j]>=0 && hi[j]<grid && f[j]>=0 && f[j]<=1);
                last=p;
            }
        };
        check(l.x,w,g[i-1].w);
        check(l.y,h,g[i-1].h);
    }
}
