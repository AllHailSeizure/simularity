// Independent CLI-to-native API fixture. Does not invoke the CLI implementation.
#include <simularity/camera.hpp>
#include <simularity/grmhd.hpp>
#include <simularity/jet.hpp>
#include <simularity/riaf.hpp>
#include <simularity/transfer.hpp>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numbers>
#include <locale>
#include <string>
using namespace simularity;

void image(const Geometry& g,const TransferMedium& m,double rg,double stop,double emit,double theta,double fov,int size) {
    auto camera=CartesianObserver::from_bl(1.,g.a,100.,theta*std::numbers::pi/180.,0.,0.,"static");
    TransferOptions o; o.r_g_cm=rg; o.nu_obs_hz=2.3e11; o.r_obs=100.; o.r_stop=stop;
    o.r_emit=emit; o.r_escape=100.;
    std::vector<std::pair<double,double>> pixels;
    const double step=fov/size;
    for(int row=0;row<size;++row)for(int col=0;col<size;++col)
        pixels.emplace_back((-fov*0.5+(col+0.5)*step)/100.,(fov*0.5-(row+0.5)*step)/100.);
    const auto result=integrate_camera_batch(camera,pixels,m,o,1);
    auto numbers=[](const auto& values) {
        std::cout<<'[';
        for(std::size_t i=0;i<values.size();++i){if(i)std::cout<<',';std::cout<<values[i];}
        std::cout<<']';
    };
    std::cout<<"{\"intensity_nu\":"; numbers(result.intensity_nu);
    std::cout<<",\"optical_depth\":"; numbers(result.optical_depth);
    std::cout<<",\"stop\":[";
    for(std::size_t i=0;i<result.stop.size();++i){if(i)std::cout<<',';std::cout<<'"'<<result.stop[i]<<'"';}
    std::cout<<"]}\n";
}

int main(int argc,char** argv) {
    std::cout.imbue(std::locale::classic()); std::cout<<std::setprecision(std::numeric_limits<double>::max_digits10);
    if(argc!=2)return 2;
    const std::string model=argv[1];
    if(model=="riaf") {
        Geometry g(1.,0.); RiafPlasma p(g);
        image(g,RiafMedium(p),1e14,p.r_stop(),p.r_max,90.,20.,2);
    } else if(model=="jet") {
        Geometry g(1.,0.5); ParabolicJetPlasma p(g); p.r_max=50.;
        image(g,ParabolicJetMedium(p,4.),1e14,g.outer_horizon()+kRiafHorizonGapM,p.r_max,70.,40.,4);
    } else if(model=="grmhd") {
        Geometry g(1.,0.5); GrmhdGrid grid;
        grid.n1=2; grid.n2=2; grid.n3=2; grid.nprim=8;
        grid.startx={0.4054651081081644,0.,0.}; grid.dx={1.295133582722913,0.5,3.141592653589793};
        grid.r_in=1.5;grid.r_out=20.;grid.gamma=4./3.;
        std::vector<double> values;
        for(int i=0;i<8;++i)values.insert(values.end(),{1.,10.,0.01,0.,0.02,0.05,0.,0.01});
        grid.bind_owned(std::move(values));
        GrmhdCoordinateMap c("mks",0.5,0.3,0.,grid.startx[0],0.82,14.,0.5,1.);
        GrmhdMedium medium(GrmhdPlasma(c,std::move(grid),g,6200000000.,1.672e26));
        image(g,medium,medium.plasma.units.r_g_cm,g.outer_horizon()+kRiafHorizonGapM,20.,90.,20.,2);
    } else return 2;
}
