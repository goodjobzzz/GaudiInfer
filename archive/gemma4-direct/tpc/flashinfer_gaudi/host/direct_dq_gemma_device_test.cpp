// SPDX-License-Identifier: Apache-2.0
// Small DirectRuntime device test for the Gemma direct-dq author-kernel variants.
#include "g2e/direct_mme.hpp"
#include "g2e/graph.hpp"
#include "g2e/numeric.hpp"
#include "direct_dq_gemma_params.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace g2e;
namespace {
DirectTpcTensor tt(uint64_t addr, DType dtype, std::initializer_list<uint32_t> sizes) {
    DirectTpcTensor t{}; t.addr = addr; t.dtype = dtype; t.dims = uint32_t(sizes.size());
    unsigned i = 0; for (auto s : sizes) t.sizes[i++] = s; return t;
}
std::vector<uint32_t> srf(const DirectDqAddRmsNormQuantGemmaParams& p) { return direct_dq_srf(p); }
std::vector<uint32_t> srf(const DirectDqMulQuantActParams& p) { return direct_dq_srf(p); }
float bf(float x) { return from_bf16(to_bf16(x)); }
std::vector<uint16_t> bf16_vec(const std::vector<float>& x) {
    std::vector<uint16_t> out(x.size()); for (size_t i=0;i<x.size();++i) out[i]=to_bf16(x[i]); return out;
}
void upload(const Device& dev, Stream& st, const DeviceBuffer& d, const void* p, uint64_t bytes) {
    HostBuffer h(dev, bytes); std::memcpy(h.data(), p, bytes); st.upload(h,0,d,0,bytes); st.synchronize();
}
void download(const Device& dev, Stream& st, const DeviceBuffer& d, void* p, uint64_t bytes) {
    HostBuffer h(dev, bytes); st.download(d,0,h,0,bytes); st.synchronize(); std::memcpy(p,h.data(),bytes);
}
std::pair<std::vector<uint8_t>,float> quant_row(const std::vector<float>& x) {
    float mx=0; for(float v:x) mx=std::max(mx,std::abs(v));
    float sc=bf(bf(mx+1.0e-8f)*bf(1.0f/240.0f)); float inv=bf(1.0f/sc);
    std::vector<uint8_t> q(x.size()); for(size_t i=0;i<x.size();++i) q[i]=to_fp8_143(bf(x[i]*inv)); return {q,sc};
}
float dequant(uint8_t q,float s){return from_fp8_143(q)*s;}
float activate(float x,int mode){
    if(mode==0) return x;
    if(mode==1) return bf(0.5f*x*(1.0f+std::tanh(0.7978845608028654f*(x+0.044715f*x*x*x))));
    return bf(x/(1.0f+std::exp(-x)));
}

// Author DirectRuntime contract: a Synapse TPC launch must program the
// special-function table before the first Direct TPC kernel. DirectRuntime's
// constructor only performs NOP/SOB warmup, not this TPC anchor.
void synapse_tpc_anchor(const Device& dev, Stream& st) {
    constexpr uint64_t H = 2304, T = 1;
    DeviceBuffer a(dev, H * 3 * T * 4), b(dev, H * 4 * T * 4), c(dev, 2 * H * T * 3 * 2);
    struct { float eps; int32_t m0; } prm{1.0e-6f, 0};
    GraphBuilder g(dev);
    const auto hi = g.input("h", DType::F32, {T, 3, H});
    const auto mi = g.input("m", DType::F32, {T, 4, H});
    const auto co = g.input("c", DType::BF16, {3, T, 2 * H});
    g.op("ink_mg_gaudi2", {hi, mi}, {co}, &prm, sizeof(prm));
    auto recipe = g.compile("direct_dq_gemma_anchor");
    const std::vector<Binding> bindings = {{"h", &a, 0}, {"m", &b, 0}, {"c", &c, 0}};
    recipe->enqueue(st, bindings);
    st.synchronize();
}
void test_norm(const Device& dev,Stream& st,DirectRuntime& rt,const std::string& dir,
               uint64_t H,uint64_t R,const std::vector<int>& modes){
    std::vector<float> raw(H*R),res(H*R),sw(H),nw(H);
    for(uint64_t i=0;i<H*R;++i){raw[i]=float(int((i*17)%31)-15)/8;res[i]=float(int((i*7)%13)-6)/16;}
    for(uint64_t i=0;i<H;++i){sw[i]=float(1+(i*3)%5)/64;nw[i]=float(int((i*11)%17)-8)/16;}
    auto swi=DirectRuntime::interleave_f32_scales(sw);
    auto rawb=bf16_vec(raw),resb=bf16_vec(res),nwb=bf16_vec(nw);
    std::vector<float> sa(64*R,0);sa[0]=0.125f;sa[64]=0.25f;
    const auto isa=rt.load_tpc_elf(dir+"/direct_dq_add_rmsnorm_quant_gemma_bf16_gaudi2.o");
    for(int mode : modes){
        DeviceBuffer dr(dev,H*R*2),dsa(dev,sa.size()*4),dsw(dev,H*4),dres(dev,H*R*2),dnw(dev,H*2);
        DeviceBuffer dq(dev,H*R),dsc(dev,sa.size()*4),dout(dev,H*R*2);
        upload(dev,st,dr,rawb.data(),rawb.size()*2);upload(dev,st,dsa,sa.data(),sa.size()*4);
        upload(dev,st,dsw,swi.data(),swi.size()*4);upload(dev,st,dres,resb.data(),resb.size()*2);upload(dev,st,dnw,nwb.data(),nwb.size()*2);
        DirectTpcTensor t[]={tt(dr.address(),DType::BF16,{uint32_t(H),uint32_t(R)}),tt(dsa.address(),DType::F32,{64,uint32_t(R)}),
            tt(dsw.address(),DType::F32,{uint32_t(H)}),tt(dres.address(),DType::BF16,{uint32_t(H),uint32_t(R)}),
            tt(dnw.address(),DType::BF16,{uint32_t(H)}),tt(dq.address(),DType::F8,{uint32_t(H),uint32_t(R)}),
            tt(dsc.address(),DType::F32,{64,uint32_t(R)}),tt(dout.address(),DType::BF16,{uint32_t(H),uint32_t(R)})};
        DirectDqAddRmsNormQuantGemmaParams prm{1.0e-6f,1.0f/float(H),1.0f/240.0f,mode};auto words=srf(prm);
        DirectPlan p(rt);p.add_tpc(isa,t,words,uint32_t(R),24);p.prepare();p.run();
        std::vector<uint8_t> gotq(H*R);std::vector<float> gots(sa.size());std::vector<uint16_t> gotr(H*R);
        download(dev,st,dq,gotq.data(),gotq.size());download(dev,st,dsc,gots.data(),gots.size()*4);download(dev,st,dout,gotr.data(),gotr.size()*2);
        for(uint64_t r=0;r<R;++r){
            std::vector<float> summed(H);double ss=0;
            for(uint64_t i=0;i<H;++i){summed[i]=bf(bf(raw[i+H*r]*bf(swi[i]*sa[r*64]))+res[i+H*r]);ss+=double(summed[i])*summed[i];}
            float rrms=float(1.0/std::sqrt(ss/H+1.0e-6));std::vector<float> norm(H);
            for(uint64_t i=0;i<H;++i)norm[i]=bf(summed[i]*bf(nw[i]+(mode==0?1.0f:0.0f))*rrms);
            auto exp=quant_row(norm);size_t bad=0;float maxerr=0;
            for(uint64_t i=0;i<H;++i){size_t j=i+H*r;bad+=gotq[j]!=exp.first[i];maxerr=std::max(maxerr,std::abs(dequant(gotq[j],gots[r*64])-dequant(exp.first[i],exp.second)));}
            std::cout<<"norm mode="<<mode<<" row="<<r<<" mismatch="<<bad<<"/"<<H<<" max_dequant_abs="<<maxerr
                     <<" got_scale="<<gots[r*64]<<" exp_scale="<<exp.second<<"\n";
        }
    }
}

void test_mul(const Device& dev,Stream& st,DirectRuntime& rt,const std::string& dir){
    constexpr uint64_t F=21504,R=1;
    std::vector<float> rawg(F*R),up(F*R),sw(F);
    for(uint64_t i=0;i<F*R;++i){rawg[i]=float(int((i*13)%23)-11)/8;up[i]=float(int((i*19)%29)-14)/16;}
    for(uint64_t i=0;i<F;++i)sw[i]=float(1+(i*5)%7)/128;
    auto swi=DirectRuntime::interleave_f32_scales(sw);auto upb=bf16_vec(up);
    std::vector<float> sa(64*R,0);sa[0]=0.5f;
    const auto isa=rt.load_tpc_elf(dir+"/direct_dq_mul_quant_act_bf16_gaudi2.o");
    for(int mode=0;mode<3;++mode){
        std::vector<float> gate(F*R);for(uint64_t i=0;i<F*R;++i)gate[i]=(mode==0?activate(rawg[i],2):rawg[i]);
        auto gateb=bf16_vec(gate);
        DeviceBuffer dg(dev,F*R*2),du(dev,F*R*2),dsa(dev,sa.size()*4),dsw(dev,F*4),dq(dev,F*R),dsc(dev,sa.size()*4);
        upload(dev,st,dg,gateb.data(),gateb.size()*2);upload(dev,st,du,upb.data(),upb.size()*2);upload(dev,st,dsa,sa.data(),sa.size()*4);upload(dev,st,dsw,swi.data(),swi.size()*4);
        DirectTpcTensor t[]={tt(dg.address(),DType::BF16,{uint32_t(F),uint32_t(R)}),tt(du.address(),DType::BF16,{uint32_t(F),uint32_t(R)}),
            tt(dsa.address(),DType::F32,{64,uint32_t(R)}),tt(dsw.address(),DType::F32,{uint32_t(F)}),
            tt(dq.address(),DType::F8,{uint32_t(F),uint32_t(R)}),tt(dsc.address(),DType::F32,{64,uint32_t(R)})};
        DirectDqMulQuantActParams prm{mode};auto words=srf(prm);DirectPlan p(rt);p.add_tpc(isa,t,words,uint32_t(R),24);p.prepare();p.run();
        std::vector<uint8_t> gotq(F*R);std::vector<float> gots(sa.size());download(dev,st,dq,gotq.data(),gotq.size());download(dev,st,dsc,gots.data(),gots.size()*4);
        std::vector<float> act(F*R);for(uint64_t i=0;i<F*R;++i)act[i]=bf(activate(rawg[i],mode)*bf(up[i]*bf(swi[i%F]*sa[(i/F)*64])));
        auto exp=quant_row(act);size_t bad=0;float maxerr=0;
        for(uint64_t i=0;i<F*R;++i){bad+=gotq[i]!=exp.first[i];maxerr=std::max(maxerr,std::abs(dequant(gotq[i],gots[(i/F)*64])-dequant(exp.first[i],exp.second)));}
        std::cout<<"mul mode="<<mode<<" mismatch="<<bad<<"/"<<F*R<<" max_dequant_abs="<<maxerr
                 <<" got_scale="<<gots[0]<<" exp_scale="<<exp.second<<" last_got="<<unsigned(gotq.back())<<" last_exp="<<unsigned(exp.first.back())<<"\n";
    }
}
} // namespace

int main(int argc,char**argv){
    try{
        const int stage=argc>2?std::stoi(argv[2]):0;
        DirectRuntime::ensure_scal_config();Device dev;Stream st(dev);
        synapse_tpc_anchor(dev, st);
        DirectRuntime rt(dev);
        std::string dir=argc>1?argv[1]:"/home/wwczzz/gaudi2/deployments/gaudiinfer/build/tpc/flashinfer_gaudi";
        std::cout<<"direct-dq Gemma device test stage="<<stage<<" objects="<<dir<<"\n";
        if(stage==0) test_norm(dev,st,rt,dir,512,1,{1});
        else if(stage==1) test_norm(dev,st,rt,dir,2816,1,{1});
        else if(stage==2) test_norm(dev,st,rt,dir,2816,2,{0,1});
        else if(stage==3) test_mul(dev,st,rt,dir);
        else throw std::invalid_argument("stage must be 0..3");
        std::cout<<"direct-dq Gemma device test DONE\n";return 0;
    }catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}
}
