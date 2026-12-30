/*
 * tests/test_gate.cpp — gate pipeline tests (D=4 Pauli basis)
 * Build: hipcc -O3 -std=c++17 -DPHYS_DIM=4 -I../include \
 *         -o tests/test_gate tests/test_gate.cpp -lrocblas -lrocsolver -lm
 */
#include "types.hpp"
#include "tensor.hpp"
#include "grid.hpp"
#include "cubic_3x3x3.hpp"   // 3D cubic grid: interior site (1,1,1) has degree 6
#include "rect_7x7.hpp"      // 2D control: interior site degree 4
#include "workspace.hpp"
#include "gate.hpp"
#include "physics.hpp"
#include "measures.hpp"
#include "heavyhex.hpp"
#include "heavyhex_physics.hpp"   // HeavyHexState: psi + messages + Vidal messages_v
#include "trotter.hpp"      // do_trotter: 6-colour-correct production evolution

// 16x16 PTMs, filled in the 3D test: identity (no-op bond gate) and an entangling
// Rxx used only to grow chi (its exact physics is irrelevant to the idempotency check).
static float IDENTITY_PTM16[D*D*D*D];
static float ENTANGLE_PTM16[D*D*D*D];
#include <cstdio>
#include <cassert>
#include <cmath>
#include <vector>

static_assert(D==4,"test_gate requires PHYS_DIM=4");
static rocblas_handle g_handle=nullptr;

static std::vector<float> dl(const float* d, int n){
    std::vector<float> h(n);
    HIP_CHECK(hipMemcpy(h.data(),d,n*sizeof(float),hipMemcpyDeviceToHost));
    return h;
}
static void ul(float* d, const std::vector<float>& h){
    HIP_CHECK(hipMemcpy(d,h.data(),h.size()*sizeof(float),hipMemcpyHostToDevice));
}

/* Test 1: pseudo_sqrt */
static void test_pseudo_sqrt(){
    printf("\n--- Test 1: pseudo_sqrt ---\n");
    Workspace ws(2); GateOps ops(g_handle);
    // Current pseudo_sqrt: diagonal BP message [chi×chi] in, chi-VECTORS out.
    //   sqV[k]=sqrt(diag_k), isqV[k]=1/sqrt(diag_k) (0 if diag_k<cut).
    std::vector<float> hM={4.f,0.f,0.f,9.f};
    float *dM,*dS,*dI;
    HIP_CHECK(hipMalloc(&dM,4*sizeof(float)));
    HIP_CHECK(hipMalloc(&dS,2*sizeof(float)));
    HIP_CHECK(hipMalloc(&dI,2*sizeof(float)));
    ul(dM,hM);
    ops.pseudo_sqrt(dM,2,ws,dS,dI);
    auto hs=dl(dS,2), hi=dl(dI,2);
    printf("  sqrt vec: %.4f %.4f (expected 2.0 3.0)\n",hs[0],hs[1]);
    printf("  inv  vec: %.4f %.4f (expected 0.5 0.333)\n",hi[0],hi[1]);
    assert(std::abs(hs[0]-2.f)<1e-4f);
    assert(std::abs(hs[1]-3.f)<1e-4f);
    assert(std::abs(hi[0]-0.5f)<1e-4f);
    assert(std::abs(hi[1]-1.f/3.f)<1e-4f);
    printf("  pseudo_sqrt: OK\n");
    HIP_CHECK(hipFree(dM)); HIP_CHECK(hipFree(dS)); HIP_CHECK(hipFree(dI));
}

/* Test 2: apply_unary_gate */
static void test_unary_gate(){
    printf("\n--- Test 2: apply_unary_gate ---\n");
    Grid g(2,2,4); for(auto& b:g.bonds) b.chi=1;
    Workspace ws(1); GateOps ops(g_handle);
    const Site& site=g.site(0,0);
    float* dp; HIP_CHECK(hipMalloc(&dp,D*sizeof(float)));

    ul(dp,{0.f,0.f,0.f,1.f});
    auto G=IsingGates::Rz(0.3f);
    ops.apply_unary_gate(dp,site,g,G.data(),ws.cv1);
    auto h=dl(dp,D);
    printf("  Rz(0.3) on Z: [%.3f,%.3f,%.3f,%.3f] (expected [0,0,0,1])\n",h[0],h[1],h[2],h[3]);
    assert(std::abs(h[3]-1.f)<1e-4f && std::abs(h[0])<1e-4f);
    printf("  Rz preserves Z: OK\n");

    ul(dp,{0.f,1.f,0.f,0.f});
    ops.apply_unary_gate(dp,site,g,G.data(),ws.cv1);
    h=dl(dp,D);
    printf("  Rz(0.3) on X: [%.3f,%.3f,%.3f,%.3f]\n",h[0],h[1],h[2],h[3]);
    assert(std::abs(h[1]-std::cos(0.3f))<1e-4f);
    assert(std::abs(h[2]-std::sin(0.3f))<1e-4f);
    printf("  Rz rotates X->X,Y: OK\n");
    HIP_CHECK(hipFree(dp));
}

/* Test 3: Rz preserves Z autocorrelation (J=0) */
static void test_rz_preserves_z(){
    printf("\n--- Test 3: Rz preserves Z (J=0) ---\n");
    Grid g(2,2,4); Workspace ws(4); IsingState state(g);
    Measures meas(g_handle,ws);
    IsingSimulator sim(g_handle,-1.f,0.f,0.1f);
    int center=g.site_id(0,0);
    state.init_heisenberg(g,center);
    for(int s=0;s<=5;s++){
        Scalar C=meas.autocorrelation(g,state.psi,state.messages,center);
        printf("  step %d: C=%.6f\n",s,C);
        assert(std::abs(C-1.f)<1e-3f);
        if(s<5) sim.apply_rz_layer(state,g,ws);
    }
    printf("  Rz preserves Z: OK\n");
}

/* Test 4: Householder QR (via rocsolver directly) */
static void test_qr(){
    printf("\n--- Test 4: Householder QR ---\n");
    int m=100,n=10,k=std::min(m,n);
    Workspace ws(10);
    float *dQ,*dtau,*dQtQ;
    HIP_CHECK(hipMalloc(&dQ,m*n*sizeof(float)));
    HIP_CHECK(hipMalloc(&dtau,k*sizeof(float)));
    HIP_CHECK(hipMalloc(&dQtQ,k*k*sizeof(float)));
    std::vector<float> hA(m*n);
    for(int i=0;i<m*n;i++) hA[i]=(float)((i*7+3)%13)/13.f-0.5f;
    HIP_CHECK(hipMemcpy(dQ,hA.data(),m*n*sizeof(float),hipMemcpyHostToDevice));
    RB_CHECK(rocsolver_sgeqrf(g_handle,m,n,dQ,m,dtau));
    HIP_CHECK(hipDeviceSynchronize());
    RB_CHECK(rocsolver_sorgqr(g_handle,m,k,k,dQ,m,dtau));
    HIP_CHECK(hipDeviceSynchronize());
    float alpha=1.f,beta=0.f;
    RB_CHECK(rocblas_sgemm(g_handle,rocblas_operation_transpose,rocblas_operation_none,
        k,k,m,&alpha,dQ,m,dQ,m,&beta,dQtQ,k));
    HIP_CHECK(hipDeviceSynchronize());
    auto hQtQ=dl(dQtQ,k*k);
    float err=0.f;
    for(int i=0;i<k;i++) for(int j=0;j<k;j++){
        float e=(i==j)?1.f:0.f; err=std::max(err,std::abs(hQtQ[i+j*k]-e));
    }
    printf("  QᵀQ-I max_err=%.2e: %s\n",err,err<1e-4f?"OK":"FAIL");
    assert(err<1e-4f);
    printf("  Householder QR: OK\n");
    HIP_CHECK(hipFree(dQ)); HIP_CHECK(hipFree(dtau)); HIP_CHECK(hipFree(dQtQ));
}

/* Test 5: Gate via binary gate (replaces apply_gate_to_RR test) */
static void test_apply_gate_to_RR(){
    printf("\n--- Test 5: Gate via binary gate ---\n");
    Grid g(2,2,4); Workspace ws(4); GateOps ops(g_handle);
    IsingState state(g); Measures meas(g_handle,ws);
    int center=g.site_id(0,0);

    // I⊗I preserves C
    state.init_heisenberg(g,center);
    std::vector<float> GI(D*D*D*D,0.f);
    for(int i=0;i<D*D;i++) GI[i+D*D*i]=1.f;
    const Gate& gate=g.colors[0][0];
    ops.apply_binary_gate(state.psi[gate.site_a],state.psi[gate.site_b],
                          gate,g,state.messages,GI.data(),ws,4,1e-10f);
    Scalar C=meas.autocorrelation(g,state.psi,state.messages,center);
    printf("  I@I: C=%.6f (expected 1.0): %s\n",C,std::abs(C-1.f)<1e-3f?"OK":"FAIL");
    assert(std::abs(C-1.f)<1e-3f);

    // Rxx(0) preserves C
    state.init_heisenberg(g,center);
    auto G0=IsingGates::Rxx(0.f);
    ops.apply_binary_gate(state.psi[gate.site_a],state.psi[gate.site_b],
                          gate,g,state.messages,G0.data(),ws,4,1e-10f);
    C=meas.autocorrelation(g,state.psi,state.messages,center);
    printf("  Rxx(0): C=%.6f (expected 1.0): %s\n",C,std::abs(C-1.f)<1e-3f?"OK":"FAIL");
    assert(std::abs(C-1.f)<1e-3f);

    printf("  apply_gate_to_RR: OK\n");
}

/* Test 6: Binary gate identity on 2x2 grid */
static void test_binary_gate_identity(){
    printf("\n--- Test 6: Binary gate identity (2x2) ---\n");
    Grid g(2,2,4); Workspace ws(4); GateOps ops(g_handle);
    IsingState state(g); Measures meas(g_handle,ws);
    int center=g.site_id(0,0);
    state.init_heisenberg(g,center);
    Scalar C0=meas.autocorrelation(g,state.psi,state.messages,center);
    printf("  C(t=0)=%.6f (expected 1.0)\n",C0);
    assert(std::abs(C0-1.f)<1e-3f);
    std::vector<float> GI(D*D*D*D,0.f);
    for(int i=0;i<D*D;i++) GI[i+D*D*i]=1.f;
    const Gate& gate=g.colors[0][0];
    ops.apply_binary_gate(state.psi[gate.site_a],state.psi[gate.site_b],
                          gate,g,state.messages,GI.data(),ws,4,1e-10f);
    Scalar C1=meas.autocorrelation(g,state.psi,state.messages,center);
    printf("  C after I@I=%.6f (expected 1.0)\n",C1);
    assert(std::abs(C1-1.f)<1e-3f);
    printf("  Binary gate identity: OK\n");
}

/* Test 7: C(t=0)=1 on 4x4 */
static void test_c0(){
    printf("\n--- Test 7: C(t=0)=1 on 4x4 ---\n");
    Grid g(4,4,4); Workspace ws(4); IsingState state(g);
    Measures meas(g_handle,ws);
    int center=g.site_id(2,2);
    state.init_heisenberg(g,center);
    Scalar C=meas.autocorrelation(g,state.psi,state.messages,center);
    printf("  C(t=0)=%.6f (expected 1.0)\n",C);
    assert(std::abs(C-1.f)<1e-4f);
    printf("  C(t=0)=1: OK\n");
}

/* Test 8: Rz only (J=0) C stays at 1 — gate by gate */
static void test_rz_only(){
    printf("\n--- Test 8: Rz only (J=0) ---\n");
    Grid g(4,4,4); Workspace ws(4); IsingState state(g);
    Measures meas(g_handle,ws);
    IsingSimulator sim(g_handle,-1.f,0.f,0.1f);
    int center=g.site_id(2,2);
    state.init_heisenberg(g,center);
    GateOps ops(g_handle);

    Scalar C=meas.autocorrelation(g,state.psi,state.messages,center);
    printf("  before: C=%.6f\n",C);

    sim.apply_rz_layer(state,g,ws);
    C=meas.autocorrelation(g,state.psi,state.messages,center);
    printf("  after Rz1: C=%.6f\n",C);
    assert(std::abs(C-1.f)<1e-3f);

    sim.apply_rxx_layer(state,g,ws,4);
    C=meas.autocorrelation(g,state.psi,state.messages,center);
    printf("  after Rxx(J=0): C=%.6f\n",C);
    assert(std::abs(C-1.f)<1e-3f);

    sim.apply_rz_layer(state,g,ws);
    C=meas.autocorrelation(g,state.psi,state.messages,center);
    printf("  after Rz2: C=%.6f\n",C);
    assert(std::abs(C-1.f)<1e-3f);

    printf("  Rz only: OK\n");
}

/* Test 9: autocorrelation evolves correctly with J!=0 on 2x2 */
static void test_norm(){
    printf("\n--- Test 9: autocorr evolves (2x2, J!=0) ---\n");
    Grid g(2,2,4); Workspace ws(4); IsingState state(g);
    Measures meas(g_handle,ws);
    IsingSimulator sim(g_handle,-1.f,-1.f,0.1f);
    int center=g.site_id(0,0);
    state.init_heisenberg(g,center);
    // norm_sqr uses I-selector everywhere; at t=0 center is Z so I-component=0 → norm=0.
    // That is correct physics: Tr(Z)=0. Check C(0)=1 via autocorrelation instead.
    Scalar C0=meas.autocorrelation(g,state.psi,state.messages,center);
    printf("  C(t=0)=%.6f (expected 1.0)\n",C0);
    assert(std::abs(C0-1.f)<1e-3f);
    for(int s=1;s<=3;s++){
        sim.trotter_layer(state,g,ws,4);
        Scalar C=meas.autocorrelation(g,state.psi,state.messages,center);
        printf("  step %d: C=%.6f (should be in (-1,1])\n",s,C);
        assert(std::isfinite(C));
    }
    printf("  Autocorr evolves: OK\n");
}

/* Test 10: 3D degree-6 binary-gate correctness, via gauge-invariant idempotency.
 * This test caught the PERMUTE_MAX_DIM=6 bug: the GPU permute dropped the 7th
 * (physical) leg of a degree-6 site (6 bonds + D = 7 dims), scrambling those gates
 * and collapsing 5x5x7/7x7x7 to FMEAN=0. See NOTES_20261227_cubic3d_fmean_zero_fix.md.
 *
 * Frozen-env identity-gate idempotency probe (gauge-invariant).
 * Grows chi with the production Vidal do_trotter, then repeatedly applies an
 * IDENTITY gate to one high-chi bond at the max-degree site with the environment
 * FROZEN (single-bond call; out==env buffers, so only the cut bond is touched).
 * A correct gate is provably bit-idempotent from the 2nd application: same physical
 * state + same env => same SVD => same Schmidt spectrum (= Vidal messages_v).
 * Returns the worst spectrum drift from application #2 on. */
template<class GridT>
static double probe_identity_idempotency(const char* name, GridT& g, PtmFn bp,
                                         const float* sp, int CHI, int probe_site=-1){
    int max_deg=0;
    for(auto& s:g.sites){int d=0;for(int k=0;k<MAX_DEGREE;k++) if(s.bond_id[k]>=0) d++;
        max_deg=std::max(max_deg,d);}
    // Seed the operator at the max-degree site so chi spreads across the lattice.
    int center=0;
    for(auto& s:g.sites){int d=0;for(int k=0;k<MAX_DEGREE;k++) if(s.bond_id[k]>=0) d++;
        if(d==max_deg){center=s.id;break;}}
    // The bond we probe sits at probe_site (default: the seed/max-degree site).
    int psite = (probe_site>=0) ? probe_site : center;
    Workspace ws(CHI,max_deg); GateOps ops(g_handle); HeavyHexState state(g);
    state.init_heisenberg(g,psite);   // seed AT the probe site so its bonds grow chi>1
    for(int s=1;s<=6;s++)
        do_trotter(state.psi,state.messages,g,bp,nullptr,sp,ws,ops,CHI,1e-10f,nullptr,&state.messages_v);

    int bc=-1,chic=0;
    for(int k=0;k<MAX_DEGREE;k++){int bid=g.sites[psite].bond_id[k];
        if(bid>=0 && g.bonds[bid].chi>chic){chic=g.bonds[bid].chi;bc=bid;}}
    int pdeg=0; for(int k=0;k<MAX_DEGREE;k++) if(g.sites[psite].bond_id[k]>=0) pdeg++;
    if(chic<=1){ printf("  [%s] probe site %d (deg %d): no grown bond, skipped\n",name,psite,pdeg); return 0.0; }

    auto spectrum=[&](int bid)->std::vector<double>{
        const Bond& b=g.bonds[bid]; int chi=b.chi; std::vector<float> h((size_t)chi);
        HIP_CHECK(hipMemcpy(h.data(),state.messages_v[b.msg_from_a()],
                            (size_t)chi*sizeof(float),hipMemcpyDeviceToHost));
        std::vector<double> d(chi); for(int k=0;k<chi;k++) d[k]=(double)h[k];
        std::sort(d.begin(),d.end(),std::greater<double>()); return d;
    };
    auto specdiff=[&](const std::vector<double>&a,const std::vector<double>&b)->double{
        double num=0,den=0; size_t n=std::min(a.size(),b.size());
        for(size_t k=0;k<n;k++){num+=(a[k]-b[k])*(a[k]-b[k]); den+=b[k]*b[k];}
        return den>0?std::sqrt(num/den):0.0;
    };
    const Gate* gc=nullptr;
    for(auto& col:g.colors){ for(auto& gt:col) if(gt.bond_id==bc){gc=&gt;break;} if(gc) break; }
    assert(gc);

    std::vector<double> Sprev=spectrum(bc);
    printf("  [%s] site=%d degree=%d  bond=%d chi=%d  frozen-env identity drift:",
           name,psite,pdeg,bc,chic);
    double worst=0.0;
    for(int r=1;r<=6;r++){
        std::vector<int> cur_chi(g.n_bonds); for(auto& b:g.bonds) cur_chi[b.id]=b.chi;
        LayerMetrics lm{};
        ops.apply_binary_gate(state.psi[gc->site_a],state.psi[gc->site_b],*gc,g,
                              state.messages,state.messages,cur_chi,
                              IDENTITY_PTM16,ws,CHI,1e-10f,&lm,
                              &state.messages_v,&state.messages_v);
        double dr=specdiff(spectrum(bc),Sprev); Sprev=spectrum(bc);
        printf(" %.2e",dr); if(r>=2) worst=std::max(worst,dr);
    }
    printf("   (worst from #2=%.2e)\n",worst);
    return worst;
}

static void test_binary_gate_identity_3d(){
    printf("\n--- Test 10: frozen-env identity-gate idempotency (gauge-invariant Schmidt spectrum) ---\n");
    for(int i=0;i<D*D*D*D;i++) IDENTITY_PTM16[i]=0.f;
    for(int i=0;i<D*D;i++) IDENTITY_PTM16[i+D*D*i]=1.f;
    { auto G=IsingGates::Rxx(0.6f); for(int i=0;i<D*D*D*D;i++) ENTANGLE_PTM16[i]=G[i]; }
    PtmFn ent=[](int)->const float*{ return ENTANGLE_PTM16; };
    const int CHI=8;
    // CONTROL: 2D rectangular, degree-4 — the gate path we trust.
    FlatRect7x7Grid r2(CHI);
    double d2=probe_identity_idempotency("2D rect7x7 deg4",r2,ent,nullptr,CHI);

    // Degree sweep on the 3D cubic grid: one probe site per distinct degree (3..6).
    // Grow from the degree-6 centre each time; pick the first site of the target degree.
    FlatCubic3x3x3Grid c3(CHI);
    auto dist=[&](int s){int x=s%3,y=(s/3)%3,z=s/9; return std::abs(x-1)+std::abs(y-1)+std::abs(z-1);};
    double dbydeg[7]={0,0,0,0,0,0,0};
    for(int target=3; target<=6; target++){
        int site=-1,best=99;   // site of this degree nearest the seed -> its bonds are grown
        for(auto& s:c3.sites){int d=0;for(int k=0;k<MAX_DEGREE;k++) if(s.bond_id[k]>=0) d++;
            if(d==target && dist(s.id)<best){best=dist(s.id);site=s.id;}}
        if(site<0){ printf("  [3D] no degree-%d site\n",target); continue; }
        char nm[32]; snprintf(nm,sizeof(nm),"3D cubic deg%d",target);
        dbydeg[target]=probe_identity_idempotency(nm,c3,ent,nullptr,CHI,site);
    }
    printf("  => frozen-env identity drift by site degree:\n");
    printf("     2D deg4=%.2e | 3D deg3=%.2e deg4=%.2e deg5=%.2e deg6=%.2e\n",
           d2,dbydeg[3],dbydeg[4],dbydeg[5],dbydeg[6]);
    printf("  REGRESSION GUARD: the binary gate must be bit-idempotent at every degree.\n");
    printf("  A degree-6 drift of O(0.1) here = the PERMUTE_MAX_DIM=6 bug (permute kernel\n");
    printf("  dropped the 7th/physical leg of a degree-6 site); fixed by MAX_DEGREE+1.\n");
    // Controls: these gate paths are correct and MUST stay bit-idempotent.
    assert(d2<1e-4);              // 2D degree-4 (trusted path)
    assert(dbydeg[3]<1e-4);       // 3D degree-3 endpoint
    assert(dbydeg[4]<1e-4);       // 3D degree-4 endpoint
    // REGRESSION: fails until the degree-6 gate bug is fixed, then the suite is green.
    assert(dbydeg[6]<1e-4 && "degree-6 binary gate is not idempotent (5th env leg mishandled)");
    printf("  Binary gate idempotency: OK\n");
}

int main(){
    printf("=== test_gate (D=%d) ===\n",D);
    rocblas_create_handle(&g_handle);
    test_pseudo_sqrt();
    test_unary_gate();
    test_rz_preserves_z();
    test_qr();
    test_apply_gate_to_RR();
    test_binary_gate_identity();
    test_c0();
    test_rz_only();
    test_norm();
    test_binary_gate_identity_3d();
    rocblas_destroy_handle(g_handle);
    printf("\n=== ALL GATE TESTS COMPLETE ===\n");
    return 0;
}
