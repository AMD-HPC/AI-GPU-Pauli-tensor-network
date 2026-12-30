# CppSim Makefile
#
# Build from repository root:
#   make PHYS_DIM=4 main_heavyhex_gamma_mpf_2gpu
#   make PHYS_DIM=4 main_lightcone
#   make PHYS_DIM=4 main_heavyhex_gamma_mpf_DG_2gpu
#   make PHYS_DIM=4 main_gauge_compare
#
# Physical dimension (always use 4 for heavy-hex):
#   make PHYS_DIM=4  — Pauli basis (D=4), required for all heavy-hex binaries

HIPCC    = hipcc
CXXFLAGS = -O3 -std=c++17 -I./include
LIBS     = -lrocblas -lrocsolver -lm
PHYS_DIM ?= 4
DEFINES  = -DPHYS_DIM=$(PHYS_DIM)

SRC = examples
HEADERS = include/types.hpp include/tensor.hpp include/grid.hpp include/workspace.hpp

# ── Primary binaries ───────────────────────────────────────────────────────────

DEPS_2GPU = $(HEADERS) include/heavyhex.hpp include/heavyhex_physics.hpp \
	include/heavyhex_ideal_kick_eps010_data.hpp \
	include/bilinear_form_bp_gpu.hpp include/bilinear_form_bp_gpu3.hpp \
	include/overlap_gpu.hpp

main_heavyhex_gamma_mpf_2gpu: $(SRC)/main_heavyhex_gamma_mpf_2gpu.cpp $(DEPS_2GPU) \
	include/heavyhex_noisy_eps010_gamma1_data.hpp \
	include/heavyhex_noisy_eps010_gamma2_data.hpp \
	include/heavyhex_noisy_eps010_gamma3_data.hpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) -o $@ $(SRC)/$@.cpp $(LIBS) -lpthread
	@echo "Built $@"

main_heavyhex_ergodic_mpf_2gpu: $(SRC)/main_heavyhex_gamma_mpf_2gpu.cpp $(DEPS_2GPU) \
	include/heavyhex_ideal_kick_eps010_gamma1_data.hpp \
	include/heavyhex_ideal_kick_eps015_gamma1_data.hpp \
	include/heavyhex_ideal_kick_eps020_gamma1_data.hpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) -DERGODIC -o $@ $(SRC)/main_heavyhex_gamma_mpf_2gpu.cpp $(LIBS) -lpthread
	@echo "Built $@"

main_heavyhex_ergodic2_mpf_2gpu: $(SRC)/main_heavyhex_gamma_mpf_2gpu.cpp $(DEPS_2GPU) \
	include/heavyhex_ideal_kick_eps010_gamma2_data.hpp \
	include/heavyhex_ideal_kick_eps015_gamma2_data.hpp \
	include/heavyhex_ideal_kick_eps020_gamma2_data.hpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) -DERGODIC2 -o $@ $(SRC)/main_heavyhex_gamma_mpf_2gpu.cpp $(LIBS) -lpthread
	@echo "Built $@"

main_heavyhex_gamma_mpf_DG_2gpu: $(SRC)/main_heavyhex_gamma_mpf_DG_2gpu.cpp $(HEADERS) \
	include/heavyhex.hpp include/heavyhex_physics.hpp include/diag_gauge_ip.hpp \
	include/heavyhex_ideal_kick_eps010_data.hpp \
	include/heavyhex_noisy_eps010_gamma1_data.hpp \
	include/heavyhex_noisy_eps010_gamma2_data.hpp \
	include/heavyhex_noisy_eps010_gamma3_data.hpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) $(DFLAGS) -o $@ $(SRC)/$@.cpp $(LIBS)
	@echo "Built $@"

main_pauli_sweep: $(SRC)/main_pauli_sweep.cpp $(HEADERS) \
	include/heavyhex.hpp include/heavyhex_physics.hpp include/trotter.hpp \
	include/heavyhex_ideal_kick_eps010_data.hpp \
	include/heavyhex_noisy_eps010_gamma1_data.hpp \
	include/heavyhex_noisy_eps010_gamma2_data.hpp \
	include/heavyhex_noisy_eps010_gamma3_data.hpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) -o $@ $(SRC)/$@.cpp $(LIBS)
	@echo "Built $@ (heavy_hex_3x3)"

main_pauli_sweep_f64: $(SRC)/main_pauli_sweep.cpp $(HEADERS) include/scalar_blas.hpp \
	include/heavyhex.hpp include/heavyhex_physics.hpp include/trotter.hpp \
	include/heavyhex_ideal_kick_eps010_data.hpp \
	include/heavyhex_noisy_eps010_gamma1_data.hpp \
	include/heavyhex_noisy_eps010_gamma2_data.hpp \
	include/heavyhex_noisy_eps010_gamma3_data.hpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) -DSCALAR_DOUBLE -o $@ $(SRC)/main_pauli_sweep.cpp $(LIBS)
	@echo "Built $@ (heavy_hex_3x3, Scalar=double)"

main_pauli_sweep_rect16x32: $(SRC)/main_pauli_sweep.cpp $(HEADERS) \
	include/heavyhex.hpp include/heavyhex_physics.hpp include/trotter.hpp \
	include/rect_16x32.hpp \
	include/rect_16x32_ideal_kick_eps010_data.hpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) -DGRAPH_rect_16x32 -o $@ $(SRC)/main_pauli_sweep.cpp $(LIBS)
	@echo "Built $@ (rect_16x32, 512 sites)"

main_pauli_sweep_rect9x32: $(SRC)/main_pauli_sweep.cpp $(HEADERS) \
	include/heavyhex.hpp include/heavyhex_physics.hpp include/trotter.hpp \
	include/rect_9x32.hpp \
	include/rect_9x32_ideal_kick_eps010_data.hpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) -DGRAPH_rect_9x32 -o $@ $(SRC)/main_pauli_sweep.cpp $(LIBS)
	@echo "Built $@ (rect_9x32, 288 sites)"

main_pauli_sweep_rect32x32: $(SRC)/main_pauli_sweep.cpp $(HEADERS) \
	include/heavyhex.hpp include/heavyhex_physics.hpp include/trotter.hpp \
	include/rect_32x32.hpp \
	include/rect_32x32_ideal_kick_eps010_data.hpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) -DGRAPH_rect_32x32 -o $@ $(SRC)/main_pauli_sweep.cpp $(LIBS)
	@echo "Built $@ (rect_32x32, 1024 sites)"

# Ising Heisenberg-picture program (the one of logs/mi355x_20260519): include/main.cpp
#   ./main_ising [nx] [ny] [chi_max] [n_steps] [dt] [h] [J] [cutoff]
main_ising: include/main.cpp $(HEADERS) include/gate.hpp include/physics.hpp include/measures.hpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) -o $@ include/main.cpp $(LIBS)
	@echo "Built $@ (Ising, any NXxNY)"

main_pauli_sweep_rect11x11: $(SRC)/main_pauli_sweep.cpp $(HEADERS) \
	include/heavyhex.hpp include/heavyhex_physics.hpp include/trotter.hpp \
	include/rect_11x11.hpp \
	include/rect_11x11_ideal_kick_eps010_data.hpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) -DGRAPH_rect_11x11 -o $@ $(SRC)/main_pauli_sweep.cpp $(LIBS)
	@echo "Built $@ (rect_11x11, 121 sites)"

main_pauli_sweep_rect17x32: $(SRC)/main_pauli_sweep.cpp $(HEADERS) \
	include/heavyhex.hpp include/heavyhex_physics.hpp include/trotter.hpp \
	include/rect_17x32.hpp \
	include/rect_17x32_ideal_kick_eps010_data.hpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) -DGRAPH_rect_17x32 -o $@ $(SRC)/main_pauli_sweep.cpp $(LIBS)
	@echo "Built $@ (rect_17x32, 544 sites)"

main_pauli_sweep_2gpu_rect16x16: $(SRC)/main_pauli_sweep_2gpu_rect16x16.cpp $(HEADERS) \
	include/heavyhex.hpp include/heavyhex_physics.hpp \
	include/trotter.hpp include/trotter_2gpu.hpp \
	include/rect_9x16.hpp include/rect_9x16_ideal_kick_eps010_data.hpp \
	include/rect_4x16.hpp include/rect_4x16_ideal_kick_eps010_data.hpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) -o $@ $(SRC)/main_pauli_sweep_2gpu_rect16x16.cpp $(LIBS)
	@echo "Built $@ (3-GPU 16x16 split, 256 qubits)"

main_pauli_sweep_2gpu_rect11x11: $(SRC)/main_pauli_sweep_2gpu_rect11x11.cpp $(HEADERS) \
	include/heavyhex.hpp include/heavyhex_physics.hpp \
	include/trotter.hpp include/trotter_2gpu.hpp \
	include/rect_6x11.hpp include/rect_6x11_ideal_kick_eps010_data.hpp \
	include/rect_4x11.hpp include/rect_4x11_ideal_kick_eps010_data.hpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) -o $@ $(SRC)/main_pauli_sweep_2gpu_rect11x11.cpp $(LIBS)
	@echo "Built $@ (3-GPU 11x11 split, 121 qubits)"

main_pauli_sweep_2gpu_rect7x14: $(SRC)/main_pauli_sweep_2gpu_rect7x14.cpp $(HEADERS) \
	include/heavyhex.hpp include/heavyhex_physics.hpp \
	include/permute_gpu.hpp include/trotter.hpp include/trotter_2gpu.hpp \
	include/rect_4x14.hpp include/rect_4x14_ideal_kick_eps010_data.hpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) -o $@ $(SRC)/main_pauli_sweep_2gpu_rect7x14.cpp $(LIBS)
	@echo "Built $@ (2-GPU 7x14 split, 98 qubits)"

# Split programs generated by scripts/gen_rect_split.py (k strips, one per card); the
# layout-independent code is include/strips.hpp. One pattern rule for all of them:
#   make PHYS_DIM=4 main_split_rect21x11_k3_c7_13
main_split_%: $(SRC)/main_split_%.cpp $(HEADERS) include/strips.hpp include/gate.hpp \
	include/measures.hpp include/trotter.hpp include/trotter_2gpu.hpp include/lanes.hpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) -o $@ $< $(LIBS) -lpthread
	@echo "Built $@"

# Cubic z-slab split programs generated by scripts/gen_cubic_split.py (k slabs, one per card);
# the layout-independent code is include/zslabs.hpp. One pattern rule for all of them:
#   make PHYS_DIM=4 main_zslab_cubic5x5x6_k2_c3
main_zslab_%: $(SRC)/main_zslab_%.cpp $(HEADERS) include/zslabs.hpp include/gate.hpp \
	include/measures.hpp include/trotter.hpp include/trotter_2gpu.hpp include/permute_gpu.hpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) -o $@ $< $(LIBS) -lpthread
	@echo "Built $@"

main_pauli_sweep_2gpu_rect31x31: $(SRC)/main_pauli_sweep_2gpu_rect31x31.cpp $(HEADERS) \
	include/heavyhex.hpp include/heavyhex_physics.hpp include/gate.hpp include/measures.hpp \
	include/permute_gpu.hpp include/trotter.hpp include/trotter_2gpu.hpp \
	include/rect_16x31.hpp include/rect_16x31_ideal_kick_eps010_data.hpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) -o $@ $(SRC)/main_pauli_sweep_2gpu_rect31x31.cpp $(LIBS)
	@echo "Built $@ (2-GPU 31x31 split, 961 qubits)"

main_pauli_sweep_2gpu_rect32x32: $(SRC)/main_pauli_sweep_2gpu_rect32x32.cpp $(HEADERS) \
	include/heavyhex.hpp include/heavyhex_physics.hpp \
	include/trotter.hpp include/trotter_2gpu.hpp \
	include/rect_17x32.hpp include/rect_17x32_ideal_kick_eps010_data.hpp \
	include/rect_7x32.hpp include/rect_7x32_ideal_kick_eps010_data.hpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) -o $@ $(SRC)/main_pauli_sweep_2gpu_rect32x32.cpp $(LIBS)
	@echo "Built $@ (2-GPU 32x32 split, 1024 qubits)"

main_pauli_sweep_2gpu_rect16x32: $(SRC)/main_pauli_sweep_2gpu_rect16x32.cpp $(HEADERS) \
	include/heavyhex.hpp include/heavyhex_physics.hpp \
	include/trotter.hpp include/trotter_2gpu.hpp \
	include/rect_9x32.hpp include/rect_9x32_ideal_kick_eps010_data.hpp \
	include/rect_7x32.hpp include/rect_7x32_ideal_kick_eps010_data.hpp \
	include/rect_16x32.hpp include/rect_16x32_ideal_kick_eps010_data.hpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) -o $@ $(SRC)/main_pauli_sweep_2gpu_rect16x32.cpp $(LIBS)
	@echo "Built $@ (2-GPU 16x32 split)"

main_pauli_sweep_cubic3x3x3: $(SRC)/main_pauli_sweep.cpp $(HEADERS) \
	include/heavyhex.hpp include/heavyhex_physics.hpp include/trotter.hpp \
	include/cubic_3x3x3.hpp \
	include/cubic_3x3x3_ideal_kick_eps010_data.hpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) -DGRAPH_cubic_3x3x3 -DMAX_DEGREE=6 -o $@ $(SRC)/main_pauli_sweep.cpp $(LIBS)
	@echo "Built $@ (cubic_3x3x3, 3D, MAX_DEGREE=6)"

main_pauli_sweep_cubic4x4x4: $(SRC)/main_pauli_sweep.cpp $(HEADERS) \
	include/heavyhex.hpp include/heavyhex_physics.hpp include/trotter.hpp \
	include/cubic_4x4x4.hpp \
	include/cubic_4x4x4_ideal_kick_eps010_data.hpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) -DGRAPH_cubic_4x4x4 -DMAX_DEGREE=6 -o $@ $(SRC)/main_pauli_sweep.cpp $(LIBS)
	@echo "Built $@ (cubic_4x4x4, 3D, MAX_DEGREE=6)"

main_pauli_sweep_cubic5x5x7: $(SRC)/main_pauli_sweep.cpp $(HEADERS) \
	include/heavyhex.hpp include/heavyhex_physics.hpp include/trotter.hpp \
	include/cubic_5x5x7.hpp \
	include/cubic_5x5x7_ideal_kick_eps010_data.hpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) -DGRAPH_cubic_5x5x7 -DMAX_DEGREE=6 -o $@ $(SRC)/main_pauli_sweep.cpp $(LIBS)
	@echo "Built $@ (cubic_5x5x7, 3D, MAX_DEGREE=6)"

main_pauli_sweep_cubic5x5x6: $(SRC)/main_pauli_sweep.cpp $(HEADERS) \
	include/heavyhex.hpp include/heavyhex_physics.hpp include/trotter.hpp \
	include/cubic_5x5x6.hpp \
	include/cubic_5x5x6_ideal_kick_eps010_data.hpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) -DGRAPH_cubic_5x5x6 -DMAX_DEGREE=6 -o $@ $(SRC)/main_pauli_sweep.cpp $(LIBS)
	@echo "Built $@ (cubic_5x5x6, 3D, MAX_DEGREE=6)"

main_pauli_sweep_cubic5x5x9: $(SRC)/main_pauli_sweep.cpp $(HEADERS) \
	include/heavyhex.hpp include/heavyhex_physics.hpp include/trotter.hpp \
	include/cubic_5x5x9.hpp \
	include/cubic_5x5x9_ideal_kick_eps010_data.hpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) -DGRAPH_cubic_5x5x9 -DMAX_DEGREE=6 -o $@ $(SRC)/main_pauli_sweep.cpp $(LIBS)
	@echo "Built $@ (cubic_5x5x9, 3D, MAX_DEGREE=6)"

main_pauli_sweep_cubic7x7x7: $(SRC)/main_pauli_sweep.cpp $(HEADERS) \
	include/heavyhex.hpp include/heavyhex_physics.hpp include/trotter.hpp \
	include/cubic_7x7x7.hpp \
	include/cubic_7x7x7_ideal_kick_eps010_data.hpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) -DGRAPH_cubic_7x7x7 -DMAX_DEGREE=6 -o $@ $(SRC)/main_pauli_sweep.cpp $(LIBS)
	@echo "Built $@ (cubic_7x7x7, 3D, MAX_DEGREE=6)"

main_pauli_sweep_cubic5x5x7_f64: $(SRC)/main_pauli_sweep.cpp $(HEADERS) include/scalar_blas.hpp \
	include/heavyhex.hpp include/heavyhex_physics.hpp include/trotter.hpp \
	include/cubic_5x5x7.hpp \
	include/cubic_5x5x7_ideal_kick_eps010_data.hpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) -DGRAPH_cubic_5x5x7 -DMAX_DEGREE=6 -DSCALAR_DOUBLE -o $@ $(SRC)/main_pauli_sweep.cpp $(LIBS)
	@echo "Built $@ (cubic_5x5x7, 3D, MAX_DEGREE=6, Scalar=double)"

main_pauli_sweep_rect7x7: $(SRC)/main_pauli_sweep.cpp $(HEADERS) \
	include/heavyhex.hpp include/heavyhex_physics.hpp include/trotter.hpp \
	include/rect_7x7.hpp \
	include/rect_7x7_ideal_kick_eps010_data.hpp \
	include/rect_7x7_noisy_eps010_gamma1_data.hpp \
	include/rect_7x7_noisy_eps010_gamma2_data.hpp \
	include/rect_7x7_noisy_eps010_gamma3_data.hpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) -DGRAPH_rect_7x7 -o $@ $(SRC)/main_pauli_sweep.cpp $(LIBS)
	@echo "Built $@ (rect_7x7)"

main_pauli_sweep_rect7x7_swapped: $(SRC)/main_pauli_sweep.cpp $(HEADERS) include/scalar_blas.hpp \
	include/heavyhex.hpp include/heavyhex_physics.hpp include/trotter.hpp \
	include/rect_7x7_swapped.hpp \
	include/rect_7x7_ideal_kick_eps010_data.hpp \
	include/rect_7x7_noisy_eps010_gamma1_data.hpp \
	include/rect_7x7_noisy_eps010_gamma2_data.hpp \
	include/rect_7x7_noisy_eps010_gamma3_data.hpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) -DGRAPH_rect_7x7_swapped -o $@ $(SRC)/main_pauli_sweep.cpp $(LIBS)
	@echo "Built $@ (rect_7x7, swapped H/V color order)"

main_pauli_sweep_f64_rect7x7: $(SRC)/main_pauli_sweep.cpp $(HEADERS) include/scalar_blas.hpp \
	include/heavyhex.hpp include/heavyhex_physics.hpp include/trotter.hpp \
	include/rect_7x7.hpp \
	include/rect_7x7_ideal_kick_eps010_data.hpp \
	include/rect_7x7_noisy_eps010_gamma1_data.hpp \
	include/rect_7x7_noisy_eps010_gamma2_data.hpp \
	include/rect_7x7_noisy_eps010_gamma3_data.hpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) -DGRAPH_rect_7x7 -DSCALAR_DOUBLE -o $@ $(SRC)/main_pauli_sweep.cpp $(LIBS)
	@echo "Built $@ (rect_7x7, Scalar=double)"

main_pauli_sweep_hh_dep: $(SRC)/main_pauli_sweep.cpp $(HEADERS) \
	include/heavyhex.hpp include/heavyhex_physics.hpp include/trotter.hpp \
	include/heavyhex_ideal_kick_eps010_data.hpp \
	include/heavyhex_dep_eps010_data.hpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) -DGRAPH_heavyhex_dep -o $@ $(SRC)/main_pauli_sweep.cpp $(LIBS)
	@echo "Built $@ (heavy_hex_3x3 + uniform depolarizing)"

main_generic_lightcone: $(SRC)/main_generic_lightcone.cpp $(HEADERS) \
	include/heavyhex.hpp include/heavyhex_physics.hpp include/trotter.hpp \
	include/heavyhex_ideal_kick_eps010_data.hpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) $(DFLAGS) -o $@ $(SRC)/$@.cpp $(LIBS)
	@echo "Built $@ (heavy_hex_3x3)"

main_generic_lightcone_rect7x7: $(SRC)/main_generic_lightcone.cpp $(HEADERS) \
	include/heavyhex.hpp include/heavyhex_physics.hpp include/trotter.hpp \
	include/rect_7x7.hpp include/rect_7x7_ideal_kick_eps010_data.hpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) -DGRAPH_rect_7x7 -o $@ $(SRC)/main_generic_lightcone.cpp $(LIBS)
	@echo "Built $@ (rect_7x7)"

main_lightcone: $(SRC)/main_lightcone.cpp $(HEADERS) \
	include/heavyhex.hpp include/heavyhex_physics.hpp \
	include/heavyhex_ideal_kick_eps010_data.hpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) -o $@ $(SRC)/$@.cpp $(LIBS)
	@echo "Built $@"

main_gauge_compare: $(SRC)/main_gauge_compare.cpp $(HEADERS) \
	include/heavyhex.hpp include/heavyhex_physics.hpp \
	include/heavyhex_ideal_kick_eps010_data.hpp \
	include/heavyhex_noisy_eps010_gamma1_data.hpp \
	include/heavyhex_noisy_eps010_gamma2_data.hpp \
	include/heavyhex_noisy_eps010_gamma3_data.hpp \
	include/bilinear_form_blf_gpu2.hpp \
	include/sqrt_gauge_ip.hpp \
	include/diag_gauge_ip.hpp \
	include/sqrt_bp_ip.hpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) -o $@ $(SRC)/$@.cpp $(LIBS) -llapack -lblas
	@echo "Built $@"

# ── Legacy/experimental ────────────────────────────────────────────────────────

main_heavyhex: $(SRC)/main_heavyhex.cpp $(HEADERS) include/heavyhex.hpp include/heavyhex_physics.hpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) -o $@ $(SRC)/$@.cpp $(LIBS)
	@echo "Built $@"

main_heavyhex_mpf: $(SRC)/main_heavyhex_mpf.cpp $(HEADERS) \
	include/heavyhex.hpp include/heavyhex_physics.hpp include/overlap_gpu.hpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) -o $@ $(SRC)/$@.cpp $(LIBS) -lpthread
	@echo "Built $@"

main_heavyhex_gamma_mpf: $(SRC)/main_heavyhex_gamma_mpf.cpp $(HEADERS) \
	include/heavyhex.hpp include/heavyhex_physics.hpp \
	include/heavyhex_ideal_kick_eps010_data.hpp \
	include/heavyhex_noisy_eps010_gamma1_data.hpp \
	include/heavyhex_noisy_eps010_gamma2_data.hpp \
	include/heavyhex_noisy_eps010_gamma3_data.hpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) -o $@ $(SRC)/$@.cpp $(LIBS)
	@echo "Built $@"

main_heavyhex_gamma_mpf_ip: $(SRC)/main_heavyhex_gamma_mpf_ip.cpp $(HEADERS) \
	include/heavyhex.hpp include/heavyhex_physics.hpp \
	include/heavyhex_ideal_kick_eps010_data.hpp \
	include/heavyhex_noisy_eps010_gamma1_data.hpp \
	include/heavyhex_noisy_eps010_gamma2_data.hpp \
	include/heavyhex_noisy_eps010_gamma3_data.hpp \
	include/bilinear_form_bp.hpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) -o $@ $(SRC)/$@.cpp $(LIBS)
	@echo "Built $@"

main_heavyhex_ergodic_mpf: $(SRC)/main_heavyhex_ergodic_mpf.cpp $(HEADERS) \
	include/heavyhex.hpp include/heavyhex_physics.hpp \
	include/heavyhex_ideal_kick_eps010_data.hpp \
	include/heavyhex_ideal_kick_eps010_gamma1_data.hpp \
	include/heavyhex_ideal_kick_eps015_gamma1_data.hpp \
	include/heavyhex_ideal_kick_eps020_gamma1_data.hpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) -o $@ $(SRC)/$@.cpp $(LIBS)
	@echo "Built $@"

# ── Tests ──────────────────────────────────────────────────────────────────────

test_blf_sgemm: test/test_blf_sgemm.cpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) -o test/$@ test/$@.cpp $(LIBS)
	@echo "Built test/$@"

test_rocsolver_syevd: test/test_rocsolver_syevd.cpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) -o test/$@ test/$@.cpp $(LIBS)
	@echo "Built test/$@"

test_blf_gpu: test/test_blf_gpu.cpp $(HEADERS) include/heavyhex.hpp include/heavyhex_physics.hpp \
	include/heavyhex_ideal_kick_eps010_data.hpp \
	include/heavyhex_noisy_eps010_gamma1_data.hpp \
	include/bilinear_form_bp.hpp include/bilinear_form_bp_gpu.hpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) -o test/$@ test/$@.cpp $(LIBS)
	@echo "Built test/$@"

test_blf_gpu3: test/test_blf_gpu3.cpp $(HEADERS) include/heavyhex.hpp include/heavyhex_physics.hpp \
	include/heavyhex_ideal_kick_eps010_data.hpp \
	include/heavyhex_noisy_eps010_gamma1_data.hpp \
	include/bilinear_form_bp.hpp \
	include/bilinear_form_bp_cpu2.hpp \
	include/bilinear_form_bp_gpu3.hpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) -o test/$@ test/$@.cpp $(LIBS)
	@echo "Built test/$@"

test_blf_cpu2: test/test_blf_cpu2.cpp $(HEADERS) include/heavyhex.hpp include/heavyhex_physics.hpp \
	include/heavyhex_ideal_kick_eps010_data.hpp \
	include/heavyhex_noisy_eps010_gamma1_data.hpp \
	include/bilinear_form_bp.hpp include/bilinear_form_bp_cpu2.hpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) -o test/$@ test/$@.cpp $(LIBS)
	@echo "Built test/$@"

test_rect7x7_trotter: test/test_rect7x7_trotter.cpp $(HEADERS) \
	include/heavyhex.hpp include/heavyhex_physics.hpp \
	include/rect_7x7.hpp include/rect_7x7_ideal_kick_eps010_data.hpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) -DPHYS_DIM=4 -o test/$@ test/$@.cpp $(LIBS)
	@echo "Built test/$@"

test_rect7x7: test/test_rect7x7.cpp $(HEADERS) \
	include/heavyhex.hpp include/heavyhex_physics.hpp \
	include/rect_7x7.hpp include/rect_7x7_ideal_kick_eps010_data.hpp \
	include/trotter.hpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) -DPHYS_DIM=4 -o test/$@ test/$@.cpp $(LIBS)
	@echo "Built test/$@"

test_lightcone_alloc: test/test_lightcone_alloc.cpp $(HEADERS) \
	include/heavyhex.hpp include/heavyhex_physics.hpp \
	include/heavyhex_ideal_kick_eps010_data.hpp include/rect_7x7.hpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) -DPHYS_DIM=4 -o test/$@ test/$@.cpp $(LIBS)
	@echo "Built test/$@"

test_heavyhex: test/test_heavyhex.cpp $(HEADERS) \
	include/heavyhex.hpp include/heavyhex_physics.hpp \
	include/gate.hpp include/measures.hpp include/workspace.hpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) -o test/$@ test/$@.cpp $(LIBS)
	@echo "Built test/$@"

test_overlap_gpu: test/test_overlap_gpu.cpp $(HEADERS) \
	include/heavyhex.hpp include/heavyhex_physics.hpp \
	include/overlap_gpu.hpp include/measures.hpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) -o test/$@ test/$@.cpp $(LIBS)
	@echo "Built test/$@"

# ── Clean ──────────────────────────────────────────────────────────────────────

clean:
	rm -f main_heavyhex_gamma_mpf_2gpu main_heavyhex_gamma_mpf_DG_2gpu \
	      main_heavyhex_ergodic_mpf_2gpu main_heavyhex_ergodic2_mpf_2gpu \
	      main_pauli_sweep main_pauli_sweep_f64 main_pauli_sweep_rect7x7 main_pauli_sweep_f64_rect7x7 main_pauli_sweep_hh_dep \
	      main_lightcone main_gauge_compare \
	      main_heavyhex main_heavyhex_mpf main_heavyhex_gamma_mpf \
	      main_heavyhex_gamma_mpf_ip main_heavyhex_ergodic_mpf \
	      test/test_blf_* test/test_rocsolver_* test/test_heavyhex \
	      test/test_overlap_* *.o

.PHONY: clean
main_pauli_sweep_cubic3x3x3_f64: $(SRC)/main_pauli_sweep.cpp
	$(HIPCC) $(CXXFLAGS) $(DEFINES) -DGRAPH_cubic_3x3x3 -DMAX_DEGREE=6 -DSCALAR_DOUBLE -o $@ $(SRC)/main_pauli_sweep.cpp $(LIBS)
