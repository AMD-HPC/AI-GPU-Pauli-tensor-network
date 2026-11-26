#pragma once
/*
 * rect_6x11.hpp — FlatRect6x11Grid: 6×11 rectangular lattice
 *
 * 66 sites, 115 bonds, 4 color classes:
 *   color 0: horizontal, even-column start  (c=0,2,4,6,8)
 *   color 1: horizontal, odd-column start   (c=1,3,5,7,9)
 *   color 2: vertical,   even-row start     (r=0,2,4)
 *   color 3: vertical,   odd-row start      (r=1,3)
 *
 * Site numbering: row-major, 0-indexed
 *   site(r,c) = r*11 + c   for r in 0..5, c in 0..10
 *
 * Bond layout:
 *   Horizontal bonds 0-59:  bond(r,c) = r*10 + c  (6 rows × 10 bonds)
 *   Vertical bonds  60-114: bond(r,c) = 60 + r*11 + c  (5 row-pairs × 11 bonds)
 *
 * Used by main_pauli_sweep_2gpu_rect11x11 (GPU0 and GPU1 each hold one half).
 * GPU0: 11×11 rows 0-5  (row 5 owned by GPU0)
 * GPU1: 11×11 rows 5-10 (row 5 = local row 0, ghost owned by GPU0)
 */

#include "grid.hpp"
#include "types.hpp"
#include <cstdio>

static constexpr int RECT_6X11_N_SITES  = 66;
static constexpr int RECT_6X11_N_BONDS  = 115;
static constexpr int RECT_6X11_N_COLORS = 4;
static constexpr int RECT_6X11_NX       = 11;
static constexpr int RECT_6X11_NY       = 6;

struct FlatRect6x11Grid : public Grid {

    // v_row_offset: global row of this grid's local row 0.
    //   GPU0: v_row_offset=0  (local r=0 → global r=0, even → Color 2)
    //   GPU1: v_row_offset=5  (local r=0 → global r=5, odd  → Color 3)
    explicit FlatRect6x11Grid(int chi_max_, int v_row_offset = 0)
        : Grid(chi_max_, RECT_6X11_N_COLORS) {
        n_sites = RECT_6X11_N_SITES;
        n_bonds = RECT_6X11_N_BONDS;

        sites.resize(n_sites);
        bonds.resize(n_bonds);

        for (int i = 0; i < n_sites; i++) {
            sites[i].id     = i;
            sites[i].degree = 0;
            sites[i].row    = i / RECT_6X11_NX;
            sites[i].col    = i % RECT_6X11_NX;
            for (int d = 0; d < MAX_DEGREE; d++) {
                sites[i].bond_id[d]     = -1;
                sites[i].bond_local[d]  = d;
                sites[i].neighbor_id[d] = -1;
            }
        }

        int bid = 0;

        // Horizontal bonds (color 0: even c-start, color 1: odd c-start)
        for (int r = 0; r < RECT_6X11_NY; r++) {
            for (int c = 0; c < RECT_6X11_NX-1; c++) {
                int u = r*RECT_6X11_NX + c;
                int v = r*RECT_6X11_NX + c + 1;
                int color = (c % 2 == 0) ? 0 : 1;
                _add_bond(bid, u, v, color);
                bid++;
            }
        }

        // Vertical bonds: color determined by GLOBAL row parity so that
        // GPU1 (v_row_offset=5) assigns Color 3 to its local r=0 bond,
        // matching the full-grid ordering.
        for (int r = 0; r < RECT_6X11_NY-1; r++) {
            for (int c = 0; c < RECT_6X11_NX; c++) {
                int u = r*RECT_6X11_NX + c;
                int v = (r+1)*RECT_6X11_NX + c;
                int global_r = r + v_row_offset;
                int color = (global_r % 2 == 0) ? 2 : 3;
                _add_bond(bid, u, v, color);
                bid++;
            }
        }

        if (bid != RECT_6X11_N_BONDS) {
            fprintf(stderr, "FlatRect6x11Grid: expected %d bonds, got %d\n",
                    RECT_6X11_N_BONDS, bid);
        }

        printf("[FlatRect6x11Grid] %d sites, %d bonds, %d colors, chi_max=%d\n",
               n_sites, n_bonds, (int)colors.size(), chi_max_);
    }

private:
    void _add_bond(int bid, int u, int v, int color) {
        Bond b;
        b.id = bid; b.chi = 1; b.chi_alloc = chi_max;
        b.site_a = u; b.site_b = v;

        int k_u = _next_slot(u);
        sites[u].bond_id[k_u]     = bid;
        sites[u].bond_local[k_u]  = k_u;
        sites[u].neighbor_id[k_u] = v;
        sites[u].degree++;
        b.dir_a = k_u;

        int k_v = _next_slot(v);
        sites[v].bond_id[k_v]     = bid;
        sites[v].bond_local[k_v]  = k_v;
        sites[v].neighbor_id[k_v] = u;
        sites[v].degree++;
        b.dir_b = k_v;

        bonds[bid] = b;

        Gate g;
        g.bond_id    = bid;
        g.site_a     = u;
        g.site_b     = v;
        g.dir_a_to_b = k_u;
        g.dir_b_to_a = k_v;
        colors[color].push_back(g);
    }

    int _next_slot(int sid) {
        for (int d = 0; d < MAX_DEGREE; d++)
            if (sites[sid].bond_id[d] < 0) return d;
        fprintf(stderr, "Site %d: MAX_DEGREE=%d exceeded\n", sid, MAX_DEGREE);
        return 0;
    }
};
