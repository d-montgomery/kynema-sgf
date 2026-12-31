#include "gtest/gtest.h"
#include "src/equation_systems/icns/source_terms/UhlmannForcing.H"
#include "AMReX_FArrayBox.H"
#include "AMReX_REAL.H"

using namespace amrex::literals;

namespace kynema_sgf_tests {

namespace uh = kynema_sgf::pde::icns::uhlmann;

namespace {

void check_moments(const uh::KernelType ktype)
{
    const amrex::Real h = 0.7_rt;
    for (int s = 0; s < 37; ++s) {
        const amrex::Real xm = 3.0_rt + (s * h / 36.0_rt);
        amrex::Real w[uh::stencil_width];
        const int i0 = uh::kernel_weights(ktype, xm, 0.0_rt, h, w);
        amrex::Real m0 = 0.0_rt;
        amrex::Real m1 = 0.0_rt;
        for (int q = 0; q < uh::stencil_width; ++q) {
            const amrex::Real xc = (i0 + q + 0.5_rt) * h;
            m0 += w[q];
            m1 += w[q] * (xc - xm) / h;
        }
        EXPECT_NEAR(m0, 1.0_rt, 1.0e-12_rt);
        EXPECT_NEAR(m1, 0.0_rt, 1.0e-12_rt);
    }
}

// Markers of a planar wall phi = (n . x - c)
amrex::Vector<uh::Marker> planar_markers(
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& nrm,
    const amrex::Real c,
    const int ncell,
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& dx,
    const amrex::GpuArray<int, AMREX_SPACEDIM>& is_periodic)
{
    const amrex::Box domain(
        amrex::IntVect(0), amrex::IntVect(ncell - 1));
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> prob_lo = {
        0.0_rt, 0.0_rt, 0.0_rt};
    amrex::FArrayBox phi(amrex::grow(domain, 1), 1, amrex::The_Cpu_Arena());
    const auto& pa = phi.array();
    amrex::LoopOnCpu(phi.box(), [&](int i, int j, int k) {
        const amrex::Real x = (i + 0.5_rt) * dx[0];
        const amrex::Real y = (j + 0.5_rt) * dx[1];
        const amrex::Real z = (k + 0.5_rt) * dx[2];
        pa(i, j, k) = (nrm[0] * x) + (nrm[1] * y) + (nrm[2] * z) - c;
    });
    amrex::Vector<uh::Marker> markers;
    uh::find_markers(
        domain, domain, is_periodic, prob_lo, dx, phi.const_array(), markers);
    return markers;
}

// Mirror cells for phi on a cubic domain of ncell cells; phi is evaluated at
// cell centers on the domain grown by 4 cells
template <typename F>
amrex::Vector<uh::MirrorCell> mirror_cells(
    const F& phi_fn,
    const int ncell,
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& dx,
    const amrex::GpuArray<int, AMREX_SPACEDIM>& is_periodic,
    const amrex::Real band)
{
    const amrex::Box domain(amrex::IntVect(0), amrex::IntVect(ncell - 1));
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> prob_lo = {
        0.0_rt, 0.0_rt, 0.0_rt};
    amrex::FArrayBox phi(amrex::grow(domain, 4), 1, amrex::The_Cpu_Arena());
    const auto& pa = phi.array();
    amrex::LoopOnCpu(phi.box(), [&](int i, int j, int k) {
        pa(i, j, k) = phi_fn(
            (i + 0.5_rt) * dx[0], (j + 0.5_rt) * dx[1], (k + 0.5_rt) * dx[2]);
    });
    amrex::Vector<uh::MirrorCell> cells;
    uh::find_mirror_cells(
        domain, domain, is_periodic, prob_lo, dx, phi.const_array(), band,
        cells);
    return cells;
}

// Sum of marker volumes for a planar wall phi = (n . x - c)
amrex::Real marker_area(
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& nrm,
    const amrex::Real c,
    const int ncell,
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& dx,
    const amrex::GpuArray<int, AMREX_SPACEDIM>& is_periodic,
    int& nmarkers,
    amrex::Real& area)
{
    const auto markers = planar_markers(nrm, c, ncell, dx, is_periodic);
    nmarkers = static_cast<int>(markers.size());
    amrex::Real vol = 0.0_rt;
    area = 0.0_rt;
    for (const auto& mk : markers) {
        vol += mk.dv;
        area += mk.da;
        const amrex::Real p = (nrm[0] * mk.pos[0]) + (nrm[1] * mk.pos[1]) +
                              (nrm[2] * mk.pos[2]) - c;
        EXPECT_NEAR(p, 0.0_rt, 1.0e-10_rt);
    }
    return vol;
}

} // namespace

TEST(UhlmannForcing, kernel_moments)
{
    check_moments(uh::KernelType::Roma3);
    check_moments(uh::KernelType::Peskin4);
}

TEST(UhlmannForcing, kernel_tensor_interp_linear)
{
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> dx = {
        0.5_rt, 0.25_rt, 1.0_rt};
    const amrex::Real xm[AMREX_SPACEDIM] = {2.13_rt, 1.71_rt, 4.44_rt};
    amrex::Real w[AMREX_SPACEDIM][uh::stencil_width];
    int i0[AMREX_SPACEDIM];
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        i0[d] = uh::kernel_weights(
            uh::KernelType::Roma3, xm[d], 0.0_rt, dx[d], w[d]);
    }
    auto field = [](amrex::Real x, amrex::Real y, amrex::Real z) {
        return 1.0_rt + (2.0_rt * x) - (3.0_rt * y) + (0.5_rt * z);
    };
    amrex::Real val = 0.0_rt;
    amrex::Real wsum = 0.0_rt;
    for (int c = 0; c < uh::stencil_width; ++c) {
        for (int b = 0; b < uh::stencil_width; ++b) {
            for (int a = 0; a < uh::stencil_width; ++a) {
                const amrex::Real wt = w[0][a] * w[1][b] * w[2][c];
                val += wt * field(
                                (i0[0] + a + 0.5_rt) * dx[0],
                                (i0[1] + b + 0.5_rt) * dx[1],
                                (i0[2] + c + 0.5_rt) * dx[2]);
                wsum += wt;
            }
        }
    }
    // Spreading with the same weights conserves the total force
    EXPECT_NEAR(wsum, 1.0_rt, 1.0e-12_rt);
    EXPECT_NEAR(val, field(xm[0], xm[1], xm[2]), 1.0e-12_rt);
}

TEST(UhlmannForcing, markers_flat_wall)
{
    const int ncell = 16;
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> dx = {
        1.0_rt, 0.5_rt, 0.25_rt};
    int nm = 0;
    amrex::Real msum = 0.0_rt;
    const amrex::Real vol = marker_area(
        {0.0_rt, 0.0_rt, 1.0_rt}, 1.3_rt, ncell, dx, {1, 1, 0}, nm, msum);
    EXPECT_EQ(nm, ncell * ncell);
    const amrex::Real area = (ncell * dx[0]) * (ncell * dx[1]);
    EXPECT_NEAR(vol, area * dx[2], 1.0e-10_rt);
    // The wall stress integrates to tau times the wall area
    EXPECT_NEAR(msum, area, 1.0e-10_rt);
}

TEST(UhlmannForcing, markers_slanted_wall)
{
    // 45 degree wall in x-z
    const int ncell = 32;
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> dx = {
        1.0_rt, 1.0_rt, 1.0_rt};
    const amrex::Real s = 1.0_rt / std::sqrt(2.0_rt);
    int nm = 0;
    amrex::Real area = 0.0_rt;
    const amrex::Real vol =
        marker_area({-s, 0.0_rt, s}, 7.3_rt, ncell, dx, {0, 1, 0}, nm, area);
    ASSERT_GT(nm, 0);
    // Each marker represents a surface patch of area h^2 * sqrt(2)
    EXPECT_NEAR(vol / nm, std::sqrt(2.0_rt), 1.0e-10_rt);
    EXPECT_NEAR(area / nm, std::sqrt(2.0_rt), 1.0e-10_rt);
}

TEST(UhlmannForcing, log_law_stress)
{
    const amrex::Real kappa = 0.41_rt;
    const amrex::Real h = 0.1_rt;
    const amrex::Real z0 = 1.0e-3_rt;
    const amrex::Real s = 1.0_rt / std::sqrt(2.0_rt);
    const amrex::Real nrm[AMREX_SPACEDIM] = {-s, 0.0_rt, s};
    // Tangential (3 t1 + 4 t2) plus a normal component that must be ignored
    const amrex::Real t1[AMREX_SPACEDIM] = {s, 0.0_rt, s};
    const amrex::Real t2[AMREX_SPACEDIM] = {0.0_rt, 1.0_rt, 0.0_rt};
    amrex::Real up[AMREX_SPACEDIM];
    for (int n = 0; n < AMREX_SPACEDIM; ++n) {
        up[n] = (3.0_rt * t1[n]) + (4.0_rt * t2[n]) + (7.0_rt * nrm[n]);
    }
    amrex::Real tau[AMREX_SPACEDIM];
    uh::log_law_stress(up, nrm, h, z0, kappa, tau);
    const amrex::Real utau = kappa * 5.0_rt / std::log(h / z0);
    for (int n = 0; n < AMREX_SPACEDIM; ++n) {
        const amrex::Real expected =
            -utau * utau * ((0.6_rt * t1[n]) + (0.8_rt * t2[n]));
        EXPECT_NEAR(tau[n], expected, 1.0e-12_rt);
    }

    // No tangential velocity, no stress
    for (int n = 0; n < AMREX_SPACEDIM; ++n) {
        up[n] = 2.0_rt * nrm[n];
    }
    uh::log_law_stress(up, nrm, h, z0, kappa, tau);
    for (int n = 0; n < AMREX_SPACEDIM; ++n) {
        EXPECT_NEAR(tau[n], 0.0_rt, 1.0e-14_rt);
    }
}

TEST(UhlmannForcing, mirror_cells_flat_wall)
{
    // Wall on the k = 4 cell face
    const int ncell = 16;
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> dx = {
        1.0_rt, 0.5_rt, 0.25_rt};
    const amrex::Real zw = 4.0_rt * dx[2];
    const auto cells = mirror_cells(
        [=](amrex::Real, amrex::Real, amrex::Real z) { return z - zw; },
        ncell, dx, {1, 1, 0}, 2.0_rt);
    // Two solid layers lie within 2 dz of the wall
    ASSERT_EQ(static_cast<int>(cells.size()), 2 * ncell * ncell);
    for (const auto& mc : cells) {
        ASSERT_EQ(mc.valid, 1);
        EXPECT_NEAR(mc.nrm[2], 1.0_rt, 1.0e-12_rt);
        // Even reflection about the wall: k = 3 -> 4 and k = 2 -> 5
        EXPECT_TRUE((mc.iv[2] == 2) || (mc.iv[2] == 3));
        const amrex::Real zimg = (7 - mc.iv[2] + 0.5_rt) * dx[2];
        EXPECT_NEAR(mc.img[0], (mc.iv[0] + 0.5_rt) * dx[0], 1.0e-12_rt);
        EXPECT_NEAR(mc.img[1], (mc.iv[1] + 0.5_rt) * dx[1], 1.0e-12_rt);
        EXPECT_NEAR(mc.img[2], zimg, 1.0e-12_rt);
        // The image is a cell center: all weight on that cell
        EXPECT_EQ(mc.lo[0], mc.iv[0]);
        EXPECT_EQ(mc.lo[1], mc.iv[1]);
        EXPECT_EQ(mc.lo[2], 7 - mc.iv[2]);
        EXPECT_NEAR(mc.w[0], 1.0_rt, 1.0e-12_rt);
        // Odd reflection of the normal velocity
        EXPECT_NEAR(mc.nfac, -1.0_rt, 1.0e-12_rt);
    }
}

TEST(UhlmannForcing, mirror_cells_slanted_wall)
{
    const int ncell = 32;
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> dx = {
        1.0_rt, 1.0_rt, 1.0_rt};
    const amrex::Real s = 1.0_rt / std::sqrt(2.0_rt);
    auto phi = [=](amrex::Real x, amrex::Real, amrex::Real z) {
        return (-s * x) + (s * z) - 3.3_rt;
    };
    const auto cells = mirror_cells(phi, ncell, dx, {0, 1, 0}, 1.0_rt);
    ASSERT_GT(cells.size(), 0);
    const amrex::Real hn = std::sqrt(2.0_rt);
    // Fraction of the trilinear weight at x on fluid cells
    auto fluid_fraction = [&](const amrex::Real* x) {
        amrex::Real fsum = 0.0_rt;
        for (int c = 0; c < 2; ++c) {
            for (int b = 0; b < 2; ++b) {
                for (int a = 0; a < 2; ++a) {
                    amrex::Real xc[3];
                    amrex::Real wt = 1.0_rt;
                    const int o[3] = {a, b, c};
                    for (int d = 0; d < 3; ++d) {
                        const amrex::Real sd = (x[d] / dx[d]) - 0.5_rt;
                        const amrex::Real fl = std::floor(sd);
                        xc[d] = (fl + o[d] + 0.5_rt) * dx[d];
                        wt *= (o[d] != 0) ? (sd - fl) : (1.0_rt - (sd - fl));
                    }
                    if (phi(xc[0], xc[1], xc[2]) > 0.0_rt) {
                        fsum += wt;
                    }
                }
            }
        }
        return fsum;
    };
    int nvalid = 0;
    for (const auto& mc : cells) {
        const amrex::Real x[3] = {
            (mc.iv[0] + 0.5_rt) * dx[0], (mc.iv[1] + 0.5_rt) * dx[1],
            (mc.iv[2] + 0.5_rt) * dx[2]};
        const amrex::Real p = phi(x[0], x[1], x[2]);
        EXPECT_LE(p, 0.0_rt);
        EXPECT_GE(p, -hn - 1.0e-12_rt);
        // Images near the domain edges may be rejected; the rest reflect the
        // cell to max(-phi, hn / 2) into the fluid, moved out in steps of
        // hn / 2 only while less than a quarter of the trilinear weight is on
        // fluid cells
        if (mc.valid == 0) {
            continue;
        }
        ++nvalid;
        const amrex::Real pimg = phi(mc.img[0], mc.img[1], mc.img[2]);
        const amrex::Real d0 = amrex::max(-p, 0.5_rt * hn);
        EXPECT_GE(pimg, d0 - 1.0e-10_rt);
        const amrex::Real nstep = (pimg - d0) / (0.5_rt * hn);
        EXPECT_NEAR(nstep, std::round(nstep), 1.0e-10_rt);
        EXPECT_GE(
            fluid_fraction(mc.img), uh::mirror_min_fluid_weight - 1.0e-12_rt);
        if (std::round(nstep) > 0.5_rt) {
            amrex::Real img0[3];
            for (int d = 0; d < 3; ++d) {
                img0[d] = x[d] + ((d0 - p) * mc.nrm[d]);
            }
            EXPECT_LT(fluid_fraction(img0), uh::mirror_min_fluid_weight);
        }
        // The weights sum to one and skip the solid corners
        amrex::Real wsum = 0.0_rt;
        for (int c = 0; c < 2; ++c) {
            for (int b = 0; b < 2; ++b) {
                for (int a = 0; a < 2; ++a) {
                    const amrex::Real wt = mc.w[a + (2 * b) + (4 * c)];
                    EXPECT_GE(wt, 0.0_rt);
                    wsum += wt;
                    const amrex::Real pc = phi(
                        (mc.lo[0] + a + 0.5_rt) * dx[0],
                        (mc.lo[1] + b + 0.5_rt) * dx[1],
                        (mc.lo[2] + c + 0.5_rt) * dx[2]);
                    if (pc <= 0.0_rt) {
                        EXPECT_EQ(wt, 0.0_rt);
                    }
                }
            }
        }
        EXPECT_NEAR(wsum, 1.0_rt, 1.0e-12_rt);
        for (int d = 0; d < 3; ++d) {
            EXPECT_EQ(
                mc.lo[d],
                static_cast<int>(std::floor((mc.img[d] / dx[d]) - 0.5_rt)));
        }
        EXPECT_NEAR(mc.nfac, p / pimg, 1.0e-10_rt);
        EXPECT_NEAR(mc.img[1], (mc.iv[1] + 0.5_rt) * dx[1], 1.0e-12_rt);
    }
    EXPECT_GT(nvalid, 0);
}

TEST(UhlmannForcing, mirror_cells_capped_phi)
{
    // phi capped at 0.3 dz above the wall, as next to a periodic boundary
    // that coincides with a non-crossing ChannelBuilder side wall: only the
    // sign of phi at the image matters
    const int ncell = 16;
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> dx = {
        1.0_rt, 1.0_rt, 1.0_rt};
    const amrex::Real zw = 4.0_rt;
    const auto cells = mirror_cells(
        [=](amrex::Real, amrex::Real, amrex::Real z) {
            return amrex::min(z - zw, 0.3_rt);
        },
        ncell, dx, {1, 1, 0}, 2.0_rt);
    ASSERT_EQ(static_cast<int>(cells.size()), 2 * ncell * ncell);
    for (const auto& mc : cells) {
        EXPECT_EQ(mc.valid, 1);
        EXPECT_NEAR(mc.img[2], 7 - mc.iv[2] + 0.5_rt, 1.0e-12_rt);
    }
}

TEST(UhlmannForcing, mirror_cells_thin_plate_fallback)
{
    // One-cell thick plate centered on cell i = 8: no usable normal
    const int ncell = 16;
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> dx = {
        1.0_rt, 1.0_rt, 1.0_rt};
    const auto cells = mirror_cells(
        [](amrex::Real x, amrex::Real, amrex::Real) {
            return std::abs(x - 8.5_rt) - 0.5_rt;
        },
        ncell, dx, {0, 1, 1}, 1.0_rt);
    ASSERT_EQ(static_cast<int>(cells.size()), ncell * ncell);
    for (const auto& mc : cells) {
        EXPECT_EQ(mc.iv[0], 8);
        EXPECT_EQ(mc.valid, 0);
    }
}

} // namespace kynema_sgf_tests
