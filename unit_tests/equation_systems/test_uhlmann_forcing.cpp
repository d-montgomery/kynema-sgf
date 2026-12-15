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

// Sum of marker volumes for a planar wall phi = (n . x - c)
amrex::Real marker_area(
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& nrm,
    const amrex::Real c,
    const int ncell,
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& dx,
    const amrex::GpuArray<int, AMREX_SPACEDIM>& is_periodic,
    int& nmarkers)
{
    const auto markers = planar_markers(nrm, c, ncell, dx, is_periodic);
    nmarkers = static_cast<int>(markers.size());
    amrex::Real vol = 0.0_rt;
    for (const auto& mk : markers) {
        vol += mk.dv;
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
    const amrex::Real vol = marker_area(
        {0.0_rt, 0.0_rt, 1.0_rt}, 1.3_rt, ncell, dx, {1, 1, 0}, nm);
    EXPECT_EQ(nm, ncell * ncell);
    const amrex::Real area = (ncell * dx[0]) * (ncell * dx[1]);
    EXPECT_NEAR(vol, area * dx[2], 1.0e-10_rt);
}

TEST(UhlmannForcing, markers_slanted_wall)
{
    // 45 degree wall in x-z
    const int ncell = 32;
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> dx = {
        1.0_rt, 1.0_rt, 1.0_rt};
    const amrex::Real s = 1.0_rt / std::sqrt(2.0_rt);
    int nm = 0;
    const amrex::Real vol =
        marker_area({-s, 0.0_rt, s}, 7.3_rt, ncell, dx, {0, 1, 0}, nm);
    ASSERT_GT(nm, 0);
    // Each marker represents a surface patch of area h^2 * sqrt(2)
    EXPECT_NEAR(vol / nm, std::sqrt(2.0_rt), 1.0e-10_rt);
}

TEST(UhlmannForcing, reflections_slanted_wall)
{
    // 45 degree wall in x-z, fluid where phi > 0
    const int ncell = 16;
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> dx = {
        1.0_rt, 1.0_rt, 1.0_rt};
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> prob_lo = {
        0.0_rt, 0.0_rt, 0.0_rt};
    const amrex::GpuArray<int, AMREX_SPACEDIM> is_periodic = {0, 1, 0};
    const amrex::Real s = 1.0_rt / std::sqrt(2.0_rt);
    const amrex::Real nrm[AMREX_SPACEDIM] = {-s, 0.0_rt, s};
    const amrex::Real c = 0.3_rt;
    const amrex::Real band = 2.0_rt;
    auto plane = [&](amrex::Real x, amrex::Real y, amrex::Real z) {
        return (nrm[0] * x) + (nrm[1] * y) + (nrm[2] * z) - c;
    };

    const amrex::Box domain(amrex::IntVect(0), amrex::IntVect(ncell - 1));
    amrex::FArrayBox phi(amrex::grow(domain, 1), 1, amrex::The_Cpu_Arena());
    const auto& pa = phi.array();
    amrex::LoopOnCpu(phi.box(), [&](int i, int j, int k) {
        pa(i, j, k) = plane((i + 0.5_rt), (j + 0.5_rt), (k + 0.5_rt));
    });
    amrex::Vector<uh::Reflection> refl;
    uh::find_reflections(
        domain, domain, is_periodic, prob_lo, dx, phi.const_array(), band,
        refl);

    // Normal spacing of a 45 degree wall on a unit grid is sqrt(2)
    const amrex::Real depth = band * std::sqrt(2.0_rt);
    int expected = 0;
    amrex::LoopOnCpu(domain, [&](int i, int j, int k) {
        const amrex::Real p = pa(i, j, k);
        if (p < 0.0_rt && p >= -depth) {
            ++expected;
        }
    });
    ASSERT_GT(expected, 0);
    EXPECT_EQ(static_cast<int>(refl.size()), expected);

    const amrex::Real min_height = uh::min_image_height * std::sqrt(2.0_rt);
    int clipped = 0;
    for (const auto& rf : refl) {
        const amrex::Real xs = rf.iv[0] + 0.5_rt;
        const amrex::Real ys = rf.iv[1] + 0.5_rt;
        const amrex::Real zs = rf.iv[2] + 0.5_rt;
        const amrex::Real ps = plane(xs, ys, zs);
        EXPECT_LT(ps, 0.0_rt);
        // Image point is on the fluid side along the normal, at the mirror
        // distance unless that is below the minimum height
        const amrex::Real height = std::max(-ps, min_height);
        EXPECT_NEAR(
            plane(rf.pos[0], rf.pos[1], rf.pos[2]), height, 1.0e-12_rt);
        const amrex::Real d[AMREX_SPACEDIM] = {
            rf.pos[0] - xs, rf.pos[1] - ys, rf.pos[2] - zs};
        EXPECT_NEAR((d[0] * nrm[2]) - (d[2] * nrm[0]), 0.0_rt, 1.0e-12_rt);
        EXPECT_NEAR(d[1], 0.0_rt, 1.0e-12_rt);
        EXPECT_NEAR(rf.ratio, -ps / height, 1.0e-12_rt);
        EXPECT_LE(rf.ratio, 1.0_rt);
        if (-ps < min_height) {
            ++clipped;
        }
    }
    // The wall offset c = 0.3 puts some shell cell centers close to the wall
    EXPECT_GT(clipped, 0);
}

// Integrated log-law wall force sum_m coef * U t_m * ds_m for a uniform
// tangential velocity U tdir, using the solver's coefficient
amrex::Real integrated_wall_force(
    const amrex::Vector<uh::Marker>& markers,
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& tdir,
    const amrex::Real U,
    const amrex::Real kappa,
    const amrex::Real h,
    const amrex::Real z0,
    amrex::Real& area)
{
    const amrex::Real coef = uh::log_law_coef(U, kappa, h, z0);
    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> f = {
        0.0_rt, 0.0_rt, 0.0_rt};
    area = 0.0_rt;
    for (const auto& mk : markers) {
        area += mk.ds;
        for (int n = 0; n < AMREX_SPACEDIM; ++n) {
            f[n] += coef * U * tdir[n] * mk.ds;
        }
    }
    return std::sqrt((f[0] * f[0]) + (f[1] * f[1]) + (f[2] * f[2]));
}

TEST(UhlmannForcing, slip_mirror_parity)
{
    const amrex::Real s = 1.0_rt / std::sqrt(2.0_rt);
    const amrex::Real nrm[AMREX_SPACEDIM] = {-s, 0.0_rt, s};
    const amrex::Real tan_xz[AMREX_SPACEDIM] = {s, 0.0_rt, s};
    const amrex::Real tan_y[AMREX_SPACEDIM] = {0.0_rt, 1.0_rt, 0.0_rt};
    const amrex::Real um[AMREX_SPACEDIM] = {0.7_rt, -0.2_rt, 1.1_rt};
    auto dot = [](const amrex::Real* a, const amrex::Real* b) {
        return (a[0] * b[0]) + (a[1] * b[1]) + (a[2] * b[2]);
    };

    amrex::Real tgt[AMREX_SPACEDIM];
    uh::slip_target(um, nrm, tgt);
    // Tangential components are kept and the normal component is reversed
    EXPECT_NEAR(dot(tgt, tan_xz), dot(um, tan_xz), 1.0e-12_rt);
    EXPECT_NEAR(dot(tgt, tan_y), dot(um, tan_y), 1.0e-12_rt);
    EXPECT_NEAR(dot(tgt, nrm), -dot(um, nrm), 1.0e-12_rt);
    // Speed is preserved and reflecting twice returns the input
    EXPECT_NEAR(dot(tgt, tgt), dot(um, um), 1.0e-12_rt);
    amrex::Real back[AMREX_SPACEDIM];
    uh::slip_target(tgt, nrm, back);
    for (int n = 0; n < AMREX_SPACEDIM; ++n) {
        EXPECT_NEAR(back[n], um[n], 1.0e-12_rt);
    }

    // Clipped image point: tangential part kept, normal part reversed and
    // scaled by the depth ratio
    const amrex::Real ratio = 0.2_rt;
    uh::slip_target(um, nrm, tgt, ratio);
    EXPECT_NEAR(dot(tgt, tan_xz), dot(um, tan_xz), 1.0e-12_rt);
    EXPECT_NEAR(dot(tgt, tan_y), dot(um, tan_y), 1.0e-12_rt);
    EXPECT_NEAR(dot(tgt, nrm), -ratio * dot(um, nrm), 1.0e-12_rt);
}

TEST(UhlmannForcing, log_law_recovers_u_star)
{
    const amrex::Real kappa = 0.41_rt;
    const amrex::Real h = 1.25e-3_rt;
    const amrex::Real z0 = 3.0e-6_rt;
    const amrex::Real ustars[2] = {0.05_rt, 0.3_rt};
    for (const amrex::Real ustar : ustars) {
        // Probe speed of a log profile with friction velocity ustar at h
        const amrex::Real U = (ustar / kappa) * std::log(h / z0);
        const amrex::Real coef = uh::log_law_coef(U, kappa, h, z0);
        EXPECT_NEAR(kappa * U / std::log(h / z0), ustar, 1.0e-12_rt);
        // The wall acceleration opposes u_t with magnitude u*^2
        EXPECT_LT(coef, 0.0_rt);
        EXPECT_NEAR(std::abs(coef) * U, ustar * ustar, 1.0e-12_rt);
    }
}

TEST(UhlmannForcing, log_law_stress_integral_flat_wall)
{
    const int ncell = 16;
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> dx = {
        1.0_rt, 0.5_rt, 0.25_rt};
    const auto markers = planar_markers(
        {0.0_rt, 0.0_rt, 1.0_rt}, 1.3_rt, ncell, dx, {1, 1, 0});
    const amrex::Real kappa = 0.41_rt;
    const amrex::Real h = 1.25e-3_rt;
    const amrex::Real z0 = 3.0e-6_rt;
    const amrex::Real U = 0.8_rt;
    const amrex::Real ustar = kappa * U / std::log(h / z0);
    amrex::Real area = 0.0_rt;
    const amrex::Real force = integrated_wall_force(
        markers, {1.0_rt, 0.0_rt, 0.0_rt}, U, kappa, h, z0, area);
    const amrex::Real area_exact = (ncell * dx[0]) * (ncell * dx[1]);
    EXPECT_NEAR(area, area_exact, 1.0e-10_rt);
    // Integrated wall stress is u*^2 times the wall area
    EXPECT_NEAR(force, ustar * ustar * area_exact, 1.0e-10_rt);
}

TEST(UhlmannForcing, log_law_stress_integral_slanted_wall)
{
    // 45 degree wall in x-z, periodic in y
    const int ncell = 32;
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> dx = {
        1.0_rt, 1.0_rt, 1.0_rt};
    const amrex::Real s = 1.0_rt / std::sqrt(2.0_rt);
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> nrm = {
        -s, 0.0_rt, s};
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> tdir = {
        s, 0.0_rt, s};
    const auto markers =
        planar_markers(nrm, 7.3_rt, ncell, dx, {0, 1, 0});
    ASSERT_FALSE(markers.empty());
    const amrex::Real kappa = 0.41_rt;
    const amrex::Real h = 1.25e-3_rt;
    const amrex::Real z0 = 3.0e-6_rt;
    const amrex::Real U = 0.8_rt;
    const amrex::Real ustar = kappa * U / std::log(h / z0);
    amrex::Real area = 0.0_rt;
    const amrex::Real force =
        integrated_wall_force(markers, tdir, U, kappa, h, z0, area);
    // Each marker of a 45 degree wall on a unit grid carries sqrt(2)
    EXPECT_NEAR(area, std::sqrt(2.0_rt) * markers.size(), 1.0e-10_rt);
    EXPECT_NEAR(force, ustar * ustar * area, 1.0e-10_rt);
}

namespace {

// Check that the wall-stress weights of every marker sum to one and vanish
// in cells whose centers lie on the solid side of the surface
void check_fluid_side_weights(
    const amrex::Vector<uh::Marker>& markers,
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& dx)
{
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> prob_lo = {
        0.0_rt, 0.0_rt, 0.0_rt};
    for (const auto& mk : markers) {
        amrex::Real wt[uh::stencil_width][uh::stencil_width]
                      [uh::stencil_width];
        int i0[AMREX_SPACEDIM];
        uh::fluid_side_weights(
            uh::KernelType::Roma3, mk, prob_lo, dx, wt, i0);
        amrex::Real wsum = 0.0_rt;
        for (int c = 0; c < uh::stencil_width; ++c) {
            for (int b = 0; b < uh::stencil_width; ++b) {
                for (int a = 0; a < uh::stencil_width; ++a) {
                    const int off[AMREX_SPACEDIM] = {a, b, c};
                    amrex::Real dist = 0.0_rt;
                    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                        dist += (((i0[d] + off[d] + 0.5_rt) * dx[d]) -
                                 mk.pos[d]) *
                                mk.nrm[d];
                    }
                    if (dist <= 0.0_rt) {
                        EXPECT_EQ(wt[c][b][a], 0.0_rt);
                    }
                    wsum += wt[c][b][a];
                }
            }
        }
        EXPECT_NEAR(wsum, 1.0_rt, 1.0e-12_rt);
    }
}

} // namespace

TEST(UhlmannForcing, wall_stress_fluid_side_flat_wall)
{
    const int ncell = 16;
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> dx = {
        1.0_rt, 0.5_rt, 0.25_rt};
    // Wall on a cell face: the full stress goes to the first fluid layer
    const auto face = planar_markers(
        {0.0_rt, 0.0_rt, 1.0_rt}, 1.25_rt, ncell, dx, {1, 1, 0});
    ASSERT_FALSE(face.empty());
    check_fluid_side_weights(face, dx);
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> prob_lo = {
        0.0_rt, 0.0_rt, 0.0_rt};
    for (const auto& mk : face) {
        amrex::Real wt[uh::stencil_width][uh::stencil_width]
                      [uh::stencil_width];
        int i0[AMREX_SPACEDIM];
        uh::fluid_side_weights(
            uh::KernelType::Roma3, mk, prob_lo, dx, wt, i0);
        for (int c = 0; c < uh::stencil_width; ++c) {
            const amrex::Real zc = (i0[2] + c + 0.5_rt) * dx[2];
            amrex::Real layer = 0.0_rt;
            for (int b = 0; b < uh::stencil_width; ++b) {
                for (int a = 0; a < uh::stencil_width; ++a) {
                    layer += wt[c][b][a];
                }
            }
            const bool first = std::abs(zc - (1.25_rt + 0.5_rt * dx[2])) <
                               1.0e-12_rt;
            EXPECT_NEAR(layer, first ? 1.0_rt : 0.0_rt, 1.0e-12_rt);
        }
    }
    // Wall between cell faces
    check_fluid_side_weights(
        planar_markers(
            {0.0_rt, 0.0_rt, 1.0_rt}, 1.3_rt, ncell, dx, {1, 1, 0}),
        dx);
}

TEST(UhlmannForcing, wall_stress_fluid_side_slanted_wall)
{
    const int ncell = 32;
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> dx = {
        1.0_rt, 1.0_rt, 1.0_rt};
    const amrex::Real s = 1.0_rt / std::sqrt(2.0_rt);
    const auto markers =
        planar_markers({-s, 0.0_rt, s}, 7.3_rt, ncell, dx, {0, 1, 0});
    ASSERT_FALSE(markers.empty());
    check_fluid_side_weights(markers, dx);
}

} // namespace kynema_sgf_tests
