#include <cmath>
#include <vector>
#include "gtest/gtest.h"
#include "src/immersed_boundary/ghost_point/ghost_point_utils.H"
#include "AMReX_REAL.H"

using namespace amrex::literals;

namespace kynema_sgf_tests {

namespace gp = kynema_sgf::ib::ghost_point;

namespace {
constexpr amrex::Real tol = 1.0e-12_rt;
} // namespace

TEST(GhostPointUtils, ellipse_sdf_circle)
{
    // Circle of radius 1 (full axes = 2)
    EXPECT_NEAR(gp::ellipse_sdf(2.0_rt, 2.0_rt, 0.5_rt, 0.0_rt), 0.5_rt, tol);
    EXPECT_NEAR(gp::ellipse_sdf(2.0_rt, 2.0_rt, 0.3_rt, 0.4_rt), 0.5_rt, tol);
    EXPECT_NEAR(gp::ellipse_sdf(2.0_rt, 2.0_rt, 2.0_rt, 0.0_rt), -1.0_rt, tol);
    EXPECT_NEAR(gp::ellipse_sdf(2.0_rt, 2.0_rt, 0.0_rt, 1.0_rt), 0.0_rt, tol);
    EXPECT_NEAR(gp::ellipse_sdf(2.0_rt, 2.0_rt, 0.0_rt, 0.0_rt), 1.0_rt, tol);
}

TEST(GhostPointUtils, ellipse_sdf_sign)
{
    // Ellipse with semi-axes 2 and 1: zero on the boundary, correct sign
    EXPECT_NEAR(gp::ellipse_sdf(4.0_rt, 2.0_rt, 2.0_rt, 0.0_rt), 0.0_rt, tol);
    EXPECT_NEAR(gp::ellipse_sdf(4.0_rt, 2.0_rt, 0.0_rt, 1.0_rt), 0.0_rt, tol);
    EXPECT_GT(gp::ellipse_sdf(4.0_rt, 2.0_rt, 1.0_rt, 0.2_rt), 0.0_rt);
    EXPECT_LT(gp::ellipse_sdf(4.0_rt, 2.0_rt, 1.0_rt, 1.0_rt), 0.0_rt);
    // Near the boundary the value approaches the true distance
    EXPECT_NEAR(gp::ellipse_sdf(4.0_rt, 2.0_rt, 0.0_rt, 0.9_rt), 0.1_rt, 1e-2);
}

TEST(GhostPointUtils, trapezoid_sdf_rectangle)
{
    // 2 x 2 square centred at the origin
    EXPECT_NEAR(
        gp::trapezoid_sdf(2.0_rt, 2.0_rt, 2.0_rt, 0.0_rt, 0.0_rt), 1.0_rt, tol);
    EXPECT_NEAR(
        gp::trapezoid_sdf(2.0_rt, 2.0_rt, 2.0_rt, 0.5_rt, 0.0_rt), 0.5_rt, tol);
    EXPECT_NEAR(
        gp::trapezoid_sdf(2.0_rt, 2.0_rt, 2.0_rt, -0.5_rt, 0.2_rt), 0.5_rt,
        tol);
    EXPECT_NEAR(
        gp::trapezoid_sdf(2.0_rt, 2.0_rt, 2.0_rt, 2.0_rt, 0.0_rt), -1.0_rt,
        tol);
    EXPECT_NEAR(
        gp::trapezoid_sdf(2.0_rt, 2.0_rt, 2.0_rt, 0.0_rt, -1.5_rt), -0.5_rt,
        tol);
    EXPECT_NEAR(
        gp::trapezoid_sdf(2.0_rt, 2.0_rt, 2.0_rt, 2.0_rt, 2.0_rt),
        -std::sqrt(2.0_rt), tol);
}

TEST(GhostPointUtils, trapezoid_sdf_slanted)
{
    // Bottom width 2 at v = -1, top width 4 at v = +1
    const amrex::Real top = 4.0_rt;
    const amrex::Real bot = 2.0_rt;
    const amrex::Real hgt = 2.0_rt;
    // Midpoint of the slanted side and the bottom centre lie on the boundary
    EXPECT_NEAR(gp::trapezoid_sdf(top, bot, hgt, 1.5_rt, 0.0_rt), 0.0_rt, tol);
    EXPECT_NEAR(gp::trapezoid_sdf(top, bot, hgt, 0.0_rt, -1.0_rt), 0.0_rt, tol);
    // Centre: closest boundaries are top and bottom
    EXPECT_NEAR(gp::trapezoid_sdf(top, bot, hgt, 0.0_rt, 0.0_rt), 1.0_rt, tol);
    // Point inside near the slanted side: distance to the line
    // 2(x - 1) - (y + 1) = 0, scaled by 1/sqrt(5)
    const amrex::Real x = 1.2_rt;
    const amrex::Real y = 0.0_rt;
    const amrex::Real dside =
        std::abs((2.0_rt * (x - 1.0_rt)) - (y + 1.0_rt)) / std::sqrt(5.0_rt);
    EXPECT_NEAR(gp::trapezoid_sdf(top, bot, hgt, x, y), dside, tol);
    EXPECT_NEAR(gp::trapezoid_sdf(top, bot, hgt, -x, y), dside, tol);
    // Point outside the slanted side
    const amrex::Real xo = 2.0_rt;
    const amrex::Real dout =
        std::abs((2.0_rt * (xo - 1.0_rt)) - (y + 1.0_rt)) / std::sqrt(5.0_rt);
    EXPECT_NEAR(gp::trapezoid_sdf(top, bot, hgt, xo, y), -dout, tol);
}

TEST(GhostPointUtils, classify)
{
    const amrex::Real dx = 1.0_rt;
    EXPECT_EQ(gp::classify(0.5_rt, dx, 3.0_rt, 2.0_rt), gp::stress_band);
    EXPECT_EQ(gp::classify(0.0_rt, dx, 3.0_rt, 2.0_rt), gp::stress_band);
    EXPECT_EQ(gp::classify(3.0_rt, dx, 3.0_rt, 2.0_rt), gp::fluid);
    EXPECT_EQ(gp::classify(0.5_rt, dx, 3.0_rt, 0.0_rt), gp::fluid);
    EXPECT_EQ(gp::classify(-1.0_rt, dx, 3.0_rt, 2.0_rt), gp::ghost);
    EXPECT_EQ(gp::classify(-3.0_rt, dx, 3.0_rt, 2.0_rt), gp::ghost);
    EXPECT_EQ(gp::classify(-3.5_rt, dx, 3.0_rt, 2.0_rt), gp::solid);
}

TEST(GhostPointUtils, ghost_value_no_slip_linear_profile)
{
    // A linear profile u = U * phi is reproduced exactly at the ghost cell
    const amrex::Real uvel[3] = {2.0_rt, -1.0_rt, 0.5_rt};
    const amrex::Real d1 = 1.75_rt;
    const amrex::Real d2 = 0.4_rt;
    amrex::Real u_ip[3];
    for (int n = 0; n < 3; ++n) {
        u_ip[n] = uvel[n] * d1;
    }
    amrex::Real u_g[3];
    gp::ghost_value_no_slip(u_ip, d1, d2, u_g);
    for (int n = 0; n < 3; ++n) {
        EXPECT_NEAR(u_g[n], -uvel[n] * d2, tol);
    }
}

TEST(GhostPointUtils, ghost_value_log_law)
{
    const amrex::Real u_ip[3] = {1.0_rt, 0.0_rt, 0.2_rt};
    const amrex::Real nrm[3] = {0.0_rt, 0.0_rt, 1.0_rt};
    const amrex::Real d1 = 2.0_rt;
    const amrex::Real d2 = 0.5_rt;
    const amrex::Real z0 = 0.01_rt;
    amrex::Real u_g[3];
    gp::ghost_value_log_law(u_ip, nrm, d1, d2, z0, u_g);
    const amrex::Real r = d2 / d1;
    const amrex::Real tfac = 1.0_rt - ((1.0_rt + r) / std::log(d1 / z0));
    EXPECT_NEAR(u_g[0], tfac * 1.0_rt, tol);
    EXPECT_NEAR(u_g[1], 0.0_rt, tol);
    EXPECT_NEAR(u_g[2], -r * 0.2_rt, tol);

    // The ghost-image gradient matches the log-law gradient u*/(kappa d1)
    const amrex::Real kappa = 0.41_rt;
    const amrex::Real ustar = kappa * 1.0_rt / std::log(d1 / z0);
    const amrex::Real dudn = (1.0_rt - u_g[0]) / (d1 + d2);
    EXPECT_NEAR(dudn, ustar / (kappa * d1), tol);

    // Falls back to no-slip when d1 is too close to z0
    amrex::Real u_ns[3];
    gp::ghost_value_log_law(u_ip, nrm, d1, d2, d1, u_g);
    gp::ghost_value_no_slip(u_ip, d1, d2, u_ns);
    for (int n = 0; n < 3; ++n) {
        EXPECT_NEAR(u_g[n], u_ns[n], tol);
    }
}

TEST(GhostPointUtils, log_law_stress)
{
    const amrex::Real uvel = 3.0_rt;
    const amrex::Real u_sip[3] = {uvel, 0.0_rt, 0.1_rt};
    const amrex::Real nrm[3] = {0.0_rt, 0.0_rt, 1.0_rt};
    const amrex::Real d = 1.0_rt;
    const amrex::Real z0 = 0.1_rt;
    const amrex::Real kappa = 0.41_rt;
    amrex::Real rij[6];
    gp::log_law_stress(u_sip, nrm, d, z0, kappa, rij);
    const amrex::Real ustar = kappa * uvel / std::log(d / z0);
    EXPECT_NEAR(rij[gp::sym_index(0, 2)], -ustar * ustar, tol);
    EXPECT_NEAR(rij[gp::sym_index(2, 0)], -ustar * ustar, tol);
    EXPECT_NEAR(rij[gp::sym_index(0, 0)], 0.0_rt, tol);
    EXPECT_NEAR(rij[gp::sym_index(1, 1)], 0.0_rt, tol);
    EXPECT_NEAR(rij[gp::sym_index(2, 2)], 0.0_rt, tol);
    EXPECT_NEAR(rij[gp::sym_index(0, 1)], 0.0_rt, tol);
    EXPECT_NEAR(rij[gp::sym_index(1, 2)], 0.0_rt, tol);

    // No tangential velocity gives no stress
    const amrex::Real u_n[3] = {0.0_rt, 0.0_rt, 1.0_rt};
    gp::log_law_stress(u_n, nrm, d, z0, kappa, rij);
    for (const auto r : rij) {
        EXPECT_NEAR(r, 0.0_rt, tol);
    }
}

TEST(GhostPointUtils, sym_index)
{
    EXPECT_EQ(gp::sym_index(0, 0), 0);
    EXPECT_EQ(gp::sym_index(0, 1), 1);
    EXPECT_EQ(gp::sym_index(1, 0), 1);
    EXPECT_EQ(gp::sym_index(0, 2), 2);
    EXPECT_EQ(gp::sym_index(1, 1), 3);
    EXPECT_EQ(gp::sym_index(1, 2), 4);
    EXPECT_EQ(gp::sym_index(2, 1), 4);
    EXPECT_EQ(gp::sym_index(2, 2), 5);
}

TEST(GhostPointUtils, interpolate_fluid)
{
    constexpr int nx = 4;
    constexpr int ncell = nx * nx * nx;
    std::vector<amrex::Real> fdata(ncell);
    std::vector<amrex::Real> pdata(ncell, 1.0_rt);
    const amrex::Dim3 lo{0, 0, 0};
    const amrex::Dim3 hi{nx, nx, nx};
    const amrex::Array4<amrex::Real> fld(fdata.data(), lo, hi, 1);
    const amrex::Array4<amrex::Real> phi(pdata.data(), lo, hi, 1);
    const amrex::GpuArray<amrex::Real, 3> problo{0.0_rt, 0.0_rt, 0.0_rt};
    const amrex::GpuArray<amrex::Real, 3> dx{1.0_rt, 1.0_rt, 1.0_rt};

    auto linear = [](amrex::Real x, amrex::Real y, amrex::Real z) {
        return (2.0_rt * x) + (3.0_rt * y) - z + 1.0_rt;
    };
    for (int k = 0; k < nx; ++k) {
        for (int j = 0; j < nx; ++j) {
            for (int i = 0; i < nx; ++i) {
                fld(i, j, k) =
                    linear(i + 0.5_rt, j + 0.5_rt, k + 0.5_rt);
            }
        }
    }
    const amrex::Array4<amrex::Real const> cfld(fld);
    const amrex::Array4<amrex::Real const> cphi(phi);

    // All fluid: trilinear interpolation is exact for a linear field
    amrex::Real out = 0.0_rt;
    EXPECT_TRUE(gp::interpolate_fluid(
        1.3_rt, 2.1_rt, 1.7_rt, problo, dx, cfld, cphi, 1, &out));
    EXPECT_NEAR(out, linear(1.3_rt, 2.1_rt, 1.7_rt), tol);

    // Solid corners are excluded and the weights renormalised
    for (int j = 0; j < nx; ++j) {
        for (int i = 0; i < nx; ++i) {
            phi(i, j, 1) = -1.0_rt;
        }
    }
    EXPECT_TRUE(gp::interpolate_fluid(
        1.3_rt, 2.1_rt, 1.7_rt, problo, dx, cfld, cphi, 1, &out));
    // Only the k = 2 plane is used: bilinear in x, y at z = 2.5
    EXPECT_NEAR(out, linear(1.3_rt, 2.1_rt, 2.5_rt), tol);

    // All corners solid: no valid interpolation
    for (int j = 0; j < nx; ++j) {
        for (int i = 0; i < nx; ++i) {
            phi(i, j, 2) = -1.0_rt;
        }
    }
    EXPECT_FALSE(gp::interpolate_fluid(
        1.3_rt, 2.1_rt, 1.7_rt, problo, dx, cfld, cphi, 1, &out));
    EXPECT_NEAR(out, 0.0_rt, tol);

    // Outside the array bounds
    EXPECT_FALSE(gp::interpolate_fluid(
        10.0_rt, 10.0_rt, 10.0_rt, problo, dx, cfld, cphi, 1, &out));
}

} // namespace kynema_sgf_tests
