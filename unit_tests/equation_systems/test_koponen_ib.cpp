#include "ks_test_utils/AmrexTest.H"
#include "src/equation_systems/icns/source_terms/KoponenIB.H"
#include "src/physics/multiphase/ChannelBuilder.H"
#include "AMReX_FArrayBox.H"

#include <cmath>

namespace kynema_sgf_tests {

namespace {

constexpr amrex::Real tol = 1.0e-12;

const amrex::Box test_box(amrex::IntVect(-4), amrex::IntVect(6));

amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> unit_dx()
{
    return {AMREX_D_DECL(1.0, 1.0, 1.0)};
}

template <typename F>
void fill_host(amrex::FArrayBox& fab, F&& func)
{
    const auto arr = fab.array();
    amrex::LoopOnCpu(fab.box(), fab.nComp(), [&](int i, int j, int k, int n) {
        arr(i, j, k, n) = func(i, j, k, n);
    });
}

} // namespace

class KoponenIBTest : public AmrexTest
{};

TEST_F(KoponenIBTest, flat_wall_linear)
{
    // Wall on the k = 0 low face: phi = z with cell centers at k + 0.5
    amrex::FArrayBox phi(test_box, 1, amrex::The_Pinned_Arena());
    amrex::FArrayBox vel(test_box, 1, amrex::The_Pinned_Arena());
    fill_host(phi, [](int, int, int k, int) { return k + 0.5; });
    fill_host(vel, [](int, int, int k, int) { return 3.0 * (k + 0.5); });

    const auto st = kynema_sgf::ib::koponen_stencil(
        phi.const_array(), 1, 1, 0, unit_dx(), false, 0.0);
    EXPECT_TRUE(st.forced);
    ASSERT_EQ(st.ndir, 1);
    EXPECT_EQ(st.dir[0], 2);
    EXPECT_EQ(st.step[0], -1);
    EXPECT_NEAR(st.c1[0], 1.0 / 3.0, tol);
    EXPECT_NEAR(st.c2[0], 0.0, tol);
    // Linear profile is reproduced exactly
    EXPECT_NEAR(
        kynema_sgf::ib::koponen_target(st, vel.const_array(), 1, 1, 0, 0),
        1.5, tol);

    // Interior fluid cell is not forced, solid cell has zero target
    const auto st_fluid = kynema_sgf::ib::koponen_stencil(
        phi.const_array(), 1, 1, 2, unit_dx(), false, 0.0);
    EXPECT_FALSE(st_fluid.forced);
    const auto st_solid = kynema_sgf::ib::koponen_stencil(
        phi.const_array(), 1, 1, -1, unit_dx(), false, 0.0);
    EXPECT_TRUE(st_solid.forced);
    EXPECT_EQ(st_solid.ndir, 0);
    EXPECT_NEAR(
        kynema_sgf::ib::koponen_target(
            st_solid, vel.const_array(), 1, 1, -1, 0),
        0.0, tol);
}

TEST_F(KoponenIBTest, flat_wall_quadratic)
{
    // Wall at z = 0.2 inside cell k = 0; quadratic profile vanishing at wall
    const amrex::Real zw = 0.2;
    amrex::FArrayBox phi(test_box, 1, amrex::The_Pinned_Arena());
    amrex::FArrayBox vel(test_box, 1, amrex::The_Pinned_Arena());
    fill_host(phi, [=](int, int, int k, int) { return k + 0.5 - zw; });
    fill_host(vel, [=](int, int, int k, int) {
        const amrex::Real d = k + 0.5 - zw;
        return d * (4.0 - d);
    });

    const auto st = kynema_sgf::ib::koponen_stencil(
        phi.const_array(), 1, 1, 0, unit_dx(), true, 0.0);
    ASSERT_EQ(st.ndir, 1);
    const amrex::Real d0 = 0.5 - zw;
    EXPECT_NEAR(
        kynema_sgf::ib::koponen_target(st, vel.const_array(), 1, 1, 0, 0),
        d0 * (4.0 - d0), tol);

    // Minimum fraction triggers a zero target
    const auto st_min = kynema_sgf::ib::koponen_stencil(
        phi.const_array(), 1, 1, 0, unit_dx(), true, 0.5);
    EXPECT_TRUE(st_min.forced);
    EXPECT_EQ(st_min.ndir, 0);
}

TEST_F(KoponenIBTest, diagonal_wall_averages_directions)
{
    // 45 degree wall, fluid where z - x + 0.3 > 0
    const amrex::Real off = 0.3;
    const amrex::Real s2 = std::sqrt(2.0);
    amrex::FArrayBox phi(test_box, 1, amrex::The_Pinned_Arena());
    amrex::FArrayBox vel(test_box, 1, amrex::The_Pinned_Arena());
    fill_host(phi, [=](int i, int, int k, int) { return (k - i + off) / s2; });
    fill_host(vel, [=](int i, int, int k, int) { return 2.0 * (k - i + off); });

    const auto st = kynema_sgf::ib::koponen_stencil(
        phi.const_array(), 1, 1, 1, unit_dx(), false, 0.0);
    EXPECT_TRUE(st.forced);
    ASSERT_EQ(st.ndir, 2);
    EXPECT_EQ(st.dir[0], 0);
    EXPECT_EQ(st.step[0], 1);
    EXPECT_EQ(st.dir[1], 2);
    EXPECT_EQ(st.step[1], -1);
    EXPECT_NEAR(st.c1[0], off / (1.0 + off), tol);
    EXPECT_NEAR(st.c1[1], off / (1.0 + off), tol);
    EXPECT_NEAR(
        kynema_sgf::ib::koponen_target(st, vel.const_array(), 1, 1, 1, 0),
        2.0 * off, tol);
}

TEST_F(KoponenIBTest, flat_wall_log_law)
{
    // Wall on the k = 0 low face; the forcing cell is at d = 0.5 dz
    const amrex::Real z0 = 0.01;
    amrex::FArrayBox phi(test_box, 1, amrex::The_Pinned_Arena());
    amrex::FArrayBox vel(test_box, 3, amrex::The_Pinned_Arena());
    fill_host(phi, [](int, int, int k, int) { return k + 0.5; });
    // Log-law tangential profile, linear wall-normal profile
    fill_host(vel, [=](int, int, int k, int n) {
        const amrex::Real d = k + 0.5;
        return (n == 2) ? 2.0 * d : (n + 1.0) * std::log(d / z0);
    });

    const auto st = kynema_sgf::ib::koponen_stencil(
        phi.const_array(), 1, 1, 0, unit_dx(), false, 0.0, z0);
    ASSERT_EQ(st.ndir, 1);
    EXPECT_NEAR(st.c1[0], 1.0 / 3.0, tol);
    EXPECT_NEAR(
        st.ct1[0], std::log(0.5 / z0) / std::log(1.5 / z0), tol);
    for (int n = 0; n < 2; ++n) {
        EXPECT_NEAR(
            kynema_sgf::ib::koponen_target(st, vel.const_array(), 1, 1, 0, n),
            (n + 1.0) * std::log(0.5 / z0), tol);
    }
    EXPECT_NEAR(
        kynema_sgf::ib::koponen_target(st, vel.const_array(), 1, 1, 0, 2),
        1.0, tol);

    // Forcing cell closer to the wall than z0: zero tangential target
    const auto st_rough = kynema_sgf::ib::koponen_stencil(
        phi.const_array(), 1, 1, 0, unit_dx(), false, 0.0, 0.6);
    EXPECT_NEAR(st_rough.ct1[0], 0.0, tol);
}

TEST_F(KoponenIBTest, rough_wall_law_limits)
{
    namespace ib = kynema_sgf::ib;
    const amrex::Real kappa = 0.41;
    // Smooth wall: viscous sublayer u+ = y+
    EXPECT_NEAR(ib::rough_wall_uplus(0.1, 0.0, kappa), 0.1, 1.0e-4);
    // Fully rough log region: u+ = ln(y/z0)/kappa
    EXPECT_NEAR(
        ib::rough_wall_uplus(1.0e5, 100.0, kappa), std::log(1.0e3) / kappa,
        5.0e-3);
    // Inside the roughness layer the velocity is zero
    EXPECT_NEAR(ib::rough_wall_uplus(10.0, 100.0, kappa), 0.0, tol);
}

TEST_F(KoponenIBTest, rough_wall_ratio_recovers_utau)
{
    namespace ib = kynema_sgf::ib;
    const amrex::Real kappa = 0.41;
    const amrex::Real nu = 1.0e-5;
    const amrex::Real utau = 0.5;
    // Smooth wall (y+ = 3, 9), transitional (z0+ = 1) and fully rough
    // (z0+ = 50) walls
    const amrex::Real cases[3][3] = {
        {6.0e-5, 1.8e-4, 0.0}, {6.0e-5, 1.8e-4, 2.0e-5}, {1.0e-2, 3.0e-2, 1.0e-3}};
    for (const auto& c : cases) {
        const amrex::Real d_f = c[0];
        const amrex::Real d_2 = c[1];
        const amrex::Real z0 = c[2];
        const amrex::Real u2 =
            ib::rough_wall_uplus(d_2 * utau / nu, z0 * utau / nu, kappa);
        const amrex::Real uf =
            ib::rough_wall_uplus(d_f * utau / nu, z0 * utau / nu, kappa);
        EXPECT_NEAR(
            ib::rough_wall_ratio(d_f, d_2, utau * u2, nu, z0, kappa), uf / u2,
            1.0e-8);
    }
    // Fully rough limit is close to the log-law ratio
    EXPECT_NEAR(
        ib::rough_wall_ratio(1.0e-2, 3.0e-2, 10.0, nu, 1.0e-3, kappa),
        std::log(10.0) / std::log(30.0), 1.0e-2);
    // At rest: laminar ratio; F2 inside the roughness layer: zero target
    EXPECT_NEAR(
        ib::rough_wall_ratio(1.0, 3.0, 0.0, nu, 0.0, kappa), 1.0 / 3.0, tol);
    EXPECT_NEAR(
        ib::rough_wall_ratio(1.0e-3, 2.0e-3, 1.0, nu, 1.0e-2, kappa), 0.0,
        tol);
}

TEST_F(KoponenIBTest, flat_wall_rough_wall_law)
{
    namespace ib = kynema_sgf::ib;
    const amrex::Real kappa = 0.41;
    const amrex::Real nu = 1.0e-5;
    const amrex::Real z0 = 1.0e-3;
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> dx = {
        AMREX_D_DECL(0.01, 0.01, 0.01)};
    amrex::FArrayBox phi(test_box, 1, amrex::The_Pinned_Arena());
    amrex::FArrayBox vel(test_box, 3, amrex::The_Pinned_Arena());
    fill_host(phi, [](int, int, int k, int) { return 0.01 * (k + 0.5); });
    fill_host(vel, [](int, int, int, int n) { return 1.0 + n; });

    auto st = ib::koponen_stencil(
        phi.const_array(), 1, 1, 0, dx, false, 0.0);
    ib::apply_rough_wall_law(st, vel.const_array(), 1, 1, 0, dx, nu, z0, kappa);
    ASSERT_EQ(st.ndir, 1);
    EXPECT_NEAR(st.dist[0], 0.005, tol);
    // Tangential speed at F2 is |(1, 2)|; the normal component stays linear
    const amrex::Real ratio =
        ib::rough_wall_ratio(0.005, 0.015, std::sqrt(5.0), nu, z0, kappa);
    EXPECT_NEAR(st.ct1[0], ratio, tol);
    EXPECT_NEAR(st.c1[0], 1.0 / 3.0, tol);
    EXPECT_NEAR(
        ib::koponen_target(st, vel.const_array(), 1, 1, 0, 0), ratio, tol);
    EXPECT_NEAR(
        ib::koponen_target(st, vel.const_array(), 1, 1, 0, 2), 1.0, tol);
}

TEST_F(KoponenIBTest, thin_gap_is_zero)
{
    // Single fluid layer at k = 0 between solid cells
    amrex::FArrayBox phi(test_box, 1, amrex::The_Pinned_Arena());
    fill_host(phi, [](int, int, int k, int) { return (k == 0) ? 0.5 : -0.5; });
    const auto st = kynema_sgf::ib::koponen_stencil(
        phi.const_array(), 1, 1, 0, unit_dx(), false, 0.0);
    EXPECT_TRUE(st.forced);
    EXPECT_EQ(st.ndir, 0);
}

TEST_F(KoponenIBTest, channel_cross_section_distance)
{
    namespace cb = kynema_sgf::channelbuilder;
    // Rectangle 2 x 2
    EXPECT_NEAR(cb::trapezoid_distance(2.0, 2.0, 2.0, 0.0, 0.5), 0.5, tol);
    EXPECT_NEAR(cb::trapezoid_distance(2.0, 2.0, 2.0, 0.8, 0.0), 0.2, tol);
    EXPECT_NEAR(cb::trapezoid_distance(2.0, 2.0, 2.0, 0.0, 1.5), -0.5, tol);
    // Trapezoid with sloped sides (top 4, bottom 2, height 2): side wall at
    // h = 1.5 - m v with m = (bottom - top) / (2 height)
    const amrex::Real m = (2.0 - 4.0) / (2.0 * 2.0);
    EXPECT_NEAR(
        cb::trapezoid_distance(4.0, 2.0, 2.0, 1.0, 0.0),
        0.5 / std::sqrt(1.0 + (m * m)), tol);
    // Circle of diameter 2 (exact distance)
    EXPECT_NEAR(cb::ellipse_distance(2.0, 2.0, 0.6, 0.0), 0.4, tol);
    EXPECT_NEAR(cb::ellipse_distance(2.0, 2.0, 0.3, 0.4), 0.5, tol);
    EXPECT_NEAR(cb::ellipse_distance(2.0, 2.0, 0.0, 0.0), 1.0, tol);
    EXPECT_NEAR(cb::ellipse_distance(2.0, 2.0, 1.5, 0.0), -0.5, tol);
    // Sign is consistent with ellipse() for a non-circular ellipse
    EXPECT_GT(cb::ellipse_distance(4.0, 2.0, 1.9, 0.0), 0.0);
    EXPECT_LT(cb::ellipse_distance(4.0, 2.0, 0.0, 1.1), 0.0);
}

} // namespace kynema_sgf_tests
