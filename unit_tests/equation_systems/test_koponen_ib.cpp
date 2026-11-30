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
