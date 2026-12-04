#include "gtest/gtest.h"
#include "src/physics/udfs/CTVInflow.H"
#include "AMReX_Array.H"
#include "AMReX_Box.H"
#include "AMReX_FArrayBox.H"
#include "AMReX_Geometry.H"
#include "AMReX_REAL.H"

#include <cmath>
#include <numbers>

using namespace amrex::literals;

namespace kynema_sgf_tests {

namespace {

// Exact ConvectingTaylorVortex velocity, written independently of the UDF
amrex::Real exact_velocity(
    const int comp,
    const amrex::Real u0,
    const amrex::Real v0,
    const amrex::Real omega,
    const amrex::Real x,
    const amrex::Real y,
    const amrex::Real t)
{
    const amrex::Real pi = std::numbers::pi_v<amrex::Real>;
    const amrex::Real xs = x - (u0 * t);
    const amrex::Real ys = y - (v0 * t);
    const amrex::Real decay = std::exp(-2.0_rt * omega * t);
    if (comp == 0) {
        return u0 - (std::cos(pi * xs) * std::sin(pi * ys) * decay);
    }
    if (comp == 1) {
        return v0 + (std::sin(pi * xs) * std::cos(pi * ys) * decay);
    }
    return 0.0_rt;
}

} // namespace

TEST(CTVInflowTest, ghost_holds_exact_face_value_on_all_lateral_faces)
{
    const int n = 16;
    const amrex::Box domain(amrex::IntVect(0), amrex::IntVect(n - 1));
    const amrex::RealBox real_box(
        {-1.5_rt, -1.5_rt, -1.5_rt}, {1.5_rt, 1.5_rt, 1.5_rt});
    const amrex::Array<int, AMREX_SPACEDIM> is_periodic{0, 0, 0};
    const amrex::Geometry geom(
        domain, &real_box, amrex::CoordSys::cartesian, is_periodic.data());

    kynema_sgf::udf::CTVInflow::DeviceOp op;
    op.u0 = 0.0_rt;
    op.v0 = 0.0_rt;
    op.omega = std::numbers::pi_v<amrex::Real> *
               std::numbers::pi_v<amrex::Real> * 0.2_rt;
    op.x_offset = 0.5_rt;
    op.y_offset = 0.5_rt;
    const amrex::Real time = 0.3_rt;

    const amrex::Real dx = geom.CellSize(0);
    const amrex::Real dy = geom.CellSize(1);
    const amrex::Real xlo = geom.ProbLo(0);
    const amrex::Real ylo = geom.ProbLo(1);

    const amrex::Box fbox = amrex::grow(domain, 1);
    amrex::FArrayBox fab(fbox, AMREX_SPACEDIM);
    const auto arr = fab.array();

    for (int dir = 0; dir < 2; ++dir) {
        for (int side = 0; side < 2; ++side) {
            const bool is_low = (side == 0);
            const amrex::Orientation ori(
                dir, is_low ? amrex::Orientation::low
                            : amrex::Orientation::high);
            const amrex::Real face =
                is_low ? geom.ProbLo(dir) : geom.ProbHi(dir);
            const int ig = is_low ? -1 : n;

            for (int t = 0; t < n; ++t) {
                const amrex::IntVect iv_g = (dir == 0)
                                                ? amrex::IntVect(ig, t, 0)
                                                : amrex::IntVect(t, ig, 0);
                const amrex::Real xc = xlo + ((iv_g[0] + 0.5_rt) * dx);
                const amrex::Real yc = ylo + ((iv_g[1] + 0.5_rt) * dy);
                const amrex::Real xf = (dir == 0) ? face : xc;
                const amrex::Real yf = (dir == 1) ? face : yc;

                for (int comp = 0; comp < AMREX_SPACEDIM; ++comp) {
                    op(iv_g, arr, geom.data(), time, ori, comp, 0, 0);
                    const amrex::Real expected = exact_velocity(
                        comp, op.u0, op.v0, op.omega, xf + op.x_offset,
                        yf + op.y_offset, time);
                    EXPECT_NEAR(
                        arr(iv_g[0], iv_g[1], iv_g[2], comp), expected,
                        1.0e-12)
                        << "dir " << dir << " side " << side << " tang " << t
                        << " comp " << comp;
                }
            }
        }
    }
}

} // namespace kynema_sgf_tests
