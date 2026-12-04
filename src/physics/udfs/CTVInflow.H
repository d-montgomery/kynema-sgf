#ifndef CTVINFLOW_H
#define CTVINFLOW_H

#include "AMReX_Geometry.H"
#include "AMReX_Gpu.H"
#include "AMReX_REAL.H"

#include <cmath>
#include <numbers>

using namespace amrex::literals;

namespace kynema_sgf {

class Field;

namespace udf {

/* Dirichlet velocity from the exact ConvectingTaylorVortex solution, matching
 * ConvectingTaylorVortex::UExact and VExact (w = 0).
 *
 * AMReX ext_dir ghost cells hold the value on the boundary face (the stencils
 * and the nodal projection read them as face values). The solution is
 * therefore evaluated at the face position in the normal direction and at the
 * cell centre in the tangential directions. Evaluating at the ghost-cell
 * centre instead gives an O(h) boundary error.
 */
struct CTVInflow
{
    struct DeviceOp
    {
        amrex::Real u0{1.0_rt};
        amrex::Real v0{1.0_rt};
        amrex::Real omega{0.0_rt};
        amrex::Real x_offset{0.0_rt};
        amrex::Real y_offset{0.0_rt};

        AMREX_GPU_DEVICE
        amrex::Real exact(
            const amrex::Real x_phys,
            const amrex::Real y_phys,
            const amrex::Real time,
            const int comp) const
        {
            const amrex::Real pi = std::numbers::pi_v<amrex::Real>;
            const amrex::Real xs = x_phys + x_offset - (u0 * time);
            const amrex::Real ys = y_phys + y_offset - (v0 * time);
            const amrex::Real decay = std::exp(-2.0_rt * omega * time);
            if (comp == 0) {
                return u0 - (std::cos(pi * xs) * std::sin(pi * ys) * decay);
            }
            if (comp == 1) {
                return v0 + (std::sin(pi * xs) * std::cos(pi * ys) * decay);
            }
            return 0.0_rt;
        }

        AMREX_GPU_DEVICE
        void operator()(
            const amrex::IntVect& iv,
            amrex::Array4<amrex::Real> const& field,
            amrex::GeometryData const& geom,
            const amrex::Real time,
            amrex::Orientation ori,
            const int comp,
            const int dcomp,
            const int orig_comp) const
        {
            const auto* problo = geom.ProbLo();
            const auto* probhi = geom.ProbHi();
            const auto* dx = geom.CellSize();
            const int d = ori.coordDir();
            const amrex::Real face = ori.isLow() ? problo[d] : probhi[d];

            const amrex::Real xc = problo[0] + ((iv[0] + 0.5_rt) * dx[0]);
            const amrex::Real yc = problo[1] + ((iv[1] + 0.5_rt) * dx[1]);

            const amrex::Real xf = (d == 0) ? face : xc;
            const amrex::Real yf = (d == 1) ? face : yc;

            field(iv[0], iv[1], iv[2], dcomp + comp) =
                exact(xf, yf, time, orig_comp + comp);
        }
    };
    using DeviceType = DeviceOp;

    static std::string identifier() { return "ConvectingTaylorVortex"; }

    explicit CTVInflow(const Field& fld);

    [[nodiscard]] DeviceType device_instance() const { return m_op; }

    DeviceOp m_op;
};

} // namespace udf
} // namespace kynema_sgf

#endif /* CTVINFLOW_H */
