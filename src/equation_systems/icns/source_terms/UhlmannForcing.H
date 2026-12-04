#ifndef UHLMANNFORCING_H
#define UHLMANNFORCING_H

#include <cmath>
#include <numbers>
#include <string>

#include "src/core/FieldDescTypes.H"
#include "src/core/SimTime.H"
#include "AMReX_Array4.H"
#include "AMReX_Box.H"
#include "AMReX_Gpu.H"
#include "AMReX_MultiFab.H"
#include "AMReX_iMultiFab.H"
#include "AMReX_REAL.H"
#include "AMReX_Vector.H"

using namespace amrex::literals;

namespace kynema_sgf {
class CFDSim;
}

/* Direct-forcing immersed boundary method of Uhlmann (2005, JCP 209)
 *
 * Lagrangian markers are placed on the zero contour of a signed distance
 * (positive in the fluid). A preliminary velocity is interpolated to the
 * markers with a regularized delta kernel, the force needed to impose the wall
 * velocity is computed, and the force is spread back to the grid with the
 * same kernel. Used by DragForcing when `DragForcing.ib_method = uhlmann`.
 */
namespace kynema_sgf::pde::icns::uhlmann {

enum class KernelType : int { Roma3 = 0, Peskin4 = 1 };

/* Desired velocity U^d on the markers: zero for a stationary wall, or the
 * ConvectingTaylorVortex solution */
enum class WallVelocity : int { Zero = 0, ConvectingTaylorVortex = 1 };

/* Roma et al. (1999) 3-point kernel, r = (x - X) / h */
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real roma3(amrex::Real r)
{
    r = std::abs(r);
    if (r <= 0.5_rt) {
        return (1.0_rt + std::sqrt(1.0_rt - (3.0_rt * r * r))) / 3.0_rt;
    }
    if (r <= 1.5_rt) {
        const amrex::Real q = 1.0_rt - r;
        return (5.0_rt - (3.0_rt * r) -
                std::sqrt(amrex::max(0.0_rt, 1.0_rt - (3.0_rt * q * q)))) /
               6.0_rt;
    }
    return 0.0_rt;
}

/* Peskin (2002) 4-point kernel, r = (x - X) / h */
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real peskin4(amrex::Real r)
{
    r = std::abs(r);
    if (r <= 1.0_rt) {
        return (3.0_rt - (2.0_rt * r) +
                std::sqrt(1.0_rt + (4.0_rt * r) - (4.0_rt * r * r))) /
               8.0_rt;
    }
    if (r <= 2.0_rt) {
        return (5.0_rt - (2.0_rt * r) -
                std::sqrt(amrex::max(
                    0.0_rt, -7.0_rt + (12.0_rt * r) - (4.0_rt * r * r)))) /
               8.0_rt;
    }
    return 0.0_rt;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
kernel(const KernelType ktype, const amrex::Real r)
{
    return (ktype == KernelType::Roma3) ? roma3(r) : peskin4(r);
}

/* Number of cells per direction in the kernel stencil */
static constexpr int stencil_width = 4;

/* Horizontal velocity of the ConvectingTaylorVortex solution at (x, y, t),
 * matching ConvectingTaylorVortex::UExact and VExact (w = 0).
 */
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::GpuArray<amrex::Real, 2>
ctv_velocity(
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
    return amrex::GpuArray<amrex::Real, 2>{
        {u0 - (std::cos(pi * xs) * std::sin(pi * ys) * decay),
         v0 + (std::sin(pi * xs) * std::cos(pi * ys) * decay)}};
}

/* Fill the 1-D kernel weights and the first cell index of the stencil for a
 * marker at coordinate xm in one direction.
 */
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE int kernel_weights(
    const KernelType ktype,
    const amrex::Real xm,
    const amrex::Real plo,
    const amrex::Real h,
    amrex::Real* w)
{
    const amrex::Real s = ((xm - plo) / h) - 0.5_rt;
    const int i0 = static_cast<int>(std::floor(s)) - 1;
    for (int q = 0; q < stencil_width; ++q) {
        w[q] = kernel(ktype, s - static_cast<amrex::Real>(i0 + q));
    }
    return i0;
}

/* Lagrangian marker: position and associated volume (Uhlmann's Delta V) */
struct Marker
{
    amrex::Real pos[AMREX_SPACEDIM];
    amrex::Real dv;
};

/* Find markers owned by the valid box bx.
 *
 * A marker is placed at each sign change of phi between the cell centers of
 * a cell in bx and its upper neighbour along direction d, provided d is the
 * grid direction most aligned with grad(phi). This yields one marker per
 * surface crossing that is unique across boxes and periodic boundaries.
 * phi must be valid on bx grown by one cell.
 */
void find_markers(
    const amrex::Box& bx,
    const amrex::Box& domain,
    const amrex::GpuArray<int, AMREX_SPACEDIM>& is_periodic,
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& prob_lo,
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& dx,
    const amrex::Array4<const amrex::Real>& phi,
    amrex::Vector<Marker>& markers);

/* Mark solid cells deeper than band * h_n below the surface (1 = deep solid),
 * where h_n is the grid spacing along the local normal.
 */
void interior_mask(
    const amrex::Box& bx,
    const amrex::Box& domain,
    const amrex::GpuArray<int, AMREX_SPACEDIM>& is_periodic,
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& dx,
    const amrex::Array4<const amrex::Real>& phi,
    amrex::Real band,
    const amrex::Array4<int>& mask);

class UhlmannForcing
{
public:
    explicit UhlmannForcing(const CFDSim& sim);

    /* Mask of solid cells that keep the stair-step penalization */
    const amrex::iMultiFab& interior_mask(const amrex::MultiFab& src_term);

    /* Add the immersed boundary force (acceleration units) to src_term.
     * The force is computed at the NPH call and reused at the Old call.
     */
    void
    operator()(int lev, FieldState fstate, amrex::MultiFab& src_term);

private:
    void check_inputs() const;

    void ensure_geometry(const amrex::MultiFab& src_term);

    void compute_signed_distance(amrex::MultiFab& phi) const;

    void compute_force(amrex::MultiFab& src_term);

    const CFDSim& m_sim;
    const SimTime& m_time;

    KernelType m_kernel{KernelType::Roma3};
    std::string m_geometry{"auto"};
    int m_iterations{1};
    bool m_accumulate{true};
    amrex::Real m_band{2.0_rt};
    WallVelocity m_wall{WallVelocity::Zero};
    amrex::Real m_ctv_u0{0.0_rt};
    amrex::Real m_ctv_v0{0.0_rt};
    amrex::Real m_ctv_omega{0.0_rt};
    amrex::Real m_ctv_x_offset{0.0_rt};
    amrex::Real m_ctv_y_offset{0.0_rt};

    bool m_built{false};
    bool m_checked{false};
    amrex::BoxArray m_ba;
    amrex::DistributionMapping m_dm;
    amrex::iMultiFab m_interior;
    amrex::MultiFab m_force;
    amrex::MultiFab m_force_prev;
    int m_force_step{-1};
    amrex::Vector<amrex::Gpu::DeviceVector<Marker>> m_markers;
};

} // namespace kynema_sgf::pde::icns::uhlmann

#endif
