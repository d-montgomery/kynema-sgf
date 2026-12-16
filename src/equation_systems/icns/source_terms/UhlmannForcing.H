#ifndef UHLMANNFORCING_H
#define UHLMANNFORCING_H

#include <cmath>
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

/* Velocity imposed in the solid shell next to the surface, selected by
 * DragForcing.uhlmann.order: None (order 1) leaves the shell to the marker
 * forcing. OddReflection (order 2) drives the tangential velocity of each
 * shell cell to the negative of the tangential velocity at its image point,
 * so the extended field is smooth across a no-slip wall; the normal
 * component is left to the markers and the projection. SlipReflection (order
 * 2 with a wall model) keeps the tangential velocity of the image point and
 * reverses its normal component.
 */
enum class SolidExtension : int { None = 0, OddReflection = 1, SlipReflection = 2 };

/* None imposes the full no-slip velocity at the markers. LogLaw samples the
 * velocity at a fixed height above the surface. With order 1 the markers are
 * moved into the fluid and impose the log-law velocity there (log_law_target).
 * With order 2 the markers impose only the normal velocity and the wall shear
 * stress of the log law is applied.
 */
enum class WallModel : int { None = 0, LogLaw = 1 };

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

/* Slip-reflection velocity of a solid shell cell: the tangential part of the
 * image-point velocity um is kept and its normal part is reversed and scaled
 * by ratio, the shell cell depth over the image point height (1 for a mirror
 * point).
 */
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void slip_target(
    const amrex::Real* um,
    const amrex::Real* nrm,
    amrex::Real* target,
    const amrex::Real ratio = 1.0_rt)
{
    amrex::Real un = 0.0_rt;
    for (int n = 0; n < AMREX_SPACEDIM; ++n) {
        un += um[n] * nrm[n];
    }
    for (int n = 0; n < AMREX_SPACEDIM; ++n) {
        target[n] = um[n] - ((1.0_rt + ratio) * un * nrm[n]);
    }
}

/* No-slip (odd) reflection velocity of a solid shell cell with velocity us:
 * the tangential part is the negative of the tangential part of the
 * image-point velocity um scaled by ratio, and the normal part of us is kept.
 * Negating the normal component as well would make the extended field
 * divergent at the surface.
 */
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void noslip_target(
    const amrex::Real* um,
    const amrex::Real* us,
    const amrex::Real* nrm,
    amrex::Real* target,
    const amrex::Real ratio = 1.0_rt)
{
    amrex::Real umn = 0.0_rt;
    amrex::Real usn = 0.0_rt;
    for (int n = 0; n < AMREX_SPACEDIM; ++n) {
        umn += um[n] * nrm[n];
        usn += us[n] * nrm[n];
    }
    for (int n = 0; n < AMREX_SPACEDIM; ++n) {
        target[n] = (-ratio * (um[n] - (umn * nrm[n]))) + (usn * nrm[n]);
    }
}

/* Grid spacing along the unit normal nrm, 1 / sqrt(sum_d (n_d / dx_d)^2) */
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real normal_grid_spacing(
    const amrex::Real* nrm,
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& dx)
{
    amrex::Real s = 0.0_rt;
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        s += (nrm[d] / dx[d]) * (nrm[d] / dx[d]);
    }
    return 1.0_rt / std::sqrt(s);
}

/* Trilinear interpolation of the cell-centered vector field u at xp */
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void probe_velocity(
    const amrex::Array4<const amrex::Real>& u,
    const amrex::Real* xp,
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& prob_lo,
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& dx,
    amrex::Real* up)
{
    int ip[AMREX_SPACEDIM];
    amrex::Real fp[AMREX_SPACEDIM];
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        const amrex::Real s = ((xp[d] - prob_lo[d]) / dx[d]) - 0.5_rt;
        const amrex::Real fl = std::floor(s);
        ip[d] = static_cast<int>(fl);
        fp[d] = s - fl;
    }
    for (int n = 0; n < AMREX_SPACEDIM; ++n) {
        up[n] = 0.0_rt;
    }
    for (int c = 0; c < 2; ++c) {
        for (int b = 0; b < 2; ++b) {
            for (int a = 0; a < 2; ++a) {
                const amrex::Real wt = (a ? fp[0] : 1.0_rt - fp[0]) *
                                       (b ? fp[1] : 1.0_rt - fp[1]) *
                                       (c ? fp[2] : 1.0_rt - fp[2]);
                for (int n = 0; n < AMREX_SPACEDIM; ++n) {
                    up[n] += wt * u(ip[0] + a, ip[1] + b, ip[2] + c, n);
                }
            }
        }
    }
}

/* Velocity-target log-law wall model (order 1): velocity imposed at distance
 * d from the surface given the probe velocity up at height h. The normal
 * component is zero and the tangential part of up is scaled to height d with
 * the log law, ln(d / z0) / ln(h / z0).
 */
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void log_law_target(
    const amrex::Real* up,
    const amrex::Real* nrm,
    const amrex::Real d,
    const amrex::Real h,
    const amrex::Real z0,
    amrex::Real* target)
{
    amrex::Real un = 0.0_rt;
    for (int n = 0; n < AMREX_SPACEDIM; ++n) {
        un += up[n] * nrm[n];
    }
    const amrex::Real scale = std::log(d / z0) / std::log(h / z0);
    for (int n = 0; n < AMREX_SPACEDIM; ++n) {
        target[n] = scale * (up[n] - (un * nrm[n]));
    }
}

/* Log-law coefficient of the wall acceleration coef * u_t, with
 * coef = -(kappa / ln(h / z0))^2 |u_t|. The friction velocity is
 * u_tau = kappa |u_t| / ln(h / z0), so the wall stress over density is
 * u_tau^2 and the acceleration opposes u_t with magnitude u_tau^2.
 */
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real log_law_coef(
    const amrex::Real umag,
    const amrex::Real kappa,
    const amrex::Real h,
    const amrex::Real z0)
{
    const amrex::Real inv_log = kappa / std::log(h / z0);
    return -(inv_log * inv_log) * umag;
}

/* Lagrangian marker: position, associated volume (Uhlmann's Delta V), surface
 * area ds = dv / h_d of the patch crossed along direction d, unit
 * normal pointing into the fluid, log-law roughness length, and the lower
 * cell index of the crossing used to look up the roughness field.
 *
 * The velocity is imposed at the forcing point fpos, a distance dist along
 * the normal from pos (zero except for the order-1 log-law wall model).
 * eps is the weight of Pinelli et al. (2010, JCP 229): spreading with
 * eps * dv cancels a uniform velocity error at all markers in one pass.
 */
struct Marker
{
    amrex::Real pos[AMREX_SPACEDIM];
    amrex::Real fpos[AMREX_SPACEDIM];
    amrex::Real dist;
    amrex::Real dv;
    amrex::Real eps;
    amrex::Real ds;
    amrex::Real nrm[AMREX_SPACEDIM];
    amrex::Real z0;
    int iv[AMREX_SPACEDIM];
};

/* Weights for spreading the wall shear stress of marker mk: the kernel
 * weights of the stencil cells whose centers lie on the fluid side of the
 * surface, renormalized to sum to one. Solid-side cells are excluded because
 * the solid extension resets their velocity, which would cancel the part of
 * the stress spread there. Returns the first stencil cell per direction in
 * i0 and the weights in wt[c][b][a] (z, y, x order).
 */
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void fluid_side_weights(
    const KernelType ktype,
    const Marker& mk,
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& prob_lo,
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& dx,
    amrex::Real wt[stencil_width][stencil_width][stencil_width],
    int* i0)
{
    amrex::Real w[AMREX_SPACEDIM][stencil_width];
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        i0[d] = kernel_weights(ktype, mk.pos[d], prob_lo[d], dx[d], w[d]);
    }
    amrex::Real wsum = 0.0_rt;
    for (int c = 0; c < stencil_width; ++c) {
        for (int b = 0; b < stencil_width; ++b) {
            for (int a = 0; a < stencil_width; ++a) {
                const int off[AMREX_SPACEDIM] = {a, b, c};
                amrex::Real dist = 0.0_rt;
                for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                    const amrex::Real xc =
                        prob_lo[d] + ((i0[d] + off[d] + 0.5_rt) * dx[d]);
                    dist += (xc - mk.pos[d]) * mk.nrm[d];
                }
                const amrex::Real wc =
                    (dist > 0.0_rt) ? w[0][a] * w[1][b] * w[2][c] : 0.0_rt;
                wt[c][b][a] = wc;
                wsum += wc;
            }
        }
    }
    const amrex::Real scale = (wsum > 0.0_rt) ? 1.0_rt / wsum : 0.0_rt;
    for (int c = 0; c < stencil_width; ++c) {
        for (int b = 0; b < stencil_width; ++b) {
            for (int a = 0; a < stencil_width; ++a) {
                wt[c][b][a] *= scale;
            }
        }
    }
}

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

/* Minimum height of a reflection image point above the surface, as a fraction
 * of the normal grid spacing h_n. A shell cell whose center is closer to the
 * surface than this would otherwise be reflected onto itself, and the odd
 * reflection u -> -u of that cell is unstable.
 */
static constexpr amrex::Real min_image_height = 0.5_rt;

/* Solid shell cell and the image point of its center across the surface */
struct Reflection
{
    int iv[AMREX_SPACEDIM];
    amrex::Real pos[AMREX_SPACEDIM];
    // Unit normal of the surface at the shell cell, pointing into the fluid
    amrex::Real nrm[AMREX_SPACEDIM];
    // Shell cell depth over image point height (<= 1); the reflected
    // velocity varies linearly with the distance from the surface
    amrex::Real ratio;
};

/* Find solid cells of bx within band * h_n of the surface (the cells not in
 * interior_mask) and their image points x + (|phi| + d) n, with
 * n = grad(phi) / |grad(phi)| and d = max(|phi|, min_image_height * h_n).
 * d = |phi| gives the mirror point x - 2 phi n.
 * phi must be valid on bx grown by one cell.
 */
void find_reflections(
    const amrex::Box& bx,
    const amrex::Box& domain,
    const amrex::GpuArray<int, AMREX_SPACEDIM>& is_periodic,
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& prob_lo,
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& dx,
    const amrex::Array4<const amrex::Real>& phi,
    amrex::Real band,
    amrex::Vector<Reflection>& reflections);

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

    /* Mask of solid cells on level lev that keep the stair-step penalization */
    const amrex::iMultiFab& interior_mask(int lev);

    /* Add the immersed boundary force (acceleration units) to src_term.
     * The force is computed for all levels at the NPH call of the finest
     * level, once every level holds its other sources, and reused at the Old
     * call.
     */
    void
    operator()(int lev, FieldState fstate, amrex::MultiFab& src_term);

private:
    /* Geometry and force of one AMR level. Markers and solid shell cells are
     * owned by the finest level that covers them.
     */
    struct LevelData
    {
        bool built{false};
        amrex::BoxArray ba;
        amrex::DistributionMapping dm;
        // Grids of the next finer level when the markers were found
        amrex::BoxArray fine_ba;
        amrex::iMultiFab interior;
        amrex::MultiFab force;
        // Wall shear stress acceleration of the order-2 log-law model
        amrex::MultiFab wall;
        amrex::Vector<amrex::Gpu::DeviceVector<Marker>> markers;
        amrex::Vector<amrex::Gpu::DeviceVector<Reflection>> reflections;
        // Ghost cells of the preliminary velocity needed by the mirror points
        amrex::IntVect reflect_ng{0};
        // Ghost cells of the preliminary velocity needed by the wall probe
        amrex::IntVect probe_ng{0};
        // Ghost cells needed by the kernel stencil of the forcing points
        amrex::IntVect marker_ng{3};
    };

    void check_inputs() const;

    void ensure_geometry();

    void build_level(int lev, bool new_grids);

    void compute_signed_distance(int lev, amrex::MultiFab& phi) const;

    // Solve A eps = 1 for the marker weights of level lev, with
    // A_kl = sum_x delta(x - X_k) delta(x - X_l) dv_l h^3 at the forcing points
    void compute_marker_weights(int lev);

    void compute_force();

    // Print a warning when nu * dt * max(1/dx^2) exceeds m_diff_number_warn
    void check_diffusion_number() const;

    const CFDSim& m_sim;
    const SimTime& m_time;

    KernelType m_kernel{KernelType::Roma3};
    std::string m_geometry{"auto"};
    // 1: no solid extension; 2: reflection of the velocity into the shell
    int m_order{1};
    int m_iterations{2};
    int m_verbose{0};
    amrex::Real m_band{2.0_rt};
    SolidExtension m_extension{SolidExtension::None};
    WallModel m_wall{WallModel::None};
    // Height above the surface where the log law is evaluated [m]
    amrex::Real m_wall_height{0.0_rt};
    // Order-1 log-law model: distance of the forcing points from the
    // surface, in normal grid spacings
    amrex::Real m_forcing_offset{1.0_rt};
    // Uniform roughness length [m], used when there is no terrainz0 field
    amrex::Real m_z0{0.0_rt};
    // von Karman constant from ABL.kappa
    amrex::Real m_kappa{0.41_rt};
    // Diffusion number threshold for the warning; 0 disables the check
    amrex::Real m_diff_number_warn{0.0_rt};
    int m_diff_type{0};
    // Implicit fraction of the solver's diffusion step (1 implicit, 0.5 CN);
    // zero keeps the explicit preliminary velocity
    amrex::Real m_theta{0.0_rt};

    bool m_checked{false};
    int m_force_step{-1};
    amrex::Vector<LevelData> m_levels;
};

} // namespace kynema_sgf::pde::icns::uhlmann

#endif
