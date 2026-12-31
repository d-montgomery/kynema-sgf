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

/* None imposes the full no-slip velocity at the markers. LogLaw imposes only
 * the no-penetration condition at the markers, applies the log-law wall stress
 * (log_law_stress) as a force spread into the fluid, and forces the solid
 * cells next to the surface (MirrorCell) to the tangential velocity at their
 * mirror image, so the resolved stress across the surface vanishes.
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

/* Log-law wall stress (kinematic, tau_w / rho) on the fluid given the
 * velocity up probed at height h above the surface:
 * tau = -u_tau^2 u_t / |u_t| with u_tau = kappa |u_t| / ln(h / z0), where u_t
 * is the tangential part of up.
 */
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void log_law_stress(
    const amrex::Real* up,
    const amrex::Real* nrm,
    const amrex::Real h,
    const amrex::Real z0,
    const amrex::Real kappa,
    amrex::Real* tau)
{
    amrex::Real un = 0.0_rt;
    for (int n = 0; n < AMREX_SPACEDIM; ++n) {
        un += up[n] * nrm[n];
    }
    amrex::Real ut[AMREX_SPACEDIM];
    amrex::Real ut2 = 0.0_rt;
    for (int n = 0; n < AMREX_SPACEDIM; ++n) {
        ut[n] = up[n] - (un * nrm[n]);
        ut2 += ut[n] * ut[n];
    }
    // -u_tau^2 u_t / |u_t| = -(kappa / ln(h / z0))^2 |u_t| u_t
    const amrex::Real cl = kappa / std::log(h / z0);
    const amrex::Real coef = -cl * cl * std::sqrt(ut2);
    for (int n = 0; n < AMREX_SPACEDIM; ++n) {
        tau[n] = coef * ut[n];
    }
}

/* Lagrangian marker: position, associated volume (Uhlmann's Delta V) and
 * surface area, unit normal pointing into the fluid, log-law roughness
 * length, and the lower cell index of the crossing used to look up the
 * roughness field.
 *
 * The velocity is imposed at pos. The log-law wall stress is spread at fpos,
 * a distance dist along the normal from pos (fpos = pos without wall model).
 * eps is the weight of Pinelli et al. (2010, JCP 229): spreading with
 * eps * dv cancels a uniform velocity error at all markers in one pass.
 */
struct Marker
{
    amrex::Real pos[AMREX_SPACEDIM];
    amrex::Real fpos[AMREX_SPACEDIM];
    amrex::Real dist;
    amrex::Real dv;
    amrex::Real da;
    amrex::Real eps;
    amrex::Real nrm[AMREX_SPACEDIM];
    amrex::Real z0;
    int iv[AMREX_SPACEDIM];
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

/* Solid cell next to the surface forced by the log-law wall model: its
 * tangential velocity is set to that at the mirror image img (even
 * reflection) and its normal velocity to nfac times that at the image (odd
 * reflection, linear in the distance to the surface), so the reflected field
 * stays divergence free and has no normal velocity at the surface. The image
 * velocity is interpolated from the fluid cells only: w holds the trilinear
 * weights of the 2x2x2 stencil with lower corner lo (a + 2 b + 4 c ordering),
 * with the solid corners dropped and the rest renormalized to sum to one.
 * Cells without a usable image (valid = 0, e.g., in thin plates) are set to
 * zero velocity.
 */
struct MirrorCell
{
    int iv[AMREX_SPACEDIM];
    amrex::Real img[AMREX_SPACEDIM];
    amrex::Real nrm[AMREX_SPACEDIM];
    amrex::Real nfac;
    int lo[AMREX_SPACEDIM];
    amrex::Real w[8];
    int valid;
};

/* Smallest fraction of the trilinear weight on fluid cells for a mirror
 * image to be accepted
 */
inline constexpr amrex::Real mirror_min_fluid_weight = 0.25;

/* Find the solid cells of the valid box bx within band * h_n of the surface
 * (the cells not marked by interior_mask). The image of a cell at x is
 * x_s + d n, with x_s = x - phi n the foot on the surface and
 * d = max(-phi, 0.5 h_n), pushed out in steps of 0.5 h_n while less than
 * mirror_min_fluid_weight of its trilinear weight lies on fluid cells
 * (phi > 0), and nfac = phi / d. Only the sign of phi is used around the
 * image, so phi need not be a distance away from the surface. phi must be
 * valid wherever an image stencil reaches; images whose stencil leaves phi or
 * the domain are rejected.
 */
void find_mirror_cells(
    const amrex::Box& bx,
    const amrex::Box& domain,
    const amrex::GpuArray<int, AMREX_SPACEDIM>& is_periodic,
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& prob_lo,
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& dx,
    const amrex::Array4<const amrex::Real>& phi,
    amrex::Real band,
    amrex::Vector<MirrorCell>& cells);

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
    /* Geometry and force of one AMR level. Markers are owned by the finest
     * level that covers them.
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
        amrex::Vector<amrex::Gpu::DeviceVector<Marker>> markers;
        // Log-law wall model: solid cells next to the surface, and the fluid
        // cells (phi > 0) that receive the wall stress
        amrex::Vector<amrex::Gpu::DeviceVector<MirrorCell>> mirrors;
        amrex::iMultiFab fluid;
        // Ghost cells of the preliminary velocity needed by the wall and
        // mirror probes
        amrex::IntVect probe_ng{0};
        // Ghost cells needed by the kernel stencils of the markers and the
        // wall stress points
        amrex::IntVect marker_ng{3};
    };

    void check_inputs() const;

    void ensure_geometry();

    void build_level(int lev, bool new_grids);

    void compute_signed_distance(int lev, amrex::MultiFab& phi) const;

    // Solve A eps = 1 for the marker weights of level lev, with
    // A_kl = sum_x delta(x - X_k) delta(x - X_l) dv_l h^3 at the markers
    void compute_marker_weights(int lev);

    void compute_force();

    const CFDSim& m_sim;
    const SimTime& m_time;

    KernelType m_kernel{KernelType::Roma3};
    std::string m_geometry{"auto"};
    // Order of the boundary treatment; only 1 is implemented
    int m_order{1};
    int m_iterations{2};
    int m_verbose{0};
    amrex::Real m_band{2.0_rt};
    WallModel m_wall{WallModel::None};
    // Height above the surface where the log law is evaluated [m]
    amrex::Real m_wall_height{0.0_rt};
    // Log-law model: distance from the surface where the wall stress is
    // spread, in normal grid spacings. At 0 the kernel is centered on the
    // surface and its solid half is dropped, so on a grid-aligned wall the
    // whole stress goes into the first fluid cell.
    amrex::Real m_forcing_offset{0.0_rt};
    amrex::Real m_kappa{0.41_rt};
    // Log-law model: fraction of the mirror cell velocity correction applied
    // each step. Below one the pressure gradient still acts on the mirror
    // cells, so the solid pressure cannot wind up.
    amrex::Real m_mirror_relax{1.0_rt};
    // Log-law model: the mirror cells take the mirrored velocity minus
    // dt gp / rho, so after the projection they hold the mirrored velocity
    // minus the new pressure gradient and the solid pressure cannot wind up
    bool m_mirror_pressure_free{false};
    // Uniform roughness length [m], used when there is no terrainz0 field
    amrex::Real m_z0{0.0_rt};

    bool m_checked{false};
    amrex::Vector<LevelData> m_levels;
};

} // namespace kynema_sgf::pde::icns::uhlmann

#endif
