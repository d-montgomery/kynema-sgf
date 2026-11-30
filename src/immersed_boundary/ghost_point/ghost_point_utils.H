#ifndef GHOST_POINT_UTILS_H
#define GHOST_POINT_UTILS_H

#include <cmath>

#include "AMReX_Array4.H"
#include "AMReX_Gpu.H"
#include "AMReX_REAL.H"

/** \file ghost_point_utils.H
 *
 *  Device-callable kernels for the sharp-interface ghost-point immersed
 *  boundary method (Patel, Sotiropoulos et al.). These are free functions so
 *  that they can be unit tested independently of the solver.
 *
 *  Sign convention: the signed distance phi is positive in the fluid and
 *  negative in the solid. Normals point from the solid into the fluid.
 */

namespace kynema_sgf::ib::ghost_point {

using namespace amrex::literals;

//! Cell classification stored in the ib_cell_type field
enum CellType : int {
    fluid = 0,       ///< Regular fluid cell
    stress_band = 1, ///< Fluid cell near the wall (wall-model stress band)
    ghost = 2,       ///< Solid cell whose value is reconstructed
    solid = 3        ///< Deep solid cell (extension only)
};

/** Signed distance to an isosceles trapezoid cross-section
 *
 *  The trapezoid is centred at the origin and has width `bottom` at
 *  v = -height/2 and width `top` at v = +height/2. The return value is
 *  positive inside and negative outside.
 */
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real trapezoid_sdf(
    const amrex::Real top,
    const amrex::Real bottom,
    const amrex::Real height,
    const amrex::Real hcoord,
    const amrex::Real vcoord) noexcept
{
    const amrex::Real r1 = 0.5_rt * bottom;
    const amrex::Real r2 = 0.5_rt * top;
    const amrex::Real he = 0.5_rt * height;
    const amrex::Real px = std::abs(hcoord);
    const amrex::Real py = vcoord;

    const amrex::Real k1x = r2;
    const amrex::Real k1y = he;
    const amrex::Real k2x = r2 - r1;
    const amrex::Real k2y = 2.0_rt * he;

    const amrex::Real rr = (py < 0.0_rt) ? r1 : r2;
    const amrex::Real cax = px - amrex::min(px, rr);
    const amrex::Real cay = std::abs(py) - he;

    const amrex::Real k2sq = (k2x * k2x) + (k2y * k2y);
    amrex::Real tt =
        (((k1x - px) * k2x) + ((k1y - py) * k2y)) / amrex::max(k2sq, 1e-30_rt);
    tt = amrex::max(0.0_rt, amrex::min(1.0_rt, tt));
    const amrex::Real cbx = px - k1x + (k2x * tt);
    const amrex::Real cby = py - k1y + (k2y * tt);

    const amrex::Real s = ((cbx < 0.0_rt) && (cay < 0.0_rt)) ? -1.0_rt : 1.0_rt;
    const amrex::Real d2 = amrex::min(
        (cax * cax) + (cay * cay), (cbx * cbx) + (cby * cby));
    // Quilez convention is negative inside; flip to positive in the fluid
    return -s * std::sqrt(d2);
}

/** Approximate signed distance to an ellipse cross-section
 *
 *  `ax_horz` and `ax_vert` are the full horizontal and vertical axes (the
 *  same convention as the ChannelBuilder inputs). The approximation is exact
 *  for circles and first-order accurate in the distance from the boundary
 *  otherwise. Positive inside, negative outside.
 */
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real ellipse_sdf(
    const amrex::Real ax_horz,
    const amrex::Real ax_vert,
    const amrex::Real hcoord,
    const amrex::Real vcoord) noexcept
{
    const amrex::Real a = 0.5_rt * ax_horz;
    const amrex::Real b = 0.5_rt * ax_vert;
    const amrex::Real k0 =
        std::sqrt(((hcoord / a) * (hcoord / a)) + ((vcoord / b) * (vcoord / b)));
    const amrex::Real k1 = std::sqrt(
        ((hcoord / (a * a)) * (hcoord / (a * a))) +
        ((vcoord / (b * b)) * (vcoord / (b * b))));
    if (k1 < 1e-30_rt) {
        return amrex::min(a, b);
    }
    return -k0 * (k0 - 1.0_rt) / k1;
}

/** Classify a cell from its signed distance
 *
 *  \param phi signed distance at the cell centre
 *  \param delta reference grid spacing
 *  \param n_ghost_layers solid thickness (in units of delta) reconstructed
 *  \param band_width stress-band thickness (in units of delta); <= 0 disables
 */
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE int classify(
    const amrex::Real phi,
    const amrex::Real delta,
    const amrex::Real n_ghost_layers,
    const amrex::Real band_width) noexcept
{
    if (phi >= 0.0_rt) {
        return (band_width > 0.0_rt && phi <= band_width * delta)
                   ? CellType::stress_band
                   : CellType::fluid;
    }
    return (phi >= -n_ghost_layers * delta) ? CellType::ghost
                                            : CellType::solid;
}

/** Trilinear interpolation of a cell-centred field using fluid cells only
 *
 *  Corners with phi < 0 are dropped and the remaining weights are
 *  renormalised. Returns false when no usable corner is found (out of the
 *  array bounds or all corners in the solid).
 */
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE bool interpolate_fluid(
    const amrex::Real x,
    const amrex::Real y,
    const amrex::Real z,
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& problo,
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& dx,
    const amrex::Array4<amrex::Real const>& fld,
    const amrex::Array4<amrex::Real const>& phi,
    const int ncomp,
    amrex::Real* out) noexcept
{
    const amrex::Real xi = ((x - problo[0]) / dx[0]) - 0.5_rt;
    const amrex::Real yi = ((y - problo[1]) / dx[1]) - 0.5_rt;
    const amrex::Real zi = ((z - problo[2]) / dx[2]) - 0.5_rt;
    const int i0 = static_cast<int>(std::floor(xi));
    const int j0 = static_cast<int>(std::floor(yi));
    const int k0 = static_cast<int>(std::floor(zi));
    const amrex::Real wx = xi - static_cast<amrex::Real>(i0);
    const amrex::Real wy = yi - static_cast<amrex::Real>(j0);
    const amrex::Real wz = zi - static_cast<amrex::Real>(k0);

    for (int n = 0; n < ncomp; ++n) {
        out[n] = 0.0_rt;
    }
    amrex::Real wsum = 0.0_rt;
    for (int kk = 0; kk < 2; ++kk) {
        for (int jj = 0; jj < 2; ++jj) {
            for (int ii = 0; ii < 2; ++ii) {
                const int ic = i0 + ii;
                const int jc = j0 + jj;
                const int kc = k0 + kk;
                if (!fld.contains(ic, jc, kc) || !phi.contains(ic, jc, kc)) {
                    continue;
                }
                if (phi(ic, jc, kc) < 0.0_rt) {
                    continue;
                }
                const amrex::Real w = ((ii == 0) ? (1.0_rt - wx) : wx) *
                                      ((jj == 0) ? (1.0_rt - wy) : wy) *
                                      ((kk == 0) ? (1.0_rt - wz) : wz);
                if (w <= 0.0_rt) {
                    continue;
                }
                wsum += w;
                for (int n = 0; n < ncomp; ++n) {
                    out[n] += w * fld(ic, jc, kc, n);
                }
            }
        }
    }
    if (wsum < 1.0e-8_rt) {
        for (int n = 0; n < ncomp; ++n) {
            out[n] = 0.0_rt;
        }
        return false;
    }
    for (int n = 0; n < ncomp; ++n) {
        out[n] /= wsum;
    }
    return true;
}

/** No-slip ghost value by linear extrapolation through the wall
 *
 *  \param u_ip velocity at the image point (distance d1 from the wall)
 *  \param d1 image point distance from the wall (> 0)
 *  \param d2 ghost cell distance from the wall (>= 0)
 */
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void ghost_value_no_slip(
    const amrex::Real* u_ip,
    const amrex::Real d1,
    const amrex::Real d2,
    amrex::Real* u_g) noexcept
{
    const amrex::Real r = d2 / d1;
    for (int n = 0; n < AMREX_SPACEDIM; ++n) {
        u_g[n] = -r * u_ip[n];
    }
}

/** Log-law wall-model ghost value (Patel eq. 6 style)
 *
 *  The wall-normal component is extrapolated to zero at the wall. The
 *  tangential component is chosen so that the linear reconstruction between
 *  the ghost and image points reproduces the log-law gradient
 *  du/dn = u_star / (kappa d1), with u_star = kappa |u_t| / ln(d1/z0) at the
 *  image point. Falls back to no-slip if d1 is too close to z0.
 */
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void ghost_value_log_law(
    const amrex::Real* u_ip,
    const amrex::Real* nrm,
    const amrex::Real d1,
    const amrex::Real d2,
    const amrex::Real z0,
    amrex::Real* u_g) noexcept
{
    const amrex::Real r = d2 / d1;
    const amrex::Real log_term = std::log(d1 / z0);
    if (log_term <= 1.0_rt) {
        ghost_value_no_slip(u_ip, d1, d2, u_g);
        return;
    }
    amrex::Real un = 0.0_rt;
    for (int n = 0; n < AMREX_SPACEDIM; ++n) {
        un += u_ip[n] * nrm[n];
    }
    const amrex::Real tfac = 1.0_rt - ((1.0_rt + r) / log_term);
    for (int n = 0; n < AMREX_SPACEDIM; ++n) {
        const amrex::Real ut = u_ip[n] - (un * nrm[n]);
        u_g[n] = (-r * un * nrm[n]) + (tfac * ut);
    }
}

/** Log-law wall stress tensor at a stress point
 *
 *  Returns the six independent components (xx, xy, xz, yy, yz, zz) of the
 *  kinematic stress R = -u*^2 (t n^T + n t^T), where t is the unit tangential
 *  direction of u_sip and u* = kappa |u_t| / ln(d/z0). The momentum source is
 *  then -div(R), which decelerates the near-wall flow with a net wall drag of
 *  u*^2 per unit area.
 */
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void log_law_stress(
    const amrex::Real* u_sip,
    const amrex::Real* nrm,
    const amrex::Real d,
    const amrex::Real z0,
    const amrex::Real kappa,
    amrex::Real* rij) noexcept
{
    for (int n = 0; n < 6; ++n) {
        rij[n] = 0.0_rt;
    }
    const amrex::Real log_term = std::log(d / z0);
    if (log_term <= 0.0_rt) {
        return;
    }
    amrex::Real un = 0.0_rt;
    for (int n = 0; n < AMREX_SPACEDIM; ++n) {
        un += u_sip[n] * nrm[n];
    }
    amrex::Real ut[AMREX_SPACEDIM];
    amrex::Real utmag = 0.0_rt;
    for (int n = 0; n < AMREX_SPACEDIM; ++n) {
        ut[n] = u_sip[n] - (un * nrm[n]);
        utmag += ut[n] * ut[n];
    }
    utmag = std::sqrt(utmag);
    if (utmag < 1.0e-12_rt) {
        return;
    }
    const amrex::Real ustar = kappa * utmag / log_term;
    const amrex::Real u2 = ustar * ustar;
    amrex::Real t[AMREX_SPACEDIM];
    for (int n = 0; n < AMREX_SPACEDIM; ++n) {
        t[n] = ut[n] / utmag;
    }
    rij[0] = -u2 * 2.0_rt * t[0] * nrm[0];
    rij[1] = -u2 * ((t[0] * nrm[1]) + (nrm[0] * t[1]));
    rij[2] = -u2 * ((t[0] * nrm[2]) + (nrm[0] * t[2]));
    rij[3] = -u2 * 2.0_rt * t[1] * nrm[1];
    rij[4] = -u2 * ((t[1] * nrm[2]) + (nrm[1] * t[2]));
    rij[5] = -u2 * 2.0_rt * t[2] * nrm[2];
}

//! Index of component (i, j) in the packed symmetric stress array
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE int sym_index(
    const int i, const int j) noexcept
{
    const int a = amrex::min(i, j);
    const int b = amrex::max(i, j);
    // (0,0)=0 (0,1)=1 (0,2)=2 (1,1)=3 (1,2)=4 (2,2)=5
    return (a == 0) ? b : ((a == 1) ? (2 + b) : 5);
}

} // namespace kynema_sgf::ib::ghost_point

#endif
