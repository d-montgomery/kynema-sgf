#ifndef KOPONENIB_H
#define KOPONENIB_H

#include <cmath>
#include <memory>
#include <string>

#include "src/core/FieldRepo.H"
#include "AMReX_MLTensorOp.H"
#include "AMReX_Algorithm.H"
#include "AMReX_Array4.H"
#include "AMReX_REAL.H"

/* Koponen-style immersed boundary (``DragForcing.ib_method = koponen``).
 *
 * Fluid cells next to the solid (forcing cells) are assigned a target velocity
 * reconstructed along grid lines from the sub-cell wall position given by the
 * signed distance field ``terrain_levelset`` (fluid > 0, solid < 0). Solid
 * cells have a zero target. The targets are imposed implicitly through a
 * penalty term in the velocity diffusion solve.
 *
 * With ``DragForcing.ib_wall_model = log_law`` the components tangential to
 * each interpolation direction follow the log law, u ~ ln(d/z0), instead of
 * the linear no-slip profile. With ``rough_wall`` they follow Reichardt's
 * smooth-wall law shifted by a roughness function of z0+, which is valid from
 * the viscous sublayer to the log region and from smooth to fully rough walls.
 */
namespace kynema_sgf::ib {

using namespace amrex::literals;

inline constexpr const char* terrain_levelset_name = "terrain_levelset";

struct KoponenIBOptions
{
    bool enabled{false};
    amrex::Real penalty{1.0e6_rt};
    bool quadratic{false};
    amrex::Real min_fraction{0.0_rt};
    // Roughness length for the log-law wall model (0 means no wall model)
    amrex::Real wall_model_z0{0.0_rt};
    // Rough-wall law: roughness length, von Karman constant, dynamic viscosity
    bool rough_wall{false};
    amrex::Real rough_wall_z0{0.0_rt};
    amrex::Real kappa{0.41_rt};
    amrex::Real mu{0.0_rt};
};

/* Read and validate the ``DragForcing.ib_*`` input flags */
KoponenIBOptions read_koponen_ib_options();

/* Make the signed distance consistent with the blanking in valid cells and
 * fill interior/periodic ghost cells.
 */
void finalize_terrain_levelset(
    amrex::MultiFab& phi,
    const amrex::iMultiFab& blank,
    const amrex::Geometry& geom);

/* Overwrite the A coefficients of the velocity solver with rho*(1+P*chi),
 * set the initial guess to the target in forced cells, and return the
 * right-hand side rho*(u* + P*chi*u_target).
 */
std::unique_ptr<ScratchField> setup_penalized_system(
    const FieldRepo& repo,
    Field& velocity,
    const Field& density,
    amrex::MLTensorOp& solver,
    const KoponenIBOptions& opts);

struct KoponenStencil
{
    // Cell is solid or a forcing cell
    bool forced{false};
    // Number of interpolation directions (0 means zero target)
    int ndir{0};
    amrex::GpuArray<int, 3> dir{{0, 0, 0}};
    // Step from the forcing cell towards the solid neighbor
    amrex::GpuArray<int, 3> step{{0, 0, 0}};
    amrex::GpuArray<amrex::Real, 3> c1{{0.0_rt, 0.0_rt, 0.0_rt}};
    amrex::GpuArray<amrex::Real, 3> c2{{0.0_rt, 0.0_rt, 0.0_rt}};
    // Coefficients for the components tangential to the direction
    amrex::GpuArray<amrex::Real, 3> ct1{{0.0_rt, 0.0_rt, 0.0_rt}};
    amrex::GpuArray<amrex::Real, 3> ct2{{0.0_rt, 0.0_rt, 0.0_rt}};
    // Wall distance of the forcing cell along the direction
    amrex::GpuArray<amrex::Real, 3> dist{{0.0_rt, 0.0_rt, 0.0_rt}};
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE KoponenStencil koponen_stencil(
    amrex::Array4<amrex::Real const> const& phi,
    const int i,
    const int j,
    const int k,
    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& dx,
    const bool quadratic,
    const amrex::Real min_fraction,
    const amrex::Real wall_model_z0 = 0.0_rt)
{
    KoponenStencil st;
    const amrex::Real phi_f = phi(i, j, k);
    if (phi_f < 0.0_rt) {
        st.forced = true;
        return st;
    }

    const auto phi_at = [&](const int d, const int s) {
        return phi(
            i + ((d == 0) ? s : 0), j + ((d == 1) ? s : 0),
            k + ((d == 2) ? s : 0));
    };

    // Grid directions with a solid neighbor; keep only those most aligned
    // with the wall normal
    amrex::GpuArray<amrex::Real, 3> grad{{0.0_rt, 0.0_rt, 0.0_rt}};
    amrex::Real gmax = 0.0_rt;
    bool has_solid_neighbor = false;
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        grad[d] =
            std::abs(phi_at(d, 1) - phi_at(d, -1)) / (2.0_rt * dx[d]);
        if ((phi_at(d, -1) < 0.0_rt) || (phi_at(d, 1) < 0.0_rt)) {
            has_solid_neighbor = true;
            gmax = amrex::max(gmax, grad[d]);
        }
    }
    if (!has_solid_neighbor) {
        return st;
    }
    st.forced = true;

    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        if (grad[d] < (1.0_rt - 1.0e-6_rt) * gmax) {
            continue;
        }
        for (int s = -1; s <= 1; s += 2) {
            const amrex::Real phi_s = phi_at(d, s);
            if (phi_s >= 0.0_rt) {
                continue;
            }
            const amrex::Real theta = amrex::Clamp(
                phi_f / (phi_f - phi_s), 0.0_rt, 1.0_rt);
            // Thin gap or wall too close: impose zero velocity
            if ((phi_at(d, -s) < 0.0_rt) || (theta < min_fraction)) {
                st.ndir = 0;
                return st;
            }
            amrex::Real c1 = theta / (theta + 1.0_rt);
            amrex::Real c2 = 0.0_rt;
            if (quadratic && (phi_at(d, -2 * s) >= 0.0_rt)) {
                c1 = 2.0_rt * theta / (theta + 1.0_rt);
                c2 = -theta / (theta + 2.0_rt);
            }
            amrex::Real ct1 = c1;
            amrex::Real ct2 = c2;
            if (wall_model_z0 > 0.0_rt) {
                // Log law through F2: u_F = u_F2 ln(d_F/z0) / ln(d_F2/z0)
                const amrex::Real d_f = theta * dx[d];
                ct1 = (d_f > wall_model_z0)
                          ? std::log(d_f / wall_model_z0) /
                                std::log((d_f + dx[d]) / wall_model_z0)
                          : 0.0_rt;
                ct2 = 0.0_rt;
            }
            st.dir[st.ndir] = d;
            st.step[st.ndir] = s;
            st.c1[st.ndir] = c1;
            st.c2[st.ndir] = c2;
            st.ct1[st.ndir] = ct1;
            st.ct2[st.ndir] = ct2;
            st.dist[st.ndir] = theta * dx[d];
            ++st.ndir;
        }
    }
    return st;
}

/* Target velocity component for a forced cell (zero wall velocity) */
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real koponen_target(
    const KoponenStencil& st,
    amrex::Array4<amrex::Real const> const& vel,
    const int i,
    const int j,
    const int k,
    const int n)
{
    if (st.ndir == 0) {
        return 0.0_rt;
    }
    amrex::Real target = 0.0_rt;
    for (int m = 0; m < st.ndir; ++m) {
        const int d = st.dir[m];
        const int s = st.step[m];
        const int di = (d == 0) ? -s : 0;
        const int dj = (d == 1) ? -s : 0;
        const int dk = (d == 2) ? -s : 0;
        const amrex::Real c1 = (n == d) ? st.c1[m] : st.ct1[m];
        const amrex::Real c2 = (n == d) ? st.c2[m] : st.ct2[m];
        target += c1 * vel(i + di, j + dj, k + dk, n);
        if (c2 != 0.0_rt) {
            target += c2 * vel(i + (2 * di), j + (2 * dj), k + (2 * dk), n);
        }
    }
    return target / static_cast<amrex::Real>(st.ndir);
}

/* Rough-wall law u+(y+, z0+): Reichardt's smooth-wall law minus the roughness
 * function dU+ = ln(1 + z0+/z0s+)/kappa (Colebrook-type). z0s+ is the
 * equivalent z0+ of the smooth law, so for z0+ >> z0s+ the log region is
 * exactly u+ = ln(y/z0)/kappa. Values below zero (inside the roughness layer)
 * are clipped.
 */
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real rough_wall_uplus(
    const amrex::Real yplus, const amrex::Real z0plus, const amrex::Real kappa)
{
    constexpr amrex::Real c_r = 7.8_rt;
    const amrex::Real u_smooth =
        std::log(1.0_rt + (kappa * yplus)) / kappa +
        c_r * (1.0_rt - std::exp(-yplus / 11.0_rt) -
               (yplus / 11.0_rt) * std::exp(-yplus / 3.0_rt));
    const amrex::Real z0s = std::exp(-kappa * c_r) / kappa;
    const amrex::Real du = std::log(1.0_rt + (z0plus / z0s)) / kappa;
    return amrex::max(u_smooth - du, 0.0_rt);
}

/* Ratio u(d_f)/u(d_2) of the rough-wall law, with the friction velocity
 * solved from the tangential speed at d_2. The laminar limit is d_f/d_2.
 */
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real rough_wall_ratio(
    const amrex::Real d_f,
    const amrex::Real d_2,
    const amrex::Real speed,
    const amrex::Real nu,
    const amrex::Real z0,
    const amrex::Real kappa)
{
    if (speed <= 0.0_rt) {
        return d_f / d_2;
    }
    const auto resid = [=](const amrex::Real utau) {
        return utau * rough_wall_uplus(d_2 * utau / nu, z0 * utau / nu,
                                       kappa) -
               speed;
    };
    // Bracket the root starting from the viscous-sublayer estimate
    amrex::Real lo = 0.0_rt;
    amrex::Real hi = std::sqrt(nu * speed / d_2);
    for (int it = 0; (it < 64) && (resid(hi) < 0.0_rt); ++it) {
        lo = hi;
        hi *= 2.0_rt;
    }
    if (resid(hi) < 0.0_rt) {
        // d_2 is inside the roughness layer
        return 0.0_rt;
    }
    for (int it = 0; it < 40; ++it) {
        const amrex::Real mid = 0.5_rt * (lo + hi);
        if (resid(mid) < 0.0_rt) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    const amrex::Real utau = 0.5_rt * (lo + hi);
    return utau * rough_wall_uplus(d_f * utau / nu, z0 * utau / nu, kappa) /
           speed;
}

/* Replace the tangential coefficients of a forcing cell with the rough-wall
 * law ratio, using the tangential speed at the interpolation point F2.
 */
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void apply_rough_wall_law(
    KoponenStencil& st,
    amrex::Array4<amrex::Real const> const& vel,
    const int i,
    const int j,
    const int k,
    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& dx,
    const amrex::Real nu,
    const amrex::Real z0,
    const amrex::Real kappa)
{
    for (int m = 0; m < st.ndir; ++m) {
        const int d = st.dir[m];
        const int s = st.step[m];
        const int i2 = i - ((d == 0) ? s : 0);
        const int j2 = j - ((d == 1) ? s : 0);
        const int k2 = k - ((d == 2) ? s : 0);
        amrex::Real speed2 = 0.0_rt;
        for (int n = 0; n < AMREX_SPACEDIM; ++n) {
            if (n != d) {
                speed2 += vel(i2, j2, k2, n) * vel(i2, j2, k2, n);
            }
        }
        st.ct1[m] = rough_wall_ratio(
            st.dist[m], st.dist[m] + dx[d], std::sqrt(speed2), nu, z0, kappa);
        st.ct2[m] = 0.0_rt;
    }
}

} // namespace kynema_sgf::ib

#endif
