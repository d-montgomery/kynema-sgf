#ifndef KOPONENIB_H
#define KOPONENIB_H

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
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE KoponenStencil koponen_stencil(
    amrex::Array4<amrex::Real const> const& phi,
    const int i,
    const int j,
    const int k,
    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& dx,
    const bool quadratic,
    const amrex::Real min_fraction)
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
            st.dir[st.ndir] = d;
            st.step[st.ndir] = s;
            st.c1[st.ndir] = c1;
            st.c2[st.ndir] = c2;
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
        target += st.c1[m] * vel(i + di, j + dj, k + dk, n);
        if (st.c2[m] != 0.0_rt) {
            target += st.c2[m] *
                      vel(i + (2 * di), j + (2 * dj), k + (2 * dk), n);
        }
    }
    return target / static_cast<amrex::Real>(st.ndir);
}

} // namespace kynema_sgf::ib

#endif
