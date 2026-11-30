#ifndef IMPLICITIBFORCING_H
#define IMPLICITIBFORCING_H

#include <string>

#include "AMReX_Array.H"
#include "AMReX_MultiFab.H"
#include "AMReX_REAL.H"

using namespace amrex::literals;

namespace kynema_sgf {
class FieldRepo;
}

namespace kynema_sgf::pde {

/** Implicit immersed boundary forcing for terrain/channel blanking
 *
 *  Replaces the explicit blanked-cell relaxation of DragForcing (velocity)
 *  and DragTempForcing (temperature) with a penalization inside the implicit
 *  diffusion solve:
 *
 *      a (1 + K chi) u - beta div(b grad u) = rhs + a K chi u_target
 *
 *  with K = 1/epsilon and chi = terrain_blank. Optionally, the face diffusion
 *  coefficients between fluid and solid cells are scaled with the wall
 *  fraction theta = phi_f / (phi_f - phi_s) computed from the
 *  `terrain_levelset` field, which moves the wall from the solid cell center
 *  to its actual location.
 *
 *  The class is inactive (all methods are no-ops) unless enabled by the input
 *  flags `DragForcing.terrain_implicit_forcing` (velocity) or
 *  `DragTempForcing.terrain_implicit_forcing` (temperature).
 */
class ImplicitIBForcing
{
public:
    ImplicitIBForcing(
        const FieldRepo& repo,
        const std::string& field_name,
        bool mesh_mapping = false);

    //! True if any input requests the wall-fraction (level set) treatment
    static bool levelset_requested();

    [[nodiscard]] bool active() const { return m_implicit; }

    [[nodiscard]] bool wall_fraction() const { return m_wall_fraction; }

    //! Return a copy of acoef multiplied by (1 + K chi)
    [[nodiscard]] amrex::MultiFab
    penalized_acoeffs(int lev, const amrex::MultiFab& acoef) const;

    //! Scale face coefficients between fluid and solid cells
    void modify_bcoeffs(
        int lev, amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>& bcoef) const;

    //! Add penalization target to rhs and set the initial guess in solid cells
    void modify_solution_and_rhs(
        int lev,
        const amrex::MultiFab& density,
        amrex::MultiFab& soln,
        amrex::MultiFab& rhs) const;

private:
    void check_fields() const;

    const FieldRepo& m_repo;

    bool m_implicit{false};
    bool m_wall_fraction{false};
    bool m_adiabatic{false};
    amrex::Real m_epsilon{1.0e-8_rt};
    amrex::Real m_min_wall_fraction{0.1_rt};
    amrex::Real m_target{0.0_rt};
};

} // namespace kynema_sgf::pde

#endif
