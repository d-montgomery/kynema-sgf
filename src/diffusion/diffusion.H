#ifndef DIFFUSION_H
#define DIFFUSION_H

#include "AMReX_MLMG.H"
#include "src/core/FieldRepo.H"

namespace diffusion {

amrex::Vector<amrex::Array<amrex::LinOpBCType, AMREX_SPACEDIM>>
get_diffuse_tensor_bc(
    kynema_sgf::Field& velocity, amrex::Orientation::Side side);

amrex::Array<amrex::LinOpBCType, AMREX_SPACEDIM>
get_diffuse_scalar_bc(kynema_sgf::Field& scalar, amrex::Orientation::Side side);

amrex::Array<amrex::MultiFab, AMREX_SPACEDIM> average_velocity_eta_to_faces(
    const amrex::Geometry& geom, amrex::MultiFab const& cc_eta);

void fixup_eta_on_domain_faces(
    const amrex::Geometry& geom,
    amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>& fc,
    amrex::MultiFab const& cc);

void viscosity_to_uniform_space(
    amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>& b,
    const kynema_sgf::FieldRepo& repo,
    int lev);

/** True when the ghost-point immersed-boundary implicit penalty applies
 *
 *  Requires the `ib_penalty` field and a `<field_name>_ib_target` field.
 */
bool has_ib_penalty(
    const kynema_sgf::FieldRepo& repo, const std::string& field_name);

/** A coefficients rho*(1 + P) for the immersed-boundary implicit penalty */
void ib_penalty_acoeffs(
    const kynema_sgf::FieldRepo& repo,
    int lev,
    const amrex::MultiFab& rho,
    amrex::MultiFab& acoef);

/** Add rho*P*target to the rhs of the implicit diffusion solve
 *
 *  The initial guess is also set to the target where P > 0 so that the
 *  large penalty does not inflate the initial residual.
 */
void ib_penalty_rhs(
    const kynema_sgf::FieldRepo& repo,
    const std::string& field_name,
    int lev,
    const amrex::MultiFab& rho,
    amrex::MultiFab& rhs,
    amrex::MultiFab& fld);

} // namespace diffusion

#endif /* DIFFUSION_H */
