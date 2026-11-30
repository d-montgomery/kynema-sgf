#include "src/equation_systems/ImplicitIBForcing.H"
#include "src/core/FieldRepo.H"

#include "AMReX_iMultiFab.H"
#include "AMReX_ParmParse.H"

namespace kynema_sgf::pde {

ImplicitIBForcing::ImplicitIBForcing(
    const FieldRepo& repo, const std::string& field_name, bool mesh_mapping)
    : m_repo(repo)
{
    std::string prefix;
    if (field_name == "velocity") {
        prefix = "DragForcing";
    } else if (field_name == "temperature") {
        prefix = "DragTempForcing";
        // Nonzero target: a moderate penalty keeps the rhs norm (and thus the
        // MLMG relative tolerance) reasonable
        m_epsilon = 1.0e-6_rt;
    } else {
        return;
    }

    amrex::ParmParse pp(prefix);
    pp.query("terrain_implicit_forcing", m_implicit);
    pp.query("terrain_wall_fraction", m_wall_fraction);
    pp.query("terrain_implicit_epsilon", m_epsilon);
    pp.query("terrain_min_wall_fraction", m_min_wall_fraction);
    if (field_name == "temperature") {
        m_target = 300.0_rt;
        pp.query("soil_temperature", m_target);
        std::string wall_bc{"dirichlet"};
        pp.query("terrain_wall_bc", wall_bc);
        wall_bc = amrex::toLower(wall_bc);
        if (wall_bc == "adiabatic") {
            m_adiabatic = true;
        } else if (wall_bc != "dirichlet") {
            amrex::Abort(
                "ImplicitIBForcing: " + prefix +
                ".terrain_wall_bc must be dirichlet or adiabatic");
        }
    }

    if (!m_implicit) {
        if (m_wall_fraction) {
            amrex::Abort(
                "ImplicitIBForcing: " + prefix +
                ".terrain_wall_fraction requires " + prefix +
                ".terrain_implicit_forcing = true");
        }
        return;
    }

    int diffusion_type = 1;
    amrex::ParmParse("incflo").query("diffusion_type", diffusion_type);
    if (diffusion_type == 0) {
        amrex::Abort(
            "ImplicitIBForcing: " + prefix +
            ".terrain_implicit_forcing requires incflo.diffusion_type = 1 or "
            "2");
    }
    if (mesh_mapping) {
        amrex::Abort(
            "ImplicitIBForcing: " + prefix +
            ".terrain_implicit_forcing is not supported with mesh mapping");
    }
    if ((m_epsilon <= 0.0_rt) || (m_min_wall_fraction <= 0.0_rt) ||
        (m_min_wall_fraction > 1.0_rt)) {
        amrex::Abort(
            "ImplicitIBForcing: " + prefix +
            ".terrain_implicit_epsilon must be > 0 and "
            "terrain_min_wall_fraction must be in (0, 1]");
    }
    if (m_wall_fraction && (field_name == "velocity")) {
        bool use_tensor_op = true;
        amrex::ParmParse("velocity_diffusion")
            .query("use_tensor_operator", use_tensor_op);
        if (use_tensor_op) {
            amrex::Print()
                << "WARNING: DragForcing.terrain_wall_fraction with the tensor "
                   "diffusion operator also scales the cross terms; "
                   "velocity_diffusion.use_tensor_operator = false is "
                   "recommended\n";
        }
    }
}

bool ImplicitIBForcing::levelset_requested()
{
    bool requested = false;
    for (const auto* prefix : {"DragForcing", "DragTempForcing"}) {
        bool wall_fraction = false;
        amrex::ParmParse(prefix).query("terrain_wall_fraction", wall_fraction);
        requested = requested || wall_fraction;
    }
    return requested;
}

void ImplicitIBForcing::check_fields() const
{
    if (!m_repo.int_field_exists("terrain_blank")) {
        amrex::Abort(
            "ImplicitIBForcing: terrain_implicit_forcing requires the "
            "terrain_blank field (TerrainDrag or ChannelBuilder physics)");
    }
    if (m_wall_fraction && !m_repo.field_exists("terrain_levelset")) {
        amrex::Abort(
            "ImplicitIBForcing: terrain_wall_fraction requires the "
            "terrain_levelset field (TerrainDrag or ChannelBuilder physics)");
    }
}

amrex::MultiFab ImplicitIBForcing::penalized_acoeffs(
    const int lev, const amrex::MultiFab& acoef) const
{
    check_fields();
    amrex::MultiFab acoef_ib(
        acoef.boxArray(), acoef.DistributionMap(), 1, 0, amrex::MFInfo(),
        acoef.Factory());
    const auto& blank_arrs =
        m_repo.get_int_field("terrain_blank")(lev).const_arrays();
    const auto& a_arrs = acoef.const_arrays();
    const auto& aib_arrs = acoef_ib.arrays();
    const amrex::Real penalty = 1.0_rt / m_epsilon;
    amrex::ParallelFor(
        acoef_ib, [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) {
            aib_arrs[nbx](i, j, k) =
                a_arrs[nbx](i, j, k) *
                (1.0_rt + (penalty * static_cast<amrex::Real>(
                                         blank_arrs[nbx](i, j, k) != 0)));
        });
    amrex::Gpu::streamSynchronize();
    return acoef_ib;
}

void ImplicitIBForcing::modify_bcoeffs(
    const int lev, amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>& bcoef) const
{
    if (!m_wall_fraction) {
        return;
    }
    check_fields();

    const auto& geom = m_repo.mesh().Geom(lev);
    const auto& domain = geom.Domain();
    const auto& blank_src = m_repo.get_int_field("terrain_blank")(lev);
    const auto& phi_src = m_repo.get_field("terrain_levelset")(lev);

    // Local copies so that periodic ghost cells are consistent with the
    // periodic image
    amrex::iMultiFab blank(
        blank_src.boxArray(), blank_src.DistributionMap(), 1, 1);
    amrex::iMultiFab::Copy(blank, blank_src, 0, 0, 1, 1);
    blank.FillBoundary(geom.periodicity());
    amrex::MultiFab phi(phi_src.boxArray(), phi_src.DistributionMap(), 1, 1);
    amrex::MultiFab::Copy(phi, phi_src, 0, 0, 1, 1);
    phi.FillBoundary(geom.periodicity());

    const auto& blank_arrs = blank.const_arrays();
    const auto& phi_arrs = phi.const_arrays();
    const amrex::Real min_theta = m_min_wall_fraction;
    const bool adiabatic = m_adiabatic;

    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
        const bool periodic = geom.isPeriodic(dir);
        const int dlo = domain.smallEnd(dir);
        const int dhi = domain.bigEnd(dir) + 1;
        const int ncomp = bcoef[dir].nComp();
        const auto& b_arrs = bcoef[dir].arrays();
        const amrex::IntVect shift = amrex::IntVect::TheDimensionVector(dir);
        amrex::ParallelFor(
            bcoef[dir], [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) {
                const amrex::IntVect iv_hi(i, j, k);
                const amrex::IntVect iv_lo = iv_hi - shift;
                const int blank_lo = blank_arrs[nbx](iv_lo);
                const int blank_hi = blank_arrs[nbx](iv_hi);
                if ((blank_lo != 0) == (blank_hi != 0)) {
                    return;
                }
                if (!periodic && ((iv_hi[dir] == dlo) || (iv_hi[dir] == dhi))) {
                    return;
                }
                amrex::Real factor = 0.0_rt;
                if (!adiabatic) {
                    const amrex::Real phi_f = (blank_lo == 0)
                                                  ? phi_arrs[nbx](iv_lo)
                                                  : phi_arrs[nbx](iv_hi);
                    const amrex::Real phi_s = (blank_lo == 0)
                                                  ? phi_arrs[nbx](iv_hi)
                                                  : phi_arrs[nbx](iv_lo);
                    amrex::Real theta = 1.0_rt;
                    if ((phi_f > 0.0_rt) && (phi_s <= 0.0_rt)) {
                        theta = phi_f / (phi_f - phi_s);
                    } else if (phi_f <= 0.0_rt) {
                        theta = min_theta;
                    }
                    theta = amrex::min<amrex::Real>(
                        amrex::max<amrex::Real>(theta, min_theta), 1.0_rt);
                    factor = 1.0_rt / theta;
                }
                for (int n = 0; n < ncomp; ++n) {
                    b_arrs[nbx](i, j, k, n) *= factor;
                }
            });
    }
    amrex::Gpu::streamSynchronize();
}

void ImplicitIBForcing::modify_solution_and_rhs(
    const int lev,
    const amrex::MultiFab& density,
    amrex::MultiFab& soln,
    amrex::MultiFab& rhs) const
{
    check_fields();
    const auto& blank_arrs =
        m_repo.get_int_field("terrain_blank")(lev).const_arrays();
    const auto& rho_arrs = density.const_arrays();
    const auto& soln_arrs = soln.arrays();
    const auto& rhs_arrs = rhs.arrays();
    const amrex::Real penalty = 1.0_rt / m_epsilon;
    const amrex::Real target = m_target;
    amrex::ParallelFor(
        rhs, amrex::IntVect(0), rhs.nComp(),
        [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k, int n) {
            if (blank_arrs[nbx](i, j, k) != 0) {
                rhs_arrs[nbx](i, j, k, n) +=
                    rho_arrs[nbx](i, j, k) * penalty * target;
                soln_arrs[nbx](i, j, k, n) =
                    (soln_arrs[nbx](i, j, k, n) + (penalty * target)) /
                    (1.0_rt + penalty);
            }
        });
    amrex::Gpu::streamSynchronize();
}

} // namespace kynema_sgf::pde
