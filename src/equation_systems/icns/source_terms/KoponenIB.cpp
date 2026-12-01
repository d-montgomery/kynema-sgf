#include "src/equation_systems/icns/source_terms/KoponenIB.H"
#include "AMReX_ParmParse.H"
#include "AMReX_Gpu.H"

namespace kynema_sgf::ib {

KoponenIBOptions read_koponen_ib_options()
{
    KoponenIBOptions opts;
    amrex::ParmParse pp("DragForcing");

    std::string method = "stair_step";
    pp.query("ib_method", method);
    method = amrex::toLower(method);
    if (method == "koponen") {
        opts.enabled = true;
    } else if (method != "stair_step") {
        amrex::Abort(
            "DragForcing.ib_method must be 'stair_step' or 'koponen', got '" +
            method + "'");
    }

    std::string interp = "linear";
    pp.query("ib_interpolation", interp);
    interp = amrex::toLower(interp);
    if (interp == "quadratic") {
        opts.quadratic = true;
    } else if (interp != "linear") {
        amrex::Abort(
            "DragForcing.ib_interpolation must be 'linear' or 'quadratic', "
            "got '" +
            interp + "'");
    }

    std::string wall_model = "none";
    pp.query("ib_wall_model", wall_model);
    wall_model = amrex::toLower(wall_model);
    if (wall_model == "log_law") {
        // Same roughness parameter as the DragForcing log-law drag
        opts.wall_model_z0 = 1.0e-4_rt;
        pp.query("minimum_z0", opts.wall_model_z0);
        if (opts.wall_model_z0 <= 0.0_rt) {
            amrex::Abort(
                "DragForcing.minimum_z0 must be positive with "
                "DragForcing.ib_wall_model = log_law");
        }
    } else if (wall_model == "rough_wall") {
        // z0 = 0 gives a smooth wall
        opts.rough_wall = true;
        opts.rough_wall_z0 = 1.0e-4_rt;
        pp.query("minimum_z0", opts.rough_wall_z0);
        if (opts.rough_wall_z0 < 0.0_rt) {
            amrex::Abort(
                "DragForcing.minimum_z0 must be non-negative with "
                "DragForcing.ib_wall_model = rough_wall");
        }
        amrex::ParmParse pp_abl("ABL");
        pp_abl.query("kappa", opts.kappa);
        amrex::ParmParse pp_transport("transport");
        std::string transport_model = "ConstTransport";
        pp_transport.query("model", transport_model);
        if (transport_model != "ConstTransport") {
            amrex::Abort(
                "DragForcing.ib_wall_model = rough_wall requires "
                "transport.model = ConstTransport");
        }
        // Same default as ConstTransport
        opts.mu = 1.0e-5_rt;
        pp_transport.query("viscosity", opts.mu);
        if ((opts.kappa <= 0.0_rt) || (opts.mu <= 0.0_rt)) {
            amrex::Abort(
                "DragForcing.ib_wall_model = rough_wall requires positive "
                "ABL.kappa and transport.viscosity");
        }
    } else if (wall_model != "none") {
        amrex::Abort(
            "DragForcing.ib_wall_model must be 'none', 'log_law' or "
            "'rough_wall', got '" +
            wall_model + "'");
    }

    pp.query("ib_penalty", opts.penalty);
    pp.query("ib_min_fraction", opts.min_fraction);
    if (opts.penalty <= 0.0_rt) {
        amrex::Abort("DragForcing.ib_penalty must be positive");
    }
    if ((opts.min_fraction < 0.0_rt) || (opts.min_fraction >= 1.0_rt)) {
        amrex::Abort("DragForcing.ib_min_fraction must be in [0, 1)");
    }
    return opts;
}

void finalize_terrain_levelset(
    amrex::MultiFab& phi,
    const amrex::iMultiFab& blank,
    const amrex::Geometry& geom)
{
    const amrex::Real tiny = 1.0e-12_rt * geom.CellSize(0);
    const auto& phi_arrs = phi.arrays();
    const auto& blank_arrs = blank.const_arrays();
    amrex::ParallelFor(
        phi, [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) noexcept {
            amrex::Real& p = phi_arrs[nbx](i, j, k);
            p = (blank_arrs[nbx](i, j, k) != 0) ? amrex::min(p, -tiny)
                                                : amrex::max(p, 0.0_rt);
        });
    amrex::Gpu::streamSynchronize();
    phi.FillBoundary(geom.periodicity());
}

std::unique_ptr<ScratchField> setup_penalized_system(
    const FieldRepo& repo,
    Field& velocity,
    const Field& density,
    amrex::MLTensorOp& solver,
    const KoponenIBOptions& opts)
{
    if (!repo.field_exists(terrain_levelset_name)) {
        amrex::Abort(
            "DragForcing.ib_method = koponen requires the terrain_levelset "
            "field (ChannelBuilder or TerrainDrag physics)");
    }
    const auto& phi = repo.get_field(terrain_levelset_name);
    const auto& vel_old = velocity.state(FieldState::Old);
    const int nlevels = repo.num_active_levels();
    const int ncomp = velocity.num_comp();
    const amrex::Real penalty = opts.penalty;
    const bool quadratic = opts.quadratic;
    const amrex::Real min_fraction = opts.min_fraction;
    const amrex::Real wall_model_z0 = opts.wall_model_z0;
    const bool rough_wall = opts.rough_wall;
    const amrex::Real rough_wall_z0 = opts.rough_wall_z0;
    const amrex::Real kappa = opts.kappa;
    const amrex::Real mu = opts.mu;

    auto rhs = repo.create_scratch_field("rhs", ncomp, 0);
    auto acoef = repo.create_scratch_field("ib_acoef", 1, 0);

    for (int lev = 0; lev < nlevels; ++lev) {
        const auto dx = repo.mesh().Geom(lev).CellSizeArray();
        const auto& phi_arrs = phi(lev).const_arrays();
        const auto& uold_arrs = vel_old(lev).const_arrays();
        const auto& rho_arrs = density(lev).const_arrays();
        const auto& vel_arrs = velocity(lev).arrays();
        const auto& rhs_arrs = (*rhs)(lev).arrays();
        const auto& acoef_arrs = (*acoef)(lev).arrays();

        amrex::ParallelFor(
            (*acoef)(lev),
            [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) noexcept {
                auto st = koponen_stencil(
                    phi_arrs[nbx], i, j, k, dx, quadratic, min_fraction,
                    wall_model_z0);
                const amrex::Real rho = rho_arrs[nbx](i, j, k);
                if (rough_wall) {
                    apply_rough_wall_law(
                        st, uold_arrs[nbx], i, j, k, dx, mu / rho,
                        rough_wall_z0, kappa);
                }
                const amrex::Real pchi = st.forced ? penalty : 0.0_rt;
                acoef_arrs[nbx](i, j, k) = rho * (1.0_rt + pchi);
                for (int n = 0; n < ncomp; ++n) {
                    const amrex::Real target =
                        st.forced
                            ? koponen_target(st, uold_arrs[nbx], i, j, k, n)
                            : 0.0_rt;
                    rhs_arrs[nbx](i, j, k, n) =
                        rho * (vel_arrs[nbx](i, j, k, n) + (pchi * target));
                    if (st.forced) {
                        // Initial guess for the solve
                        vel_arrs[nbx](i, j, k, n) = target;
                    }
                }
            });
        amrex::Gpu::streamSynchronize();
        solver.setACoeffs(lev, (*acoef)(lev));
    }
    return rhs;
}

} // namespace kynema_sgf::ib
