#include "src/immersed_boundary/ghost_point/GhostPointIB.H"
#include "src/immersed_boundary/ghost_point/ghost_point_utils.H"
#include "src/CFDSim.H"
#include "src/core/FieldRepo.H"
#include "src/utilities/IOManager.H"
#include "AMReX_ParmParse.H"
#include "AMReX_iMultiFab.H"
#include <cmath>

using namespace amrex::literals;

namespace kynema_sgf::ib {

namespace {

//! Number of ghost cells required by the image-point stencils
int required_num_ghost()
{
    amrex::ParmParse pp("GhostPointIB");
    amrex::Real image_factor = 1.75_rt;
    amrex::Real num_layers = 3.0_rt;
    amrex::Real stress_factor = 1.75_rt;
    pp.query("image_point_factor", image_factor);
    pp.query("num_ghost_layers", num_layers);
    pp.query("stress_image_factor", stress_factor);
    return static_cast<int>(std::ceil(
               num_layers + amrex::max(image_factor, stress_factor))) +
           2;
}

} // namespace

GhostPointIB::GhostPointIB(CFDSim& sim)
    : m_sim(sim)
    , m_levelset(sim.repo().declare_field(
          "terrain_levelset", 1, required_num_ghost(), 1))
    , m_normal(sim.repo().declare_field(
          "terrain_normal", AMREX_SPACEDIM, required_num_ghost(), 1))
    , m_target(sim.repo().declare_field(
          "velocity_ib_target", AMREX_SPACEDIM, 1, 1))
    , m_penalty(sim.repo().declare_field("ib_penalty", 1, 0, 1))
    , m_cell_type(sim.repo().declare_int_field("ib_cell_type", 1, 1, 1))
    , m_nghost(required_num_ghost())
{
    amrex::ParmParse pp("GhostPointIB");
    pp.query("image_point_factor", m_image_factor);
    pp.query("num_ghost_layers", m_num_ghost_layers);
    std::string extension = "laplacian";
    pp.query("solid_extension", extension);
    extension = amrex::toLower(extension);
    if (extension == "laplacian") {
        m_laplacian_extension = true;
    } else if (extension == "zero") {
        m_laplacian_extension = false;
    } else {
        amrex::Abort(
            "GhostPointIB: invalid solid_extension '" + extension +
            "'. Use 'laplacian' or 'zero'.");
    }
    pp.query("num_smoothing_iterations", m_num_smoothing);
    pp.query("implicit_penalty_factor", m_penalty_factor);
    pp.query("overwrite_solid", m_overwrite_solid);
    pp.query("mask_solid_projection", m_mask_projection);
    std::string wall_model = "no_slip";
    pp.query("wall_model", wall_model);
    wall_model = amrex::toLower(wall_model);
    if (wall_model == "log_law") {
        m_log_law = true;
    } else if (wall_model != "no_slip") {
        amrex::Abort(
            "GhostPointIB: invalid wall_model '" + wall_model +
            "'. Use 'no_slip' or 'log_law'.");
    }
    pp.query("roughness_length", m_z0);
    pp.query("kappa", m_kappa);
    pp.query("stress_image_factor", m_stress_image_factor);
    pp.query("stress_band_width", m_stress_band);

    AMREX_ALWAYS_ASSERT(m_image_factor > 0.0_rt);
    AMREX_ALWAYS_ASSERT(m_num_ghost_layers >= 1.0_rt);
    AMREX_ALWAYS_ASSERT(m_penalty_factor >= 0.0_rt);
    AMREX_ALWAYS_ASSERT(m_z0 > 0.0_rt);

    if (m_log_law && m_stress_band > 0.0_rt) {
        m_wall_stress = &sim.repo().declare_field(
            "ib_wall_stress_source", AMREX_SPACEDIM, 0, 1);
        m_wall_stress->setVal(0.0_rt);
        sim.io_manager().register_output_var("ib_wall_stress_source");
    } else {
        m_stress_band = 0.0_rt;
    }

    m_levelset.setVal(0.0_rt);
    m_normal.setVal(0.0_rt);
    m_target.setVal(0.0_rt);
    m_penalty.setVal(0.0_rt);
    m_cell_type.setVal(ghost_point::CellType::fluid);

    sim.io_manager().register_output_var("terrain_levelset");
    sim.io_manager().register_output_var("velocity_ib_target");
    sim.io_manager().register_output_int_var("ib_cell_type");
}

GhostPointIB::~GhostPointIB() = default;

void GhostPointIB::update_geometry()
{
    BL_PROFILE("kynema-sgf::GhostPointIB::update_geometry");
    const auto& repo = m_sim.repo();
    const auto& mesh = m_sim.mesh();
    const int nlevels = repo.num_active_levels();
    const bool has_blank = repo.int_field_exists("terrain_blank");
    const bool has_mask =
        m_mask_projection && repo.int_field_exists("mask_node");

    const amrex::Real num_layers = m_num_ghost_layers;
    const amrex::Real band = m_stress_band;
    const amrex::Real pfac = m_penalty_factor;

    for (int lev = 0; lev < nlevels; ++lev) {
        const auto& geom = mesh.Geom(lev);
        const auto& dx = geom.CellSizeArray();
        const amrex::Real delta =
            amrex::max(dx[0], amrex::max(dx[1], dx[2]));

        m_levelset(lev).FillBoundary(geom.periodicity());
        m_normal(lev).FillBoundary(geom.periodicity());

        const auto& phi_arrs = m_levelset(lev).const_arrays();
        const auto& type_arrs = m_cell_type(lev).arrays();
        amrex::ParallelFor(
            m_cell_type(lev), m_cell_type.num_grow(),
            [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) noexcept {
                type_arrs[nbx](i, j, k) = ghost_point::classify(
                    phi_arrs[nbx](i, j, k), delta, num_layers, band);
            });

        if (has_blank) {
            auto& blank = repo.get_int_field("terrain_blank");
            const auto& blank_arrs = blank(lev).arrays();
            amrex::ParallelFor(
                blank(lev), blank.num_grow(),
                [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) noexcept {
                    blank_arrs[nbx](i, j, k) =
                        static_cast<int>(phi_arrs[nbx](i, j, k) < 0.0_rt);
                });
        }

        const auto& pen_arrs = m_penalty(lev).arrays();
        const auto& ctype_arrs = m_cell_type(lev).const_arrays();
        amrex::ParallelFor(
            m_penalty(lev),
            [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) noexcept {
                pen_arrs[nbx](i, j, k) =
                    (ctype_arrs[nbx](i, j, k) >= ghost_point::CellType::ghost)
                        ? pfac
                        : 0.0_rt;
            });

        if (has_mask) {
            auto& mask_node = repo.get_int_field("mask_node");
            const auto& mask_arrs = mask_node(lev).arrays();
            amrex::ParallelFor(
                mask_node(lev),
                [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) noexcept {
                    bool all_solid = true;
                    for (int kk = k - 1; kk <= k; ++kk) {
                        for (int jj = j - 1; jj <= j; ++jj) {
                            for (int ii = i - 1; ii <= i; ++ii) {
                                all_solid =
                                    all_solid &&
                                    (ctype_arrs[nbx](ii, jj, kk) ==
                                     ghost_point::CellType::solid);
                            }
                        }
                    }
                    if (all_solid) {
                        mask_arrs[nbx](i, j, k) = 0;
                    }
                });
            mask_node(lev).FillBoundary(geom.periodicity());
        }
    }
    amrex::Gpu::streamSynchronize();
}

void GhostPointIB::update_targets(const amrex::Real time)
{
    BL_PROFILE("kynema-sgf::GhostPointIB::update_targets");
    const auto& repo = m_sim.repo();
    const auto& mesh = m_sim.mesh();
    const int nlevels = repo.num_active_levels();
    auto& velocity = repo.get_field("velocity");
    const bool has_z0 = repo.field_exists("terrainz0");

    const amrex::Real image_factor = m_image_factor;
    const bool log_law = m_log_law;
    const bool laplacian = m_laplacian_extension;
    const amrex::Real z0_default = m_z0;

    for (int lev = 0; lev < nlevels; ++lev) {
        const auto& geom = mesh.Geom(lev);
        const auto& dx = geom.CellSizeArray();
        const auto& problo = geom.ProbLoArray();
        const amrex::Real delta =
            amrex::max(dx[0], amrex::max(dx[1], dx[2]));

        const auto& ba = velocity(lev).boxArray();
        const auto& dm = velocity(lev).DistributionMap();
        amrex::MultiFab vel_s(ba, dm, AMREX_SPACEDIM, m_nghost);
        vel_s.setVal(0.0_rt);
        velocity.fillpatch(lev, time, vel_s, amrex::IntVect(m_nghost));

        auto& tgt = m_target(lev);
        amrex::MultiFab::Copy(
            tgt, vel_s, 0, 0, AMREX_SPACEDIM, tgt.nGrowVect());

        const auto& vel_arrs = vel_s.const_arrays();
        const auto& phi_arrs = m_levelset(lev).const_arrays();
        const auto& nrm_arrs = m_normal(lev).const_arrays();
        const auto& type_arrs = m_cell_type(lev).const_arrays();
        const auto& tgt_arrs = tgt.arrays();
        const auto& z0_arrs =
            has_z0 ? repo.get_field("terrainz0")(lev).const_arrays()
                   : amrex::MultiArray4<amrex::Real const>();

        amrex::ParallelFor(
            tgt, [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) noexcept {
                const int ct = type_arrs[nbx](i, j, k);
                if (ct == ghost_point::CellType::solid) {
                    if (!laplacian) {
                        for (int n = 0; n < AMREX_SPACEDIM; ++n) {
                            tgt_arrs[nbx](i, j, k, n) = 0.0_rt;
                        }
                    }
                    return;
                }
                if (ct != ghost_point::CellType::ghost) {
                    return;
                }

                amrex::Real nrm[AMREX_SPACEDIM];
                amrex::Real nmag = 0.0_rt;
                for (int n = 0; n < AMREX_SPACEDIM; ++n) {
                    nrm[n] = nrm_arrs[nbx](i, j, k, n);
                    nmag += nrm[n] * nrm[n];
                }
                nmag = std::sqrt(nmag);
                amrex::Real ug[AMREX_SPACEDIM] = {0.0_rt, 0.0_rt, 0.0_rt};
                if (nmag > 0.5_rt) {
                    for (int n = 0; n < AMREX_SPACEDIM; ++n) {
                        nrm[n] /= nmag;
                    }
                    const amrex::Real d2 = -phi_arrs[nbx](i, j, k);
                    const amrex::Real d1 = image_factor * delta;
                    const amrex::Real xg = problo[0] + ((i + 0.5_rt) * dx[0]);
                    const amrex::Real yg = problo[1] + ((j + 0.5_rt) * dx[1]);
                    const amrex::Real zg = problo[2] + ((k + 0.5_rt) * dx[2]);
                    const amrex::Real dist = d1 + d2;
                    amrex::Real uip[AMREX_SPACEDIM];
                    const bool ok = ghost_point::interpolate_fluid(
                        xg + (dist * nrm[0]), yg + (dist * nrm[1]),
                        zg + (dist * nrm[2]), problo, dx, vel_arrs[nbx],
                        phi_arrs[nbx], AMREX_SPACEDIM, uip);
                    if (ok) {
                        if (log_law) {
                            amrex::Real z0 = z0_default;
                            if (has_z0) {
                                const amrex::Real z0c = z0_arrs[nbx](i, j, k);
                                z0 = (z0c > 0.0_rt) ? z0c : z0_default;
                            }
                            ghost_point::ghost_value_log_law(
                                uip, nrm, d1, d2, z0, ug);
                        } else {
                            ghost_point::ghost_value_no_slip(uip, d1, d2, ug);
                        }
                    }
                }
                for (int n = 0; n < AMREX_SPACEDIM; ++n) {
                    tgt_arrs[nbx](i, j, k, n) = ug[n];
                }
            });
        tgt.FillBoundary(geom.periodicity());

        if (laplacian && m_num_smoothing > 0) {
            amrex::MultiFab tmp(ba, dm, AMREX_SPACEDIM, 1);
            const amrex::Real wx = 1.0_rt / (dx[0] * dx[0]);
            const amrex::Real wy = 1.0_rt / (dx[1] * dx[1]);
            const amrex::Real wz = 1.0_rt / (dx[2] * dx[2]);
            const amrex::Real wsum = 2.0_rt * (wx + wy + wz);
            const auto& tmp_arrs = tmp.const_arrays();
            for (int it = 0; it < m_num_smoothing; ++it) {
                amrex::MultiFab::Copy(tmp, tgt, 0, 0, AMREX_SPACEDIM, 1);
                amrex::ParallelFor(
                    tgt, amrex::IntVect(0), AMREX_SPACEDIM,
                    [=] AMREX_GPU_DEVICE(
                        int nbx, int i, int j, int k, int n) noexcept {
                        if (type_arrs[nbx](i, j, k) !=
                            ghost_point::CellType::solid) {
                            return;
                        }
                        const auto& t = tmp_arrs[nbx];
                        tgt_arrs[nbx](i, j, k, n) =
                            ((wx * (t(i - 1, j, k, n) + t(i + 1, j, k, n))) +
                             (wy * (t(i, j - 1, k, n) + t(i, j + 1, k, n))) +
                             (wz * (t(i, j, k - 1, n) + t(i, j, k + 1, n)))) /
                            wsum;
                    });
                tgt.FillBoundary(geom.periodicity());
            }
        }

        if (m_overwrite_solid) {
            const auto& vel_new_arrs = velocity(lev).arrays();
            const auto& ctgt_arrs = tgt.const_arrays();
            amrex::ParallelFor(
                velocity(lev), amrex::IntVect(0), AMREX_SPACEDIM,
                [=] AMREX_GPU_DEVICE(
                    int nbx, int i, int j, int k, int n) noexcept {
                    if (type_arrs[nbx](i, j, k) >=
                        ghost_point::CellType::ghost) {
                        vel_new_arrs[nbx](i, j, k, n) =
                            ctgt_arrs[nbx](i, j, k, n);
                    }
                });

            // The velocity in these cells is prescribed, so the pressure
            // gradient there carries no information. Keeping it would let the
            // (non-solenoidal) target accumulate pressure in the solid every
            // step through the non-incremental projection.
            const auto& gp_arrs = repo.get_field("gp")(lev).arrays();
            amrex::ParallelFor(
                repo.get_field("gp")(lev), amrex::IntVect(0), AMREX_SPACEDIM,
                [=] AMREX_GPU_DEVICE(
                    int nbx, int i, int j, int k, int n) noexcept {
                    if (type_arrs[nbx](i, j, k) >=
                        ghost_point::CellType::ghost) {
                        gp_arrs[nbx](i, j, k, n) = 0.0_rt;
                    }
                });
        }

        if (m_wall_stress != nullptr) {
            compute_wall_stress(lev, vel_s, m_levelset(lev), m_normal(lev));
        }
    }
    amrex::Gpu::streamSynchronize();

    if (m_overwrite_solid) {
        velocity.fillpatch(time);
    }
}

void GhostPointIB::compute_wall_stress(
    const int lev,
    const amrex::MultiFab& vel,
    const amrex::MultiFab& phi,
    const amrex::MultiFab& nrm)
{
    const auto& repo = m_sim.repo();
    const auto& geom = m_sim.mesh().Geom(lev);
    const auto& dx = geom.CellSizeArray();
    const auto& problo = geom.ProbLoArray();
    const amrex::Real delta = amrex::max(dx[0], amrex::max(dx[1], dx[2]));
    const amrex::Real ds = m_stress_image_factor * delta;
    const amrex::Real kappa = m_kappa;
    const amrex::Real z0_default = m_z0;
    const bool has_z0 = repo.field_exists("terrainz0");

    amrex::MultiFab rij(vel.boxArray(), vel.DistributionMap(), 6, 1);
    rij.setVal(0.0_rt);

    const auto& vel_arrs = vel.const_arrays();
    const auto& phi_arrs = phi.const_arrays();
    const auto& nrm_arrs = nrm.const_arrays();
    const auto& type_arrs = m_cell_type(lev).const_arrays();
    const auto& rij_arrs = rij.arrays();
    const auto& z0_arrs = has_z0
                              ? repo.get_field("terrainz0")(lev).const_arrays()
                              : amrex::MultiArray4<amrex::Real const>();

    amrex::ParallelFor(
        rij, [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) noexcept {
            if (type_arrs[nbx](i, j, k) != ghost_point::CellType::stress_band) {
                return;
            }
            amrex::Real n[AMREX_SPACEDIM];
            amrex::Real nmag = 0.0_rt;
            for (int c = 0; c < AMREX_SPACEDIM; ++c) {
                n[c] = nrm_arrs[nbx](i, j, k, c);
                nmag += n[c] * n[c];
            }
            nmag = std::sqrt(nmag);
            if (nmag < 0.5_rt) {
                return;
            }
            for (int c = 0; c < AMREX_SPACEDIM; ++c) {
                n[c] /= nmag;
            }
            const amrex::Real shift = ds - phi_arrs[nbx](i, j, k);
            const amrex::Real xs = problo[0] + ((i + 0.5_rt) * dx[0]);
            const amrex::Real ys = problo[1] + ((j + 0.5_rt) * dx[1]);
            const amrex::Real zs = problo[2] + ((k + 0.5_rt) * dx[2]);
            amrex::Real usip[AMREX_SPACEDIM];
            if (!ghost_point::interpolate_fluid(
                    xs + (shift * n[0]), ys + (shift * n[1]),
                    zs + (shift * n[2]), problo, dx, vel_arrs[nbx],
                    phi_arrs[nbx], AMREX_SPACEDIM, usip)) {
                return;
            }
            amrex::Real z0 = z0_default;
            if (has_z0) {
                const amrex::Real z0c = z0_arrs[nbx](i, j, k);
                z0 = (z0c > 0.0_rt) ? z0c : z0_default;
            }
            amrex::Real r[6];
            ghost_point::log_law_stress(usip, n, ds, z0, kappa, r);
            for (int c = 0; c < 6; ++c) {
                rij_arrs[nbx](i, j, k, c) = r[c];
            }
        });
    rij.FillBoundary(geom.periodicity());

    auto& src = (*m_wall_stress)(lev);
    const auto& src_arrs = src.arrays();
    const auto& crij_arrs = rij.const_arrays();
    amrex::ParallelFor(
        src, [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) noexcept {
            const auto& ty = type_arrs[nbx];
            const auto& rr = crij_arrs[nbx];
            if (ty(i, j, k) >= ghost_point::CellType::ghost) {
                for (int c = 0; c < AMREX_SPACEDIM; ++c) {
                    src_arrs[nbx](i, j, k, c) = 0.0_rt;
                }
                return;
            }
            for (int c = 0; c < AMREX_SPACEDIM; ++c) {
                amrex::Real div = 0.0_rt;
                for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                    const int ip = i + static_cast<int>(d == 0);
                    const int jp = j + static_cast<int>(d == 1);
                    const int kp = k + static_cast<int>(d == 2);
                    const int im = i - static_cast<int>(d == 0);
                    const int jm = j - static_cast<int>(d == 1);
                    const int km = k - static_cast<int>(d == 2);
                    const int sc = ghost_point::sym_index(c, d);
                    const amrex::Real rc = rr(i, j, k, sc);
                    // Zero-gradient (no flux through the wall) into the solid
                    const amrex::Real rp =
                        (ty(ip, jp, kp) >= ghost_point::CellType::ghost)
                            ? rc
                            : rr(ip, jp, kp, sc);
                    const amrex::Real rm =
                        (ty(im, jm, km) >= ghost_point::CellType::ghost)
                            ? rc
                            : rr(im, jm, km, sc);
                    div += (rp - rm) / (2.0_rt * dx[d]);
                }
                src_arrs[nbx](i, j, k, c) = -div;
            }
        });
}

} // namespace kynema_sgf::ib
