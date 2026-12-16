#include "src/equation_systems/icns/source_terms/UhlmannForcing.H"
#include "src/physics/multiphase/ChannelBuilder.H"
#include "src/CFDSim.H"
#include "src/utilities/constants.H"
#include "AMReX_ParmParse.H"
#include "AMReX_ParallelDescriptor.H"
#include "AMReX_MultiFabUtil.H"

#include <algorithm>

namespace kynema_sgf::pde::icns::uhlmann {

namespace {

// Access phi with indices clamped to the domain in non-periodic directions
struct PhiAccessor
{
    const amrex::Array4<const amrex::Real>& phi;
    const amrex::Box& domain;
    const amrex::GpuArray<int, AMREX_SPACEDIM>& is_periodic;

    [[nodiscard]] amrex::IntVect clamp(amrex::IntVect iv) const
    {
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            if (is_periodic[d] == 0) {
                iv[d] = amrex::max(
                    domain.smallEnd(d), amrex::min(domain.bigEnd(d), iv[d]));
            }
        }
        return iv;
    }

    [[nodiscard]] amrex::Real operator()(const amrex::IntVect& iv) const
    {
        return phi(clamp(iv));
    }

    // Central difference (one-sided at non-periodic domain boundaries)
    [[nodiscard]] amrex::Real
    gradient(const amrex::IntVect& iv, const int e, const amrex::Real h) const
    {
        const auto ivp = clamp(iv + amrex::IntVect::TheDimensionVector(e));
        const auto ivm = clamp(iv - amrex::IntVect::TheDimensionVector(e));
        const int sep = ivp[e] - ivm[e];
        if (sep == 0) {
            return 0.0_rt;
        }
        return (phi(ivp) - phi(ivm)) / (static_cast<amrex::Real>(sep) * h);
    }
};

// Grid spacing along the local normal; nrm is the unit normal grad(phi) /
// |grad(phi)|, or zero where the gradient vanishes
amrex::Real normal_spacing(
    const PhiAccessor& pa,
    const amrex::IntVect& iv,
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& dx,
    amrex::Real* nrm)
{
    amrex::Real hmax = 0.0_rt;
    amrex::Real g[AMREX_SPACEDIM];
    for (int e = 0; e < AMREX_SPACEDIM; ++e) {
        hmax = amrex::max(hmax, dx[e]);
        g[e] = pa.gradient(iv, e, dx[e]);
        nrm[e] = 0.0_rt;
    }
    const amrex::Real gmag =
        std::sqrt(AMREX_D_TERM(g[0] * g[0], +g[1] * g[1], +g[2] * g[2]));
    if (gmag <= constants::EPS) {
        return hmax;
    }
    amrex::Real hn = 0.0_rt;
    for (int e = 0; e < AMREX_SPACEDIM; ++e) {
        nrm[e] = g[e] / gmag;
        hn += std::abs(nrm[e]) * dx[e];
    }
    return hn;
}

} // namespace

void find_markers(
    const amrex::Box& bx,
    const amrex::Box& domain,
    const amrex::GpuArray<int, AMREX_SPACEDIM>& is_periodic,
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& prob_lo,
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& dx,
    const amrex::Array4<const amrex::Real>& phi,
    amrex::Vector<Marker>& markers)
{
    const PhiAccessor pa{phi, domain, is_periodic};
    const amrex::Real cell_vol = AMREX_D_TERM(dx[0], *dx[1], *dx[2]);
    constexpr amrex::Real tie_tol = 1.0e-6_rt;

    for (amrex::BoxIterator bit(bx); bit.ok(); ++bit) {
        const amrex::IntVect iv = bit();
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            const amrex::IntVect ivn = iv + amrex::IntVect::TheDimensionVector(d);
            if ((is_periodic[d] == 0) && (ivn[d] > domain.bigEnd(d))) {
                continue;
            }
            const amrex::Real p0 = phi(iv);
            const amrex::Real p1 = phi(ivn);
            if ((p0 > 0.0_rt) == (p1 > 0.0_rt)) {
                continue;
            }
            // A jump larger than the cell size is not a surface crossing
            // (e.g., a channel segment end plane)
            if (std::abs(p1 - p0) > 1.5_rt * dx[d]) {
                continue;
            }

            // Normal estimate at the crossing
            amrex::Real n[AMREX_SPACEDIM];
            for (int e = 0; e < AMREX_SPACEDIM; ++e) {
                n[e] = (e == d) ? (p1 - p0) / dx[d]
                                : 0.5_rt * (pa.gradient(iv, e, dx[e]) +
                                            pa.gradient(ivn, e, dx[e]));
            }
            const amrex::Real nmag =
                std::sqrt(AMREX_D_TERM(n[0] * n[0], +n[1] * n[1], +n[2] * n[2]));
            if (nmag < constants::EPS) {
                continue;
            }

            // Keep the crossing only along the dominant normal direction
            // (lowest index on ties) so each surface patch gets one marker
            amrex::Real amax = 0.0_rt;
            for (int e = 0; e < AMREX_SPACEDIM; ++e) {
                amax = amrex::max(amax, std::abs(n[e]) / nmag);
            }
            int dsel = 0;
            for (int e = 0; e < AMREX_SPACEDIM; ++e) {
                if (std::abs(n[e]) / nmag >= amax - tie_tol) {
                    dsel = e;
                    break;
                }
            }
            if (dsel != d) {
                continue;
            }

            const amrex::Real t = p0 / (p0 - p1);
            Marker mk{};
            for (int e = 0; e < AMREX_SPACEDIM; ++e) {
                mk.pos[e] = prob_lo[e] + ((iv[e] + 0.5_rt) * dx[e]);
                mk.nrm[e] = n[e] / nmag;
                mk.iv[e] = iv[e];
            }
            mk.pos[d] += t * dx[d];
            for (int e = 0; e < AMREX_SPACEDIM; ++e) {
                mk.fpos[e] = mk.pos[e];
            }
            mk.dist = 0.0_rt;
            mk.eps = 1.0_rt;
            // Surface area per marker is prod_{e!=d} h_e / |n_d|
            mk.dv = cell_vol * nmag / std::abs(n[d]);
            mk.ds = mk.dv / dx[d];
            markers.push_back(mk);
        }
    }
}

void interior_mask(
    const amrex::Box& bx,
    const amrex::Box& domain,
    const amrex::GpuArray<int, AMREX_SPACEDIM>& is_periodic,
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& dx,
    const amrex::Array4<const amrex::Real>& phi,
    const amrex::Real band,
    const amrex::Array4<int>& mask)
{
    const PhiAccessor pa{phi, domain, is_periodic};
    for (amrex::BoxIterator bit(bx); bit.ok(); ++bit) {
        const amrex::IntVect iv = bit();
        amrex::Real nrm[AMREX_SPACEDIM];
        const amrex::Real hn = normal_spacing(pa, iv, dx, nrm);
        mask(iv) = static_cast<int>(phi(iv) < -band * hn);
    }
}

void find_reflections(
    const amrex::Box& bx,
    const amrex::Box& domain,
    const amrex::GpuArray<int, AMREX_SPACEDIM>& is_periodic,
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& prob_lo,
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& dx,
    const amrex::Array4<const amrex::Real>& phi,
    const amrex::Real band,
    amrex::Vector<Reflection>& reflections)
{
    const PhiAccessor pa{phi, domain, is_periodic};
    for (amrex::BoxIterator bit(bx); bit.ok(); ++bit) {
        const amrex::IntVect iv = bit();
        const amrex::Real p = phi(iv);
        if (p >= 0.0_rt) {
            continue;
        }
        amrex::Real nrm[AMREX_SPACEDIM];
        const amrex::Real hn = normal_spacing(pa, iv, dx, nrm);
        const amrex::Real nmag = std::sqrt(AMREX_D_TERM(
            nrm[0] * nrm[0], +nrm[1] * nrm[1], +nrm[2] * nrm[2]));
        if ((p < -band * hn) || (nmag < 0.5_rt)) {
            continue;
        }
        const amrex::Real depth = -p;
        const amrex::Real height =
            amrex::max(depth, min_image_height * hn);
        Reflection rf{};
        rf.ratio = depth / height;
        for (int e = 0; e < AMREX_SPACEDIM; ++e) {
            rf.iv[e] = iv[e];
            rf.nrm[e] = nrm[e];
            rf.pos[e] = prob_lo[e] + ((iv[e] + 0.5_rt) * dx[e]) +
                        ((depth + height) * nrm[e]);
        }
        reflections.push_back(rf);
    }
}

UhlmannForcing::UhlmannForcing(const CFDSim& sim)
    : m_sim(sim), m_time(sim.time())
{
    amrex::ParmParse pp("DragForcing.uhlmann");
    std::string kname = "roma3";
    pp.query("kernel", kname);
    kname = amrex::toLower(kname);
    if (kname == "roma3") {
        m_kernel = KernelType::Roma3;
    } else if (kname == "peskin4") {
        m_kernel = KernelType::Peskin4;
    } else {
        amrex::Abort(
            "DragForcing.uhlmann.kernel must be roma3 or peskin4, not " +
            kname);
    }
    pp.query("geometry", m_geometry);
    m_geometry = amrex::toLower(m_geometry);
    if (m_geometry != "auto" && m_geometry != "channel_builder" &&
        m_geometry != "terrain") {
        amrex::Abort(
            "DragForcing.uhlmann.geometry must be auto, channel_builder, or "
            "terrain, not " +
            m_geometry);
    }
    pp.query("forcing_iterations", m_iterations);
    if (m_iterations < 1) {
        amrex::Abort("DragForcing.uhlmann.forcing_iterations must be >= 1");
    }
    pp.query("verbose", m_verbose);
    pp.query("interior_band", m_band);
    pp.query("order", m_order);
    if (m_order != 1 && m_order != 2) {
        amrex::Abort("DragForcing.uhlmann.order must be 1 or 2");
    }

    std::string wm = "none";
    pp.query("wall_model", wm);
    wm = amrex::toLower(wm);
    if (wm == "none") {
        m_wall = WallModel::None;
    } else if (wm == "log_law") {
        m_wall = WallModel::LogLaw;
    } else {
        amrex::Abort(
            "DragForcing.uhlmann.wall_model must be none or log_law, not " +
            wm);
    }
    pp.query("wall_model_height", m_wall_height);
    pp.query("wall_model_forcing_offset", m_forcing_offset);
    pp.query("z0", m_z0);
    amrex::ParmParse pp_abl("ABL");
    pp_abl.query("kappa", m_kappa);

    if (m_order == 1) {
        m_extension = SolidExtension::None;
    } else if (m_wall == WallModel::LogLaw) {
        m_extension = SolidExtension::SlipReflection;
    } else {
        m_extension = SolidExtension::OddReflection;
    }

    if (m_wall == WallModel::LogLaw) {
        if (m_wall_height <= 0.0_rt) {
            amrex::Abort(
                "DragForcing.uhlmann.wall_model_height must be > 0 for "
                "wall_model = log_law");
        }
        if (m_order == 1 && m_forcing_offset <= 0.0_rt) {
            amrex::Abort(
                "DragForcing.uhlmann.wall_model_forcing_offset must be > 0");
        }
    }

    // Uhlmann forcing needs every other momentum source in src_term first
    amrex::ParmParse pp_icns("ICNS");
    amrex::Vector<std::string> srcs;
    pp_icns.queryarr("source_terms", srcs);
    if (srcs.empty() || srcs.back() != "DragForcing") {
        amrex::Abort(
            "DragForcing.ib_method = uhlmann requires DragForcing to be the "
            "last entry of ICNS.source_terms");
    }

    bool use_godunov = true;
    amrex::ParmParse pp_incflo("incflo");
    pp_incflo.query("use_godunov", use_godunov);
    if (!use_godunov) {
        amrex::Abort("DragForcing.ib_method = uhlmann requires Godunov");
    }

    // The order-2 preliminary velocity uses the same theta-weighted
    // diffusion as the solver.
    int diffusion_type = 1;
    pp_incflo.query("diffusion_type", diffusion_type);
    if (m_extension != SolidExtension::None) {
        if (diffusion_type == 2) {
            m_diff_number_warn = 0.3_rt;
            m_diff_type = 2;
            m_theta = 1.0_rt;
        } else if (diffusion_type == 1) {
            m_diff_number_warn = 0.42_rt;
            m_diff_type = 1;
            m_theta = 0.5_rt;
        }
    }
}

void UhlmannForcing::check_inputs() const
{
    const auto& phy_mgr = m_sim.physics_manager();
    if (phy_mgr.contains("OceanWaves")) {
        amrex::Abort(
            "DragForcing.ib_method = uhlmann does not support OceanWaves");
    }
    if (m_sim.has_mesh_mapping()) {
        amrex::Abort(
            "DragForcing.ib_method = uhlmann does not support mesh mapping");
    }
    const std::string ext =
        (m_extension == SolidExtension::None)
            ? "none"
            : ((m_extension == SolidExtension::OddReflection)
                   ? "odd reflection"
                   : "slip reflection");
    amrex::Print() << "DragForcing (uhlmann): order " << m_order
                   << ", solid extension " << ext
                   << ", forcing_iterations = " << m_iterations << "\n";
    if (m_wall == WallModel::LogLaw) {
        const bool z0_field = m_sim.repo().field_exists("terrainz0");
        if (!z0_field && m_z0 <= 0.0_rt) {
            amrex::Abort(
                "DragForcing.uhlmann.z0 must be > 0 for wall_model = log_law "
                "when no terrainz0 field exists");
        }
        amrex::Print()
            << "DragForcing (uhlmann): log-law wall model ("
            << ((m_order == 1) ? "velocity target" : "wall stress")
            << "), kappa = " << m_kappa
            << ", wall_model_height = " << m_wall_height << " m";
        if (m_order == 1) {
            amrex::Print() << ", wall_model_forcing_offset = "
                           << m_forcing_offset;
        }
        amrex::Print()
            << ", z0 = "
            << (z0_field ? std::string("terrainz0 field")
                         : std::to_string(m_z0) + " m")
            << "\n";
    }
}

void UhlmannForcing::compute_signed_distance(
    const int lev, amrex::MultiFab& phi) const
{
    const auto& phy_mgr = m_sim.physics_manager();
    std::string source = m_geometry;
    if (source == "auto") {
        if (phy_mgr.contains("ChannelBuilder")) {
            source = "channel_builder";
        } else if (phy_mgr.contains("TerrainDrag")) {
            source = "terrain";
        } else {
            amrex::Abort(
                "DragForcing.ib_method = uhlmann needs ChannelBuilder or "
                "TerrainDrag physics");
        }
    }

    phi.setVal(0.0_rt);
    if (source == "channel_builder") {
        if (!phy_mgr.contains("ChannelBuilder")) {
            amrex::Abort("DragForcing.uhlmann.geometry = channel_builder needs "
                         "physics ChannelBuilder");
        }
        phy_mgr.get<channelbuilder::ChannelBuilder>().compute_signed_distance(
            lev, phi);
    } else {
        if (!m_sim.repo().field_exists("terrain_height")) {
            amrex::Abort("DragForcing.uhlmann.geometry = terrain needs terrain_height");
        }
        const auto& geom = m_sim.mesh().Geom(lev);
        const auto& dx = geom.CellSizeArray();
        const auto& prob_lo = geom.ProbLoArray();
        const auto& eta_arrs =
            m_sim.repo().get_field("terrain_height")(lev).const_arrays();
        auto phi_arrs = phi.arrays();
        // phi = (z - eta) / sqrt(1 + |grad eta|^2)
        amrex::ParallelFor(
            phi, [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) {
                const auto& eta = eta_arrs[nbx];
                const amrex::Real z = prob_lo[2] + ((k + 0.5_rt) * dx[2]);
                const amrex::Real dex =
                    (eta(i + 1, j, k) - eta(i - 1, j, k)) / (2.0_rt * dx[0]);
                const amrex::Real dey =
                    (eta(i, j + 1, k) - eta(i, j - 1, k)) / (2.0_rt * dx[1]);
                phi_arrs[nbx](i, j, k) =
                    (z - eta(i, j, k)) /
                    std::sqrt(1.0_rt + (dex * dex) + (dey * dey));
            });
        amrex::Gpu::streamSynchronize();
    }
    phi.FillBoundary(m_sim.mesh().Geom(lev).periodicity());
}

void UhlmannForcing::ensure_geometry()
{
    if (!m_checked) {
        check_inputs();
        m_checked = true;
    }

    const auto& mesh = m_sim.mesh();
    const int nlevels = m_sim.repo().num_active_levels();
    if (static_cast<int>(m_levels.size()) != nlevels) {
        m_levels.resize(nlevels);
    }
    for (int lev = 0; lev < nlevels; ++lev) {
        auto& ld = m_levels[lev];
        const bool new_grids = !ld.built || ld.ba != mesh.boxArray(lev) ||
                               ld.dm != mesh.DistributionMap(lev);
        // Marker ownership depends on the grids of the next finer level
        const amrex::BoxArray fine_ba = (lev + 1 < nlevels)
                                            ? mesh.boxArray(lev + 1)
                                            : amrex::BoxArray();
        if (new_grids || !(fine_ba == ld.fine_ba)) {
            build_level(lev, new_grids);
        }
    }
}

void UhlmannForcing::build_level(const int lev, const bool new_grids)
{
    const auto& mesh = m_sim.mesh();
    const int nlevels = static_cast<int>(m_levels.size());
    auto& ld = m_levels[lev];
    ld.ba = mesh.boxArray(lev);
    ld.dm = mesh.DistributionMap(lev);
    ld.fine_ba =
        (lev + 1 < nlevels) ? mesh.boxArray(lev + 1) : amrex::BoxArray();
    // Cells of this level covered by the next finer level
    amrex::BoxArray covered = ld.fine_ba;
    if (!covered.empty()) {
        covered.coarsen(mesh.refRatio(lev));
    }

    const auto& geom = mesh.Geom(lev);
    const amrex::Box& domain = geom.Domain();
    const auto& dx = geom.CellSizeArray();
    const auto& prob_lo = geom.ProbLoArray();
    amrex::GpuArray<int, AMREX_SPACEDIM> is_periodic;
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        is_periodic[d] = geom.isPeriodic(d) ? 1 : 0;
    }
    auto is_covered = [&](const amrex::IntVect& iv) {
        if (covered.empty()) {
            return false;
        }
        amrex::IntVect ivp = iv;
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            if (is_periodic[d] != 0) {
                const int n = domain.length(d);
                ivp[d] = domain.smallEnd(d) +
                         ((((ivp[d] - domain.smallEnd(d)) % n) + n) % n);
            }
        }
        return covered.contains(ivp);
    };

    amrex::MultiFab phi(ld.ba, ld.dm, 1, 1);
    compute_signed_distance(lev, phi);

    ld.interior.define(ld.ba, ld.dm, 1, 0);
    if (new_grids) {
        ld.force.define(ld.ba, ld.dm, AMREX_SPACEDIM, 0);
        ld.force.setVal(0.0_rt);
        ld.wall.define(ld.ba, ld.dm, AMREX_SPACEDIM, 0);
        ld.wall.setVal(0.0_rt);
        m_force_step = -1;
    }
    ld.markers.clear();
    ld.markers.resize(phi.local_size());
    ld.reflections.clear();
    ld.reflections.resize(phi.local_size());
    const bool reflect = (m_extension != SolidExtension::None);
    const bool log_law = (m_wall == WallModel::LogLaw);
    // Order-1 wall model: forcing points moved into the fluid
    const bool wm_target = log_law && (m_order == 1);
    int reflect_ng[AMREX_SPACEDIM] = {0};
    int marker_ng[AMREX_SPACEDIM] = {AMREX_D_DECL(3, 3, 3)};

    // Roughness field of the terrain geometry; the channel geometry has none
    const bool z0_field = log_law && m_sim.repo().field_exists("terrainz0");
    amrex::MultiFab z0mf;
    if (z0_field) {
        z0mf.define(ld.ba, ld.dm, 1, 0);
        z0mf.ParallelCopy(
            m_sim.repo().get_field("terrainz0")(lev), 0, 0, 1,
            amrex::IntVect(0), amrex::IntVect(0));
    }

    long nmarkers = 0;
    long nreflect = 0;
    for (amrex::MFIter mfi(phi); mfi.isValid(); ++mfi) {
        const amrex::Box& bx = mfi.validbox();
        const auto& dfab = phi[mfi];
        amrex::FArrayBox hphi(dfab.box(), 1, amrex::The_Pinned_Arena());
        amrex::Gpu::dtoh_memcpy(
            hphi.dataPtr(), dfab.dataPtr(), dfab.size() * sizeof(amrex::Real));

        amrex::IArrayBox hmask(bx, 1, amrex::The_Pinned_Arena());
        uhlmann::interior_mask(
            bx, domain, is_periodic, dx, hphi.const_array(), m_band,
            hmask.array());
        amrex::Gpu::htod_memcpy(
            ld.interior[mfi].dataPtr(), hmask.dataPtr(),
            hmask.size() * sizeof(int));

        amrex::Vector<Marker> hmarkers;
        find_markers(
            bx, domain, is_periodic, prob_lo, dx, hphi.const_array(),
            hmarkers);
        amrex::FArrayBox hz0;
        if (z0_field) {
            hz0.resize(bx, 1, amrex::The_Pinned_Arena());
            amrex::Gpu::dtoh_memcpy(
                hz0.dataPtr(), z0mf[mfi].dataPtr(),
                hz0.size() * sizeof(amrex::Real));
        }
        for (auto& mk : hmarkers) {
            mk.z0 = z0_field ? hz0.const_array()(mk.iv[0], mk.iv[1], mk.iv[2])
                             : m_z0;
            if (log_law && (mk.z0 <= 0.0_rt || m_wall_height <= mk.z0)) {
                amrex::Abort(
                    "DragForcing.uhlmann: wall_model_height must exceed the "
                    "roughness length z0 at every marker");
            }
            mk.eps = 1.0_rt;
            mk.dist =
                wm_target ? m_forcing_offset * normal_grid_spacing(mk.nrm, dx)
                          : 0.0_rt;
            for (int e = 0; e < AMREX_SPACEDIM; ++e) {
                mk.fpos[e] = mk.pos[e] + (mk.dist * mk.nrm[e]);
            }
            if (wm_target && mk.dist <= mk.z0) {
                amrex::Abort(
                    "DragForcing.uhlmann: the wall model forcing points "
                    "(wall_model_forcing_offset normal grid spacings) must "
                    "lie above the roughness length z0");
            }
        }
        // A finer level owns the markers in the cells it covers
        hmarkers.erase(
            std::remove_if(
                hmarkers.begin(), hmarkers.end(),
                [&](const Marker& mk) {
                    amrex::IntVect iv;
                    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                        iv[d] = static_cast<int>(
                            std::floor((mk.pos[d] - prob_lo[d]) / dx[d]));
                    }
                    return is_covered(iv);
                }),
            hmarkers.end());
        // The kernel stencil spans two cells beyond the cell holding the
        // forcing point
        for (const auto& mk : hmarkers) {
            for (int e = 0; e < AMREX_SPACEDIM; ++e) {
                const amrex::Real xc =
                    prob_lo[e] + ((mk.iv[e] + 0.5_rt) * dx[e]);
                const int off = static_cast<int>(
                    std::ceil(std::abs(mk.fpos[e] - xc) / dx[e]));
                marker_ng[e] = amrex::max(marker_ng[e], off + 2);
            }
        }
        auto& dmarkers = ld.markers[mfi.LocalIndex()];
        dmarkers.resize(hmarkers.size());
        amrex::Gpu::copy(
            amrex::Gpu::hostToDevice, hmarkers.begin(), hmarkers.end(),
            dmarkers.begin());
        nmarkers += static_cast<long>(hmarkers.size());

        if (reflect) {
            amrex::Vector<Reflection> hrefl;
            find_reflections(
                bx, domain, is_periodic, prob_lo, dx, hphi.const_array(),
                m_band, hrefl);
            hrefl.erase(
                std::remove_if(
                    hrefl.begin(), hrefl.end(),
                    [&](const Reflection& rf) {
                        return is_covered(amrex::IntVect(
                            AMREX_D_DECL(rf.iv[0], rf.iv[1], rf.iv[2])));
                    }),
                hrefl.end());
            // Trilinear interpolation at the mirror point needs the cell
            // below and above it
            for (const auto& rf : hrefl) {
                for (int e = 0; e < AMREX_SPACEDIM; ++e) {
                    const amrex::Real xc =
                        prob_lo[e] + ((rf.iv[e] + 0.5_rt) * dx[e]);
                    const int off = static_cast<int>(
                        std::ceil(std::abs(rf.pos[e] - xc) / dx[e]));
                    reflect_ng[e] = amrex::max(reflect_ng[e], off + 1);
                }
            }
            auto& drefl = ld.reflections[mfi.LocalIndex()];
            drefl.resize(hrefl.size());
            amrex::Gpu::copy(
                amrex::Gpu::hostToDevice, hrefl.begin(), hrefl.end(),
                drefl.begin());
            nreflect += static_cast<long>(hrefl.size());
        }
    }
    amrex::Gpu::streamSynchronize();
    const std::string where =
        (nlevels > 1) ? " on level " + std::to_string(lev) : "";
    amrex::ParallelDescriptor::ReduceLongSum(nmarkers);
    amrex::Print() << "DragForcing (uhlmann): " << nmarkers
                   << " Lagrangian markers" << where << std::endl;
    if (log_law && nmarkers > 0) {
        const amrex::Real dxmax = amrex::max(dx[0], amrex::max(dx[1], dx[2]));
        // Order 1: keep the probe outside the kernel support of the forcing
        // point
        const amrex::Real hmin =
            wm_target ? (m_forcing_offset + 1.5_rt) * dxmax : 2.0_rt * dxmax;
        if (m_wall_height < hmin) {
            amrex::Print()
                << "WARNING: wall_model_height " << m_wall_height
                << " m is below " << hmin << " m"
                << (wm_target ? " ((wall_model_forcing_offset + 1.5) grid "
                                "spacings)"
                              : " (two grid spacings)")
                << where << "\n";
        }
    }
    if (reflect) {
        amrex::ParallelDescriptor::ReduceIntMax(reflect_ng, AMREX_SPACEDIM);
        amrex::ParallelDescriptor::ReduceLongSum(nreflect);
        amrex::Print() << "DragForcing (uhlmann): " << nreflect
                       << " solid-extension cells" << where << std::endl;
    }
    ld.reflect_ng = amrex::IntVect(AMREX_D_DECL(
        reflect_ng[0], reflect_ng[1], reflect_ng[2]));
    if (log_law) {
        for (int e = 0; e < AMREX_SPACEDIM; ++e) {
            // The probe stencil reaches the cell above the marker plus
            // ceil(h / dx) cells along the normal
            ld.probe_ng[e] =
                static_cast<int>(std::ceil(m_wall_height / dx[e])) + 2;
        }
    }
    amrex::ParallelDescriptor::ReduceIntMax(marker_ng, AMREX_SPACEDIM);
    ld.marker_ng = amrex::IntVect(
        AMREX_D_DECL(marker_ng[0], marker_ng[1], marker_ng[2]));
    compute_marker_weights(lev);
    ld.built = true;
}

const amrex::iMultiFab& UhlmannForcing::interior_mask(const int lev)
{
    ensure_geometry();
    return m_levels[lev].interior;
}

void UhlmannForcing::compute_marker_weights(const int lev)
{
    auto& ld = m_levels[lev];
    long nmarkers = 0;
    for (const auto& mv : ld.markers) {
        nmarkers += static_cast<long>(mv.size());
    }
    amrex::ParallelDescriptor::ReduceLongSum(nmarkers);
    if (nmarkers == 0) {
        return;
    }

    const auto& geom = m_sim.mesh().Geom(lev);
    const auto& dx = geom.CellSizeArray();
    const auto& prob_lo = geom.ProbLoArray();
    const amrex::Real hvol_inv = 1.0_rt / (dx[0] * dx[1] * dx[2]);
    const auto ktype = m_kernel;
    constexpr int max_sweeps = 50;
    constexpr amrex::Real tol = 1.0e-3_rt;

    // Multiplicative fixed-point iteration eps_k <- eps_k / (A eps)_k. Its
    // iteration matrix I - diag(eps) A has eigenvalues in [0, 1), so it
    // converges and keeps eps positive.
    amrex::MultiFab g(ld.ba, ld.dm, 1, ld.marker_ng);
    amrex::Real res = 0.0_rt;
    amrex::Real eps_min = 0.0_rt;
    amrex::Real eps_max = 0.0_rt;
    int sweep = 0;
    while (sweep < max_sweeps) {
        ++sweep;
        // Spread eps dv / h^3 to the grid
        g.setVal(0.0_rt);
        for (amrex::MFIter mfi(g); mfi.isValid(); ++mfi) {
            const auto& markers = ld.markers[mfi.LocalIndex()];
            const int nm = static_cast<int>(markers.size());
            if (nm == 0) {
                continue;
            }
            const Marker* mptr = markers.data();
            const auto& ga = g.array(mfi);
            amrex::ParallelFor(nm, [=] AMREX_GPU_DEVICE(int m) {
                const Marker& mk = mptr[m];
                amrex::Real w[AMREX_SPACEDIM][stencil_width];
                int i0[AMREX_SPACEDIM];
                for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                    i0[d] = kernel_weights(
                        ktype, mk.fpos[d], prob_lo[d], dx[d], w[d]);
                }
                const amrex::Real s = mk.eps * mk.dv * hvol_inv;
                for (int c = 0; c < stencil_width; ++c) {
                    for (int b = 0; b < stencil_width; ++b) {
                        for (int a = 0; a < stencil_width; ++a) {
                            const amrex::Real wt = w[0][a] * w[1][b] * w[2][c];
                            if (wt <= 0.0_rt) {
                                continue;
                            }
                            amrex::Gpu::Atomic::AddNoRet(
                                &ga(i0[0] + a, i0[1] + b, i0[2] + c), wt * s);
                        }
                    }
                }
            });
        }
        amrex::Gpu::streamSynchronize();
        g.SumBoundary(geom.periodicity());
        g.setBndry(0.0_rt);
        g.FillBoundary(geom.periodicity());

        // Interpolate back to the forcing points and rescale eps
        amrex::ReduceOps<
            amrex::ReduceOpMax, amrex::ReduceOpMin, amrex::ReduceOpMax>
            reduce_op;
        amrex::ReduceData<amrex::Real, amrex::Real, amrex::Real> reduce_data(
            reduce_op);
        for (amrex::MFIter mfi(g); mfi.isValid(); ++mfi) {
            auto& markers = ld.markers[mfi.LocalIndex()];
            const int nm = static_cast<int>(markers.size());
            if (nm == 0) {
                continue;
            }
            Marker* mptr = markers.data();
            const auto& ga = g.const_array(mfi);
            reduce_op.eval(
                nm, reduce_data,
                [=] AMREX_GPU_DEVICE(int m)
                    -> amrex::GpuTuple<amrex::Real, amrex::Real, amrex::Real> {
                    Marker& mk = mptr[m];
                    amrex::Real w[AMREX_SPACEDIM][stencil_width];
                    int i0[AMREX_SPACEDIM];
                    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                        i0[d] = kernel_weights(
                            ktype, mk.fpos[d], prob_lo[d], dx[d], w[d]);
                    }
                    amrex::Real ae = 0.0_rt;
                    for (int c = 0; c < stencil_width; ++c) {
                        for (int b = 0; b < stencil_width; ++b) {
                            for (int a = 0; a < stencil_width; ++a) {
                                const amrex::Real wt =
                                    w[0][a] * w[1][b] * w[2][c];
                                if (wt <= 0.0_rt) {
                                    continue;
                                }
                                ae += wt * ga(i0[0] + a, i0[1] + b, i0[2] + c);
                            }
                        }
                    }
                    const amrex::Real r = std::abs(ae - 1.0_rt);
                    if (ae > constants::TIGHT_TOL) {
                        mk.eps /= ae;
                    }
                    return {r, mk.eps, mk.eps};
                });
        }
        auto rv = reduce_data.value(reduce_op);
        res = amrex::get<0>(rv);
        eps_min = amrex::get<1>(rv);
        eps_max = amrex::get<2>(rv);
        amrex::ParallelDescriptor::ReduceRealMax(res);
        amrex::ParallelDescriptor::ReduceRealMin(eps_min);
        amrex::ParallelDescriptor::ReduceRealMax(eps_max);
        if (res < tol) {
            break;
        }
    }

    const int nlevels = static_cast<int>(m_levels.size());
    const std::string where =
        (nlevels > 1) ? " on level " + std::to_string(lev) : "";
    amrex::Print() << "DragForcing (uhlmann): marker weights eps in ["
                   << eps_min << ", " << eps_max << "], residual " << res
                   << " after " << sweep << " sweep(s)" << where << std::endl;
}

void UhlmannForcing::operator()(
    const int lev, const FieldState fstate, amrex::MultiFab& src_term)
{
    ensure_geometry();
    if (fstate == FieldState::NPH) {
        // Coarser levels receive their force here too: the preliminary
        // velocity solve couples all levels and needs every level's sources
        if (lev == static_cast<int>(m_levels.size()) - 1) {
            compute_force();
        }
    } else {
        amrex::MultiFab::Add(
            src_term, m_levels[lev].force, 0, 0, AMREX_SPACEDIM, 0);
        amrex::MultiFab::Add(
            src_term, m_levels[lev].wall, 0, 0, AMREX_SPACEDIM, 0);
    }
}

void UhlmannForcing::check_diffusion_number() const
{
    const auto& repo = m_sim.repo();
    const bool has_mask = repo.int_field_exists("mask_cell");
    amrex::Real rate = 0.0_rt;
    for (int lev = 0; lev < repo.num_active_levels(); ++lev) {
        const auto dxinv = m_sim.mesh().Geom(lev).InvCellSizeArray();
        const amrex::Real dxinv2_max = amrex::max(
            dxinv[0] * dxinv[0],
            amrex::max(dxinv[1] * dxinv[1], dxinv[2] * dxinv[2]));
        const amrex::MultiFab& mu = repo.get_field("velocity_mueff")(lev);
        const amrex::MultiFab& rho = repo.get_field("density")(lev);
        const auto& mask_arrs =
            has_mask ? repo.get_int_field("mask_cell")(lev).const_arrays()
                     : amrex::MultiArray4<int const>();
        const auto& mu_arrs = mu.const_arrays();
        const auto& rho_arrs = rho.const_arrays();

        rate = amrex::max(
            rate,
            amrex::ParReduce(
                amrex::TypeList<amrex::ReduceOpMax>{},
                amrex::TypeList<amrex::Real>{}, mu, amrex::IntVect(0),
                [=] AMREX_GPU_DEVICE(int box_no, int i, int j, int k)
                    -> amrex::GpuTuple<amrex::Real> {
                    const amrex::Real msk =
                        has_mask ? static_cast<amrex::Real>(
                                       mask_arrs[box_no](i, j, k))
                                 : 1.0_rt;
                    return msk * mu_arrs[box_no](i, j, k) /
                           rho_arrs[box_no](i, j, k) * dxinv2_max;
                }));
    }
    amrex::ParallelAllReduce::Max<amrex::Real>(
        rate, amrex::ParallelContext::CommunicatorSub());

    const amrex::Real diff_number = rate * m_time.delta_t();
    if (diff_number > m_diff_number_warn) {
        amrex::Print()
            << "WARNING: diffusion number " << diff_number << " exceeds "
            << m_diff_number_warn << " (nu * dt * max(1/dx^2)) for "
            << "incflo.diffusion_type=" << m_diff_type
            << " with DragForcing.uhlmann.order = 2. Use a smaller time step.\n";
    }
}

void UhlmannForcing::compute_force()
{
    const auto& repo = m_sim.repo();
    const auto& mesh = m_sim.mesh();
    const int nlevels = static_cast<int>(m_levels.size());
    const amrex::Real dt = m_time.delta_t();
    const auto ktype = m_kernel;

    // The source term interface holds a const CFDSim, but the force goes to
    // the source term of every level and the implicit preliminary velocity
    // needs the ICNS system and its velocity work array
    auto& icns = const_cast<CFDSim&>(m_sim).pde_manager().icns();
    auto& src_term = icns.fields().src_term;

    // The force is recomputed from zero at every call, so restarts and
    // regrids need no force history
    const int step = m_time.time_index();
    if (step != m_force_step) {
        m_force_step = step;
        if (m_diff_number_warn > 0.0_rt) {
            check_diffusion_number();
        }
    }

    const auto& vel = repo.get_field("velocity");
    const auto& rho = repo.get_field("density");
    // Godunov stores a single state for the advection and diffusion terms
    const auto& conv = repo.get_field("velocity_conv_term");
    const auto& diff = repo.get_field("velocity_diff_term");
    const bool has_mask = repo.int_field_exists("mask_cell");
    auto mask_arrays = [&](const int lev) {
        return has_mask ? repo.get_int_field("mask_cell")(lev).const_arrays()
                        : amrex::MultiArray4<int const>();
    };

    int ng_ut = 3;
    for (const auto& ld : m_levels) {
        ng_ut = amrex::max(ng_ut, ld.reflect_ng.max());
        ng_ut = amrex::max(ng_ut, ld.probe_ng.max());
        ng_ut = amrex::max(ng_ut, ld.marker_ng.max());
    }
    // Scratch field over all levels so fine ghost cells can be interpolated
    // from the coarser level
    auto ut = repo.create_scratch_field(AMREX_SPACEDIM, ng_ut, FieldLoc::CELL);
    amrex::Vector<amrex::MultiFab> fsp(nlevels);
    amrex::Vector<amrex::MultiFab> ftot(nlevels);
    for (int lev = 0; lev < nlevels; ++lev) {
        const auto& ld = m_levels[lev];
        (*ut)(lev).setVal(0.0_rt);
        fsp[lev].define(ld.ba, ld.dm, AMREX_SPACEDIM, ld.marker_ng);
        ftot[lev].define(ld.ba, ld.dm, AMREX_SPACEDIM, 0);
        ftot[lev].setVal(0.0_rt);
    }

    // Preliminary velocity, same as predictor_rhs with explicit diffusion
    for (int lev = 0; lev < nlevels; ++lev) {
        const auto& uo_arrs = vel.state(FieldState::Old)(lev).const_arrays();
        const auto& rho_o_arrs = rho.state(FieldState::Old)(lev).const_arrays();
        const auto& rho_n_arrs = rho.state(FieldState::New)(lev).const_arrays();
        const auto& rho_h_arrs = rho.state(FieldState::NPH)(lev).const_arrays();
        const auto& conv_arrs = conv(lev).const_arrays();
        const auto& diff_arrs = diff(lev).const_arrays();
        const auto& mask_arrs = mask_arrays(lev);
        const auto& src_arrs = src_term(lev).const_arrays();
        const auto& ut_arrs = (*ut)(lev).arrays();
        amrex::ParallelFor(
            (*ut)(lev), amrex::IntVect(0), AMREX_SPACEDIM,
            [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k, int n) {
                const amrex::Real msk =
                    has_mask ? static_cast<amrex::Real>(mask_arrs[nbx](i, j, k))
                             : 1.0_rt;
                const amrex::Real rho_n = rho_n_arrs[nbx](i, j, k);
                const amrex::Real rho_h = rho_h_arrs[nbx](i, j, k);
                ut_arrs[nbx](i, j, k, n) =
                    ((rho_o_arrs[nbx](i, j, k) * uo_arrs[nbx](i, j, k, n)) +
                     (msk * dt *
                      (conv_arrs[nbx](i, j, k, n) +
                       diff_arrs[nbx](i, j, k, n) +
                       (rho_h * src_arrs[nbx](i, j, k, n))))) /
                    rho_n;
            });
    }
    amrex::Gpu::streamSynchronize();

    // Add the force increment in fsp to the total and update the
    // preliminary velocity
    auto apply_increment = [&](const int lev) {
        const auto& mask_arrs = mask_arrays(lev);
        const auto& rho_n_arrs = rho.state(FieldState::New)(lev).const_arrays();
        const auto& rho_h_arrs = rho.state(FieldState::NPH)(lev).const_arrays();
        const auto& fsp_arrs = fsp[lev].const_arrays();
        const auto& ftot_arrs = ftot[lev].arrays();
        const auto& ut_arrs = (*ut)(lev).arrays();
        amrex::ParallelFor(
            (*ut)(lev), amrex::IntVect(0), AMREX_SPACEDIM,
            [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k, int n) {
                const amrex::Real msk =
                    has_mask ? static_cast<amrex::Real>(mask_arrs[nbx](i, j, k))
                             : 1.0_rt;
                const amrex::Real df = fsp_arrs[nbx](i, j, k, n);
                ftot_arrs[nbx](i, j, k, n) += df;
                ut_arrs[nbx](i, j, k, n) += msk * dt * rho_h_arrs[nbx](i, j, k) *
                                            df / rho_n_arrs[nbx](i, j, k);
            });
        amrex::Gpu::streamSynchronize();
    };

    // Fill the ghost cells of the preliminary velocity. Coarse-fine ghost
    // cells are interpolated from the next coarser level.
    const amrex::Real fill_time = m_time.new_time();
    auto fill_ut = [&](const int lev) {
        if (lev == 0) {
            (*ut)(lev).FillBoundary(mesh.Geom(lev).periodicity());
        } else {
            ut->fillpatch(lev, fill_time, (*ut)(lev), amrex::IntVect(ng_ut));
        }
    };

    const bool reflect = (m_extension != SolidExtension::None);
    const bool slip = (m_extension == SolidExtension::SlipReflection);
    const bool log_law = (m_wall == WallModel::LogLaw);
    // Order 2 applies the log-law wall stress; order 1 imposes the log-law
    // velocity at the forcing points
    const bool wall_stress = log_law && (m_order == 2);
    const bool wm_target = log_law && (m_order == 1);

    // Add the log-law wall acceleration of level lev to the preliminary
    // velocity. Only used when the explicit predictor is selected.
    auto apply_wall = [&](const int lev) {
        const auto& mask_arrs = mask_arrays(lev);
        const auto& rho_n_arrs = rho.state(FieldState::New)(lev).const_arrays();
        const auto& rho_h_arrs = rho.state(FieldState::NPH)(lev).const_arrays();
        const auto& wall_arrs = m_levels[lev].wall.const_arrays();
        const auto& ut_arrs = (*ut)(lev).arrays();
        amrex::ParallelFor(
            (*ut)(lev), amrex::IntVect(0), AMREX_SPACEDIM,
            [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k, int n) {
                const amrex::Real msk =
                    has_mask ? static_cast<amrex::Real>(mask_arrs[nbx](i, j, k))
                             : 1.0_rt;
                ut_arrs[nbx](i, j, k, n) +=
                    msk * dt * rho_h_arrs[nbx](i, j, k) *
                    wall_arrs[nbx](i, j, k, n) / rho_n_arrs[nbx](i, j, k);
            });
        amrex::Gpu::streamSynchronize();
    };

    // Log-law wall shear stress from the explicit preliminary velocity,
    // sampled at height h above each marker. With tau_w / rho = u_tau^2 and
    // u_tau = kappa |u_t| / ln(h / z0), the wall acceleration is
    // -(kappa / ln(h / z0))^2 |u_t| u_t, spread to the fluid-side cells of
    // the kernel stencil. It is stored apart from the direct force and does
    // not enter the force that the markers impose.
    auto wall_shear = [&](const int lev) {
        const auto& geom = mesh.Geom(lev);
        const auto& dx = geom.CellSizeArray();
        const auto& prob_lo = geom.ProbLoArray();
        const amrex::Real hvol_inv = 1.0_rt / (dx[0] * dx[1] * dx[2]);
        const amrex::Real h = m_wall_height;
        const amrex::Real kappa = m_kappa;
        auto& u_lev = (*ut)(lev);

        fill_ut(lev);
        fsp[lev].setVal(0.0_rt);
        for (amrex::MFIter mfi(u_lev); mfi.isValid(); ++mfi) {
            const auto& markers = m_levels[lev].markers[mfi.LocalIndex()];
            const int nm = static_cast<int>(markers.size());
            if (nm == 0) {
                continue;
            }
            const Marker* mptr = markers.data();
            const auto& u = u_lev.const_array(mfi);
            const auto& f = fsp[lev].array(mfi);
            amrex::ParallelFor(nm, [=] AMREX_GPU_DEVICE(int m) {
                const Marker& mk = mptr[m];

                // Velocity at the probe point
                amrex::Real xp[AMREX_SPACEDIM];
                for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                    xp[d] = mk.pos[d] + (h * mk.nrm[d]);
                }
                amrex::Real up[AMREX_SPACEDIM];
                probe_velocity(u, xp, prob_lo, dx, up);

                // Tangential part of the probe velocity
                amrex::Real un = 0.0_rt;
                for (int n = 0; n < AMREX_SPACEDIM; ++n) {
                    un += up[n] * mk.nrm[n];
                }
                amrex::Real utan[AMREX_SPACEDIM];
                amrex::Real umag2 = 0.0_rt;
                for (int n = 0; n < AMREX_SPACEDIM; ++n) {
                    utan[n] = up[n] - (un * mk.nrm[n]);
                    umag2 += utan[n] * utan[n];
                }

                // Wall acceleration of the patch of area ds, opposing u_t.
                // The spread uses hvol_inv as for the direct force, so the
                // grid integral is the wall stress times the patch area.
                const amrex::Real coef =
                    log_law_coef(std::sqrt(umag2), kappa, h, mk.z0) * mk.ds *
                    hvol_inv;

                // Spread to fluid-side cells only: the solid extension would
                // overwrite the share spread into the solid shell
                amrex::Real w[stencil_width][stencil_width][stencil_width];
                int i0[AMREX_SPACEDIM];
                fluid_side_weights(ktype, mk, prob_lo, dx, w, i0);
                for (int c = 0; c < stencil_width; ++c) {
                    for (int b = 0; b < stencil_width; ++b) {
                        for (int a = 0; a < stencil_width; ++a) {
                            const amrex::Real wt = w[c][b][a];
                            if (wt <= 0.0_rt) {
                                continue;
                            }
                            for (int n = 0; n < AMREX_SPACEDIM; ++n) {
                                amrex::Gpu::Atomic::AddNoRet(
                                    &f(i0[0] + a, i0[1] + b, i0[2] + c, n),
                                    wt * coef * utan[n]);
                            }
                        }
                    }
                }
            });
        }
        amrex::Gpu::streamSynchronize();
        fsp[lev].SumBoundary(geom.periodicity());
        amrex::MultiFab::Copy(
            m_levels[lev].wall, fsp[lev], 0, 0, AMREX_SPACEDIM, 0);
    };

    if (wall_stress) {
        for (int lev = 0; lev < nlevels; ++lev) {
            wall_shear(lev);
        }
        for (int lev = nlevels - 1; lev > 0; --lev) {
            amrex::average_down(
                m_levels[lev].wall, m_levels[lev - 1].wall, 0, AMREX_SPACEDIM,
                mesh.refRatio(lev - 1));
        }
        for (int lev = 0; lev < nlevels; ++lev) {
            apply_wall(lev);
        }
    }

    // Implicit preliminary velocity. Solves
    // (rho^{n+1} - theta dt div(mu grad)) u = rhs with the solver's own
    // diffusion operator and composite multilevel linear solver, so the
    // marker interpolation sees the velocity the solver will produce. The
    // velocity field's new state is the solver's work array; it is saved and
    // restored around the solve.
    const bool implicit_pred = (m_theta > 0.0_rt);
    if (implicit_pred) {
        const amrex::Real theta = m_theta;
        auto& unew = icns.fields().field;
        amrex::Vector<amrex::MultiFab> saved(nlevels);
        for (int lev = 0; lev < nlevels; ++lev) {
            const amrex::IntVect ng_new = unew(lev).nGrowVect();
            saved[lev].define(
                m_levels[lev].ba, m_levels[lev].dm, AMREX_SPACEDIM, ng_new);
            amrex::MultiFab::Copy(
                saved[lev], unew(lev), 0, 0, AMREX_SPACEDIM, ng_new);

            // Same right-hand side as predictor_rhs, divided by rho^{n+1}
            const auto& uo_arrs = vel.state(FieldState::Old)(lev).const_arrays();
            const auto& rho_o_arrs =
                rho.state(FieldState::Old)(lev).const_arrays();
            const auto& rho_n_arrs =
                rho.state(FieldState::New)(lev).const_arrays();
            const auto& rho_h_arrs =
                rho.state(FieldState::NPH)(lev).const_arrays();
            const auto& conv_arrs = conv(lev).const_arrays();
            const auto& diff_arrs = diff(lev).const_arrays();
            const auto& mask_arrs = mask_arrays(lev);
            const auto& src_arrs = src_term(lev).const_arrays();
            const auto& wall_arrs = m_levels[lev].wall.const_arrays();
            const auto& un_arrs = unew(lev).arrays();
            amrex::ParallelFor(
                unew(lev), amrex::IntVect(0), AMREX_SPACEDIM,
                [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k, int n) {
                    const amrex::Real msk =
                        has_mask
                            ? static_cast<amrex::Real>(mask_arrs[nbx](i, j, k))
                            : 1.0_rt;
                    un_arrs[nbx](i, j, k, n) =
                        ((rho_o_arrs[nbx](i, j, k) * uo_arrs[nbx](i, j, k, n)) +
                         (msk * dt *
                          (conv_arrs[nbx](i, j, k, n) +
                           ((1.0_rt - theta) * diff_arrs[nbx](i, j, k, n)) +
                           (rho_h_arrs[nbx](i, j, k) *
                            (src_arrs[nbx](i, j, k, n) +
                             wall_arrs[nbx](i, j, k, n)))))) /
                        rho_n_arrs[nbx](i, j, k);
                });
        }
        amrex::Gpu::streamSynchronize();

        icns.solve(theta * dt);

        for (int lev = 0; lev < nlevels; ++lev) {
            amrex::MultiFab::Copy((*ut)(lev), unew(lev), 0, 0, AMREX_SPACEDIM, 0);
            amrex::Gpu::streamSynchronize();
            amrex::MultiFab::Copy(
                unew(lev), saved[lev], 0, 0, AMREX_SPACEDIM,
                saved[lev].nGrowVect());
        }
    }

    // Direct forcing of the solid shell of level lev to the reflection of
    // the preliminary velocity at the image points
    auto reflection_forcing = [&](const int lev) {
        const auto& geom = mesh.Geom(lev);
        const auto& dx = geom.CellSizeArray();
        const auto& prob_lo = geom.ProbLoArray();
        const amrex::Box& domain = geom.Domain();
        amrex::GpuArray<int, AMREX_SPACEDIM> dlo;
        amrex::GpuArray<int, AMREX_SPACEDIM> dhi;
        amrex::GpuArray<int, AMREX_SPACEDIM> is_periodic;
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            dlo[d] = domain.smallEnd(d);
            dhi[d] = domain.bigEnd(d);
            is_periodic[d] = geom.isPeriodic(d) ? 1 : 0;
        }
        const auto& mask_arrs = mask_arrays(lev);
        const auto& rho_n_arrs = rho.state(FieldState::New)(lev).const_arrays();
        const auto& rho_h_arrs = rho.state(FieldState::NPH)(lev).const_arrays();
        auto& u_lev = (*ut)(lev);

        fill_ut(lev);
        fsp[lev].setVal(0.0_rt);
        for (amrex::MFIter mfi(u_lev); mfi.isValid(); ++mfi) {
            const auto& refl = m_levels[lev].reflections[mfi.LocalIndex()];
            const int nr = static_cast<int>(refl.size());
            if (nr == 0) {
                continue;
            }
            const Reflection* rptr = refl.data();
            const int nbx = mfi.LocalIndex();
            const auto& u = u_lev.const_array(mfi);
            const auto& f = fsp[lev].array(mfi);
            amrex::ParallelFor(nr, [=] AMREX_GPU_DEVICE(int r) {
                const Reflection& rf = rptr[r];
                const int i = rf.iv[0];
                const int j = rf.iv[1];
                const int k = rf.iv[2];
                if (has_mask && mask_arrs[nbx](i, j, k) == 0) {
                    return;
                }
                int i0[AMREX_SPACEDIM];
                amrex::Real fr[AMREX_SPACEDIM];
                for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                    const amrex::Real s =
                        ((rf.pos[d] - prob_lo[d]) / dx[d]) - 0.5_rt;
                    const amrex::Real fl = std::floor(s);
                    i0[d] = static_cast<int>(fl);
                    fr[d] = s - fl;
                }
                amrex::Real um[AMREX_SPACEDIM] = {0.0_rt};
                for (int c = 0; c < 2; ++c) {
                    for (int b = 0; b < 2; ++b) {
                        for (int a = 0; a < 2; ++a) {
                            const int off[AMREX_SPACEDIM] = {a, b, c};
                            int idx[AMREX_SPACEDIM];
                            amrex::Real wt = 1.0_rt;
                            for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                                idx[d] = i0[d] + off[d];
                                if (is_periodic[d] == 0) {
                                    idx[d] = amrex::max(
                                        dlo[d], amrex::min(dhi[d], idx[d]));
                                }
                                wt *=
                                    (off[d] == 1) ? fr[d] : (1.0_rt - fr[d]);
                            }
                            for (int n = 0; n < AMREX_SPACEDIM; ++n) {
                                um[n] += wt * u(idx[0], idx[1], idx[2], n);
                            }
                        }
                    }
                }
                const amrex::Real scale = rho_n_arrs[nbx](i, j, k) /
                                          (dt * rho_h_arrs[nbx](i, j, k));
                // Odd reflection drives the tangential shell velocity to
                // -ratio times the tangential part of u_m. Slip reflection
                // keeps the tangential part of u_m and reverses and scales
                // its normal part.
                amrex::Real us[AMREX_SPACEDIM];
                for (int n = 0; n < AMREX_SPACEDIM; ++n) {
                    us[n] = u(i, j, k, n);
                }
                amrex::Real target[AMREX_SPACEDIM];
                if (slip) {
                    slip_target(um, rf.nrm, target, rf.ratio);
                } else {
                    noslip_target(um, us, rf.nrm, target, rf.ratio);
                }
                for (int n = 0; n < AMREX_SPACEDIM; ++n) {
                    f(i, j, k, n) = (target[n] - us[n]) * scale;
                }
            });
        }
        amrex::Gpu::streamSynchronize();
        apply_increment(lev);
    };

    // Interpolate the preliminary velocity of level lev to its forcing points
    // and, if apply, spread the direct force back to the grid. Returns the
    // largest velocity error at the forcing points before the correction.
    const amrex::Real wall_height = m_wall_height;
    auto marker_forcing = [&](const int lev, const bool apply) {
        const auto& geom = mesh.Geom(lev);
        const auto& dx = geom.CellSizeArray();
        const auto& prob_lo = geom.ProbLoArray();
        const amrex::Real hvol_inv = 1.0_rt / (dx[0] * dx[1] * dx[2]);
        const amrex::Real h = wall_height;
        auto& u_lev = (*ut)(lev);

        fill_ut(lev);
        fsp[lev].setVal(0.0_rt);
        amrex::ReduceOps<amrex::ReduceOpMax> reduce_op;
        amrex::ReduceData<amrex::Real> reduce_data(reduce_op);
        for (amrex::MFIter mfi(u_lev); mfi.isValid(); ++mfi) {
            const auto& markers = m_levels[lev].markers[mfi.LocalIndex()];
            const int nm = static_cast<int>(markers.size());
            if (nm == 0) {
                continue;
            }
            const Marker* mptr = markers.data();
            const auto& u = u_lev.const_array(mfi);
            const auto& f = fsp[lev].array(mfi);
            reduce_op.eval(
                nm, reduce_data,
                [=] AMREX_GPU_DEVICE(int m) -> amrex::GpuTuple<amrex::Real> {
                    const Marker& mk = mptr[m];
                    amrex::Real w[AMREX_SPACEDIM][stencil_width];
                    int i0[AMREX_SPACEDIM];
                    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                        i0[d] = kernel_weights(
                            ktype, mk.fpos[d], prob_lo[d], dx[d], w[d]);
                    }

                    // Interpolate the preliminary velocity (Uhlmann Eq. 9a)
                    amrex::Real um[AMREX_SPACEDIM] = {0.0_rt};
                    for (int c = 0; c < stencil_width; ++c) {
                        for (int b = 0; b < stencil_width; ++b) {
                            for (int a = 0; a < stencil_width; ++a) {
                                const amrex::Real wt =
                                    w[0][a] * w[1][b] * w[2][c];
                                if (wt <= 0.0_rt) {
                                    continue;
                                }
                                for (int n = 0; n < AMREX_SPACEDIM; ++n) {
                                    um[n] += wt * u(i0[0] + a, i0[1] + b,
                                                    i0[2] + c, n);
                                }
                            }
                        }
                    }

                    // Velocity to impose: zero for a stationary no-slip
                    // wall; the log-law velocity at the forcing point for the
                    // order-1 wall model; the tangential part of u_m (only
                    // the normal velocity is forced) for the order-2 model,
                    // whose wall shear comes from the wall stress
                    amrex::Real target[AMREX_SPACEDIM] = {0.0_rt};
                    if (wm_target) {
                        amrex::Real xp[AMREX_SPACEDIM];
                        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                            xp[d] = mk.pos[d] + (h * mk.nrm[d]);
                        }
                        amrex::Real up[AMREX_SPACEDIM];
                        probe_velocity(u, xp, prob_lo, dx, up);
                        log_law_target(up, mk.nrm, mk.dist, h, mk.z0, target);
                    } else if (log_law) {
                        amrex::Real un = 0.0_rt;
                        for (int n = 0; n < AMREX_SPACEDIM; ++n) {
                            un += um[n] * mk.nrm[n];
                        }
                        for (int n = 0; n < AMREX_SPACEDIM; ++n) {
                            target[n] = um[n] - (un * mk.nrm[n]);
                        }
                    }
                    amrex::Real err2 = 0.0_rt;
                    for (int n = 0; n < AMREX_SPACEDIM; ++n) {
                        err2 += (target[n] - um[n]) * (target[n] - um[n]);
                    }
                    if (!apply) {
                        return {std::sqrt(err2)};
                    }

                    // Direct force (Eq. 9b) spread (Eq. 9c) with the
                    // weighted marker volume
                    const amrex::Real vol = mk.eps * mk.dv * hvol_inv / dt;
                    amrex::Real fm[AMREX_SPACEDIM];
                    for (int n = 0; n < AMREX_SPACEDIM; ++n) {
                        fm[n] = (target[n] - um[n]) * vol;
                    }
                    for (int c = 0; c < stencil_width; ++c) {
                        for (int b = 0; b < stencil_width; ++b) {
                            for (int a = 0; a < stencil_width; ++a) {
                                const amrex::Real wt =
                                    w[0][a] * w[1][b] * w[2][c];
                                if (wt <= 0.0_rt) {
                                    continue;
                                }
                                for (int n = 0; n < AMREX_SPACEDIM; ++n) {
                                    amrex::Gpu::Atomic::AddNoRet(
                                        &f(i0[0] + a, i0[1] + b, i0[2] + c,
                                           n),
                                        wt * fm[n]);
                                }
                            }
                        }
                    }
                    return {std::sqrt(err2)};
                });
        }
        // No markers on this rank leaves the lowest value of the reduction
        const amrex::Real err = amrex::max(
            0.0_rt, amrex::get<0>(reduce_data.value(reduce_op)));
        if (apply) {
            // Spread contributions in ghost cells outside the level's grids
            // are dropped; keep the surface away from coarse-fine boundaries
            fsp[lev].SumBoundary(geom.periodicity());
            apply_increment(lev);
        }
        return err;
    };

    // Levels are forced coarse to fine so the fine ghost cells see the
    // forced coarse velocity
    amrex::Vector<amrex::Real> err_first(nlevels, 0.0_rt);
    for (int iter = 0; iter < m_iterations; ++iter) {
        if (reflect) {
            for (int lev = 0; lev < nlevels; ++lev) {
                reflection_forcing(lev);
            }
        }
        for (int lev = 0; lev < nlevels; ++lev) {
            const amrex::Real err = marker_forcing(lev, true);
            if (iter == 0) {
                err_first[lev] = err;
            }
        }
    }
    if (m_verbose > 0) {
        for (int lev = 0; lev < nlevels; ++lev) {
            amrex::Real errs[2] = {err_first[lev], marker_forcing(lev, false)};
            amrex::ParallelDescriptor::ReduceRealMax(errs, 2);
            const amrex::Real fmax = ftot[lev].norminf(0, AMREX_SPACEDIM);
            amrex::Print() << "DragForcing (uhlmann): level " << lev
                           << " marker velocity error " << errs[0] << " -> "
                           << errs[1] << " m/s after " << m_iterations
                           << " iteration(s), max |F| = " << fmax
                           << " m/s^2\n";
        }
    }

    // Covered cells take the average of the finer level's force, consistent
    // with the averaged-down velocity
    for (int lev = nlevels - 1; lev > 0; --lev) {
        amrex::average_down(
            ftot[lev], ftot[lev - 1], 0, AMREX_SPACEDIM,
            mesh.refRatio(lev - 1));
    }

    // The force is recomputed every step and not accumulated, so the forcing
    // points carry an O(dt) error from the projection that follows
    for (int lev = 0; lev < nlevels; ++lev) {
        amrex::MultiFab::Copy(
            m_levels[lev].force, ftot[lev], 0, 0, AMREX_SPACEDIM, 0);
        amrex::MultiFab::Add(src_term(lev), ftot[lev], 0, 0, AMREX_SPACEDIM, 0);
        amrex::MultiFab::Add(
            src_term(lev), m_levels[lev].wall, 0, 0, AMREX_SPACEDIM, 0);
    }
}

} // namespace kynema_sgf::pde::icns::uhlmann
