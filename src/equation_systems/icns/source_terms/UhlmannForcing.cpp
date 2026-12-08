#include "src/equation_systems/icns/source_terms/UhlmannForcing.H"
#include "src/physics/multiphase/ChannelBuilder.H"
#include "src/CFDSim.H"
#include "src/utilities/constants.H"
#include "AMReX_ParmParse.H"
#include "AMReX_ParallelDescriptor.H"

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
            }
            mk.pos[d] += t * dx[d];
            // Surface area per marker is prod_{e!=d} h_e / |n_d|
            mk.dv = cell_vol * nmag / std::abs(n[d]);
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
        Reflection rf{};
        for (int e = 0; e < AMREX_SPACEDIM; ++e) {
            rf.iv[e] = iv[e];
            rf.pos[e] =
                prob_lo[e] + ((iv[e] + 0.5_rt) * dx[e]) - (2.0_rt * p * nrm[e]);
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
    pp.query("accumulate_force", m_accumulate);
    pp.query("interior_band", m_band);
    std::string ext = "none";
    pp.query("solid_treatment", ext);
    ext = amrex::toLower(ext);
    if (ext == "none") {
        m_extension = SolidExtension::None;
    } else if (ext == "odd_reflection") {
        m_extension = SolidExtension::OddReflection;
    } else {
        amrex::Abort(
            "DragForcing.uhlmann.solid_treatment must be none or "
            "odd_reflection, not " +
            ext);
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

    // The odd-reflection preliminary velocity uses the same theta-weighted
    // diffusion as the solver.
    int diffusion_type = 1;
    pp_incflo.query("diffusion_type", diffusion_type);
    if (m_extension == SolidExtension::OddReflection) {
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
    if (m_sim.mesh().finestLevel() > 0) {
        amrex::Abort(
            "DragForcing.ib_method = uhlmann supports a single level only");
    }
}

void UhlmannForcing::compute_signed_distance(amrex::MultiFab& phi) const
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
            0, phi);
    } else {
        if (!m_sim.repo().field_exists("terrain_height")) {
            amrex::Abort("DragForcing.uhlmann.geometry = terrain needs terrain_height");
        }
        const auto& geom = m_sim.mesh().Geom(0);
        const auto& dx = geom.CellSizeArray();
        const auto& prob_lo = geom.ProbLoArray();
        const auto& eta_arrs =
            m_sim.repo().get_field("terrain_height")(0).const_arrays();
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
    phi.FillBoundary(m_sim.mesh().Geom(0).periodicity());
}

void UhlmannForcing::ensure_geometry(const amrex::MultiFab& src_term)
{
    if (m_built && src_term.boxArray() == m_ba &&
        src_term.DistributionMap() == m_dm) {
        return;
    }
    if (!m_checked) {
        check_inputs();
        m_checked = true;
    }

    m_ba = src_term.boxArray();
    m_dm = src_term.DistributionMap();
    const auto& geom = m_sim.mesh().Geom(0);
    const amrex::Box& domain = geom.Domain();
    const auto& dx = geom.CellSizeArray();
    const auto& prob_lo = geom.ProbLoArray();
    amrex::GpuArray<int, AMREX_SPACEDIM> is_periodic;
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        is_periodic[d] = geom.isPeriodic(d) ? 1 : 0;
    }

    amrex::MultiFab phi(m_ba, m_dm, 1, 1);
    compute_signed_distance(phi);

    m_interior.define(m_ba, m_dm, 1, 0);
    m_force.define(m_ba, m_dm, AMREX_SPACEDIM, 0);
    m_force_prev.define(m_ba, m_dm, AMREX_SPACEDIM, 0);
    m_force.setVal(0.0_rt);
    m_force_prev.setVal(0.0_rt);
    m_force_step = -1;
    m_markers.clear();
    m_markers.resize(phi.local_size());
    m_reflections.clear();
    m_reflections.resize(phi.local_size());
    const bool reflect = (m_extension == SolidExtension::OddReflection);
    int reflect_ng[AMREX_SPACEDIM] = {0};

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
            m_interior[mfi].dataPtr(), hmask.dataPtr(),
            hmask.size() * sizeof(int));

        amrex::Vector<Marker> hmarkers;
        find_markers(
            bx, domain, is_periodic, prob_lo, dx, hphi.const_array(),
            hmarkers);
        auto& dmarkers = m_markers[mfi.LocalIndex()];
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
            auto& drefl = m_reflections[mfi.LocalIndex()];
            drefl.resize(hrefl.size());
            amrex::Gpu::copy(
                amrex::Gpu::hostToDevice, hrefl.begin(), hrefl.end(),
                drefl.begin());
            nreflect += static_cast<long>(hrefl.size());
        }
    }
    amrex::Gpu::streamSynchronize();
    amrex::ParallelDescriptor::ReduceLongSum(nmarkers);
    amrex::Print() << "DragForcing (uhlmann): " << nmarkers
                   << " Lagrangian markers" << std::endl;
    if (reflect) {
        amrex::ParallelDescriptor::ReduceIntMax(reflect_ng, AMREX_SPACEDIM);
        amrex::ParallelDescriptor::ReduceLongSum(nreflect);
        amrex::Print() << "DragForcing (uhlmann): " << nreflect
                       << " odd-reflection solid cells" << std::endl;
    }
    m_reflect_ng = amrex::IntVect(AMREX_D_DECL(
        reflect_ng[0], reflect_ng[1], reflect_ng[2]));
    m_built = true;
}

const amrex::iMultiFab&
UhlmannForcing::interior_mask(const amrex::MultiFab& src_term)
{
    ensure_geometry(src_term);
    return m_interior;
}

void UhlmannForcing::operator()(
    const int lev, const FieldState fstate, amrex::MultiFab& src_term)
{
    if (lev > 0) {
        amrex::Abort(
            "DragForcing.ib_method = uhlmann supports a single level only");
    }
    ensure_geometry(src_term);
    if (fstate == FieldState::NPH) {
        compute_force(src_term);
    } else {
        amrex::MultiFab::Add(src_term, m_force, 0, 0, AMREX_SPACEDIM, 0);
    }
}

void UhlmannForcing::check_diffusion_number() const
{
    const auto& repo = m_sim.repo();
    const auto dxinv = m_sim.mesh().Geom(0).InvCellSizeArray();
    const amrex::Real dxinv2_max = amrex::max(
        dxinv[0] * dxinv[0],
        amrex::max(dxinv[1] * dxinv[1], dxinv[2] * dxinv[2]));
    const amrex::MultiFab& mu = repo.get_field("velocity_mueff")(0);
    const amrex::MultiFab& rho = repo.get_field("density")(0);
    const bool has_mask = repo.int_field_exists("mask_cell");
    const auto& mask_arrs = has_mask
                                ? repo.get_int_field("mask_cell")(0).const_arrays()
                                : amrex::MultiArray4<int const>();
    const auto& mu_arrs = mu.const_arrays();
    const auto& rho_arrs = rho.const_arrays();

    amrex::Real rate = 0.0_rt;
    rate += amrex::ParReduce(
        amrex::TypeList<amrex::ReduceOpMax>{},
        amrex::TypeList<amrex::Real>{}, mu, amrex::IntVect(0),
        [=] AMREX_GPU_DEVICE(int box_no, int i, int j, int k)
            -> amrex::GpuTuple<amrex::Real> {
            const amrex::Real msk =
                has_mask ? static_cast<amrex::Real>(mask_arrs[box_no](i, j, k))
                         : 1.0_rt;
            return msk * mu_arrs[box_no](i, j, k) /
                   rho_arrs[box_no](i, j, k) * dxinv2_max;
        });
    amrex::ParallelAllReduce::Max<amrex::Real>(
        rate, amrex::ParallelContext::CommunicatorSub());

    const amrex::Real diff_number = rate * m_time.delta_t();
    if (diff_number > m_diff_number_warn) {
        amrex::Print()
            << "WARNING: diffusion number " << diff_number << " exceeds "
            << m_diff_number_warn << " (nu * dt * max(1/dx^2)) for "
            << "incflo.diffusion_type=" << m_diff_type
            << " with odd_reflection. Use a smaller time step.\n";
    }
}

void UhlmannForcing::compute_force(amrex::MultiFab& src_term)
{
    const auto& repo = m_sim.repo();
    const auto& geom = m_sim.mesh().Geom(0);
    const auto& dx = geom.CellSizeArray();
    const auto& prob_lo = geom.ProbLoArray();
    const amrex::Real dt = m_time.delta_t();
    const auto ktype = m_kernel;

    // The force from the previous time step is the starting point when
    // accumulating. Repeated NPH calls within a step start from the same one.
    const int step = m_time.time_index();
    if (step != m_force_step) {
        amrex::MultiFab::Copy(m_force_prev, m_force, 0, 0, AMREX_SPACEDIM, 0);
        m_force_step = step;
        if (m_diff_number_warn > 0.0_rt) {
            check_diffusion_number();
        }
    }

    const auto& vel = repo.get_field("velocity");
    const auto& rho = repo.get_field("density");
    const auto& uo_arrs = vel.state(FieldState::Old)(0).const_arrays();
    const auto& rho_o_arrs = rho.state(FieldState::Old)(0).const_arrays();
    const auto& rho_n_arrs = rho.state(FieldState::New)(0).const_arrays();
    const auto& rho_h_arrs = rho.state(FieldState::NPH)(0).const_arrays();
    // Godunov stores a single state for the advection and diffusion terms
    const auto& conv_arrs =
        repo.get_field("velocity_conv_term")(0).const_arrays();
    const auto& diff_arrs =
        repo.get_field("velocity_diff_term")(0).const_arrays();
    const bool has_mask = repo.int_field_exists("mask_cell");
    const auto& mask_arrs = has_mask
                                ? repo.get_int_field("mask_cell")(0).const_arrays()
                                : amrex::MultiArray4<int const>();
    const auto& src_arrs = src_term.arrays();
    const auto& fprev_arrs = m_force_prev.const_arrays();
    const amrex::Real acc = m_accumulate ? 1.0_rt : 0.0_rt;

    constexpr int ng = 3;
    amrex::MultiFab ut(
        m_ba, m_dm, AMREX_SPACEDIM, amrex::max(amrex::IntVect(ng), m_reflect_ng));
    amrex::MultiFab fsp(m_ba, m_dm, AMREX_SPACEDIM, ng);
    amrex::MultiFab ftot(m_ba, m_dm, AMREX_SPACEDIM, 0);
    ut.setVal(0.0_rt);
    const auto& ut_arrs = ut.arrays();
    const auto& ftot_arrs = ftot.arrays();
    const auto& fsp_arrs = fsp.const_arrays();

    // Preliminary velocity, same as predictor_rhs with explicit diffusion
    amrex::ParallelFor(
        ut, amrex::IntVect(0), AMREX_SPACEDIM,
        [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k, int n) {
            const amrex::Real msk =
                has_mask ? static_cast<amrex::Real>(mask_arrs[nbx](i, j, k))
                         : 1.0_rt;
            const amrex::Real rho_n = rho_n_arrs[nbx](i, j, k);
            const amrex::Real rho_h = rho_h_arrs[nbx](i, j, k);
            const amrex::Real f0 = acc * fprev_arrs[nbx](i, j, k, n);
            ut_arrs[nbx](i, j, k, n) =
                ((rho_o_arrs[nbx](i, j, k) * uo_arrs[nbx](i, j, k, n)) +
                 (msk * dt *
                  (conv_arrs[nbx](i, j, k, n) + diff_arrs[nbx](i, j, k, n) +
                   (rho_h * (src_arrs[nbx](i, j, k, n) + f0))))) /
                rho_n;
            ftot_arrs[nbx](i, j, k, n) = f0;
        });
    amrex::Gpu::streamSynchronize();

    const amrex::Real hvol_inv =
        1.0_rt / (AMREX_D_TERM(dx[0], *dx[1], *dx[2]));

    // Add the force increment in fsp to the total and update the
    // preliminary velocity
    auto apply_increment = [&]() {
        amrex::ParallelFor(
            ut, amrex::IntVect(0), AMREX_SPACEDIM,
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

    const bool reflect = (m_extension == SolidExtension::OddReflection);
    const amrex::Box& domain = geom.Domain();
    amrex::GpuArray<int, AMREX_SPACEDIM> dlo;
    amrex::GpuArray<int, AMREX_SPACEDIM> dhi;
    amrex::GpuArray<int, AMREX_SPACEDIM> is_periodic;
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        dlo[d] = domain.smallEnd(d);
        dhi[d] = domain.bigEnd(d);
        is_periodic[d] = geom.isPeriodic(d) ? 1 : 0;
    }

    // Implicit preliminary velocity. Solves
    // (rho^{n+1} - theta dt div(mu grad)) u = rhs with Jacobi sweeps, using the
    // same theta as the solver's diffusion step, so the marker interpolation
    // sees a velocity with the solver's diffusion treatment. The accumulated
    // force is added after the solve.
    const bool implicit_pred = (m_theta > 0.0_rt);
    amrex::MultiFab mu1(m_ba, m_dm, 1, implicit_pred ? 1 : 0);
    if (implicit_pred) {
        amrex::MultiFab::Copy(
            mu1, repo.get_field("velocity_mueff")(0), 0, 0, 1, 0);
        mu1.FillBoundary(geom.periodicity());
    }
    if (implicit_pred) {
        constexpr int jacobi_sweeps = 8;
        const amrex::Real theta = m_theta;
        const amrex::Real th_dt = theta * dt;

        amrex::MultiFab rhs(m_ba, m_dm, AMREX_SPACEDIM, 0);
        const auto& rhs_arrs = rhs.arrays();
        amrex::ParallelFor(
            rhs, amrex::IntVect(0), AMREX_SPACEDIM,
            [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k, int n) {
                const amrex::Real msk =
                    has_mask ? static_cast<amrex::Real>(mask_arrs[nbx](i, j, k))
                             : 1.0_rt;
                rhs_arrs[nbx](i, j, k, n) =
                    (rho_o_arrs[nbx](i, j, k) * uo_arrs[nbx](i, j, k, n)) +
                    (msk * dt *
                     (conv_arrs[nbx](i, j, k, n) +
                      ((1.0_rt - theta) * diff_arrs[nbx](i, j, k, n)) +
                      (rho_h_arrs[nbx](i, j, k) * src_arrs[nbx](i, j, k, n))));
            });
        amrex::Gpu::streamSynchronize();

        // Initial guess: explicit update of the old velocity
        amrex::MultiFab xa(m_ba, m_dm, AMREX_SPACEDIM, 1);
        amrex::MultiFab xb(m_ba, m_dm, AMREX_SPACEDIM, 1);
        {
            const auto& xa_arrs = xa.arrays();
            amrex::ParallelFor(
                xa, amrex::IntVect(0), AMREX_SPACEDIM,
                [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k, int n) {
                    xa_arrs[nbx](i, j, k, n) =
                        rhs_arrs[nbx](i, j, k, n) / rho_n_arrs[nbx](i, j, k);
                });
            amrex::Gpu::streamSynchronize();
        }

        amrex::MultiFab* cur = &xa;
        amrex::MultiFab* nxt = &xb;
        const auto& mu_arrs = mu1.const_arrays();
        for (int sw = 0; sw < jacobi_sweeps; ++sw) {
            cur->FillBoundary(geom.periodicity());
            const auto& xo = cur->const_arrays();
            const auto& xn = nxt->arrays();
            amrex::ParallelFor(
                *nxt, amrex::IntVect(0), AMREX_SPACEDIM,
                [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k, int n) {
                    if (has_mask && mask_arrs[nbx](i, j, k) == 0) {
                        xn[nbx](i, j, k, n) = xo[nbx](i, j, k, n);
                        return;
                    }
                    const amrex::Real muc = mu_arrs[nbx](i, j, k);
                    amrex::Real diag = rho_n_arrs[nbx](i, j, k);
                    amrex::Real off = rhs_arrs[nbx](i, j, k, n);
                    // Off-diagonal and diagonal parts of -theta dt div(mu
                    // grad); neighbours outside a non-periodic domain are
                    // skipped (zero flux)
                    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                        for (int side = -1; side <= 1; side += 2) {
                            int q[AMREX_SPACEDIM] = {i, j, k};
                            q[d] += side;
                            if ((is_periodic[d] == 0) &&
                                ((q[d] < dlo[d]) || (q[d] > dhi[d]))) {
                                continue;
                            }
                            const amrex::Real coef =
                                th_dt * 0.5_rt *
                                (muc + mu_arrs[nbx](q[0], q[1], q[2])) /
                                (dx[d] * dx[d]);
                            diag += coef;
                            off += coef * xo[nbx](q[0], q[1], q[2], n);
                        }
                    }
                    xn[nbx](i, j, k, n) = off / diag;
                });
            amrex::Gpu::streamSynchronize();
            std::swap(cur, nxt);
        }

        // Preliminary velocity with the accumulated force added locally
        const auto& res = cur->const_arrays();
        amrex::ParallelFor(
            ut, amrex::IntVect(0), AMREX_SPACEDIM,
            [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k, int n) {
                const amrex::Real msk =
                    has_mask ? static_cast<amrex::Real>(mask_arrs[nbx](i, j, k))
                             : 1.0_rt;
                const amrex::Real f0 = acc * fprev_arrs[nbx](i, j, k, n);
                ut_arrs[nbx](i, j, k, n) =
                    res[nbx](i, j, k, n) +
                    (msk * dt * rho_h_arrs[nbx](i, j, k) * f0 /
                     rho_n_arrs[nbx](i, j, k));
                ftot_arrs[nbx](i, j, k, n) = f0;
            });
        amrex::Gpu::streamSynchronize();
    }

    for (int iter = 0; iter < m_iterations; ++iter) {
        if (reflect) {
            // Direct forcing of the solid shell to the odd reflection of the
            // preliminary velocity at the mirror points
            ut.FillBoundary(geom.periodicity());
            fsp.setVal(0.0_rt);
            for (amrex::MFIter mfi(ut); mfi.isValid(); ++mfi) {
                const auto& refl = m_reflections[mfi.LocalIndex()];
                const int nr = static_cast<int>(refl.size());
                if (nr == 0) {
                    continue;
                }
                const Reflection* rptr = refl.data();
                const int nbx = mfi.LocalIndex();
                const auto& u = ut.const_array(mfi);
                const auto& f = fsp.array(mfi);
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
                                    wt *= (off[d] == 1) ? fr[d]
                                                        : (1.0_rt - fr[d]);
                                }
                                for (int n = 0; n < AMREX_SPACEDIM; ++n) {
                                    um[n] +=
                                        wt * u(idx[0], idx[1], idx[2], n);
                                }
                            }
                        }
                    }
                    const amrex::Real scale = rho_n_arrs[nbx](i, j, k) /
                                              (dt * rho_h_arrs[nbx](i, j, k));
                    for (int n = 0; n < AMREX_SPACEDIM; ++n) {
                        f(i, j, k, n) = (-um[n] - u(i, j, k, n)) * scale;
                    }
                });
            }
            amrex::Gpu::streamSynchronize();
            apply_increment();
        }

        ut.FillBoundary(geom.periodicity());
        fsp.setVal(0.0_rt);

        for (amrex::MFIter mfi(ut); mfi.isValid(); ++mfi) {
            const auto& markers = m_markers[mfi.LocalIndex()];
            const int nm = static_cast<int>(markers.size());
            if (nm == 0) {
                continue;
            }
            const Marker* mptr = markers.data();
            const auto& u = ut.const_array(mfi);
            const auto& f = fsp.array(mfi);
            amrex::ParallelFor(nm, [=] AMREX_GPU_DEVICE(int m) {
                const Marker& mk = mptr[m];
                amrex::Real w[AMREX_SPACEDIM][stencil_width];
                int i0[AMREX_SPACEDIM];
                for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                    i0[d] = kernel_weights(
                        ktype, mk.pos[d], prob_lo[d], dx[d], w[d]);
                }

                // Interpolate the preliminary velocity (Uhlmann Eq. 9a)
                amrex::Real um[AMREX_SPACEDIM] = {0.0_rt};
                for (int c = 0; c < stencil_width; ++c) {
                    for (int b = 0; b < stencil_width; ++b) {
                        for (int a = 0; a < stencil_width; ++a) {
                            const amrex::Real wt = w[0][a] * w[1][b] * w[2][c];
                            if (wt <= 0.0_rt) {
                                continue;
                            }
                            for (int n = 0; n < AMREX_SPACEDIM; ++n) {
                                um[n] +=
                                    wt * u(i0[0] + a, i0[1] + b, i0[2] + c, n);
                            }
                        }
                    }
                }

                // Direct force for a stationary wall (Eq. 9b) and spread
                // (Eq. 9c) with the marker volume
                amrex::Real fm[AMREX_SPACEDIM];
                for (int n = 0; n < AMREX_SPACEDIM; ++n) {
                    fm[n] = -um[n] / dt * mk.dv * hvol_inv;
                }
                for (int c = 0; c < stencil_width; ++c) {
                    for (int b = 0; b < stencil_width; ++b) {
                        for (int a = 0; a < stencil_width; ++a) {
                            const amrex::Real wt = w[0][a] * w[1][b] * w[2][c];
                            if (wt <= 0.0_rt) {
                                continue;
                            }
                            for (int n = 0; n < AMREX_SPACEDIM; ++n) {
                                amrex::Gpu::Atomic::AddNoRet(
                                    &f(i0[0] + a, i0[1] + b, i0[2] + c, n),
                                    wt * fm[n]);
                            }
                        }
                    }
                }
            });
        }
        amrex::Gpu::streamSynchronize();
        fsp.SumBoundary(geom.periodicity());
        apply_increment();
    }

    amrex::MultiFab::Copy(m_force, ftot, 0, 0, AMREX_SPACEDIM, 0);
    if (!implicit_pred) {
        amrex::MultiFab::Add(src_term, ftot, 0, 0, AMREX_SPACEDIM, 0);
        return;
    }

    // Transform the force so the implicit solve of u* returns the local
    // increment dt rho_h f / rho_n:
    // src += f - theta div(mu grad(dt rho_h f / rho_n)) / rho_h
    amrex::MultiFab gterm(m_ba, m_dm, AMREX_SPACEDIM, 1);
    const auto& g_arrs = gterm.arrays();
    amrex::ParallelFor(
        gterm, amrex::IntVect(0), AMREX_SPACEDIM,
        [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k, int n) {
            g_arrs[nbx](i, j, k, n) = dt * rho_h_arrs[nbx](i, j, k) *
                                      ftot_arrs[nbx](i, j, k, n) /
                                      rho_n_arrs[nbx](i, j, k);
        });
    amrex::Gpu::streamSynchronize();
    gterm.FillBoundary(geom.periodicity());

    const amrex::Real theta = m_theta;
    const auto& gc = gterm.const_arrays();
    const auto& mu_t = mu1.const_arrays();
    amrex::ParallelFor(
        ftot, amrex::IntVect(0), AMREX_SPACEDIM,
        [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k, int n) {
            const amrex::Real muc = mu_t[nbx](i, j, k);
            const amrex::Real g0 = gc[nbx](i, j, k, n);
            amrex::Real lg = 0.0_rt;
            for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                for (int side = -1; side <= 1; side += 2) {
                    int q[AMREX_SPACEDIM] = {i, j, k};
                    q[d] += side;
                    if ((is_periodic[d] == 0) &&
                        ((q[d] < dlo[d]) || (q[d] > dhi[d]))) {
                        continue;
                    }
                    const amrex::Real mf =
                        0.5_rt * (muc + mu_t[nbx](q[0], q[1], q[2]));
                    lg += mf * (gc[nbx](q[0], q[1], q[2], n) - g0) /
                          (dx[d] * dx[d]);
                }
            }
            src_arrs[nbx](i, j, k, n) +=
                (ftot_arrs[nbx](i, j, k, n) -
                 (theta * lg / rho_h_arrs[nbx](i, j, k)));
        });
    amrex::Gpu::streamSynchronize();
}

} // namespace kynema_sgf::pde::icns::uhlmann
