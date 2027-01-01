#include "src/equation_systems/icns/source_terms/BodyForce.H"
#include "src/CFDSim.H"
#include "src/utilities/trig_ops.H"
#include "src/utilities/linear_interpolation.H"
#include "src/utilities/io_utils.H"

#include "AMReX_ParmParse.H"
#include "AMReX_Gpu.H"
#include <AMReX_GpuContainers.H>
#include <AMReX_IntVect.H>
#include <AMReX_MultiFabUtil.H>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <ios>
#include "AMReX_REAL.H"

using namespace amrex::literals;

namespace kynema_sgf::pde::icns {

/* Body Force */
BodyForce::BodyForce(const CFDSim& sim)
    : m_sim(sim), m_time(sim.time()), m_mesh(sim.mesh())
{

    // Body Force arguments
    amrex::ParmParse pp("BodyForce");
    pp.query("type", m_type);
    m_type = amrex::toLower(m_type);
    bool no_type_specified = !pp.contains("type");
    bool file_specified = pp.contains("uniform_timetable_file");

    // Prepare type of body force distribution
    if (m_type == "height_varying" || m_type == "height-varying") {
        // Constant in time, varies with z
        ioutils::query_with_legacy_name(
            pp, "bodyforce_file", "bodyforce-file", m_bforce_file);
        read_bforce_profile(m_bforce_file);
    } else if (
        m_type == "uniform_timetable" ||
        (no_type_specified && file_specified)) {
        // Still used if type not specified but file is
        // Uniform in space, varies with time
        pp.get("uniform_timetable_file", m_utt_file);
        read_bforce_timetable(m_utt_file);
    } else if (m_type == "bulk_velocity") {
        // Constant offset plus a proportional controller on the x-component
        pp.queryarr("magnitude", m_body_force);
        AMREX_ALWAYS_ASSERT(m_body_force.size() == AMREX_SPACEDIM);
        pp.get("target_bulk_velocity", m_target_ub);
        pp.query("bulk_velocity_gain", m_ub_gain);
        pp.query("bulk_velocity_direction", m_ub_dir);
        pp.query("bulk_velocity_reference_height", m_ub_ref_height);
        pp.query("bulk_velocity_output_file", m_ub_file);
        if (m_ub_dir != 0 && m_ub_dir != 1) {
            amrex::Abort(
                "BodyForce.bulk_velocity_direction must be 0 (x) or 1 (y); z "
                "is the wall-normal direction\n");
        }
        if (m_ub_gain <= 0.0_rt) {
            amrex::Abort("BodyForce.bulk_velocity_gain must be positive\n");
        }
        if (pp.contains("bulk_velocity_reference_height") &&
            m_ub_ref_height <= 0.0_rt) {
            amrex::Abort(
                "BodyForce.bulk_velocity_reference_height must be positive\n");
        }
        if (!m_ub_file.empty() && amrex::ParallelDescriptor::IOProcessor() &&
            !std::filesystem::exists(m_ub_file)) {
            std::ofstream outfile(m_ub_file, std::ios::out);
            outfile << "time_step time fx fy fz bulk_velocity\n";
        }
    } else {
        pp.getarr("magnitude", m_body_force);
        if (m_type == "oscillatory") {
            pp.get("angular_frequency", m_omega);
        } else if (m_type != "uniform_constant") {
            amrex::Abort(
                "BodyForce type not supported. Please choose uniform_constant "
                "(default), height_varying, oscillatory, uniform_timetable, "
                "or bulk_velocity.\n");
        }
    }
}

BodyForce::~BodyForce() = default;

void BodyForce::read_bforce_profile(const std::string& filename)
{

    std::ifstream infile;
    amrex::Vector<amrex::Real> bforce_x;
    amrex::Vector<amrex::Real> bforce_y;
    amrex::Vector<amrex::Real> bforce_hts;

    infile.open(filename.c_str(), std::ios_base::in);
    infile >> m_bforce_profile_nhts;

    bforce_x.resize(m_bforce_profile_nhts);
    bforce_y.resize(m_bforce_profile_nhts);
    bforce_hts.resize(m_bforce_profile_nhts);

    m_prof_x.resize(m_bforce_profile_nhts);
    m_prof_y.resize(m_bforce_profile_nhts);
    m_ht.resize(m_bforce_profile_nhts);
    for (size_t i = 0; i < m_bforce_profile_nhts; i++) {
        infile >> bforce_hts[i] >> bforce_x[i] >> bforce_y[i];
    }
    infile.close();

    amrex::Gpu::copy(
        amrex::Gpu::hostToDevice, bforce_x.begin(), bforce_x.end(),
        m_prof_x.begin());
    amrex::Gpu::copy(
        amrex::Gpu::hostToDevice, bforce_y.begin(), bforce_y.end(),
        m_prof_y.begin());
    amrex::Gpu::copy(
        amrex::Gpu::hostToDevice, bforce_hts.begin(), bforce_hts.end(),
        m_ht.begin());
}

void BodyForce::read_bforce_timetable(const std::string& filename)
{
    std::ifstream ifh(filename, std::ios::in);
    if (!ifh.good()) {
        amrex::Abort(
            "Cannot find BodyForce uniform_timetable_file: " + filename + "\n");
    }
    amrex::Real data_time;
    amrex::Real data_fx;
    amrex::Real data_fy;
    amrex::Real data_fz;
    // Skip first line (header)
    ifh.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    while (ifh >> data_time) {
        ifh >> data_fx >> data_fy >> data_fz;
        m_time_table.push_back(data_time);
        m_fx_table.push_back(data_fx);
        m_fy_table.push_back(data_fy);
        m_fz_table.push_back(data_fz);
    }
}

void BodyForce::update_bulk_velocity_force() const
{
    BL_PROFILE("kynema-sgf::BodyForce::update_bulk_velocity_force");

    // The old state is u^n for every call within a time step
    const auto& repo = m_sim.repo();
    const auto& vel = repo.get_field("velocity", FieldState::Old);
    const bool has_blank = repo.int_field_exists("terrain_blank");
    const int finest_level = repo.num_active_levels() - 1;

    // sums[0] = integral of u over the fluid, sums[1] = fluid volume
    amrex::Real sums[2] = {0.0_rt, 0.0_rt};
    for (int lev = 0; lev <= finest_level; ++lev) {
        amrex::iMultiFab level_mask;
        if (lev < finest_level) {
            level_mask = makeFineMask(
                m_mesh.boxArray(lev), m_mesh.DistributionMap(lev),
                m_mesh.boxArray(lev + 1), m_mesh.refRatio(lev), 1, 0);
        } else {
            level_mask.define(
                m_mesh.boxArray(lev), m_mesh.DistributionMap(lev), 1, 0,
                amrex::MFInfo());
            level_mask.setVal(1);
        }

        // Exclude solid cells of a terrain geometry
        if (has_blank) {
            const auto& blank_arrs =
                repo.get_int_field("terrain_blank")(lev).const_arrays();
            const auto& mask_arrs = level_mask.arrays();
            amrex::ParallelFor(
                level_mask,
                [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) noexcept {
                    if (blank_arrs[nbx](i, j, k) != 0) {
                        mask_arrs[nbx](i, j, k) = 0;
                    }
                });
            amrex::Gpu::streamSynchronize();
        }

        const auto& dx = m_mesh.Geom(lev).CellSizeArray();
        const amrex::Real cell_vol = dx[0] * dx[1] * dx[2];
        const auto& vel_arrs = vel(lev).const_arrays();
        const auto& mask_arrs = level_mask.const_arrays();
        const int dir = m_ub_dir;
        const auto vals = amrex::ParReduce(
            amrex::TypeList<amrex::ReduceOpSum, amrex::ReduceOpSum>{},
            amrex::TypeList<amrex::Real, amrex::Real>{}, level_mask,
            amrex::IntVect(0),
            [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k) noexcept
                -> amrex::GpuTuple<amrex::Real, amrex::Real> {
                const amrex::Real wt = cell_vol * mask_arrs[nbx](i, j, k);
                return {wt * vel_arrs[nbx](i, j, k, dir), wt};
            });
        sums[0] += amrex::get<0>(vals);
        sums[1] += amrex::get<1>(vals);
    }
    amrex::ParallelDescriptor::ReduceRealSum(sums, 2);

    const auto& prob_lo = m_mesh.Geom(0).ProbLoArray();
    const auto& prob_hi = m_mesh.Geom(0).ProbHiArray();
    const amrex::Real area =
        (prob_hi[0] - prob_lo[0]) * (prob_hi[1] - prob_lo[1]);
    const amrex::Real href =
        (m_ub_ref_height > 0.0_rt) ? m_ub_ref_height : (sums[1] / area);
    AMREX_ALWAYS_ASSERT(href > 0.0_rt);

    m_ub = sums[0] / (area * href);
    m_ub_force = m_ub_gain * (m_target_ub - m_ub) / m_time.delta_t();
    m_ub_step = m_time.time_index();

    if (!m_ub_file.empty() && amrex::ParallelDescriptor::IOProcessor()) {
        amrex::Vector<amrex::Real> force = m_body_force;
        force[m_ub_dir] += m_ub_force;
        std::ofstream outfile(m_ub_file, std::ios::out | std::ios::app);
        outfile << std::setprecision(17) << m_time.time_index() << " "
                << m_time.new_time() << " " << force[0] << " " << force[1]
                << " " << force[2] << " " << m_ub << "\n";
    }
}

void BodyForce::operator()(
    const int lev, const FieldState /*fstate*/, amrex::MultiFab& src_term) const
{
    const auto& nph_time = 0.5_rt * (m_time.current_time() + m_time.new_time());
    const auto& problo = m_mesh.Geom(lev).ProbLoArray();
    const auto& dx = m_mesh.Geom(lev).CellSizeArray();

    const amrex::Real* force_ht = m_ht.data();
    const amrex::Real* force_ht_end = m_ht.end();
    const amrex::Real* force_x = m_prof_x.data();
    const amrex::Real* force_y = m_prof_y.data();

    auto const& src_arrs = src_term.arrays();

    if (m_type == "height_varying" || m_type == "height-varying") {
        amrex::ParallelFor(
            src_term, amrex::IntVect(0), AMREX_SPACEDIM,
            [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k, int n) {
                if (n >= 2) {
                    return;
                }
                amrex::IntVect iv(i, j, k);
                const amrex::Real ht = problo[2] + ((iv[2] + 0.5_rt) * dx[2]);
                const amrex::Real val =
                    (n == 0) ? kynema_sgf::interp::linear(
                                   force_ht, force_ht_end, force_x, ht)
                             : kynema_sgf::interp::linear(
                                   force_ht, force_ht_end, force_y, ht);
                src_arrs[nbx](i, j, k, n) += val;
            });
    } else {
        amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> forcing{
            m_body_force[0], m_body_force[1], m_body_force[2]};

        if (!m_utt_file.empty()) {
            forcing[0] =
                kynema_sgf::interp::linear(m_time_table, m_fx_table, nph_time);
            forcing[1] =
                kynema_sgf::interp::linear(m_time_table, m_fy_table, nph_time);
            forcing[2] =
                kynema_sgf::interp::linear(m_time_table, m_fz_table, nph_time);
        }

        if (m_type == "bulk_velocity") {
            if (m_time.time_index() != m_ub_step) {
                update_bulk_velocity_force();
            }
            forcing[m_ub_dir] += m_ub_force;
        }

        amrex::Real coeff =
            (m_type == "oscillatory") ? std::cos(m_omega * nph_time) : 1.0_rt;

        amrex::ParallelFor(
            src_term, amrex::IntVect(0), AMREX_SPACEDIM,
            [=] AMREX_GPU_DEVICE(int nbx, int i, int j, int k, int n) {
                src_arrs[nbx](i, j, k, n) += coeff * forcing[n];
            });
    }
}

} // namespace kynema_sgf::pde::icns
