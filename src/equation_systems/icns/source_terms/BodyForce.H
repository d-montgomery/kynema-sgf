#ifndef BODYFORCE_H
#define BODYFORCE_H

#include "src/equation_systems/icns/MomentumSource.H"
#include "src/core/SimTime.H"
#include "AMReX_GpuContainers.H"
#include "AMReX_REAL.H"
#include "AMReX_Vector.H"
#include <cstddef>

using namespace amrex::literals;

namespace kynema_sgf::pde::icns {

/* Apply a user-defined body force as a source term
 *
 *  The implementation can apply either a constant source term, or a sinusoidal
 *  term as a function of time. The bulk_velocity type adds a stateless
 *  proportional controller on one horizontal component (x or y) that drives
 *  the fluid-volume bulk velocity toward a target value.
 */
class BodyForce : public MomentumSource::Register<BodyForce>
{
public:
    static std::string identifier() { return "BodyForce"; }

    explicit BodyForce(const CFDSim& /*sim*/);

    ~BodyForce() override;

    void operator()(
        int lev, FieldState fstate, amrex::MultiFab& src_term) const override;

    void read_bforce_profile(const std::string& filename);
    void read_bforce_timetable(const std::string& filename);

    //! Bulk velocity from the last controller update (bulk_velocity type)
    amrex::Real bulk_velocity() const { return m_ub; }

    //! Controller part of the force from the last update
    amrex::Real bulk_velocity_force() const { return m_ub_force; }

private:
    //! Compute the bulk velocity from the old velocity and update the force
    void update_bulk_velocity_force() const;

    const CFDSim& m_sim;

    // Time
    const SimTime& m_time;

    const amrex::AmrCore& m_mesh;

    // Forcing source term (pressure gradient)
    amrex::Vector<amrex::Real> m_body_force{0.0_rt, 0.0_rt, 0.0_rt};

    // Body Force Type
    std::string m_type{"uniform_constant"};
    // Uniform time table file
    std::string m_utt_file;

    // Angular frequency used in the oscillatory forcing
    amrex::Real m_omega{0.0_rt};
    std::string m_bforce_file;
    size_t m_bforce_profile_nhts;

    amrex::Gpu::DeviceVector<amrex::Real> m_prof_x;
    amrex::Gpu::DeviceVector<amrex::Real> m_prof_y;
    amrex::Gpu::DeviceVector<amrex::Real> m_ht;

    // Vectors for storing uniform_timetable inputs
    amrex::Vector<amrex::Real> m_time_table;
    amrex::Vector<amrex::Real> m_fx_table;
    amrex::Vector<amrex::Real> m_fy_table;
    amrex::Vector<amrex::Real> m_fz_table;

    // bulk_velocity controller inputs
    amrex::Real m_target_ub{0.0_rt};
    amrex::Real m_ub_gain{1.0_rt};
    // Controlled velocity component (0 = x, 1 = y)
    int m_ub_dir{0};
    // Reference height; if <= 0, use fluid volume / (Lx * Ly)
    amrex::Real m_ub_ref_height{-1.0_rt};
    std::string m_ub_file;

    // bulk_velocity controller state, updated once per time step
    mutable int m_ub_step{-1};
    mutable amrex::Real m_ub{0.0_rt};
    mutable amrex::Real m_ub_force{0.0_rt};
};

} // namespace kynema_sgf::pde::icns

#endif /* BODYFORCE_H */
