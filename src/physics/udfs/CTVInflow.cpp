#include "src/physics/udfs/CTVInflow.H"
#include "src/core/Field.H"
#include "src/equation_systems/icns/icns.H"

#include "AMReX_ParmParse.H"
#include "AMReX_REAL.H"

using namespace amrex::literals;

namespace kynema_sgf::udf {

CTVInflow::CTVInflow(const Field& fld)
{
    AMREX_ALWAYS_ASSERT(fld.name() == pde::ICNS::var_name());
    AMREX_ALWAYS_ASSERT(fld.num_comp() == AMREX_SPACEDIM);

    {
        amrex::ParmParse pp("CTV");
        pp.query("u0", m_op.u0);
        pp.query("v0", m_op.v0);
        pp.query("x_offset", m_op.x_offset);
        pp.query("y_offset", m_op.y_offset);
    }
    {
        amrex::Real nu = 0.0_rt;
        amrex::ParmParse pp("transport");
        pp.get("viscosity", nu);
        m_op.omega = std::numbers::pi_v<amrex::Real> *
                     std::numbers::pi_v<amrex::Real> * nu;
    }
}

} // namespace kynema_sgf::udf
