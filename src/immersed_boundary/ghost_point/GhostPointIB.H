#ifndef GHOSTPOINTIB_H
#define GHOSTPOINTIB_H

#include "AMReX_MultiFab.H"
#include "AMReX_REAL.H"

namespace kynema_sgf {
class CFDSim;
class Field;
class IntField;
} // namespace kynema_sgf

namespace kynema_sgf::ib {

/** Sharp-interface ghost-point immersed boundary for blanked terrain
 *
 *  \ingroup immersed_boundary
 *
 *  Helper owned by the terrain-generating physics (ChannelBuilder,
 *  TerrainDrag) when `<owner>.ib_method = ghost_point`. The owner fills
 *  `terrain_levelset` (signed distance, positive in the fluid) and
 *  `terrain_normal` (unit normal pointing into the fluid) over the valid and
 *  ghost cells of every level, then calls update_geometry() and
 *  update_targets().
 *
 *  The method reconstructs the velocity in solid cells adjacent to the
 *  wall using image points so that the linear profile between the ghost and
 *  image points satisfies the wall condition (no-slip or log-law). The
 *  resulting target velocity is enforced by
 *    - an implicit penalty in the momentum diffusion solve (ib_penalty and
 *      velocity_ib_target), which removes the O(h^1/2) error of the explicit
 *      blanking penalty;
 *    - the existing DragForcing explicit penalty with the new target;
 *    - optionally, overwriting the solid velocity after every step.
 *
 *  Input parameters (prefix `GhostPointIB.`):
 *    - image_point_factor (1.75): image point distance from the wall, in
 *      units of the largest cell size
 *    - num_ghost_layers (3): thickness of the reconstructed solid band
 *    - solid_extension (laplacian | zero): treatment of deep solid cells
 *    - num_smoothing_iterations (30): Jacobi iterations for the extension
 *    - implicit_penalty_factor (1e6): penalty in the diffusion solve
 *    - overwrite_solid (true): copy the target into the solid after a step
 *    - mask_solid_projection (true): remove deep solid nodes from the
 *      nodal projection
 *    - wall_model (no_slip | log_law)
 *    - roughness_length (0.1): used when no terrainz0 field exists
 *    - kappa (0.41)
 *    - stress_image_factor (1.75), stress_band_width (2.0): log_law only
 */
class GhostPointIB
{
public:
    explicit GhostPointIB(CFDSim& sim);

    ~GhostPointIB();

    GhostPointIB(const GhostPointIB&) = delete;
    GhostPointIB& operator=(const GhostPointIB&) = delete;
    GhostPointIB(GhostPointIB&&) = delete;
    GhostPointIB& operator=(GhostPointIB&&) = delete;

    //! Signed distance field filled by the owner
    Field& levelset() { return m_levelset; }

    //! Unit normal field filled by the owner
    Field& normal() { return m_normal; }

    //! Number of ghost cells of the geometry fields
    [[nodiscard]] int num_ghost() const { return m_nghost; }

    /** Update geometric quantities from the levelset
     *
     *  Fills periodic ghost cells of the levelset and normal, then sets
     *  terrain_blank, ib_cell_type, ib_penalty and (when available)
     *  mask_node.
     */
    void update_geometry();

    /** Compute the ghost-cell velocity targets at the given time
     *
     *  Also enforces the targets in the solid when overwrite_solid is set
     *  and recomputes the wall-model stress source for log_law.
     */
    void update_targets(amrex::Real time);

private:
    void compute_wall_stress(
        int lev,
        const amrex::MultiFab& vel,
        const amrex::MultiFab& phi,
        const amrex::MultiFab& nrm);

    CFDSim& m_sim;

    Field& m_levelset;
    Field& m_normal;
    Field& m_target;
    Field& m_penalty;
    IntField& m_cell_type;
    Field* m_wall_stress{nullptr};

    amrex::Real m_image_factor{1.75};
    amrex::Real m_num_ghost_layers{3.0};
    bool m_laplacian_extension{true};
    int m_num_smoothing{30};
    amrex::Real m_penalty_factor{1.0e6};
    bool m_overwrite_solid{true};
    bool m_mask_projection{true};
    bool m_log_law{false};
    amrex::Real m_z0{0.1};
    amrex::Real m_kappa{0.41};
    amrex::Real m_stress_image_factor{1.75};
    amrex::Real m_stress_band{2.0};

    int m_nghost{1};
};

} // namespace kynema_sgf::ib

#endif
