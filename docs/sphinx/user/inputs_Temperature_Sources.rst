.. _inputs_temperature_sources:
   
Section: Temperature Sources
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
   
.. input_param:: temperature.source_terms

   **type:** String(s), optional
   
   Activates source terms for the energy equations. These strings can be 
   entered in any order with a space between
   each. See the source terms in ``src/equation_systems/temperature/source_terms``
   for the available implementations. Note that the
   following input arguments specific to each source term will only be active
   if the corresponding source term (the root name) is listed in 
   :input_param:`temperature.source_terms`.

.. input_param:: DragTempForcing.drag_coefficient

   **type:** Real, optional

   This value specifies the coefficient for the forcing term in the immersed boundary forcing method. It is currently
   recommended to use the default value to avoid initial numerical stability. 

.. input_param:: DragTempForcing.bc_forcing_time_factor

   **type:** Real, optional, default = 5.0

   This value modifies the time scale of the BC forcing component of DragTempForcing relative to
   the time step size.

.. input_param:: DragTempForcing.soil_temperature

   **type:** Real, optional, default = 300.0

   Target temperature in blanked (terrain) cells.

.. input_param:: DragTempForcing.terrain_implicit_forcing

   **type:** Boolean, optional, default = false

   Applies the blanked-cell temperature forcing implicitly in the temperature
   diffusion solve, analogous to :input_param:`DragForcing.terrain_implicit_forcing`,
   with target :input_param:`DragTempForcing.soil_temperature`.

.. input_param:: DragTempForcing.terrain_wall_fraction

   **type:** Boolean, optional, default = false

   Analogous to :input_param:`DragForcing.terrain_wall_fraction` for temperature.

.. input_param:: DragTempForcing.terrain_wall_bc

   **type:** String, optional, default = dirichlet

   Wall condition for :input_param:`DragTempForcing.terrain_wall_fraction`:
   ``dirichlet`` (wall at the soil temperature) or ``adiabatic`` (zero
   diffusive flux through fluid-solid faces).

.. input_param:: DragTempForcing.terrain_implicit_epsilon

   **type:** Real, optional, default = 1.0e-6

   Penalization parameter for :input_param:`DragTempForcing.terrain_implicit_forcing`.

.. input_param:: DragTempForcing.terrain_min_wall_fraction

   **type:** Real, optional, default = 0.1

   Lower bound on the wall fraction for temperature.


The following list of inputs are used with the `Temperature.source_terms = PerturbationForcing` option to add perturbation to the 
temperature field to generate flow structures for LES when the inflow data is coarse or uniform flow condition. Not 
recommended for use with RANS models. 

.. input_param:: PerturbationForcing.start

   **type:** Real, mandatory

   Start location of the perturbation box 

.. input_param:: PerturbationForcing.end

   **type:** Real, mandatory

   End location of the perturbation box 

..  input_param:: PerturbationForcing.pert_amplitude

   **type:** Real, optional 

   Amplitude of temperature perturbation 

..  input_param:: PerturbationForcing.time_steps 

   **type:** Real, optional 

   Separation time between applying perturbations. A high value may dampen the flow structures 
   and a small value may cause numerical instability. 