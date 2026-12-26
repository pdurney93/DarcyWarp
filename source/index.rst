DarcyWarp
=========

This is the experimental, unreleased development build |release|.

Model groundwater flow in structured 2D and 3D aquifers. DarcyWarp solves
steady and transient problems with prescribed heads, recharge, wells and
head-dependent boundaries. It also supports coupled streamflow routing and
a subset of structured MODFLOW 6 groundwater models.

The ``dev`` branch uses Rust by default for CPU groundwater solves and
NVIDIA Warp for CUDA. It also includes
`local refinement <https://github.com/pdurney93/DarcyWarp/blob/dev/docs/grid_refinement.md>`_,
`heat <https://github.com/pdurney93/DarcyWarp/blob/dev/docs/heat.md>`_,
`transport and tracking <https://github.com/pdurney93/DarcyWarp/blob/dev/docs/transport.md>`_
and `integrated hydrology <https://github.com/pdurney93/DarcyWarp/blob/dev/docs/integrated_hydrology.md>`_.

* **First run** — :doc:`quickstart` walks through installation and a
  recharge model whose maximum head is 11.25 m.
* **Your own model** — :doc:`api` builds a solver from NumPy arrays and
  explains units, boundary conditions and result checks.
* **Existing model** — :doc:`mf6_interoperability` covers preparing inputs,
  running the solver and interpreting output.

.. figure:: _static/steady_recharge.svg
   :alt: Recharge raises head from 10 m at the ends to 11.25 m at the centre.
   :width: 100%

   Simulated and analytical heads along the synthetic aquifer.

.. toctree::
   :maxdepth: 1
   :caption: Using DarcyWarp

   quickstart
   api
   capabilities
   mf6_interoperability
   three_dimensional

.. toctree::
   :maxdepth: 1
   :caption: Verification and performance

   validation
   qualification
   benchmarking
   main_audit
   release_2d
   runtime_2d
   npf_gpu_native
   native_3d_ghb
   package_audit
   ugly_t_3d

.. toctree::
   :maxdepth: 1
   :caption: Project

   docs_build
   license

Patrick Durney and Jaco Fourie developed DarcyWarp at
`Lincoln Agritech Ltd <https://lincolnagritech.co.nz/>`_, which owns the
software. See the `source repository <https://github.com/pdurney93/DarcyWarp/tree/dev>`_,
`contribution guide <https://github.com/pdurney93/DarcyWarp/blob/dev/CONTRIBUTING.md>`_ and
`citation metadata <https://github.com/pdurney93/DarcyWarp/blob/dev/CITATION.cff>`_. Record the commit,
device, precision and solver controls with your results.
