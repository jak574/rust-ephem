.. _horizons-implementation:

JPL Horizons Implementation Guide
==================================

For developers who want to understand how JPL Horizons is integrated into ``rust-ephem``.

Architecture Overview
---------------------

The JPL Horizons integration consists of several layers:

::

    ┌─────────────────────────────────────────┐
    │  Python API (Constraint class)          │
    │  - evaluate_moving_body()               │
    │  - use_horizons parameter               │
    └──────────────┬──────────────────────────┘
                   │
    ┌──────────────▼──────────────────────────┐
    │  PyO3 Bindings (Rust ↔ Python)          │
    │  - src/ephemeris/*.rs (#[pyo3])         │
    │  - Default use_horizons=false           │
    └──────────────┬──────────────────────────┘
                   │
    ┌──────────────▼──────────────────────────┐
    │  Rust Core (src/utils/celestial.rs)     │
    │  - calculate_body_by_id_or_name()       │
    │  - Tries SPICE first, falls back        │
    └──────────────┬──────────────────────────┘
                   │
    ┌──────────────▼──────────────────────────┐
    │  Horizons Module (src/utils/horizons.rs)│
    │  - query_horizons_body()                │
    │  - Blocking HTTP request (ureq)         │
    └──────────────┬──────────────────────────┘
                   │
    ┌──────────────▼──────────────────────────┐
    │  NASA JPL Horizons API (HTTP)           │
    │  - https://ssd.jpl.nasa.gov/horizons/   │
    └─────────────────────────────────────────┘

Code Flow
---------

When you call ``ephem.get_body("2000001", use_horizons=True)``:

1. **Python → PyO3** — ``get_body()`` method receives parameters
2. **PyO3 Binding** — Calls Rust ``EphemerisBase::get_body()`` with use_horizons flag
3. **Core Lookup** — ``calculate_body_by_id_or_name()`` is called
4. **SPICE First** — Attempts SPICE kernel lookup via ANISE
5. **Horizons Fallback** — If SPICE fails and use_horizons=true, calls ``query_horizons_body()``
6. **Frame Conversion** — Subtracts the observer's geocentric position from the geocentric result
7. **Return** — SkyCoord with proper frame and observer location

Key Files
---------

**src/utils/horizons.rs**

Module for JPL Horizons queries:

.. code-block:: rust

    pub fn query_horizons_body(
        times: &[DateTime<Utc>],
        body_id: i32,
    ) -> Result<Array2<f64>, String>

- Requests geocentric ICRF vectors at 1-minute steps from the Horizons HTTP API (blocking, via ``ureq``)
- Linearly interpolates results to requested times
- Returns (N, 6) array: [x, y, z, vx, vy, vz] in km and km/s

**src/utils/celestial.rs** (Updated)

Main body lookup function:

.. code-block:: rust

    pub fn calculate_body_by_id_or_name(
        times: &[DateTime<Utc>],
        body_identifier: &str,
        observer_id: i32,
        spice_kernel: Option<&str>,
        use_horizons: bool,
    ) -> Result<Array2<f64>, String>

Flow:
1. Parse body_identifier as an integer NAIF ID or a known body name
2. Call ``calculate_body_positions_spice_result()`` (SPICE lookup)
3. If fails AND use_horizons=true:
   - Call ``query_horizons_body()``, which returns geocentric states

**src/ephemeris/ephemeris_common.rs** (Updated)

Trait definitions and implementations:

.. code-block:: rust

    pub trait EphemerisBase {
        fn get_body(
            &self,
            py: Python,
            modules: &AstropyModules,
            body_identifier: &str,
            spice_kernel: Option<&str>,
            use_horizons: bool,
            apparent: bool,
        ) -> PyResult<Py<PyAny>>;
    }

**src/ephemeris/tle_ephemeris.rs** etc (Updated)

All four ephemeris types updated:

.. code-block:: rust

    #[pyo3(signature = (body, spice_kernel=None, use_horizons=false, *, apparent=false))]
    fn get_body(&self, py: Python, body: &str, spice_kernel: Option<String>, use_horizons: bool, apparent: bool) -> ...

- TLEEphemeris
- SPICEEphemeris
- GroundEphemeris
- OEMEphemeris (CCSDS)

**rust_ephem/constraints.py** (Updated)

Python constraint system - every constraint (``RustConstraintMixin``) has an ``evaluate_moving_body()`` method:

.. code-block:: python

    class RustConstraintMixin:
        def evaluate_moving_body(
            self,
            ephemeris: Ephemeris,
            target_ras: list[float] | npt.ArrayLike | None = None,
            target_decs: list[float] | npt.ArrayLike | None = None,
            times: datetime | list[datetime] | npt.NDArray[np.datetime64] | Time | None = None,
            body: str | int | None = None,
            use_horizons: bool = False,  # ← Horizons fallback
            spice_kernel: str | None = None,
            target_roll: float | None = None,
            apparent: bool = False,
        ) -> MovingVisibilityResult:

Dependencies
~~~~~~~~~~~~

**Cargo.toml:**

.. code-block:: toml

    ureq = { version = "3", features = ["json", "cookies", "rustls"], default-features = false }

``ureq`` is a blocking HTTP client; no async runtime is involved.

Implementation Details
----------------------

Coordinate Frame
~~~~~~~~~~~~~~~~

The request asks Horizons for Earth-centred vectors in the ICRF frame
(``CENTER='@399'``, ``REF_PLANE='FRAME'``), so no frame conversion is needed.
The caller subtracts the observer's geocentric position.

Time Interpolation
~~~~~~~~~~~~~~~~~~

Horizons is queried at 1-minute steps and the result is linearly interpolated
to the requested times.

Apparent Positions
~~~~~~~~~~~~~~~~~~

With ``apparent=True`` the Horizons samples are kept as a table
(``HorizonsTable``, from ``query_horizons_table``) instead of being
interpolated to the requested times. Before querying Horizons, the library
checks that the kernel supplies barycentric Earth and Sun states. It normally
requests one extra day to cover light travel time. If Horizons rejects that
start, the library retries once from the reported trajectory start in TDB,
or from the first requested date if no precise boundary is given.

The apparent-place solver (``apparent_body_positions`` in
``src/utils/apparent.rs``) reads the target from the table. At each light-time
iteration it adds the Earth's barycentric position at emission to the
target's geocentric position at that instant. It uses cubic Hermite
interpolation of the minute samples' positions and velocities.
Light deflection and aberration are the same code as for a kernel body.

For bodies both sources hold, the two paths give the same correction to within
0.0002 mas; the apparent places themselves differ only as the two ephemerides
do (under 0.01 mas for the planets, about 1 mas for the Moon).

Error Handling
~~~~~~~~~~~~~~

The implementation handles several error cases:

.. code-block:: rust

    // Empty time array
    if times.is_empty() {
        return Err("No times provided for Horizons query".to_string());
    }

    // Error reported by Horizons
    if body.contains("ERROR") || body.contains("error") {
        return Err("Horizons returned error".to_string());
    }

    // Empty response
    if data_lines.is_empty() {
        return Err("No ephemeris data found in Horizons response".to_string());
    }

Testing
-------

Unit Tests
~~~~~~~~~~

The module includes a network-dependent test:

.. code-block:: rust

    #[test]
    #[ignore]  // Ignore by default
    fn test_query_horizons_mars() {
        let times = vec![...];
        let result = query_horizons_body(&times, 499);  // Mars

        assert!(result.is_ok());
        let data = result.unwrap();
        assert_eq!(data.shape(), &[2, 6]);

        // Sanity checks on values
        let pos_mag = (data[[0, 0]].powi(2) + ...).sqrt();
        assert!(pos_mag > 1e8 && pos_mag < 5e8);  // ~1-5 AU in km
    }

Mark tests with ``#[ignore]`` since they require:
- Network access to NASA servers
- API availability
- Valid time range for the body

Type Hints
----------

Python type stubs (ephemeris.pyi) provide IDE support:

.. code-block:: python

    class Ephemeris:
        def get_body(
            self,
            body: str,
            spice_kernel: str | None = None,
            use_horizons: bool = False,
            *,
            apparent: bool = False,
        ) -> SkyCoord:
            """Get SkyCoord for a body, with optional Horizons fallback."""

Performance Characteristics
----------------------------

Operation Timing
~~~~~~~~~~~~~~~~

::

    SPICE lookup:     ~0.1 ms (cached)
    Horizons query:   ~0.5-2 s (network-dependent)
    Frame conversion: ~1-10 ms
    Constraint eval:  ~1-100 ms

Memory Usage
~~~~~~~~~~~~

.. code-block:: rust

    // query_horizons_body allocates:
    Array2::zeros((n_times, 6))  // ~48 bytes per time point
    // Plus Horizons response data (~1-10 KB for typical queries)

For 10,000 time points: ~500 KB + Horizons response

Scalability Notes
~~~~~~~~~~~~~~~~~

- **Network latency** is the limiting factor for Horizons queries
- **Batch constraint evaluation** is efficient (vectorized in Rust)
- **Multiple body queries** require separate network calls (not batched in Horizons API)
- **Time range size** doesn't significantly impact query time (Horizons computes analytically)

Future Enhancements
-------------------

Potential improvements to the implementation:

1. **Caching** — Store Horizons results locally to avoid repeated network calls
2. **Batch Horizons queries** — Use async to query multiple bodies in parallel
3. **Better interpolation** — Implement spline interpolation
4. **Custom time steps** — Allow specifying Horizons step size
5. **Async API** — Expose async Horizons queries to Python (requires async support in PyO3)
6. **Error recovery** — Retry logic for transient network failures
7. **Horizons caching server** — Local cache to serve multiple processes

Integration with Other Components
----------------------------------

Constraint System
~~~~~~~~~~~~~~~~~

Horizons integration works seamlessly with all constraint types:

.. code-block:: python

    constraint = (
        SunConstraint(min_angle=30) &
        MoonConstraint(min_angle=15) &
        EarthLimbConstraint(min_angle=20)
    )

    result = constraint.evaluate_moving_body(
        ephemeris=ephem,
        body="99942",
        use_horizons=True
    )

Ephemeris Types
~~~~~~~~~~~~~~~

All four ephemeris types support Horizons equally:

- **TLEEphemeris** — Satellites with Horizons for external bodies
- **SPICEEphemeris** — Spacecraft with Horizons fallback
- **GroundEphemeris** — Ground station viewing asteroids/comets
- **OEMEphemeris** — CCSDS orbit data with Horizons fallback

Contributing
------------

To extend JPL Horizons integration:

1. **Bug fixes** — Test with ``cargo test --release`` and unit tests
2. **Performance** — Profile with Horizons queries to identify bottlenecks
3. **New features** — Keep backward compatibility (use_horizons defaults to false)
4. **Documentation** — Update both Rust docs (///) and RST guides
5. **Testing** — Add tests with ``#[ignore]`` for network-dependent code

Related Documentation
---------------------

- **User Guide** → :doc:`ephemeris_horizons`
- **Constraint System** → :doc:`planning_constraints`
- **JPL Horizons** → https://ssd.jpl.nasa.gov/horizons/
