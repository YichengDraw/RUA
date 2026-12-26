"""External evaluation runners for an RUA source checkout.

Run with python -m benchmarks.<module> --help. For a development smoke run set
RUA_MJCF_DIR to the robot XML directory and MS_ASSET_DIR to the ManiSkill
asset installation. Select GPU and EGL before process startup.

    python -m benchmarks.gauntlet1_embodiment --robots Panda --seeds 1 --output g1.json
    python -m benchmarks.gauntlet2_clutter --seeds 1 --ycb-seeds 1 --output g2.json
    python -m benchmarks.gauntlet3_recovery --seeds 1 --output g3.json
    python -m benchmarks.gauntlet4_agent_dx --provider mock --seeds 1 --output g4.json
    python -m benchmarks.render_showcase --demo all --output-dir showcase
    python -m benchmarks.auditor g3.json

Outputs are immutable. Use a new destination per run. A seed count starts
at zero. To select specific seeds use --seeds 42,57 or --seeds 42, for one.
Reserve untouched seeds and freeze the revision before any held-out evaluation.
The MPLib 0.1.1 binary requires an isolated NumPy 1.x environment.
"""
