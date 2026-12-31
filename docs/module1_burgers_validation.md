# Module 1: Core PINN & 1D Burgers Validation Summary

- **Owner:** M. Sufia Nasreen (Team Lead)
- **Branch:** `intern-sufia`
- **Execution Environment:** Google Colab GPU runtime (avoiding Windows Long Path issues with local `torch` extraction)
- **Entrypoint:** `src/core/run_benchmarks.py`
- **Artifacts:** `outputs/burgers/burgers_metrics.json`, `outputs/burgers/benchmark_summary.json`

## Benchmark Snapshot (1,000 Epochs)
- **Grid:** `21 x 101`
- **Viscosity ($\nu$):** `0.003183098861837907` ($\approx 0.00318$)
- **Total Loss:** `0.529671` (epoch 1) -> `0.083816` (epoch 1,000)
- **PDE Residual (epoch 1,000):** `0.036795`
- **Relative $L_2$ Error:** `0.409442`
- **RMSE:** `0.249137`
- **Max Absolute Error:** `1.017503`

## Integration & Next Steps
- Treat this run as a reproducible baseline snapshot for dashboard wiring rather than final shock-resolved convergence.
- Coordinate with Varshu (`forward_results.json`), Paresh (`fluid_flow.json`), and Piyush (dashboard integration) prior to merging PRs into `main`.
- Follow up with extended epoch budgets and collocation sampling refinements to reduce shock error.
