# Arquivos removidos na arrumação de 20/12/2026

Nada daqui era usado pelo app nem pelos robôs (conferido seguindo os imports a partir do
`plays_app.py` e dos workflows). O preço não mudou: Gen.G x Kiwoom DRX MD3 deu o mesmo
88,7% por mapa e 96,5% na série antes e depois.

**Corrigido no mesmo dia:** `tools/eval_whr.py`, `tools/eval_mov_elo.py` e `tools/eval_interleague_levers.py`
voltaram. O `tools/forma_recente.py` (retreino) importa `eval_whr` pelo nome curto, de dentro de uma
função, e a busca de imports não viu. Um teste agora trava isso.

Para recuperar qualquer um:

```
git checkout bc2dfd0f -- caminho/do/arquivo
```

## Scripts de medição e experimentos antigos

- tools/audit_league_catalog.py
- tools/auditoria_pre_jogo.py
- tools/calibrador_envelheceu.py
- tools/caracterizacao_cadeia.py
- tools/check_smoke_trace.py
- tools/check_streamlit_key_index_defaults.py
- tools/check_streamlit_key_value_defaults.py
- tools/comparar_ratings.py
- tools/comparar_sombra_mov.py
- tools/comparar_variantes.py
- tools/diagnostico_timidez.py
- tools/empurrao_de_forma.py
- tools/equivalence_check.py
- tools/espalhamento_dos_totais.py
- tools/eval_casar_times.py
- tools/eval_draft_totals_adjust.py
- tools/eval_draft_totals_champ_tempo.py
- tools/eval_dynamic_k_both_segments.py
- tools/eval_fearless_map_totals.py
- tools/eval_roster_change_signal.py
- tools/eval_segment_calibration.py
- tools/eval_series_momentum.py
- tools/eval_series_momentum_gate.py
- tools/eval_totals_dixon_coles.py
- tools/eval_whr_faithful.py
- tools/eval_whr_mov.py
- tools/find_code_errors.py
- tools/find_dead_branches.py
- tools/find_dead_modules.py
- tools/find_silent_failures.py
- tools/fix_ui_diacritics.py
- tools/gate_calibrador_tier.py
- tools/import_picks_xlsx.py
- tools/inventario_ml.py
- tools/medir_calibrador_por_liga.py
- tools/medir_draft_vencedor.py
- tools/medir_excluir_kespa.py
- tools/medir_lado_azul.py
- tools/medir_memoria_do_modelo.py
- tools/medir_side_adv_por_liga.py
- tools/medir_w_lineup_grid.py
- tools/ml_fusion_scorecard_by_month.py
- tools/model_health_report.py
- tools/onde_o_vencedor_erra.py
- tools/peneira_residuo.py
- tools/probe_oddspapi.py
- tools/recalibrar_arquetipos.py
- tools/revalidar_params.py
- tools/root_cleanup_safe.py
- tools/run_ablation_cal_position.py
- tools/run_ablation_calibration_order.py
- tools/run_ablation_confidence_sweep.py
- tools/run_ablation_isolated_layers.py
- tools/run_ablation_live_layers.py
- tools/run_ablation_study.py
- tools/run_baseline_phase0.py
- tools/run_code_structure_audit.py
- tools/run_csv_bootstrap_e2e.py
- tools/run_csv_ingest_gate.py
- tools/run_matchup_integrity_audit.py
- tools/run_ml_monitoring_window.py
- tools/run_ml_v3_phase0_baseline.py
- tools/run_phase1_validation.py
- tools/run_phase9_crossleague_diagnostic.py
- tools/run_pricing_distortion_audit.py
- tools/run_runtime_canary.py
- tools/run_stabilization_gate.py
- tools/shadow_10_each_main_league.py
- tools/shadow_battery_large.py
- tools/shadow_top5leagues_recheck.py
- tools/sombra_calibrador_grupo.py
- tools/stress_emulator.py
- tools/superficie_publica.py
- tools/ui_break_probe.py
- tools/update_ml_parity_golden_fixture.py
- tools/varrer_janela_calibrador.py
- tools/watch_full_fit_and_finalize.py

## Peças de tela e do motor sem uso

- app_core/csv_gate_core.py
- app_core/fit_quality_report_core.py
- app_core/identity_registry_audit_core.py
- app_core/live_player_props_runtime_core.py
- app_core/market_v2_panel_ui_core.py
- app_core/market_window_analysis_core.py
- app_core/picks_import_core.py
- app_core/prediction_health_core.py
- app_core/pricing_distortion_audit_core.py
- app_core/quick_maintenance_ui_core.py
- app_core/resumo_calibration_core.py
- app_core/resumo_presets_core.py
- app_core/runtime_canary_core.py
- app_core/ui_stale_state_core.py
- audit_fns.py
- audit_plays.py
- mlcore/fit_series_bo_core.py
- mlcore/online_tracking.py
- mlcore/selfcheck.py
- mlcore/selfcheck_lines.py
- mlcore/selfcheck_stats.py

## Testes que só testavam as peças acima

- mlcore/tests/test_casar_time.py
- mlcore/tests/test_csv_gate_core.py
- mlcore/tests/test_diagnostico_timidez.py
- mlcore/tests/test_find_code_errors.py
- mlcore/tests/test_find_silent_failures.py
- mlcore/tests/test_fit_quality_report_core.py
- mlcore/tests/test_gate_calibrador_tier.py
- mlcore/tests/test_identity_registry_audit_core.py
- mlcore/tests/test_lado_azul_simetrico.py
- mlcore/tests/test_market_v2.py
- mlcore/tests/test_model_health_report.py
- mlcore/tests/test_online_tracking.py
- mlcore/tests/test_picks_import_core.py
- mlcore/tests/test_prediction_health_and_fit_quality.py
- mlcore/tests/test_prediction_health_core.py
- mlcore/tests/test_pricing_distortion_audit_core.py
- mlcore/tests/test_quick_maintenance_ui_core.py
- mlcore/tests/test_resumo_presets_calibration.py
- mlcore/tests/test_run_stabilization_gate.py
- mlcore/tests/test_runtime_canary_core.py
- mlcore/tests/test_selfcheck_helpers.py
- mlcore/tests/test_sem_falha_silenciosa.py
- mlcore/tests/test_ui_stale_state.py
- tools/start_full_fit_resume.ps1
- mlcore/tests/test_fit_series_bo_core.py

## Planos e relatórios antigos (junho/julho)

- FASE0_BASELINE.md
- FASE1_VALIDATION.md
- FASE6_LIVE_ML.md
- FASE7_LIVE_MARKETS.md
- FASES_2_4_RESULTADOS.md
- FECHAMENTO_ML.md
- ML_IMPROVEMENTS_REPORT.md
- SEPARACAO_PLANO.md
- UI_QUALIDADE_10.md

## Atalhos .ps1/.bat antigos

- tools/cleanup_workspace.ps1
- tools/find_code_errors.ps1
- tools/install_windows_ops_tasks.ps1
- tools/run_daily_csv_ingest_gate.ps1
- tools/run_daily_ml_monitoring.ps1
- tools/run_release_checks.bat
- tools/run_release_checks.ps1
- tools/run_stabilization_gate.ps1

