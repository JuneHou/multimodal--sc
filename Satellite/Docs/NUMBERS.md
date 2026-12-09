# Numbers of the stage report, August to mid-October 2026

| name | value | what it counts | source file | how it is computed | date read |
|---|---|---|---|---|---|
| sr_panel_controls | 50 | control sites with panel imagery, biweekly panel | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/8-21-update.md | printed at line 46 | 2026-12-06 |
| sr_panel_fortnights | 20 | fortnights of the biweekly panel | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/8-21-update.md | printed at line 46 | 2026-12-06 |
| sr_pre_start_day | 10 | 10 May 2024, first day of the biweekly window | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/report_new_panel_datasets_2026-08-19.md | printed at line 56 | 2026-12-06 |
| sr_pre_end_day | 26 | 26 September 2024, last pre-hurricane day | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/report_new_panel_datasets_2026-08-19.md | printed at line 57 | 2026-12-06 |
| sr_post_end_day | 13 | 13 February 2025, last day of the window | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/report_new_panel_datasets_2026-08-19.md | printed at line 52 | 2026-12-06 |
| sr_monthly_pixels | 101 | pixels per side of a monthly composite | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/9-10-update.md | printed at line 13 | 2026-12-06 |
| sr_latent_side | 14 | latent grid side, 5 x 14 x 14 | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/8-21-update.md | printed at line 62 | 2026-12-06 |
| sr_latent_dim | 980 | numbers per TerraMind latent | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/8-21-update.md | printed at line 62 | 2026-12-06 |
| sr_s2_valid_lo | 57 | lowest Sentinel-2 valid pixel share in a 14-day window, percent | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/8-21-update.md | printed at line 277 | 2026-12-06 |
| sr_s2_valid_hi | 69 | highest Sentinel-2 valid pixel share in a 14-day window, percent | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/8-21-update.md | printed at line 277 | 2026-12-06 |
| sr_scm_s1 | 1.06 | mean holdout RMSPE of latent SCM, Sentinel-1, ten sites, frozen split, pooled-SD units | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/8-21-update.md | printed at line 236 | 2026-12-06 |
| sr_scm_s2 | 1.18 | same, Sentinel-2 | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/8-21-update.md | printed at line 236 | 2026-12-06 |
| sr_ascm_edge | 36 | chosen ASCM penalties on the grid edge | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/8-21-update.md | printed at line 180 | 2026-12-06 |
| sr_ascm_fits | 40 | chosen ASCM penalties in all | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/8-21-update.md | printed at line 180 | 2026-12-06 |
| sr_ndvi_scm | 0.174 | mean abs error of decoded Sentinel-2 NDVI, SCM synthetic, ninth and tenth fortnights | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/8-21-update.md | printed at line 222 | 2026-12-06 |
| sr_ndvi_floor | 0.154 | same, reconstruction floor | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/8-21-update.md | printed at line 222 | 2026-12-06 |
| sr_band_means | 11 | band means of the reference feature-space SCM | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/8-21-update.md | printed at line 305 | 2026-12-06 |
| sr_feat_s1_lo | 0.18 | holdout RMSE of feature SCM, Sentinel-1, low end, training SDs | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/8-21-update.md | printed at line 269 | 2026-12-06 |
| sr_feat_s1_hi | 0.42 | same, high end | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/8-21-update.md | printed at line 269 | 2026-12-06 |
| sr_feat_s2_lo | 0.43 | same, Sentinel-2 low end | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/8-21-update.md | printed at line 269 | 2026-12-06 |
| sr_feat_s2_hi | 0.78 | same, Sentinel-2 high end | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/8-21-update.md | printed at line 269 | 2026-12-06 |
| sr_align_s1_before | 0.3288 | 980-d latent error, cross-sectional SCM, Sentinel-1, tenth fortnight, plain RMSE mean over 10 sites | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/9-3-update.md | printed at line 18 | 2026-12-06 |
| sr_align_s1_after | 0.2438 | same after class and history alignment | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/9-3-update.md | printed at line 18 | 2026-12-06 |
| sr_align_s2_before | 0.2885 | same, Sentinel-2 | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/9-3-update.md | printed at line 19 | 2026-12-06 |
| sr_align_s2_after | 0.2135 | same, Sentinel-2 after alignment | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/9-3-update.md | printed at line 19 | 2026-12-06 |
| sr_own_hist_s1 | 0.0183 | own-history mean, chip mean, Sentinel-1, tenth fortnight | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/9-3-update.md | printed at line 558 | 2026-12-06 |
| sr_fsc_gain | 6 | largest gain of augmented FSC with tuned penalty, percent | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/9-3-update.md | printed at line 26 | 2026-12-06 |
| sr_t41_pc_s1 | 0.0177 | one fit per channel, S1 | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/9-3-update.md | printed at line 294 | 2026-12-06 |
| sr_t41_pc_s2c | 0.0389 | one fit per channel, S2 chip-mean fill | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/9-3-update.md | printed at line 294 | 2026-12-06 |
| sr_t41_pc_s2h | 0.0324 | one fit per channel, S2 historical fill | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/9-3-update.md | printed at line 294 | 2026-12-06 |
| sr_t41_sh_s1 | 0.0204 | shared weights, S1 | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/9-3-update.md | printed at line 297 | 2026-12-06 |
| sr_t41_sh_s2c | 0.0462 | shared weights, S2 chip-mean fill | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/9-3-update.md | printed at line 297 | 2026-12-06 |
| sr_t41_sh_s2h | 0.0285 | shared weights, S2 historical fill | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/9-3-update.md | printed at line 297 | 2026-12-06 |
| sr_t41_dm_s1 | 0.0114 | shared and demeaned, S1 | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/9-3-update.md | printed at line 298 | 2026-12-06 |
| sr_t41_dm_s2c | 0.0413 | shared and demeaned, S2 chip-mean fill | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/9-3-update.md | printed at line 298 | 2026-12-06 |
| sr_t41_dm_s2h | 0.0289 | shared and demeaned, S2 historical fill | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/9-3-update.md | printed at line 298 | 2026-12-06 |
| sr_t41_st_s1 | 0.0115 | shared, demeaned, standardized, S1 | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/9-3-update.md | printed at line 299 | 2026-12-06 |
| sr_t41_st_s2c | 0.0377 | same, S2 chip-mean fill | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/9-3-update.md | printed at line 299 | 2026-12-06 |
| sr_t41_st_s2h | 0.0267 | same, S2 historical fill | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/9-3-update.md | printed at line 299 | 2026-12-06 |
| sr_shc_block1 | 698 | latent SHC fits keeping the most recent block alone | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/9-10-update.md | printed at line 82 | 2026-12-06 |
| sr_shc_fits | 702 | latent SHC treated fits | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/9-10-update.md | printed at line 82 | 2026-12-06 |
| sr_shc_s1 | 0.2666 | latent SHC prediction error, Sentinel-1, July and August 2024 held out, RMSE over 980 coordinates, mean over months and 12 sites | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/9-10-update.md | printed at line 130 | 2026-12-06 |
| sr_own_s1 | 0.2360 | own mean, same | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/9-10-update.md | printed at line 130 | 2026-12-06 |
| sr_shc_s1_sites | 12 | Sentinel-1 treated sites in the latent SHC validation | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/9-10-update.md | printed at line 130 | 2026-12-06 |
| sr_shc_s2 | 0.2267 | latent SHC prediction error, Sentinel-2, chip-mean fill, same design, 15 sites | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/9-10-update.md | printed at line 132 | 2026-12-06 |
| sr_own_s2 | 0.2415 | own mean, same | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/9-10-update.md | printed at line 132 | 2026-12-06 |
| sr_shc_s2_sites | 15 | Sentinel-2 treated sites | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/9-10-update.md | printed at line 132 | 2026-12-06 |
| sr_nn_r2_lo | 0.15 | held-out R² of the neural stage one, low end | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/9-17-update.md | printed at line 40 | 2026-12-06 |
| sr_nn_r2_hi | 0.40 | same, high end | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/9-17-update.md | printed at line 40 | 2026-12-06 |
| sr_lam_s1 | 0.2595 | post-hurricane departure, Sentinel-1, September 2024, kernel stage, historical fill, mean over treated sites | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/9-17-update.md | printed at line 110 | 2026-12-06 |
| sr_lam_s2 | 0.2555 | same, Sentinel-2 | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/9-17-update.md | printed at line 112 | 2026-12-06 |
| sr_llm_targets | 27 | target sites of the band-feature design, 12 Sentinel-1 and 15 Sentinel-2 | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/9-10-update.md | printed at line 156 | 2026-12-06 |
| sr_llm_cap | 8,000 | output-token ceiling of the ARC service | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/9-10-update.md | printed at line 160 | 2026-12-06 |
| sr_t61_m3_s1 | 0.265 | mean of the last three months, S1 mean over 12 targets | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/9-10-update.md | printed at line 240 | 2026-12-06 |
| sr_t61_m3_s2 | 0.541 | same, S2 mean over 15 targets | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/9-10-update.md | printed at line 240 | 2026-12-06 |
| sr_t61_ets_s1 | 0.279 | damped trend exponential smoothing, S1 | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/9-10-update.md | printed at line 241 | 2026-12-06 |
| sr_t61_ets_s2 | 0.686 | same, S2 | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/9-10-update.md | printed at line 241 | 2026-12-06 |
| sr_t61_gpt_s1 | 0.407 | gpt-oss-120b default reasoning, S1 | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/9-10-update.md | printed at line 244 | 2026-12-06 |
| sr_t61_gpt_s2 | 0.945 | same, S2 | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/9-10-update.md | printed at line 200 | 2026-12-06 |
| sr_t61_shc_s1 | 0.492 | reference band-feature SHC, S1 | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/9-10-update.md | printed at line 246 | 2026-12-06 |
| sr_t61_shc_s2 | 0.787 | same, S2 | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/9-10-update.md | printed at line 200 | 2026-12-06 |
| sr_shc_carry | 26 | targets where the reference SHC carries July forward | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/9-10-update.md | printed at line 205 | 2026-12-06 |
| sr_kimi_s2_direct | 1.589 | Kimi-K3 Sentinel-2, direct prompt, matched targets | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/9-19-llm-analysis.md | printed at line 57 | 2026-12-06 |
| sr_kimi_s2_steps | 0.918 | same, step-by-step prompt | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/9-19-llm-analysis.md | printed at line 57 | 2026-12-06 |
| sr_gpt55_s2_direct | 1.605 | GPT-5.5 version of 24 April, Sentinel-2, direct, 15 targets | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/9-19-llm-analysis.md | printed at line 58 | 2026-12-06 |
| sr_gpt55_s2_steps | 0.777 | same, step-by-step | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/9-19-llm-analysis.md | printed at line 58 | 2026-12-06 |
| sr_gpt55_day | 24 | 24 April, the GPT-5.5 version label | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/9-19-llm-analysis.md | printed at line 54 | 2026-12-06 |
| sr_step_tokens | 279 | request tokens of the step block | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/9-22-prompt-skill-tool.md | printed at line 80 | 2026-12-06 |
| sr_gen_p09_nofill | 1.107 | Sentinel-2 holdout RMSPE at the ninth fortnight on the original scaler, without generative fill | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/8-21-update.md | printed at line 295 | 2026-12-06 |
| sr_gen_p09_fill | 1.092 | same, with generative fill | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/8-21-update.md | printed at line 295 | 2026-12-06 |
| sr_gen_pool_lo | 0.66 | pooled models, weights fitted on generative-fill history, clean tenth fortnight, fraction of the own-mean error, low end | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/8-27-update.md | printed at line 425 | 2026-12-06 |
| sr_gen_pool_hi | 0.85 | same, high end | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/8-27-update.md | printed at line 425 | 2026-12-06 |
| sr_chip_pool_lo | 0.48 | same with chip-mean fill, low end | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/8-27-update.md | printed at line 424 | 2026-12-06 |
| sr_chip_pool_hi | 0.57 | same with chip-mean fill, high end | /data/wang/junh/githubs/latent-synthetic-control/Satellite/Docs/8-27-update.md | printed at line 424 | 2026-12-06 |
