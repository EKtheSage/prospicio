### Models

- Logistic credibility experience panel, held-out scoring, account-level
  bootstrap intervals and pre-modelling signal diagnostics in
  `prospicio_glm::logistic_credibility` (`ExperiencePanel`,
  `PanelStandardization`, `weighted_mse` on ratio and log scales,
  `calibration_slope`, `score_predictions`, `signal_check`), bound in Python
  (`prospicio.credibility`) and R (`experience_panel()`,
  `experience_panel_new()`, `ewma_experience()`, `weighted_mse()`,
  `calibration_slope()`, `score_predictions()`, `signal_check()`) (#1233, #1282).
