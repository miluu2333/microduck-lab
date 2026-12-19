"""Read-only: inspect the metric term collection on the roller env config."""
import roller_env

cfg = roller_env.make_cfg(False, "angle", False)
print("has metrics:", hasattr(cfg, "metrics"))
print("metrics type:", type(cfg.metrics))
print("metrics keys:", list(cfg.metrics))
for k in list(cfg.metrics)[:5]:
    print(" ", k, cfg.metrics[k])
