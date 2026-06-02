from openarm_control.config import build_hover_run_config
from openarm_control.hover_runner import main

config = build_hover_run_config(
    headless=False,
    record_video=False,
)
main(config=config)
