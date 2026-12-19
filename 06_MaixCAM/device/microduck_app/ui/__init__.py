"""MicroDuck 触摸屏 UI。

    from ui import UIApp
    app = UIApp(platform, manager, modes)
    app.run(need_exit)

PC 上没有 maix 时，`ui.gfx.Canvas` 会自动退回 PIL 后端，
配合 `core.NullPlatform` 可以完整跑通界面与模式状态机（见 tools/preview.py）。
"""

from .app import ACTIVE_FPS, ANIM_FPS, IDLE_FPS, CommandPump, Transition, UIApp
from .gfx import Canvas
from .screens import (DiagnosticsScreen, HomeScreen, RunScreen, SettingsScreen,
                      SplashScreen)
from .theme import FONTS

__all__ = ["UIApp", "CommandPump", "Transition", "Canvas", "SplashScreen",
           "HomeScreen", "RunScreen", "SettingsScreen", "DiagnosticsScreen",
           "FONTS", "ANIM_FPS", "IDLE_FPS", "ACTIVE_FPS"]
