"""Patch Dear ImGui to route UI text through the MuJoCo Studio localization
hook (`mjstudio_zh_tr`).  Idempotent: running it twice is a no-op.

Usage: python patch_imgui.py <path to imgui source dir>
"""
import os
import sys

MARK = 'mjstudio_zh_tr'
HOOK_DECL = '// MuJoCo Studio localization hook (studio/ux/zh_cn.h).\nextern "C" const char* mjstudio_zh_tr(const char* text);\n'


def patch(path, edits):
    with open(path, encoding='utf-8') as fh:
        src = fh.read()
    if MARK in src and 'MuJoCo Studio localization hook' in src:
        print(f'  already patched: {os.path.basename(path)}')
        return
    for old, new in edits:
        if old not in src:
            raise SystemExit(f'anchor not found in {path}:\n{old[:120]}')
        if src.count(old) != 1:
            raise SystemExit(f'ambiguous anchor in {path}:\n{old[:120]}')
        src = src.replace(old, new, 1)
    with open(path, 'w', encoding='utf-8', newline='\n') as fh:
        fh.write(src)
    print(f'  patched: {os.path.basename(path)}')


def main():
    d = sys.argv[1]
    # 1) declaration visible to every imgui translation unit
    intern = os.path.join(d, 'imgui_internal.h')
    with open(intern, encoding='utf-8') as fh:
        txt = fh.read()
    if 'MuJoCo Studio localization hook' not in txt:
        anchor = '#pragma once\n'
        txt = txt.replace(anchor, anchor + HOOK_DECL, 1)
        with open(intern, 'w', encoding='utf-8', newline='\n') as fh:
            fh.write(txt)
        print('  patched: imgui_internal.h')

    patch(os.path.join(d, 'imgui.cpp'), [
        # RenderText
        ('void ImGui::RenderText(ImVec2 pos, const char* text, const char* text_end, bool hide_text_after_hash)\n'
         '{\n'
         '    ImGuiContext& g = *GImGui;\n'
         '    ImGuiWindow* window = g.CurrentWindow;\n',
         'void ImGui::RenderText(ImVec2 pos, const char* text, const char* text_end, bool hide_text_after_hash)\n'
         '{\n'
         '    ImGuiContext& g = *GImGui;\n'
         '    ImGuiWindow* window = g.CurrentWindow;\n'
         '    if (!text_end) text = mjstudio_zh_tr(text);\n'),
        # RenderTextWrapped
        ('void ImGui::RenderTextWrapped(ImVec2 pos, const char* text, const char* text_end, float wrap_width)\n'
         '{\n'
         '    ImGuiContext& g = *GImGui;\n'
         '    ImGuiWindow* window = g.CurrentWindow;\n'
         '\n'
         '    if (!text_end)\n',
         'void ImGui::RenderTextWrapped(ImVec2 pos, const char* text, const char* text_end, float wrap_width)\n'
         '{\n'
         '    ImGuiContext& g = *GImGui;\n'
         '    ImGuiWindow* window = g.CurrentWindow;\n'
         '    if (!text_end) text = mjstudio_zh_tr(text);\n'
         '\n'
         '    if (!text_end)\n'),
        # RenderTextClipped
        ("void ImGui::RenderTextClipped(const ImVec2& pos_min, const ImVec2& pos_max, const char* text, const char* text_end, const ImVec2* text_size_if_known, const ImVec2& align, const ImRect* clip_rect)\n"
         "{\n"
         "    // Hide anything after a '##' string\n",
         "void ImGui::RenderTextClipped(const ImVec2& pos_min, const ImVec2& pos_max, const char* text, const char* text_end, const ImVec2* text_size_if_known, const ImVec2& align, const ImRect* clip_rect)\n"
         "{\n"
         "    if (!text_end) text = mjstudio_zh_tr(text);\n"
         "    // Hide anything after a '##' string\n"),
        # RenderTextEllipsis
        ('void ImGui::RenderTextEllipsis(ImDrawList* draw_list, const ImVec2& pos_min, const ImVec2& pos_max, float ellipsis_max_x, const char* text, const char* text_end_full, const ImVec2* text_size_if_known)\n'
         '{\n'
         '    ImGuiContext& g = *GImGui;\n'
         '    if (text_end_full == NULL)\n',
         'void ImGui::RenderTextEllipsis(ImDrawList* draw_list, const ImVec2& pos_min, const ImVec2& pos_max, float ellipsis_max_x, const char* text, const char* text_end_full, const ImVec2* text_size_if_known)\n'
         '{\n'
         '    ImGuiContext& g = *GImGui;\n'
         '    if (!text_end_full) text = mjstudio_zh_tr(text);\n'
         '    if (text_end_full == NULL)\n'),
        # CalcTextSize
        ('ImVec2 ImGui::CalcTextSize(const char* text, const char* text_end, bool hide_text_after_double_hash, float wrap_width)\n'
         '{\n'
         '    ImGuiContext& g = *GImGui;\n',
         'ImVec2 ImGui::CalcTextSize(const char* text, const char* text_end, bool hide_text_after_double_hash, float wrap_width)\n'
         '{\n'
         '    ImGuiContext& g = *GImGui;\n'
         '    if (!text_end) text = mjstudio_zh_tr(text);\n'),
    ])

    patch(os.path.join(d, 'imgui_widgets.cpp'), [
        # TextEx (TextUnformatted path)
        ('void ImGui::TextEx(const char* text, const char* text_end, ImGuiTextFlags flags)\n'
         '{\n'
         '    ImGuiWindow* window = GetCurrentWindow();\n'
         '    if (window->SkipItems)\n'
         '        return;\n'
         '    ImGuiContext& g = *GImGui;\n'
         '\n'
         '    // Accept null ranges\n',
         'void ImGui::TextEx(const char* text, const char* text_end, ImGuiTextFlags flags)\n'
         '{\n'
         '    ImGuiWindow* window = GetCurrentWindow();\n'
         '    if (window->SkipItems)\n'
         '        return;\n'
         '    ImGuiContext& g = *GImGui;\n'
         '    if (text_end == NULL) text = mjstudio_zh_tr(text);\n'
         '\n'
         '    // Accept null ranges\n'),
        # TextV (format string translated before formatting)
        ('void ImGui::TextV(const char* fmt, va_list args)\n'
         '{\n'
         '    ImGuiWindow* window = GetCurrentWindow();\n'
         '    if (window->SkipItems)\n'
         '        return;\n'
         '\n'
         '    const char* text, *text_end;\n'
         '    ImFormatStringToTempBufferV(&text, &text_end, fmt, args);\n',
         'void ImGui::TextV(const char* fmt, va_list args)\n'
         '{\n'
         '    ImGuiWindow* window = GetCurrentWindow();\n'
         '    if (window->SkipItems)\n'
         '        return;\n'
         '    fmt = mjstudio_zh_tr(fmt);\n'
         '\n'
         '    const char* text, *text_end;\n'
         '    ImFormatStringToTempBufferV(&text, &text_end, fmt, args);\n'),
    ])


if __name__ == '__main__':
    main()
