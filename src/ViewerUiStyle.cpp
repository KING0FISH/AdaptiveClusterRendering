#include "ViewerUiStyle.h"
#include <imgui.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <filesystem>
#endif

namespace viewer_ui {
void configure()
{
    ImGui::GetIO().IniFilename = nullptr;
    ImGui::GetIO().ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
#ifdef _WIN32
    wchar_t windowsDirectory[MAX_PATH]{};
    const UINT length = GetWindowsDirectoryW(windowsDirectory, MAX_PATH);
    if (length > 0 && length < MAX_PATH) {
        const auto fontPath = std::filesystem::path(windowsDirectory) / "Fonts" / "msyh.ttc";
        std::error_code error;
        if (std::filesystem::is_regular_file(fontPath, error)) {
            // Use the scalable system font for both controls and Unicode model names.
            ImGui::GetIO().Fonts->AddFontFromFileTTF(fontPath.u8string().c_str(), 19.0f);
        }
    }
#endif
    ImGui::StyleColorsDark();
    auto& style = ImGui::GetStyle();
    style.FontSizeBase = 19.0f;
    style.WindowPadding = {14, 12};
    style.FramePadding = {8, 4};
    style.ItemSpacing = {8, 6};
    style.WindowRounding = 8;
    style.FrameRounding = 4;
    style.PopupRounding = 4;
    style.GrabRounding = 3;
    style.TabRounding = 4;
    // The preferred Vulkan attachment converts linear UI colors to sRGB at presentation.
    style.Colors[ImGuiCol_WindowBg] = ImColor(3, 5, 8, 252);
    style.Colors[ImGuiCol_PopupBg] = ImColor(6, 9, 13);
    style.Colors[ImGuiCol_Text] = ImColor(238, 244, 245);
    style.Colors[ImGuiCol_TextDisabled] = ImColor(112, 137, 151);
    style.Colors[ImGuiCol_Border] = ImColor(18, 27, 35);
    style.Colors[ImGuiCol_Separator] = style.Colors[ImGuiCol_Border];
    style.Colors[ImGuiCol_FrameBg] = ImColor(13, 20, 28);
    style.Colors[ImGuiCol_Button] = style.Colors[ImGuiCol_FrameBg];
    style.Colors[ImGuiCol_Tab] = style.Colors[ImGuiCol_WindowBg];
    style.Colors[ImGuiCol_Header] = ImColor(13, 31, 35);
    style.Colors[ImGuiCol_TabSelected] = style.Colors[ImGuiCol_Header];
    style.Colors[ImGuiCol_ButtonHovered] = ImColor(21, 43, 49);
    style.Colors[ImGuiCol_FrameBgHovered] = style.Colors[ImGuiCol_ButtonHovered];
    style.Colors[ImGuiCol_HeaderHovered] = style.Colors[ImGuiCol_ButtonHovered];
    style.Colors[ImGuiCol_TabHovered] = style.Colors[ImGuiCol_ButtonHovered];
    style.Colors[ImGuiCol_ButtonActive] = ImColor(19, 61, 54);
    style.Colors[ImGuiCol_FrameBgActive] = style.Colors[ImGuiCol_ButtonActive];
    style.Colors[ImGuiCol_HeaderActive] = style.Colors[ImGuiCol_ButtonActive];
    style.Colors[ImGuiCol_CheckMark] = ImColor(64, 193, 155);
    style.Colors[ImGuiCol_TabSelectedOverline] = style.Colors[ImGuiCol_CheckMark];
    style.Colors[ImGuiCol_NavCursor] = style.Colors[ImGuiCol_CheckMark];
    style.Colors[ImGuiCol_SliderGrab] = ImColor(41, 120, 104);
    style.Colors[ImGuiCol_SliderGrabActive] = style.Colors[ImGuiCol_CheckMark];
}

// Keep paired buttons on one row when their labels fit, including in a narrow window.
void sameLineIfFits(const char* nextLabel, float extraWidth)
{
    const auto& style = ImGui::GetStyle();
    const float right = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
    const float needed = style.ItemSpacing.x + ImGui::CalcTextSize(nextLabel).x + 2 * style.FramePadding.x + extraWidth;
    if (ImGui::GetItemRectMax().x + needed <= right) ImGui::SameLine();
}

void fieldLabel(const char* text)
{
    ImGui::TextDisabled("%s", text);
    ImGui::SetNextItemWidth(-1);
}

}
