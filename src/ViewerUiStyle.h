#pragma once

namespace viewer_ui {
void configure();
void fieldLabel(const char* text);
void sameLineIfFits(const char* nextLabel, float extraWidth = 0.0f);
}
