#include "cpu_blackhat.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace {
constexpr int tile_cols = 512;
constexpr int tile_rows = 32;
constexpr int max_radius = 10;
constexpr int pitch = tile_cols + 2 * max_radius;
constexpr int rows_with_halo = tile_rows + 2 * max_radius;

struct RowSpan {
    int start, end, level;
};

struct Ellipse {
    int radius = 0;
    int levels = 0;
    std::array<RowSpan, 2 * max_radius + 1> spans{};

    explicit Ellipse(const cv::Mat& kernel) : radius(kernel.cols / 2) {
        for (int y = 0; y < kernel.rows; ++y) {
            const auto* row = kernel.ptr<uint8_t>(y);
            int start = 0, end = kernel.cols - 1;
            while (!row[start]) ++start;
            while (!row[end]) --end;
            int level = 0;
            while ((2 << level) <= end - start + 1) ++level;
            spans[y] = {start, end + 1 - (1 << level), level};
            levels = std::max(levels, level + 1);
        }
    }
};

struct Workspace {
    cv::Mat dilated;
    std::array<std::vector<uint8_t>, 5> levels;
    std::array<uint8_t, tile_cols> output_row;
};

template <bool Erode>
uint8_t extreme(uint8_t a, uint8_t b) {
    return Erode ? std::min(a, b) : std::max(a, b);
}

template <bool Erode>
void extrema(const cv::Mat& source, const cv::Mat& original, cv::Mat& destination,
             const Ellipse& kernel, int contrast, Workspace& workspace) {
    const int radius = kernel.radius;
    constexpr uint8_t border = Erode ? 255 : 0;
    for (int level = 0; level < kernel.levels; ++level)
        workspace.levels[level].resize(pitch * rows_with_halo);
    for (int top = 0; top < source.rows; top += tile_rows) {
        const int height = std::min(tile_rows, source.rows - top);
        const int load_height = height + 2 * radius;
        for (int left = 0; left < source.cols; left += tile_cols) {
            const int width = std::min(tile_cols, source.cols - left);
            const int load_width = width + 2 * radius;
            const int load_left = left - radius;
            const int first = std::max(0, load_left);
            const int last = std::min(source.cols, load_left + load_width);
            for (int y = 0; y < load_height; ++y) {
                const int source_y = top + y - radius;
                auto* row = workspace.levels[0].data() + y * pitch;
                if (source_y < 0 || source_y >= source.rows) {
                    std::fill_n(row, load_width, border);
                } else {
                    std::fill_n(row, first - load_left, border);
                    std::copy_n(source.ptr<uint8_t>(source_y) + first, last - first, row + first - load_left);
                    std::fill(row + last - load_left, row + load_width, border);
                }
            }
            for (int level = 1; level < kernel.levels; ++level) {
                const int half = 1 << (level - 1);
                const int valid_width = load_width - 2 * half + 1;
                for (int y = 0; y < load_height; ++y) {
                    const auto* previous = workspace.levels[level - 1].data() + y * pitch;
                    auto* current = workspace.levels[level].data() + y * pitch;
                    for (int x = 0; x < valid_width; ++x)
                        current[x] = extreme<Erode>(previous[x], previous[x + half]);
                }
            }
            for (int y = 0; y < height; ++y) {
                auto* destination_row = destination.ptr<uint8_t>(top + y) + left;
                auto* output = Erode ? workspace.output_row.data() : destination_row;
                std::fill_n(output, width, border);
                for (int row = 0; row < 2 * radius + 1; ++row) {
                    const auto& span = kernel.spans[row];
                    const auto* source_row = workspace.levels[span.level].data() + (y + row) * pitch;
                    const auto* a = source_row + span.start;
                    const auto* b = source_row + span.end;
                    // Two overlapping power-of-two spans cover the exact kernel row.
                    for (int x = 0; x < width; ++x)
                        output[x] = extreme<Erode>(output[x], extreme<Erode>(a[x], b[x]));
                }
                if constexpr (Erode) {
                    const auto* original_row = original.ptr<uint8_t>(top + y) + left;
                    for (int x = 0; x < width; ++x)
                        destination_row[x] = int(output[x]) - original_row[x] > contrast ? 255 : 0;
                }
            }
        }
    }
}
}

bool supports_fast_cpu_blackhat(const cv::Mat& image, int size) {
    return image.type() == CV_8UC1 && !image.isSubmatrix() && (size == 7 || size == 21);
}

cv::Mat fast_cpu_blackhat_mask(const cv::Mat& image, const cv::Mat& kernel, int contrast) {
    thread_local Workspace workspace;
    workspace.dilated.create(image.size(), CV_8UC1);
    const Ellipse ellipse(kernel);
    extrema<false>(image, image, workspace.dilated, ellipse, contrast, workspace);
    cv::Mat mask(image.size(), CV_8UC1);
    extrema<true>(workspace.dilated, image, mask, ellipse, contrast, workspace);
    return mask;
}
