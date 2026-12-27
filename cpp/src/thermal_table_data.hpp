// Generated thermal table metadata; see scripts/build_thermal_table.py.
#pragma once
#include <array>
#include <cstdint>
#include <string_view>
namespace simularity::table_data {
inline constexpr double scale=100000.0;
inline constexpr std::string_view checksum="53ebe1014467ec962194f6231006175d1bb7e95c61d6c393a745eb4b8221f5b7";
inline constexpr int t_count=17;
inline constexpr int fine_count=7;
inline constexpr std::array<int,2> fine_shape={59,31}, coarse_shape={33,17};
inline constexpr std::array<std::array<double,2>,3> grid_bounds={{{.002,.2},{12.,20.},{45.,65.}}};
inline constexpr std::array<std::array<double,2>,2> fine_bounds={{{12.75,20.},{44.375,63.125}}};
inline constexpr std::array<std::array<double,2>,2> coarse_bounds={{{12.,20.},{45.,65.}}};
inline constexpr std::array<std::array<double,2>,3> bounds={{{.002,.2},{13.,20.},{45.,62.5}}};
inline constexpr std::array<std::int32_t,18413> log_values={
#include "../../src/simularity/transfer/_thermal_table_values_0.inc"
#include "../../src/simularity/transfer/_thermal_table_values_1.inc"
#include "../../src/simularity/transfer/_thermal_table_values_2.inc"
#include "../../src/simularity/transfer/_thermal_table_values_3.inc"
#include "../../src/simularity/transfer/_thermal_table_values_4.inc"
};
}
