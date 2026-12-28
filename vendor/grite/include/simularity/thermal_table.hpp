#pragma once
#include <string_view>
#include <utility>
namespace simularity {
std::string_view thermal_fit_status(double theta_e, double ratio, double sin_theta_b);
double thermal_table_log_coefficient(double theta_e, double ratio, double sin_theta_b);
std::pair<double,double> thermal_table_coefficients(double nu_hz, double n_e, double theta_e,
                                                    double b_gauss, double sin_theta_b);
}  // namespace simularity
