// SPDX-License-Identifier: GPL-2.0-or-later
// Link with the unmodified XCSoar v7.46.1 GlidePolar.cpp. Input on stdin.
// Each row contains a b c MC headwind clean_fraction water_litres.
#include "Engine/GlideSolvers/GlidePolar.hpp"
#include <algorithm>
#include <iomanip>
#include <iostream>

int main() {
    double a, b, c, mc, headwind, clean, water;
    std::cout << std::setprecision(15);
    while (std::cin >> a >> b >> c >> mc >> headwind >> clean >> water) {
        GlidePolar p(mc, clean, water);
        p.SetReferenceMass(500, false);
        p.SetEmptyMass(410, false);
        p.SetCrewMass(90, false);
        p.SetVMax(34, false);
        p.SetCoefficients({a,b,c});
        double v = std::clamp(p.GetBestGlideRatioSpeed(headwind),20.,34.);
        std::cout << v << " " << p.SinkRate(v) << " " << p.GetVBestLD() << "\n";
    }
}
