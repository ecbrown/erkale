/*
 *                This source code is part of
 *
 *                     E  R  K  A  L  E
 *                             -
 *                       HF/DFT from Hel
 *
 * Written by Susi Lehtola, 2010-2026
 *
 * This program is free software; you can redistribute it and/or
 * modify it under the terms of the GNU General Public License
 * as published by the Free Software Foundation; either version 2
 * of the License, or (at your option) any later version.
 */

#ifndef ERKALE_AIM_DIRECT_H
#define ERKALE_AIM_DIRECT_H

#include "aim_wfx.h"

#include <string>

namespace erkale_aim {

struct AimDirectResult {
  int status = -1;
  int n_cps = 0;
  int counts_nbrc[4] = {0, 0, 0, 0};
  int euler = 0;
  int n_atoms = 0;
  bool has_iqa = false;
  double sum_N = 0.0;
  double sum_L = 0.0;
  double sum_E_IQA = 0.0;
};

/// Returns true iff ERKALE was configured with -DAIM_DIRECT=ON.
bool aim_direct_available() noexcept;

/// Returns linked libaim version string ("MAJOR.MINOR.PATCH") or "" if disabled.
std::string aim_direct_version();

/// Run direct in-memory libaim topology & basin analysis (and optional aimh5 output)
/// when AIM_DIRECT=ON; throws std::runtime_error if AIM_DIRECT=OFF.
AimDirectResult run_direct_aim(
    const AimWfxData & data,
    const std::string & out_h5_path = "",
    int threads = 0,
    bool iqa_auto = true);

} // namespace erkale_aim

#endif // ERKALE_AIM_DIRECT_H
