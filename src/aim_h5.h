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

#ifndef ERKALE_AIM_H5_H
#define ERKALE_AIM_H5_H

#include "aim_wfx.h"

#include <string>

namespace erkale_aim {

/// Acquire / release the process-wide recursive HDF5 I/O mutex.
void aim_h5_io_lock();
void aim_h5_io_unlock();

/// Atomically write a canonical 14-group aimh5 1.0.0 HDF5 file (libver V110..V110)
/// from an AimWfxData payload.
void write_aim_h5(const std::string & out_path, const AimWfxData & data);

/// Convenience wrapper: load checkpoint and write canonical aimh5 1.0.0 file.
void export_checkpoint_to_h5(
    const std::string & chk_path,
    const std::string & out_h5_path,
    const Settings * settings_opt = nullptr,
    const std::string & title_opt = "");

} // namespace erkale_aim

#endif // ERKALE_AIM_H5_H
