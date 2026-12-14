/* Copyright (C) 2026 Eric Brown */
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

#include "../aim_direct.h"
#include "../settings.h"

#include <cstdio>
#include <stdexcept>
#include <string>

Settings settings;

int main() {
  const bool avail = erkale_aim::aim_direct_available();
  const std::string ver = erkale_aim::aim_direct_version();
#ifdef AIM_DIRECT_ENABLED
  if (!avail || ver != "0.0.1") {
    throw std::runtime_error("aim_direct_test: expected AIM_DIRECT enabled with version 0.0.1");
  }
#else
  if (avail || !ver.empty()) {
    throw std::runtime_error("aim_direct_test: expected AIM_DIRECT disabled by default");
  }
  bool threw = false;
  try {
    erkale_aim::AimWfxData empty;
    (void)erkale_aim::run_direct_aim(empty);
  } catch (const std::runtime_error &) {
    threw = true;
  }
  if (!threw) {
    throw std::runtime_error("aim_direct_test: expected runtime_error when AIM_DIRECT=OFF");
  }
#endif
  std::printf("AIM_DIRECT bridge test OK (enabled=%d).\n", avail ? 1 : 0);
  return 0;
}
