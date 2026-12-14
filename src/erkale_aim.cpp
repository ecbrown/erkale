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

#include "aim_wfx.h"
#include "aim_h5.h"
#include "aim_direct.h"
#include "settings.h"

Settings settings;

#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>

static void print_usage(const char * prog) {
  std::printf(
      "Usage: %s <checkpoint.chk> [--wfx <out.wfx>] [--h5 <out.aim.h5>] "
      "[--direct] [--threads <N>] [--title <title>]\n",
      prog);
}

int main(int argc, char ** argv) {
#ifdef CATCH_EXCEPTIONS
  try {
#endif
    if (argc < 2) {
      print_usage(argv[0]);
      return 1;
    }

    std::string chk_path;
    std::string wfx_path;
    std::string h5_path;
    std::string title;
    bool run_direct = false;
    int threads = 0;

    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "-h" || arg == "--help") {
        print_usage(argv[0]);
        return 0;
      } else if (arg == "--wfx" && i + 1 < argc) {
        wfx_path = argv[++i];
      } else if (arg == "--h5" && i + 1 < argc) {
        h5_path = argv[++i];
      } else if (arg == "--direct") {
        run_direct = true;
      } else if (arg == "--threads" && i + 1 < argc) {
        threads = std::stoi(argv[++i]);
      } else if (arg == "--title" && i + 1 < argc) {
        title = argv[++i];
      } else if (arg[0] == '-') {
        throw std::runtime_error("Unknown or incomplete option: " + arg);
      } else if (chk_path.empty()) {
        chk_path = arg;
      } else {
        throw std::runtime_error("Unexpected positional argument: " + arg);
      }
    }

    if (chk_path.empty() || (wfx_path.empty() && h5_path.empty() && !run_direct)) {
      print_usage(argv[0]);
      return 1;
    }

    const erkale_aim::AimWfxData data =
        erkale_aim::build_aim_wfx_data_from_checkpoint(chk_path, nullptr, title);
    if (!wfx_path.empty())
      erkale_aim::write_aim_wfx(wfx_path, data);
    if (run_direct) {
      const erkale_aim::AimDirectResult res =
          erkale_aim::run_direct_aim(data, h5_path, threads, true);
      std::printf(
          "AIM_DIRECT status=%d cps=%d (%d,%d,%d,%d chi=%d) atoms=%d sum_N=%.6f sum_L=%.3e has_iqa=%d E_IQA=%.6f\n",
          res.status, res.n_cps,
          res.counts_nbrc[0], res.counts_nbrc[1], res.counts_nbrc[2], res.counts_nbrc[3],
          res.euler, res.n_atoms, res.sum_N, res.sum_L, res.has_iqa ? 1 : 0, res.sum_E_IQA);
    } else if (!h5_path.empty()) {
      erkale_aim::write_aim_h5(h5_path, data);
    }
    return 0;
#ifdef CATCH_EXCEPTIONS
  } catch (const std::exception & e) {
    std::cerr << "error: " << e.what() << std::endl;
    return 1;
  }
#endif
}
