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

#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>

static void print_usage(const char * prog) {
  std::printf("Usage: %s <checkpoint.chk> --wfx <out.wfx> [--title <title>]\n", prog);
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
    std::string title;

    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "-h" || arg == "--help") {
        print_usage(argv[0]);
        return 0;
      } else if (arg == "--wfx" && i + 1 < argc) {
        wfx_path = argv[++i];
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

    if (chk_path.empty() || wfx_path.empty()) {
      print_usage(argv[0]);
      return 1;
    }

    erkale_aim::export_checkpoint_to_wfx(chk_path, wfx_path, nullptr, title);
    return 0;
#ifdef CATCH_EXCEPTIONS
  } catch (const std::exception & e) {
    std::cerr << "error: " << e.what() << std::endl;
    return 1;
  }
#endif
}
