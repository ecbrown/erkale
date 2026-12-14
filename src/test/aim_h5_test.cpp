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

#include "../aim_h5.h"
#include "../aim_wfx.h"
#include "../basis.h"
#include "../checkpoint.h"
#include "../settings.h"

Settings settings;

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" {
#include <hdf5.h>
}

namespace {

void check_14_groups_and_v110(const std::string & h5_path) {
  static const char * const kGroups[14] = {
      "geometry", "system", "basis", "orbitals", "rdm", "fields", "multicomponent",
      "integrals", "approx_density", "aim", "metadata", "trajectory", "response",
      "wfx_passthrough"};

  erkale_aim::aim_h5_io_lock();
  hid_t fid = H5Fopen(h5_path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
  if (fid < 0) {
    erkale_aim::aim_h5_io_unlock();
    throw std::runtime_error("aim_h5_test: failed to open " + h5_path);
  }

  H5F_info2_t finfo{};
  if (H5Fget_info2(fid, &finfo) < 0 || finfo.super.version < 3u) {
    H5Fclose(fid);
    erkale_aim::aim_h5_io_unlock();
    throw std::runtime_error("aim_h5_test: superblock version is not V110 (>= 3)");
  }

  for (const char * gname : kGroups) {
    if (H5Lexists(fid, gname, H5P_DEFAULT) <= 0) {
      H5Fclose(fid);
      erkale_aim::aim_h5_io_unlock();
      throw std::runtime_error(std::string("aim_h5_test: missing canonical group /") + gname);
    }
  }

  H5Fclose(fid);
  erkale_aim::aim_h5_io_unlock();
}

} // namespace

int main() {
  BasisSet bas(2);
  bas.add_nucleus({0, {0.0, 0.0, -0.7}, false, "H", 1, 0});
  bas.add_nucleus({1, {0.0, 0.0, 0.7}, false, "H", 1, 0});
  bas.add_shell(0, 0, true, {{3.42525091, 0.15432897}, {0.62391373, 0.53532814}, {0.16885540, 0.44463454}}, false);
  bas.add_shell(1, 0, true, {{3.42525091, 0.15432897}, {0.62391373, 0.53532814}, {0.16885540, 0.44463454}}, false);
  bas.finalize(true, true);

  const arma::mat S = bas.overlap();
  arma::vec evals;
  arma::mat evecs;
  arma::eig_sym(evals, evecs, S);
  arma::mat C(2, 2);
  C.col(0) = evecs.col(1) / std::sqrt(evals(1));
  C.col(1) = evecs.col(0) / std::sqrt(evals(0));

  const std::filesystem::path tmpdir = std::filesystem::current_path() / "_aim_h5_test_tmp";
  std::filesystem::create_directories(tmpdir);
  const std::string chk_path = (tmpdir / "h2_h5_test.chk").string();
  const std::string h5_path = (tmpdir / "h2_h5_test.aim.h5").string();

  {
    Checkpoint chk(chk_path, true);
    chk.write(bas);
    chk.write("Restricted", 1);
    chk.write("Method", std::string("HF"));
    chk.write("Nel", 2);
    chk.write("Nel-a", 1);
    chk.write("Nel-b", 1);
    chk.write("C", C);
    chk.write("E", arma::vec({-0.59, 0.65}));
    chk.write("occs", std::vector<double>({2.0, 0.0}));
    energy_t en{};
    en.E = -1.1167;
    en.Ekin = 1.12;
    en.Enucr = bas.Enuc();
    chk.write(en);
  }

  Settings st;
  st.add_scf_settings();
  setenv("ERKALE_AIM_EXPORT_DIR", tmpdir.c_str(), 1);
  erkale_aim::maybe_export_aim_from_env(chk_path, st);
  unsetenv("ERKALE_AIM_EXPORT_DIR");

  if (!std::filesystem::exists(h5_path))
    throw std::runtime_error("ERKALE_AIM_EXPORT_DIR did not emit h2_h5_test.aim.h5");

  check_14_groups_and_v110(h5_path);
  std::filesystem::remove_all(tmpdir);
  std::printf("AIM HDF5 (14 groups, libver V110) tests OK.\n");
  return 0;
}
