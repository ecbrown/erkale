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

#include "../aim_wfx.h"
#include "../basis.h"
#include "../checkpoint.h"
#include "../mathf.h"
#include "../settings.h"

Settings settings;

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

double analytic_cartesian_prim_overlap(
    const erkale_aim::AimPrimBasis & bas,
    int p,
    int q) {
  const int ca = bas.prim_centers[static_cast<size_t>(p)];
  const int cb = bas.prim_centers[static_cast<size_t>(q)];
  const double a = bas.prim_exponents[static_cast<size_t>(p)];
  const double b = bas.prim_exponents[static_cast<size_t>(q)];
  const double gam = a + b;

  const double * ra = bas.atom_xyz.data() + 3 * static_cast<size_t>(ca);
  const double * rb = bas.atom_xyz.data() + 3 * static_cast<size_t>(cb);
  const double dx = ra[0] - rb[0];
  const double dy = ra[1] - rb[1];
  const double dz = ra[2] - rb[2];
  const double r2 = dx * dx + dy * dy + dz * dz;
  const double pre = std::exp(-a * b * r2 / gam);

  auto ovl1d = [&](int l1, int l2, double x1, double x2) -> double {
    const double rp = (a * x1 + b * x2) / gam;
    const double pa = rp - x1;
    const double pb = rp - x2;
    double sum = 0.0;
    for (int i = 0; i <= l1; ++i) {
      const double ci = choose(l1, i) * std::pow(pa, l1 - i);
      for (int j = 0; j <= l2; ++j) {
        if ((i + j) % 2 != 0)
          continue;
        const double cj = choose(l2, j) * std::pow(pb, l2 - j);
        const double df = doublefact(i + j - 1);
        sum += ci * cj * df / std::pow(2.0 * gam, 0.5 * (i + j)) * std::sqrt(M_PI / gam);
      }
    }
    return sum;
  };

  const int * la = bas.prim_lxyz.data() + 3 * static_cast<size_t>(p);
  const int * lb = bas.prim_lxyz.data() + 3 * static_cast<size_t>(q);
  return pre *
         ovl1d(la[0], lb[0], ra[0], rb[0]) *
         ovl1d(la[1], lb[1], ra[1], rb[1]) *
         ovl1d(la[2], lb[2], ra[2], rb[2]);
}

void test_keith_mapping() {
  for (int t = 1; t <= 84; ++t) {
    int lxyz[3] = {0, 0, 0};
    if (erkale_aim::keith_type_to_lxyz(t, lxyz) != 0)
      throw std::runtime_error("keith_type_to_lxyz failed for type " + std::to_string(t));
    const int rt = erkale_aim::lxyz_to_keith_type(lxyz[0], lxyz[1], lxyz[2]);
    if (rt != t)
      throw std::runtime_error("lxyz_to_keith_type roundtrip mismatch for type " + std::to_string(t));
  }
}

void test_spherical_and_cartesian_unfolding() {
  for (bool use_lm : {false, true}) {
    BasisSet bas(2);
    nucleus_t n0{0, {0.0, 0.0, 0.0}, false, "O", 8, 0};
    nucleus_t n1{1, {0.0, 0.0, 1.8}, false, "H", 1, 0};
    bas.add_nucleus(n0);
    bas.add_nucleus(n1);

    std::vector<contr_t> cs = {{5.0, 0.6}, {1.2, 0.5}};
    std::vector<contr_t> cp = {{2.5, 0.7}, {0.7, 0.4}};
    std::vector<contr_t> cd = {{1.4, 1.0}};
    std::vector<contr_t> cf = {{0.9, 1.0}};
    bas.add_shell(0, 0, use_lm, cs, false);
    bas.add_shell(0, 1, use_lm, cp, false);
    bas.add_shell(0, 2, use_lm, cd, false);
    bas.add_shell(0, 3, use_lm, cf, false);
    bas.add_shell(1, 0, use_lm, {{3.4, 0.4}, {0.6, 0.7}}, false);
    bas.finalize(true, true);

    std::vector<double> T;
    const erkale_aim::AimPrimBasis prim = erkale_aim::unfold_basis_primitives(bas, &T);
    const size_t n_ao = bas.Nbf();
    const size_t n_prims = static_cast<size_t>(prim.n_prims);

    arma::mat S_prim(n_prims, n_prims, arma::fill::zeros);
    for (int p = 0; p < prim.n_prims; ++p) {
      for (int q = 0; q <= p; ++q) {
        const double val = analytic_cartesian_prim_overlap(prim, p, q);
        S_prim(static_cast<size_t>(p), static_cast<size_t>(q)) = val;
        S_prim(static_cast<size_t>(q), static_cast<size_t>(p)) = val;
      }
    }

    arma::mat T_mat(n_ao, n_prims);
    for (size_t mu = 0; mu < n_ao; ++mu)
      for (size_t p = 0; p < n_prims; ++p)
        T_mat(mu, p) = T[mu * n_prims + p];

    const arma::mat S_rec = T_mat * S_prim * T_mat.t();
    const arma::mat S_ref = bas.overlap();
    const double err = arma::max(arma::max(arma::abs(S_rec - S_ref)));
    if (err > 1e-11) {
      throw std::runtime_error("Overlap mismatch after primitive unfolding: " + std::to_string(err));
    }
  }
}

void test_wfx_serialization_and_hook() {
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

  const std::filesystem::path tmpdir = std::filesystem::current_path() / "_aim_wfx_test_tmp";
  std::filesystem::create_directories(tmpdir);
  const std::string chk_path = (tmpdir / "h2_test.chk").string();
  const std::string wfx_path = (tmpdir / "h2_test.wfx").string();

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

  if (!std::filesystem::exists(wfx_path))
    throw std::runtime_error("ERKALE_AIM_EXPORT_DIR did not emit h2_test.wfx");

  const erkale_aim::AimWfxData data = erkale_aim::build_aim_wfx_data_from_checkpoint(chk_path, &st, "H2 test");
  const std::string txt = erkale_aim::serialize_aim_wfx(data);
  for (const char * req : {"<AIM Extended WFX Version>", "<Primitive Exponents Lx Ly Lz>",
                           "<AIM XC Tier>", "<End of WFX File>"}) {
    if (txt.find(req) == std::string::npos)
      throw std::runtime_error(std::string("Missing WFX tag: ") + req);
  }

  std::filesystem::remove_all(tmpdir);
}

} // namespace

int main() {
  test_keith_mapping();
  test_spherical_and_cartesian_unfolding();
  test_wfx_serialization_and_hook();
  std::printf("AIM-WFX-3.0 tests OK.\n");
  return 0;
}
