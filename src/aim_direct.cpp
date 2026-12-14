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

#include "aim_direct.h"
#include "aim_h5.h"

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

#ifdef AIM_DIRECT_ENABLED
#include "aim/aim.h"
#endif

namespace erkale_aim {

bool aim_direct_available() noexcept {
#ifdef AIM_DIRECT_ENABLED
  return true;
#else
  return false;
#endif
}

std::string aim_direct_version() {
#ifdef AIM_DIRECT_ENABLED
  return std::to_string(aim_version_major()) + "." +
         std::to_string(aim_version_minor()) + "." +
         std::to_string(aim_version_patch());
#else
  return "";
#endif
}

AimDirectResult run_direct_aim(
    const AimWfxData & data,
    const std::string & out_h5_path,
    int threads,
    bool iqa_auto) {
#ifndef AIM_DIRECT_ENABLED
  (void)data;
  (void)out_h5_path;
  (void)threads;
  (void)iqa_auto;
  throw std::runtime_error("AIM_DIRECT is disabled (configure ERKALE with -DAIM_DIRECT=ON).");
#else
  AimDirectResult res;
  if (data.basis.n_atoms < 1 || data.basis.n_prims < 1 || data.n_mo < 1) {
    throw std::runtime_error("aim_direct: invalid empty wavefunction.");
  }

  // If complex MOs or spin-unrestricted orbitals are present, use canonical aimh5
  // round-trip when out_h5_path is provided, or construct raw-primitive handle for real MOs.
  if (!out_h5_path.empty()) {
    write_aim_h5(out_h5_path, data);
    aim_ctx * ctx = aim_ctx_create(AIM_EXEC_OSTHREAD, threads);
    if (!ctx)
      throw std::runtime_error("aim_direct: failed to create aim_ctx.");
    int32_t ncps = 0, nat = 0;
    const int32_t iqa_mode = iqa_auto ? AIM_H5_IQA_AUTO : AIM_H5_IQA_OFF;
    const int32_t rc = aim_h5_run_project(ctx, out_h5_path.c_str(), iqa_mode, 1, &ncps, &nat);
    res.status = static_cast<int>(rc);
    res.n_cps = static_cast<int>(ncps);
    res.n_atoms = static_cast<int>(nat);

    aim_cp_search_report rep{};
    if (ncps >= 0) {
      std::vector<aim_cp> cps(static_cast<size_t>(ncps > 0 ? ncps : 1));
      if (aim_h5_read_topology(out_h5_path.c_str(), &ncps, ncps, cps.data(), &rep) == AIM_OK) {
        for (int k = 0; k < 4; ++k)
          res.counts_nbrc[k] = static_cast<int>(rep.counts_nbrc[k]);
        res.euler = static_cast<int>(rep.euler);
      }
    }
    if (nat > 0) {
      int32_t has_iqa = 0;
      std::vector<aim_atom_result> atoms(static_cast<size_t>(nat));
      std::vector<aim_basin_error> errs(static_cast<size_t>(nat));
      if (aim_h5_read_basins(out_h5_path.c_str(), &nat, &has_iqa, nat, atoms.data(), errs.data()) == AIM_OK) {
        res.has_iqa = (has_iqa != 0);
        for (int32_t a = 0; a < nat; ++a) {
          if (std::isfinite(atoms[static_cast<size_t>(a)].N))
            res.sum_N += atoms[static_cast<size_t>(a)].N;
          if (std::isfinite(atoms[static_cast<size_t>(a)].L))
            res.sum_L += atoms[static_cast<size_t>(a)].L;
          if (res.has_iqa && std::isfinite(atoms[static_cast<size_t>(a)].E_IQA))
            res.sum_E_IQA += atoms[static_cast<size_t>(a)].E_IQA;
        }
      }
    }
    aim_ctx_destroy(ctx);
    return res;
  }

  std::vector<int32_t> ctr(static_cast<size_t>(data.basis.n_prims));
  std::vector<int32_t> typ(static_cast<size_t>(data.basis.n_prims));
  std::vector<int32_t> lxyz(3u * static_cast<size_t>(data.basis.n_prims));
  for (int i = 0; i < data.basis.n_prims; ++i) {
    const size_t ui = static_cast<size_t>(i);
    ctr[ui] = static_cast<int32_t>(data.basis.prim_centers[ui]);
    typ[ui] = static_cast<int32_t>(data.basis.prim_types[ui]);
    lxyz[3 * ui + 0] = static_cast<int32_t>(data.basis.prim_lxyz[3 * ui + 0]);
    lxyz[3 * ui + 1] = static_cast<int32_t>(data.basis.prim_lxyz[3 * ui + 1]);
    lxyz[3 * ui + 2] = static_cast<int32_t>(data.basis.prim_lxyz[3 * ui + 2]);
  }

  double ortho_err = 0.0;
  int32_t perm_repaired = 0;
  int32_t wfn_st = AIM_OK;
  aim_wfn * wfn = aim_wfn_create_raw_prims(
      static_cast<int32_t>(data.basis.n_atoms),
      data.basis.atomic_Z.data(),
      data.basis.atom_xyz.data(),
      static_cast<int32_t>(data.basis.n_prims),
      ctr.data(),
      typ.data(),
      lxyz.data(),
      data.basis.prim_exponents.data(),
      static_cast<int32_t>(data.n_mo),
      data.mo_occ.data(),
      data.mo_prim_re.data(),
      nullptr,
      data.restricted ? 1 : 0,
      &ortho_err,
      &perm_repaired,
      &wfn_st);
  if (!wfn) {
    throw std::runtime_error("aim_direct: aim_wfn_create_raw_prims failed (status=" + std::to_string(wfn_st) + ").");
  }

  if (data.pair_density_unavailable) {
    (void)aim_wfn_set_xc_metadata(wfn, AIM_XC_UNAVAILABLE, 0.0, 0.0);
  } else {
    (void)aim_wfn_set_xc_metadata(wfn, static_cast<int32_t>(data.xc_tier), 0.0, 0.0);
  }

  if (data.has_ext_field) {
    aim_em_field_spec spec{};
    std::memcpy(spec.efield, data.ext_efield, sizeof(spec.efield));
    std::memcpy(spec.bfield, data.ext_bfield, sizeof(spec.bfield));
    (void)aim_wfn_set_em_field(wfn, &spec);
  }

  aim_ctx * ctx = aim_ctx_create(AIM_EXEC_OSTHREAD, threads);
  if (!ctx) {
    aim_wfn_destroy(wfn);
    throw std::runtime_error("aim_direct: failed to create aim_ctx.");
  }

  const int32_t max_cps = 64 * static_cast<int32_t>(data.basis.n_atoms) + 64;
  std::vector<aim_cp> cps(static_cast<size_t>(max_cps));
  int32_t nbrc[4] = {0, 0, 0, 0};
  int32_t euler = 0;
  const int32_t cp_rc = aim_find_critical_points(ctx, wfn, max_cps, cps.data(), nbrc, &euler);
  res.n_cps = static_cast<int>(nbrc[0] + nbrc[1] + nbrc[2] + nbrc[3]);
  for (int k = 0; k < 4; ++k)
    res.counts_nbrc[k] = static_cast<int>(nbrc[k]);
  res.euler = static_cast<int>(euler);
  res.n_atoms = data.basis.n_atoms;

  std::vector<aim_atom_result> atoms(static_cast<size_t>(data.basis.n_atoms));
  std::vector<aim_basin_error> errs(static_cast<size_t>(data.basis.n_atoms));
  int32_t do_iqa = (iqa_auto && !data.pair_density_unavailable) ? 1 : 0;
  int32_t bas_rc = aim_integrate_basins_tol(ctx, wfn, 32, 64, 1e-4, 1e-4, do_iqa, atoms.data(), errs.data());
  if (bas_rc == AIM_ERR_UNSUPPORTED && do_iqa && iqa_auto) {
    do_iqa = 0;
    bas_rc = aim_integrate_basins_tol(ctx, wfn, 32, 64, 1e-4, 1e-4, 0, atoms.data(), errs.data());
  }
  res.has_iqa = (do_iqa != 0);
  for (int a = 0; a < data.basis.n_atoms; ++a) {
    const size_t ua = static_cast<size_t>(a);
    if (std::isfinite(atoms[ua].N)) res.sum_N += atoms[ua].N;
    if (std::isfinite(atoms[ua].L)) res.sum_L += atoms[ua].L;
    if (res.has_iqa && std::isfinite(atoms[ua].E_IQA)) res.sum_E_IQA += atoms[ua].E_IQA;
  }
  res.status = (bas_rc != AIM_OK) ? static_cast<int>(bas_rc) : static_cast<int>(cp_rc);

  aim_ctx_destroy(ctx);
  aim_wfn_destroy(wfn);
  return res;
#endif
}

} // namespace erkale_aim
