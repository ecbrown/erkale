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

#ifndef ERKALE_AIM_WFX_H
#define ERKALE_AIM_WFX_H

#include "basis.h"

#include <armadillo>
#include <string>
#include <vector>

class Settings;

namespace erkale_aim {

/// Canonical Keith 1..84 (s..i) <-> (lx, ly, lz) mapping.
/// Returns 0 on success, negative on invalid/out-of-range type.
int keith_type_to_lxyz(int keith_type, int lxyz_out[3]);

/// Returns Keith primitive type (>= 1) for non-negative (lx, ly, lz), or -1 on invalid input.
int lxyz_to_keith_type(int lx, int ly, int lz);

/// Unrolled Cartesian Gaussian primitive basis set in Bohr.
struct AimPrimBasis {
  int n_atoms = 0;
  std::vector<double> atomic_Z;
  std::vector<double> atomic_numbers;
  std::vector<double> atom_xyz;
  std::vector<std::string> atom_symbols;

  int n_prims = 0;
  std::vector<int> prim_centers;     ///< 0-based atom index
  std::vector<int> prim_types;       ///< Keith 1..84 type
  std::vector<int> prim_lxyz;        ///< 3 * n_prims: (lx, ly, lz)
  std::vector<double> prim_exponents;
};

/// Complete wavefunction & field payload for AIM-WFX-3.0 / PGA-WFX-2.0 and aimh5 v1.0 export.
struct AimWfxData {
  std::string title = "ERKALE Wavefunction";
  std::string keywords = "GTO";
  std::string model = "RHF";

  AimPrimBasis basis;

  bool restricted = true;
  int multiplicity = 1;
  double n_electrons = 0.0;
  int n_alpha_electrons = 0;
  int n_beta_electrons = 0;
  double net_charge = 0.0;
  double energy_tot = 0.0;
  double virial_ratio = 2.0;
  double e_kin = 0.0;
  double e_nuc_rep = 0.0;

  /// AIM XC tier: 0 = 1e/none, 3 = KS-DFT, 4 = HF exchange.
  int xc_tier = 4;
  bool pair_density_unavailable = false;
  bool no_exchange = false;

  int n_mo = 0;
  std::vector<double> mo_occ;
  std::vector<double> mo_energy;
  std::vector<std::string> mo_spin;
  /// Row-major [n_mo, n_prims] real primitive MO coefficients.
  std::vector<double> mo_prim_re;
  /// Optional row-major [n_mo, n_prims] imaginary primitive MO coefficients (empty if purely real).
  std::vector<double> mo_prim_im;

  bool has_ext_field = false;
  double ext_efield[3] = {0.0, 0.0, 0.0};
  double ext_bfield[3] = {0.0, 0.0, 0.0};
  double confinement[3] = {0.0, 0.0, 0.0};

  /// Optional contracted AO 1-electron integrals (empty if unavailable).
  int n_ao = 0;
  arma::mat S_ao;
  arma::mat T_ao;
  arma::mat V_ao;
  arma::mat Hcore_ao;
  arma::mat Fock_ao;
  std::vector<arma::mat> dip_ao;
};

/// Unfold ERKALE's contracted spherical/Cartesian BasisSet into unnormalized Cartesian primitives.
/// If ao_to_prim_T_out is non-null, fills row-major [Nbf, n_prims] matrix T such that
/// phi_mu(r) = sum_p T[mu * n_prims + p] * chi_p(r).
AimPrimBasis unfold_basis_primitives(
    const BasisSet & basis,
    std::vector<double> * ao_to_prim_T_out = nullptr);

/// Extract AIM export payload from an ERKALE HDF5 checkpoint (and optional active Settings).
AimWfxData build_aim_wfx_data_from_checkpoint(
    const std::string & chk_path,
    const Settings * settings_opt = nullptr,
    const std::string & title_opt = "");

/// Serialize an AimWfxData payload to an AIM-WFX-3.0 / PGA-WFX-2.0 string.
std::string serialize_aim_wfx(const AimWfxData & data);

/// Atomically write an AIM-WFX-3.0 / PGA-WFX-2.0 file to out_path.
void write_aim_wfx(const std::string & out_path, const AimWfxData & data);

/// Convenience wrapper: load checkpoint and write AIM-WFX-3.0 file.
void export_checkpoint_to_wfx(
    const std::string & chk_path,
    const std::string & out_wfx_path,
    const Settings * settings_opt = nullptr,
    const std::string & title_opt = "");

/// Silent post-SCF hook driven by ERKALE_AIM_EXPORT_DIR (no-op if unset/empty).
void maybe_export_aim_from_env(const std::string & chk_path, const Settings & settings);

} // namespace erkale_aim

#endif // ERKALE_AIM_WFX_H
